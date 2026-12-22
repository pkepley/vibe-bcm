"""Proposition 6 boundary-normal coordinate transform reconstruction Phi_{c,h}(y_i, s_j)."""

from __future__ import annotations

from collections.abc import Callable
import concurrent.futures
from dataclasses import dataclass
import inspect
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
import scipy.linalg
import scipy.sparse as sp

from bcm.bdf.tau_profiles import (
    BoundaryDistanceLookup,
    PointDistanceFn,
    _coords_3xM_to_Mx2,
    make_tau_cap,
    make_tau_slab,
)
from bcm.boundary_basis import SpatialBasisProtocol
from bcm.connecting import ConnectingLinearOperator
from bcm.control import compute_support_mask, solve_control_problem
from bcm.forward import TraceDataset
from bcm.inversion.harmonic_functional import HarmonicFunctionalVectors
from bcm.travel_time.base import BoundaryDistanceProvider, TravelTimeOracle


@dataclass
class CoordinateTransformResult:
    """Reconstructed boundary-normal coordinate map ``Phi_{c,h}(y_i, s_j)``."""

    y_coords: np.ndarray  # shape (N_y, 2), base points y_i on Gamma
    s_grid: np.ndarray  # shape (N_s,), nominal depths s_j
    s_eff: np.ndarray  # shape (N_s,), shifted depths s_j + 0.5 * h
    h: float  # wave-cap height
    alpha: float  # Tikhonov regularization parameter
    coords: np.ndarray  # shape (N_y, N_s, 2), Phi_{c,h}(y_i, s_j)
    volumes: np.ndarray  # shape (N_y, N_s), B(psi_{i,j}, 1)
    valid_mask: np.ndarray  # shape (N_y, N_s), bool (positive volume & finite coords)
    solve_info: dict[str, Any]  # iteration counts, residuals, timing


def _count_positional_params(fn: Callable[..., Any]) -> int:
    """Count required/optional positional arguments accepted by ``fn``."""
    sig = inspect.signature(fn)
    count = 0
    for p in sig.parameters.values():
        if p.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            count += 1
        elif p.kind == inspect.Parameter.VAR_POSITIONAL:
            return -1
    return count


def _build_distance_fns(
    distance_provider: (
        BoundaryDistanceProvider
        | BoundaryDistanceLookup
        | Callable[[np.ndarray, np.ndarray], np.ndarray]
    ),
    space: SpatialBasisProtocol,
    y_coords_nd: np.ndarray,
    gdim: int = 2,
) -> list[PointDistanceFn]:
    """Normalize an oracle-free ``distance_provider`` into per-``y_i`` ``PointDistanceFn`` callables."""
    if isinstance(distance_provider, TravelTimeOracle):
        raise TypeError(
            "Do not pass a ground-truth TravelTimeOracle directly into "
            "reconstruct_coordinate_transform (Stage 4 inverse-crime guard). "
            "Pass a BoundaryDistanceProvider callable (e.g. make_first_arrival_provider(...), "
            "or oracle_boundary_distance_provider(...) for verification only)."
        )

    if isinstance(distance_provider, BoundaryDistanceLookup):
        return [distance_provider.distance_from(y_i) for y_i in y_coords_nd]

    if not callable(distance_provider):
        raise TypeError(
            f"distance_provider must be callable or BoundaryDistanceLookup, got {type(distance_provider).__name__}."
        )

    n_pos = _count_positional_params(distance_provider)
    if n_pos == 2:
        fns: list[PointDistanceFn] = []
        for y_i in y_coords_nd:
            y_copy = y_i.copy()

            def _eval_two_arg(x: np.ndarray, anchor: np.ndarray = y_copy, _d: int = gdim) -> np.ndarray:
                pts = _coords_3xM_to_Mx2(x, gdim=_d)
                return np.asarray(distance_provider(anchor, pts), dtype=np.float64).reshape(-1)  # type: ignore[misc]

            fns.append(_eval_two_arg)
        return fns

    # Default: 1-arg BoundaryDistanceProvider (pts_gamma -> D_gamma) matching make_first_arrival_provider
    lookup = BoundaryDistanceLookup.from_provider(
        np.asarray(space.dof_coords[:, :gdim], dtype=np.float64),
        distance_provider,  # type: ignore[arg-type]
        is_exact_metric=False,
    )
    return [lookup.distance_from(y_i) for y_i in y_coords_nd]


def _solve_depth_slab_schur(
    K_tilde: np.ndarray,
    G_csc: sp.csc_matrix,
    Q_full: np.ndarray,
    active_1: np.ndarray,
    ray_deltas: list[np.ndarray],
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact depth-slab Schur complement evaluation for all rays sharing slab ``active_1``.

    Given ``Q_full`` of shape ``(N, 1 + gdim)`` with column 0 equal to ``q_one`` (``= b``) and
    columns ``1..gdim`` equal to ``q_{x^k}``, computes ``diff_vals[i, :] = Q^T (f_2^{(i)} - f_1)``
    for each ray bump ``delta_i = I_2^{(i)} \\ I_1`` via ONE Cholesky factorization of ``A_{11}``
    and ONE BLAS3 triangular solve on the union ``U = union_i delta_i``.

    Returns ``(diff_vals, converged_arr, iters_arr)`` of shapes ``(n_rays, 1 + gdim)``,
    ``(n_rays,)``, and ``(n_rays,)``.
    """
    n_rays = len(ray_deltas)
    n_cols = int(Q_full.shape[1])
    diff_vals = np.zeros((n_rays, n_cols), dtype=np.float64)
    conv_arr = np.ones(n_rays, dtype=bool)
    iters_arr = np.ones(n_rays, dtype=np.int32)

    nonempty = [d for d in ray_deltas if d.size > 0]
    if not nonempty:
        iters_arr[:] = 0
        return diff_vals, conv_arr, iters_arr

    U = np.unique(np.concatenate(nonempty)).astype(np.int64)
    u_size = int(U.size)
    m = int(active_1.size)

    # Assemble A_UU = K[U, U] + alpha * G[U, U]
    A_UU = np.array(K_tilde[np.ix_(U, U)], dtype=np.float64, copy=True)
    G_UU = G_csc[U, :][:, U].tocoo()
    A_UU[G_UU.row, G_UU.col] += float(alpha) * G_UU.data

    if m > 0:
        A_11 = np.array(K_tilde[np.ix_(active_1, active_1)], dtype=np.float64, copy=True)
        G_11 = G_csc[active_1, :][:, active_1].tocoo()
        A_11[G_11.row, G_11.col] += float(alpha) * G_11.data
        L_11, _low = scipy.linalg.cho_factor(A_11, lower=True, overwrite_a=True, check_finite=False)

        A_1U = np.array(K_tilde[np.ix_(active_1, U)], dtype=np.float64, copy=True)
        G_1U = G_csc[active_1, :][:, U].tocoo()
        A_1U[G_1U.row, G_1U.col] += float(alpha) * G_1U.data

        Z_U = scipy.linalg.solve_triangular(L_11, A_1U, lower=True, check_finite=False)
        S_U = A_UU - Z_U.T @ Z_U
        S_U = 0.5 * (S_U + S_U.T)

        Q_1 = scipy.linalg.cho_solve((L_11, True), Q_full[active_1, :], check_finite=False)
        Q_tilde_U = Q_full[U, :] - A_1U.T @ Q_1
    else:
        S_U = 0.5 * (A_UU + A_UU.T)
        Q_tilde_U = np.array(Q_full[U, :], dtype=np.float64, copy=True)

    b_tilde_U = Q_tilde_U[:, 0]

    # Deduplicate identical ray bumps within this depth
    bump_cache: dict[bytes, tuple[np.ndarray, bool]] = {}
    for i, delta_i in enumerate(ray_deltas):
        if delta_i.size == 0:
            iters_arr[i] = 0
            continue
        key = delta_i.tobytes()
        cached = bump_cache.get(key)
        if cached is None:
            loc = np.searchsorted(U, delta_i)
            S_r = np.ascontiguousarray(S_U[np.ix_(loc, loc)], dtype=np.float64)
            try:
                L_r = scipy.linalg.cho_factor(S_r, lower=True, overwrite_a=True, check_finite=False)
                f_d = scipy.linalg.cho_solve(L_r, b_tilde_U[loc], check_finite=False)
                vals_i = np.asarray(Q_tilde_U[loc, :].T @ f_d, dtype=np.float64)
                ok = bool(np.all(np.isfinite(vals_i)))
            except scipy.linalg.LinAlgError:
                vals_i = np.zeros(n_cols, dtype=np.float64)
                ok = False
            cached = (vals_i, ok)
            bump_cache[key] = cached
        diff_vals[i, :] = cached[0]
        conv_arr[i] = cached[1]

    return diff_vals, conv_arr, iters_arr


def _worker_env_single_thread() -> dict[str, str]:
    env = dict(os.environ)
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[var] = "1"
    return env


def reconstruct_coordinate_transform(
    space: SpatialBasisProtocol,
    dataset: TraceDataset,
    K_tilde: np.ndarray | ConnectingLinearOperator,
    G: sp.spmatrix,
    functionals: HarmonicFunctionalVectors,
    distance_provider: (
        BoundaryDistanceProvider
        | BoundaryDistanceLookup
        | Callable[[np.ndarray, np.ndarray], np.ndarray]
    ),
    y_coords: np.ndarray,
    s_grid: np.ndarray,
    h: float,
    alpha: float,
    *,
    solver: str = "direct",
    preconditioner: str = "gram_lu",
    support_mode: str = "nodal",
    rtol: float = 1e-10,
    maxiter: int = 2000,
    vol_tol: float | None = None,
    n_workers: int = 1,
    alpha_floor: float | None = None,
    use_slab_schur: bool = True,
) -> CoordinateTransformResult:
    """Reconstruct ``Phi_{c,h}(y_i, s_j)`` (in 2D or 3D) via cached depth-only solves and wave-cap differences.

    When ``use_slab_schur=True`` (default) with ``solver='direct'`` and dense ``K_tilde``, exploits
    the exact algebraic depth-slab Schur complement reduction (one Cholesky factorization per depth
    ``s_j`` instead of ``N_y`` factorizations per depth), yielding machine-precision identical results
    with a 30x-200x speedup in 2D/3D.
    """
    t0 = time.perf_counter()

    if dataset.pde_form != "non_divergence":
        raise ValueError(
            f"reconstruct_coordinate_transform requires dataset.pde_form == 'non_divergence', "
            f"got {dataset.pde_form!r}."
        )
    h_val = float(h)
    alpha_val = float(alpha)
    if h_val <= 0.0:
        raise ValueError(f"Wave-cap height h must be > 0, got {h_val}.")
    if alpha_val <= 0.0:
        raise ValueError(f"Regularization parameter alpha must be > 0, got {alpha_val}.")
    if n_workers < 1:
        raise ValueError(f"n_workers must be >= 1, got {n_workers}.")

    gdim = int(functionals.gdim)
    y_arr = np.asarray(y_coords, dtype=np.float64)
    if y_arr.ndim == 1:
        y_arr = y_arr.reshape(1, -1)
    if y_arr.ndim != 2 or y_arr.shape[1] < gdim:
        raise ValueError(
            f"Expected y_coords of shape (N_y, >= {gdim}) for gdim={gdim}, got {y_arr.shape}."
        )
    y_nd = np.ascontiguousarray(y_arr[:, :gdim], dtype=np.float64)

    s_arr = np.asarray(s_grid, dtype=np.float64).reshape(-1)
    if s_arr.size == 0:
        raise ValueError("s_grid must be non-empty.")
    if float(np.min(s_arr)) < 0.0:
        raise ValueError(f"s_grid must be non-negative, got min={float(np.min(s_arr))}.")
    if float(np.max(s_arr)) + h_val >= float(dataset.T) - 1e-12:
        raise ValueError(
            f"Require max(s_grid) + h < T, got max(s_grid)={float(np.max(s_arr)):.6g}, "
            f"h={h_val:.6g}, T={dataset.T:.6g}."
        )

    dist_fns = _build_distance_fns(distance_provider, space, y_nd, gdim=gdim)

    basis = dataset.basis
    T = float(dataset.T)
    n_y = int(y_nd.shape[0])
    n_s = int(s_arr.size)
    G_csc = G.tocsc()

    q_one = np.asarray(functionals.q_one, dtype=np.float64).reshape(-1)
    q_coords = np.asarray(functionals.q_coords, dtype=np.float64)  # (gdim, N)
    Q_full = np.ascontiguousarray(np.vstack([q_one[None, :], q_coords]).T, dtype=np.float64)  # (N, 1 + gdim)

    # Precompute slab active sets active_1[j] and cap active sets active_2[i][j]
    slab_masks: list[np.ndarray] = []
    for j in range(n_s):
        tau_1 = make_tau_slab(float(s_arr[j]), T)
        slab_masks.append(compute_support_mask(basis, space, tau_1, support_mode=support_mode))  # type: ignore[arg-type]

    cap_masks: list[list[np.ndarray]] = [[np.empty(0, dtype=np.int64)] * n_s for _ in range(n_y)]
    all_superset = True
    for i in range(n_y):
        y_i = y_nd[i]
        d_fn = dist_fns[i]
        for j in range(n_s):
            tau_2 = make_tau_cap(y_i, float(s_arr[j]), h_val, d_fn, T, is_exact_cap_profile=False)
            act2 = compute_support_mask(basis, space, tau_2, support_mode=support_mode)  # type: ignore[arg-type]
            cap_masks[i][j] = act2
            if all_superset:
                act1 = slab_masks[j]
                if act1.size > act2.size:
                    all_superset = False
                elif act1.size > 0:
                    pos = np.searchsorted(act2, act1)
                    if not (np.all(pos < act2.size) and np.array_equal(act2[pos], act1)):
                        all_superset = False

    can_slab_schur = (
        bool(use_slab_schur)
        and solver == "direct"
        and isinstance(K_tilde, np.ndarray)
        and all_superset
    )

    volumes = np.empty((n_y, n_s), dtype=np.float64)
    num_coords = np.empty((n_y, n_s, gdim), dtype=np.float64)
    cap_converged = np.ones((n_y, n_s), dtype=bool)
    cap_iters = np.ones((n_y, n_s), dtype=np.int32)
    slab_iters: list[int] = [1] * n_s
    t_slab = 0.0
    n_unique = 0
    n_workers_used = 1

    if can_slab_schur:
        assert isinstance(K_tilde, np.ndarray)
        t_cap0 = time.perf_counter()
        depth_tasks: list[tuple[int, np.ndarray, list[np.ndarray]]] = []
        unique_keys: set[bytes] = set()
        for j in range(n_s):
            act1 = slab_masks[j]
            deltas_j: list[np.ndarray] = []
            for i in range(n_y):
                d_ij = np.setdiff1d(cap_masks[i][j], act1, assume_unique=True)
                deltas_j.append(d_ij)
                if d_ij.size > 0:
                    unique_keys.add(cap_masks[i][j].tobytes())
            depth_tasks.append((j, act1, deltas_j))
        n_unique = len(unique_keys)

        use_parallel = n_workers > 1 and n_s > 1
        if use_parallel:
            eff_workers = min(int(n_workers), n_s)
            n_workers_used = eff_workers
            base_tmp = "/dev/shm" if os.access("/dev/shm", os.W_OK) else None
            worker_env = _worker_env_single_thread()
            buckets: list[list[tuple[int, np.ndarray, list[np.ndarray]]]] = [[] for _ in range(eff_workers)]
            # Distribute depths round-robin from deepest to shallowest for even load balancing
            for pos_k, item in enumerate(reversed(depth_tasks)):
                buckets[pos_k % eff_workers].append(item)

            with tempfile.TemporaryDirectory(prefix="bcm_coord_schur_", dir=base_tmp) as tmpdir:
                tmp = Path(tmpdir)
                k_npy = tmp / "K_tilde.npy"
                np.save(k_npy, np.ascontiguousarray(K_tilde, dtype=np.float64))

                def _run_schur_worker(
                    w_idx: int, chunk: list[tuple[int, np.ndarray, list[np.ndarray]]]
                ) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
                    task_pkl = tmp / f"task_{w_idx}.pkl"
                    out_pkl = tmp / f"out_{w_idx}.pkl"
                    payload = {
                        "mode": "slab_schur",
                        "k_npy_path": str(k_npy),
                        "G_csc": G_csc,
                        "Q_full": Q_full,
                        "alpha": alpha_val,
                        "depth_tasks": chunk,
                    }
                    with task_pkl.open("wb") as fh:
                        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
                    proc = subprocess.run(
                        [sys.executable, "-m", "bcm.inversion._coord_worker", str(task_pkl), str(out_pkl)],
                        env=worker_env,
                        capture_output=True,
                        text=True,
                    )
                    if proc.returncode != 0:
                        raise RuntimeError(
                            f"Coordinate-transform Schur worker {w_idx} failed (exit {proc.returncode}):\n"
                            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                        )
                    with out_pkl.open("rb") as fh:
                        return pickle.load(fh)

                with concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers) as pool:
                    futures = [
                        pool.submit(_run_schur_worker, wi, bkt)
                        for wi, bkt in enumerate(buckets)
                        if bkt
                    ]
                    for fut in futures:
                        part = fut.result()
                        for j_idx, (dvals, c_arr, i_arr) in part.items():
                            volumes[:, j_idx] = dvals[:, 0]
                            num_coords[:, j_idx, :] = dvals[:, 1:]
                            cap_converged[:, j_idx] = c_arr
                            cap_iters[:, j_idx] = i_arr
        else:
            for j_idx, act1, deltas_j in depth_tasks:
                dvals, c_arr, i_arr = _solve_depth_slab_schur(
                    K_tilde, G_csc, Q_full, act1, deltas_j, alpha_val
                )
                volumes[:, j_idx] = dvals[:, 0]
                num_coords[:, j_idx, :] = dvals[:, 1:]
                cap_converged[:, j_idx] = c_arr
                cap_iters[:, j_idx] = i_arr
        t_cap = time.perf_counter() - t_cap0
    else:
        # General fallback path (CG, matrix-free ConnectingLinearOperator, or non-monotone masks)
        mask_scalars: dict[bytes, tuple[np.ndarray, int, bool]] = {}
        v1 = np.empty(n_s, dtype=np.float64)
        n1_coords = np.empty((n_s, gdim), dtype=np.float64)
        slab_converged = np.ones(n_s, dtype=bool)
        slab_iters = []

        t_slab0 = time.perf_counter()
        for j in range(n_s):
            active_1 = slab_masks[j]
            key = active_1.tobytes()
            cached = mask_scalars.get(key)
            if cached is None:
                res_1 = solve_control_problem(
                    K_tilde=K_tilde,
                    G=G_csc,
                    b=q_one,
                    active_indices=active_1,
                    alpha=alpha_val,
                    solver=solver,
                    preconditioner=preconditioner,
                    rtol=rtol,
                    maxiter=maxiter,
                    compute_residual=False,
                    alpha_floor=alpha_floor,
                )
                if active_1.size == 0:
                    vals_1 = np.zeros(1 + gdim, dtype=np.float64)
                    cached = (vals_1, 0, True)
                else:
                    vals_1 = np.asarray(Q_full[active_1, :].T @ res_1.f_active, dtype=np.float64)
                    cached = (vals_1, int(res_1.n_iters), bool(res_1.converged))
                mask_scalars[key] = cached
            v1[j] = float(cached[0][0])
            n1_coords[j, :] = cached[0][1:]
            slab_converged[j] = cached[2]
            slab_iters.append(cached[1])
        t_slab = time.perf_counter() - t_slab0

        grid_keys: list[list[bytes]] = [[b""] * n_s for _ in range(n_y)]
        unique_to_solve: list[tuple[int, np.ndarray]] = []
        key_to_id: dict[bytes, int] = {}
        id_to_key: dict[int, bytes] = {}
        for i in range(n_y):
            for j in range(n_s):
                active_2 = cap_masks[i][j]
                key = active_2.tobytes()
                grid_keys[i][j] = key
                if key not in mask_scalars and key not in key_to_id:
                    mid = len(unique_to_solve)
                    key_to_id[key] = mid
                    id_to_key[mid] = key
                    unique_to_solve.append((mid, active_2))

        t_cap0 = time.perf_counter()
        n_unique = len(unique_to_solve)
        use_parallel = n_workers > 1 and n_unique > 1 and isinstance(K_tilde, np.ndarray)

        if use_parallel:
            assert isinstance(K_tilde, np.ndarray)
            eff_workers = min(int(n_workers), n_unique)
            n_workers_used = eff_workers
            base_tmp = "/dev/shm" if os.access("/dev/shm", os.W_OK) else None
            worker_env = _worker_env_single_thread()
            buckets_m: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(eff_workers)]
            for k_pos, item in enumerate(unique_to_solve):
                buckets_m[k_pos % eff_workers].append(item)

            with tempfile.TemporaryDirectory(prefix="bcm_coord_", dir=base_tmp) as tmpdir:
                tmp = Path(tmpdir)
                k_npy = tmp / "K_tilde.npy"
                np.save(k_npy, np.ascontiguousarray(K_tilde, dtype=np.float64))

                def _run_worker(w_idx: int, chunk: list[tuple[int, np.ndarray]]) -> dict[int, tuple[np.ndarray, int, bool]]:
                    task_pkl = tmp / f"task_{w_idx}.pkl"
                    out_pkl = tmp / f"out_{w_idx}.pkl"
                    payload = {
                        "mode": "per_mask",
                        "k_npy_path": str(k_npy),
                        "G_csc": G_csc,
                        "Q_full": Q_full,
                        "alpha": alpha_val,
                        "solver": solver,
                        "preconditioner": preconditioner,
                        "rtol": rtol,
                        "maxiter": maxiter,
                        "alpha_floor": alpha_floor,
                        "unique_tasks": chunk,
                    }
                    with task_pkl.open("wb") as fh:
                        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
                    proc = subprocess.run(
                        [sys.executable, "-m", "bcm.inversion._coord_worker", str(task_pkl), str(out_pkl)],
                        env=worker_env,
                        capture_output=True,
                        text=True,
                    )
                    if proc.returncode != 0:
                        raise RuntimeError(
                            f"Coordinate-transform worker {w_idx} failed (exit {proc.returncode}):\n"
                            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                        )
                    with out_pkl.open("rb") as fh:
                        return pickle.load(fh)

                with concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers) as pool:
                    futures = [pool.submit(_run_worker, wi, bkt) for wi, bkt in enumerate(buckets_m) if bkt]
                    for fut in futures:
                        part = fut.result()
                        for mid, vals in part.items():
                            mask_scalars[id_to_key[mid]] = vals
        else:
            for _mid, active_2 in unique_to_solve:
                key = active_2.tobytes()
                res_2 = solve_control_problem(
                    K_tilde=K_tilde,
                    G=G_csc,
                    b=q_one,
                    active_indices=active_2,
                    alpha=alpha_val,
                    solver=solver,
                    preconditioner=preconditioner,
                    rtol=rtol,
                    maxiter=maxiter,
                    compute_residual=False,
                    alpha_floor=alpha_floor,
                )
                if active_2.size == 0:
                    mask_scalars[key] = (np.zeros(1 + gdim, dtype=np.float64), 0, True)
                else:
                    vals_2 = np.asarray(Q_full[active_2, :].T @ res_2.f_active, dtype=np.float64)
                    mask_scalars[key] = (vals_2, int(res_2.n_iters), bool(res_2.converged))
        t_cap = time.perf_counter() - t_cap0

        for i in range(n_y):
            for j in range(n_s):
                vals_2, it_2, conv_2 = mask_scalars[grid_keys[i][j]]
                volumes[i, j] = float(vals_2[0]) - v1[j]
                num_coords[i, j, :] = vals_2[1:] - n1_coords[j, :]
                cap_converged[i, j] = conv_2 and slab_converged[j]
                cap_iters[i, j] = it_2

    pos_vols = volumes[volumes > 0.0]
    if vol_tol is not None:
        eff_vol_tol = float(vol_tol)
    elif pos_vols.size > 0:
        eff_vol_tol = 1e-8 * float(np.nanmedian(pos_vols))
    else:
        eff_vol_tol = 1e-12

    coords = np.full((n_y, n_s, gdim), np.nan, dtype=np.float64)
    valid = (volumes > eff_vol_tol) & cap_converged
    if np.any(valid):
        coords[valid, :] = num_coords[valid, :] / volumes[valid, None]
    valid_mask = valid & np.all(np.isfinite(coords), axis=2)
    coords[~valid_mask, :] = np.nan

    total_time = time.perf_counter() - t0
    solve_info: dict[str, Any] = {
        "gdim": gdim,
        "n_y": n_y,
        "n_s": n_s,
        "n_slab_solves": n_s,
        "n_cap_grid_points": n_y * n_s,
        "n_unique_cap_solves": n_unique,
        "n_valid": int(np.sum(valid_mask)),
        "vol_tol_used": float(eff_vol_tol),
        "slab_iters": np.asarray(slab_iters, dtype=np.int32),
        "cap_iters": cap_iters,
        "all_converged": bool(np.all(cap_converged)),
        "slab_time": float(t_slab),
        "cap_time": float(t_cap),
        "total_time": float(total_time),
        "n_workers_used": int(n_workers_used),
        "solver": solver,
        "support_mode": support_mode,
        "used_slab_schur": bool(can_slab_schur),
    }

    return CoordinateTransformResult(
        y_coords=y_nd,
        s_grid=s_arr.copy(),
        s_eff=s_arr + 0.5 * h_val,
        h=h_val,
        alpha=alpha_val,
        coords=coords,
        volumes=volumes,
        valid_mask=valid_mask,
        solve_info=solve_info,
    )
