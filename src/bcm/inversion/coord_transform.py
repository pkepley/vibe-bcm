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
    y_coords_2d: np.ndarray,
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
        return [distance_provider.distance_from(y_i) for y_i in y_coords_2d]

    if not callable(distance_provider):
        raise TypeError(
            f"distance_provider must be callable or BoundaryDistanceLookup, got {type(distance_provider).__name__}."
        )

    n_pos = _count_positional_params(distance_provider)
    if n_pos == 2:
        fns: list[PointDistanceFn] = []
        for y_i in y_coords_2d:
            y_copy = y_i.copy()

            def _eval_two_arg(x: np.ndarray, anchor: np.ndarray = y_copy) -> np.ndarray:
                pts = _coords_3xM_to_Mx2(x, gdim=2)
                return np.asarray(distance_provider(anchor, pts), dtype=np.float64).reshape(-1)  # type: ignore[misc]

            fns.append(_eval_two_arg)
        return fns

    # Default: 1-arg BoundaryDistanceProvider (pts_gamma -> D_gamma) matching make_first_arrival_provider
    lookup = BoundaryDistanceLookup.from_provider(
        np.asarray(space.dof_coords[:, :2], dtype=np.float64),
        distance_provider,  # type: ignore[arg-type]
        is_exact_metric=False,
    )
    return [lookup.distance_from(y_i) for y_i in y_coords_2d]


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
    support_mode: str = "strict",
    rtol: float = 1e-10,
    maxiter: int = 2000,
    vol_tol: float | None = None,
    n_workers: int = 1,
    alpha_floor: float | None = None,
) -> CoordinateTransformResult:
    """Reconstruct ``Phi_{c,h}(y_i, s_j)`` via cached depth-only solves and wave-cap differences.

    For each ``(y_i, s_j)``, solves ``(K_{tau_m} + alpha G_{tau_m}) f_{alpha, m} = b_{tau_m}`` for
    ``tau_1 = s_j 1_Gamma`` (cached once per ``s_j``) and ``tau_2 = max(tau_{y_i}^{s_j + h}, s_j)``,
    forming ``psi_{i,j} = f_{alpha, 2} - f_{alpha, 1}`` and evaluating
    ``Phi_{c,h}^{(k)}(y_i, s_j) = B(psi_{i,j}, x^k) / B(psi_{i,j}, 1)``.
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

    y_arr = np.asarray(y_coords, dtype=np.float64)
    if y_arr.ndim == 1:
        y_arr = y_arr.reshape(1, -1)
    if y_arr.ndim != 2 or y_arr.shape[1] < 2:
        raise ValueError(f"Expected y_coords of shape (N_y, 2) or (N_y, 3), got {y_arr.shape}.")
    y_2d = np.ascontiguousarray(y_arr[:, :2], dtype=np.float64)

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

    dist_fns = _build_distance_fns(distance_provider, space, y_2d)

    basis = dataset.basis
    T = float(dataset.T)
    n_y = int(y_2d.shape[0])
    n_s = int(s_arr.size)
    G_csc = G.tocsc()

    q_one = np.asarray(functionals.q_one, dtype=np.float64).reshape(-1)
    q_x1 = np.asarray(functionals.q_x1, dtype=np.float64).reshape(-1)
    q_x2 = np.asarray(functionals.q_x2, dtype=np.float64).reshape(-1)

    # 1. Precompute depth-only slab solves once per s_j (deduplicated by active mask)
    mask_scalars: dict[bytes, tuple[float, float, float, int, bool]] = {}
    v1 = np.empty(n_s, dtype=np.float64)
    n1_1 = np.empty(n_s, dtype=np.float64)
    n1_2 = np.empty(n_s, dtype=np.float64)
    slab_converged = np.ones(n_s, dtype=bool)
    slab_iters: list[int] = []

    t_slab0 = time.perf_counter()
    for j in range(n_s):
        tau_1 = make_tau_slab(float(s_arr[j]), T)
        active_1 = compute_support_mask(basis, space, tau_1, support_mode=support_mode)  # type: ignore[arg-type]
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
                cached = (0.0, 0.0, 0.0, 0, True)
            else:
                f_act = res_1.f_active
                cached = (
                    float(np.dot(q_one[active_1], f_act)),
                    float(np.dot(q_x1[active_1], f_act)),
                    float(np.dot(q_x2[active_1], f_act)),
                    int(res_1.n_iters),
                    bool(res_1.converged),
                )
            mask_scalars[key] = cached
        v1[j], n1_1[j], n1_2[j], it_1, conv_1 = cached
        slab_converged[j] = conv_1
        slab_iters.append(it_1)
    t_slab = time.perf_counter() - t_slab0

    # 2. Build all (i, j) wave-cap support masks and deduplicate unique solves
    grid_keys: list[list[bytes]] = [[b""] * n_s for _ in range(n_y)]
    unique_to_solve: list[tuple[int, np.ndarray]] = []
    key_to_id: dict[bytes, int] = {}
    id_to_key: dict[int, bytes] = {}

    for i in range(n_y):
        y_i = y_2d[i]
        d_fn = dist_fns[i]
        for j in range(n_s):
            tau_2 = make_tau_cap(y_i, float(s_arr[j]), h_val, d_fn, T, is_exact_cap_profile=False)
            active_2 = compute_support_mask(basis, space, tau_2, support_mode=support_mode)  # type: ignore[arg-type]
            key = active_2.tobytes()
            grid_keys[i][j] = key
            if key not in mask_scalars and key not in key_to_id:
                mid = len(unique_to_solve)
                key_to_id[key] = mid
                id_to_key[mid] = key
                unique_to_solve.append((mid, active_2))

    # 3. Solve unique wave-cap masks (serial or parallel subprocess workers sharing mmap K_tilde)
    t_cap0 = time.perf_counter()
    n_unique = len(unique_to_solve)
    use_parallel = n_workers > 1 and n_unique > 1 and isinstance(K_tilde, np.ndarray)

    if use_parallel:
        assert isinstance(K_tilde, np.ndarray)
        eff_workers = min(int(n_workers), n_unique)
        base_tmp = "/dev/shm" if os.access("/dev/shm", os.W_OK) else None
        worker_env = _worker_env_single_thread()
        # Distribute unique tasks round-robin so varying active-set sizes load-balance evenly
        buckets: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(eff_workers)]
        for k_pos, item in enumerate(unique_to_solve):
            buckets[k_pos % eff_workers].append(item)

        with tempfile.TemporaryDirectory(prefix="bcm_coord_", dir=base_tmp) as tmpdir:
            tmp = Path(tmpdir)
            k_npy = tmp / "K_tilde.npy"
            np.save(k_npy, np.ascontiguousarray(K_tilde, dtype=np.float64))

            def _run_worker(w_idx: int, chunk: list[tuple[int, np.ndarray]]) -> dict[int, tuple[float, float, float, int, bool]]:
                task_pkl = tmp / f"task_{w_idx}.pkl"
                out_pkl = tmp / f"out_{w_idx}.pkl"
                payload = {
                    "k_npy_path": str(k_npy),
                    "G_csc": G_csc,
                    "q_one": q_one,
                    "q_x1": q_x1,
                    "q_x2": q_x2,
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
                futures = [pool.submit(_run_worker, wi, bkt) for wi, bkt in enumerate(buckets) if bkt]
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
                mask_scalars[key] = (0.0, 0.0, 0.0, 0, True)
            else:
                f_act = res_2.f_active
                mask_scalars[key] = (
                    float(np.dot(q_one[active_2], f_act)),
                    float(np.dot(q_x1[active_2], f_act)),
                    float(np.dot(q_x2[active_2], f_act)),
                    int(res_2.n_iters),
                    bool(res_2.converged),
                )
    t_cap = time.perf_counter() - t_cap0

    # 4. Assemble volumes, harmonic averages, and validity mask
    volumes = np.empty((n_y, n_s), dtype=np.float64)
    num_x1 = np.empty((n_y, n_s), dtype=np.float64)
    num_x2 = np.empty((n_y, n_s), dtype=np.float64)
    cap_converged = np.empty((n_y, n_s), dtype=bool)
    cap_iters = np.empty((n_y, n_s), dtype=np.int32)

    for i in range(n_y):
        for j in range(n_s):
            v2, n2_1, n2_2, it_2, conv_2 = mask_scalars[grid_keys[i][j]]
            volumes[i, j] = v2 - v1[j]
            num_x1[i, j] = n2_1 - n1_1[j]
            num_x2[i, j] = n2_2 - n1_2[j]
            cap_converged[i, j] = conv_2 and slab_converged[j]
            cap_iters[i, j] = it_2

    pos_vols = volumes[volumes > 0.0]
    if vol_tol is not None:
        eff_vol_tol = float(vol_tol)
    elif pos_vols.size > 0:
        eff_vol_tol = 1e-8 * float(np.nanmedian(pos_vols))
    else:
        eff_vol_tol = 1e-12

    coords = np.full((n_y, n_s, 2), np.nan, dtype=np.float64)
    valid = (volumes > eff_vol_tol) & cap_converged
    if np.any(valid):
        coords[valid, 0] = num_x1[valid] / volumes[valid]
        coords[valid, 1] = num_x2[valid] / volumes[valid]
    valid_mask = valid & np.all(np.isfinite(coords), axis=2)
    coords[~valid_mask, :] = np.nan

    total_time = time.perf_counter() - t0
    solve_info: dict[str, Any] = {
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
        "n_workers_used": int(min(n_workers, n_unique)) if use_parallel else 1,
        "solver": solver,
        "support_mode": support_mode,
    }

    return CoordinateTransformResult(
        y_coords=y_2d,
        s_grid=s_arr.copy(),
        s_eff=s_arr + 0.5 * h_val,
        h=h_val,
        alpha=alpha_val,
        coords=coords,
        volumes=volumes,
        valid_mask=valid_mask,
        solve_info=solve_info,
    )
