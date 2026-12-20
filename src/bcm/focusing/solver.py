"""Two-stage KKLO artificial point source focusing solver."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Literal
import warnings

import numpy as np
import scipy.linalg
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from bcm.bdf.tau_profiles import (
    BoundaryDistanceLookup,
    make_tau_cap,
    make_tau_local_cap,
    make_tau_slab,
)
from bcm.boundary_basis import SpatialBasisProtocol
from bcm.connecting import ConnectingLinearOperator
from bcm.control import compute_support_mask, solve_control_problem
from bcm.focusing.operators import apply_cross_connecting_rhs
from bcm.focusing.spaces import FocusingTemporalSpace
from bcm.temporal import CubicBSplineBasis, RecordingGrid
from bcm.validation import check_generalized_spectrum


@dataclass
class FocusingResult:
    """Result of the two-stage KKLO artificial point source focusing solve."""

    f_full: np.ndarray
    a_y: np.ndarray
    psi_alpha: np.ndarray
    vol_stage1: float
    vol_stage2: float
    alpha: float
    beta: float
    active_1: np.ndarray
    active_2: np.ndarray
    stage1_info: dict[str, Any]
    stage2_info: dict[str, Any]

    @property
    def f_flat(self) -> np.ndarray:
        """Flattened row-major view of ``f_full``."""
        return self.f_full.reshape(-1)


def _resolve_cap_slab_and_height(
    t_hat: float,
    h_time: float,
    T: float,
    cap_alignment: Literal["kklo", "centered"],
) -> tuple[float, float]:
    """Compute ``(s, h)`` for ``N_1 = M(Gamma, s)`` and ``N_2 = N_1 u M(Gamma_k, s + h)``."""
    t_val = float(t_hat)
    h_val = float(h_time)
    if t_val <= 0.0:
        raise ValueError(f"t_hat must be > 0, got {t_hat}.")
    if h_val <= 0.0:
        raise ValueError(f"h_time must be > 0, got {h_time}.")

    if cap_alignment == "kklo":
        s = t_val - h_val
        h = h_val
    elif cap_alignment == "centered":
        s = t_val - 0.5 * h_val
        h = h_val
    else:
        raise ValueError(
            f"Unsupported cap_alignment {cap_alignment!r}; expected 'kklo' or 'centered'."
        )

    if s < -1e-12:
        raise ValueError(
            f"Cap slab depth s={s:.6g} is negative for t_hat={t_val}, h_time={h_val}, "
            f"cap_alignment={cap_alignment!r}."
        )
    s = max(0.0, s)
    if s + h > float(T) + 1e-12:
        raise ValueError(
            f"Cap peak depth s + h = {s + h:.6g} exceeds horizon T={T:.6g} "
            f"(t_hat={t_val}, h_time={h_val}, cap_alignment={cap_alignment!r})."
        )
    return s, h


def build_metric_free_cap_indices(
    basis: CubicBSplineBasis,
    control_space: SpatialBasisProtocol,
    z_hat: np.ndarray,
    t_hat: float,
    h_time: float,
    gamma_radius: float,
    *,
    support_mode: str = "nodal",
    cap_alignment: Literal["kklo", "centered"] = "kklo",
    tol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Build Stage 1 sorted ``int64`` active indices ``(active_1, active_2)`` for KKLO's metric-free cap.

    Constructs nested support sets:
      - ``B_1 = Gamma x (T - s, T)``
      - ``B_2 = B_1 union (Gamma_k x (T - (s + h), T))``
    where ``Gamma_k = {z in Gamma : ||z - z_hat|| <= gamma_radius}``, with ``(s, h) = (t_hat - h_time, h_time)``
    for ``cap_alignment="kklo"`` (default) or ``(t_hat - 0.5 * h_time, h_time)`` for ``cap_alignment="centered"``.
    """
    if float(gamma_radius) <= 0.0:
        raise ValueError(f"gamma_radius must be > 0, got {gamma_radius}.")

    s, h = _resolve_cap_slab_and_height(t_hat, h_time, basis.T, cap_alignment)
    z_arr = np.asarray(z_hat, dtype=np.float64).reshape(-1)[:2]

    tau_1 = make_tau_slab(s=s, T=basis.T)
    tau_2 = make_tau_local_cap(
        y=z_arr,
        s=s,
        h=h,
        eps_radius=float(gamma_radius),
        T=basis.T,
    )

    active_1 = compute_support_mask(basis, control_space, tau_1, tol=tol, support_mode=support_mode)
    active_2 = compute_support_mask(basis, control_space, tau_2, tol=tol, support_mode=support_mode)

    diff = np.setdiff1d(active_2, active_1)
    if diff.size == 0:
        raise ValueError(
            f"Empty Stage 1 cap difference (active_1={active_1.size}, active_2={active_2.size}) "
            f"for z_hat={z_arr.tolist()}, t_hat={t_hat}, h_time={h_time}, "
            f"gamma_radius={gamma_radius}, support_mode={support_mode!r}. "
            f"Increase h_time (>= dt_s={basis.dt_s:.4g}) or gamma_radius, or use support_mode='nodal'."
        )
    return active_1, active_2


def build_wave_cap_indices(
    basis: CubicBSplineBasis,
    control_space: SpatialBasisProtocol,
    z_hat: np.ndarray,
    t_hat: float,
    h_time: float,
    dist_lookup: BoundaryDistanceLookup,
    *,
    support_mode: str = "centered",
    cap_alignment: Literal["kklo", "centered"] = "kklo",
    tol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Build Stage 1 sorted ``int64`` active indices ``(active_1, active_2)`` for a metric wave cap."""
    s, h = _resolve_cap_slab_and_height(t_hat, h_time, basis.T, cap_alignment)
    z_arr = np.asarray(z_hat, dtype=np.float64).reshape(-1)[:2]

    tau_1 = make_tau_slab(s=s, T=basis.T)
    tau_2 = make_tau_cap(
        y=z_arr,
        s=s,
        h=h,
        dist_from_y=dist_lookup.distance_from(z_arr),
        T=basis.T,
    )

    active_1 = compute_support_mask(basis, control_space, tau_1, tol=tol, support_mode=support_mode)
    active_2 = compute_support_mask(basis, control_space, tau_2, tol=tol, support_mode=support_mode)

    diff = np.setdiff1d(active_2, active_1)
    if diff.size == 0:
        raise ValueError(
            f"Empty Stage 1 wave-cap difference (active_1={active_1.size}, active_2={active_2.size}) "
            f"for z_hat={z_arr.tolist()}, t_hat={t_hat}, h_time={h_time}, support_mode={support_mode!r}."
        )
    return active_1, active_2


def solve_focusing_source(
    K_tilde: np.ndarray | ConnectingLinearOperator,
    G_full: sp.spmatrix,
    b_one: np.ndarray,
    E_tilde: np.ndarray,
    G_Y: sp.spmatrix,
    tspace: FocusingTemporalSpace,
    D: np.ndarray,
    basis: CubicBSplineBasis,
    grid: RecordingGrid,
    b_x: np.ndarray,
    active_1: np.ndarray,
    active_2: np.ndarray,
    *,
    alpha: float = 1e-3,
    beta: float = 1e-4,
    quadrature: str = "simpson",
    solver: Literal["cg", "direct"] = "cg",
    preconditioner: str = "gram_lu",
    rtol: float = 1e-10,
    maxiter: int = 2000,
    check_spd: bool = False,
) -> FocusingResult:
    """Execute the two-stage KKLO artificial point source focusing solve.

    Stage 1 solves the two existing constant-wave control systems on ``active_1`` and
    ``active_2`` to form ``psi_alpha = E_2 h_{alpha, 2} - E_1 h_{alpha, 1}`` with
    ``u^{psi_alpha}(T) ~ 1_{Omega_k}``.

    Stage 2 solves the SPD weak-form energy focusing system
        ``(E_tilde + K_Y + beta * G_Y) a_y = K_dt @ psi_alpha``
    and normalizes ``f = a / vol_stage1`` where ``vol_stage1 = b_one^T psi_alpha``.
    """
    alpha_f = float(alpha)
    beta_f = float(beta)
    if alpha_f <= 0.0:
        raise ValueError(f"alpha must be > 0, got {alpha}")
    if beta_f <= 0.0:
        raise ValueError(f"beta must be > 0, got {beta}")
    if solver not in ("cg", "direct"):
        raise ValueError(f"Unsupported solver {solver!r}; expected 'cg' or 'direct'.")

    n_ts = basis.n_ts
    n_xs = int(np.asarray(b_x).size)
    n_full = n_ts * n_xs
    y_flat_idx = tspace.interior_flat_indices(n_xs)
    n_y = int(y_flat_idx.size)

    E_arr = np.asarray(E_tilde, dtype=np.float64)
    if E_arr.shape != (n_y, n_y):
        raise ValueError(f"Expected E_tilde of shape ({n_y}, {n_y}), got {E_arr.shape}.")

    b_one_flat = np.asarray(b_one, dtype=np.float64).reshape(-1)
    if b_one_flat.size != n_full:
        raise ValueError(f"Expected b_one of length {n_full}, got {b_one_flat.size}.")

    # --- Stage 1: two constant-wave solves -> psi_alpha ---
    res1 = solve_control_problem(
        K_tilde=K_tilde,
        G=G_full,
        b=b_one_flat,
        active_indices=active_1,
        alpha=alpha_f,
        n_ts=n_ts,
        n_xs=n_xs,
        solver=solver,
        preconditioner=preconditioner,
        rtol=rtol,
        maxiter=maxiter,
    )
    res2 = solve_control_problem(
        K_tilde=K_tilde,
        G=G_full,
        b=b_one_flat,
        active_indices=active_2,
        alpha=alpha_f,
        n_ts=n_ts,
        n_xs=n_xs,
        solver=solver,
        preconditioner=preconditioner,
        rtol=rtol,
        maxiter=maxiter,
    )

    psi_alpha = np.ascontiguousarray(
        (res2.f_full - res1.f_full).reshape(-1), dtype=np.float64
    )
    vol_stage1 = float(np.dot(b_one_flat, psi_alpha))
    if vol_stage1 <= 0.0:
        warnings.warn(
            f"Stage 1 volume estimate vol_stage1={vol_stage1:.3e} is non-positive; "
            "check target cap masks (active_1 subset active_2) and alpha.",
            RuntimeWarning,
            stacklevel=2,
        )

    stage1_info: dict[str, Any] = {
        "vol_1": res1.volume_estimate,
        "vol_2": res2.volume_estimate,
        "converged_1": res1.converged,
        "converged_2": res2.converged,
        "n_iters_1": res1.n_iters,
        "n_iters_2": res2.n_iters,
        "rel_residual_1": res1.rel_residual,
        "rel_residual_2": res2.rel_residual,
        "solve_time": res1.solve_time + res2.solve_time,
    }

    # --- Stage 2: (E_tilde + K_Y + beta * G_Y) a_y = K_dt @ psi_alpha ---
    t_s2 = time.perf_counter()
    rhs = apply_cross_connecting_rhs(
        D, psi_alpha, basis, grid, tspace=tspace, quadrature=quadrature
    )
    rhs_norm = float(np.linalg.norm(rhs))

    G_Y_csc = G_Y.tocsc().astype(np.float64)
    is_dense_K = isinstance(K_tilde, np.ndarray)
    if is_dense_K:
        K_Y_dense = (
            K_tilde
            if tspace.is_full_space
            else np.ascontiguousarray(K_tilde[np.ix_(y_flat_idx, y_flat_idx)], dtype=np.float64)
        )
        K_Y_op: Any = None
    else:
        K_Y_dense = None
        K_Y_op = K_tilde if tspace.is_full_space else K_tilde.restricted(y_flat_idx)

    spd_beta_floor: float | None = None
    min_gen_eig: float | None = None
    if check_spd:
        if is_dense_K:
            assert K_Y_dense is not None
            spec_y = check_generalized_spectrum(E_arr + K_Y_dense, G_Y_csc)
        else:
            op_sum = spla.LinearOperator(
                (n_y, n_y),
                matvec=lambda v: E_arr @ v + K_Y_op.matvec(v),
                rmatvec=lambda v: E_arr @ v + K_Y_op.matvec(v),
                dtype=np.float64,
            )
            spec_y = check_generalized_spectrum(op_sum, G_Y_csc)
        min_gen_eig = float(spec_y.lambda_min)
        spd_beta_floor = float(spec_y.spd_alpha_floor)
        if beta_f <= spd_beta_floor:
            warnings.warn(
                f"Stage 2 beta={beta_f:.3e} <= spd_beta_floor={spd_beta_floor:.3e} "
                f"(min generalized eig={min_gen_eig:.3e}); system may be indefinite.",
                RuntimeWarning,
                stacklevel=2,
            )

    if solver == "direct":
        if not is_dense_K:
            raise ValueError("solver='direct' requires a dense K_tilde ndarray.")
        assert K_Y_dense is not None
        A_Y = np.array(E_arr + K_Y_dense, dtype=np.float64, copy=True)
        G_coo = G_Y_csc.tocoo()
        A_Y[G_coo.row, G_coo.col] += beta_f * G_coo.data
        cho = scipy.linalg.cho_factor(A_Y, lower=True, overwrite_a=True, check_finite=False)
        a_y = scipy.linalg.cho_solve(cho, rhs, check_finite=False)
        res_vec = (E_arr @ a_y) + (K_Y_dense @ a_y) + beta_f * (G_Y_csc @ a_y) - rhs
        rel_res = float(np.linalg.norm(res_vec)) / rhs_norm if rhs_norm > 0.0 else 0.0
        n_iters = 1
        converged = bool(np.all(np.isfinite(a_y)))
    else:
        if is_dense_K:
            assert K_Y_dense is not None
            EK_dense = E_arr + K_Y_dense

            def _matvec(v: np.ndarray) -> np.ndarray:
                return (EK_dense @ v) + beta_f * (G_Y_csc @ v)

        else:

            def _matvec(v: np.ndarray) -> np.ndarray:
                return (E_arr @ v) + K_Y_op.matvec(v) + beta_f * (G_Y_csc @ v)

        A_op = spla.LinearOperator((n_y, n_y), matvec=_matvec, rmatvec=_matvec, dtype=np.float64)

        M_op: spla.LinearOperator | None
        if preconditioner == "gram_lu":
            lu_gy = spla.splu((beta_f * G_Y_csc).tocsc())
            M_op = spla.LinearOperator(
                (n_y, n_y), matvec=lu_gy.solve, rmatvec=lu_gy.solve, dtype=np.float64
            )
        elif preconditioner == "jacobi":
            diag = beta_f * G_Y_csc.diagonal() + np.diag(E_arr)
            if is_dense_K:
                assert K_Y_dense is not None
                diag = diag + np.diag(K_Y_dense)
            inv_diag = 1.0 / np.maximum(diag, 1e-15)
            M_op = spla.LinearOperator(
                (n_y, n_y),
                matvec=lambda v: inv_diag * v,
                rmatvec=lambda v: inv_diag * v,
                dtype=np.float64,
            )
        elif preconditioner == "none":
            M_op = None
        else:
            raise ValueError(
                f"Unsupported preconditioner {preconditioner!r}; expected 'gram_lu', 'jacobi', or 'none'."
            )

        iter_count = 0

        def _cb(_xk: np.ndarray) -> None:
            nonlocal iter_count
            iter_count += 1

        a_y, info = spla.cg(
            A_op, rhs, rtol=rtol, atol=0.0, maxiter=maxiter, M=M_op, callback=_cb
        )
        Aa = A_op.matvec(a_y)
        res_vec = Aa - rhs
        rel_res = float(np.linalg.norm(res_vec)) / rhs_norm if rhs_norm > 0.0 else 0.0
        n_iters = iter_count
        finite_ok = bool(np.all(np.isfinite(a_y)))
        spd_ok = True if rhs_norm == 0.0 else (finite_ok and float(np.dot(a_y, Aa)) > 0.0)
        converged = (info == 0) and finite_ok and spd_ok and (rel_res <= max(1e-3, 100.0 * rtol))

    stage2_time = time.perf_counter() - t_s2

    # Stage 2 volume diagnostic: <d_t u^a(T), 1>_mu = int_0^T int_Gamma a dS dt
    vol_vec_y = np.kron(tspace.int_psi_y, np.asarray(b_x, dtype=np.float64))
    vol_stage2 = float(np.dot(vol_vec_y, a_y))

    # Embed a_y into full V_h and normalize by vol_stage1
    if tspace.is_full_space:
        a_full_flat = a_y.copy()
    else:
        a_full_flat = np.zeros(n_full, dtype=np.float64)
        a_full_flat[y_flat_idx] = a_y

    if abs(vol_stage1) > 1e-15:
        f_full = (a_full_flat / vol_stage1).reshape(n_ts, n_xs)
    else:
        f_full = a_full_flat.reshape(n_ts, n_xs)

    stage2_info: dict[str, Any] = {
        "converged": converged,
        "n_iters": n_iters,
        "rel_residual": rel_res,
        "solve_time": stage2_time,
        "spd_beta_floor": spd_beta_floor,
        "min_gen_eig": min_gen_eig,
    }

    return FocusingResult(
        f_full=np.ascontiguousarray(f_full, dtype=np.float64),
        a_y=np.ascontiguousarray(a_y, dtype=np.float64),
        psi_alpha=psi_alpha,
        vol_stage1=vol_stage1,
        vol_stage2=vol_stage2,
        alpha=alpha_f,
        beta=beta_f,
        active_1=np.asarray(active_1, dtype=np.int64),
        active_2=np.asarray(active_2, dtype=np.int64),
        stage1_info=stage1_info,
        stage2_info=stage2_info,
    )
