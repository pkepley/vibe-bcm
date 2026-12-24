"""Step 1 of exact redatuming (arXiv:1612.02383): Moving Receivers operator L."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
import warnings

import numpy as np
import scipy.linalg
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from bcm.boundary_basis import GeometricBoundaryBasis, GeometricSurfaceBasis, SpatialBasisProtocol
from bcm.redatuming.local_solver import LocalCollarPropagator
from bcm.temporal import BSplineBasis, quadrature_weights


@dataclass(frozen=True)
class CollarControlFactor:
    """Precomputed dense Cholesky factorization of ``P_tau^T K_tilde^tau P_tau + alpha P_tau^T G^tau P_tau``."""

    c_fac: np.ndarray
    lower: bool
    active_idx: np.ndarray
    n_full: int
    alpha: float

    @property
    def n_active(self) -> int:
        return int(self.active_idx.size)


def factor_collar_system(
    K_tau: np.ndarray,
    G_tau: sp.spmatrix | np.ndarray,
    active_idx: np.ndarray,
    alpha: float,
    *,
    n_full: int | None = None,
) -> CollarControlFactor:
    """Form and Cholesky-factorize ``A_reg = P_tau^T K_tau P_tau + alpha * P_tau^T G_tau P_tau``.

    Accepts either a full ``(n_full, n_full)`` connecting matrix ``K_tau`` or a pre-sliced active
    submatrix of shape ``(n_active, n_active)`` (in which case ``n_full`` is inferred from ``G_tau``).
    """
    alpha_f = float(alpha)
    if alpha_f <= 0.0:
        raise ValueError(f"Regularization parameter alpha must be > 0, got {alpha}.")
    K_arr = np.asarray(K_tau, dtype=np.float64)
    if K_arr.ndim != 2 or K_arr.shape[0] != K_arr.shape[1]:
        raise ValueError(f"Expected square dense K_tau, got shape {K_arr.shape}.")
    idx = np.asarray(active_idx, dtype=np.int64).reshape(-1)
    n_act = int(idx.size)
    n_full_eff = int(G_tau.shape[0]) if n_full is None else int(n_full)

    if n_act == 0:
        return CollarControlFactor(
            c_fac=np.empty((0, 0), dtype=np.float64),
            lower=True,
            active_idx=idx,
            n_full=n_full_eff,
            alpha=alpha_f,
        )

    if K_arr.shape[0] == n_act:
        A_reg = np.array(K_arr, dtype=np.float64, copy=True)
    elif K_arr.shape[0] == n_full_eff:
        A_reg = np.array(K_arr[np.ix_(idx, idx)], dtype=np.float64, copy=True)
    else:
        raise ValueError(
            f"K_tau shape {K_arr.shape} must match n_full={n_full_eff} or n_active={n_act}."
        )

    if sp.issparse(G_tau):
        G_sub = G_tau.tocsc()[idx, :][:, idx].tocoo()
        A_reg[G_sub.row, G_sub.col] += alpha_f * G_sub.data
    else:
        G_arr = np.asarray(G_tau, dtype=np.float64)
        A_reg += alpha_f * G_arr[np.ix_(idx, idx)]
    A_reg = 0.5 * (A_reg + A_reg.T)
    try:
        c_fac, lower = scipy.linalg.cho_factor(
            A_reg, lower=True, overwrite_a=True, check_finite=False
        )
    except scipy.linalg.LinAlgError as exc:
        raise scipy.linalg.LinAlgError(
            f"Regularized collar system P^T (K_tau + {alpha_f:.3e} * G_tau) P is not SPD "
            f"(Cholesky failed: {exc}). Increase alpha above check_generalized_spectrum(...).spd_alpha_floor "
            "or use right_unclamped=0 when recording with discrete_receivers."
        ) from exc
    return CollarControlFactor(
        c_fac=c_fac,
        lower=bool(lower),
        active_idx=idx.copy(),
        n_full=n_full_eff,
        alpha=alpha_f,
    )


def solve_collar_control(
    K_tau: np.ndarray,
    G_tau: sp.spmatrix | np.ndarray,
    active_idx: np.ndarray,
    rhs_weak: np.ndarray,
    alpha: float,
    *,
    factor: CollarControlFactor | None = None,
) -> np.ndarray:
    """Solve ``(P_tau^T K_tau P_tau + alpha P_tau^T G_tau P_tau) h_act = P_tau^T rhs_weak`` and scatter to full space.

    Accepts a single 1D RHS of length ``n_full`` (or ``n_active``) or a 2D batched RHS of shape
    ``(n_full, n_rhs)`` (or ``(n_active, n_rhs)``). Reuses ``factor`` when provided.
    """
    fac = factor if factor is not None else factor_collar_system(K_tau, G_tau, active_idx, alpha)
    idx = fac.active_idx
    n_full = fac.n_full
    n_act = fac.n_active

    b = np.asarray(rhs_weak, dtype=np.float64)
    is_1d = b.ndim == 1
    if is_1d:
        b = b.reshape(-1, 1)
    elif b.ndim != 2:
        raise ValueError(f"Expected 1D or 2D rhs_weak, got shape {b.shape}.")

    n_rhs = int(b.shape[1])
    if n_act == 0:
        out_empty = np.zeros((n_full, n_rhs), dtype=np.float64)
        return out_empty[:, 0] if is_1d else out_empty

    if b.shape[0] == n_full:
        b_act = np.ascontiguousarray(b[idx, :], dtype=np.float64)
    elif b.shape[0] == n_act:
        b_act = np.ascontiguousarray(b, dtype=np.float64)
    else:
        raise ValueError(
            f"rhs_weak first dimension {b.shape[0]} must equal n_full={n_full} or n_active={n_act}."
        )

    h_act = scipy.linalg.cho_solve((fac.c_fac, fac.lower), b_act, check_finite=False)
    h_full = np.zeros((n_full, n_rhs), dtype=np.float64)
    h_full[idx, :] = h_act
    return h_full[:, 0] if is_1d else h_full


def shift_control_coefficients(
    f_coeffs: np.ndarray,
    shift_steps: int,
    n_ts_tau: int,
    *,
    n_intervals_tau: int | None = None,
    warn_on_truncation: bool = True,
) -> np.ndarray:
    """Implement the temporal shift ``Z_{shift_steps * dt_s}`` on ``(n_ts, n_xs)`` spline coefficients.

    Maps temporal index ``i -> i + shift_steps`` with zero-padding for ``i' < shift_steps`` and
    discards indices ``i' >= n_ts_tau``. When ``n_intervals_tau`` is given and
    ``n_ts_tau < n_intervals_tau`` (i.e. ``right_unclamped < degree``), warns if nonzero splines
    whose shifted support still overlaps ``[0, tau]`` are truncated.
    """
    F = np.asarray(f_coeffs, dtype=np.float64)
    if F.ndim != 2:
        raise ValueError(f"Expected 2D f_coeffs of shape (n_ts, n_xs), got {F.shape}.")
    k = int(shift_steps)
    if k < 0:
        raise ValueError(f"shift_steps must be non-negative, got {shift_steps}.")
    n_in, n_xs = F.shape
    n_out = int(n_ts_tau)

    out = np.zeros((n_out, n_xs), dtype=np.float64)
    if k >= n_out:
        return out

    n_copy = min(n_in, n_out - k)
    out[k : k + n_copy, :] = F[:n_copy, :]

    if warn_on_truncation and n_intervals_tau is not None and n_out < int(n_intervals_tau):
        # Splines with i + k in [n_out, n_intervals_tau - 1] still overlap (0, tau) but were dropped
        i_drop_start = n_out - k
        i_drop_end = min(n_in, int(n_intervals_tau) - k)
        if i_drop_start < i_drop_end:
            dropped = F[max(0, i_drop_start) : i_drop_end, :]
            f_scale = float(np.max(np.abs(F))) if F.size > 0 else 0.0
            if dropped.size > 0 and float(np.max(np.abs(dropped))) > 1e-6 * max(1.0, f_scale):
                warnings.warn(
                    f"shift_control_coefficients truncated {dropped.shape[0]} active temporal "
                    f"spline(s) overlapping [0, tau] because n_ts_tau={n_out} < n_intervals_tau={n_intervals_tau}. "
                    "Use right_unclamped=basis.degree to avoid right-edge shift truncation.",
                    RuntimeWarning,
                    stacklevel=2,
                )
    return out


def project_boundary_source(
    f_fn: Callable[[float, np.ndarray], np.ndarray] | None = None,
    *,
    g_t: Callable[[float], float] | None = None,
    s_x: Callable[[np.ndarray], np.ndarray] | None = None,
    basis: BSplineBasis,
    control_space: SpatialBasisProtocol | Any,
    time_substeps: int = 8,
    space_quad_order: int = 6,
) -> np.ndarray:
    """Compute exact ``L^2([0, T] x Gamma)`` Galerkin projection coefficients ``f_coeffs`` of shape ``(n_ts, n_xs)``.

    Supports either a separable source ``(g_t, s_x)`` or a general callable ``f_fn(t, pts_3d) -> (M,)``.
    Solves the decoupled Kronecker Gram system ``(G_t kron G_x) f_coeffs = <f, psi_i phi_j>``.
    """
    has_sep = (g_t is not None) or (s_x is not None)
    if has_sep and (g_t is None or s_x is None):
        raise ValueError("Separable source requires both g_t and s_x.")
    if has_sep == (f_fn is not None):
        raise ValueError("Provide either f_fn or (g_t, s_x), not both.")

    n_sub = max(2, int(time_substeps))
    if n_sub % 2 != 0:
        n_sub += 1
    n_t_pts = basis.n_intervals * n_sub + 1
    t_pts = np.linspace(0.0, basis.T, n_t_pts, dtype=np.float64)
    w_t = quadrature_weights(n_t_pts, t_pts[1] - t_pts[0], rule="simpson")
    Psi_t = basis.eval_matrix(t_pts)  # (n_ts, n_t_pts)

    G_t = basis.gram_matrix().tocsc()
    G_x = control_space.G_x.tocsc()
    geom_basis: GeometricBoundaryBasis | GeometricSurfaceBasis | None = getattr(control_space, "geom_basis", None)
    if geom_basis is None and isinstance(control_space, (GeometricBoundaryBasis, GeometricSurfaceBasis)):
        geom_basis = control_space

    if has_sep:
        assert g_t is not None and s_x is not None
        g_vals = np.array([float(g_t(float(t))) for t in t_pts], dtype=np.float64)
        rhs_t = Psi_t @ (w_t * g_vals)  # (n_ts,)
        c_t = np.asarray(spla.spsolve(G_t, rhs_t), dtype=np.float64)

        if geom_basis is not None:
            rhs_x = geom_basis.integrate_scalar_fn(s_x, quad_order=space_quad_order)
            c_x = np.asarray(spla.spsolve(G_x, rhs_x), dtype=np.float64)
        else:
            # BoundaryControlSpace fallback: nodal interpolation on V_ctrl
            pts_x = np.asarray(control_space.dof_coords, dtype=np.float64)
            c_x = np.asarray(s_x(pts_x), dtype=np.float64).reshape(-1)
        return np.outer(c_t, c_x)

    assert f_fn is not None
    n_xs = int(control_space.n_xs)
    rhs = np.zeros((basis.n_ts, n_xs), dtype=np.float64)
    if geom_basis is not None:
        spatial_rhs_t = np.empty((n_t_pts, n_xs), dtype=np.float64)
        for m, t_val in enumerate(t_pts):
            spatial_rhs_t[m, :] = geom_basis.integrate_scalar_fn(
                lambda pts, _t=float(t_val): f_fn(_t, pts),
                quad_order=space_quad_order,
            )
        rhs = (Psi_t * w_t[None, :]) @ spatial_rhs_t
        tmp = np.asarray(spla.spsolve(G_t, rhs), dtype=np.float64)
        return np.asarray(spla.spsolve(G_x, tmp.T).T, dtype=np.float64)

    pts_x = np.asarray(control_space.dof_coords, dtype=np.float64)
    f_nodal = np.empty((n_t_pts, n_xs), dtype=np.float64)
    for m, t_val in enumerate(t_pts):
        f_nodal[m, :] = np.asarray(f_fn(float(t_val), pts_x), dtype=np.float64).reshape(-1)
    rhs_t_mat = (Psi_t * w_t[None, :]) @ f_nodal
    return np.asarray(spla.spsolve(G_t, rhs_t_mat), dtype=np.float64)


def move_receiver_snapshot(
    f_coeffs: np.ndarray,
    t_idx: int,
    K_T: np.ndarray,
    G_T: sp.spmatrix | np.ndarray,
    active_idx_T: np.ndarray,
    local_prop: LocalCollarPropagator,
    alpha: float,
    *,
    basis_T: BSplineBasis,
    factor: CollarControlFactor | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct ``u^f(t_l, p_k)`` on ``M(Gamma, r)`` at ``t_l = t_idx * dt_s`` via Eq. (38).

    Returns ``(u_collar, h_full)`` where ``u_collar`` has shape ``(N_p,)`` and ``h_full`` has
    shape ``(basis_T.n_ts, N_xs)``.
    """
    step_idx = int(t_idx)
    n_T = basis_T.n_intervals
    if step_idx < 0 or step_idx > n_T:
        raise ValueError(f"t_idx must lie in [0, {n_T}], got {t_idx}.")
    n_xs = local_prop.n_xs

    if step_idx == 0:
        return (
            np.zeros(local_prop.n_points, dtype=np.float64),
            np.zeros((basis_T.n_ts, n_xs), dtype=np.float64),
        )

    F_mat = np.asarray(f_coeffs, dtype=np.float64).reshape(basis_T.n_ts, n_xs)
    shift_steps = n_T - step_idx
    f_shifted = shift_control_coefficients(
        F_mat,
        shift_steps=shift_steps,
        n_ts_tau=basis_T.n_ts,
        n_intervals_tau=n_T,
    )
    K_arr = np.asarray(K_T, dtype=np.float64)
    rhs_weak = K_arr @ f_shifted.reshape(-1)
    h_flat = solve_collar_control(
        K_arr, G_T, active_idx_T, rhs_weak, alpha, factor=factor
    )
    h_mat = h_flat.reshape(basis_T.n_ts, n_xs)
    u_collar = local_prop.evaluate(h_mat, tau=basis_T.T, basis=basis_T)
    return u_collar, h_mat


def build_moving_receivers_operator(
    K_T: np.ndarray,
    G_T: sp.spmatrix | np.ndarray,
    active_idx_T: np.ndarray,
    local_prop: LocalCollarPropagator,
    alpha: float,
    *,
    basis_T: BSplineBasis,
    factor: CollarControlFactor | None = None,
    use_exact_local_for_early_times: bool = False,
    chunk_size: int = 64,
    point_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Build ``L_tensor`` of shape ``(N_xs, N_T + 1, N_p)`` with ``L_tensor[j, l, k] = (L phi_{0,j})(l*dt_s, p_k)``.

    Accepts either a full ``(n_full, n_full)`` connecting matrix ``K_T`` or a memory-lean
    pre-sliced ``K_act_full`` of shape ``(n_active, n_full)`` from
    ``assemble_collar_connecting_blocks``. Factorizes the regularized collar system once and
    solves all ``(j, l)`` Eq. (38) right-hand sides in chunked active-space Cholesky solves,
    contracting directly against ``local_prop`` without allocating full-horizon zero-padded
    control batches or running additional FEM solves.

    For ``l = 0``, ``L_tensor[:, 0, :] == 0``. When ``use_exact_local_for_early_times=True`` (or
    when ``N_T - l >= basis_T.n_ts`` under clamped bases), early times ``l <= local_prop.n_r``
    are filled directly from ``local_prop.U_loc[:, l, :]`` (exact by causality).
    """
    K_arr = np.asarray(K_T, dtype=np.float64)
    idx_arr = np.asarray(active_idx_T, dtype=np.int64).reshape(-1)
    n_T = basis_T.n_intervals
    n_ts = basis_T.n_ts
    n_xs = local_prop.n_xs
    pt_idx = (
        np.asarray(point_indices, dtype=np.int64).reshape(-1)
        if point_indices is not None
        else None
    )
    U_loc_use = local_prop.U_loc[:, :, pt_idx] if pt_idx is not None else local_prop.U_loc
    n_p = int(U_loc_use.shape[2])
    n_full = n_ts * n_xs
    n_act = int(idx_arr.size)

    if K_arr.ndim != 2 or K_arr.shape[1] != n_full or K_arr.shape[0] not in (n_full, n_act):
        raise ValueError(
            f"K_T shape {K_arr.shape} must match (n_full, n_full)=({n_full}, {n_full}) "
            f"or pre-sliced (n_active, n_full)=({n_act}, {n_full})."
        )
    is_presliced = K_arr.shape[0] != n_full

    if factor is not None:
        fac = factor
        if is_presliced and not np.array_equal(fac.active_idx, idx_arr):
            raise ValueError(
                "Pre-sliced K_T rows must match factor.active_idx in identical order."
            )
    elif is_presliced:
        K_act_raw = K_arr[:, idx_arr]
        K_act = np.ascontiguousarray(0.5 * (K_act_raw + K_act_raw.T), dtype=np.float64)
        fac = factor_collar_system(K_act, G_T, idx_arr, alpha, n_full=n_full)
    else:
        fac = factor_collar_system(K_arr, G_T, idx_arr, alpha)

    L_tensor = np.zeros((n_xs, n_T + 1, n_p), dtype=np.float64)

    solve_ls: list[int] = []
    for step_idx in range(1, n_T + 1):
        i_shift = n_T - step_idx
        if (use_exact_local_for_early_times and step_idx <= local_prop.n_r) or (i_shift >= n_ts):
            if step_idx > local_prop.n_r:
                raise ValueError(
                    f"Cannot evaluate L_tensor at l={step_idx} with i_shift={i_shift} >= n_ts={n_ts} "
                    f"because l > local_prop.n_r={local_prop.n_r}. Use right_unclamped=basis.degree."
                )
            L_tensor[:, step_idx, :] = U_loc_use[:, step_idx, :]
        else:
            solve_ls.append(step_idx)

    if not solve_ls or fac.n_active == 0:
        return L_tensor

    # Build active-only local contraction matrix W_loc[a, k] = U_loc[j_a, N_T - i_a, k]
    i_act = fac.active_idx // n_xs
    j_act = fac.active_idx % n_xs
    lags_act = n_T - i_act
    if np.any((lags_act < 0) | (lags_act > local_prop.n_r)):
        raise ValueError(
            f"active_idx_T contains indices outside the local collar window "
            f"[T - N_r*dt_s, T] (lags must be in [0, {local_prop.n_r}])."
        )
    W_loc = np.ascontiguousarray(U_loc_use[j_act, lags_act, :], dtype=np.float64)

    step = max(1, int(chunk_size))
    j_range = np.arange(n_xs, dtype=np.int64)
    for start in range(0, len(solve_ls), step):
        ls_chunk = solve_ls[start : start + step]
        shifts_chunk = np.asarray([n_T - step_idx for step_idx in ls_chunk], dtype=np.int64)
        col_arr = (shifts_chunk[:, None] * n_xs + j_range[None, :]).reshape(-1)
        if is_presliced:
            rhs_batch = np.ascontiguousarray(K_arr[:, col_arr], dtype=np.float64)
        else:
            rhs_batch = np.ascontiguousarray(
                K_arr[np.ix_(fac.active_idx, col_arr)], dtype=np.float64
            )
        h_act = scipy.linalg.cho_solve((fac.c_fac, fac.lower), rhs_batch, check_finite=False)
        U_chunk = (h_act.T @ W_loc).reshape(len(ls_chunk), n_xs, n_p)
        L_tensor[:, ls_chunk, :] = U_chunk.transpose(1, 0, 2)

    return L_tensor
