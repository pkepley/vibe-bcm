"""Weak-form energy, cross-connecting, and boundary trace synthesis operators for wave focusing."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from bcm.focusing.spaces import FocusingTemporalSpace, build_focusing_temporal_space
from bcm.temporal import (
    BSplineBasis,
    RecordingGrid,
    quadrature_weights,
    resolve_shifted_quadrature,
)


def _validate_D(D: np.ndarray, grid: RecordingGrid) -> np.ndarray:
    D_arr = np.asarray(D, dtype=np.float64)
    if D_arr.ndim != 3 or D_arr.shape[0] != D_arr.shape[1] or D_arr.shape[2] != grid.n_tr:
        raise ValueError(
            f"Expected D of shape (N_xs, N_xs, {grid.n_tr}), got {D_arr.shape}."
        )
    return D_arr


def assemble_energy_matrix(
    D: np.ndarray,
    basis: BSplineBasis,
    grid: RecordingGrid,
    *,
    tspace: FocusingTemporalSpace | None = None,
    quadrature: str = "auto",
) -> np.ndarray:
    """Assemble symmetric energy matrix ``E_tilde`` of shape ``(N_t_y * N_xs, N_t_y * N_xs)``.

    Satisfies ``a^T E_tilde a = ||d_t u^a(T)||_{L^2_mu}^2 + ||u^a(T)||_K^2 = E(u^a, T)``
    for outward-normal Neumann controls ``a in Y_h`` (with ``a(0) = a(T) = 0``), via
    exact integration by parts in time:
        ``M_E[(i', k), (i, j)] = int_0^T psi'_{i'}(t) D_{k, j}(t - t_i) dt``,
        ``E_tilde = -(M_E + M_E^T)``.
    """
    D_arr = _validate_D(D, grid)
    ts = tspace if tspace is not None else build_focusing_temporal_space(basis, grid)

    n_xs = D_arr.shape[0]
    n_t_y = ts.n_t_y
    n_tr_T = grid.n_tr_T
    shift_y = grid.shifts[ts.interior_t_indices]

    rule = resolve_shifted_quadrature(basis, grid, quadrature)
    w_T = quadrature_weights(n_tr_T, grid.dt_r, rule=rule)
    W_dpsi = ts.dpsi_y_on_tr * w_T[None, :]  # (n_t_y, n_tr_T)

    M_E = np.zeros((n_t_y, n_xs, n_t_y, n_xs), dtype=np.float64)
    for loc_i, s_i in enumerate(shift_y):
        s = int(s_i)
        L = n_tr_T - s
        if L <= 0:
            continue
        M_E[:, :, loc_i, :] = np.tensordot(
            W_dpsi[:, s:n_tr_T], D_arr[:, :, :L], axes=([1], [2])
        )

    M_E_2d = M_E.reshape(n_t_y * n_xs, n_t_y * n_xs)
    return np.ascontiguousarray(-(M_E_2d + M_E_2d.T), dtype=np.float64)


def assemble_cross_connecting_matrix(
    D: np.ndarray,
    basis: BSplineBasis,
    grid: RecordingGrid,
    *,
    tspace: FocusingTemporalSpace | None = None,
    quadrature: str = "auto",
) -> np.ndarray:
    """Assemble ``K_dt`` of shape ``(N_t_y * N_xs, N_ts * N_xs)`` for ``<d_t u^a(T), u^h(T)>_{L^2_mu}``.

    Implements the differentiated Blagoveshchenskii identity:
        ``K_dt[(i', k), (i, j)] = +0.5 * int_0^{2T} psi_{i'}(min(s, 2T - s)) D_{k, j}(s - t_i) ds``
        ``                        -0.5 * int_0^T    psi_i(t)               D_{j, k}(t - t_{i'}) dt``.
    """
    D_arr = _validate_D(D, grid)
    ts = tspace if tspace is not None else build_focusing_temporal_space(basis, grid)

    n_xs = D_arr.shape[0]
    n_ts = basis.n_ts
    n_t_y = ts.n_t_y
    n_tr = grid.n_tr
    n_tr_T = grid.n_tr_T
    shifts = grid.shifts
    shift_y = shifts[ts.interior_t_indices]

    rule = resolve_shifted_quadrature(basis, grid, quadrature)
    w_T = quadrature_weights(n_tr_T, grid.dt_r, rule=rule)
    w_2T = quadrature_weights(n_tr, grid.dt_r, rule=rule)

    W_fold = 0.5 * ts.psi_y_folded_on_2T * w_2T[None, :]  # (n_t_y, n_tr)
    W_psi = 0.5 * ts.psi_on_tr * w_T[None, :]  # (n_ts, n_tr_T)

    K_dt = np.zeros((n_t_y, n_xs, n_ts, n_xs), dtype=np.float64)

    # Term 1: +0.5 * int_0^{2T} psi_{i'}(min(s, 2T - s)) D_{k, j}(s - t_i) ds
    for i, s_i in enumerate(shifts):
        s = int(s_i)
        L = n_tr - s
        if L <= 0:
            continue
        K_dt[:, :, i, :] += np.tensordot(
            W_fold[:, s:n_tr], D_arr[:, :, :L], axes=([1], [2])
        )

    # Term 2: -0.5 * int_0^T psi_i(t) D_{j, k}(t - t_{i'}) dt
    for loc_ip, s_ip in enumerate(shift_y):
        s = int(s_ip)
        L = n_tr_T - s
        if L <= 0:
            continue
        term2 = np.tensordot(W_psi[:, s:n_tr_T], D_arr[:, :, :L], axes=([1], [2]))
        # term2 has axes (i, j, k); transpose to (k, i, j)
        K_dt[loc_ip, :, :, :] -= term2.transpose(2, 0, 1)

    return np.ascontiguousarray(K_dt.reshape(n_t_y * n_xs, n_ts * n_xs), dtype=np.float64)


def synthesize_galerkin_trace(
    D: np.ndarray,
    f_full: np.ndarray,
    grid: RecordingGrid,
) -> np.ndarray:
    """Compute Galerkin-tested trace ``d_k(t_n) = <phi_k, (Lambda f)(t_n)>_Gamma`` on ``[0, 2T]``.

    Returns array of shape ``(N_xs, N_tr)``.
    """
    D_arr = _validate_D(D, grid)
    n_xs = D_arr.shape[0]
    n_ts = int(grid.shifts.size)
    n_tr = grid.n_tr
    F = np.asarray(f_full, dtype=np.float64).reshape(n_ts, n_xs)

    d_out = np.zeros((n_xs, n_tr), dtype=np.float64)
    for i, s_i in enumerate(grid.shifts):
        s = int(s_i)
        L = n_tr - s
        if L <= 0 or not np.any(F[i]):
            continue
        # D_arr[:, :, :L] has shape (k, j, m); F[i] has shape (j,) -> (k, m)
        d_out[:, s:] += np.tensordot(D_arr[:, :, :L], F[i], axes=([1], [0]))
    return d_out


def apply_cross_connecting_rhs(
    D: np.ndarray,
    psi_alpha: np.ndarray,
    basis: BSplineBasis,
    grid: RecordingGrid,
    *,
    tspace: FocusingTemporalSpace | None = None,
    quadrature: str = "auto",
) -> np.ndarray:
    """Matrix-free evaluation of ``r = K_dt @ psi_alpha`` of shape ``(N_t_y * N_xs,)``."""
    D_arr = _validate_D(D, grid)
    ts = tspace if tspace is not None else build_focusing_temporal_space(basis, grid)

    n_xs = D_arr.shape[0]
    n_ts = basis.n_ts
    n_t_y = ts.n_t_y
    n_tr = grid.n_tr
    n_tr_T = grid.n_tr_T
    shift_y = grid.shifts[ts.interior_t_indices]

    psi_2d = np.asarray(psi_alpha, dtype=np.float64).reshape(n_ts, n_xs)

    rule = resolve_shifted_quadrature(basis, grid, quadrature)
    w_T = quadrature_weights(n_tr_T, grid.dt_r, rule=rule)
    w_2T = quadrature_weights(n_tr, grid.dt_r, rule=rule)

    W_fold = 0.5 * ts.psi_y_folded_on_2T * w_2T[None, :]  # (n_t_y, n_tr)
    W_psi = 0.5 * ts.psi_on_tr * w_T[None, :]  # (n_ts, n_tr_T)

    # Term 1: r1[i', k] = sum_n W_fold[i', n] * d_psi[k, n]
    d_psi = synthesize_galerkin_trace(D_arr, psi_2d, grid)  # (n_xs, n_tr)
    r1 = W_fold @ d_psi.T  # (n_t_y, n_xs)

    # Term 2: r2[i', k] = sum_{j, m} W_psi_alpha[j, s_{i'} + m] * D[j, k, m]
    W_psi_alpha = psi_2d.T @ W_psi  # (n_xs, n_tr_T)
    r2 = np.zeros((n_t_y, n_xs), dtype=np.float64)
    for loc_ip, s_ip in enumerate(shift_y):
        s = int(s_ip)
        L = n_tr_T - s
        if L <= 0:
            continue
        r2[loc_ip, :] = np.tensordot(
            W_psi_alpha[:, s:n_tr_T], D_arr[:, :, :L], axes=([0, 1], [0, 2])
        )

    return np.ascontiguousarray((r1 - r2).reshape(n_t_y * n_xs), dtype=np.float64)


def synthesize_boundary_response(
    D: np.ndarray,
    f_full: np.ndarray,
    grid: RecordingGrid,
    *,
    G_x: sp.spmatrix | np.ndarray | None = None,
    U_rec: np.ndarray | None = None,
) -> np.ndarray:
    """Synthesize the boundary Dirichlet response ``(Lambda f)(t_n)`` on ``[0, 2T]`` from trace data alone.

    - If ``U_rec`` (shape ``(N_xr, N_xs, N_tr)``) is supplied, returns the exact pointwise
      receiver traces of shape ``(N_xr, N_tr)``.
    - Else if ``G_x`` is supplied, solves ``G_x u(t_n) = d(t_n)`` to recover nodal boundary
      Dirichlet values of shape ``(N_xs, N_tr)`` from the Galerkin-tested trace ``d``.
    - Otherwise returns the Galerkin-tested trace ``d`` of shape ``(N_xs, N_tr)``.
    """
    n_ts = int(grid.shifts.size)
    n_tr = grid.n_tr

    if U_rec is not None:
        U_arr = np.asarray(U_rec, dtype=np.float64)
        if U_arr.ndim != 3 or U_arr.shape[2] != n_tr:
            raise ValueError(
                f"Expected U_rec of shape (N_xr, N_xs, {n_tr}), got {U_arr.shape}."
            )
        n_xr, n_xs, _ = U_arr.shape
        F = np.asarray(f_full, dtype=np.float64).reshape(n_ts, n_xs)
        out = np.zeros((n_xr, n_tr), dtype=np.float64)
        for i, s_i in enumerate(grid.shifts):
            s = int(s_i)
            L = n_tr - s
            if L <= 0 or not np.any(F[i]):
                continue
            out[:, s:] += np.tensordot(U_arr[:, :, :L], F[i], axes=([1], [0]))
        return out

    d_trace = synthesize_galerkin_trace(D, f_full, grid)
    if G_x is None:
        return d_trace

    G_x_csc = (
        G_x.tocsc().astype(np.float64)
        if sp.issparse(G_x)
        else sp.csc_matrix(np.asarray(G_x, dtype=np.float64))
    )
    lu = spla.splu(G_x_csc)
    return np.ascontiguousarray(lu.solve(d_trace), dtype=np.float64)
