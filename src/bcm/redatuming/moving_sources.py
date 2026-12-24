"""Step 2 of exact redatuming (arXiv:1612.02383): Moving Sources operator L_cal."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from bcm.redatuming.collar import CollarGrid
from bcm.redatuming.local_solver import LocalCollarPropagator
from bcm.redatuming.moving_receivers import CollarControlFactor, solve_collar_control
from bcm.temporal import (
    BSplineBasis,
    eval_cardinal_bspline_antiderivative,
    quadrature_weights,
)


def _correlate_L_with_source(
    L_arr: np.ndarray,
    X: np.ndarray,
    n_ts_out: int,
) -> np.ndarray:
    """Compute ``out[i, j] = sum_{m=0}^{N_T - i} <L[j, m, :], X[i + m, :]>`` via BLAS3 dgemm."""
    n_xs, n_t, _ = L_arr.shape
    out = np.zeros((n_ts_out, n_xs), dtype=np.float64)
    for m in range(n_t):
        len_i = min(n_ts_out, n_t - m)
        if len_i <= 0:
            break
        X_sl = X[m : m + len_i, :]
        if not np.any(X_sl):
            continue
        Lm = L_arr[:, m, :]
        if not np.any(Lm):
            continue
        out[:len_i, :] += X_sl @ Lm.T
    return out


def precompute_source_L_correlations(
    F_vals: np.ndarray,
    L_tensor: np.ndarray,
    collar: CollarGrid,
    *,
    n_time: int | None = None,
) -> np.ndarray:
    """Precompute ``G_LF[p, m, j] = <L_tensor[j, m, :], F_vals[p, :] * dV>`` for fast Step 2 sweeps.

    Allows ``move_source_snapshot`` to reconstruct many snapshots ``t_l in [0, T/2]`` for the same
    interior source ``F_vals`` without repeating the ``O(N_p)`` spatial contraction at every ``t_l``.
    """
    L_arr = np.asarray(L_tensor, dtype=np.float64)
    F_arr = np.asarray(F_vals, dtype=np.float64)
    if L_arr.ndim != 3:
        raise ValueError(f"Expected 3D L_tensor of shape (N_xs, N_T+1, N_p), got {L_arr.shape}.")
    n_xs, n_t_L, n_p = L_arr.shape
    if n_p != collar.n_points:
        raise ValueError(
            f"L_tensor point count {n_p} does not match collar.n_points={collar.n_points}."
        )
    if F_arr.ndim != 2 or F_arr.shape[1] != n_p:
        raise ValueError(f"Expected 2D F_vals of shape (N_t, {n_p}), got {F_arr.shape}.")
    n_p_rows = F_arr.shape[0] if n_time is None else int(n_time)
    if n_p_rows < 0 or n_p_rows > F_arr.shape[0]:
        raise ValueError(
            f"n_time={n_p_rows} out of bounds for F_vals with {F_arr.shape[0]} time steps."
        )

    G_LF = np.zeros((n_p_rows, n_t_L, n_xs), dtype=np.float64)
    if n_p_rows == 0:
        return G_LF
    F_sub = F_arr[:n_p_rows, :]
    nz_rows = np.flatnonzero(np.any(F_sub != 0.0, axis=1))
    if nz_rows.size == 0:
        return G_LF
    F_w_nz = np.ascontiguousarray(
        F_sub[nz_rows, :] * collar.dV_weights[None, :], dtype=np.float64
    )
    for m in range(n_t_L):
        Lm = L_arr[:, m, :]
        if not np.any(Lm):
            continue
        G_LF[nz_rows, m, :] = F_w_nz @ Lm.T
    return G_LF


def shift_source_snapshots(F_vals: np.ndarray, shift_steps: int) -> np.ndarray:
    """Shift sampled source snapshots ``F_vals`` of shape ``(N_t, ...)`` forward by ``shift_steps`` with zero-padding.

    Preserves smoothness across the full ``[0, T]`` grid without introducing an artificial
    truncation jump at ``T / 2``.
    """
    arr = np.asarray(F_vals, dtype=np.float64)
    if arr.ndim < 1:
        raise ValueError(f"Expected F_vals with ndim >= 1, got shape {arr.shape}.")
    k = int(shift_steps)
    if k < 0:
        raise ValueError(f"shift_steps must be non-negative, got {shift_steps}.")
    out = np.zeros_like(arr, dtype=np.float64)
    if k == 0:
        out[:] = arr
    elif k < arr.shape[0]:
        out[k:] = arr[: arr.shape[0] - k]
    return out


def synthesize_boundary_trace(
    F_vals: np.ndarray,
    L_tensor: np.ndarray,
    collar: CollarGrid,
    G_x: sp.spmatrix | np.ndarray,
    basis_T: BSplineBasis,
    *,
    quadrature: str = "trapezoidal",
    clamped_projection: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize boundary trace ``w^F|_{[0, T] x Gamma}`` from ``F`` and ``L_tensor`` via Eq. (40).

    Solves the weak reciprocity system:
        ``<phi_{i, j}, R w^F>_{L^2([0, T] x Gamma)} = <L phi_{i, j}, R F>_{L^2([0, T] x M(Gamma, r); dV)}``
    using the decoupled Kronecker Gram factorization ``(G_t kron G_x) c_{Rw} = rhs``.

    When ``clamped_projection=True`` (default), projects ``R w^F`` onto the clamped temporal basis
    (``right_unclamped=0``, ``cond(G_t) ~ 18``), avoiding noise amplification near ``t = 0`` where
    ``(R w^F)(T) = w^F(0) = 0`` physically.

    Returns
    -------
    W_spatial:
        Array of shape ``(N_T + 1, N_xs)`` giving spatial basis coefficients of ``w^F(t_l, .)|_Gamma``
        at ``t_l = l * dt_s`` for ``l = 0, ..., N_T``.
    c_Rw:
        Array of shape ``(n_ts_proj, N_xs)`` giving space-time coefficients of ``R w^F``.
    """
    n_T = basis_T.n_intervals
    dt_s = basis_T.dt_s
    L_arr = np.asarray(L_tensor, dtype=np.float64)
    F_arr = np.asarray(F_vals, dtype=np.float64)
    if L_arr.ndim != 3:
        raise ValueError(f"Expected 3D L_tensor of shape (N_xs, N_T+1, N_p), got {L_arr.shape}.")
    n_xs, n_t_L, n_p = L_arr.shape
    if n_t_L != n_T + 1 or n_p != collar.n_points:
        raise ValueError(
            f"L_tensor shape {L_arr.shape} incompatible with N_T+1={n_T + 1}, N_p={collar.n_points}."
        )
    if F_arr.shape != (n_T + 1, n_p):
        raise ValueError(f"Expected F_vals of shape ({n_T + 1}, {n_p}), got {F_arr.shape}.")

    if clamped_projection and basis_T.right_unclamped > 0:
        basis_proj = BSplineBasis.from_dt_s(
            T=basis_T.T, dt_s=dt_s, degree=basis_T.degree, right_unclamped=0
        )
    else:
        basis_proj = basis_T

    w_t = quadrature_weights(n_T + 1, dt_s, rule=quadrature)
    RF_w = (w_t[:, None] * collar.dV_weights[None, :]) * F_arr[::-1, :]  # (N_T + 1, N_p)

    n_ts_proj = basis_proj.n_ts
    rhs = _correlate_L_with_source(L_arr, RF_w, n_ts_proj)

    G_t_proj = basis_proj.gram_matrix().tocsc()
    G_x_csc = sp.csc_matrix(G_x, dtype=np.float64)

    tmp = np.asarray(spla.spsolve(G_t_proj, rhs), dtype=np.float64)
    if tmp.ndim == 1:
        tmp = tmp.reshape(n_ts_proj, n_xs)
    c_Rw = np.asarray(spla.spsolve(G_x_csc, tmp.T).T, dtype=np.float64)
    if c_Rw.ndim == 1:
        c_Rw = c_Rw.reshape(n_ts_proj, n_xs)

    t_grid = np.arange(n_T + 1, dtype=np.float64) * dt_s
    Psi_rev = basis_proj.eval_matrix(basis_proj.T - t_grid)  # (n_ts_proj, N_T + 1)
    W_spatial = Psi_rev.T @ c_Rw  # (N_T + 1, N_xs)
    return W_spatial, c_Rw


def assemble_mixed_blagoveshchenskii_rhs(
    F_t_vals: np.ndarray,
    W_spatial_t: np.ndarray | None,
    L_tensor: np.ndarray,
    collar: CollarGrid,
    G_x: sp.spmatrix | np.ndarray,
    basis_half: BSplineBasis,
    T: float,
    *,
    quadrature: str = "trapezoidal",
    W_gamma_weak_t: np.ndarray | None = None,
    G_LF: np.ndarray | None = None,
    G_LF_shift: int = 0,
) -> np.ndarray:
    """Assemble Section 4.4's mixed Blagoveshchenskii RHS ``b_t[i, j] = <phi_{i, j}, (W^{T/2})^* w^{F_t}(T/2)>``.

    Evaluates:
        ``b_t[i, j] = 0.5 * int_0^{T/2} int_tau^{T - tau} (``
        ``    <F_t(tau), (L Theta phi_{i, j})(sigma)>_{M(Gamma, r); dV}``
        ``  - <w^{F_t}(tau)|_Gamma, (Theta phi_{i, j})(sigma)>_Gamma ) dsigma dtau``

    Uses smooth B-spline continuation ``Theta phi_{i, j} = phi_{i, j} in S^T`` (exact by causality
    at ``sigma = T/2`` for both clamped and right-unclamped bases), 2D triangle quadrature for the
    interior term, and exact analytical B-spline antiderivatives for the ``sigma`` integral of the
    boundary term.

    Provide either ``W_spatial_t`` (spatial basis coefficients of shape ``(>= N_half + 1, N_xs)``)
    or ``W_gamma_weak_t`` (pre-projected weak boundary inner products ``<w^{F_t}(tau), phi_j>_Gamma``
    of shape ``(N_xs, >= N_half + 1)`` or ``(>= N_half + 1, N_xs)``).

    When precomputed ``G_LF`` (from ``precompute_source_L_correlations(F_vals, L_tensor, collar)``)
    and ``G_LF_shift`` are provided, evaluates the interior term directly via a single BLAS3 GEMM
    without repeating the ``O(N_p)`` spatial contraction.
    """
    if (W_spatial_t is None) == (W_gamma_weak_t is None):
        raise ValueError("Specify exactly one of W_spatial_t or W_gamma_weak_t.")

    dt_s = basis_half.dt_s
    n_half = basis_half.n_intervals
    n_T = round(float(T) / dt_s)
    if abs(n_T * dt_s - float(T)) > 1e-9 * max(1.0, float(T)) or n_T != 2 * n_half:
        raise ValueError(
            f"Require T == 2 * basis_half.T ({2.0 * basis_half.T}) with integer N_T, got T={T}."
        )

    L_arr = np.asarray(L_tensor, dtype=np.float64)
    n_xs, n_t_L, n_p = L_arr.shape
    if n_t_L != n_T + 1 or n_p != collar.n_points:
        raise ValueError(
            f"L_tensor shape {L_arr.shape} incompatible with N_T+1={n_T + 1}, N_p={collar.n_points}."
        )

    w_tau = quadrature_weights(n_half + 1, dt_s, rule=quadrature)

    # Term 1: 0.5 * int_0^{T/2} int_tau^{T - tau} <F_t(tau), (L Theta phi_{i, j})(sigma)>_{dV} dsigma dtau
    W_tri = np.zeros((n_half + 1, n_T + 1), dtype=np.float64)
    for a in range(n_half):
        len_sigma = n_T - 2 * a + 1
        w_sig = quadrature_weights(len_sigma, dt_s, rule=quadrature)
        W_tri[a, a : n_T - a + 1] = 0.5 * w_tau[a] * w_sig

    n_ts_half = basis_half.n_ts
    if G_LF is not None:
        G_arr = np.asarray(G_LF, dtype=np.float64)
        if G_arr.ndim != 3 or G_arr.shape[1:] != (n_T + 1, n_xs):
            raise ValueError(
                f"Expected G_LF of shape (n_p_rows, {n_T + 1}, {n_xs}), got {G_arr.shape}."
            )
        shift = int(G_LF_shift)
        if shift < 0:
            raise ValueError(f"G_LF_shift must be non-negative, got {G_LF_shift}.")
        p_max = min(G_arr.shape[0], max(0, n_half - shift))
        if p_max <= 0:
            term1 = np.zeros((n_ts_half, n_xs), dtype=np.float64)
        else:
            nz_p = np.flatnonzero(np.any(G_arr[:p_max] != 0.0, axis=(1, 2)))
            if nz_p.size == 0:
                term1 = np.zeros((n_ts_half, n_xs), dtype=np.float64)
            else:
                nz_a = shift + nz_p
                W_pad = np.pad(W_tri[nz_a, :], ((0, 0), (0, n_ts_half - 1)))
                W_win = np.lib.stride_tricks.sliding_window_view(
                    W_pad, window_shape=n_T + 1, axis=1
                )  # (n_nz, n_ts_half, n_T + 1)
                W_2d = np.ascontiguousarray(
                    W_win.transpose(1, 0, 2).reshape(n_ts_half, nz_p.size * (n_T + 1)),
                    dtype=np.float64,
                )
                G_2d = np.ascontiguousarray(
                    G_arr[nz_p, :, :].reshape(nz_p.size * (n_T + 1), n_xs),
                    dtype=np.float64,
                )
                term1 = W_2d @ G_2d
    else:
        F_arr = np.asarray(F_t_vals, dtype=np.float64)
        if F_arr.ndim != 2 or F_arr.shape[0] < n_half + 1 or F_arr.shape[1] != n_p:
            raise ValueError(
                f"Expected F_t_vals of shape (>= {n_half + 1}, {n_p}), got {F_arr.shape}."
            )
        F_int = W_tri.T @ F_arr[: n_half + 1, :]  # (N_T + 1, N_p)
        F_int_w = F_int * collar.dV_weights[None, :]
        term1 = _correlate_L_with_source(L_arr, F_int_w, n_ts_half)

    # Term 2: 0.5 * int_0^{T/2} <w^{F_t}(tau)|_Gamma, phi_j>_Gamma * (int_tau^{T-tau} psi_i(sigma) dsigma) dtau
    if W_gamma_weak_t is not None:
        wg = np.asarray(W_gamma_weak_t, dtype=np.float64)
        if wg.ndim != 2:
            raise ValueError(f"Expected 2D W_gamma_weak_t, got shape {wg.shape}.")
        if wg.shape[0] == n_xs and wg.shape[1] >= n_half + 1:
            W_proj = np.ascontiguousarray(wg[:, : n_half + 1].T, dtype=np.float64)
        elif wg.shape[1] == n_xs and wg.shape[0] >= n_half + 1:
            W_proj = np.ascontiguousarray(wg[: n_half + 1, :], dtype=np.float64)
        else:
            raise ValueError(
                f"W_gamma_weak_t shape {wg.shape} incompatible with n_xs={n_xs}, n_half+1={n_half + 1}."
            )
    else:
        assert W_spatial_t is not None
        ws = np.asarray(W_spatial_t, dtype=np.float64)
        if ws.ndim != 2 or ws.shape[0] < n_half + 1 or ws.shape[1] != n_xs:
            raise ValueError(
                f"Expected W_spatial_t of shape (>= {n_half + 1}, {n_xs}), got {ws.shape}."
            )
        G_x_csr = sp.csr_matrix(G_x, dtype=np.float64)
        W_proj = np.ascontiguousarray((G_x_csr @ ws[: n_half + 1, :].T).T, dtype=np.float64)

    tau_grid = np.arange(n_half + 1, dtype=np.float64) * dt_s
    t_i = basis_half.knots.reshape(-1, 1)  # (n_ts_half, 1)
    I_upper = np.asarray(
        eval_cardinal_bspline_antiderivative(
            (float(T) - tau_grid.reshape(1, -1) - t_i) / dt_s, degree=basis_half.degree
        ),
        dtype=np.float64,
    )
    I_lower = np.asarray(
        eval_cardinal_bspline_antiderivative(
            (tau_grid.reshape(1, -1) - t_i) / dt_s, degree=basis_half.degree
        ),
        dtype=np.float64,
    )
    S_exact = 0.5 * dt_s * (I_upper - I_lower) * w_tau.reshape(1, -1)  # (n_ts_half, n_half + 1)
    term2 = S_exact @ W_proj  # (n_ts_half, n_xs)

    return np.ascontiguousarray((term1 - term2).reshape(-1), dtype=np.float64)


def move_source_snapshot(
    F_vals: np.ndarray,
    t_idx: int,
    L_tensor: np.ndarray,
    collar: CollarGrid,
    K_half: np.ndarray,
    G_half: sp.spmatrix | np.ndarray,
    G_x: sp.spmatrix | np.ndarray,
    active_idx_half: np.ndarray,
    local_prop: LocalCollarPropagator,
    alpha: float,
    *,
    basis_T: BSplineBasis,
    basis_half: BSplineBasis,
    factor_half: CollarControlFactor | None = None,
    W_spatial_F: np.ndarray | None = None,
    G_LF: np.ndarray | None = None,
    quadrature: str = "trapezoidal",
    clamped_projection: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct ``w^F(t_l, p_k)`` on ``M(Gamma, r)`` at ``t_l = t_idx * dt_s in [0, T/2]`` via Eq. (42).

    Returns ``(w_collar, h_half)`` where ``w_collar`` has shape ``(N_p,)`` and ``h_half`` has
    shape ``(basis_half.n_ts, N_xs)``. When ``W_spatial_F`` (precomputed from
    ``synthesize_boundary_trace(F_vals, ...)``) is passed, shifts it by ``T/2 - t_l`` via
    time-translation invariance instead of re-solving Eq. (40) for every ``t_idx``.
    When ``G_LF`` (precomputed from ``precompute_source_L_correlations(F_vals, L_tensor, collar)``)
    is passed, reuses the spatial inner products across all ``t_idx`` snapshots.
    """
    step_idx = int(t_idx)
    n_half = basis_half.n_intervals
    n_xs = local_prop.n_xs
    if step_idx < 0 or step_idx > n_half:
        raise ValueError(f"t_idx must lie in [0, {n_half}] for Step 2, got {t_idx}.")
    if step_idx == 0:
        return (
            np.zeros(collar.n_points, dtype=np.float64),
            np.zeros((basis_half.n_ts, n_xs), dtype=np.float64),
        )

    shift_steps = n_half - step_idx
    F_t = shift_source_snapshots(F_vals, shift_steps) if (W_spatial_F is None or G_LF is None) else F_vals

    if W_spatial_F is not None:
        W_spatial_t = shift_source_snapshots(W_spatial_F, shift_steps)
    else:
        W_spatial_t, _ = synthesize_boundary_trace(
            F_t,
            L_tensor,
            collar,
            G_x,
            basis_T,
            quadrature=quadrature,
            clamped_projection=clamped_projection,
        )

    b_t = assemble_mixed_blagoveshchenskii_rhs(
        F_t,
        W_spatial_t,
        L_tensor,
        collar,
        G_x,
        basis_half,
        basis_T.T,
        quadrature=quadrature,
        G_LF=G_LF,
        G_LF_shift=shift_steps if G_LF is not None else 0,
    )
    h_flat = solve_collar_control(
        K_half, G_half, active_idx_half, b_t, alpha, factor=factor_half
    )
    h_mat = h_flat.reshape(basis_half.n_ts, n_xs)
    w_collar = local_prop.evaluate(h_mat, tau=basis_half.T, basis=basis_half)
    return w_collar, h_mat
