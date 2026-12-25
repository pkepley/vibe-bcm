"""Weak-form Blagoveshchenskii connecting operator K_tilde (dense BLAS and matrix-free FFT)."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.sparse.linalg import LinearOperator

from bcm.temporal import (
    BSplineBasis,
    RecordingGrid,
    build_blagoveshchenskii_kernels,
    resolve_shifted_quadrature,
)


@dataclass
class ConnectingMatrixResult:
    """Result of dense weak-form connecting matrix assembly."""

    M_mat: np.ndarray
    K_tilde: np.ndarray
    asymmetry_rel: float
    n_ts: int
    n_xs: int
    quadrature: str
    assembly_time: float

    @property
    def size(self) -> int:
        return self.n_ts * self.n_xs


def assemble_connecting_matrix(
    D: np.ndarray,
    basis: BSplineBasis,
    grid: RecordingGrid,
    quadrature: str = "auto",
) -> ConnectingMatrixResult:
    """Assemble the symmetric weak-form connecting matrix ``K_tilde`` in ``float64``.

    Implements the Blagoveshchenskii identity:
        M[(i', k), (i, j)] = int_0^{2T} Psi_{i'}(s) D_{k, j}(s - t_i) ds
                           - int_0^{T}  Phi_i(t)   D_{j, k}(t - t_{i'}) dt
    with ``K_tilde = 0.5 * (M + M^T)`` in row-major ``(i, j)`` ordering.
    """
    t0 = time.perf_counter()
    D_arr = np.asarray(D, dtype=np.float64)
    if D_arr.ndim != 3 or D_arr.shape[0] != D_arr.shape[1] or D_arr.shape[2] != grid.n_tr:
        raise ValueError(
            f"Expected D of shape (N_xs, N_xs, {grid.n_tr}), got {D_arr.shape}."
        )

    n_xs = D_arr.shape[0]
    n_ts = basis.n_ts
    n_tr = grid.n_tr
    n_tr_T = grid.n_tr_T
    shifts = grid.shifts

    resolved_quad = resolve_shifted_quadrature(
        basis, grid, quadrature, warn_unclamped_trap=False
    )
    Psi, Phi = build_blagoveshchenskii_kernels(basis, grid, quadrature=quadrature)

    M = np.zeros((n_ts, n_xs, n_ts, n_xs), dtype=np.float64)

    # Term 1: integral_0^{2T} Psi_{i'}(s) * D_{k, j}(s - t_i) ds
    for i in range(n_ts):
        s = int(shifts[i])
        M[:, :, i, :] += np.tensordot(Psi[:, s:], D_arr[:, :, : n_tr - s], axes=([1], [2]))

    # Term 2: - integral_0^T Phi_i(t) * D_{j, k}(t - t_{i'}) dt
    for i_p in range(n_ts):
        s = int(shifts[i_p])
        if s < n_tr_T:
            term2 = np.tensordot(Phi[:, s:n_tr_T], D_arr[:, :, : n_tr_T - s], axes=([1], [2]))
            # term2 has axes (i, j, k); transpose to (k, i, j)
            M[i_p, :, :, :] -= term2.transpose(2, 0, 1)

    n_total = n_ts * n_xs
    M_mat = np.ascontiguousarray(M.reshape(n_total, n_total), dtype=np.float64)
    norm_M = float(np.linalg.norm(M_mat, ord="fro"))
    asymmetry_rel = (
        float(np.linalg.norm(M_mat - M_mat.T, ord="fro")) / norm_M if norm_M > 0.0 else 0.0
    )
    K_tilde = 0.5 * (M_mat + M_mat.T)
    elapsed = time.perf_counter() - t0

    return ConnectingMatrixResult(
        M_mat=M_mat,
        K_tilde=K_tilde,
        asymmetry_rel=asymmetry_rel,
        n_ts=n_ts,
        n_xs=n_xs,
        quadrature=resolved_quad,
        assembly_time=elapsed,
    )


def assemble_subhorizon_connecting_matrix(
    dataset: Any,
    T_sub: float,
    *,
    right_unclamped: int | None = None,
    quadrature: str = "auto",
) -> tuple[ConnectingMatrixResult, BSplineBasis, RecordingGrid]:
    """Assemble the connecting matrix ``K_tilde^{T_sub}`` directly from the ``[0, 2 * T_sub]`` slice of a ``[0, 2T]`` ``TraceDataset``.

    Avoids running a second full-domain forward simulation when assembling sub-horizon
    operators such as ``K_tilde^{T/2}`` for exact redatuming Step 2.
    """
    tau = float(T_sub)
    if tau <= 0.0 or tau > float(dataset.T) + 1e-12:
        raise ValueError(
            f"Require 0 < T_sub <= dataset.T ({dataset.T}), got T_sub={T_sub}."
        )
    ru = int(dataset.right_unclamped) if right_unclamped is None else int(right_unclamped)
    basis_sub = BSplineBasis.from_dt_s(
        T=tau,
        dt_s=float(dataset.dt_s),
        degree=int(dataset.spline_degree),
        right_unclamped=ru,
    )
    grid_sub = basis_sub.recording_grid(substeps_per_spline=int(dataset.substeps_per_spline))
    if grid_sub.n_tr > int(dataset.D.shape[2]):
        raise ValueError(
            f"Sub-horizon grid requires {grid_sub.n_tr} recording samples, "
            f"but dataset.D only has {dataset.D.shape[2]}."
        )
    D_sub = np.asarray(dataset.D[:, :, : grid_sub.n_tr], dtype=np.float64)
    conn_sub = assemble_connecting_matrix(D_sub, basis_sub, grid_sub, quadrature=quadrature)
    return conn_sub, basis_sub, grid_sub


def assemble_collar_connecting_blocks(
    D: np.ndarray,
    basis: BSplineBasis,
    grid: RecordingGrid,
    active_time_indices: np.ndarray,
    quadrature: str = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble only the active collar rows ``K_act_full = K_tilde[I_act, :]`` and ``K_act = K_tilde[I_act, I_act]``.

    Mathematically identical (to machine precision) to slicing the full dense ``K_tilde`` from
    ``assemble_connecting_matrix``, while reducing memory and work from ``O(N_ts^2 N_xs^2)`` to
    ``O(N_act_t N_ts N_xs^2)`` — enabling very long horizons (e.g. ``T = 10`` at Tier-3 resolution).

    Returns ``(K_act, K_act_full, active_flat_indices)``.
    """
    D_arr = np.asarray(D, dtype=np.float64)
    if D_arr.ndim != 3 or D_arr.shape[0] != D_arr.shape[1] or D_arr.shape[2] != grid.n_tr:
        raise ValueError(
            f"Expected D of shape (N_xs, N_xs, {grid.n_tr}), got {D_arr.shape}."
        )
    act_t = np.unique(np.asarray(active_time_indices, dtype=np.int64).reshape(-1))
    n_xs = int(D_arr.shape[0])
    n_ts = int(basis.n_ts)
    n_tr = int(grid.n_tr)
    n_tr_T = int(grid.n_tr_T)
    shifts = grid.shifts
    if act_t.size == 0:
        empty_i = np.empty(0, dtype=np.int64)
        return (
            np.empty((0, 0), dtype=np.float64),
            np.empty((0, n_ts * n_xs), dtype=np.float64),
            empty_i,
        )
    if int(act_t[0]) < 0 or int(act_t[-1]) >= n_ts:
        raise ValueError(f"active_time_indices out of bounds for n_ts={n_ts}.")

    Psi, Phi = build_blagoveshchenskii_kernels(basis, grid, quadrature=quadrature)
    n_act_t = int(act_t.size)
    Psi_act = np.ascontiguousarray(Psi[act_t, :], dtype=np.float64)
    Phi_act = np.ascontiguousarray(Phi[act_t, :], dtype=np.float64)

    # Half 1: M_row[a, k, i, j] = M[act_t[a], k, i, j]
    M_row = np.zeros((n_act_t, n_xs, n_ts, n_xs), dtype=np.float64)
    for i in range(n_ts):
        s = int(shifts[i])
        M_row[:, :, i, :] += np.tensordot(Psi_act[:, s:], D_arr[:, :, : n_tr - s], axes=([1], [2]))
    for a, i_a in enumerate(act_t):
        s = int(shifts[int(i_a)])
        if s < n_tr_T:
            t2 = np.tensordot(Phi[:, s:n_tr_T], D_arr[:, :, : n_tr_T - s], axes=([1], [2]))
            M_row[a, :, :, :] -= t2.transpose(2, 0, 1)

    # Half 2: M_col_T[a, k, i, j] = M[i, j, act_t[a], k]
    M_col_T = np.zeros((n_act_t, n_xs, n_ts, n_xs), dtype=np.float64)
    for a, i_a in enumerate(act_t):
        s = int(shifts[int(i_a)])
        t1c = np.tensordot(Psi[:, s:], D_arr[:, :, : n_tr - s], axes=([1], [2]))
        M_col_T[a, :, :, :] += t1c.transpose(2, 0, 1)
    for i in range(n_ts):
        s = int(shifts[i])
        if s < n_tr_T:
            t2c = np.tensordot(Phi_act[:, s:n_tr_T], D_arr[:, :, : n_tr_T - s], axes=([1], [2]))
            # t2c has axes (a, k, j) matching M_col_T[:, :, i, :]
            M_col_T[:, :, i, :] -= t2c

    n_act = n_act_t * n_xs
    n_full = n_ts * n_xs
    K_act_full = np.ascontiguousarray(
        0.5 * (M_row + M_col_T).reshape(n_act, n_full), dtype=np.float64
    )
    active_flat = (act_t[:, None] * n_xs + np.arange(n_xs, dtype=np.int64)[None, :]).reshape(-1)
    K_act_raw = K_act_full[:, active_flat]
    K_act = np.ascontiguousarray(0.5 * (K_act_raw + K_act_raw.T), dtype=np.float64)
    return K_act, K_act_full, active_flat


def assemble_subhorizon_collar_connecting_blocks(
    dataset: Any,
    T_sub: float,
    r: float,
    *,
    right_unclamped: int | None = None,
    quadrature: str = "auto",
    tol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, BSplineBasis, RecordingGrid]:
    """Assemble memory-lean active collar blocks ``(K_act, K_act_full, active_flat)`` at sub-horizon ``T_sub``.

    Slices ``dataset.D[:, :, :grid_sub.n_tr]`` from a ``[0, 2T]`` ``TraceDataset`` and delegates
    to ``assemble_collar_connecting_blocks``, avoiding full dense ``K_tilde^{T_sub}`` allocation
    for long-horizon Step 2 (Moving Sources) runs.
    """
    tau = float(T_sub)
    r_val = float(r)
    if tau <= 0.0 or tau > float(dataset.T) + 1e-12:
        raise ValueError(
            f"Require 0 < T_sub <= dataset.T ({dataset.T}), got T_sub={T_sub}."
        )
    if r_val <= 0.0:
        raise ValueError(f"Collar radius r must be positive, got {r}.")
    ru = int(dataset.right_unclamped) if right_unclamped is None else int(right_unclamped)
    basis_sub = BSplineBasis.from_dt_s(
        T=tau,
        dt_s=float(dataset.dt_s),
        degree=int(dataset.spline_degree),
        right_unclamped=ru,
    )
    grid_sub = basis_sub.recording_grid(substeps_per_spline=int(dataset.substeps_per_spline))
    if grid_sub.n_tr > int(dataset.D.shape[2]):
        raise ValueError(
            f"Sub-horizon grid requires {grid_sub.n_tr} recording samples, "
            f"but dataset.D only has {dataset.D.shape[2]}."
        )
    threshold = (basis_sub.T - r_val) - float(tol) * basis_sub.dt_s
    active_t = np.flatnonzero(basis_sub.knots >= threshold)
    D_sub = np.asarray(dataset.D[:, :, : grid_sub.n_tr], dtype=np.float64)
    K_act, K_act_full, active_flat = assemble_collar_connecting_blocks(
        D_sub, basis_sub, grid_sub, active_t, quadrature=quadrature
    )
    return K_act, K_act_full, active_flat, basis_sub, grid_sub


class ConnectingLinearOperator(LinearOperator):
    """Matrix-free FFT implementation of ``v -> K_tilde v = 0.5 * (M v + M^T v)``.

    Avoids dense ``O(N^2)`` memory for large control dimensions (``N > 40,000``) while
    matching dense ``assemble_connecting_matrix`` to machine precision.
    """

    def __init__(
        self,
        D: np.ndarray,
        basis: BSplineBasis,
        grid: RecordingGrid,
        quadrature: str = "auto",
    ) -> None:
        D_arr = np.asarray(D, dtype=np.float64)
        if D_arr.ndim != 3 or D_arr.shape[0] != D_arr.shape[1] or D_arr.shape[2] != grid.n_tr:
            raise ValueError(
                f"Expected D of shape (N_xs, N_xs, {grid.n_tr}), got {D_arr.shape}."
            )

        self.n_xs = int(D_arr.shape[0])
        self.n_ts = int(basis.n_ts)
        self.n_tr = int(grid.n_tr)
        self.n_tr_T = int(grid.n_tr_T)
        self.shifts = grid.shifts.astype(np.int64, copy=True)
        self.quadrature = resolve_shifted_quadrature(
            basis, grid, quadrature, warn_unclamped_trap=False
        )

        self._Psi, self._Phi = build_blagoveshchenskii_kernels(basis, grid, quadrature=quadrature)

        # Zero-padded length >= 2 * n_tr - 1 guarantees zero circular wrap-around.
        # Store frequency-first (n_freq, N_xs, N_xs) for fast multi-threaded batched BLAS matmul.
        self._n_fft = int(next_fast_len(2 * self.n_tr - 1))
        self._D_fft = np.ascontiguousarray(
            rfft(D_arr, n=self._n_fft, axis=2).transpose(2, 0, 1)
        )  # (n_freq, N_xs, N_xs)

        n_total = self.n_ts * self.n_xs
        super().__init__(dtype=np.float64, shape=(n_total, n_total))

    def apply_M(self, v: np.ndarray) -> np.ndarray:
        """Apply the unsymmetrized connecting operator ``M v``."""
        V = np.asarray(v, dtype=np.float64).reshape(self.n_ts, self.n_xs)
        n_fft = self._n_fft

        # Term 1: Psi @ (D * X)^T where X[j, shifts[i]] = V[i, j]
        X = np.zeros((self.n_xs, self.n_tr), dtype=np.float64)
        X[:, self.shifts] = V.T
        X_fft = rfft(X, n=n_fft, axis=1)  # (N_xs, n_freq)
        W_fft = np.matmul(self._D_fft, X_fft.T[:, :, None])[:, :, 0].T
        W = irfft(W_fft, n=n_fft, axis=1)[:, : self.n_tr]
        term1 = self._Psi @ W.T  # (N_ts, N_xs)

        # Term 2: cross-correlation of Z = V^T @ Phi with D along time, sampled at shifts
        # Uses sum_j Z_{j,f} conj(D_{f,j,k}) = conj(sum_j conj(Z_{j,f}) D_{f,j,k}) with zero D_fft copy.
        Z = V.T @ self._Phi  # (N_xs, N_tr_T)
        Z_fft = rfft(Z, n=n_fft, axis=1)  # (N_xs, n_freq)
        C_fft = np.conj(np.matmul(np.conj(Z_fft.T)[:, None, :], self._D_fft)[:, 0, :]).T
        C_time = irfft(C_fft, n=n_fft, axis=1)
        term2 = C_time[:, self.shifts].T  # (N_ts, N_xs)

        return (term1 - term2).reshape(-1)

    def apply_M_T(self, u: np.ndarray) -> np.ndarray:
        """Apply the transpose ``M^T u``."""
        U = np.asarray(u, dtype=np.float64).reshape(self.n_ts, self.n_xs)
        n_fft = self._n_fft

        # Term 1 transpose: cross-correlation of Q = U^T @ Psi with D along time, sampled at shifts
        # sum_k Q_{k,f} conj(D_{f,k,j}) = conj(sum_k conj(Q_{k,f}) D_{f,k,j})
        Q = U.T @ self._Psi  # (N_xs, N_tr)
        Q_fft = rfft(Q, n=n_fft, axis=1)
        R_fft = np.conj(np.matmul(np.conj(Q_fft.T)[:, None, :], self._D_fft)[:, 0, :]).T
        R_time = irfft(R_fft, n=n_fft, axis=1)
        term1_T = R_time[:, self.shifts].T  # (N_ts, N_xs)

        # Term 2 transpose: -Phi @ (D * S)^T where S[k, shifts[i']] = U[i', k]
        S = np.zeros((self.n_xs, self.n_tr), dtype=np.float64)
        S[:, self.shifts] = U.T
        S_fft = rfft(S, n=n_fft, axis=1)
        W2_fft = np.matmul(self._D_fft, S_fft.T[:, :, None])[:, :, 0].T
        W2 = irfft(W2_fft, n=n_fft, axis=1)[:, : self.n_tr_T]
        term2_T = self._Phi @ W2.T  # (N_ts, N_xs)

        return (term1_T - term2_T).reshape(-1)

    def _matvec(self, x: np.ndarray) -> np.ndarray:
        x_flat = np.asarray(x, dtype=np.float64).reshape(-1)
        return 0.5 * (self.apply_M(x_flat) + self.apply_M_T(x_flat))

    def _rmatvec(self, x: np.ndarray) -> np.ndarray:
        return self._matvec(x)

    def estimate_asymmetry_rel(self, n_probes: int = 8, seed: int = 0) -> float:
        """Estimate pre-symmetrization asymmetry ``||M - M^T||_F / ||M||_F`` via randomized probes."""
        if n_probes < 1:
            raise ValueError(f"n_probes must be >= 1, got {n_probes}")
        rng = np.random.default_rng(int(seed))
        n = self.shape[0]
        diff_sq = 0.0
        norm_sq = 0.0
        for _ in range(int(n_probes)):
            v = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=n)
            mv = self.apply_M(v)
            mtv = self.apply_M_T(v)
            d = mv - mtv
            diff_sq += float(np.dot(d, d))
            norm_sq += float(np.dot(mv, mv))
        return float(np.sqrt(diff_sq / norm_sq)) if norm_sq > 0.0 else 0.0

    def restricted(self, active_indices: np.ndarray) -> LinearOperator:
        """Return a symmetric ``LinearOperator`` representing ``K_tilde[I, I]``."""
        idx = np.asarray(active_indices, dtype=np.int64).reshape(-1)
        n_act = int(idx.size)
        n_full = self.shape[0]

        def _mv(v_act: np.ndarray) -> np.ndarray:
            v_full = np.zeros(n_full, dtype=np.float64)
            v_full[idx] = np.asarray(v_act, dtype=np.float64).reshape(-1)
            out_full = self._matvec(v_full)
            return out_full[idx]

        return LinearOperator(shape=(n_act, n_act), matvec=_mv, rmatvec=_mv, dtype=np.float64)
