"""Uniformly shifted cubic B-spline temporal basis, exact Gram matrix, and Blagoveshchenskii kernels."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import scipy.sparse as sp


# Exact inner products int_R B_3(xi) B_3(xi - d) dxi for d = 0, 1, 2, 3
_BSPLINE3_GRAM_DIAG = (
    151.0 / 315.0,
    397.0 / 1680.0,
    1.0 / 42.0,
    1.0 / 5040.0,
)

# Exact first-derivative inner products int_R B_3'(xi) B_3'(xi - d) dxi for d = 0, 1, 2, 3
# Note row sum = 2/3 + 2 * (-1/8 - 1/5 - 1/120) = 2/3 - 2/3 = 0.
_BSPLINE3_STIFF_DIAG = (
    2.0 / 3.0,
    -1.0 / 8.0,
    -1.0 / 5.0,
    -1.0 / 120.0,
)


def eval_cubic_bspline(xi: float | np.ndarray) -> float | np.ndarray:
    """Evaluate the reference cubic B-spline ``B_3(xi)`` supported on ``[0, 4]`` in ``float64``."""
    is_scalar = np.isscalar(xi)
    if is_scalar:
        x = float(xi)
        if x <= 0.0 or x >= 4.0:
            return 0.0
        if x < 1.0:
            return (x * x * x) / 6.0
        if x < 2.0:
            return ((-3.0 * x + 12.0) * x - 12.0) * x / 6.0 + (4.0 / 6.0)
        if x < 3.0:
            return ((3.0 * x - 24.0) * x + 60.0) * x / 6.0 - (44.0 / 6.0)
        u = 4.0 - x
        return (u * u * u) / 6.0

    arr = np.asarray(xi, dtype=np.float64)
    out = np.zeros_like(arr, dtype=np.float64)

    m0 = (arr > 0.0) & (arr < 1.0)
    if np.any(m0):
        x = arr[m0]
        out[m0] = (x * x * x) / 6.0

    m1 = (arr >= 1.0) & (arr < 2.0)
    if np.any(m1):
        x = arr[m1]
        out[m1] = (((-3.0 * x + 12.0) * x - 12.0) * x + 4.0) / 6.0

    m2 = (arr >= 2.0) & (arr < 3.0)
    if np.any(m2):
        x = arr[m2]
        out[m2] = (((3.0 * x - 24.0) * x + 60.0) * x - 44.0) / 6.0

    m3 = (arr >= 3.0) & (arr < 4.0)
    if np.any(m3):
        u = 4.0 - arr[m3]
        out[m3] = (u * u * u) / 6.0

    return out


def eval_cubic_bspline_d2(xi: float | np.ndarray) -> float | np.ndarray:
    """Evaluate exact second derivative ``B_3''(xi)`` (continuous piecewise linear on ``[0, 4]``)."""
    is_scalar = np.isscalar(xi)
    if is_scalar:
        x = float(xi)
        if x <= 0.0 or x >= 4.0:
            return 0.0
        if x < 1.0:
            return x
        if x < 2.0:
            return 4.0 - 3.0 * x
        if x < 3.0:
            return 3.0 * x - 8.0
        return 4.0 - x

    arr = np.asarray(xi, dtype=np.float64)
    out = np.zeros_like(arr, dtype=np.float64)

    m0 = (arr > 0.0) & (arr < 1.0)
    if np.any(m0):
        out[m0] = arr[m0]

    m1 = (arr >= 1.0) & (arr < 2.0)
    if np.any(m1):
        out[m1] = 4.0 - 3.0 * arr[m1]

    m2 = (arr >= 2.0) & (arr < 3.0)
    if np.any(m2):
        out[m2] = 3.0 * arr[m2] - 8.0

    m3 = (arr >= 3.0) & (arr < 4.0)
    if np.any(m3):
        out[m3] = 4.0 - arr[m3]

    return out


def eval_cubic_bspline_d1(xi: float | np.ndarray) -> float | np.ndarray:
    """Evaluate exact first derivative ``B_3'(xi)`` (``C^1`` piecewise quadratic on ``[0, 4]``)."""
    is_scalar = np.isscalar(xi)
    if is_scalar:
        x = float(xi)
        if x <= 0.0 or x >= 4.0:
            return 0.0
        if x < 1.0:
            return 0.5 * x * x
        if x < 2.0:
            return (-1.5 * x + 4.0) * x - 2.0
        if x < 3.0:
            return (1.5 * x - 8.0) * x + 10.0
        u = 4.0 - x
        return -0.5 * u * u

    arr = np.asarray(xi, dtype=np.float64)
    out = np.zeros_like(arr, dtype=np.float64)

    m0 = (arr > 0.0) & (arr < 1.0)
    if np.any(m0):
        x = arr[m0]
        out[m0] = 0.5 * x * x

    m1 = (arr >= 1.0) & (arr < 2.0)
    if np.any(m1):
        x = arr[m1]
        out[m1] = (-1.5 * x + 4.0) * x - 2.0

    m2 = (arr >= 2.0) & (arr < 3.0)
    if np.any(m2):
        x = arr[m2]
        out[m2] = (1.5 * x - 8.0) * x + 10.0

    m3 = (arr >= 3.0) & (arr < 4.0)
    if np.any(m3):
        u = 4.0 - arr[m3]
        out[m3] = -0.5 * u * u

    return out


def bspline_d1(t: float | np.ndarray, dt_s: float) -> float | np.ndarray:
    """Evaluate exact ``psi_0'(t) = (1 / dt_s) * B_3'(t / dt_s)`` in ``float64``."""
    dt = float(dt_s)
    if dt <= 0.0:
        raise ValueError(f"dt_s must be positive, got {dt_s}")
    inv_dt = 1.0 / dt
    if np.isscalar(t):
        return float(eval_cubic_bspline_d1(float(t) / dt)) * inv_dt
    arr = np.asarray(t, dtype=np.float64)
    return np.asarray(eval_cubic_bspline_d1(arr / dt), dtype=np.float64) * inv_dt


def bspline_d2(t: float | np.ndarray, dt_s: float) -> float | np.ndarray:
    """Evaluate exact ``psi_0''(t) = (1 / dt_s^2) * B_3''(t / dt_s)`` in ``float64``."""
    dt = float(dt_s)
    if dt <= 0.0:
        raise ValueError(f"dt_s must be positive, got {dt_s}")
    inv_dt2 = 1.0 / (dt * dt)
    if np.isscalar(t):
        return float(eval_cubic_bspline_d2(float(t) / dt)) * inv_dt2
    arr = np.asarray(t, dtype=np.float64)
    return np.asarray(eval_cubic_bspline_d2(arr / dt), dtype=np.float64) * inv_dt2


def eval_cubic_bspline_antiderivative(xi: float | np.ndarray) -> float | np.ndarray:
    """Evaluate exact ``I_3(xi) = int_0^xi B_3(u) du`` (piecewise degree-4, ``0`` for ``xi<=0``, ``1`` for ``xi>=4``)."""
    is_scalar = np.isscalar(xi)
    arr = np.asarray(xi, dtype=np.float64)
    out = np.zeros_like(arr, dtype=np.float64)

    m0 = (arr > 0.0) & (arr < 1.0)
    if np.any(m0):
        x = arr[m0]
        out[m0] = (x**4) / 24.0

    m1 = (arr >= 1.0) & (arr < 2.0)
    if np.any(m1):
        x = arr[m1]
        out[m1] = ((((-3.0 * x + 16.0) * x - 24.0) * x + 16.0) * x - 4.0) / 24.0

    m2 = (arr >= 2.0) & (arr < 3.0)
    if np.any(m2):
        x = arr[m2]
        out[m2] = ((((3.0 * x - 32.0) * x + 120.0) * x - 176.0) * x + 92.0) / 24.0

    m3 = (arr >= 3.0) & (arr < 4.0)
    if np.any(m3):
        u = 4.0 - arr[m3]
        out[m3] = 1.0 - (u**4) / 24.0

    out[arr >= 4.0] = 1.0

    if is_scalar:
        return float(out)
    return out


@dataclass(frozen=True)
class RecordingGrid:
    """Uniform Dirichlet trace recording grid ``t_n = n * dt_r`` on ``[0, 2T]``."""

    T: float
    dt_r: float
    substeps_per_spline: int
    n_tr_T: int
    n_tr: int
    shifts: np.ndarray
    times: np.ndarray

    @property
    def times_T(self) -> np.ndarray:
        """Recording instants on ``[0, T]`` (inclusive of ``T``)."""
        return self.times[: self.n_tr_T]


@dataclass(frozen=True)
class CubicBSplineBasis:
    """Uniformly shifted cubic B-spline control basis on ``[0, T]``.

    Defines ``n_ts`` basis functions ``psi_i(t) = B_3((t - t_i) / dt_s)`` with
    ``t_i = i * dt_s`` and ``dt_s = T / (n_ts + 3)`` so every basis function satisfies
    ``supp(psi_i) = [t_i, t_i + 4 * dt_s] subset [0, T]``.
    """

    T: float
    n_ts: int

    def __post_init__(self) -> None:
        if self.T <= 0.0:
            raise ValueError(f"T must be strictly positive, got {self.T}")
        if self.n_ts < 1:
            raise ValueError(f"n_ts must be >= 1, got {self.n_ts}")

    @classmethod
    def from_dt_s(cls, T: float, dt_s: float) -> CubicBSplineBasis:
        """Construct from knot spacing ``dt_s`` (must divide ``T`` with ``T / dt_s >= 4``)."""
        if dt_s <= 0.0:
            raise ValueError(f"dt_s must be positive, got {dt_s}")
        ratio = T / dt_s
        n_intervals = round(ratio)
        if abs(n_intervals * dt_s - T) > 1e-10 * max(1.0, T):
            raise ValueError(
                f"T={T} must be an integer multiple of dt_s={dt_s} (got ratio {ratio})."
            )
        if n_intervals < 4:
            raise ValueError(f"Need T / dt_s >= 4 for at least one spline, got {n_intervals}.")
        return cls(T=float(T), n_ts=int(n_intervals - 3))

    @property
    def dt_s(self) -> float:
        return self.T / float(self.n_ts + 3)

    @property
    def n_intervals(self) -> int:
        return self.n_ts + 3

    @property
    def knots(self) -> np.ndarray:
        """Start times ``t_i = i * dt_s`` for ``i = 0, ..., n_ts - 1``."""
        return np.arange(self.n_ts, dtype=np.float64) * self.dt_s

    @property
    def support_end_psi0(self) -> float:
        """End of compact support ``4 * dt_s`` of the reference spline ``psi_0``."""
        return 4.0 * self.dt_s

    def eval_psi0(self, t: float | np.ndarray) -> float | np.ndarray:
        """Evaluate the reference spline ``psi_0(t) = B_3(t / dt_s)``."""
        return eval_cubic_bspline(t / self.dt_s)

    def eval_psi0_d1(self, t: float | np.ndarray) -> float | np.ndarray:
        """Evaluate the analytical first derivative ``psi_0'(t)`` of the reference spline."""
        return bspline_d1(t, self.dt_s)

    def eval_psi0_d2(self, t: float | np.ndarray) -> float | np.ndarray:
        """Evaluate the analytical second derivative ``psi_0''(t)`` of the reference spline."""
        return bspline_d2(t, self.dt_s)

    def eval_active(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(indices, values)`` of the at most 4 splines nonzero at scalar time ``t``."""
        xi = float(t) / self.dt_s
        if xi <= 0.0 or xi >= float(self.n_ts + 3):
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        # Need 0 < xi - i < 4  <=>  xi - 4 < i < xi
        i_min = max(0, int(math.floor(xi)) - 3)
        i_max = min(self.n_ts - 1, int(math.floor(xi)))
        if i_min > i_max:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        idx = np.arange(i_min, i_max + 1, dtype=np.int64)
        vals = np.asarray(eval_cubic_bspline(xi - idx), dtype=np.float64)
        mask = vals != 0.0
        return idx[mask], vals[mask]

    def eval_active_d2(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(indices, d2_values)`` of the at most 4 splines with nonzero ``psi_i''(t)``."""
        xi = float(t) / self.dt_s
        if xi <= 0.0 or xi >= float(self.n_ts + 3):
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        i_min = max(0, int(math.floor(xi)) - 3)
        i_max = min(self.n_ts - 1, int(math.floor(xi)))
        if i_min > i_max:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        idx = np.arange(i_min, i_max + 1, dtype=np.int64)
        inv_dt2 = 1.0 / (self.dt_s * self.dt_s)
        vals = np.asarray(eval_cubic_bspline_d2(xi - idx), dtype=np.float64) * inv_dt2
        mask = vals != 0.0
        return idx[mask], vals[mask]

    def eval_matrix(self, times: np.ndarray) -> np.ndarray:
        """Evaluate all ``n_ts`` basis functions at ``times``, returning shape ``(n_ts, len(times))``."""
        t_arr = np.asarray(times, dtype=np.float64).reshape(1, -1)
        t_i = self.knots.reshape(-1, 1)
        return np.asarray(eval_cubic_bspline((t_arr - t_i) / self.dt_s), dtype=np.float64)

    def gram_matrix(self) -> sp.csc_matrix:
        """Assemble the exact sparse 7-diagonal symmetric temporal Gram matrix ``G_t``."""
        n = self.n_ts
        dt_s = self.dt_s
        diags: list[np.ndarray] = []
        offsets: list[int] = []
        for d, val in enumerate(_BSPLINE3_GRAM_DIAG):
            if d >= n:
                break
            entry = np.full(n - d, val * dt_s, dtype=np.float64)
            diags.append(entry)
            offsets.append(d)
            if d > 0:
                diags.append(entry)
                offsets.append(-d)
        return sp.diags(diags, offsets=offsets, shape=(n, n), format="csc", dtype=np.float64)

    def stiffness_matrix(self) -> sp.csc_matrix:
        """Assemble the exact sparse 7-diagonal SPD temporal ``H^1`` stiffness matrix ``K_t``.

        Entry ``(i, m)`` equals ``int_0^T psi_i'(t) psi_m'(t) dt = (1 / dt_s) * int_R B_3'(xi) B_3'(xi - |i-m|) dxi``.
        Because every spline vanishes at ``t = 0`` and ``t = T`` (``H_0^2(0, T)``), ``K_t`` is
        strictly symmetric positive definite.
        """
        n = self.n_ts
        inv_dt = 1.0 / self.dt_s
        diags: list[np.ndarray] = []
        offsets: list[int] = []
        for d, val in enumerate(_BSPLINE3_STIFF_DIAG):
            if d >= n:
                break
            entry = np.full(n - d, val * inv_dt, dtype=np.float64)
            diags.append(entry)
            offsets.append(d)
            if d > 0:
                diags.append(entry)
                offsets.append(-d)
        return sp.diags(diags, offsets=offsets, shape=(n, n), format="csc", dtype=np.float64)

    def volume_rhs(self) -> np.ndarray:
        """Exact temporal RHS vector ``int_0^T (T - t) psi_i(t) dt = dt_s * (T - t_i - 2 * dt_s)``."""
        return self.dt_s * (self.T - self.knots - 2.0 * self.dt_s)

    def recording_grid(self, substeps_per_spline: int = 10) -> RecordingGrid:
        """Create a uniform recording grid on ``[0, 2T]`` with ``dt_r = dt_s / substeps_per_spline``."""
        r = int(substeps_per_spline)
        if r < 1:
            raise ValueError(f"substeps_per_spline must be >= 1, got {r}")
        dt_r = self.dt_s / float(r)
        n_T = self.n_intervals * r
        n_tr_T = n_T + 1
        n_tr = 2 * n_T + 1
        times = np.arange(n_tr, dtype=np.float64) * dt_r
        shifts = np.arange(self.n_ts, dtype=np.int64) * r
        return RecordingGrid(
            T=self.T,
            dt_r=dt_r,
            substeps_per_spline=r,
            n_tr_T=n_tr_T,
            n_tr=n_tr,
            shifts=shifts,
            times=times,
        )


def quadrature_weights(n_points: int, dt_r: float, rule: str = "simpson") -> np.ndarray:
    """Return 1D composite quadrature weights on ``n_points`` uniform nodes spaced by ``dt_r``."""
    if n_points < 2:
        raise ValueError(f"Need at least 2 quadrature points, got {n_points}")
    n_sub = n_points - 1

    if rule == "auto":
        rule = "simpson" if (n_sub % 2 == 0 and n_points >= 3) else "trapezoidal"

    if rule == "trapezoidal":
        w = np.full(n_points, float(dt_r), dtype=np.float64)
        w[0] *= 0.5
        w[-1] *= 0.5
        return w

    if rule == "simpson":
        if n_sub % 2 != 0:
            raise ValueError(
                f"Composite Simpson's rule requires an even number of subintervals, got {n_sub} "
                f"(n_points={n_points}). Choose an even substeps_per_spline or rule='trapezoidal'."
            )
        w = np.empty(n_points, dtype=np.float64)
        w[0] = 1.0
        w[-1] = 1.0
        w[1:-1:2] = 4.0
        w[2:-2:2] = 2.0
        w *= float(dt_r) / 3.0
        return w

    raise ValueError(f"Unsupported quadrature rule {rule!r}; expected 'simpson', 'trapezoidal', or 'auto'.")


def build_blagoveshchenskii_kernels(
    basis: CubicBSplineBasis,
    grid: RecordingGrid,
    quadrature: str = "simpson",
) -> tuple[np.ndarray, np.ndarray]:
    """Build quadrature-weighted analytical temporal kernels ``(Psi, Phi)`` in ``float64``.

    Returns
    -------
    Psi:
        Array of shape ``(n_ts, n_tr)`` with ``Psi[i', n] = w_2T[n] * Psi_{i'}(t_n)`` on ``[0, 2T]``,
        where ``Psi_{i'}(s) = 0.5 * int_0^{min(s, 2T - s)} psi_{i'}(t) dt``.
    Phi:
        Array of shape ``(n_ts, n_tr_T)`` with ``Phi[i, n] = w_T[n] * Phi_i(t_n)`` on ``[0, T]``,
        where ``Phi_i(t) = 0.5 * int_t^T psi_i(s) ds``.
    """
    dt_s = basis.dt_s
    t_i = basis.knots.reshape(-1, 1)

    # Term 1 kernel on [0, 2T]: upper limit is min(s, 2T - s)
    s = grid.times
    s_folded = np.minimum(s, 2.0 * basis.T - s).reshape(1, -1)
    psi_raw = 0.5 * dt_s * np.asarray(
        eval_cubic_bspline_antiderivative((s_folded - t_i) / dt_s), dtype=np.float64
    )
    w_2T = quadrature_weights(grid.n_tr, grid.dt_r, rule=quadrature)
    Psi = psi_raw * w_2T.reshape(1, -1)

    # Term 2 kernel on [0, T]: 0.5 * int_t^T psi_i(s) ds = 0.5 * dt_s * (1 - I_3((t - t_i)/dt_s))
    t_T = grid.times_T.reshape(1, -1)
    phi_raw = 0.5 * dt_s * (
        1.0 - np.asarray(eval_cubic_bspline_antiderivative((t_T - t_i) / dt_s), dtype=np.float64)
    )
    w_T = quadrature_weights(grid.n_tr_T, grid.dt_r, rule=quadrature)
    Phi = phi_raw * w_T.reshape(1, -1)

    return np.ascontiguousarray(Psi, dtype=np.float64), np.ascontiguousarray(Phi, dtype=np.float64)
