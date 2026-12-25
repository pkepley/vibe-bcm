"""Uniformly shifted cardinal B-spline temporal basis (degree p >= 3), exact Gram/stiffness matrices, and Blagoveshchenskii kernels."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import math
import warnings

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

def _validate_spline_degree(degree: int) -> int:
    p = int(degree)
    if p < 2:
        raise ValueError(f"Temporal B-spline degree must be >= 2 (recommended 3, 4, or 5), got {degree}.")
    return p


@lru_cache(maxsize=32)
def _cardinal_bspline_at_integers_exact(degree: int) -> tuple[Fraction, ...]:
    """Return exact rational values ``(B_p(0), B_p(1), ..., B_p(p))`` via Cox-de Boor."""
    v = [Fraction(1, 1)]
    for r in range(1, degree + 1):
        nxt = [Fraction(0, 1)] * (r + 1)
        for j in range(r + 1):
            acc = Fraction(0, 1)
            if j < r:
                acc += Fraction(j, r) * v[j]
            if j > 0:
                acc += Fraction(r + 1 - j, r) * v[j - 1]
            nxt[j] = acc
        v = nxt
    return tuple(v)


@lru_cache(maxsize=32)
def cardinal_bspline_gram_diags(degree: int = 3) -> tuple[float, ...]:
    """Return exact inner products ``int_R B_p(xi) B_p(xi - d) dxi = B_{2p+1}(p + 1 + d)`` for ``d = 0..p``."""
    p = _validate_spline_degree(degree)
    if p == 3:
        return _BSPLINE3_GRAM_DIAG
    b_vals = _cardinal_bspline_at_integers_exact(2 * p + 1)
    return tuple(float(b_vals[p + 1 + d]) for d in range(p + 1))


@lru_cache(maxsize=32)
def cardinal_bspline_stiffness_diags(degree: int = 3) -> tuple[float, ...]:
    """Return exact ``H^1`` stiffness entries ``int_R B_p'(xi) B_p'(xi - d) dxi`` for ``d = 0..p``.

    Uses ``B_p'(xi) = B_{p-1}(xi) - B_{p-1}(xi - 1)`` so
    ``int B_p'(xi) B_p'(xi - d) dxi = 2 B_{2p-1}(p + d) - B_{2p-1}(p + d - 1) - B_{2p-1}(p + d + 1)``.
    """
    p = _validate_spline_degree(degree)
    if p == 3:
        return _BSPLINE3_STIFF_DIAG
    b_vals = _cardinal_bspline_at_integers_exact(2 * p - 1)
    n_b = len(b_vals)

    def _get(idx: int) -> Fraction:
        return b_vals[idx] if 0 <= idx < n_b else Fraction(0, 1)

    return tuple(
        float(2 * _get(p + d) - _get(p + d - 1) - _get(p + d + 1))
        for d in range(p + 1)
    )


def _cox_de_boor_unit_scalar(u: float, degree: int) -> list[float]:
    """Compute ``[B_p(j + u) for j in range(p + 1)]`` for ``u in [0, 1)`` with zero cancellation."""
    v = [1.0]
    for r in range(1, degree + 1):
        inv_r = 1.0 / float(r)
        nxt = [0.0] * (r + 1)
        nxt[0] = (u * inv_r) * v[0]
        for j in range(1, r):
            nxt[j] = ((float(j) + u) * v[j] + (float(r + 1 - j) - u) * v[j - 1]) * inv_r
        nxt[r] = ((1.0 - u) * inv_r) * v[r - 1]
        v = nxt
    return v


def _cox_de_boor_unit_array(u: np.ndarray, degree: int) -> list[np.ndarray]:
    """Vectorized ``[B_p(j + u) for j in range(p + 1)]`` for ``u in [0, 1)``."""
    v = [np.ones_like(u, dtype=np.float64)]
    for r in range(1, degree + 1):
        inv_r = 1.0 / float(r)
        nxt: list[np.ndarray] = [None] * (r + 1)  # type: ignore[list-item]
        nxt[0] = (u * inv_r) * v[0]
        for j in range(1, r):
            nxt[j] = ((float(j) + u) * v[j] + (float(r + 1 - j) - u) * v[j - 1]) * inv_r
        nxt[r] = ((1.0 - u) * inv_r) * v[r - 1]
        v = nxt
    return v


def eval_cardinal_bspline(xi: float | np.ndarray, degree: int = 3) -> float | np.ndarray:
    """Evaluate the reference cardinal B-spline ``B_p(xi)`` supported on ``[0, p + 1]`` in ``float64``."""
    p = int(degree)
    if p == 3:
        return eval_cubic_bspline(xi)
    if p < 0:
        raise ValueError(f"degree must be >= 0, got {degree}")

    sup = float(p + 1)
    is_scalar = np.isscalar(xi)
    if is_scalar:
        x = float(xi)
        if p == 0:
            return 1.0 if (0.0 <= x < 1.0) else 0.0
        if x <= 0.0 or x >= sup:
            return 0.0
        k = int(math.floor(x))
        if k < 0 or k > p:
            return 0.0
        return float(_cox_de_boor_unit_scalar(x - float(k), p)[k])

    arr = np.asarray(xi, dtype=np.float64)
    out = np.zeros_like(arr, dtype=np.float64)
    if p == 0:
        out[(arr >= 0.0) & (arr < 1.0)] = 1.0
        return out
    mask = (arr > 0.0) & (arr < sup)
    if not np.any(mask):
        return out
    xm = arr[mask]
    k_arr = np.floor(xm).astype(np.int64)
    u = xm - k_arr
    vals = _cox_de_boor_unit_array(u, p)
    res = np.zeros_like(xm, dtype=np.float64)
    for j in range(p + 1):
        mj = k_arr == j
        if np.any(mj):
            res[mj] = vals[j][mj]
    out[mask] = res
    return out


def eval_cardinal_bspline_d1(xi: float | np.ndarray, degree: int = 3) -> float | np.ndarray:
    """Evaluate exact first derivative ``B_p'(xi) = B_{p-1}(xi) - B_{p-1}(xi - 1)``."""
    p = _validate_spline_degree(degree)
    if p == 3:
        return eval_cubic_bspline_d1(xi)
    if np.isscalar(xi):
        x = float(xi)
        if x <= 0.0 or x >= float(p + 1):
            return 0.0
        return float(eval_cardinal_bspline(x, p - 1)) - float(eval_cardinal_bspline(x - 1.0, p - 1))
    arr = np.asarray(xi, dtype=np.float64)
    return np.asarray(eval_cardinal_bspline(arr, p - 1), dtype=np.float64) - np.asarray(
        eval_cardinal_bspline(arr - 1.0, p - 1), dtype=np.float64
    )


def eval_cardinal_bspline_d2(xi: float | np.ndarray, degree: int = 3) -> float | np.ndarray:
    """Evaluate exact second derivative ``B_p''(xi) = B_{p-2}(xi) - 2 B_{p-2}(xi - 1) + B_{p-2}(xi - 2)``."""
    p = _validate_spline_degree(degree)
    if p == 3:
        return eval_cubic_bspline_d2(xi)
    if np.isscalar(xi):
        x = float(xi)
        if x <= 0.0 or x >= float(p + 1):
            return 0.0
        return (
            float(eval_cardinal_bspline(x, p - 2))
            - 2.0 * float(eval_cardinal_bspline(x - 1.0, p - 2))
            + float(eval_cardinal_bspline(x - 2.0, p - 2))
        )
    arr = np.asarray(xi, dtype=np.float64)
    return (
        np.asarray(eval_cardinal_bspline(arr, p - 2), dtype=np.float64)
        - 2.0 * np.asarray(eval_cardinal_bspline(arr - 1.0, p - 2), dtype=np.float64)
        + np.asarray(eval_cardinal_bspline(arr - 2.0, p - 2), dtype=np.float64)
    )


def eval_cardinal_bspline_antiderivative(
    xi: float | np.ndarray, degree: int = 3
) -> float | np.ndarray:
    """Evaluate exact ``I_p(xi) = int_0^xi B_p(u) du`` (``0`` for ``xi <= 0``, ``1`` for ``xi >= p + 1``).

    Uses the exact identity ``I_p(k + u) = sum_{j=0}^k B_{p+1}(j + u)`` for ``0 <= k <= p`` and
    ``u in [0, 1)``, which sums strictly non-negative Cox-de Boor values with zero cancellation.
    """
    p = _validate_spline_degree(degree)
    if p == 3:
        return eval_cubic_bspline_antiderivative(xi)

    sup = float(p + 1)
    is_scalar = np.isscalar(xi)
    if is_scalar:
        x = float(xi)
        if x <= 0.0:
            return 0.0
        if x >= sup:
            return 1.0
        k = int(math.floor(x))
        vals = _cox_de_boor_unit_scalar(x - float(k), p + 1)
        return float(sum(vals[: k + 1]))

    arr = np.asarray(xi, dtype=np.float64)
    out = np.zeros_like(arr, dtype=np.float64)
    out[arr >= sup] = 1.0
    mask = (arr > 0.0) & (arr < sup)
    if not np.any(mask):
        return out
    xm = arr[mask]
    k_arr = np.floor(xm).astype(np.int64)
    u = xm - k_arr
    vals = _cox_de_boor_unit_array(u, p + 1)
    # Cumulative sums S[k] = sum_{j=0}^k B_{p+1}(j + u)
    cum = np.zeros_like(xm, dtype=np.float64)
    res = np.zeros_like(xm, dtype=np.float64)
    for j in range(p + 1):
        cum = cum + vals[j]
        mj = k_arr == j
        if np.any(mj):
            res[mj] = cum[mj]
    out[mask] = res
    return out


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


def bspline_d1(
    t: float | np.ndarray, dt_s: float, degree: int = 3
) -> float | np.ndarray:
    """Evaluate exact ``psi_0'(t) = (1 / dt_s) * B_p'(t / dt_s)`` in ``float64``."""
    dt = float(dt_s)
    if dt <= 0.0:
        raise ValueError(f"dt_s must be positive, got {dt_s}")
    inv_dt = 1.0 / dt
    if np.isscalar(t):
        return float(eval_cardinal_bspline_d1(float(t) / dt, degree=degree)) * inv_dt
    arr = np.asarray(t, dtype=np.float64)
    return np.asarray(eval_cardinal_bspline_d1(arr / dt, degree=degree), dtype=np.float64) * inv_dt


def bspline_d2(
    t: float | np.ndarray, dt_s: float, degree: int = 3
) -> float | np.ndarray:
    """Evaluate exact ``psi_0''(t) = (1 / dt_s^2) * B_p''(t / dt_s)`` in ``float64``."""
    dt = float(dt_s)
    if dt <= 0.0:
        raise ValueError(f"dt_s must be positive, got {dt_s}")
    inv_dt2 = 1.0 / (dt * dt)
    if np.isscalar(t):
        return float(eval_cardinal_bspline_d2(float(t) / dt, degree=degree)) * inv_dt2
    arr = np.asarray(t, dtype=np.float64)
    return np.asarray(eval_cardinal_bspline_d2(arr / dt, degree=degree), dtype=np.float64) * inv_dt2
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
class BSplineBasis:
    """Uniformly shifted cardinal B-spline control basis of degree ``p`` on ``[0, T]``.

    Defines ``n_ts`` basis functions ``psi_i(t) = B_p((t - t_i) / dt_s)`` with
    ``t_i = i * dt_s`` and ``dt_s = T / n_intervals``, where
    ``n_intervals = n_ts + degree - right_unclamped``.

    - When ``right_unclamped == 0`` (default), every basis function satisfies
      ``supp(psi_i) = [t_i, t_i + (p + 1) * dt_s] subset [0, T]`` and lies in ``H_0^p(0, T)``.
    - When ``0 < right_unclamped <= degree``, the last ``right_unclamped`` splines cross ``t = T``
      and ramp smoothly to zero on ``(T, T + right_unclamped * dt_s] subset (T, 2T]``, while all
      splines still vanish smoothly at ``t = 0`` (quiescent initial data). At
      ``right_unclamped == degree``, the basis forms an exact partition of unity right up to
      ``t = T`` (eliminating the ``t = T`` boundary-layer standoff in D-to-N volume recovery and
      enabling shallow wave caps down to ``tau = dt_s``).

    Defaults to ``degree=3`` (cubic, ``C^2``, piecewise-linear ``psi_0''``); setting
    ``degree=4`` (quartic, ``C^3``, ``C^1`` ``psi_0''``) or ``degree=5`` (quintic, ``C^4``,
    ``C^2`` ``psi_0''``) suppresses high-frequency P2 optical dispersion excitation under D-to-N
    Dirichlet lifting.
    """

    T: float
    n_ts: int
    degree: int = 3
    right_unclamped: int = 0

    def __post_init__(self) -> None:
        if self.T <= 0.0:
            raise ValueError(f"T must be strictly positive, got {self.T}")
        if self.n_ts < 1:
            raise ValueError(f"n_ts must be >= 1, got {self.n_ts}")
        p = _validate_spline_degree(self.degree)
        r = int(self.right_unclamped)
        if r < 0 or r > p:
            raise ValueError(
                f"right_unclamped must satisfy 0 <= right_unclamped <= degree ({p}), got {self.right_unclamped}"
            )
        n_int = self.n_ts + p - r
        if n_int < p + 1:
            raise ValueError(
                f"Need n_intervals = n_ts + degree - right_unclamped >= {p + 1} so psi_0 fits in [0, T] "
                f"and ramp-down tails fit in [0, 2T], got {n_int}."
            )

    @classmethod
    def from_dt_s(
        cls, T: float, dt_s: float, degree: int = 3, right_unclamped: int = 0
    ) -> BSplineBasis:
        """Construct from knot spacing ``dt_s`` (must divide ``T`` with ``T / dt_s >= degree + 1``)."""
        p = _validate_spline_degree(degree)
        r = int(right_unclamped)
        if r < 0 or r > p:
            raise ValueError(
                f"right_unclamped must satisfy 0 <= right_unclamped <= degree ({p}), got {right_unclamped}"
            )
        if dt_s <= 0.0:
            raise ValueError(f"dt_s must be positive, got {dt_s}")
        ratio = T / dt_s
        n_intervals = round(ratio)
        if abs(n_intervals * dt_s - T) > 1e-10 * max(1.0, T):
            raise ValueError(
                f"T={T} must be an integer multiple of dt_s={dt_s} (got ratio {ratio})."
            )
        if n_intervals < p + 1:
            raise ValueError(
                f"Need T / dt_s >= {p + 1} for at least one degree-{p} spline, got {n_intervals}."
            )
        return cls(T=float(T), n_ts=int(n_intervals - p + r), degree=p, right_unclamped=r)

    @property
    def dt_s(self) -> float:
        return self.T / float(self.n_intervals)

    @property
    def n_intervals(self) -> int:
        return self.n_ts + self.degree - self.right_unclamped

    @property
    def knots(self) -> np.ndarray:
        """Start times ``t_i = i * dt_s`` for ``i = 0, ..., n_ts - 1``."""
        return np.arange(self.n_ts, dtype=np.float64) * self.dt_s

    @property
    def support_end_psi0(self) -> float:
        """End of compact support ``(degree + 1) * dt_s`` of the reference spline ``psi_0``."""
        return float(self.degree + 1) * self.dt_s

    @property
    def min_active_tau(self) -> float:
        """Minimum support duration ``(degree + 1 - right_unclamped) * dt_s`` activating >= 1 spline."""
        return float(self.degree + 1 - self.right_unclamped) * self.dt_s

    @property
    def pulse_center(self) -> float:
        """Symmetric center ``0.5 * (degree + 1) * dt_s`` of the reference spline ``psi_0``."""
        return 0.5 * float(self.degree + 1) * self.dt_s

    def eval_psi0(self, t: float | np.ndarray) -> float | np.ndarray:
        """Evaluate the reference spline ``psi_0(t) = B_p(t / dt_s)``."""
        return eval_cardinal_bspline(t / self.dt_s, degree=self.degree)

    def eval_psi0_d1(self, t: float | np.ndarray) -> float | np.ndarray:
        """Evaluate the analytical first derivative ``psi_0'(t)`` of the reference spline."""
        return bspline_d1(t, self.dt_s, degree=self.degree)

    def eval_psi0_d2(self, t: float | np.ndarray) -> float | np.ndarray:
        """Evaluate the analytical second derivative ``psi_0''(t)`` of the reference spline."""
        return bspline_d2(t, self.dt_s, degree=self.degree)

    def eval_active(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(indices, values)`` of the at most ``degree + 1`` splines nonzero at scalar time ``t``."""
        p = self.degree
        xi = float(t) / self.dt_s
        if xi <= 0.0 or xi >= float(self.n_ts + p):
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        # Need 0 < xi - i < p + 1  <=>  xi - (p + 1) < i < xi
        k = int(math.floor(xi))
        i_min = max(0, k - p)
        i_max = min(self.n_ts - 1, k)
        if i_min > i_max:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        idx = np.arange(i_min, i_max + 1, dtype=np.int64)
        if p == 3:
            vals = np.asarray(eval_cubic_bspline(xi - idx), dtype=np.float64)
        else:
            b_u = _cox_de_boor_unit_scalar(xi - float(k), p)
            vals = np.array([b_u[k - int(i)] for i in idx], dtype=np.float64)
        mask = vals != 0.0
        return idx[mask], vals[mask]

    def eval_active_d2(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(indices, d2_values)`` of the at most ``degree + 1`` splines with nonzero ``psi_i''(t)``."""
        p = self.degree
        xi = float(t) / self.dt_s
        if xi <= 0.0 or xi >= float(self.n_ts + p):
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        k = int(math.floor(xi))
        i_min = max(0, k - p)
        i_max = min(self.n_ts - 1, k)
        if i_min > i_max:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        idx = np.arange(i_min, i_max + 1, dtype=np.int64)
        inv_dt2 = 1.0 / (self.dt_s * self.dt_s)
        if p == 3:
            vals = np.asarray(eval_cubic_bspline_d2(xi - idx), dtype=np.float64) * inv_dt2
        else:
            b_u = _cox_de_boor_unit_scalar(xi - float(k), p - 2)
            n_b = len(b_u)
            vals = np.empty(idx.size, dtype=np.float64)
            for pos, i in enumerate(idx):
                j = k - int(i)
                v0 = b_u[j] if 0 <= j < n_b else 0.0
                v1 = b_u[j - 1] if 0 <= j - 1 < n_b else 0.0
                v2 = b_u[j - 2] if 0 <= j - 2 < n_b else 0.0
                vals[pos] = (v0 - 2.0 * v1 + v2) * inv_dt2
        mask = vals != 0.0
        return idx[mask], vals[mask]

    def eval_matrix(self, times: np.ndarray) -> np.ndarray:
        """Evaluate all ``n_ts`` basis functions at ``times``, returning shape ``(n_ts, len(times))``."""
        t_arr = np.asarray(times, dtype=np.float64).reshape(1, -1)
        t_i = self.knots.reshape(-1, 1)
        return np.asarray(
            eval_cardinal_bspline((t_arr - t_i) / self.dt_s, degree=self.degree), dtype=np.float64
        )

    def eval_derivative_matrix(self, times: np.ndarray) -> np.ndarray:
        """Evaluate all ``n_ts`` basis derivatives ``psi'_i(t)`` at ``times``, shape ``(n_ts, len(times))``."""
        t_arr = np.asarray(times, dtype=np.float64).reshape(1, -1)
        t_i = self.knots.reshape(-1, 1)
        return (
            np.asarray(
                eval_cardinal_bspline_d1((t_arr - t_i) / self.dt_s, degree=self.degree),
                dtype=np.float64,
            )
            / self.dt_s
        )

    def gram_matrix(self) -> sp.csc_matrix:
        """Assemble the exact sparse ``(2p + 1)``-diagonal symmetric SPD temporal Gram matrix ``G_t`` on ``[0, T]``."""
        n = self.n_ts
        dt_s = self.dt_s
        gram_diags = cardinal_bspline_gram_diags(self.degree)
        diags: list[np.ndarray] = []
        offsets: list[int] = []
        for d, val in enumerate(gram_diags):
            if d >= n:
                break
            entry = np.full(n - d, val * dt_s, dtype=np.float64)
            diags.append(entry)
            offsets.append(d)
            if d > 0:
                diags.append(entry)
                offsets.append(-d)
        G_mat = sp.diags(diags, offsets=offsets, shape=(n, n), format="lil", dtype=np.float64)
        if self.right_unclamped > 0:
            # Only the bottom-right r x r block (splines crossing t = T) is truncated at T.
            # On each unit knot subinterval [k, k+1], B_p(xi-i) B_p(xi-m) has degree 2p,
            # so (p + 1)-point Gauss-Legendre integrates it exactly to machine precision.
            r = self.right_unclamped
            i_start = n - r
            n_int = self.n_intervals
            xq, wq = np.polynomial.legendre.leggauss(self.degree + 1)
            uq = 0.5 * (xq + 1.0)
            wq = 0.5 * wq
            for i in range(i_start, n):
                for m in range(i, n):
                    acc = 0.0
                    for k in range(m, n_int):
                        bi = np.asarray(
                            eval_cardinal_bspline((k - i) + uq, degree=self.degree), dtype=np.float64
                        )
                        bm = np.asarray(
                            eval_cardinal_bspline((k - m) + uq, degree=self.degree), dtype=np.float64
                        )
                        acc += float(np.dot(wq, bi * bm))
                    val_im = acc * dt_s
                    G_mat[i, m] = val_im
                    if i != m:
                        G_mat[m, i] = val_im
        return G_mat.tocsc()

    def stiffness_matrix(self) -> sp.csc_matrix:
        """Assemble the exact sparse ``(2p + 1)``-diagonal SPD temporal ``H^1`` stiffness matrix ``K_t`` on ``[0, T]``.

        Entry ``(i, m)`` equals ``int_0^T psi_i'(t) psi_m'(t) dt``. Because every spline vanishes at
        ``t = 0`` (and the basis is linearly independent on ``[0, T]``), ``K_t`` is strictly SPD
        for both clamped and right-unclamped bases.
        """
        n = self.n_ts
        inv_dt = 1.0 / self.dt_s
        stiff_diags = cardinal_bspline_stiffness_diags(self.degree)
        diags: list[np.ndarray] = []
        offsets: list[int] = []
        for d, val in enumerate(stiff_diags):
            if d >= n:
                break
            entry = np.full(n - d, val * inv_dt, dtype=np.float64)
            diags.append(entry)
            offsets.append(d)
            if d > 0:
                diags.append(entry)
                offsets.append(-d)
        K_mat = sp.diags(diags, offsets=offsets, shape=(n, n), format="lil", dtype=np.float64)
        if self.right_unclamped > 0:
            r = self.right_unclamped
            i_start = n - r
            n_int = self.n_intervals
            xq, wq = np.polynomial.legendre.leggauss(self.degree + 1)
            uq = 0.5 * (xq + 1.0)
            wq = 0.5 * wq
            for i in range(i_start, n):
                for m in range(i, n):
                    acc = 0.0
                    for k in range(m, n_int):
                        di = np.asarray(
                            eval_cardinal_bspline_d1((k - i) + uq, degree=self.degree), dtype=np.float64
                        )
                        dm = np.asarray(
                            eval_cardinal_bspline_d1((k - m) + uq, degree=self.degree), dtype=np.float64
                        )
                        acc += float(np.dot(wq, di * dm))
                    val_im = acc * inv_dt
                    K_mat[i, m] = val_im
                    if i != m:
                        K_mat[m, i] = val_im
        return K_mat.tocsc()

    def integral_vector(self) -> np.ndarray:
        """Exact temporal integrals ``int_0^T psi_i(t) dt`` for all ``i = 0, ..., n_ts - 1``."""
        if self.right_unclamped == 0:
            return np.full(self.n_ts, self.dt_s, dtype=np.float64)
        return self.dt_s * np.asarray(
            eval_cardinal_bspline_antiderivative(
                (self.T - self.knots) / self.dt_s, degree=self.degree
            ),
            dtype=np.float64,
        )

    def volume_rhs(self) -> np.ndarray:
        """Exact temporal RHS vector ``b_t[i] = int_0^T (T - t) psi_i(t) dt``.

        Equals ``dt_s * (T - t_i - 0.5*(p+1)*dt_s)`` for splines supported in ``[0, T]``, and
        truncates the integral exactly at ``t = T`` for the last ``right_unclamped`` splines.
        """
        out = self.dt_s * (self.T - self.knots - self.pulse_center)
        if self.right_unclamped > 0:
            r = self.right_unclamped
            n = self.n_ts
            i_start = n - r
            n_int = self.n_intervals
            dt2 = self.dt_s * self.dt_s
            xq, wq = np.polynomial.legendre.leggauss(self.degree + 1)
            uq = 0.5 * (xq + 1.0)
            wq = 0.5 * wq
            for i in range(i_start, n):
                acc = 0.0
                for k in range(i, n_int):
                    xi_q = float(k) + uq
                    bi = np.asarray(
                        eval_cardinal_bspline(xi_q - float(i), degree=self.degree), dtype=np.float64
                    )
                    acc += float(np.dot(wq, (float(n_int) - xi_q) * bi))
                out[i] = acc * dt2
        return out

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


def resolve_shifted_quadrature(
    basis: BSplineBasis,
    grid: RecordingGrid,
    quadrature: str = "auto",
    *,
    warn_unclamped_trap: bool = True,
) -> str:
    """Resolve and validate temporal quadrature for shifted B-spline kernels (``K_tilde``, ``E_tilde``, ``K_dt``).

    - ``"simpson"``: always rejects odd ``grid.substeps_per_spline``, since shifting by an odd
      index ``i * r`` flips Simpson's alternating ``4, 2, 4, 2`` weights across adjacent splines
      and injects spurious asymmetry and negative eigenvalues into ``K_tilde``.
    - ``"trapezoidal"``: permitted for any ``substeps_per_spline``; emits a ``UserWarning`` when
      ``basis.right_unclamped > 0`` because trapezoidal stalls at ``O(dt_r^2)`` at the ``t = T``
      truncation boundary and can produce negative eigenvalues in ``K_tilde``.
    - ``"auto"``: selects ``"trapezoidal"`` when ``basis.right_unclamped == 0`` (Euler-Maclaurin
      superconvergence makes trapezoidal 20x-90x more accurate than Simpson on clamped splines
      with no parity constraint), and ``"simpson"`` when ``basis.right_unclamped > 0`` with even
      ``grid.substeps_per_spline`` (raising ``ValueError`` if odd).
    """
    if quadrature not in ("auto", "simpson", "trapezoidal"):
        raise ValueError(
            f"Unsupported quadrature rule {quadrature!r}; expected 'auto', 'simpson', or 'trapezoidal'."
        )

    r = int(grid.substeps_per_spline)
    is_clamped = int(basis.right_unclamped) == 0

    if quadrature == "simpson":
        if r % 2 != 0:
            raise ValueError(
                f"Shifted B-spline quadrature under Simpson's rule requires an even "
                f"substeps_per_spline (got {r}). Odd shifts flip Simpson's alternating 4-2-4-2 "
                f"weights across adjacent splines, injecting spurious asymmetry and negative "
                f"eigenvalues into K_tilde. Choose an even substeps_per_spline or use "
                f"quadrature='trapezoidal'/'auto'."
            )
        return "simpson"

    if quadrature == "trapezoidal":
        if (not is_clamped) and warn_unclamped_trap:
            warnings.warn(
                "Explicit quadrature='trapezoidal' with right_unclamped > 0 stalls at O(dt_r^2) "
                "at the t = T truncation boundary and can produce negative eigenvalues in K_tilde; "
                "prefer quadrature='simpson' (or 'auto') with an even substeps_per_spline.",
                UserWarning,
                stacklevel=3,
            )
        return "trapezoidal"

    # quadrature == "auto"
    if is_clamped:
        return "trapezoidal"
    if r % 2 != 0:
        raise ValueError(
            f"quadrature='auto' with right_unclamped={basis.right_unclamped} > 0 requires an "
            f"even substeps_per_spline for Simpson's rule (got {r}). Choose an even "
            f"substeps_per_spline (e.g., {r + 1}), or pass quadrature='trapezoidal' explicitly "
            f"(noting trapezoidal degrades to O(dt_r^2) at t = T)."
        )
    return "simpson"


def resolve_receiver_quadrature(
    substeps_per_spline: int | None,
    n_points: int,
    quadrature: str = "auto",
    *,
    right_unclamped: int = 0,
    warn_trapezoidal: bool = True,
) -> str:
    """Resolve and validate temporal quadrature for receiver functionals ``int_0^T (T - t) S(t - t_i) dt``.

    Unlike ``K_tilde``/``E_tilde`` whose clamped kernels have vanishing derivatives at ``0, T, 2T``,
    the weight ``(T - t)`` has nonzero derivative ``-1`` at ``t = T`` even when clamped, so
    trapezoidal rule incurs an ``O(dt_r^2)`` Euler-Maclaurin boundary error whereas even-stride
    composite Simpson achieves ``O(dt_r^4)``. Odd ``substeps_per_spline`` under Simpson is always
    rejected because spline-knot kinks flip parity across shifts.
    """
    if quadrature not in ("auto", "simpson", "trapezoidal"):
        raise ValueError(
            f"Unsupported quadrature rule {quadrature!r}; expected 'auto', 'simpson', or 'trapezoidal'."
        )
    n_sub = int(n_points) - 1
    r_odd = (substeps_per_spline is not None) and (int(substeps_per_spline) % 2 != 0)

    if quadrature == "simpson":
        if r_odd:
            raise ValueError(
                f"Shifted receiver functional quadrature under Simpson's rule requires an even "
                f"substeps_per_spline (got {substeps_per_spline}). Choose an even "
                f"substeps_per_spline or use quadrature='trapezoidal'/'auto'."
            )
        if n_sub % 2 != 0 or n_points < 3:
            raise ValueError(
                f"Composite Simpson's rule requires an even number of subintervals >= 2, "
                f"got {n_sub} (n_points={n_points})."
            )
        return "simpson"

    if quadrature == "trapezoidal":
        if int(right_unclamped) > 0 and warn_trapezoidal:
            warnings.warn(
                "Explicit quadrature='trapezoidal' with right_unclamped > 0 stalls at O(dt_r^2) "
                "at t = T; prefer quadrature='simpson' (or 'auto') with an even substeps_per_spline.",
                UserWarning,
                stacklevel=3,
            )
        return "trapezoidal"

    # quadrature == "auto"
    if (not r_odd) and n_sub % 2 == 0 and n_points >= 3:
        return "simpson"
    if int(right_unclamped) > 0 and r_odd:
        raise ValueError(
            f"quadrature='auto' with right_unclamped={right_unclamped} > 0 requires an even "
            f"substeps_per_spline (got {substeps_per_spline}). Choose an even substeps_per_spline "
            f"or pass quadrature='trapezoidal' explicitly."
        )
    if r_odd and warn_trapezoidal:
        warnings.warn(
            f"quadrature='auto' fell back to 'trapezoidal' (O(dt_r^2)) for receiver functional "
            f"contraction because substeps_per_spline={substeps_per_spline} is odd; choose an "
            f"even substeps_per_spline for O(dt_r^4) Simpson accuracy.",
            UserWarning,
            stacklevel=3,
        )
    return "trapezoidal"


def build_blagoveshchenskii_kernels(
    basis: BSplineBasis,
    grid: RecordingGrid,
    quadrature: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Build quadrature-weighted analytical temporal kernels ``(Psi, Phi)`` in ``float64``.

    Parameters
    ----------
    quadrature:
        ``"auto"`` (default, clamp-aware: ``"trapezoidal"`` when ``basis.right_unclamped == 0``,
        ``"simpson"`` when ``basis.right_unclamped > 0`` with even ``substeps_per_spline``),
        ``"trapezoidal"``, or ``"simpson"`` (requires even ``substeps_per_spline``).

    Returns
    -------
    Psi:
        Array of shape ``(n_ts, n_tr)`` with ``Psi[i', n] = w_2T[n] * Psi_{i'}(t_n)`` on ``[0, 2T]``,
        where ``Psi_{i'}(s) = 0.5 * int_0^{min(s, 2T - s)} psi_{i'}(t) dt``.
    Phi:
        Array of shape ``(n_ts, n_tr_T)`` with ``Phi[i, n] = w_T[n] * Phi_i(t_n)`` on ``[0, T]``,
        where ``Phi_i(t) = 0.5 * int_t^{2T - t} psi_i(s) ds``.
    """
    rule = resolve_shifted_quadrature(basis, grid, quadrature)
    dt_s = basis.dt_s
    t_i = basis.knots.reshape(-1, 1)

    # Term 1 kernel on [0, 2T]: upper limit is min(s, 2T - s)
    s = grid.times
    s_folded = np.minimum(s, 2.0 * basis.T - s).reshape(1, -1)
    psi_raw = 0.5 * dt_s * np.asarray(
        eval_cardinal_bspline_antiderivative((s_folded - t_i) / dt_s, degree=basis.degree),
        dtype=np.float64,
    )
    w_2T = quadrature_weights(grid.n_tr, grid.dt_r, rule=rule)
    Psi = psi_raw * w_2T.reshape(1, -1)

    # Term 2 kernel on [0, T]: 0.5 * int_t^{2T - t} psi_i(s) ds
    #   = 0.5 * dt_s * (I_p((2T - t - t_i)/dt_s) - I_p((t - t_i)/dt_s))
    # Reduces identically to 1.0 - I_p((t - t_i)/dt_s) when supp(psi_i) subset [0, T].
    t_T = grid.times_T.reshape(1, -1)
    if basis.right_unclamped == 0:
        upper_term: float | np.ndarray = 1.0
    else:
        upper_term = np.asarray(
            eval_cardinal_bspline_antiderivative(
                (2.0 * basis.T - t_T - t_i) / dt_s, degree=basis.degree
            ),
            dtype=np.float64,
        )
    phi_raw = 0.5 * dt_s * (
        upper_term
        - np.asarray(
            eval_cardinal_bspline_antiderivative((t_T - t_i) / dt_s, degree=basis.degree),
            dtype=np.float64,
        )
    )
    w_T = quadrature_weights(grid.n_tr_T, grid.dt_r, rule=rule)
    Phi = phi_raw * w_T.reshape(1, -1)

    return np.ascontiguousarray(Psi, dtype=np.float64), np.ascontiguousarray(Phi, dtype=np.float64)


# 99.9% spectral energy cutoffs f_cut * dt_s for B_p (smooth forcing) and B_p'' (consistent-mass D-to-N lifting)
_FCUT_SMOOTH: dict[int, float] = {
    2: 0.662,
    3: 0.587,
    4: 0.534,
    5: 0.494,
}
_FCUT_DTON_LIFTING: dict[int, float] = {
    2: 32.458,
    3: 2.429,
    4: 0.707,
    5: 0.642,
}

# Exact analytical leading phase-error constants |C_q| matching wave_solver.solver._COMPOSITION_WEIGHTS
_Y4_W1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
_Y4_W = (_Y4_W1, 1.0 - 2.0 * _Y4_W1, _Y4_W1)
_S4_S = 1.0 / (4.0 - 4.0 ** (1.0 / 3.0))
_S4_W = (_S4_S, _S4_S, 1.0 - 4.0 * _S4_S, _S4_S, _S4_S)
_Y6_W1 = -1.17767998417887010
_Y6_W2 = 0.23557321335935699
_Y6_W3 = 0.78451361047755998
_Y6_W0 = 1.0 - 2.0 * (_Y6_W1 + _Y6_W2 + _Y6_W3)
_Y6_W = (_Y6_W3, _Y6_W2, _Y6_W1, _Y6_W0, _Y6_W1, _Y6_W2, _Y6_W3)

_PHASE_ERROR_CONSTANTS: dict[str, tuple[int, float]] = {
    "yoshida4": (4, abs(sum(w**5 for w in _Y4_W)) / 80.0),
    "rk4": (4, 1.0 / 120.0),
    "suzuki4": (4, abs(sum(w**5 for w in _S4_W)) / 80.0),
    "yoshida6": (6, abs(sum(w**7 for w in _Y6_W)) / 448.0),
}


@dataclass(frozen=True)
class TemporalResolutionRecommendation:
    """Advisory temporal step size, recording grid, and quadrature recommendation."""

    dt_fem: float
    substeps_per_knot: int
    substeps_per_spline_rec: int
    quadrature: str
    f_cut_norm: float
    estimated_phase_error_rad: float
    notes: tuple[str, ...]


def recommend_forward_dt(
    basis: BSplineBasis,
    *,
    bc_type: str = "neumann",
    method: str = "suzuki4",
    beta: float = 0.25,
    mass_lumping: bool = False,
    dirichlet_method: str = "lifting",
    phase_tol_rad: float = 0.01,
    dt_crit: float | None = None,
    cfl_safety: float = 0.85,
) -> TemporalResolutionRecommendation:
    """Recommend forward solver ``dt_fem``, recording substeps, and quadrature for ``basis``.

    Sizes ``dt_fem`` so cumulative integrator phase error over ``[0, 2T]`` at the 99.9% B-spline
    forcing spectral energy cutoff ``f_cut * dt_s`` stays below ``phase_tol_rad``.
    """
    if bc_type not in ("neumann", "dirichlet"):
        raise ValueError(f"Unsupported bc_type {bc_type!r}; expected 'neumann' or 'dirichlet'.")
    if dirichlet_method not in ("lifting", "nitsche"):
        raise ValueError(
            f"Unsupported dirichlet_method {dirichlet_method!r}; expected 'lifting' or 'nitsche'."
        )
    if method not in ("newmark", "yoshida4", "suzuki4", "yoshida6", "rk4"):
        raise ValueError(
            f"Unsupported method {method!r}; expected one of 'newmark', 'yoshida4', 'suzuki4', 'yoshida6', 'rk4'."
        )
    tol_f = float(phase_tol_rad)
    if not (math.isfinite(tol_f) and tol_f > 0.0):
        raise ValueError(f"phase_tol_rad must be finite and positive, got {phase_tol_rad}.")
    cfl_f = float(cfl_safety)
    if not (math.isfinite(cfl_f) and cfl_f > 0.0):
        raise ValueError(f"cfl_safety must be finite and positive, got {cfl_safety}.")

    is_explicit = (method == "rk4") or (method == "newmark" and float(beta) == 0.0)
    if bc_type == "dirichlet" and dirichlet_method == "nitsche" and is_explicit:
        raise ValueError(
            f"dirichlet_method='nitsche' is incompatible with explicit method {method!r} (beta={beta}); "
            "use an implicit integrator such as 'suzuki4', 'yoshida6', or 'newmark' (beta=0.25)."
        )

    notes: list[str] = []
    uses_d2_lifting = (
        bc_type == "dirichlet" and (not mass_lumping) and dirichlet_method == "lifting"
    )
    p = int(basis.degree)
    if uses_d2_lifting:
        f_cut_norm = _FCUT_DTON_LIFTING.get(p, 0.604)
        if p == 2:
            notes.append(
                "degree=2 has discontinuous psi_0'' and is unsuitable for consistent-mass "
                "Dirichlet lifting; switch to degree=4 or 5 (or dirichlet_method='nitsche')."
            )
        elif p == 3:
            notes.append(
                "Consistent-mass Dirichlet lifting with degree=3 excites broad psi_0'' bandwidth "
                "(f_cut*dt_s=2.429); switching to degree=4 or 5 cuts required steps by ~4.5x-5x."
            )
    else:
        f_cut_norm = _FCUT_SMOOTH.get(p, 0.494)

    if method == "newmark":
        beta_f = float(beta)
        if beta_f < 0.0:
            raise ValueError(f"beta must be non-negative, got {beta}.")
        q = 2
        c_q = abs(0.5 * beta_f - 1.0 / 24.0)
        if c_q < 1e-12:
            # Fox-Goodwin beta=1/12 cancels O(z^2); fall back to 4th-order estimate
            q = 4
            c_q = 1.0 / 240.0
        if beta_f == 0.5:
            notes.append(
                "Newmark beta=0.5 has 2.5x larger phase error than CN (beta=0.25); prefer 'suzuki4' or 'yoshida6'."
            )
    else:
        q, c_q = _PHASE_ERROR_CONSTANTS[method]

    n_int = int(basis.n_intervals)
    s_raw = (
        2.0
        * math.pi
        * f_cut_norm
        * ((4.0 * math.pi * float(n_int) * f_cut_norm * c_q) / tol_f) ** (1.0 / float(q))
    )
    s_phase = int(math.ceil(s_raw))
    substeps_per_knot = max(s_phase, 4)
    dt_fem = basis.dt_s / float(substeps_per_knot)

    if dt_crit is not None and is_explicit:
        dt_c = float(dt_crit)
        if dt_c <= 0.0:
            raise ValueError(f"dt_crit must be positive when provided, got {dt_crit}.")
        dt_cfl = cfl_f * dt_c
        if dt_cfl < dt_fem:
            dt_fem = dt_cfl
            substeps_per_knot = max(substeps_per_knot, int(math.ceil(basis.dt_s / dt_fem)))
            notes.append(
                f"Clamped dt_fem to CFL limit {cfl_f:.2f} * dt_crit = {dt_cfl:.4e}."
            )

    z_eff = 2.0 * math.pi * f_cut_norm * (dt_fem / basis.dt_s)
    est_phase_err = 4.0 * math.pi * float(n_int) * f_cut_norm * c_q * (z_eff**q)

    quad = "trapezoidal" if int(basis.right_unclamped) == 0 else "simpson"
    return TemporalResolutionRecommendation(
        dt_fem=float(dt_fem),
        substeps_per_knot=int(substeps_per_knot),
        substeps_per_spline_rec=10,
        quadrature=quad,
        f_cut_norm=float(f_cut_norm),
        estimated_phase_error_rad=float(est_phase_err),
        notes=tuple(notes),
    )
