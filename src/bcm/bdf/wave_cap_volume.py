"""Cached wave-cap volumes and Lemma 7 inclusion-exclusion intersection volumes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from bcm.bdf.tau_profiles import (
    PointDistanceFn,
    TauProfile,
    make_tau_cap,
    make_tau_slab,
    make_tau_union_caps,
)


VolumeEvaluator = Callable[[TauProfile, float], float]
"""Primitive ``compute_domain_volume(tau_fn, alpha) -> float`` returning unweighted Euclidean volume."""


def _round_key(val: float, digits: int = 12) -> float:
    return round(float(val), digits)


def _pt_key(pt: np.ndarray) -> tuple[float, ...]:
    arr = np.asarray(pt, dtype=np.float64).reshape(-1)[:2]
    return tuple(round(float(v), 10) for v in arr)


@dataclass
class WaveCapIntersectionResult:
    """Full inclusion-exclusion breakdown for ``cap_Gamma(y, s, h) cap cap_Gamma(z, s, r)``."""

    m_slab: float
    m_A: float
    m_B: float
    m_union: float
    V_y: float
    V_z: float
    V_union: float
    V_cap: float
    rho: float
    F: float


class VolumeCache:
    """Cache for shared slab volumes ``m(s * 1_Gamma)`` and source cap volumes ``m(tau_A)``.

    Keyed by ``(s, alpha)`` for slabs and ``(y, s, h, alpha)`` for source caps so that
    each 1D BDF root-finding evaluation requires only **2** volume solves (``tau_B`` and
    ``tau_{A u B}``).
    """

    def __init__(self) -> None:
        self._slab_cache: dict[tuple[float, float], float] = {}
        self._cap_cache: dict[tuple[tuple[float, ...], float, float, float], tuple[float, float]] = {}
        self.n_slab_evals: int = 0
        self.n_cap_evals: int = 0
        self.n_cache_hits: int = 0

    def clear(self) -> None:
        self._slab_cache.clear()
        self._cap_cache.clear()

    def get_slab_volume(
        self,
        volume_fn: VolumeEvaluator,
        s: float,
        T: float,
        alpha: float,
    ) -> float:
        """Compute or retrieve cached ``m_slab = m(s * 1_Gamma)``."""
        key = (_round_key(s), _round_key(alpha, 15))
        cached = self._slab_cache.get(key)
        if cached is not None:
            self.n_cache_hits += 1
            return cached
        tau_slab = make_tau_slab(s, T)
        m_slab = float(volume_fn(tau_slab, float(alpha)))
        self._slab_cache[key] = m_slab
        self.n_slab_evals += 1
        return m_slab

    def get_source_cap_volume(
        self,
        volume_fn: VolumeEvaluator,
        y: np.ndarray,
        s: float,
        h: float,
        dist_from_y: PointDistanceFn,
        T: float,
        alpha: float,
        *,
        is_exact_cap_profile: bool = True,
    ) -> tuple[float, float, float]:
        """Compute or retrieve cached ``(V_y, m_A, m_slab)``, asserting ``V_y > 0``."""
        m_slab = self.get_slab_volume(volume_fn, s, T, alpha)
        key = (_pt_key(y), _round_key(s), _round_key(h), _round_key(alpha, 15))
        cached = self._cap_cache.get(key)
        if cached is not None:
            self.n_cache_hits += 1
            m_A, V_y = cached
            return V_y, m_A, m_slab

        tau_A = make_tau_cap(
            y, s, h, dist_from_y, T, is_exact_cap_profile=is_exact_cap_profile
        )
        m_A = float(volume_fn(tau_A, float(alpha)))
        V_y = m_A - m_slab
        if V_y <= 0.0:
            raise ValueError(
                f"Target wave-cap volume V_y={V_y:.6e} <= 0 (m_A={m_A:.6f}, m_slab={m_slab:.6f}) "
                f"for y={np.asarray(y).tolist()}, s={s}, h={h}, alpha={alpha:.3e}: "
                f"cap height h is too small relative to discretization/regularization scale."
            )
        self._cap_cache[key] = (m_A, V_y)
        self.n_cap_evals += 1
        return V_y, m_A, m_slab


def compute_cap_volume(
    volume_fn: VolumeEvaluator,
    y: np.ndarray,
    s: float,
    h: float,
    dist_from_y: PointDistanceFn,
    T: float,
    alpha: float,
    *,
    cache: VolumeCache | None = None,
    is_exact_cap_profile: bool = True,
) -> tuple[float, float, float]:
    """Return ``(V_y, m_A, m_slab)`` for ``cap_Gamma(y, s, h)`` using Lemma 7."""
    if cache is not None:
        return cache.get_source_cap_volume(
            volume_fn,
            y,
            s,
            h,
            dist_from_y,
            T,
            alpha,
            is_exact_cap_profile=is_exact_cap_profile,
        )
    tau_slab = make_tau_slab(s, T)
    tau_A = make_tau_cap(y, s, h, dist_from_y, T, is_exact_cap_profile=is_exact_cap_profile)
    m_slab = float(volume_fn(tau_slab, float(alpha)))
    m_A = float(volume_fn(tau_A, float(alpha)))
    V_y = m_A - m_slab
    if V_y <= 0.0:
        raise ValueError(
            f"Target wave-cap volume V_y={V_y:.6e} <= 0 (m_A={m_A:.6f}, m_slab={m_slab:.6f})."
        )
    return V_y, m_A, m_slab


def compute_intersection_volume(
    volume_fn: VolumeEvaluator,
    y: np.ndarray,
    s: float,
    h: float,
    z: np.ndarray,
    r: float,
    dist_from_y: PointDistanceFn,
    dist_from_z: PointDistanceFn,
    T: float,
    alpha: float,
    *,
    cache: VolumeCache | None = None,
    is_exact_cap_profile: bool = True,
) -> WaveCapIntersectionResult:
    """Evaluate Lemma 7 inclusion-exclusion wave-cap intersection volume at excess radius ``r >= 0``.

    Computes:
        ``V_cap(r) = m(tau_A) + m(tau_B(.; r)) - m(tau_{A u B}(.; r)) - m(tau_slab)``
        ``rho(r)   = V_cap(r) / V_y(s, h)``
        ``F(r)     = V_cap(r) - 0.5 * V_y(s, h)``
    with only 2 new volume solves (``tau_B`` and ``tau_{A u B}``) when ``cache`` is populated.
    """
    r_val = max(0.0, float(r))
    V_y, m_A, m_slab = compute_cap_volume(
        volume_fn,
        y,
        s,
        h,
        dist_from_y,
        T,
        alpha,
        cache=cache,
        is_exact_cap_profile=is_exact_cap_profile,
    )

    if r_val <= 0.0:
        # tau_B(.; 0) == tau_slab and tau_{A u B}(.; 0) == tau_A identically
        return WaveCapIntersectionResult(
            m_slab=m_slab,
            m_A=m_A,
            m_B=m_slab,
            m_union=m_A,
            V_y=V_y,
            V_z=0.0,
            V_union=V_y,
            V_cap=0.0,
            rho=0.0,
            F=-0.5 * V_y,
        )

    tau_B = make_tau_cap(z, s, r_val, dist_from_z, T, is_exact_cap_profile=is_exact_cap_profile)
    tau_union = make_tau_union_caps(
        y,
        s,
        h,
        z,
        r_val,
        dist_from_y,
        dist_from_z,
        T,
        is_exact_cap_profile=is_exact_cap_profile,
    )
    alpha_f = float(alpha)
    m_B = float(volume_fn(tau_B, alpha_f))
    m_union = float(volume_fn(tau_union, alpha_f))

    V_z = m_B - m_slab
    V_union = m_union - m_slab
    V_cap = m_A + m_B - m_union - m_slab
    rho = V_cap / V_y
    F_val = V_cap - 0.5 * V_y

    return WaveCapIntersectionResult(
        m_slab=m_slab,
        m_A=m_A,
        m_B=m_B,
        m_union=m_union,
        V_y=V_y,
        V_z=V_z,
        V_union=V_union,
        V_cap=V_cap,
        rho=rho,
        F=F_val,
    )
