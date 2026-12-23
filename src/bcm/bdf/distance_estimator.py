"""Lemma 9 half-volume root-finding, overlap curve diagnostics, and full BDF curve assembly."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import warnings

import numpy as np

from bcm.bdf.tau_profiles import BoundaryDistanceLookup, PointDistanceFn
from bcm.bdf.wave_cap_volume import VolumeCache, VolumeEvaluator, compute_cap_volume, compute_intersection_volume
from bcm.travel_time.base import BoundaryDistanceProvider, TravelTimeOracle


def _is_bc_volume_evaluator(volume_fn: VolumeEvaluator) -> bool:
    """Return True if ``volume_fn`` is a ``BCVolumeEstimator`` instance or bound method."""
    from bcm.control import BCVolumeEstimator

    if isinstance(volume_fn, BCVolumeEstimator):
        return True
    owner = getattr(volume_fn, "__self__", None)
    return isinstance(owner, BCVolumeEstimator)


def _assert_no_oracle_for_bc(
    volume_fn: VolumeEvaluator,
    *,
    oracle: TravelTimeOracle | None,
    dist_lookup: BoundaryDistanceLookup | None,
    allow_oracle_for_bc: bool,
) -> None:
    """Fail fast if a ground-truth ``TravelTimeOracle`` reaches the BC-data BDF path (IC-3)."""
    if allow_oracle_for_bc or not _is_bc_volume_evaluator(volume_fn):
        return
    if oracle is not None or (dist_lookup is not None and dist_lookup.uses_oracle):
        raise ValueError(
            "Ground-truth TravelTimeOracle cannot be passed to a BCVolumeEstimator BDF path (IC-3). "
            "Supply a data-derived boundary_distance_provider or BoundaryDistanceLookup.from_provider(...) "
            "(or pass allow_oracle_for_bc=True explicitly for controlled ablation tests)."
        )


def _isotonic_pava(values: np.ndarray) -> np.ndarray:
    """Pool Adjacent Violators Algorithm (PAVA) for non-decreasing L2 isotonic regression."""
    y = np.asarray(values, dtype=np.float64).reshape(-1)
    n = int(y.size)
    if n <= 1:
        return y.copy()

    # Maintain stack of blocks: [sum_val, count, start_idx, end_idx]
    blocks: list[list[float]] = []
    for i in range(n):
        blocks.append([float(y[i]), 1.0, float(i), float(i)])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b_last = blocks.pop()
            blocks[-1][0] += b_last[0]
            blocks[-1][1] += b_last[1]
            blocks[-1][3] = b_last[3]

    out = np.empty(n, dtype=np.float64)
    for total, cnt, start, end in blocks:
        out[int(start) : int(end) + 1] = total / cnt
    return out


def _crossing_from_samples(r_grid: np.ndarray, rho_grid: np.ndarray, target: float = 0.5) -> float:
    """Return linearly interpolated first upward crossing of ``target`` on ``(r_grid, rho_grid)``."""
    for i in range(len(r_grid) - 1):
        y0, y1 = float(rho_grid[i]), float(rho_grid[i + 1])
        if y0 <= target < y1:
            frac = (target - y0) / (y1 - y0)
            return float(r_grid[i] + frac * (r_grid[i + 1] - r_grid[i]))
    # Handle exact hit at last node or all above/below
    if len(r_grid) > 0 and float(rho_grid[0]) >= target:
        return float(r_grid[0])
    if len(r_grid) > 0 and float(rho_grid[-1]) >= target:
        for i in range(len(r_grid) - 1):
            y0, y1 = float(rho_grid[i]), float(rho_grid[i + 1])
            if y0 < target <= y1:
                frac = (target - y0) / (y1 - y0)
                return float(r_grid[i] + frac * (r_grid[i + 1] - r_grid[i]))
    return math.nan


@dataclass
class OverlapCurveDiagnostics:
    """Diagnostic normalized overlap curve ``rho(r) = V_cap(r) / V_y`` (Check 4)."""

    z: np.ndarray
    r_grid: np.ndarray
    rho_grid: np.ndarray
    rho_isotonic: np.ndarray
    r_min: float
    r_max: float
    n_upward_crossings: int
    r_first_crossing: float
    r_isotonic_crossing: float
    d_first_crossing: float
    d_isotonic_crossing: float


@dataclass
class SingleDistanceResult:
    """Result of Lemma 9 half-volume root-finding for one target boundary point ``z``."""

    z: np.ndarray
    d_hat: float
    r_hat: float
    d_yz: float
    r_min: float
    r_max: float
    out_of_horizon: bool
    n_evals: int
    n_bc_solves: int
    bracket_rho: tuple[float, float]
    r_history: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    rho_history: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    multiple_crossings: bool = False
    d_hat_isotonic: float | None = None


@dataclass
class BDFCurveResult:
    """Reconstructed boundary distance function ``z_i -> d_h(y, s; z_i)`` along ``Gamma``."""

    y: np.ndarray
    s: float
    h: float
    alpha: float
    z_pts: np.ndarray
    d_hat: np.ndarray
    out_of_horizon: np.ndarray
    V_y: float
    m_slab: float
    per_point_results: list[SingleDistanceResult]


def compute_overlap_curve(
    volume_fn: VolumeEvaluator,
    y: np.ndarray,
    s: float,
    h: float,
    z: np.ndarray,
    T: float,
    dt_s: float,
    alpha: float,
    *,
    dist_lookup: BoundaryDistanceLookup | None = None,
    oracle: TravelTimeOracle | None = None,
    r_grid: np.ndarray | None = None,
    n_samples: int = 21,
    cache: VolumeCache | None = None,
    allow_oracle_for_bc: bool = False,
) -> OverlapCurveDiagnostics:
    """Evaluate normalized overlap ``rho(r) = V_cap(r) / V_y`` on ``[r_min, r_max]`` for Check 4 diagnostics."""
    _assert_no_oracle_for_bc(
        volume_fn, oracle=oracle, dist_lookup=dist_lookup, allow_oracle_for_bc=allow_oracle_for_bc
    )
    if dist_lookup is None:
        if oracle is None:
            raise ValueError("Provide either dist_lookup or oracle.")
        dist_lookup = BoundaryDistanceLookup.from_oracle(oracle)

    gdim = int(dist_lookup.gdim)
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)[:gdim]
    z_arr = np.asarray(z, dtype=np.float64).reshape(-1)[:gdim]
    d_yz = dist_lookup.pair_distance(y_arr, z_arr)
    margin = 0.0 if dist_lookup.is_exact_metric else max(2.0 * float(dt_s), 0.15 * d_yz)
    r_min = max(0.0, d_yz - 2.0 * float(s) - float(h) - margin)
    r_max = min(float(T) - float(s) - float(dt_s), d_yz + float(h) + margin)

    if r_grid is None:
        r_arr = np.linspace(r_min, max(r_min, r_max), max(3, int(n_samples)), dtype=np.float64)
    else:
        r_arr = np.asarray(r_grid, dtype=np.float64).reshape(-1)

    dist_y = dist_lookup.distance_from(y_arr)
    dist_z = dist_lookup.distance_from(z_arr)
    vol_cache = cache if cache is not None else VolumeCache()

    rho_vals = np.empty(r_arr.size, dtype=np.float64)
    for k, r_val in enumerate(r_arr):
        res = compute_intersection_volume(
            volume_fn,
            y_arr,
            s,
            h,
            z_arr,
            float(r_val),
            dist_y,
            dist_z,
            T,
            alpha,
            cache=vol_cache,
            is_exact_cap_profile=dist_lookup.is_exact_metric,
        )
        rho_vals[k] = res.rho

    n_up = int(np.sum((rho_vals[:-1] < 0.5) & (rho_vals[1:] >= 0.5)))
    rho_iso = _isotonic_pava(rho_vals)
    r_first = _crossing_from_samples(r_arr, rho_vals, target=0.5)
    r_iso = _crossing_from_samples(r_arr, rho_iso, target=0.5)

    return OverlapCurveDiagnostics(
        z=z_arr.copy(),
        r_grid=r_arr,
        rho_grid=rho_vals,
        rho_isotonic=rho_iso,
        r_min=float(r_min),
        r_max=float(r_max),
        n_upward_crossings=n_up,
        r_first_crossing=r_first,
        r_isotonic_crossing=r_iso,
        d_first_crossing=float(s) + r_first if math.isfinite(r_first) else math.nan,
        d_isotonic_crossing=float(s) + r_iso if math.isfinite(r_iso) else math.nan,
    )


def estimate_single_distance(
    volume_fn: VolumeEvaluator,
    y: np.ndarray,
    s: float,
    h: float,
    z: np.ndarray,
    T: float,
    dt_s: float,
    alpha: float,
    *,
    dist_lookup: BoundaryDistanceLookup | None = None,
    oracle: TravelTimeOracle | None = None,
    dist_from_y: PointDistanceFn | None = None,
    dist_from_z: PointDistanceFn | None = None,
    d_yz: float | None = None,
    cache: VolumeCache | None = None,
    method: str = "bisection",
    xtol: float = 2e-3,
    max_iter: int = 40,
    skip_trivial_y: bool = False,
    is_exact_cap_profile: bool | None = None,
    allow_oracle_for_bc: bool = False,
) -> SingleDistanceResult:
    """Estimate ``d_h(y, s; z) = s + r_h`` by solving ``F(r) = V_cap(r) - 0.5 * V_y = 0`` (Lemma 9)."""
    if method not in ("bisection", "coarse_then_bisect"):
        raise ValueError(f"Unsupported root-finding method {method!r}; expected 'bisection' or 'coarse_then_bisect'.")
    if xtol <= 0.0:
        raise ValueError(f"xtol must be positive, got {xtol}.")

    _assert_no_oracle_for_bc(
        volume_fn, oracle=oracle, dist_lookup=dist_lookup, allow_oracle_for_bc=allow_oracle_for_bc
    )

    y_raw = np.asarray(y, dtype=np.float64).reshape(-1)
    z_raw = np.asarray(z, dtype=np.float64).reshape(-1)
    gdim = int(dist_lookup.gdim) if dist_lookup is not None else int(min(y_raw.size, z_raw.size))
    y_arr = y_raw[:gdim]
    z_arr = z_raw[:gdim]
    s_val = float(s)
    h_val = float(h)
    T_val = float(T)
    dt_val = float(dt_s)
    alpha_val = float(alpha)

    if dist_lookup is None and (dist_from_y is None or dist_from_z is None or d_yz is None):
        if oracle is None:
            raise ValueError("Provide dist_lookup, oracle, or explicit (dist_from_y, dist_from_z, d_yz).")
        dist_lookup = BoundaryDistanceLookup.from_oracle(oracle)

    if dist_from_y is None:
        assert dist_lookup is not None
        dist_from_y = dist_lookup.distance_from(y_arr)
    if dist_from_z is None:
        assert dist_lookup is not None
        dist_from_z = dist_lookup.distance_from(z_arr)
    if d_yz is None:
        assert dist_lookup is not None
        d_yz = dist_lookup.pair_distance(y_arr, z_arr)
    else:
        d_yz = float(d_yz)

    exact_flag = (
        bool(is_exact_cap_profile)
        if is_exact_cap_profile is not None
        else (dist_lookup.is_exact_metric if dist_lookup is not None else True)
    )

    vol_cache = cache if cache is not None else VolumeCache()
    # Ensure source cap is computed and V_y > 0 checked upfront
    compute_cap_volume(
        volume_fn,
        y_arr,
        s_val,
        h_val,
        dist_from_y,
        T_val,
        alpha_val,
        cache=vol_cache,
        is_exact_cap_profile=exact_flag,
    )

    # Optional trivial case shortcut for z == y
    if skip_trivial_y and d_yz <= 1e-12:
        return SingleDistanceResult(
            z=z_arr.copy(),
            d_hat=s_val,
            r_hat=0.0,
            d_yz=0.0,
            r_min=0.0,
            r_max=min(T_val - s_val - dt_val, h_val),
            out_of_horizon=False,
            n_evals=0,
            n_bc_solves=0,
            bracket_rho=(0.0, 1.0),
        )

    r_horizon = T_val - s_val - dt_val
    margin = 0.0 if exact_flag else max(2.0 * dt_val, 0.15 * d_yz)
    r_min = max(0.0, d_yz - 2.0 * s_val - h_val - margin)
    r_max = min(r_horizon, d_yz + h_val + margin)

    if r_max <= r_min:
        return SingleDistanceResult(
            z=z_arr.copy(),
            d_hat=math.nan,
            r_hat=math.nan,
            d_yz=d_yz,
            r_min=r_min,
            r_max=r_max,
            out_of_horizon=True,
            n_evals=0,
            n_bc_solves=0,
            bracket_rho=(math.nan, math.nan),
        )

    r_hist: list[float] = []
    rho_hist: list[float] = []
    bc_solves = 0

    def _eval_r(r_val: float) -> tuple[float, float]:
        nonlocal bc_solves
        res = compute_intersection_volume(
            volume_fn,
            y_arr,
            s_val,
            h_val,
            z_arr,
            r_val,
            dist_from_y,
            dist_from_z,
            T_val,
            alpha_val,
            cache=vol_cache,
            is_exact_cap_profile=exact_flag,
        )
        if r_val > 0.0:
            bc_solves += 2
        r_hist.append(float(r_val))
        rho_hist.append(float(res.rho))
        return float(res.F), float(res.rho)

    F_lo, rho_lo = _eval_r(r_min)
    # Defensive lower-bracket widening if slight metric/discretization offset makes F(r_min) >= 0
    if F_lo >= 0.0 and r_min > 0.0:
        r_min = 0.0
        F_lo, rho_lo = _eval_r(r_min)

    F_hi, rho_hi = _eval_r(r_max)
    # Defensive upper-bracket widening for data-derived distances before flagging out-of-horizon
    if F_hi <= 0.0 and (not exact_flag) and r_max < r_horizon - 1e-12:
        r_max = r_horizon
        F_hi, rho_hi = _eval_r(r_max)

    if F_hi <= 0.0:
        return SingleDistanceResult(
            z=z_arr.copy(),
            d_hat=math.nan,
            r_hat=math.nan,
            d_yz=d_yz,
            r_min=r_min,
            r_max=r_max,
            out_of_horizon=True,
            n_evals=len(r_hist),
            n_bc_solves=bc_solves,
            bracket_rho=(rho_lo, rho_hi),
            r_history=np.asarray(r_hist, dtype=np.float64),
            rho_history=np.asarray(rho_hist, dtype=np.float64),
        )

    if F_lo >= 0.0:
        # Crossing already reached at r_min == 0
        return SingleDistanceResult(
            z=z_arr.copy(),
            d_hat=s_val + r_min,
            r_hat=r_min,
            d_yz=d_yz,
            r_min=r_min,
            r_max=r_max,
            out_of_horizon=False,
            n_evals=len(r_hist),
            n_bc_solves=bc_solves,
            bracket_rho=(rho_lo, rho_hi),
            r_history=np.asarray(r_hist, dtype=np.float64),
            rho_history=np.asarray(rho_hist, dtype=np.float64),
        )

    lo, hi = r_min, r_max
    multiple_crossings = False
    d_hat_iso: float | None = None

    if method == "coarse_then_bisect":
        step = max(2.0 * dt_val, 1e-3)
        n_seg = max(2, int(math.ceil((r_max - r_min) / step)))
        coarse_r = np.linspace(r_min, r_max, n_seg + 1, dtype=np.float64)
        coarse_rho = np.empty_like(coarse_r)
        coarse_F = np.empty_like(coarse_r)
        coarse_F[0], coarse_rho[0] = F_lo, rho_lo
        coarse_F[-1], coarse_rho[-1] = F_hi, rho_hi
        for idx in range(1, n_seg):
            coarse_F[idx], coarse_rho[idx] = _eval_r(float(coarse_r[idx]))

        up_idx = np.flatnonzero((coarse_F[:-1] < 0.0) & (coarse_F[1:] >= 0.0))
        if up_idx.size > 1:
            multiple_crossings = True
            warnings.warn(
                f"Detected {up_idx.size} upward crossings of rho=0.5 at z={z_arr.tolist()}; "
                f"refining first crossing and recording isotonic fit crossing.",
                RuntimeWarning,
                stacklevel=2,
            )
        rho_iso = _isotonic_pava(coarse_rho)
        r_iso = _crossing_from_samples(coarse_r, rho_iso, target=0.5)
        if math.isfinite(r_iso):
            d_hat_iso = s_val + r_iso

        if up_idx.size >= 1:
            k0 = int(up_idx[0])
            lo = float(coarse_r[k0])
            hi = float(coarse_r[k0 + 1])

    # Safeguarded 1D bisection on [lo, hi]
    for _ in range(int(max_iter)):
        if (hi - lo) <= xtol:
            break
        mid = 0.5 * (lo + hi)
        F_mid, _rho_mid = _eval_r(mid)
        if F_mid == 0.0:
            lo = hi = mid
            break
        if F_mid < 0.0:
            lo = mid
        else:
            hi = mid

    r_hat = 0.5 * (lo + hi)
    return SingleDistanceResult(
        z=z_arr.copy(),
        d_hat=s_val + r_hat,
        r_hat=r_hat,
        d_yz=d_yz,
        r_min=r_min,
        r_max=r_max,
        out_of_horizon=False,
        n_evals=len(r_hist),
        n_bc_solves=bc_solves,
        bracket_rho=(rho_lo, rho_hi),
        r_history=np.asarray(r_hist, dtype=np.float64),
        rho_history=np.asarray(rho_hist, dtype=np.float64),
        multiple_crossings=multiple_crossings,
        d_hat_isotonic=d_hat_iso,
    )


def compute_boundary_distance_curve(
    volume_fn: VolumeEvaluator,
    y: np.ndarray,
    s: float,
    h: float,
    z_pts: np.ndarray,
    T: float,
    dt_s: float,
    alpha: float,
    *,
    oracle: TravelTimeOracle | None = None,
    boundary_distance_provider: BoundaryDistanceProvider | None = None,
    pts_gamma_for_provider: np.ndarray | None = None,
    dist_lookup: BoundaryDistanceLookup | None = None,
    cache: VolumeCache | None = None,
    method: str = "bisection",
    xtol: float = 2e-3,
    max_iter: int = 40,
    skip_trivial_y: bool = False,
    allow_oracle_for_bc: bool = False,
) -> BDFCurveResult:
    """Assemble the full boundary distance curve ``z_i -> d_h(y, s; z_i)`` for receiver points ``z_pts``.

    Supports swapping travel-time backends via ``oracle`` (exact-volume ceilings) or injecting
    data-driven ``boundary_distance_provider(pts_gamma) -> D_gamma`` for BC-data reconstruction.
    """
    _assert_no_oracle_for_bc(
        volume_fn, oracle=oracle, dist_lookup=dist_lookup, allow_oracle_for_bc=allow_oracle_for_bc
    )
    y_raw = np.asarray(y, dtype=np.float64).reshape(-1)
    z_raw = np.asarray(z_pts, dtype=np.float64)
    if z_raw.ndim == 1:
        z_raw = z_raw.reshape(1, -1)
    if dist_lookup is not None:
        gdim = int(dist_lookup.gdim)
    elif pts_gamma_for_provider is not None:
        gdim = int(np.asarray(pts_gamma_for_provider).shape[1])
    elif oracle is not None:
        gdim = int(getattr(oracle, "gdim", 2))
    else:
        gdim = int(min(y_raw.size, z_raw.shape[1]))
    y_arr = np.ascontiguousarray(y_raw[:gdim], dtype=np.float64)
    z_nd = np.ascontiguousarray(z_raw[:, :gdim], dtype=np.float64)

    if dist_lookup is None:
        if boundary_distance_provider is not None:
            pts_src = (
                np.ascontiguousarray(
                    np.asarray(pts_gamma_for_provider, dtype=np.float64)[:, :gdim], dtype=np.float64
                )
                if pts_gamma_for_provider is not None
                else np.vstack([y_arr.reshape(1, gdim), z_nd])
            )
            dist_lookup = BoundaryDistanceLookup.from_provider(
                pts_src, boundary_distance_provider, is_exact_metric=False
            )
        elif oracle is not None:
            dist_lookup = BoundaryDistanceLookup.from_oracle(oracle)
        else:
            raise ValueError(
                "Provide one of oracle, boundary_distance_provider, or dist_lookup."
            )

    # Pre-factorize the shared depth-s slab once when backed by a dense BCVolumeEstimator
    from bcm.control import BCVolumeEstimator

    if isinstance(volume_fn, BCVolumeEstimator):
        volume_fn.prepare_slab(float(s), float(alpha))
    elif isinstance(getattr(volume_fn, "__self__", None), BCVolumeEstimator):
        getattr(volume_fn, "__self__").prepare_slab(float(s), float(alpha))

    vol_cache = cache if cache is not None else VolumeCache()
    dist_y = dist_lookup.distance_from(y_arr)
    V_y, _m_A, m_slab = compute_cap_volume(
        volume_fn,
        y_arr,
        float(s),
        float(h),
        dist_y,
        float(T),
        float(alpha),
        cache=vol_cache,
        is_exact_cap_profile=dist_lookup.is_exact_metric,
    )

    n_z = z_nd.shape[0]
    d_hat = np.empty(n_z, dtype=np.float64)
    out_of_horizon = np.zeros(n_z, dtype=bool)
    per_point: list[SingleDistanceResult] = []

    for i in range(n_z):
        res_i = estimate_single_distance(
            volume_fn=volume_fn,
            y=y_arr,
            s=float(s),
            h=float(h),
            z=z_nd[i],
            T=float(T),
            dt_s=float(dt_s),
            alpha=float(alpha),
            dist_lookup=dist_lookup,
            dist_from_y=dist_y,
            cache=vol_cache,
            method=method,
            xtol=xtol,
            max_iter=max_iter,
            skip_trivial_y=skip_trivial_y,
            allow_oracle_for_bc=allow_oracle_for_bc,
        )
        d_hat[i] = res_i.d_hat
        out_of_horizon[i] = res_i.out_of_horizon
        per_point.append(res_i)

    return BDFCurveResult(
        y=y_arr.copy(),
        s=float(s),
        h=float(h),
        alpha=float(alpha),
        z_pts=z_nd.copy(),
        d_hat=d_hat,
        out_of_horizon=out_of_horizon,
        V_y=V_y,
        m_slab=m_slab,
        per_point_results=per_point,
    )
