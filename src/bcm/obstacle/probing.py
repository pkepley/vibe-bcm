"""Geodesic ball probing and obstacle-free radius extraction (Sec. 3.4 of arXiv:1210.0689)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from bcm.bdf.tau_profiles import PointDistanceFn, _coords_3xM_to_Mx2, make_tau_cone
from bcm.obstacle.calibration import CalibratedVolumeEstimator
from bcm.travel_time.base import TravelTimeOracle

PointDistanceProvider = TravelTimeOracle | Callable[[np.ndarray, np.ndarray], np.ndarray] | None
ThresholdRule = Literal["abs", "one_sided"]
CrossingMode = Literal["max_valid", "first_crossing"]


def eval_point_distances(
    distance_provider: PointDistanceProvider,
    anchor: np.ndarray,
    eval_pts_2d: np.ndarray,
) -> np.ndarray:
    """Evaluate background distances ``d_g(anchor, p)`` for ``eval_pts_2d`` of shape ``(M, 2)``."""
    y_arr = np.asarray(anchor, dtype=np.float64).reshape(-1)[:2]
    pts = np.asarray(eval_pts_2d, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    pts_2d = pts[:, :2]
    if distance_provider is None:
        return np.linalg.norm(pts_2d - y_arr[None, :], axis=1)
    if isinstance(distance_provider, TravelTimeOracle):
        return np.asarray(distance_provider.distance_from_point(y_arr, pts_2d), dtype=np.float64).reshape(-1)
    return np.asarray(distance_provider(y_arr, pts_2d), dtype=np.float64).reshape(-1)


def _make_tau_distance_fn(
    distance_provider: PointDistanceProvider,
    anchor: np.ndarray,
) -> PointDistanceFn:
    """Build a FEniCSx-compatible ``(3, M) -> (M,)`` distance callable from ``anchor``."""
    y_arr = np.asarray(anchor, dtype=np.float64).reshape(-1)[:2].copy()

    def _dist(x: np.ndarray) -> np.ndarray:
        pts_2d = _coords_3xM_to_Mx2(x, gdim=2)
        return eval_point_distances(distance_provider, y_arr, pts_2d)

    return _dist


def extract_obstacle_free_radius(
    radii: Sequence[float] | np.ndarray,
    delta_v: Sequence[float] | np.ndarray,
    eps: float,
    *,
    rule: ThresholdRule = "abs",
    crossing_mode: CrossingMode = "max_valid",
    persistence: int = 1,
) -> float:
    """Extract estimated obstacle-free radius ``R_tilde_T(y)`` from calibrated ``delta_v(r_l)``.

    Parameters
    ----------
    radii:
        Strictly increasing sequence of probing radii ``r_1 < r_2 < ... < r_L <= T``.
    delta_v:
        Calibrated volume differences ``Delta V_alpha(tau_{r_l}^y)`` of matching length ``L``.
    eps:
        Non-negative detection threshold ``epsilon``.
    rule:
        - ``"abs"``: obstacle-free iff ``|delta_v| <= eps`` (arXiv:1210.0689 Sec. 3.4).
        - ``"one_sided"``: obstacle-free iff ``delta_v >= -eps`` (ignores positive noise spikes).
    crossing_mode:
        - ``"max_valid"``: ``max{r_l : valid(r_l)}`` (or ``0.0`` if none).
        - ``"first_crossing"``: largest ``r_l`` prior to the first run of ``persistence``
          consecutive invalid radii (or ``radii[-1]`` if no such run occurs).
    persistence:
        Number of consecutive threshold violations required when ``crossing_mode='first_crossing'``.
    """
    r_arr = np.asarray(radii, dtype=np.float64).reshape(-1)
    dv_arr = np.asarray(delta_v, dtype=np.float64).reshape(-1)
    if r_arr.size == 0 or r_arr.size != dv_arr.size:
        raise ValueError(
            f"radii (len={r_arr.size}) and delta_v (len={dv_arr.size}) must be non-empty and equal length."
        )
    if r_arr.size >= 2 and np.any(np.diff(r_arr) <= 0.0):
        raise ValueError("radii must be strictly increasing.")
    eps_f = float(eps)
    if eps_f < 0.0:
        raise ValueError(f"eps must be >= 0, got {eps}.")
    if rule not in ("abs", "one_sided"):
        raise ValueError(f"Unsupported rule {rule!r}; expected 'abs' or 'one_sided'.")
    if crossing_mode not in ("max_valid", "first_crossing"):
        raise ValueError(
            f"Unsupported crossing_mode {crossing_mode!r}; expected 'max_valid' or 'first_crossing'."
        )
    pers = int(persistence)
    if pers < 1:
        raise ValueError(f"persistence must be >= 1, got {persistence}.")

    valid = (np.abs(dv_arr) <= eps_f) if rule == "abs" else (dv_arr >= -eps_f)

    if crossing_mode == "max_valid":
        good = np.flatnonzero(valid)
        return float(r_arr[int(good[-1])]) if good.size > 0 else 0.0

    # first_crossing with persistence
    consec_bad = 0
    for idx, is_ok in enumerate(valid):
        if not bool(is_ok):
            consec_bad += 1
            if consec_bad >= pers:
                first_bad_start = idx - pers + 1
                return float(r_arr[first_bad_start - 1]) if first_bad_start > 0 else 0.0
        else:
            consec_bad = 0
    return float(r_arr[-1])


@dataclass(frozen=True)
class ObstacleProbeResult:
    """Result of sweeping geodesic cone profiles ``tau_{r_l}^{y_m}`` over probe points and radii."""

    probe_points: np.ndarray  # (N_y, 2)
    radii: np.ndarray  # (L,)
    v_obstacle: np.ndarray  # (N_y, L)
    v_background: np.ndarray  # (N_y, L)
    delta_v: np.ndarray  # (N_y, L)
    estimated_radii: np.ndarray  # (N_y,)
    alpha: float
    eps: float
    rule: ThresholdRule
    crossing_mode: CrossingMode

    def reextract_radii(
        self,
        eps: float,
        *,
        rule: ThresholdRule | None = None,
        crossing_mode: CrossingMode | None = None,
        persistence: int = 1,
    ) -> ObstacleProbeResult:
        """Re-extract ``estimated_radii`` with a different threshold or rule without re-solving."""
        r_rule = self.rule if rule is None else rule
        c_mode = self.crossing_mode if crossing_mode is None else crossing_mode
        new_est = np.array(
            [
                extract_obstacle_free_radius(
                    self.radii,
                    self.delta_v[m],
                    eps,
                    rule=r_rule,
                    crossing_mode=c_mode,
                    persistence=persistence,
                )
                for m in range(self.probe_points.shape[0])
            ],
            dtype=np.float64,
        )
        return replace(
            self,
            estimated_radii=new_est,
            eps=float(eps),
            rule=r_rule,
            crossing_mode=c_mode,
        )


def probe_obstacle_radii(
    estimator: CalibratedVolumeEstimator,
    probe_points: np.ndarray,
    radii: Sequence[float] | np.ndarray,
    alpha: float,
    eps: float,
    *,
    distance_provider: PointDistanceProvider = None,
    rule: ThresholdRule = "abs",
    crossing_mode: CrossingMode = "max_valid",
    persistence: int = 1,
) -> ObstacleProbeResult:
    """Sweep cone profiles ``tau_{r_l}^{y_m}(x) = max(r_l - d_g(x, y_m), 0)`` and estimate ``R_tilde_T(y_m)``.

    Parameters
    ----------
    estimator:
        ``CalibratedVolumeEstimator`` wrapping ``(Lambda_Sigma, Lambda_0)``.
    probe_points:
        Array of probe locations on ``Gamma`` of shape ``(N_y, 2)`` (or ``(N_y, 3)``).
    radii:
        Strictly increasing probing radii ``r_1 < ... < r_L <= T``.
    alpha:
        Tikhonov regularization parameter shared across obstacle and background solves.
    eps:
        Detection threshold ``epsilon`` for radius extraction.
    distance_provider:
        Optional ``TravelTimeOracle`` (e.g. ``FEniCSxEikonalOracle`` for heterogeneous ``c(x)``),
        callable ``(y, pts_2d) -> dists``, or ``None`` for Euclidean distance (``c == 1``).
    """
    pts = np.asarray(probe_points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] < 2:
        raise ValueError(f"probe_points must have shape (N_y, 2) or (N_y, 3), got {pts.shape}.")
    pts_2d = np.ascontiguousarray(pts[:, :2], dtype=np.float64)

    r_arr = np.asarray(radii, dtype=np.float64).reshape(-1)
    if r_arr.size == 0:
        raise ValueError("radii must be non-empty.")
    if r_arr.size >= 2 and np.any(np.diff(r_arr) <= 0.0):
        raise ValueError("radii must be strictly increasing.")
    if float(r_arr[0]) <= 0.0 or float(r_arr[-1]) > estimator.T + 1e-12:
        raise ValueError(
            f"radii must lie in (0, T={estimator.T}], got [{r_arr[0]}, {r_arr[-1]}]."
        )

    n_y = int(pts_2d.shape[0])
    n_r = int(r_arr.size)
    v_obs = np.empty((n_y, n_r), dtype=np.float64)
    v_bg = np.empty((n_y, n_r), dtype=np.float64)
    dv = np.empty((n_y, n_r), dtype=np.float64)
    est_r = np.empty(n_y, dtype=np.float64)

    for m in range(n_y):
        y_m = pts_2d[m]
        dist_fn = _make_tau_distance_fn(distance_provider, y_m)
        for l_idx, r_val in enumerate(r_arr):
            tau_cone = make_tau_cone(y_m, float(r_val), dist_fn, estimator.T)
            pt_res = estimator.estimate(tau_cone, alpha)
            v_obs[m, l_idx] = pt_res.v_obstacle
            v_bg[m, l_idx] = pt_res.v_background
            dv[m, l_idx] = pt_res.delta_v
        est_r[m] = extract_obstacle_free_radius(
            r_arr,
            dv[m],
            eps,
            rule=rule,
            crossing_mode=crossing_mode,
            persistence=persistence,
        )

    return ObstacleProbeResult(
        probe_points=pts_2d,
        radii=r_arr.copy(),
        v_obstacle=v_obs,
        v_background=v_bg,
        delta_v=dv,
        estimated_radii=est_r,
        alpha=float(alpha),
        eps=float(eps),
        rule=rule,
        crossing_mode=crossing_mode,
    )
