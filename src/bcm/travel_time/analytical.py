"""Exact analytical Travel-Time Oracle for constant-speed flat rectangle (Test 1) and disk (Test 2)."""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Literal

import numpy as np
from scipy.integrate import quad

from bcm.travel_time.base import TravelTimeOracle


def _normalize_pts_2d(pts: np.ndarray) -> np.ndarray:
    """Normalize point array of shape ``(M, 2)``, ``(M, 3)``, or ``(d,)`` to ``(M, 2)``."""
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim == 1:
        if arr.size < 2:
            raise ValueError(f"Expected 2D/3D point, got shape {arr.shape}.")
        return arr[:2].reshape(1, 2)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        return arr[:, :2]
    raise ValueError(f"Expected points of shape (M, d) with d >= 2, got {arr.shape}.")


def _merge_intervals(intervals: list[tuple[float, float]]) -> float:
    """Return total Lebesgue measure of a union of closed 1D intervals ``[(a, b), ...]``."""
    valid = [(a, b) for a, b in intervals if b > a]
    if not valid:
        return 0.0
    valid.sort(key=lambda iv: iv[0])
    total = 0.0
    cur_a, cur_b = valid[0]
    for a, b in valid[1:]:
        if a <= cur_b:
            if b > cur_b:
                cur_b = b
        else:
            total += cur_b - cur_a
            cur_a, cur_b = a, b
    total += cur_b - cur_a
    return float(total)


def _add_wrapped_arc(
    intervals: list[tuple[float, float]],
    a: float,
    b: float,
) -> None:
    """Wrap an angular interval ``[a, b]`` into ``[-pi, pi]`` and append sub-intervals."""
    span = b - a
    if span <= 0.0:
        return
    if span >= 2.0 * math.pi - 1e-14:
        intervals.append((-math.pi, math.pi))
        return
    # Shift start into [-pi, pi)
    start = ((a + math.pi) % (2.0 * math.pi)) - math.pi
    end = start + span
    if end <= math.pi:
        intervals.append((start, end))
    else:
        intervals.append((start, math.pi))
        intervals.append((-math.pi, end - 2.0 * math.pi))


def _circle_circle_intersections(
    c1: tuple[float, float], r1: float, c2: tuple[float, float], r2: float
) -> list[tuple[float, float]]:
    """Return the 0, 1, or 2 intersection points of two circles ``(c1, r1)`` and ``(c2, r2)``."""
    if r1 <= 0.0 or r2 <= 0.0:
        return []
    dx = c2[0] - c1[0]
    dy = c2[1] - c1[1]
    d = math.hypot(dx, dy)
    if d < 1e-14 or d > r1 + r2 + 1e-14 or d < abs(r1 - r2) - 1e-14:
        return []
    a = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d)
    h2 = max(0.0, r1 * r1 - a * a)
    h = math.sqrt(h2)
    xm = c1[0] + a * dx / d
    ym = c1[1] + a * dy / d
    if h < 1e-14:
        return [(xm, ym)]
    rx = -dy * (h / d)
    ry = dx * (h / d)
    return [(xm + rx, ym + ry), (xm - rx, ym - ry)]


def _merge_sorted_breakpoints(pts: list[float], lo: float, hi: float, tol: float = 1e-12) -> list[float]:
    """Filter breakpoints to ``[lo, hi]``, sort, and deduplicate within ``tol``."""
    filtered = [lo, hi] + [float(v) for v in pts if lo < float(v) < hi]
    filtered.sort()
    out = [filtered[0]]
    for v in filtered[1:]:
        if v - out[-1] > tol:
            out.append(v)
    if out[-1] < hi:
        out[-1] = hi
    return out


class AnalyticalOracle(TravelTimeOracle):
    """Fast exact travel-time oracle for constant-speed 2D geometries.

    Supports:
    - ``geometry="flat_rectangle"``: ``Omega = [x0, x1] x [y0, y1]``, active top segment
      ``Gamma = [gx0, gx1] x {y1}`` (Test 1 baseline).
    - ``geometry="disk"``: ``Omega = {x : |x - center| <= radius}``, active circular arc
      ``Gamma = {theta in [theta0, theta1]}`` with exact interior chord distances (Test 2).
    """

    def __init__(
        self,
        geometry: str = "flat_rectangle",
        *,
        c0: float = 1.0,
        # flat_rectangle parameters
        x_bounds: tuple[float, float] = (-3.0, 3.0),
        y_bounds: tuple[float, float] = (-1.5, 0.0),
        gamma_x: tuple[float, float] = (-1.5, 1.5),
        # disk parameters
        center: tuple[float, float] = (0.0, 0.0),
        radius: float = 1.0,
        arc_angles: tuple[float, float] = (-2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0),
    ) -> None:
        if c0 <= 0.0:
            raise ValueError(f"Wave speed c0 must be positive, got {c0}.")
        self.geometry = str(geometry).strip().lower()
        if self.geometry not in ("flat_rectangle", "disk"):
            raise ValueError(
                f"Unsupported AnalyticalOracle geometry {geometry!r}; expected 'flat_rectangle' or 'disk'."
            )
        self.c0 = float(c0)

        self.x_bounds = (float(x_bounds[0]), float(x_bounds[1]))
        self.y_bounds = (float(y_bounds[0]), float(y_bounds[1]))
        self.gamma_x = (float(gamma_x[0]), float(gamma_x[1]))

        self.center = np.array([float(center[0]), float(center[1])], dtype=np.float64)
        self.radius = float(radius)
        self.arc_angles = (float(arc_angles[0]), float(arc_angles[1]))

        if self.geometry == "flat_rectangle":
            if self.x_bounds[1] <= self.x_bounds[0] or self.y_bounds[1] <= self.y_bounds[0]:
                raise ValueError(f"Invalid rectangle bounds: x={self.x_bounds}, y={self.y_bounds}.")
            if not (self.x_bounds[0] <= self.gamma_x[0] < self.gamma_x[1] <= self.x_bounds[1]):
                raise ValueError(f"gamma_x={self.gamma_x} must lie inside x_bounds={self.x_bounds}.")
        else:
            if self.radius <= 0.0:
                raise ValueError(f"radius must be positive, got {self.radius}.")
            span = self.arc_angles[1] - self.arc_angles[0]
            if not (0.0 < span <= 2.0 * math.pi + 1e-12):
                raise ValueError(f"Invalid arc_angles={self.arc_angles}.")

    @classmethod
    def flat_rectangle(
        cls,
        x_bounds: tuple[float, float] = (-3.0, 3.0),
        y_bounds: tuple[float, float] = (-1.5, 0.0),
        gamma_x: tuple[float, float] = (-1.5, 1.5),
        c0: float = 1.0,
    ) -> AnalyticalOracle:
        """Construct an analytical oracle for the Test 1 flat-boundary rectangle."""
        return cls(
            geometry="flat_rectangle",
            c0=c0,
            x_bounds=x_bounds,
            y_bounds=y_bounds,
            gamma_x=gamma_x,
        )

    @classmethod
    def disk(
        cls,
        center: tuple[float, float] = (0.0, 0.0),
        radius: float = 1.0,
        arc_angles: tuple[float, float] = (-2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0),
        c0: float = 1.0,
    ) -> AnalyticalOracle:
        """Construct an analytical oracle for the Test 2 constant-speed disk."""
        return cls(
            geometry="disk",
            c0=c0,
            center=center,
            radius=radius,
            arc_angles=arc_angles,
        )

    def c_and_grad(self, pt: np.ndarray) -> tuple[float, np.ndarray]:
        """Constant speed and zero gradient matching ``normal_geodesic_point`` signature."""
        arr = np.asarray(pt, dtype=np.float64).reshape(-1)
        return self.c0, np.zeros(arr.size, dtype=np.float64)

    def contains_point(self, x: np.ndarray, tol: float = 1e-9) -> bool:
        pt = _normalize_pts_2d(x)[0]
        if self.geometry == "flat_rectangle":
            return (
                self.x_bounds[0] - tol <= pt[0] <= self.x_bounds[1] + tol
                and self.y_bounds[0] - tol <= pt[1] <= self.y_bounds[1] + tol
            )
        dist = float(np.hypot(pt[0] - self.center[0], pt[1] - self.center[1]))
        return dist <= self.radius + tol

    def distance_from_point(self, x0: np.ndarray, eval_pts: np.ndarray) -> np.ndarray:
        p0 = _normalize_pts_2d(x0)[0]
        pts = _normalize_pts_2d(eval_pts)
        return np.linalg.norm(pts - p0[None, :], axis=1) / self.c0

    def distance_to_gamma(self, eval_pts: np.ndarray) -> np.ndarray:
        pts = _normalize_pts_2d(eval_pts)
        if self.geometry == "flat_rectangle":
            gx0, gx1 = self.gamma_x
            y_top = self.y_bounds[1]
            dx = np.maximum(0.0, np.maximum(gx0 - pts[:, 0], pts[:, 0] - gx1))
            dy = pts[:, 1] - y_top
            return np.hypot(dx, dy) / self.c0

        # Disk with active arc [theta0, theta1]
        theta0, theta1 = self.arc_angles
        span = theta1 - theta0
        dx = pts[:, 0] - self.center[0]
        dy = pts[:, 1] - self.center[1]
        rho = np.hypot(dx, dy)
        if span >= 2.0 * math.pi - 1e-12:
            return np.abs(self.radius - rho) / self.c0

        ang = np.arctan2(dy, dx)
        rel = np.mod(ang - theta0, 2.0 * math.pi)
        on_sector = rel <= span + 1e-14
        d_rad = np.abs(self.radius - rho)
        e0 = self.center + self.radius * np.array([math.cos(theta0), math.sin(theta0)])
        e1 = self.center + self.radius * np.array([math.cos(theta1), math.sin(theta1)])
        d_e0 = np.linalg.norm(pts - e0[None, :], axis=1)
        d_e1 = np.linalg.norm(pts - e1[None, :], axis=1)
        return np.where(on_sector, d_rad, np.minimum(d_e0, d_e1)) / self.c0

    def boundary_distance_matrix(self, pts_gamma: np.ndarray) -> np.ndarray:
        pts = _normalize_pts_2d(pts_gamma)
        diff = pts[:, None, :] - pts[None, :, :]
        D = np.linalg.norm(diff, axis=2) / self.c0
        return 0.5 * (D + D.T)

    def _exact_volume_flat_cap_profile(self, slab_depth: float, peaks: list[tuple[np.ndarray, float]]) -> float:
        x0, x1 = self.x_bounds
        y0, y1 = self.y_bounds
        gx0, gx1 = self.gamma_x
        r_slab = max(0.0, float(slab_depth) * self.c0)
        balls = [(float(p[0]), float(p[1]), max(0.0, float(R) * self.c0)) for p, R in peaks if R > 0.0]

        if r_slab <= 0.0 and not balls:
            return 0.0

        # Collect exact y-breakpoints where slice topology changes
        y_breaks: list[float] = []
        if r_slab > 0.0:
            y_breaks.append(y1 - r_slab)
        for _px, py, r_k in balls:
            y_breaks.extend([py - r_k, py, py + r_k])

        # Circle-circle intersections (including slab endpoint circles at (gx0, y1), (gx1, y1))
        all_circles: list[tuple[tuple[float, float], float]] = [((px, py), r_k) for px, py, r_k in balls]
        if r_slab > 0.0:
            all_circles.append(((gx0, y1), r_slab))
            all_circles.append(((gx1, y1), r_slab))
        for i in range(len(all_circles)):
            for j in range(i + 1, len(all_circles)):
                for _ix, iy in _circle_circle_intersections(
                    all_circles[i][0], all_circles[i][1], all_circles[j][0], all_circles[j][1]
                ):
                    y_breaks.append(iy)

        breaks = _merge_sorted_breakpoints(y_breaks, y0, y1)

        def _slice_len(y_val: float) -> float:
            ivs: list[tuple[float, float]] = []
            if r_slab > 0.0:
                dy = y1 - y_val
                if 0.0 <= dy <= r_slab:
                    dx = math.sqrt(max(0.0, r_slab * r_slab - dy * dy))
                    ivs.append((max(x0, gx0 - dx), min(x1, gx1 + dx)))
            for px, py, r_k in balls:
                dy = abs(y_val - py)
                if dy <= r_k:
                    dx = math.sqrt(max(0.0, r_k * r_k - dy * dy))
                    ivs.append((max(x0, px - dx), min(x1, px + dx)))
            return _merge_intervals(ivs)

        total = 0.0
        for ya, yb in zip(breaks[:-1], breaks[1:], strict=True):
            val, _ = quad(_slice_len, ya, yb, epsabs=1e-12, epsrel=1e-11, limit=100)
            total += val
        return float(total)

    def _exact_volume_disk_cap_profile(self, slab_depth: float, peaks: list[tuple[np.ndarray, float]]) -> float:
        R = self.radius
        cx, cy = float(self.center[0]), float(self.center[1])
        theta0, theta1 = self.arc_angles
        span = theta1 - theta0
        full_circle = span >= 2.0 * math.pi - 1e-12
        r_slab = max(0.0, float(slab_depth) * self.c0)

        # Shift all peak centers relative to disk center
        balls: list[tuple[float, float, float, float, float]] = []
        for p, R_k in peaks:
            r_euc = max(0.0, float(R_k) * self.c0)
            if r_euc > 0.0:
                qx = float(p[0]) - cx
                qy = float(p[1]) - cy
                balls.append((qx, qy, math.hypot(qx, qy), math.atan2(qy, qx), r_euc))

        if r_slab <= 0.0 and not balls:
            return 0.0

        # Slab endpoint balls (only needed for partial arc)
        slab_end_balls: list[tuple[float, float, float, float, float]] = []
        if r_slab > 0.0 and not full_circle:
            for th in (theta0, theta1):
                qx = R * math.cos(th)
                qy = R * math.sin(th)
                slab_end_balls.append((qx, qy, R, th, r_slab))

        all_balls = balls + slab_end_balls

        # Radial breakpoints in [0, R]
        r_breaks: list[float] = []
        if r_slab > 0.0:
            r_breaks.append(R - r_slab)
        for _qx, _qy, dq, _aq, rq in all_balls:
            r_breaks.extend([abs(dq - rq), dq + rq])

        # Circle-circle intersections give exact radial breakpoints
        for i in range(len(all_balls)):
            for j in range(i + 1, len(all_balls)):
                pts_ij = _circle_circle_intersections(
                    (all_balls[i][0], all_balls[i][1]),
                    all_balls[i][4],
                    (all_balls[j][0], all_balls[j][1]),
                    all_balls[j][4],
                )
                for ix, iy in pts_ij:
                    r_breaks.append(math.hypot(ix, iy))

        breaks = _merge_sorted_breakpoints(r_breaks, 0.0, R)

        def _radial_integrand(rho: float) -> float:
            if rho <= 0.0:
                return 0.0
            ivs: list[tuple[float, float]] = []
            if r_slab > 0.0 and (R - rho) <= r_slab:
                if full_circle:
                    return rho * 2.0 * math.pi
                _add_wrapped_arc(ivs, theta0, theta1)
            for _qx, _qy, dq, aq, rq in all_balls:
                if rho + dq <= rq:
                    return rho * 2.0 * math.pi
                if abs(rho - dq) >= rq:
                    continue
                if dq < 1e-14:
                    if rho <= rq:
                        return rho * 2.0 * math.pi
                    continue
                cos_val = (rho * rho + dq * dq - rq * rq) / (2.0 * rho * dq)
                cos_val = max(-1.0, min(1.0, cos_val))
                dth = math.acos(cos_val)
                _add_wrapped_arc(ivs, aq - dth, aq + dth)
            return rho * _merge_intervals(ivs)

        total = 0.0
        for ra, rb in zip(breaks[:-1], breaks[1:], strict=True):
            val, _ = quad(_radial_integrand, ra, rb, epsabs=1e-12, epsrel=1e-11, limit=100)
            total += val
        return float(total)

    def _fallback_quadrature_volume(self, tau_fn: Callable[[np.ndarray], np.ndarray]) -> float:
        """General high-resolution quadrature fallback for arbitrary black-box ``tau_fn`` callables."""
        n_gamma = 256
        if self.geometry == "flat_rectangle":
            gx = np.linspace(self.gamma_x[0], self.gamma_x[1], n_gamma)
            z_pts = np.column_stack([gx, np.full(n_gamma, self.y_bounds[1], dtype=np.float64)])
            # Tensor midpoint grid over rectangle
            nx, ny = 240, 120
            xs = np.linspace(self.x_bounds[0], self.x_bounds[1], nx, endpoint=False) + 0.5 * (
                self.x_bounds[1] - self.x_bounds[0]
            ) / nx
            ys = np.linspace(self.y_bounds[0], self.y_bounds[1], ny, endpoint=False) + 0.5 * (
                self.y_bounds[1] - self.y_bounds[0]
            ) / ny
            XX, YY = np.meshgrid(xs, ys)
            q_pts = np.column_stack([XX.ravel(), YY.ravel()])
            cell_area = ((self.x_bounds[1] - self.x_bounds[0]) / nx) * (
                (self.y_bounds[1] - self.y_bounds[0]) / ny
            )
            weights = np.full(q_pts.shape[0], cell_area, dtype=np.float64)
        else:
            theta0, theta1 = self.arc_angles
            thetas = np.linspace(theta0, theta1, n_gamma)
            z_pts = np.column_stack(
                [self.center[0] + self.radius * np.cos(thetas), self.center[1] + self.radius * np.sin(thetas)]
            )
            nr, nt = 160, 240
            dr = self.radius / nr
            dth = 2.0 * math.pi / nt
            rs = (np.arange(nr) + 0.5) * dr
            ths = (np.arange(nt) + 0.5) * dth - math.pi
            RR, TT = np.meshgrid(rs, ths)
            q_pts = np.column_stack(
                [self.center[0] + (RR * np.cos(TT)).ravel(), self.center[1] + (RR * np.sin(TT)).ravel()]
            )
            weights = (RR * dr * dth).ravel()

        z_3xN = np.zeros((3, z_pts.shape[0]), dtype=np.float64)
        z_3xN[:2, :] = z_pts.T
        tau_vals = np.asarray(tau_fn(z_3xN), dtype=np.float64).reshape(-1)
        pos = tau_vals > 0.0
        if not np.any(pos):
            return 0.0
        z_pos = z_pts[pos]
        t_pos = tau_vals[pos]

        # Evaluate min_j (|q - z_j| / c0 - tau_j) in chunks to keep memory small
        inside = np.zeros(q_pts.shape[0], dtype=bool)
        chunk = 4096
        for start in range(0, q_pts.shape[0], chunk):
            end = min(start + chunk, q_pts.shape[0])
            dists = np.linalg.norm(q_pts[start:end, None, :] - z_pos[None, :, :], axis=2) / self.c0
            phi = np.min(dists - t_pos[None, :], axis=1)
            inside[start:end] = phi <= 0.0
        return float(np.sum(weights[inside]))

    def exact_domain_volume(
        self,
        tau_fn: Callable[[np.ndarray], np.ndarray],
        *,
        volume_weight: Literal["euclidean", "riemannian"] = "euclidean",
    ) -> float:
        """Return exact Euclidean ``Vol_e(M(tau))`` or Riemannian ``Vol_g(M(tau)) = c0^{-2} Vol_e(M(tau))``."""
        if volume_weight not in ("euclidean", "riemannian"):
            raise ValueError(
                f"volume_weight must be 'euclidean' or 'riemannian', got {volume_weight!r}."
            )
        weight_scale = (1.0 / (self.c0 * self.c0)) if volume_weight == "riemannian" else 1.0

        if isinstance(tau_fn, (int, float, np.floating, np.integer)):
            s_val = float(tau_fn)
            if self.geometry == "flat_rectangle":
                vol = self._exact_volume_flat_cap_profile(s_val, [])
            else:
                vol = self._exact_volume_disk_cap_profile(s_val, [])
            return float(weight_scale * vol)

        # Fast machine-precision path for structured TauProfile objects (slab, single cap, union of caps)
        if getattr(tau_fn, "is_exact_cap_profile", False):
            slab_depth = float(getattr(tau_fn, "slab_depth", 0.0))
            peaks: list[tuple[np.ndarray, float]] = list(getattr(tau_fn, "peaks", ()))
            if self.geometry == "flat_rectangle":
                vol = self._exact_volume_flat_cap_profile(slab_depth, peaks)
            else:
                vol = self._exact_volume_disk_cap_profile(slab_depth, peaks)
            return float(weight_scale * vol)

        return float(weight_scale * self._fallback_quadrature_volume(tau_fn))
