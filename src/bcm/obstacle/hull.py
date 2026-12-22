"""Accessible hull reconstruction, theoretical ground-truth hull, and area/IoU/Dice metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from bcm.obstacle.probing import PointDistanceProvider, eval_point_distances
from wave_solver.meshing import Obstacle2D


@dataclass(frozen=True)
class EvalGrid2D:
    """2D Cartesian midpoint evaluation grid masked to a domain ``M``."""

    X: np.ndarray  # (ny, nx)
    Y: np.ndarray  # (ny, nx)
    points: np.ndarray  # (ny * nx, 2)
    domain_mask: np.ndarray  # (ny * nx,) bool
    cell_area: float

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.X.shape[0]), int(self.X.shape[1]))

    def reshape_mask(self, flat_mask: np.ndarray) -> np.ndarray:
        """Reshape a flat ``(ny * nx,)`` boolean/numeric array back to ``(ny, nx)``."""
        return np.asarray(flat_mask).reshape(self.shape)

    def obstacle_mask(self, obstacles: Sequence[Obstacle2D], tol: float = 0.0) -> np.ndarray:
        """Return flat boolean mask ``(ny * nx,)`` marking points inside ``union(obstacles)`` within ``M``."""
        mask = np.zeros(self.points.shape[0], dtype=bool)
        if not obstacles:
            return mask
        in_dom = self.domain_mask
        dom_pts = self.points[in_dom]
        obs_in = np.zeros(dom_pts.shape[0], dtype=bool)
        for obs in obstacles:
            obs_in |= obs.contains_points(dom_pts, tol=tol)
        mask[in_dom] = obs_in
        return mask


def make_rectangle_eval_grid(
    x0: float = 0.0,
    y0: float = 0.0,
    lx: float = 1.0,
    ly: float = 1.0,
    nx: int = 160,
    ny: int = 160,
) -> EvalGrid2D:
    """Build a uniform midpoint evaluation grid over rectangle ``[x0, x0 + lx] x [y0, y0 + ly]``."""
    nx_i, ny_i = int(nx), int(ny)
    if nx_i < 2 or ny_i < 2:
        raise ValueError(f"nx and ny must be >= 2, got ({nx}, {ny}).")
    dx = float(lx) / nx_i
    dy = float(ly) / ny_i
    xs = float(x0) + (np.arange(nx_i, dtype=np.float64) + 0.5) * dx
    ys = float(y0) + (np.arange(ny_i, dtype=np.float64) + 0.5) * dy
    X, Y = np.meshgrid(xs, ys)
    pts = np.column_stack([X.ravel(), Y.ravel()])
    dom_mask = np.ones(pts.shape[0], dtype=bool)
    return EvalGrid2D(X=X, Y=Y, points=pts, domain_mask=dom_mask, cell_area=dx * dy)


def make_disk_eval_grid(
    center: tuple[float, float] = (0.0, 0.0),
    radius: float = 1.0,
    nx: int = 160,
    ny: int = 160,
    *,
    boundary_margin: float = 1e-4,
) -> EvalGrid2D:
    """Build a uniform Cartesian midpoint grid masked to ``|x - center| <= radius - boundary_margin``.

    The tiny ``boundary_margin`` keeps all masked interior points strictly inside curved FEM meshes
    so ``FEniCSxEikonalOracle`` never encounters exterior sagitta misses.
    """
    nx_i, ny_i = int(nx), int(ny)
    if nx_i < 2 or ny_i < 2:
        raise ValueError(f"nx and ny must be >= 2, got ({nx}, {ny}).")
    cx, cy = float(center[0]), float(center[1])
    r = float(radius)
    dx = (2.0 * r) / nx_i
    dy = (2.0 * r) / ny_i
    xs = (cx - r) + (np.arange(nx_i, dtype=np.float64) + 0.5) * dx
    ys = (cy - r) + (np.arange(ny_i, dtype=np.float64) + 0.5) * dy
    X, Y = np.meshgrid(xs, ys)
    pts = np.column_stack([X.ravel(), Y.ravel()])
    rho = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    r_eff = max(0.0, r - float(boundary_margin))
    dom_mask = rho <= r_eff
    return EvalGrid2D(X=X, Y=Y, points=pts, domain_mask=dom_mask, cell_area=dx * dy)


@dataclass(frozen=True)
class HullMetrics:
    """Area, false-positive/false-negative, and IoU/Dice comparison metrics against ``H_Sigma(Gamma)``."""

    tp_area: float
    fp_area: float
    fn_area: float
    tn_area: float
    domain_area: float
    exact_hull_area: float
    reconstructed_hull_area: float
    fp_rate: float
    fn_rate: float
    iou: float
    dice: float
    symmetric_diff_area: float


def reconstruct_accessible_hull(
    eval_points: np.ndarray,
    domain_mask: np.ndarray,
    probe_points: np.ndarray,
    estimated_radii: Sequence[float] | np.ndarray,
    *,
    distance_provider: PointDistanceProvider = None,
) -> np.ndarray:
    """Compute reconstructed accessible hull ``H_tilde_Sigma(Gamma) = M \\ union_m B_g(y_m, R_tilde_T(y_m))``.

    Evaluates ``distance_provider`` strictly on ``eval_points[domain_mask]`` so eikonal oracles
    never query points outside ``M``. Returns a flat boolean array of length ``len(eval_points)``
    that is ``True`` on ``H_tilde_Sigma(Gamma)`` and ``False`` elsewhere (including outside ``M``).
    """
    pts = np.asarray(eval_points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 2:
        raise ValueError(f"eval_points must have shape (M, 2) or (M, 3), got {pts.shape}.")
    dom = np.asarray(domain_mask, dtype=bool).reshape(-1)
    if dom.size != pts.shape[0]:
        raise ValueError(
            f"domain_mask length {dom.size} does not match eval_points count {pts.shape[0]}."
        )

    p_pts = np.asarray(probe_points, dtype=np.float64)
    if p_pts.ndim == 1:
        p_pts = p_pts.reshape(1, -1)
    r_est = np.asarray(estimated_radii, dtype=np.float64).reshape(-1)
    if p_pts.shape[0] != r_est.size:
        raise ValueError(
            f"probe_points count {p_pts.shape[0]} != estimated_radii length {r_est.size}."
        )

    dom_pts = np.ascontiguousarray(pts[dom, :2], dtype=np.float64)
    free_in_dom = np.zeros(dom_pts.shape[0], dtype=bool)

    for m in range(p_pts.shape[0]):
        r_m = float(r_est[m])
        if r_m <= 0.0:
            continue
        d_m = eval_point_distances(distance_provider, p_pts[m, :2], dom_pts)
        free_in_dom |= d_m <= r_m

    hull_mask = np.zeros(pts.shape[0], dtype=bool)
    hull_mask[dom] = ~free_in_dom
    return hull_mask


def compute_exact_accessible_hull(
    eval_points: np.ndarray,
    domain_mask: np.ndarray,
    probe_points: np.ndarray,
    T: float,
    *,
    obstacles: Sequence[Obstacle2D] | None = None,
    obstacle_mask: np.ndarray | None = None,
    distance_provider: PointDistanceProvider = None,
    n_boundary_samples: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute theoretical accessible hull ``H_Sigma(Gamma)`` and exact obstacle-free radii ``R_T^exact(y_m)``.

    For each ``y_m`` in ``probe_points``:
        ``R_T^exact(y_m) = min(T, inf_{x in Sigma} d_g(y_m, x))``
        ``H_Sigma(Gamma) = M \\ union_m B_g(y_m, R_T^exact(y_m))``.

    Returns ``(exact_hull_mask, exact_radii)``.
    """
    if obstacles is None and obstacle_mask is None:
        raise ValueError("Specify at least one of obstacles or obstacle_mask.")

    pts = np.asarray(eval_points, dtype=np.float64)
    dom = np.asarray(domain_mask, dtype=bool).reshape(-1)
    if dom.size != pts.shape[0]:
        raise ValueError(
            f"domain_mask length {dom.size} does not match eval_points count {pts.shape[0]}."
        )
    p_pts = np.asarray(probe_points, dtype=np.float64)
    if p_pts.ndim == 1:
        p_pts = p_pts.reshape(1, -1)
    p_2d = np.ascontiguousarray(p_pts[:, :2], dtype=np.float64)
    T_val = float(T)

    obs_list = tuple(obstacles) if obstacles is not None else ()
    obs_bdy_pts: np.ndarray | None = None
    if obs_list and distance_provider is not None:
        obs_bdy_pts = np.vstack([obs.sample_boundary(n_boundary_samples) for obs in obs_list])

    obs_grid_pts: np.ndarray | None = None
    if obstacle_mask is not None:
        om = np.asarray(obstacle_mask, dtype=bool).reshape(-1)
        if om.size != pts.shape[0]:
            raise ValueError(
                f"obstacle_mask length {om.size} does not match eval_points count {pts.shape[0]}."
            )
        in_obs = dom & om
        if np.any(in_obs):
            obs_grid_pts = np.ascontiguousarray(pts[in_obs, :2], dtype=np.float64)

    n_y = p_2d.shape[0]
    exact_radii = np.full(n_y, T_val, dtype=np.float64)

    for m in range(n_y):
        y_m = p_2d[m]
        if obs_list and distance_provider is None:
            r_exact = min(obs.distance_to_point(y_m) for obs in obs_list)
            exact_radii[m] = min(T_val, float(r_exact))
        else:
            r_min = T_val
            if obs_bdy_pts is not None:
                d_bdy = eval_point_distances(distance_provider, y_m, obs_bdy_pts)
                if d_bdy.size > 0:
                    r_min = min(r_min, float(np.min(d_bdy)))
            if obs_grid_pts is not None:
                d_grid = eval_point_distances(distance_provider, y_m, obs_grid_pts)
                if d_grid.size > 0:
                    r_min = min(r_min, float(np.min(d_grid)))
            exact_radii[m] = max(0.0, r_min)

    exact_hull = reconstruct_accessible_hull(
        pts,
        dom,
        p_2d,
        exact_radii,
        distance_provider=distance_provider,
    )
    return exact_hull, exact_radii


def evaluate_hull_metrics(
    reconstructed_hull: np.ndarray,
    exact_hull: np.ndarray,
    domain_mask: np.ndarray,
    cell_area: float = 1.0,
) -> HullMetrics:
    """Compute false-positive/false-negative areas, IoU, and Dice score inside ``domain_mask``."""
    rec = np.asarray(reconstructed_hull, dtype=bool).reshape(-1)
    ex = np.asarray(exact_hull, dtype=bool).reshape(-1)
    dom = np.asarray(domain_mask, dtype=bool).reshape(-1)
    if not (rec.size == ex.size == dom.size):
        raise ValueError(
            f"Mask length mismatch: reconstructed={rec.size}, exact={ex.size}, domain={dom.size}."
        )
    area = float(cell_area)
    if area <= 0.0:
        raise ValueError(f"cell_area must be > 0, got {cell_area}.")

    rec_d = rec & dom
    ex_d = ex & dom
    tp = int(np.sum(rec_d & ex_d))
    fp = int(np.sum(rec_d & (~ex_d)))
    fn = int(np.sum((~rec_d) & ex_d))
    tn = int(np.sum((~rec_d) & (~ex_d) & dom))
    n_dom = int(np.sum(dom))

    tp_a = tp * area
    fp_a = fp * area
    fn_a = fn * area
    tn_a = tn * area
    dom_a = n_dom * area
    ex_a = (tp + fn) * area
    rec_a = (tp + fp) * area

    union = tp + fp + fn
    iou = float(tp / union) if union > 0 else 1.0
    denom_dice = 2 * tp + fp + fn
    dice = float((2 * tp) / denom_dice) if denom_dice > 0 else 1.0

    return HullMetrics(
        tp_area=tp_a,
        fp_area=fp_a,
        fn_area=fn_a,
        tn_area=tn_a,
        domain_area=dom_a,
        exact_hull_area=ex_a,
        reconstructed_hull_area=rec_a,
        fp_rate=float(fp_a / dom_a) if dom_a > 0.0 else 0.0,
        fn_rate=float(fn_a / dom_a) if dom_a > 0.0 else 0.0,
        iou=iou,
        dice=dice,
        symmetric_diff_area=fp_a + fn_a,
    )
