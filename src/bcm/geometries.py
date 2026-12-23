"""Curved validation geometries for Boundary Control experiments."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable

from mpi4py import MPI
import numpy as np

from wave_solver.meshing import (
    BoundaryRefinementSpec,
    DiskObstacle,
    EllipseObstacle,
    MeshBundle,
    OBSTACLE_TAG,
    Obstacle2D,
    PolygonObstacle,
    create_adapted_gmsh_mesh,
    create_perforated_disk_2d,
    create_perforated_rectangle_2d,
)
from wave_solver.sources import eval_speed_at_points


def _graded_size_speed(
    c_func: Callable[[np.ndarray], np.ndarray] | float,
    h_scale: float,
    h_gamma: float | None,
    dist_to_gamma: Callable[[np.ndarray], np.ndarray],
    transition_width: float = 0.35,
) -> Callable[[np.ndarray], np.ndarray] | float:
    """Return an effective speed field for Gmsh sizing that grades from ``h_gamma`` on ``Gamma`` to ``h_scale * c``."""
    if h_gamma is None:
        return c_func
    if h_gamma <= 0.0:
        raise ValueError(f"h_gamma must be positive, got {h_gamma}.")
    width = max(float(transition_width), 1e-6)

    def _sized(pts: np.ndarray) -> np.ndarray:
        c_vals = eval_speed_at_points(c_func, pts)
        h_bulk = float(h_scale) * c_vals
        d = np.asarray(dist_to_gamma(pts), dtype=np.float64)
        s = np.clip(d / width, 0.0, 1.0)
        blend = 0.5 * (1.0 - np.cos(math.pi * s))
        h_target = float(h_gamma) + (h_bulk - float(h_gamma)) * blend
        return np.minimum(h_target, h_bulk) / float(h_scale)

    return _sized


def create_adapted_quarter_annulus_2d(
    r_inner: float = 0.5,
    r_outer: float = 1.0,
    center: tuple[float, float] = (0.0, 0.0),
    c_func: Callable[[np.ndarray], np.ndarray] | float = 1.0,
    h_scale: float = 0.08,
    h_min: float = 1e-3,
    h_max: float = 1.0,
    comm: MPI.Comm = MPI.COMM_WORLD,
    mesh_order: int = 2,
    high_order_optimize: int = 2,
    boundary_refinement: BoundaryRefinementSpec | None = None,
) -> MeshBundle:
    """Create a 2D adapted quarter-annulus ``{(x, y) : r_inner <= r <= r_outer, x >= cx, y >= cy}``.

    Boundary facet tags:
        1: outer curved arc (r = r_outer)
        2: inner curved arc (r = r_inner)
        3: bottom radial edge (y = cy, theta = 0)
        4: left radial edge (x = cx, theta = pi/2)
    """
    if r_inner <= 0.0 or r_outer <= r_inner:
        raise ValueError(
            f"Require 0 < r_inner < r_outer, got r_inner={r_inner}, r_outer={r_outer}."
        )

    cx, cy = float(center[0]), float(center[1])

    def _geom(gmsh: Any) -> None:
        occ = gmsh.model.occ
        p_center = occ.addPoint(cx, cy, 0.0)
        p_in_0 = occ.addPoint(cx + r_inner, cy, 0.0)
        p_out_0 = occ.addPoint(cx + r_outer, cy, 0.0)
        p_out_90 = occ.addPoint(cx, cy + r_outer, 0.0)
        p_in_90 = occ.addPoint(cx, cy + r_inner, 0.0)

        l_bottom = occ.addLine(p_in_0, p_out_0)
        arc_outer = occ.addCircleArc(p_out_0, p_center, p_out_90)
        l_left = occ.addLine(p_out_90, p_in_90)
        arc_inner = occ.addCircleArc(p_in_90, p_center, p_in_0)

        loop = occ.addCurveLoop([l_bottom, arc_outer, l_left, arc_inner])
        surf = occ.addPlaneSurface([loop])
        occ.synchronize()

        gmsh.model.addPhysicalGroup(2, [surf], tag=1, name="domain")

        tol = 1e-6 * r_outer
        boundaries = gmsh.model.getBoundary([(2, surf)], oriented=False)
        for dim, tag in boundaries:
            mx, my, _ = occ.getCenterOfMass(dim, tag)
            dx, dy = mx - cx, my - cy
            if abs(dy) < tol and dx > 0.0:
                gmsh.model.addPhysicalGroup(1, [tag], tag=3, name="bottom_radial")
            elif abs(dx) < tol and dy > 0.0:
                gmsh.model.addPhysicalGroup(1, [tag], tag=4, name="left_radial")
            else:
                # For a quarter-circle arc of radius R, center of mass has radius (2*sqrt(2)/pi) * R
                r_com = math.hypot(dx, dy)
                r_com_outer = (2.0 * math.sqrt(2.0) / math.pi) * r_outer
                r_com_inner = (2.0 * math.sqrt(2.0) / math.pi) * r_inner
                if abs(r_com - r_com_outer) < abs(r_com - r_com_inner):
                    gmsh.model.addPhysicalGroup(1, [tag], tag=1, name="outer_arc")
                else:
                    gmsh.model.addPhysicalGroup(1, [tag], tag=2, name="inner_arc")

    return create_adapted_gmsh_mesh(
        geometry_fn=_geom,
        c_func=c_func,
        gdim=2,
        h_scale=h_scale,
        h_min=h_min,
        h_max=h_max,
        comm=comm,
        model_name="adapted_quarter_annulus_2d",
        mesh_order=mesh_order,
        high_order_optimize=high_order_optimize,
        boundary_refinement=boundary_refinement,
    )


def create_adapted_disk_with_arc_2d(
    center: tuple[float, float] = (0.0, 0.0),
    radius: float = 1.0,
    arc_angles: tuple[float, float] = (0.0, 0.5 * math.pi),
    c_func: Callable[[np.ndarray], np.ndarray] | float = 1.0,
    h_scale: float = 0.12,
    h_min: float = 1e-3,
    h_max: float = 1.0,
    comm: MPI.Comm = MPI.COMM_WORLD,
    mesh_order: int = 2,
    high_order_optimize: int = 2,
    h_gamma: float | None = None,
    transition_width: float = 0.35,
    include_midpoint_vertex: bool = False,
    boundary_refinement: BoundaryRefinementSpec | None = None,
) -> MeshBundle:
    """Create a curved 2D disk with a tagged active circular arc ``Gamma`` on its boundary.

    Boundary facet tags:
        1: active circular arc ``theta in [theta_0, theta_1]`` (exact vertices at both endpoints)
        2: remaining inactive boundary ``dOmega \\ Gamma``
    """
    theta0, theta1 = float(arc_angles[0]), float(arc_angles[1])
    span = theta1 - theta0
    if not (0.0 < span < 2.0 * math.pi - 1e-9):
        raise ValueError(f"arc_angles must span strictly between 0 and 2*pi, got {arc_angles}.")
    if radius <= 0.0:
        raise ValueError(f"radius must be positive, got {radius}.")

    cx, cy = float(center[0]), float(center[1])
    r = float(radius)

    def _geom(gmsh: Any) -> None:
        occ = gmsh.model.occ
        p_c = occ.addPoint(cx, cy, 0.0)

        # Split both active and inactive arcs into sub-arcs strictly < pi for OCC addCircleArc.
        # When include_midpoint_vertex=True, use an even split count so the arc midpoint is an exact vertex.
        n_act = max(1, int(math.ceil(span / (0.6 * math.pi))))
        if include_midpoint_vertex and n_act % 2 == 1:
            n_act += 1
        n_inact = max(2, int(math.ceil((2.0 * math.pi - span) / (0.6 * math.pi))))

        act_angles = [theta0 + span * k / n_act for k in range(n_act + 1)]
        inact_angles = [theta1 + (2.0 * math.pi - span) * k / n_inact for k in range(1, n_inact)]

        p_act = [occ.addPoint(cx + r * math.cos(a), cy + r * math.sin(a), 0.0) for a in act_angles]
        p_inact_mid = [
            occ.addPoint(cx + r * math.cos(a), cy + r * math.sin(a), 0.0) for a in inact_angles
        ]

        act_curves = [occ.addCircleArc(p_act[k], p_c, p_act[k + 1]) for k in range(n_act)]
        inact_pts = [p_act[-1], *p_inact_mid, p_act[0]]
        inact_curves = [occ.addCircleArc(inact_pts[k], p_c, inact_pts[k + 1]) for k in range(len(inact_pts) - 1)]

        loop = occ.addCurveLoop(act_curves + inact_curves)
        surf = occ.addPlaneSurface([loop])
        occ.synchronize()

        gmsh.model.addPhysicalGroup(2, [surf], tag=1, name="domain")
        gmsh.model.addPhysicalGroup(1, act_curves, tag=1, name="active_arc")
        gmsh.model.addPhysicalGroup(1, inact_curves, tag=2, name="inactive_boundary")

    e0 = np.array([cx + r * math.cos(theta0), cy + r * math.sin(theta0)], dtype=np.float64)
    e1 = np.array([cx + r * math.cos(theta1), cy + r * math.sin(theta1)], dtype=np.float64)

    def _dist_arc(pts: np.ndarray) -> np.ndarray:
        dx = pts[0] - cx
        dy = pts[1] - cy
        rho = np.hypot(dx, dy)
        ang = np.arctan2(dy, dx)
        # Shift angle relative to theta0 modulo 2*pi
        rel = np.mod(ang - theta0, 2.0 * math.pi)
        on_sector = rel <= span
        d_rad = np.abs(r - rho)
        d_e0 = np.hypot(pts[0] - e0[0], pts[1] - e0[1])
        d_e1 = np.hypot(pts[0] - e1[0], pts[1] - e1[1])
        return np.where(on_sector, d_rad, np.minimum(d_e0, d_e1))

    size_c = _graded_size_speed(c_func, h_scale, h_gamma, _dist_arc, transition_width=transition_width)

    return create_adapted_gmsh_mesh(
        geometry_fn=_geom,
        c_func=size_c,
        gdim=2,
        h_scale=h_scale,
        h_min=h_min,
        h_max=h_max,
        comm=comm,
        model_name="adapted_disk_with_arc_2d",
        mesh_order=mesh_order,
        high_order_optimize=high_order_optimize,
        boundary_refinement=boundary_refinement,
    )


def create_adapted_rectangle_with_active_top_2d(
    x_bounds: tuple[float, float] = (-3.0, 3.0),
    y_bounds: tuple[float, float] = (-1.5, 0.0),
    gamma_x: tuple[float, float] = (-1.5, 1.5),
    c_func: Callable[[np.ndarray], np.ndarray] | float = 1.0,
    h_scale: float = 0.10,
    h_min: float = 1e-3,
    h_max: float = 1.0,
    comm: MPI.Comm = MPI.COMM_WORLD,
    mesh_order: int = 1,
    high_order_optimize: int = 2,
    h_gamma: float | None = None,
    transition_width: float = 0.35,
    receiver_x: tuple[float, float] | None = None,
    boundary_refinement: BoundaryRefinementSpec | None = None,
) -> MeshBundle:
    """Create a 2D adapted rectangle with an exact tagged active segment ``Gamma`` on its top edge.

    Default geometry matches Test 1 in ``plans/bcm/bdf_curves.md``:
        Omega = [-3.0, 3.0] x [-1.5, 0.0],   Gamma = [-1.5, 1.5] x {0.0}.

    Boundary facet tags:
        1: active top segment ``[gamma_x[0], gamma_x[1]] x {y_bounds[1]}``
        2: remaining inactive boundary ``dOmega \\ R`` (or ``dOmega \\ Gamma`` if ``receiver_x is None``)
        3: optional extended receiver aperture ``R \\ Gamma`` on the top edge when ``receiver_x`` is given
    """
    x0, x1 = float(x_bounds[0]), float(x_bounds[1])
    y0, y1 = float(y_bounds[0]), float(y_bounds[1])
    gx0, gx1 = float(gamma_x[0]), float(gamma_x[1])
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"Invalid rectangle bounds: x={x_bounds}, y={y_bounds}.")
    if not (x0 - 1e-12 <= gx0 < gx1 <= x1 + 1e-12):
        raise ValueError(f"gamma_x={gamma_x} must satisfy x0 <= gx0 < gx1 <= x1 for x_bounds={x_bounds}.")
    if receiver_x is not None:
        rx0, rx1 = float(receiver_x[0]), float(receiver_x[1])
        if not (x0 - 1e-12 <= rx0 <= gx0 + 1e-12 and gx1 - 1e-12 <= rx1 <= x1 + 1e-12):
            raise ValueError(
                f"receiver_x={receiver_x} must satisfy x0 <= rx0 <= gx0 < gx1 <= rx1 <= x1 "
                f"(x_bounds={x_bounds}, gamma_x={gamma_x})."
            )
    else:
        rx0, rx1 = gx0, gx1

    tol = 1e-10 * max(x1 - x0, y1 - y0, 1.0)

    def _geom(gmsh: Any) -> None:
        occ = gmsh.model.occ
        p_bl = occ.addPoint(x0, y0, 0.0)
        p_br = occ.addPoint(x1, y0, 0.0)
        p_tr = occ.addPoint(x1, y1, 0.0)
        p_tl = occ.addPoint(x0, y1, 0.0)

        l_bottom = occ.addLine(p_bl, p_br)
        l_right = occ.addLine(p_br, p_tr)

        # Build top edge right-to-left from p_tr to p_tl with exact vertices at rx1, gx1, gx0, rx0
        raw_xs = sorted([x0, rx0, gx0, gx1, rx1, x1])
        uniq_xs = [raw_xs[0]]
        for xv in raw_xs[1:]:
            if xv - uniq_xs[-1] > tol:
                uniq_xs.append(xv)
        uniq_xs[0] = x0
        if abs(uniq_xs[-1] - x1) > tol:
            uniq_xs.append(x1)
        else:
            uniq_xs[-1] = x1

        pts_rtl: list[int] = [p_tr]
        for xv in reversed(uniq_xs[1:-1]):
            pts_rtl.append(occ.addPoint(xv, y1, 0.0))
        pts_rtl.append(p_tl)
        xs_rtl = list(reversed(uniq_xs))

        top_ordered: list[int] = []
        top_active: list[int] = []
        top_extended: list[int] = []
        top_inactive: list[int] = []
        for idx_s in range(len(pts_rtl) - 1):
            line_id = occ.addLine(pts_rtl[idx_s], pts_rtl[idx_s + 1])
            top_ordered.append(line_id)
            x_mid = 0.5 * (xs_rtl[idx_s] + xs_rtl[idx_s + 1])
            if gx0 - tol <= x_mid <= gx1 + tol:
                top_active.append(line_id)
            elif receiver_x is not None and rx0 - tol <= x_mid <= rx1 + tol:
                top_extended.append(line_id)
            else:
                top_inactive.append(line_id)

        l_left = occ.addLine(p_tl, p_bl)

        loop = occ.addCurveLoop([l_bottom, l_right, *top_ordered, l_left])
        surf = occ.addPlaneSurface([loop])
        occ.synchronize()

        gmsh.model.addPhysicalGroup(2, [surf], tag=1, name="domain")
        gmsh.model.addPhysicalGroup(1, top_active, tag=1, name="active_top")
        inactive_curves = [l_bottom, l_right, l_left, *top_inactive]
        gmsh.model.addPhysicalGroup(1, inactive_curves, tag=2, name="inactive_boundary")
        if top_extended:
            gmsh.model.addPhysicalGroup(1, top_extended, tag=3, name="extended_receiver_top")

    def _dist_seg(pts: np.ndarray) -> np.ndarray:
        dx = np.maximum(0.0, np.maximum(gx0 - pts[0], pts[0] - gx1))
        dy = pts[1] - y1
        return np.hypot(dx, dy)

    size_c = _graded_size_speed(c_func, h_scale, h_gamma, _dist_seg, transition_width=transition_width)

    return create_adapted_gmsh_mesh(
        geometry_fn=_geom,
        c_func=size_c,
        gdim=2,
        h_scale=h_scale,
        h_min=h_min,
        h_max=h_max,
        comm=comm,
        model_name="adapted_rectangle_active_top_2d",
        mesh_order=mesh_order,
        high_order_optimize=high_order_optimize,
        boundary_refinement=boundary_refinement,
    )


@dataclass(frozen=True)
class GaussianLensSpeed:
    """Picklable multi-lens wave speed ``c(x) = c0 + sum_k amp_k * exp(-|x - center_k|^2 / (2 * sigma_k^2))``.

    Each entry of ``lenses`` is ``(cx, cy, sigma, amplitude)``.
    """

    c0: float = 1.0
    lenses: tuple[tuple[float, float, float, float], ...] = ()

    def __call__(self, x: np.ndarray) -> np.ndarray:
        pts = np.asarray(x, dtype=np.float64)
        vals = np.full(pts.shape[1], float(self.c0), dtype=np.float64)
        for cx, cy, sigma, amp in self.lenses:
            r2 = (pts[0] - float(cx)) ** 2 + (pts[1] - float(cy)) ** 2
            vals += float(amp) * np.exp(-r2 / (2.0 * float(sigma) ** 2))
        return vals

    def c_and_grad(self, pt: np.ndarray) -> tuple[float, np.ndarray]:
        """Return ``(c(pt), grad_c(pt))`` for a 2D point ``pt`` of shape ``(2,)`` or ``(3,)``."""
        x0, x1 = float(pt[0]), float(pt[1])
        val = float(self.c0)
        gx, gy = 0.0, 0.0
        for cx, cy, sigma, amp in self.lenses:
            dx = x0 - float(cx)
            dy = x1 - float(cy)
            inv_s2 = 1.0 / (float(sigma) ** 2)
            bump = float(amp) * math.exp(-0.5 * (dx * dx + dy * dy) * inv_s2)
            val += bump
            gx -= bump * dx * inv_s2
            gy -= bump * dy * inv_s2
        return float(val), np.array([gx, gy], dtype=np.float64)


@dataclass(frozen=True)
class AffineGaussianSpeed:
    """Picklable heterogeneous speed ``c(x) = c0 + a . x + sum_k amp_k * exp(-|x - c_k|^2 / (2 * sigma_k^2))``.

    Implements both FEniCSx ``(3, M) -> (M,)`` evaluation and exact ``c_and_grad(pt)`` for
    Hamiltonian geodesic tracing. Each entry of ``lenses`` is ``(cx, cy, sigma, amplitude)``.
    """

    c0: float = 1.0
    grad: tuple[float, float] = (0.0, 0.0)
    lenses: tuple[tuple[float, float, float, float], ...] = ()

    def __call__(self, x: np.ndarray) -> np.ndarray:
        pts = np.asarray(x, dtype=np.float64)
        ax, ay = float(self.grad[0]), float(self.grad[1])
        vals = float(self.c0) + ax * pts[0] + ay * pts[1]
        for cx, cy, sigma, amp in self.lenses:
            r2 = (pts[0] - float(cx)) ** 2 + (pts[1] - float(cy)) ** 2
            vals = vals + float(amp) * np.exp(-r2 / (2.0 * float(sigma) ** 2))
        return np.asarray(vals, dtype=np.float64)

    def c_and_grad(self, pt: np.ndarray) -> tuple[float, np.ndarray]:
        """Return ``(c(pt), grad_c(pt))`` for a 2D point ``pt`` of shape ``(2,)`` or ``(3,)``."""
        x0, x1 = float(pt[0]), float(pt[1])
        ax, ay = float(self.grad[0]), float(self.grad[1])
        val = float(self.c0) + ax * x0 + ay * x1
        gx, gy = ax, ay
        for cx, cy, sigma, amp in self.lenses:
            dx = x0 - float(cx)
            dy = x1 - float(cy)
            inv_s2 = 1.0 / (float(sigma) ** 2)
            bump = float(amp) * math.exp(-0.5 * (dx * dx + dy * dy) * inv_s2)
            val += bump
            gx -= bump * dx * inv_s2
            gy -= bump * dy * inv_s2
        return float(val), np.array([gx, gy], dtype=np.float64)


def make_test3_speed() -> AffineGaussianSpeed:
    """Return the Test 3 heterogeneous wave speed from ``plans/bcm/bdf_curves.md``.

    ``c(x1, x2) = 1.0 + 0.25 * x1 + 0.35 * exp(-((x1 - 0.2)^2 + (x2 - 0.25)^2) / 0.09)``.
    """
    return AffineGaussianSpeed(
        c0=1.0,
        grad=(0.25, 0.0),
        lenses=((0.2, 0.25, math.sqrt(0.045), 0.35),),
    )


def make_two_lens_speed() -> GaussianLensSpeed:
    """Return the standard two-lens heterogeneous unit-disk wave speed.

    Wide high-velocity lens ``c_max ~ 1.75`` at ``(-0.25, 0.35)`` plus narrow low-velocity
    lens ``c_min ~ 0.50`` at ``(0.30, -0.25)``.
    """
    return GaussianLensSpeed(
        c0=1.0,
        lenses=(
            (-0.25, 0.35, 0.24, +0.75),
            (0.30, -0.25, 0.16, -0.50),
        ),
    )


def make_halfspace_paper_speed() -> AffineGaussianSpeed:
    """Return the Eq. (26) half-space wave speed from de Hoop, Kepley, & Oksanen (2018).

    For ``x_2 <= 0`` (depth ``z = -x_2 >= 0``):
        ``c(x_1, x_2) = 1 + 0.5 * (-x_2) - 0.5 * exp(-4 * (x_1^2 + (-x_2 - 0.375)^2))``.
    """
    return AffineGaussianSpeed(
        c0=1.0,
        grad=(0.0, -0.5),
        lenses=((0.0, -0.375, 1.0 / math.sqrt(8.0), -0.5),),
    )


@dataclass(frozen=True)
class GaussianLensSpeed3D:
    """Picklable 3D multi-lens wave speed ``c(x) = c0 + sum_k amp_k * exp(-|x - center_k|^2 / (2 * sigma_k^2))``.

    Each entry of ``lenses`` is ``(cx, cy, cz, sigma, amplitude)``.
    """

    c0: float = 1.0
    lenses: tuple[tuple[float, float, float, float, float], ...] = ()

    def __call__(self, x: np.ndarray) -> np.ndarray:
        pts = np.asarray(x, dtype=np.float64)
        vals = np.full(pts.shape[1], float(self.c0), dtype=np.float64)
        for cx, cy, cz, sigma, amp in self.lenses:
            r2 = (
                (pts[0] - float(cx)) ** 2
                + (pts[1] - float(cy)) ** 2
                + (pts[2] - float(cz)) ** 2
            )
            vals += float(amp) * np.exp(-r2 / (2.0 * float(sigma) ** 2))
        return vals

    def c_and_grad(self, pt: np.ndarray) -> tuple[float, np.ndarray]:
        """Return ``(c(pt), grad_c(pt))`` for a 3D point ``pt`` of shape ``(3,)``."""
        x0, x1, x2 = float(pt[0]), float(pt[1]), float(pt[2])
        val = float(self.c0)
        gx, gy, gz = 0.0, 0.0, 0.0
        for cx, cy, cz, sigma, amp in self.lenses:
            dx = x0 - float(cx)
            dy = x1 - float(cy)
            dz = x2 - float(cz)
            inv_s2 = 1.0 / (float(sigma) ** 2)
            bump = float(amp) * math.exp(-0.5 * (dx * dx + dy * dy + dz * dz) * inv_s2)
            val += bump
            gx -= bump * dx * inv_s2
            gy -= bump * dy * inv_s2
            gz -= bump * dz * inv_s2
        return float(val), np.array([gx, gy, gz], dtype=np.float64)


@dataclass(frozen=True)
class AffineGaussianSpeed3D:
    """Picklable 3D heterogeneous speed ``c(x) = c0 + a . x + sum_k amp_k * exp(-|x - c_k|^2 / (2 * sigma_k^2))``.

    Each entry of ``lenses`` is ``(cx, cy, cz, sigma, amplitude)``.
    """

    c0: float = 1.0
    grad: tuple[float, float, float] = (0.0, 0.0, 0.0)
    lenses: tuple[tuple[float, float, float, float, float], ...] = ()

    def __call__(self, x: np.ndarray) -> np.ndarray:
        pts = np.asarray(x, dtype=np.float64)
        ax, ay, az = float(self.grad[0]), float(self.grad[1]), float(self.grad[2])
        vals = float(self.c0) + ax * pts[0] + ay * pts[1] + az * pts[2]
        for cx, cy, cz, sigma, amp in self.lenses:
            r2 = (
                (pts[0] - float(cx)) ** 2
                + (pts[1] - float(cy)) ** 2
                + (pts[2] - float(cz)) ** 2
            )
            vals = vals + float(amp) * np.exp(-r2 / (2.0 * float(sigma) ** 2))
        return np.asarray(vals, dtype=np.float64)

    def c_and_grad(self, pt: np.ndarray) -> tuple[float, np.ndarray]:
        """Return ``(c(pt), grad_c(pt))`` for a 3D point ``pt`` of shape ``(3,)``."""
        x0, x1, x2 = float(pt[0]), float(pt[1]), float(pt[2])
        ax, ay, az = float(self.grad[0]), float(self.grad[1]), float(self.grad[2])
        val = float(self.c0) + ax * x0 + ay * x1 + az * x2
        gx, gy, gz = ax, ay, az
        for cx, cy, cz, sigma, amp in self.lenses:
            dx = x0 - float(cx)
            dy = x1 - float(cy)
            dz = x2 - float(cz)
            inv_s2 = 1.0 / (float(sigma) ** 2)
            bump = float(amp) * math.exp(-0.5 * (dx * dx + dy * dy + dz * dz) * inv_s2)
            val += bump
            gx -= bump * dx * inv_s2
            gy -= bump * dy * inv_s2
            gz -= bump * dz * inv_s2
        return float(val), np.array([gx, gy, gz], dtype=np.float64)


def make_halfspace_paper_speed_3d() -> AffineGaussianSpeed3D:
    """Return the 3D analog of Eq. (26) half-space wave speed from de Hoop, Kepley, & Oksanen (2018).

    For ``x_3 <= 0`` (depth ``d = -x_3 >= 0``):
        ``c(x_1, x_2, x_3) = 1 + 0.5 * (-x_3) - 0.5 * exp(-4 * (x_1^2 + x_2^2 + (-x_3 - 0.375)^2))``.
    """
    return AffineGaussianSpeed3D(
        c0=1.0,
        grad=(0.0, 0.0, -0.5),
        lenses=((0.0, 0.0, -0.375, 1.0 / math.sqrt(8.0), -0.5),),
    )
