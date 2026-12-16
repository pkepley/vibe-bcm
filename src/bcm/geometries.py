"""Curved validation geometries for Boundary Control experiments."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable

from mpi4py import MPI
import numpy as np

from wave_solver.meshing import MeshBundle, create_adapted_gmsh_mesh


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

        # Split both active and inactive arcs into sub-arcs strictly < pi for OCC addCircleArc
        n_act = max(1, int(math.ceil(span / (0.6 * math.pi))))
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

    return create_adapted_gmsh_mesh(
        geometry_fn=_geom,
        c_func=c_func,
        gdim=2,
        h_scale=h_scale,
        h_min=h_min,
        h_max=h_max,
        comm=comm,
        model_name="adapted_disk_with_arc_2d",
        mesh_order=mesh_order,
        high_order_optimize=high_order_optimize,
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
