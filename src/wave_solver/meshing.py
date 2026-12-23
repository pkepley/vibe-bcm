"""Dimension-agnostic mesh generation, variable-c adaptive meshing, and CFL diagnostics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any, Callable

import basix.ufl
from dolfinx import fem, mesh as dmesh
from mpi4py import MPI
import numpy as np
from petsc4py import PETSc
import ufl

from wave_solver.sources import SpatialSourceLike, eval_speed_at_points

try:
    from dolfinx.io import gmsh as _dolfinx_gmsh
except ImportError:  # pragma: no cover - DOLFINx 0.9 fallback
    from dolfinx.io import gmshio as _dolfinx_gmsh


def _unpack_gmsh_mesh(result: Any) -> tuple[dmesh.Mesh, dmesh.MeshTags | None, dmesh.MeshTags | None]:
    """Unpack ``model_to_mesh`` output across DOLFINx 0.9 (tuple) and 0.10+ (MeshData)."""
    if hasattr(result, "mesh"):
        return result.mesh, result.cell_tags, result.facet_tags
    return result[0], result[1], result[2]


@dataclass
class MeshBundle:
    """Mesh along with optional cell and boundary facet tags."""

    mesh: dmesh.Mesh
    cell_tags: dmesh.MeshTags | None = None
    facet_tags: dmesh.MeshTags | None = None


@dataclass(frozen=True)
class BoundaryRefinementSpec:
    """Geometry-agnostic Gmsh supersampling near receiver/source coordinates.

    Refines the mesh to local edge length ``h_target`` near ``points`` and grades smoothly
    (cosine ramp over ``transition_width``) back to the bulk adaptive size ``h_scale * c(x)``.
    Eliminates source-receiver Moire aliasing when independent control panels or discrete
    receivers on ``Gamma`` (or extended aperture ``R``) are finer than the bulk FEM mesh.
    """

    points: np.ndarray
    h_target: float
    transition_width: float = 0.25

    def __post_init__(self) -> None:
        pts = np.asarray(self.points, dtype=np.float64)
        if pts.ndim == 1:
            pts = pts.reshape(1, -1)
        if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] not in (2, 3):
            raise ValueError(
                f"BoundaryRefinementSpec.points must have shape (N, 2) or (N, 3) with N >= 1, got {pts.shape}."
            )
        if pts.shape[1] == 2:
            pts = np.column_stack([pts, np.zeros(pts.shape[0], dtype=np.float64)])
        else:
            pts = np.ascontiguousarray(pts, dtype=np.float64)
        object.__setattr__(self, "points", pts)
        if float(self.h_target) <= 0.0:
            raise ValueError(f"h_target must be > 0, got {self.h_target}")
        if float(self.transition_width) <= 0.0:
            raise ValueError(f"transition_width must be > 0, got {self.transition_width}")

    @classmethod
    def from_panel_width(
        cls,
        points: np.ndarray,
        h_panel: float,
        *,
        elements_per_panel: float = 2.5,
        transition_width: float | None = None,
    ) -> BoundaryRefinementSpec:
        """Construct supersampling spec targeting ``elements_per_panel`` FEM edges per control panel."""
        epp = float(elements_per_panel)
        if epp <= 0.0:
            raise ValueError(f"elements_per_panel must be > 0, got {elements_per_panel}")
        hp = float(h_panel)
        if hp <= 0.0:
            raise ValueError(f"h_panel must be > 0, got {h_panel}")
        h_tgt = hp / epp
        tw = max(3.0 * hp, 0.20) if transition_width is None else float(transition_width)
        return cls(points=points, h_target=h_tgt, transition_width=tw)


@dataclass
class CFLDiagnostics:
    """Local cell-wise mesh size, wave speed, and CFL statistics."""

    cell_sizes: np.ndarray
    cell_speeds: np.ndarray
    local_cfl: np.ndarray
    dt: float
    degree: int = 1

    @property
    def cfl_min(self) -> float:
        return float(np.min(self.local_cfl))

    @property
    def cfl_max(self) -> float:
        return float(np.max(self.local_cfl))

    @property
    def cfl_mean(self) -> float:
        return float(np.mean(self.local_cfl))

    @property
    def uniformity_ratio(self) -> float:
        return float(self.cfl_max / max(self.cfl_min, 1e-15))

    @property
    def min_transit_time(self) -> float:
        return float(np.min(self.cell_sizes / self.cell_speeds))

    @property
    def p_scaled_local_cfl(self) -> np.ndarray:
        return self.local_cfl * (self.degree**2)

    @property
    def p_scaled_cfl_max(self) -> float:
        return float(self.cfl_max * self.degree**2)


def create_uniform_mesh(
    dim: int,
    n: int | tuple[int, ...],
    bounds: tuple[tuple[float, ...], tuple[float, ...]] | None = None,
    comm: MPI.Comm = MPI.COMM_WORLD,
    cell_type: str = "simplex",
) -> dmesh.Mesh:
    """Create a uniform simplicial or tensor-product (quad/hex) mesh in 1D, 2D, or 3D."""
    ct_norm = str(cell_type).strip().lower()
    is_tp = ct_norm in {"quad", "quadrilateral", "hex", "hexahedron", "tensor_product"}
    if not is_tp and ct_norm not in {"simplex", "interval", "triangle", "tetrahedron"}:
        raise ValueError(
            f"Unsupported cell_type {cell_type!r}; expected 'simplex', 'quad', or 'hex'."
        )

    if dim == 1:
        nx = n if isinstance(n, int) else n[0]
        if bounds is None:
            return dmesh.create_unit_interval(comm, nx)
        a, b = float(bounds[0][0]), float(bounds[1][0])
        return dmesh.create_interval(comm, nx, [a, b])
    if dim == 2:
        nx, ny = (n, n) if isinstance(n, int) else (n[0], n[1])
        ct2 = dmesh.CellType.quadrilateral if is_tp else dmesh.CellType.triangle
        if bounds is None:
            return dmesh.create_unit_square(comm, nx, ny, cell_type=ct2)
        return dmesh.create_rectangle(
            comm,
            [np.array(bounds[0], dtype=np.float64), np.array(bounds[1], dtype=np.float64)],
            [nx, ny],
            cell_type=ct2,
        )
    if dim == 3:
        nx, ny, nz = (n, n, n) if isinstance(n, int) else (n[0], n[1], n[2])
        ct3 = dmesh.CellType.hexahedron if is_tp else dmesh.CellType.tetrahedron
        if bounds is None:
            return dmesh.create_unit_cube(comm, nx, ny, nz, cell_type=ct3)
        return dmesh.create_box(
            comm,
            [np.array(bounds[0], dtype=np.float64), np.array(bounds[1], dtype=np.float64)],
            [nx, ny, nz],
            cell_type=ct3,
        )
    raise ValueError(f"dim must be 1, 2, or 3, got {dim}")


def create_adapted_mesh_1d(
    a: float,
    b: float,
    c_func: Callable[[np.ndarray], np.ndarray] | float,
    h_scale: float,
    h_min: float = 1e-4,
    h_max: float = 1.0,
    comm: MPI.Comm = MPI.COMM_WORLD,
) -> dmesh.Mesh:
    """Create a 1D interval mesh adapted so local element size ``h(x) ~ clip(h_scale * c(x))``."""
    n_quad = 4096
    xs = np.linspace(a, b, n_quad)
    pts = np.zeros((3, n_quad), dtype=np.float64)
    pts[0, :] = xs
    c_vals = eval_speed_at_points(c_func, pts)
    if np.any(c_vals <= 0.0):
        raise ValueError("Wave speed c(x) must be strictly positive everywhere.")
    target_h = np.clip(h_scale * c_vals, h_min, h_max)
    density = 1.0 / target_h
    cum = np.zeros(n_quad, dtype=np.float64)
    cum[1:] = np.cumsum(0.5 * (density[:-1] + density[1:]) * np.diff(xs))
    total = float(cum[-1])
    n_cells = max(4, int(round(total)))
    targets = np.linspace(0.0, total, n_cells + 1)
    node_x = np.interp(targets, cum, xs)
    node_x[0] = a
    node_x[-1] = b

    coords = node_x.reshape(-1, 1)
    cells = np.column_stack([np.arange(n_cells, dtype=np.int64), np.arange(1, n_cells + 1, dtype=np.int64)])
    coord_el = basix.ufl.element("Lagrange", "interval", 1, shape=(1,))
    domain = ufl.Mesh(coord_el)
    try:
        return dmesh.create_mesh(comm, cells, domain, coords)
    except TypeError:  # pragma: no cover - DOLFINx <=0.9 fallback
        return dmesh.create_mesh(comm, cells, coords, domain)


def create_adapted_gmsh_mesh(
    geometry_fn: Callable[[Any], None],
    c_func: Callable[[np.ndarray], np.ndarray] | float,
    gdim: int,
    h_scale: float,
    h_min: float = 1e-3,
    h_max: float = 1.0,
    comm: MPI.Comm = MPI.COMM_WORLD,
    model_name: str = "adapted_wave_domain",
    mesh_order: int = 1,
    high_order_optimize: int = 2,
    boundary_refinement: BoundaryRefinementSpec | None = None,
) -> MeshBundle:
    """Generate a 2D/3D simplicial mesh in Gmsh with local size ``h(x) = clip(h_scale * c(x))``.

    ``geometry_fn(gmsh)`` should construct the OCC geometry, synchronize it, and assign
    physical groups of dimension ``gdim`` (domain) and ``gdim - 1`` (boundary).
    Set ``mesh_order > 1`` to generate isoparametric curved higher-order meshes.
    Pass ``boundary_refinement`` (a ``BoundaryRefinementSpec``) to smoothly supersample the mesh
    near receiver/source coordinates independently of the geometry.
    """
    import gmsh

    if gdim not in (2, 3):
        raise ValueError(f"Gmsh adaptive meshing supports gdim=2 or 3, got {gdim}")
    if mesh_order < 1:
        raise ValueError(f"mesh_order must be >= 1, got {mesh_order}")

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(model_name)

        if comm.rank == 0:
            geometry_fn(gmsh)

            # Strictly respect size callback rather than point/boundary defaults
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
            eff_h_min = (
                min(float(h_min), float(boundary_refinement.h_target))
                if boundary_refinement is not None
                else float(h_min)
            )
            gmsh.option.setNumber("Mesh.MeshSizeMin", eff_h_min)
            gmsh.option.setNumber("Mesh.MeshSizeMax", float(h_max))

            ref_tree = None
            ref_h_tgt = 0.0
            ref_width = 1.0
            if boundary_refinement is not None:
                from scipy.spatial import cKDTree

                ref_tree = cKDTree(boundary_refinement.points)
                ref_h_tgt = float(boundary_refinement.h_target)
                ref_width = float(boundary_refinement.transition_width)

            pt_buf = np.zeros((3, 1), dtype=np.float64)

            def _size_callback(
                dim: int, tag: int, x: float, y: float, z: float, lc: float
            ) -> float:
                pt_buf[0, 0] = x
                pt_buf[1, 0] = y
                pt_buf[2, 0] = z
                c_val = float(eval_speed_at_points(c_func, pt_buf)[0])
                if c_val <= 0.0:
                    raise ValueError(f"Non-positive wave speed {c_val} at ({x}, {y}, {z})")
                h_val = float(np.clip(h_scale * c_val, h_min, h_max))
                if ref_tree is not None:
                    d_ref = float(ref_tree.query((x, y, z), k=1)[0])
                    if d_ref < ref_width:
                        s = d_ref / ref_width
                        blend = 0.5 * (1.0 - math.cos(math.pi * s))
                        h_bdy = ref_h_tgt + (h_val - ref_h_tgt) * blend
                        if h_bdy < h_val:
                            h_val = h_bdy
                return float(max(eff_h_min, min(h_val, float(h_max))))

            gmsh.model.mesh.setSizeCallback(_size_callback)
            gmsh.model.mesh.generate(gdim)
            if mesh_order > 1:
                gmsh.model.mesh.setOrder(int(mesh_order))
                if high_order_optimize > 0:
                    gmsh.option.setNumber("Mesh.HighOrderOptimize", int(high_order_optimize))
                    gmsh.model.mesh.optimize("HighOrder")

        res = _dolfinx_gmsh.model_to_mesh(gmsh.model, comm, rank=0, gdim=gdim)
        domain, cell_tags, facet_tags = _unpack_gmsh_mesh(res)
        if gdim == 2 and mesh_order == 3 and high_order_optimize > 0:
            # Place each 2D cubic triangle's interior bubble node via Gordon-Hall
            # transfinite blending (x_9 = 1/4 * sum(edge nodes) - 1/6 * sum(vertices))
            # so |D^3 F_K| = O(h^3) on curved boundary elements (Lenoir/Bernardi condition),
            # restoring full O(h^4) L2 / O(h^3) H1 convergence for P3 elements.
            geom_dofs = _geometry_dofmap(domain)
            if geom_dofs.shape[1] == 10:
                x_geom = domain.geometry.x
                v_sum = x_geom[geom_dofs[:, :3]].sum(axis=1)
                e_sum = x_geom[geom_dofs[:, 3:9]].sum(axis=1)
                x_geom[geom_dofs[:, 9]] = 0.25 * e_sum - (1.0 / 6.0) * v_sum
        return MeshBundle(mesh=domain, cell_tags=cell_tags, facet_tags=facet_tags)
    finally:
        gmsh.finalize()


def create_adapted_rectangle_2d(
    x0: float = 0.0,
    y0: float = 0.0,
    lx: float = 1.0,
    ly: float = 1.0,
    c_func: Callable[[np.ndarray], np.ndarray] | float = 1.0,
    h_scale: float = 0.05,
    h_min: float = 1e-3,
    h_max: float = 1.0,
    comm: MPI.Comm = MPI.COMM_WORLD,
    mesh_order: int = 1,
    boundary_refinement: BoundaryRefinementSpec | None = None,
) -> MeshBundle:
    """Create a 2D adapted rectangular triangular mesh.

    Boundary facet tags:
        1: bottom (y = y0)
        2: right  (x = x0 + lx)
        3: top    (y = y0 + ly)
        4: left   (x = x0)
    """

    def _geom(gmsh: Any) -> None:
        rect = gmsh.model.occ.addRectangle(x0, y0, 0.0, lx, ly)
        gmsh.model.occ.synchronize()
        gmsh.model.addPhysicalGroup(2, [rect], tag=1, name="domain")

        tol = 1e-9 * max(lx, ly, 1.0)
        boundaries = gmsh.model.getBoundary([(2, rect)], oriented=False)
        for dim, tag in boundaries:
            cx, cy, _ = gmsh.model.occ.getCenterOfMass(dim, tag)
            if abs(cy - y0) < tol:
                gmsh.model.addPhysicalGroup(1, [tag], tag=1, name="bottom")
            elif abs(cx - (x0 + lx)) < tol:
                gmsh.model.addPhysicalGroup(1, [tag], tag=2, name="right")
            elif abs(cy - (y0 + ly)) < tol:
                gmsh.model.addPhysicalGroup(1, [tag], tag=3, name="top")
            elif abs(cx - x0) < tol:
                gmsh.model.addPhysicalGroup(1, [tag], tag=4, name="left")

    return create_adapted_gmsh_mesh(
        geometry_fn=_geom,
        c_func=c_func,
        gdim=2,
        h_scale=h_scale,
        h_min=h_min,
        h_max=h_max,
        comm=comm,
        model_name="adapted_rectangle_2d",
        mesh_order=mesh_order,
        boundary_refinement=boundary_refinement,
    )


def create_adapted_disk_2d(
    center: tuple[float, float] = (0.0, 0.0),
    radius: float = 1.0,
    c_func: Callable[[np.ndarray], np.ndarray] | float = 1.0,
    h_scale: float = 0.06,
    h_min: float = 1e-3,
    h_max: float = 1.0,
    comm: MPI.Comm = MPI.COMM_WORLD,
    mesh_order: int = 1,
    boundary_refinement: BoundaryRefinementSpec | None = None,
) -> MeshBundle:
    """Create a 2D adapted disk triangular mesh (boundary facet tag = 1)."""

    def _geom(gmsh: Any) -> None:
        disk = gmsh.model.occ.addDisk(center[0], center[1], 0.0, radius, radius)
        gmsh.model.occ.synchronize()
        gmsh.model.addPhysicalGroup(2, [disk], tag=1, name="domain")
        boundaries = gmsh.model.getBoundary([(2, disk)], oriented=False)
        gmsh.model.addPhysicalGroup(1, [b[1] for b in boundaries], tag=1, name="boundary")

    return create_adapted_gmsh_mesh(
        geometry_fn=_geom,
        c_func=c_func,
        gdim=2,
        h_scale=h_scale,
        h_min=h_min,
        h_max=h_max,
        comm=comm,
        model_name="adapted_disk_2d",
        mesh_order=mesh_order,
        boundary_refinement=boundary_refinement,
    )


OBSTACLE_TAG: int = 99
"""Physical facet tag assigned to interior sound-hard obstacle boundaries ``dSigma``."""


def _normalize_pts_2d_array(pts: np.ndarray) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim == 1:
        if arr.size < 2:
            raise ValueError(f"Expected 2D point, got shape {arr.shape}.")
        return arr[:2].reshape(1, 2)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        return arr[:, :2]
    raise ValueError(f"Expected point array of shape (M, 2) or (M, 3), got {arr.shape}.")


def _point_to_segment_distance(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vectorized Euclidean distance from ``pts`` of shape ``(M, 2)`` to segment ``[a, b]``."""
    ab = b - a
    len2 = float(np.dot(ab, ab))
    if len2 <= 1e-30:
        return np.linalg.norm(pts - a[None, :], axis=1)
    t = np.clip(np.sum((pts - a[None, :]) * ab[None, :], axis=1) / len2, 0.0, 1.0)
    proj = a[None, :] + t[:, None] * ab[None, :]
    return np.linalg.norm(pts - proj, axis=1)


@dataclass(frozen=True)
class DiskObstacle:
    """Picklable 2D circular sound-hard obstacle ``{x : |x - center| <= radius}``."""

    center: tuple[float, float]
    radius: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "center", (float(self.center[0]), float(self.center[1])))
        object.__setattr__(self, "radius", float(self.radius))
        if self.radius <= 0.0:
            raise ValueError(f"DiskObstacle.radius must be > 0, got {self.radius}.")

    def add_occ_surface(self, occ: Any) -> int:
        """Create and return the Gmsh OCC 2D surface tag for this disk."""
        return int(occ.addDisk(self.center[0], self.center[1], 0.0, self.radius, self.radius))

    def contains_points(self, pts: np.ndarray, tol: float = 0.0) -> np.ndarray:
        """Return boolean mask of shape ``(M,)`` for points inside (or on) the disk."""
        p = _normalize_pts_2d_array(pts)
        d = np.hypot(p[:, 0] - self.center[0], p[:, 1] - self.center[1])
        return d <= self.radius + float(tol)

    def distance_to_point(self, pt: np.ndarray) -> float:
        """Return exact Euclidean distance from ``pt`` to this disk (``0.0`` if inside)."""
        p = _normalize_pts_2d_array(pt)[0]
        d = math.hypot(float(p[0]) - self.center[0], float(p[1]) - self.center[1])
        return max(0.0, d - self.radius)

    def sample_boundary(self, n_pts: int = 256) -> np.ndarray:
        """Return ``n_pts`` uniformly spaced points on ``dSigma`` of shape ``(n_pts, 2)``."""
        n = max(16, int(n_pts))
        th = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        return np.column_stack(
            [self.center[0] + self.radius * np.cos(th), self.center[1] + self.radius * np.sin(th)]
        )


@dataclass(frozen=True)
class EllipseObstacle:
    """Picklable 2D rotated elliptical sound-hard obstacle."""

    center: tuple[float, float]
    rx: float
    ry: float
    angle: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "center", (float(self.center[0]), float(self.center[1])))
        object.__setattr__(self, "rx", float(self.rx))
        object.__setattr__(self, "ry", float(self.ry))
        object.__setattr__(self, "angle", float(self.angle))
        if self.rx <= 0.0 or self.ry <= 0.0:
            raise ValueError(f"EllipseObstacle semi-axes must be > 0, got rx={self.rx}, ry={self.ry}.")

    def add_occ_surface(self, occ: Any) -> int:
        """Create and return the Gmsh OCC 2D surface tag (respecting OCC ``rx >= ry`` rule)."""
        cx, cy = self.center
        if self.rx >= self.ry:
            major, minor, rot = self.rx, self.ry, self.angle
        else:
            major, minor, rot = self.ry, self.rx, self.angle + 0.5 * math.pi
        surf = int(occ.addDisk(cx, cy, 0.0, major, minor))
        if abs(rot) > 1e-15:
            occ.rotate([(2, surf)], cx, cy, 0.0, 0.0, 0.0, 1.0, rot)
        return surf

    def contains_points(self, pts: np.ndarray, tol: float = 0.0) -> np.ndarray:
        """Return boolean mask of shape ``(M,)`` for points inside (or on) the ellipse."""
        p = _normalize_pts_2d_array(pts)
        dx = p[:, 0] - self.center[0]
        dy = p[:, 1] - self.center[1]
        ca = math.cos(self.angle)
        sa = math.sin(self.angle)
        u = ca * dx + sa * dy
        v = -sa * dx + ca * dy
        rx_eff = self.rx + float(tol)
        ry_eff = self.ry + float(tol)
        return (u / rx_eff) ** 2 + (v / ry_eff) ** 2 <= 1.0

    def sample_boundary(self, n_pts: int = 256) -> np.ndarray:
        """Return ``n_pts`` parametric boundary points on ``dSigma`` of shape ``(n_pts, 2)``."""
        n = max(16, int(n_pts))
        th = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        ca = math.cos(self.angle)
        sa = math.sin(self.angle)
        u = self.rx * np.cos(th)
        v = self.ry * np.sin(th)
        return np.column_stack(
            [self.center[0] + ca * u - sa * v, self.center[1] + sa * u + ca * v]
        )

    def distance_to_point(self, pt: np.ndarray) -> float:
        """Return Euclidean distance from ``pt`` to this ellipse (``0.0`` if inside)."""
        from scipy.optimize import minimize_scalar

        p = _normalize_pts_2d_array(pt)[0]
        if bool(self.contains_points(p.reshape(1, 2))[0]):
            return 0.0
        dx = float(p[0]) - self.center[0]
        dy = float(p[1]) - self.center[1]
        ca = math.cos(self.angle)
        sa = math.sin(self.angle)
        u = ca * dx + sa * dy
        v = -sa * dx + ca * dy
        th_grid = np.linspace(0.0, 2.0 * math.pi, 128, endpoint=False)
        d2_grid = (u - self.rx * np.cos(th_grid)) ** 2 + (v - self.ry * np.sin(th_grid)) ** 2
        idx0 = int(np.argmin(d2_grid))
        th0 = float(th_grid[idx0])
        step = 2.0 * math.pi / 128.0
        res = minimize_scalar(
            lambda t: (u - self.rx * math.cos(t)) ** 2 + (v - self.ry * math.sin(t)) ** 2,
            bounds=(th0 - 2.0 * step, th0 + 2.0 * step),
            method="bounded",
            options={"xatol": 1e-13},
        )
        return math.sqrt(max(0.0, float(res.fun)))


@dataclass(frozen=True)
class PolygonObstacle:
    """Picklable 2D simple polygonal sound-hard obstacle defined by ordered vertices."""

    vertices: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        verts = tuple((float(v[0]), float(v[1])) for v in self.vertices)
        if len(verts) < 3:
            raise ValueError(f"PolygonObstacle requires at least 3 vertices, got {len(verts)}.")
        # Verify non-zero signed area
        arr = np.asarray(verts, dtype=np.float64)
        x, y = arr[:, 0], arr[:, 1]
        area2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
        if abs(area2) <= 1e-15:
            raise ValueError("PolygonObstacle vertices are collinear / have zero area.")
        # Normalize to counter-clockwise orientation
        if area2 < 0.0:
            verts = tuple(reversed(verts))
        object.__setattr__(self, "vertices", verts)

    @classmethod
    def rotated_square(
        cls,
        center: tuple[float, float],
        side: float,
        angle: float = 0.0,
    ) -> PolygonObstacle:
        """Create a square obstacle of side length ``side`` rotated by ``angle`` radians around ``center``."""
        s = float(side)
        if s <= 0.0:
            raise ValueError(f"side must be > 0, got {side}.")
        cx, cy = float(center[0]), float(center[1])
        half = 0.5 * s
        ca = math.cos(float(angle))
        sa = math.sin(float(angle))
        local = ((-half, -half), (half, -half), (half, half), (-half, half))
        verts = tuple((cx + ca * u - sa * v, cy + sa * u + ca * v) for u, v in local)
        return cls(vertices=verts)

    def add_occ_surface(self, occ: Any) -> int:
        """Create and return the Gmsh OCC 2D plane surface tag for this polygon."""
        pts = [occ.addPoint(vx, vy, 0.0) for vx, vy in self.vertices]
        n = len(pts)
        lines = [occ.addLine(pts[k], pts[(k + 1) % n]) for k in range(n)]
        loop = occ.addCurveLoop(lines)
        return int(occ.addPlaneSurface([loop]))

    def _edge_min_distance(self, pts: np.ndarray) -> np.ndarray:
        arr = np.asarray(self.vertices, dtype=np.float64)
        n = arr.shape[0]
        d_min = np.full(pts.shape[0], np.inf, dtype=np.float64)
        for k in range(n):
            d_k = _point_to_segment_distance(pts, arr[k], arr[(k + 1) % n])
            d_min = np.minimum(d_min, d_k)
        return d_min

    def contains_points(self, pts: np.ndarray, tol: float = 1e-12) -> np.ndarray:
        """Return boolean mask of shape ``(M,)`` for points inside (or on) the polygon."""
        p = _normalize_pts_2d_array(pts)
        px = p[:, 0]
        py = p[:, 1]
        arr = np.asarray(self.vertices, dtype=np.float64)
        n = arr.shape[0]
        inside = np.zeros(p.shape[0], dtype=bool)
        for k in range(n):
            x0, y0 = arr[k, 0], arr[k, 1]
            x1, y1 = arr[(k + 1) % n, 0], arr[(k + 1) % n, 1]
            cond = (y0 > py) != (y1 > py)
            denom = y1 - y0
            x_int = x0 + (py - y0) * (x1 - x0) / (denom if abs(denom) > 1e-30 else 1.0)
            inside ^= cond & (px < x_int)
        if float(tol) >= 0.0:
            inside |= self._edge_min_distance(p) <= float(tol)
        return inside

    def distance_to_point(self, pt: np.ndarray) -> float:
        """Return exact Euclidean distance from ``pt`` to this polygon (``0.0`` if inside)."""
        p = _normalize_pts_2d_array(pt)
        if bool(self.contains_points(p, tol=1e-12)[0]):
            return 0.0
        return float(self._edge_min_distance(p)[0])

    def sample_boundary(self, n_pts: int = 256) -> np.ndarray:
        """Return ``n_pts`` perimeter-distributed boundary points including all vertices."""
        arr = np.asarray(self.vertices, dtype=np.float64)
        n = arr.shape[0]
        edges = np.roll(arr, -1, axis=0) - arr
        lengths = np.linalg.norm(edges, axis=1)
        perim = float(np.sum(lengths))
        total = max(n, int(n_pts))
        counts = np.maximum(1, np.round(total * lengths / perim).astype(int))
        parts: list[np.ndarray] = []
        for k in range(n):
            t = np.linspace(0.0, 1.0, int(counts[k]), endpoint=False)[:, None]
            parts.append((1.0 - t) * arr[k : k + 1] + t * arr[(k + 1) % n : (k + 1) % n + 1])
        return np.vstack(parts)


Obstacle2D = DiskObstacle | EllipseObstacle | PolygonObstacle


def _gmsh_curve_sample_points(gmsh: Any, curve_tag: int) -> np.ndarray:
    """Return 3 physical sample points along Gmsh 1D curve ``curve_tag`` at u in {0.25, 0.5, 0.75}."""
    umin, umax = gmsh.model.getParametrizationBounds(1, curve_tag)
    u0, u1 = float(umin[0]), float(umax[0])
    pts = []
    for frac in (0.25, 0.5, 0.75):
        val = gmsh.model.getValue(1, curve_tag, [u0 + frac * (u1 - u0)])
        pts.append((float(val[0]), float(val[1])))
    return np.asarray(pts, dtype=np.float64)


def create_perforated_rectangle_2d(
    x0: float = 0.0,
    y0: float = 0.0,
    lx: float = 1.0,
    ly: float = 1.0,
    obstacles: Sequence[Obstacle2D] = (),
    c_func: Callable[[np.ndarray], np.ndarray] | float = 1.0,
    h_scale: float = 0.05,
    h_min: float = 1e-3,
    h_max: float = 1.0,
    comm: MPI.Comm = MPI.COMM_WORLD,
    mesh_order: int = 1,
    high_order_optimize: int = 2,
    boundary_refinement: BoundaryRefinementSpec | None = None,
) -> MeshBundle:
    """Create a 2D adapted rectangular mesh with one or more interior cutouts ``Sigma``.

    Outer boundary facet tags match ``create_adapted_rectangle_2d``:
        1: bottom (y = y0)
        2: right  (x = x0 + lx)
        3: top    (y = y0 + ly)
        4: left   (x = x0)
    Interior obstacle boundary facet tag:
        99 (``OBSTACLE_TAG``): ``dSigma`` (never included in outer tags ``1..4``).
    """
    x0_f, y0_f, lx_f, ly_f = float(x0), float(y0), float(lx), float(ly)
    if lx_f <= 0.0 or ly_f <= 0.0:
        raise ValueError(f"Rectangle side lengths must be > 0, got lx={lx}, ly={ly}.")
    obs_tuple = tuple(obstacles)
    margin = 1e-6 * max(lx_f, ly_f, 1.0)
    for idx_o, obs in enumerate(obs_tuple):
        bpts = obs.sample_boundary(128)
        if (
            np.any(bpts[:, 0] <= x0_f + margin)
            or np.any(bpts[:, 0] >= x0_f + lx_f - margin)
            or np.any(bpts[:, 1] <= y0_f + margin)
            or np.any(bpts[:, 1] >= y0_f + ly_f - margin)
        ):
            raise ValueError(
                f"Obstacle {idx_o} ({obs!r}) does not lie strictly inside rectangle "
                f"[{x0_f}, {x0_f + lx_f}] x [{y0_f}, {y0_f + ly_f}]."
            )

    def _geom(gmsh: Any) -> None:
        occ = gmsh.model.occ
        rect = occ.addRectangle(x0_f, y0_f, 0.0, lx_f, ly_f)
        if obs_tuple:
            obs_surfs = [(2, obs.add_occ_surface(occ)) for obs in obs_tuple]
            out_dim_tags, _ = occ.cut([(2, rect)], obs_surfs)
        else:
            out_dim_tags = [(2, rect)]
        occ.synchronize()

        domain_surfs = [dt[1] for dt in out_dim_tags if dt[0] == 2]
        if not domain_surfs:
            raise RuntimeError("Boolean cut produced zero 2D domain surfaces.")
        gmsh.model.addPhysicalGroup(2, domain_surfs, tag=1, name="domain")

        tol = 1e-6 * max(lx_f, ly_f, 1.0)
        bottom_c: list[int] = []
        right_c: list[int] = []
        top_c: list[int] = []
        left_c: list[int] = []
        obstacle_c: list[int] = []

        for dim, tag in gmsh.model.getBoundary(out_dim_tags, oriented=False):
            if dim != 1:
                continue
            pts = _gmsh_curve_sample_points(gmsh, tag)
            if np.all(np.abs(pts[:, 1] - y0_f) < tol):
                bottom_c.append(tag)
            elif np.all(np.abs(pts[:, 0] - (x0_f + lx_f)) < tol):
                right_c.append(tag)
            elif np.all(np.abs(pts[:, 1] - (y0_f + ly_f)) < tol):
                top_c.append(tag)
            elif np.all(np.abs(pts[:, 0] - x0_f) < tol):
                left_c.append(tag)
            else:
                obstacle_c.append(tag)

        if bottom_c:
            gmsh.model.addPhysicalGroup(1, bottom_c, tag=1, name="bottom")
        if right_c:
            gmsh.model.addPhysicalGroup(1, right_c, tag=2, name="right")
        if top_c:
            gmsh.model.addPhysicalGroup(1, top_c, tag=3, name="top")
        if left_c:
            gmsh.model.addPhysicalGroup(1, left_c, tag=4, name="left")
        if obstacle_c:
            gmsh.model.addPhysicalGroup(1, obstacle_c, tag=OBSTACLE_TAG, name="obstacle")

    return create_adapted_gmsh_mesh(
        geometry_fn=_geom,
        c_func=c_func,
        gdim=2,
        h_scale=h_scale,
        h_min=h_min,
        h_max=h_max,
        comm=comm,
        model_name="perforated_rectangle_2d",
        mesh_order=mesh_order,
        high_order_optimize=high_order_optimize,
        boundary_refinement=boundary_refinement,
    )


def create_perforated_disk_2d(
    center: tuple[float, float] = (0.0, 0.0),
    radius: float = 1.0,
    obstacles: Sequence[Obstacle2D] = (),
    arc_angles: tuple[float, float] | None = None,
    receiver_arc_angles: tuple[float, float] | None = None,
    c_func: Callable[[np.ndarray], np.ndarray] | float = 1.0,
    h_scale: float = 0.06,
    h_min: float = 1e-3,
    h_max: float = 1.0,
    comm: MPI.Comm = MPI.COMM_WORLD,
    mesh_order: int = 2,
    high_order_optimize: int = 2,
    boundary_refinement: BoundaryRefinementSpec | None = None,
) -> MeshBundle:
    """Create a curved 2D disk mesh with one or more interior cutouts ``Sigma``.

    Outer boundary facet tags:
        - When ``arc_angles is None`` (full boundary):
            1: outer circle ``dM``
        - When ``arc_angles = (theta0, theta1)`` (partial active arc):
            1: active circular arc ``Gamma`` (``theta in [theta0, theta1]``)
            2: remaining inactive outer boundary ``dM \\ R`` (or ``dM \\ Gamma``)
            3: optional extended receiver arc ``R \\ Gamma`` when ``receiver_arc_angles`` is given
    Interior obstacle boundary facet tag:
        99 (``OBSTACLE_TAG``): ``dSigma`` (never included in outer tags ``1..3``).
    """
    cx, cy = float(center[0]), float(center[1])
    r = float(radius)
    if r <= 0.0:
        raise ValueError(f"radius must be > 0, got {radius}.")
    if arc_angles is not None:
        theta0, theta1 = float(arc_angles[0]), float(arc_angles[1])
        span = theta1 - theta0
        if not (0.0 < span < 2.0 * math.pi - 1e-9):
            raise ValueError(f"arc_angles must span strictly between 0 and 2*pi, got {arc_angles}.")
    else:
        theta0 = theta1 = span = 0.0
        if receiver_arc_angles is not None:
            raise ValueError("receiver_arc_angles requires arc_angles to be specified.")

    if receiver_arc_angles is not None:
        r0, r1 = float(receiver_arc_angles[0]), float(receiver_arc_angles[1])
        r_span = r1 - r0
        if not (0.0 < r_span <= 2.0 * math.pi + 1e-9):
            raise ValueError(f"Invalid receiver_arc_angles={receiver_arc_angles}.")
        if r0 > theta0 + 1e-12 or r1 < theta1 - 1e-12:
            raise ValueError(
                f"receiver_arc_angles={receiver_arc_angles} must contain arc_angles={arc_angles}."
            )
    else:
        r0 = r1 = r_span = 0.0

    obs_tuple = tuple(obstacles)
    margin = 1e-6 * max(r, 1.0)
    for idx_o, obs in enumerate(obs_tuple):
        bpts = obs.sample_boundary(128)
        rho = np.hypot(bpts[:, 0] - cx, bpts[:, 1] - cy)
        if np.any(rho >= r - margin):
            raise ValueError(
                f"Obstacle {idx_o} ({obs!r}) does not lie strictly inside disk "
                f"center={center}, radius={r}."
            )

    def _geom(gmsh: Any) -> None:
        occ = gmsh.model.occ
        if arc_angles is None:
            base_surf = occ.addDisk(cx, cy, 0.0, r, r)
        else:
            p_c = occ.addPoint(cx, cy, 0.0)
            # Collect exact angular breakpoints in [theta0, theta0 + 2*pi)
            key_angles = [theta0, theta1]
            if receiver_arc_angles is not None and r_span < 2.0 * math.pi - 1e-9:
                for a_ext in (r0, r1):
                    rel_a = (a_ext - theta0) % (2.0 * math.pi)
                    key_angles.append(theta0 + rel_a)
            # Deduplicate and sort relative to theta0
            rels = sorted({round((a - theta0) % (2.0 * math.pi), 12) for a in key_angles})
            if rels[0] > 1e-10:
                rels.insert(0, 0.0)
            rels.append(2.0 * math.pi)

            # Subdivide every angular interval into sub-arcs strictly < 0.6*pi
            all_angles: list[float] = []
            for a_start, a_end in zip(rels[:-1], rels[1:]):
                seg_span = a_end - a_start
                if seg_span <= 1e-10:
                    continue
                n_sub = max(1, int(math.ceil(seg_span / (0.6 * math.pi))))
                for k in range(n_sub):
                    all_angles.append(theta0 + a_start + seg_span * k / n_sub)

            pts_outer = [
                occ.addPoint(cx + r * math.cos(a), cy + r * math.sin(a), 0.0) for a in all_angles
            ]
            n_o = len(pts_outer)
            outer_arcs = [
                occ.addCircleArc(pts_outer[k], p_c, pts_outer[(k + 1) % n_o]) for k in range(n_o)
            ]
            loop = occ.addCurveLoop(outer_arcs)
            base_surf = occ.addPlaneSurface([loop])

        if obs_tuple:
            obs_surfs = [(2, obs.add_occ_surface(occ)) for obs in obs_tuple]
            out_dim_tags, _ = occ.cut([(2, base_surf)], obs_surfs)
        else:
            out_dim_tags = [(2, base_surf)]
        occ.synchronize()

        domain_surfs = [dt[1] for dt in out_dim_tags if dt[0] == 2]
        if not domain_surfs:
            raise RuntimeError("Boolean cut produced zero 2D domain surfaces.")
        gmsh.model.addPhysicalGroup(2, domain_surfs, tag=1, name="domain")

        tol_r = 1e-5 * max(r, 1.0)
        act_c: list[int] = []
        inact_c: list[int] = []
        ext_rec_c: list[int] = []
        obs_c: list[int] = []

        for dim, tag in gmsh.model.getBoundary(out_dim_tags, oriented=False):
            if dim != 1:
                continue
            pts = _gmsh_curve_sample_points(gmsh, tag)
            rhos = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
            if np.all(np.abs(rhos - r) < tol_r):
                if arc_angles is None:
                    act_c.append(tag)
                else:
                    ang_mid = math.atan2(float(pts[1, 1]) - cy, float(pts[1, 0]) - cx)
                    rel_act = (ang_mid - theta0) % (2.0 * math.pi)
                    if rel_act <= span + 1e-9:
                        act_c.append(tag)
                    elif receiver_arc_angles is not None and (
                        r_span >= 2.0 * math.pi - 1e-9
                        or ((ang_mid - r0) % (2.0 * math.pi)) <= r_span + 1e-9
                    ):
                        ext_rec_c.append(tag)
                    else:
                        inact_c.append(tag)
            else:
                obs_c.append(tag)

        if arc_angles is None:
            if act_c:
                gmsh.model.addPhysicalGroup(1, act_c, tag=1, name="boundary")
        else:
            if act_c:
                gmsh.model.addPhysicalGroup(1, act_c, tag=1, name="active_arc")
            if inact_c:
                gmsh.model.addPhysicalGroup(1, inact_c, tag=2, name="inactive_boundary")
            if ext_rec_c:
                gmsh.model.addPhysicalGroup(1, ext_rec_c, tag=3, name="extended_receiver_arc")
        if obs_c:
            gmsh.model.addPhysicalGroup(1, obs_c, tag=OBSTACLE_TAG, name="obstacle")

    return create_adapted_gmsh_mesh(
        geometry_fn=_geom,
        c_func=c_func,
        gdim=2,
        h_scale=h_scale,
        h_min=h_min,
        h_max=h_max,
        comm=comm,
        model_name="perforated_disk_2d",
        mesh_order=mesh_order,
        high_order_optimize=high_order_optimize,
        boundary_refinement=boundary_refinement,
    )


def create_adapted_box_3d(
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    lengths: tuple[float, float, float] = (1.0, 1.0, 1.0),
    c_func: Callable[[np.ndarray], np.ndarray] | float = 1.0,
    h_scale: float = 0.15,
    h_min: float = 5e-3,
    h_max: float = 1.0,
    comm: MPI.Comm = MPI.COMM_WORLD,
    mesh_order: int = 1,
    boundary_refinement: BoundaryRefinementSpec | None = None,
) -> MeshBundle:
    """Create a 3D adapted box tetrahedral mesh (boundary tags 1..6 for -x/+x/-y/+y/-z/+z)."""

    def _geom(gmsh: Any) -> None:
        x0, y0, z0 = origin
        lx, ly, lz = lengths
        box = gmsh.model.occ.addBox(x0, y0, z0, lx, ly, lz)
        gmsh.model.occ.synchronize()
        gmsh.model.addPhysicalGroup(3, [box], tag=1, name="domain")
        tol = 1e-9 * max(lx, ly, lz, 1.0)
        for dim, tag in gmsh.model.getBoundary([(3, box)], oriented=False):
            cx, cy, cz = gmsh.model.occ.getCenterOfMass(dim, tag)
            if abs(cx - x0) < tol:
                gmsh.model.addPhysicalGroup(2, [tag], tag=1, name="x_min")
            elif abs(cx - (x0 + lx)) < tol:
                gmsh.model.addPhysicalGroup(2, [tag], tag=2, name="x_max")
            elif abs(cy - y0) < tol:
                gmsh.model.addPhysicalGroup(2, [tag], tag=3, name="y_min")
            elif abs(cy - (y0 + ly)) < tol:
                gmsh.model.addPhysicalGroup(2, [tag], tag=4, name="y_max")
            elif abs(cz - z0) < tol:
                gmsh.model.addPhysicalGroup(2, [tag], tag=5, name="z_min")
            elif abs(cz - (z0 + lz)) < tol:
                gmsh.model.addPhysicalGroup(2, [tag], tag=6, name="z_max")

    return create_adapted_gmsh_mesh(
        geometry_fn=_geom,
        c_func=c_func,
        gdim=3,
        h_scale=h_scale,
        h_min=h_min,
        h_max=h_max,
        comm=comm,
        model_name="adapted_box_3d",
        mesh_order=mesh_order,
        boundary_refinement=boundary_refinement,
    )


def create_adapted_ball_3d(
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    radius: float = 1.0,
    c_func: Callable[[np.ndarray], np.ndarray] | float = 1.0,
    h_scale: float = 0.2,
    h_min: float = 5e-3,
    h_max: float = 1.0,
    comm: MPI.Comm = MPI.COMM_WORLD,
    mesh_order: int = 1,
    boundary_refinement: BoundaryRefinementSpec | None = None,
) -> MeshBundle:
    """Create a 3D adapted sphere tetrahedral mesh (boundary facet tag = 1)."""

    def _geom(gmsh: Any) -> None:
        ball = gmsh.model.occ.addSphere(center[0], center[1], center[2], radius)
        gmsh.model.occ.synchronize()
        gmsh.model.addPhysicalGroup(3, [ball], tag=1, name="domain")
        boundaries = gmsh.model.getBoundary([(3, ball)], oriented=False)
        gmsh.model.addPhysicalGroup(2, [b[1] for b in boundaries], tag=1, name="boundary")

    return create_adapted_gmsh_mesh(
        geometry_fn=_geom,
        c_func=c_func,
        gdim=3,
        h_scale=h_scale,
        h_min=h_min,
        h_max=h_max,
        comm=comm,
        model_name="adapted_ball_3d",
        mesh_order=mesh_order,
        boundary_refinement=boundary_refinement,
    )


def _build_piecewise_1d_axis(
    lo: float,
    hi: float,
    breakpoints: list[float],
    n_total: int,
) -> np.ndarray:
    """Build a 1D coordinate array on ``[lo, hi]`` with ``~n_total`` intervals hitting all breakpoints exactly."""
    span = float(hi) - float(lo)
    tol = 1e-10 * max(span, 1.0)
    raw = sorted([float(lo), float(hi)] + [float(b) for b in breakpoints if lo + tol < b < hi - tol])
    knots = [raw[0]]
    for v in raw[1:]:
        if v - knots[-1] > tol:
            knots.append(v)
    knots[0] = float(lo)
    knots[-1] = float(hi)

    n_segs = len(knots) - 1
    seg_lens = np.diff(knots)
    target_h = span / float(max(n_segs, int(n_total)))
    seg_counts = [max(1, int(round(float(sl) / target_h))) for sl in seg_lens]

    parts: list[np.ndarray] = []
    for k in range(n_segs):
        seg = np.linspace(knots[k], knots[k + 1], seg_counts[k] + 1, dtype=np.float64)
        parts.append(seg if k == 0 else seg[1:])
    return np.concatenate(parts)


def create_box_with_active_top_3d(
    x_bounds: tuple[float, float] = (-2.0, 2.0),
    y_bounds: tuple[float, float] = (-2.0, 2.0),
    z_bounds: tuple[float, float] = (-1.0, 0.0),
    gamma_x: tuple[float, float] = (-1.2, 1.2),
    gamma_y: tuple[float, float] = (-1.2, 1.2),
    *,
    receiver_x: tuple[float, float] | None = None,
    receiver_y: tuple[float, float] | None = None,
    cell_type: str = "hex",
    n: tuple[int, int, int] = (24, 24, 10),
    c_func: Callable[[np.ndarray], np.ndarray] | float = 1.0,
    h_scale: float = 0.2,
    h_min: float = 5e-3,
    h_max: float = 1.0,
    comm: MPI.Comm = MPI.COMM_WORLD,
    mesh_order: int = 1,
    boundary_refinement: BoundaryRefinementSpec | None = None,
) -> MeshBundle:
    """Create a 3D box mesh with an exact tagged active rectangular patch ``Gamma`` on ``z = z_bounds[1]``.

    Boundary facet tags (matching ``create_adapted_rectangle_with_active_top_2d``):
        1: active top patch ``[gamma_x[0], gamma_x[1]] x [gamma_y[0], gamma_y[1]] x {z_top}``
        2: remaining inactive boundary ``dOmega \\ R`` (or ``dOmega \\ Gamma`` if no extended receiver patch)
        3: optional extended receiver aperture ``R \\ Gamma`` on ``z = z_top`` when ``receiver_x`` / ``receiver_y`` is given

    Supports both ``cell_type="hex"`` (fast structured hexahedral mesh for Q2/Q3 GLL SEM, snapping grid
    planes exactly to ``gamma_x/y`` and ``receiver_x/y``) and ``cell_type="tet"`` (Gmsh adaptive tetrahedral mesh).
    """
    x0, x1 = float(x_bounds[0]), float(x_bounds[1])
    y0, y1 = float(y_bounds[0]), float(y_bounds[1])
    z0, z1 = float(z_bounds[0]), float(z_bounds[1])
    gx0, gx1 = float(gamma_x[0]), float(gamma_x[1])
    gy0, gy1 = float(gamma_y[0]), float(gamma_y[1])

    if x1 <= x0 or y1 <= y0 or z1 <= z0:
        raise ValueError(f"Invalid box bounds: x={x_bounds}, y={y_bounds}, z={z_bounds}.")
    if not (x0 - 1e-12 <= gx0 < gx1 <= x1 + 1e-12):
        raise ValueError(f"gamma_x={gamma_x} must lie inside x_bounds={x_bounds}.")
    if not (y0 - 1e-12 <= gy0 < gy1 <= y1 + 1e-12):
        raise ValueError(f"gamma_y={gamma_y} must lie inside y_bounds={y_bounds}.")

    has_ext = (receiver_x is not None) or (receiver_y is not None)
    rx0, rx1 = (float(receiver_x[0]), float(receiver_x[1])) if receiver_x is not None else (gx0, gx1)
    ry0, ry1 = (float(receiver_y[0]), float(receiver_y[1])) if receiver_y is not None else (gy0, gy1)
    if has_ext:
        if not (x0 - 1e-12 <= rx0 <= gx0 + 1e-12 and gx1 - 1e-12 <= rx1 <= x1 + 1e-12):
            raise ValueError(f"receiver_x={(rx0, rx1)} must contain gamma_x={gamma_x} within x_bounds={x_bounds}.")
        if not (y0 - 1e-12 <= ry0 <= gy0 + 1e-12 and gy1 - 1e-12 <= ry1 <= y1 + 1e-12):
            raise ValueError(f"receiver_y={(ry0, ry1)} must contain gamma_y={gamma_y} within y_bounds={y_bounds}.")

    ct_norm = str(cell_type).strip().lower()
    if ct_norm in {"hex", "hexahedron", "tensor_product"}:
        nx_req, ny_req, nz_req = int(n[0]), int(n[1]), int(n[2])
        xs = _build_piecewise_1d_axis(x0, x1, [rx0, gx0, gx1, rx1], nx_req)
        ys = _build_piecewise_1d_axis(y0, y1, [ry0, gy0, gy1, ry1], ny_req)
        zs = np.linspace(z0, z1, max(2, nz_req) + 1, dtype=np.float64)

        nx, ny, nz = xs.size - 1, ys.size - 1, zs.size - 1
        # Build structured hexahedral mesh with exact plane alignment
        XX, YY, ZZ = np.meshgrid(xs, ys, zs, indexing="ij")
        coords = np.column_stack([XX.ravel(), YY.ravel(), ZZ.ravel()])

        stride_x = (ny + 1) * (nz + 1)
        stride_y = nz + 1
        ix = np.arange(nx, dtype=np.int64)[:, None, None]
        iy = np.arange(ny, dtype=np.int64)[None, :, None]
        iz = np.arange(nz, dtype=np.int64)[None, None, :]
        base = ix * stride_x + iy * stride_y + iz
        # DOLFINx hexahedron vertex ordering: (0,0,0),(1,0,0),(0,1,0),(1,1,0),(0,0,1),(1,0,1),(0,1,1),(1,1,1)
        c0 = base
        c1 = base + stride_x
        c2 = base + stride_y
        c3 = base + stride_x + stride_y
        c4 = base + 1
        c5 = base + stride_x + 1
        c6 = base + stride_y + 1
        c7 = base + stride_x + stride_y + 1
        cells = np.column_stack(
            [c0.ravel(), c1.ravel(), c2.ravel(), c3.ravel(), c4.ravel(), c5.ravel(), c6.ravel(), c7.ravel()]
        )

        coord_el = basix.ufl.element("Lagrange", "hexahedron", 1, shape=(3,))
        ufl_dom = ufl.Mesh(coord_el)
        try:
            domain = dmesh.create_mesh(comm, cells, ufl_dom, coords)
        except TypeError:  # pragma: no cover - DOLFINx <=0.9 fallback
            domain = dmesh.create_mesh(comm, cells, coords, ufl_dom)

        domain.topology.create_connectivity(2, 3)
        domain.topology.create_connectivity(2, 0)
        ext_facets = np.sort(dmesh.exterior_facet_indices(domain.topology)).astype(np.int32)
        f_mids = dmesh.compute_midpoints(domain, 2, ext_facets)

        tol = 1e-9 * max(x1 - x0, y1 - y0, z1 - z0, 1.0)
        on_top = np.abs(f_mids[:, 2] - z1) < tol
        in_gamma = (
            on_top
            & (f_mids[:, 0] > gx0 - tol)
            & (f_mids[:, 0] < gx1 + tol)
            & (f_mids[:, 1] > gy0 - tol)
            & (f_mids[:, 1] < gy1 + tol)
        )
        tags = np.full(ext_facets.size, 2, dtype=np.int32)
        if has_ext:
            in_rec = (
                on_top
                & (f_mids[:, 0] > rx0 - tol)
                & (f_mids[:, 0] < rx1 + tol)
                & (f_mids[:, 1] > ry0 - tol)
                & (f_mids[:, 1] < ry1 + tol)
            )
            tags[in_rec & (~in_gamma)] = 3
        tags[in_gamma] = 1

        facet_tags = dmesh.meshtags(domain, 2, ext_facets, tags)
        return MeshBundle(mesh=domain, cell_tags=None, facet_tags=facet_tags)

    if ct_norm not in {"tet", "tetrahedron", "simplex"}:
        raise ValueError(f"Unsupported cell_type {cell_type!r}; expected 'hex' or 'tet'.")

    tol = 1e-7 * max(x1 - x0, y1 - y0, z1 - z0, 1.0)

    def _geom(gmsh: Any) -> None:
        occ = gmsh.model.occ
        box = occ.addBox(x0, y0, z0, x1 - x0, y1 - y0, z1 - z0)
        tools: list[tuple[int, int]] = []
        rect_g = occ.addRectangle(gx0, gy0, z1, gx1 - gx0, gy1 - gy0)
        tools.append((2, rect_g))
        if has_ext and (
            abs(rx0 - gx0) > tol or abs(rx1 - gx1) > tol or abs(ry0 - gy0) > tol or abs(ry1 - gy1) > tol
        ):
            rect_r = occ.addRectangle(rx0, ry0, z1, rx1 - rx0, ry1 - ry0)
            tools.append((2, rect_r))
        out_dt, _ = occ.fragment([(3, box)], tools)
        occ.synchronize()

        vols = [tag for dim, tag in out_dt if dim == 3]
        gmsh.model.addPhysicalGroup(3, vols, tag=1, name="domain")

        active_surfs: list[int] = []
        ext_rec_surfs: list[int] = []
        inactive_surfs: list[int] = []
        for dim, tag in gmsh.model.getBoundary([(3, v) for v in vols], oriented=False):
            if dim != 2:
                continue
            b_x0, b_y0, b_z0, b_x1, b_y1, b_z1 = occ.getBoundingBox(dim, tag)
            on_top = abs(b_z0 - z1) < tol and abs(b_z1 - z1) < tol
            if (
                on_top
                and (b_x0 >= gx0 - tol)
                and (b_x1 <= gx1 + tol)
                and (b_y0 >= gy0 - tol)
                and (b_y1 <= gy1 + tol)
            ):
                active_surfs.append(tag)
            elif (
                has_ext
                and on_top
                and (b_x0 >= rx0 - tol)
                and (b_x1 <= rx1 + tol)
                and (b_y0 >= ry0 - tol)
                and (b_y1 <= ry1 + tol)
            ):
                ext_rec_surfs.append(tag)
            else:
                inactive_surfs.append(tag)

        gmsh.model.addPhysicalGroup(2, active_surfs, tag=1, name="active_top")
        gmsh.model.addPhysicalGroup(2, inactive_surfs, tag=2, name="inactive_boundary")
        if ext_rec_surfs:
            gmsh.model.addPhysicalGroup(2, ext_rec_surfs, tag=3, name="extended_receiver_top")

    return create_adapted_gmsh_mesh(
        geometry_fn=_geom,
        c_func=c_func,
        gdim=3,
        h_scale=h_scale,
        h_min=h_min,
        h_max=h_max,
        comm=comm,
        model_name="adapted_box_active_top_3d",
        mesh_order=mesh_order,
        boundary_refinement=boundary_refinement,
    )


def _geometry_dofmap(domain: dmesh.Mesh) -> np.ndarray:
    """Return cell geometry dofmap across DOLFINx 0.9 and 0.10/0.11+."""
    if hasattr(domain.geometry, "dofmaps"):
        return domain.geometry.dofmaps[0]
    return domain.geometry.dofmap


def _geometry_cmap(domain: dmesh.Mesh) -> Any:
    """Return cell coordinate element map across DOLFINx 0.9 and 0.10/0.11+."""
    if hasattr(domain.geometry, "cmaps"):
        return domain.geometry.cmaps[0]
    return domain.geometry.cmap


def _cell_num_corners(cell_name: str, tdim: int) -> int:
    if cell_name == "quadrilateral":
        return 4
    if cell_name == "hexahedron":
        return 8
    return tdim + 1


def compute_cell_sizes(domain: dmesh.Mesh) -> np.ndarray:
    """Compute dimension-agnostic local cell size ``h_K`` (inscribed diameter for simplices/quads/hexes).

    For higher-order curved meshes (``mesh_order > 1``), uses the corner vertices of each cell.

    - 1D interval: exact edge length ``|v1 - v0|``
    - 2D triangle / quad: ``4 * Area / Perimeter`` (equals ``h`` for a square)
    - 3D tetrahedron / hex: ``6 * Volume / SurfaceArea`` (equals ``h`` for a cube)
    """
    tdim = domain.topology.dim
    cell_name = domain.topology.cell_name()
    n_cells = domain.topology.index_map(tdim).size_local
    n_corners = _cell_num_corners(cell_name, tdim)
    corner_dofs = _geometry_dofmap(domain)[:n_cells, :n_corners]
    coords = domain.geometry.x[corner_dofs]  # (n_cells, n_corners, 3)

    if tdim == 1:
        return np.linalg.norm(coords[:, 1, :] - coords[:, 0, :], axis=1)

    if cell_name == "quadrilateral":
        # DOLFINx quad vertex ordering: (0,0), (1,0), (0,1), (1,1)
        v0, v1, v2, v3 = coords[:, 0, :], coords[:, 1, :], coords[:, 2, :], coords[:, 3, :]
        area = 0.5 * (
            np.linalg.norm(np.cross(v1 - v0, v3 - v0), axis=1)
            + np.linalg.norm(np.cross(v3 - v0, v2 - v0), axis=1)
        )
        perim = (
            np.linalg.norm(v1 - v0, axis=1)
            + np.linalg.norm(v3 - v1, axis=1)
            + np.linalg.norm(v2 - v3, axis=1)
            + np.linalg.norm(v0 - v2, axis=1)
        )
        return 4.0 * area / np.maximum(perim, 1e-15)

    if tdim == 2:
        v0, v1, v2 = coords[:, 0, :], coords[:, 1, :], coords[:, 2, :]
        e01 = v1 - v0
        e02 = v2 - v0
        e12 = v2 - v1
        area = 0.5 * np.linalg.norm(np.cross(e01, e02), axis=1)
        perim = (
            np.linalg.norm(e01, axis=1)
            + np.linalg.norm(e02, axis=1)
            + np.linalg.norm(e12, axis=1)
        )
        return 4.0 * area / np.maximum(perim, 1e-15)

    if cell_name == "hexahedron":
        # DOLFINx hex vertex ordering: (0,0,0),(1,0,0),(0,1,0),(1,1,0),(0,0,1),(1,0,1),(0,1,1),(1,1,1)
        # Decompose into 6 tetrahedra along main diagonal (0 -> 7) for general convex/trilinear hexes
        tet_idx = (
            (0, 1, 3, 7),
            (0, 3, 2, 7),
            (0, 2, 6, 7),
            (0, 6, 4, 7),
            (0, 4, 5, 7),
            (0, 5, 1, 7),
        )
        vol = np.zeros(n_cells, dtype=np.float64)
        for i0, i1, i2, i3 in tet_idx:
            a = coords[:, i1, :] - coords[:, i0, :]
            b = coords[:, i2, :] - coords[:, i0, :]
            c = coords[:, i3, :] - coords[:, i0, :]
            vol += np.abs(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0

        faces = (
            (0, 1, 3, 2),
            (4, 5, 7, 6),
            (0, 1, 5, 4),
            (2, 3, 7, 6),
            (0, 2, 6, 4),
            (1, 3, 7, 5),
        )
        surf = np.zeros(n_cells, dtype=np.float64)
        for f0, f1, f2, f3 in faces:
            p0, p1, p2, p3 = coords[:, f0, :], coords[:, f1, :], coords[:, f2, :], coords[:, f3, :]
            surf += 0.5 * (
                np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
                + np.linalg.norm(np.cross(p2 - p0, p3 - p0), axis=1)
            )
        return 6.0 * vol / np.maximum(surf, 1e-15)

    if tdim == 3:
        v0, v1, v2, v3 = coords[:, 0, :], coords[:, 1, :], coords[:, 2, :], coords[:, 3, :]
        a = v1 - v0
        b = v2 - v0
        c = v3 - v0
        vol = np.abs(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0
        area0 = 0.5 * np.linalg.norm(np.cross(a, b), axis=1)
        area1 = 0.5 * np.linalg.norm(np.cross(a, c), axis=1)
        area2 = 0.5 * np.linalg.norm(np.cross(b, c), axis=1)
        area3 = 0.5 * np.linalg.norm(np.cross(v2 - v1, v3 - v1), axis=1)
        surf = area0 + area1 + area2 + area3
        return 6.0 * vol / np.maximum(surf, 1e-15)

    raise ValueError(f"Unsupported topological dimension {tdim}")


def compute_cell_midpoints(domain: dmesh.Mesh) -> np.ndarray:
    """Compute cell midpoints as an array of shape ``(3, n_cells)``.

    Uses the corner vertices of each cell (simplices, quadrilaterals, or hexahedra).
    """
    tdim = domain.topology.dim
    cell_name = domain.topology.cell_name()
    n_cells = domain.topology.index_map(tdim).size_local
    n_corners = _cell_num_corners(cell_name, tdim)
    corner_dofs = _geometry_dofmap(domain)[:n_cells, :n_corners]
    coords = domain.geometry.x[corner_dofs]  # (n_cells, n_corners, 3)
    midpoints = np.mean(coords, axis=1)  # (n_cells, 3)
    return np.ascontiguousarray(midpoints.T, dtype=np.float64)


def compute_cfl_diagnostics(
    domain: dmesh.Mesh,
    c: SpatialSourceLike,
    dt: float,
    degree: int = 1,
) -> CFLDiagnostics:
    """Compute cell-wise local CFL numbers ``c_K * dt / h_K`` across the mesh."""
    if degree < 1:
        raise ValueError(f"degree must be >= 1, got {degree}")
    cell_sizes = compute_cell_sizes(domain)
    midpoints = compute_cell_midpoints(domain)
    cell_speeds = eval_speed_at_points(c, midpoints, domain=domain)
    local_cfl = cell_speeds * float(dt) / np.maximum(cell_sizes, 1e-15)
    return CFLDiagnostics(
        cell_sizes=cell_sizes,
        cell_speeds=cell_speeds,
        local_cfl=local_cfl,
        dt=float(dt),
        degree=int(degree),
    )


def estimate_critical_dt(
    K_mat: PETSc.Mat,
    apply_M_inv: Callable[[PETSc.Vec, PETSc.Vec], None],
    apply_M: Callable[[PETSc.Vec, PETSc.Vec], None],
    template_vec: PETSc.Vec,
    n_iter: int = 80,
    tol: float = 1e-4,
) -> float:
    """Estimate the exact explicit Newmark (beta=0) critical timestep ``2 / sqrt(lambda_max)``.

    Uses matrix-free power iteration on ``M^{-1} K`` with Rayleigh quotient estimation.
    Stops early after at least 10 iterations if ``|lam - lam_prev| <= tol * |lam|`` for
    two consecutive iterations.
    """
    v = template_vec.duplicate()
    Kv = template_vec.duplicate()
    Mv = template_vec.duplicate()
    w = template_vec.duplicate()

    try:
        rng = np.random.default_rng(42)
        with v.localForm() as v_loc:
            arr = v_loc.array
            arr[:] = rng.standard_normal(arr.shape)
        v.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)

        # Normalize in M-norm
        apply_M(v, Mv)
        m_norm = math.sqrt(max(float(v.dot(Mv).real), 1e-30))
        v.scale(1.0 / m_norm)

        lam = 0.0
        lam_prev = 0.0
        converged_steps = 0
        for it in range(n_iter):
            K_mat.mult(v, Kv)
            apply_M_inv(Kv, w)
            apply_M(w, Mv)
            w_norm = math.sqrt(max(float(w.dot(Mv).real), 1e-30))
            if w_norm <= 1e-30:
                return float("inf")
            w.scale(1.0 / w_norm)
            v, w = w, v

            K_mat.mult(v, Kv)
            apply_M(v, Mv)
            denom = float(v.dot(Mv).real)
            if denom > 0.0:
                lam_prev = lam
                lam = float(v.dot(Kv).real) / denom
                if (
                    tol > 0.0
                    and it >= 1
                    and lam > 0.0
                    and lam_prev > 0.0
                    and abs(lam - lam_prev) <= tol * abs(lam)
                ):
                    converged_steps += 1
                    if it + 1 >= 10 and converged_steps >= 2:
                        break
                else:
                    converged_steps = 0

        if lam <= 0.0:
            return float("inf")
        return 2.0 / math.sqrt(lam)
    finally:
        v.destroy()
        Kv.destroy()
        Mv.destroy()
        w.destroy()
