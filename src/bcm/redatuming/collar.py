"""Mesh-independent interior collar grids, measure-weighted quadrature, and sparse FEM point evaluation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import Any, Literal

from dolfinx import fem, geometry as dgeom, mesh as dmesh
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from bcm.spatial import _project_to_ref_cell
from bcm.temporal import quadrature_weights
from wave_solver.meshing import _geometry_cmap, _geometry_dofmap
from wave_solver.sources import SpatialSourceLike, eval_speed_at_points


@dataclass(frozen=True)
class CollarGrid:
    """Mesh-independent interior sampling points and ``dV``-weighted quadrature on ``M(Gamma, r)``.

    Serves as the interior analog of ``DiscreteReceiverArray``: coordinates ``points`` are
    purely geometric (decoupled from any FEM mesh), while ``dV_weights`` carries the
    ``pde_form``-dependent volume measure (``dx`` for ``"divergence"``, ``c^{-2} dx`` for
    ``"non_divergence"``).
    """

    points: np.ndarray
    quad_weights: np.ndarray
    dV_weights: np.ndarray
    r: float
    pde_form: Literal["divergence", "non_divergence"] = "divergence"
    grid_shape: tuple[int, ...] | None = None
    distances: np.ndarray | None = None

    def __post_init__(self) -> None:
        pts = np.asarray(self.points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] not in (2, 3):
            raise ValueError(
                f"CollarGrid.points must have shape (N_p, 2) or (N_p, 3) with N_p >= 1, got {pts.shape}."
            )
        qw = np.asarray(self.quad_weights, dtype=np.float64).reshape(-1)
        dvw = np.asarray(self.dV_weights, dtype=np.float64).reshape(-1)
        if qw.size != pts.shape[0] or dvw.size != pts.shape[0]:
            raise ValueError(
                f"Weight lengths ({qw.size}, {dvw.size}) must match N_p={pts.shape[0]}."
            )
        if self.pde_form not in ("divergence", "non_divergence"):
            raise ValueError(
                f"Unsupported pde_form {self.pde_form!r}; expected 'divergence' or 'non_divergence'."
            )
        if float(self.r) <= 0.0:
            raise ValueError(f"Collar radius r must be > 0, got {self.r}.")
        object.__setattr__(self, "points", np.ascontiguousarray(pts, dtype=np.float64))
        object.__setattr__(self, "quad_weights", np.ascontiguousarray(qw, dtype=np.float64))
        object.__setattr__(self, "dV_weights", np.ascontiguousarray(dvw, dtype=np.float64))
        object.__setattr__(self, "r", float(self.r))

    @property
    def n_points(self) -> int:
        return int(self.points.shape[0])

    @property
    def gdim(self) -> int:
        return int(self.points.shape[1])

    @property
    def points_3d(self) -> np.ndarray:
        """Physical coordinates of shape ``(N_p, 3)`` (padded with ``z = 0`` in 2D)."""
        if self.points.shape[1] == 3:
            return self.points.copy()
        out = np.zeros((self.n_points, 3), dtype=np.float64)
        out[:, :2] = self.points
        return out

    def inner_product(self, u: np.ndarray, v: np.ndarray) -> float:
        """Approximate ``<u, v>_{L^2(M(Gamma, r); dV)} = sum_k dV_k u_k v_k``."""
        u_arr = np.asarray(u, dtype=np.float64).reshape(-1)
        v_arr = np.asarray(v, dtype=np.float64).reshape(-1)
        return float(np.dot(self.dV_weights, u_arr * v_arr))

    def norm(self, u: np.ndarray) -> float:
        """Approximate ``||u||_{L^2(M(Gamma, r); dV)}``."""
        return math.sqrt(max(0.0, self.inner_product(u, u)))


def exact_linear_depth_distance(
    points: np.ndarray,
    gamma_x: tuple[float, float],
    *,
    y_top: float = 0.0,
    c0: float = 1.0,
    slope: float = 1.0,
) -> np.ndarray:
    """Exact Riemannian travel-time distance to ``Gamma = [g0, g1] x {y_top}`` for ``c(x, y) = c0 + slope * (y_top - y)``.

    Uses the exact Poincare half-plane geodesic distance:
    - Straight vertical geodesic ``(1 / slope) * ln(1 + (slope / c0) * (y_top - y))`` for ``x in [g0, g1]``.
    - Hyperbolic endpoint geodesic ``(1 / slope) * arccosh(1 + ((x - x_e)^2 + (z - z0)^2) / (2 z z0))``
      for ``x not in [g0, g1]``.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    x = pts[:, 0]
    depth = float(y_top) - pts[:, 1]
    if np.any(depth < -1e-12):
        raise ValueError("Points lie above y_top in exact_linear_depth_distance.")
    depth = np.maximum(depth, 0.0)

    g0, g1 = float(gamma_x[0]), float(gamma_x[1])
    c0_f = float(c0)
    a = float(slope)
    if c0_f <= 0.0:
        raise ValueError(f"c0 must be positive, got {c0}.")
    if a < 0.0:
        raise ValueError(f"slope must be non-negative, got {slope}.")

    x_clamped = np.clip(x, g0, g1)
    dx = x - x_clamped

    if a == 0.0:
        return np.hypot(dx, depth) / c0_f

    z0 = c0_f / a
    z = z0 + depth
    inside = (x >= g0) & (x <= g1)
    dist = np.empty_like(x, dtype=np.float64)
    dist[inside] = np.log(z[inside] / z0) / a
    if np.any(~inside):
        arg = 1.0 + (dx[~inside] ** 2 + depth[~inside] ** 2) / (2.0 * z[~inside] * z0)
        dist[~inside] = np.arccosh(np.maximum(arg, 1.0)) / a
    return dist


def exact_linear_depth_distance_3d(
    points: np.ndarray,
    gamma_x: tuple[float, float],
    gamma_y: tuple[float, float],
    *,
    z_top: float = 0.0,
    c0: float = 1.0,
    slope: float = 1.0,
) -> np.ndarray:
    """Exact 3D Poincare half-space travel-time distance to rectangular patch ``Gamma = [gx0, gx1] x [gy0, gy1] x {z_top}`` for ``c(x, y, z) = c0 + slope * (z_top - z)``."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    if pts.shape[1] != 3:
        raise ValueError(f"exact_linear_depth_distance_3d expects shape (N, 3), got {pts.shape}.")
    x = pts[:, 0]
    y = pts[:, 1]
    depth = float(z_top) - pts[:, 2]
    if np.any(depth < -1e-12):
        raise ValueError("Points lie above z_top in exact_linear_depth_distance_3d.")
    depth = np.maximum(depth, 0.0)

    gx0, gx1 = float(gamma_x[0]), float(gamma_x[1])
    gy0, gy1 = float(gamma_y[0]), float(gamma_y[1])
    c0_f = float(c0)
    a = float(slope)
    if c0_f <= 0.0:
        raise ValueError(f"c0 must be positive, got {c0}.")
    if a < 0.0:
        raise ValueError(f"slope must be non-negative, got {slope}.")

    dx = x - np.clip(x, gx0, gx1)
    dy = y - np.clip(y, gy0, gy1)
    rho2 = dx * dx + dy * dy

    if a == 0.0:
        return np.sqrt(rho2 + depth * depth) / c0_f

    z0 = c0_f / a
    z = z0 + depth
    inside = (x >= gx0) & (x <= gx1) & (y >= gy0) & (y <= gy1)
    dist = np.empty_like(x, dtype=np.float64)
    dist[inside] = np.log(z[inside] / z0) / a
    if np.any(~inside):
        arg = 1.0 + (rho2[~inside] + depth[~inside] ** 2) / (2.0 * z[~inside] * z0)
        dist[~inside] = np.arccosh(np.maximum(arg, 1.0)) / a
    return dist


def _weights_1d(coords: np.ndarray, rule: str) -> np.ndarray:
    arr = np.asarray(coords, dtype=np.float64).reshape(-1)
    if arr.size == 1:
        return np.ones(1, dtype=np.float64)
    diffs = np.diff(arr)
    if np.any(diffs <= 0.0):
        raise ValueError("Grid coordinate array must be strictly increasing.")
    if rule == "trapezoidal":
        w = np.empty_like(arr, dtype=np.float64)
        w[0] = 0.5 * diffs[0]
        w[-1] = 0.5 * diffs[-1]
        if arr.size > 2:
            w[1:-1] = 0.5 * (diffs[:-1] + diffs[1:])
        return w
    if rule == "simpson":
        h = float(diffs[0])
        if not np.allclose(diffs, h, rtol=1e-9, atol=1e-12):
            raise ValueError("Composite Simpson's rule requires uniform grid spacing.")
        return quadrature_weights(arr.size, h, rule="simpson")
    raise ValueError(f"Unsupported collar quadrature {rule!r}; expected 'trapezoidal' or 'simpson'.")


def build_collar_grid(
    *,
    r: float,
    c: SpatialSourceLike = 1.0,
    pde_form: Literal["divergence", "non_divergence"] = "divergence",
    x_coords: np.ndarray | None = None,
    y_coords: np.ndarray | None = None,
    z_coords: np.ndarray | None = None,
    points: np.ndarray | None = None,
    quad_weights: np.ndarray | None = None,
    quadrature: str = "trapezoidal",
    distance_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    mask_by_distance: bool = False,
    dist_tol: float = 1e-6,
    domain: dmesh.Mesh | None = None,
    dim: int | None = None,
) -> CollarGrid:
    """Construct a 2D or 3D ``CollarGrid`` on ``M(Gamma, r)`` from structured axes or explicit points."""
    has_struct = (x_coords is not None) or (y_coords is not None) or (z_coords is not None)
    has_pts = points is not None
    if has_struct == has_pts:
        raise ValueError("Provide either structured coordinate axes or explicit points, not both.")

    grid_shape: tuple[int, ...] | None = None
    if has_struct:
        if x_coords is None or y_coords is None:
            raise ValueError("Structured collar grid requires at least x_coords and y_coords.")
        xs = np.asarray(x_coords, dtype=np.float64).reshape(-1)
        ys = np.asarray(y_coords, dtype=np.float64).reshape(-1)
        wx = _weights_1d(xs, quadrature)
        wy = _weights_1d(ys, quadrature)
        if z_coords is not None:
            zs = np.asarray(z_coords, dtype=np.float64).reshape(-1)
            wz = _weights_1d(zs, quadrature)
            ZZ, YY, XX = np.meshgrid(zs, ys, xs, indexing="ij")  # (nz, ny, nx)
            WW = wz[:, None, None] * wy[None, :, None] * wx[None, None, :]
            pts_nd = np.column_stack([XX.ravel(), YY.ravel(), ZZ.ravel()])
            qw = WW.ravel()
            grid_shape = (int(zs.size), int(ys.size), int(xs.size))
        else:
            XX, YY = np.meshgrid(xs, ys, indexing="xy")  # (ny, nx)
            WW = np.outer(wy, wx)  # (ny, nx)
            pts_nd = np.column_stack([XX.ravel(), YY.ravel()])
            qw = WW.ravel()
            grid_shape = (int(ys.size), int(xs.size))
    else:
        assert points is not None
        pts_arr = np.asarray(points, dtype=np.float64)
        if pts_arr.ndim == 1:
            pts_arr = pts_arr.reshape(1, -1)
        if pts_arr.shape[1] not in (2, 3):
            raise ValueError(f"Expected points of shape (N_p, 2) or (N_p, 3), got {pts_arr.shape}.")
        if dim is not None:
            use_3d = int(dim) == 3
        else:
            use_3d = pts_arr.shape[1] == 3 and bool(np.any(pts_arr[:, 2] != 0.0))
        if use_3d:
            if pts_arr.shape[1] == 3:
                pts_nd = np.ascontiguousarray(pts_arr, dtype=np.float64)
            else:
                pts_nd = np.column_stack([pts_arr, np.zeros(pts_arr.shape[0], dtype=np.float64)])
        else:
            pts_nd = np.ascontiguousarray(pts_arr[:, :2], dtype=np.float64)
        if quad_weights is None:
            qw = np.ones(pts_nd.shape[0], dtype=np.float64)
        else:
            qw = np.asarray(quad_weights, dtype=np.float64).reshape(-1)

    dists: np.ndarray | None = None
    if distance_fn is not None:
        dists = np.asarray(distance_fn(pts_nd), dtype=np.float64).reshape(-1)
        if dists.size != pts_nd.shape[0]:
            raise ValueError(
                f"distance_fn returned {dists.size} distances for {pts_nd.shape[0]} points."
            )
        inside = dists <= float(r) + float(dist_tol)
        if mask_by_distance:
            if not np.any(inside):
                raise ValueError(f"Zero collar points satisfy d_g(p, Gamma) <= r={r}.")
            if not np.all(inside):
                pts_nd = pts_nd[inside]
                qw = qw[inside]
                dists = dists[inside]
                grid_shape = None
        elif not np.all(inside):
            max_d = float(np.max(dists))
            raise ValueError(
                f"Collar grid contains points outside M(Gamma, r={r}): max d_g = {max_d:.6f}."
            )

    if pde_form == "divergence":
        dvw = qw.copy()
    elif pde_form == "non_divergence":
        pts_3xN = np.zeros((3, pts_nd.shape[0]), dtype=np.float64)
        pts_3xN[0, :] = pts_nd[:, 0]
        pts_3xN[1, :] = pts_nd[:, 1]
        if pts_nd.shape[1] == 3:
            pts_3xN[2, :] = pts_nd[:, 2]
        c_vals = eval_speed_at_points(c, pts_3xN, domain=domain)
        if np.any(c_vals <= 0.0):
            raise ValueError("Wave speed c must be strictly positive on collar grid.")
        dvw = qw / (c_vals * c_vals)
    else:
        raise ValueError(
            f"Unsupported pde_form {pde_form!r}; expected 'divergence' or 'non_divergence'."
        )

    return CollarGrid(
        points=pts_nd,
        quad_weights=qw,
        dV_weights=dvw,
        r=float(r),
        pde_form=pde_form,
        grid_shape=grid_shape,
        distances=dists,
    )


def build_annular_collar_grid(
    *,
    radius_outer: float = 1.0,
    r: float = 0.35,
    n_rho: int = 12,
    n_theta: int = 96,
    center: tuple[float, float] = (0.0, 0.0),
    c: SpatialSourceLike = 1.0,
    pde_form: Literal["divergence", "non_divergence"] = "divergence",
    rho_min: float | None = None,
    rho_max: float | None = None,
    quadrature: str = "trapezoidal",
    distance_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    dist_tol: float = 1e-6,
    domain: dmesh.Mesh | None = None,
) -> CollarGrid:
    """Construct a polar ``CollarGrid`` on an annular collar ``rho in [rho_min, rho_max]`` inside a disk.

    Uses periodic uniform angular sampling ``theta_k = 2*pi*k / n_theta`` (exact spectral
    trapezoidal weights ``2*pi / n_theta``) and radial quadrature ``w_rho`` with polar Jacobian
    ``rho * drho * dtheta`` so ``grid_shape == (n_rho, n_theta)``.
    """
    R = float(radius_outer)
    r_val = float(r)
    if R <= 0.0 or r_val <= 0.0:
        raise ValueError(f"radius_outer and r must be positive, got {radius_outer}, {r}.")
    if int(n_rho) < 2 or int(n_theta) < 4:
        raise ValueError(f"Require n_rho >= 2 and n_theta >= 4, got {n_rho}, {n_theta}.")

    r_lo = (R - r_val) if rho_min is None else float(rho_min)
    r_hi = R if rho_max is None else float(rho_max)
    if not (0.0 < r_lo < r_hi <= R + 1e-12):
        raise ValueError(
            f"Require 0 < rho_min < rho_max <= radius_outer ({R}), got [{r_lo}, {r_hi}]."
        )

    cx, cy = float(center[0]), float(center[1])
    rhos = np.linspace(r_lo, r_hi, int(n_rho), dtype=np.float64)
    thetas = np.arange(int(n_theta), dtype=np.float64) * (2.0 * math.pi / float(n_theta))
    w_rho = _weights_1d(rhos, quadrature)
    w_theta = np.full(int(n_theta), 2.0 * math.pi / float(n_theta), dtype=np.float64)

    RR, TT = np.meshgrid(rhos, thetas, indexing="ij")  # (n_rho, n_theta)
    XX = cx + RR * np.cos(TT)
    YY = cy + RR * np.sin(TT)
    WW = np.outer(w_rho * rhos, w_theta)  # polar Jacobian rho * drho * dtheta

    pts_2d = np.column_stack([XX.ravel(), YY.ravel()])
    qw = WW.ravel()
    cg = build_collar_grid(
        r=r_val,
        c=c,
        pde_form=pde_form,
        points=pts_2d,
        quad_weights=qw,
        distance_fn=distance_fn,
        mask_by_distance=False,
        dist_tol=dist_tol,
        domain=domain,
    )
    return CollarGrid(
        points=cg.points,
        quad_weights=cg.quad_weights,
        dV_weights=cg.dV_weights,
        r=cg.r,
        pde_form=cg.pde_form,
        grid_shape=(int(n_rho), int(n_theta)),
        distances=cg.distances,
    )


def build_point_eval_matrix(
    domain: dmesh.Mesh,
    V_fem: fem.FunctionSpace,
    points: np.ndarray,
    *,
    tol: float = 1e-8,
    max_fallback_candidates: int = 12,
) -> sp.csr_matrix:
    """Build sparse FEM point-evaluation matrix ``E`` of shape ``(N_p, N_fem)`` such that ``(E @ u)[k] = u_h(p_k)``.

    Uses ``dolfinx.geometry.bb_tree`` + ``compute_collisions_points`` + ``compute_colliding_cells``
    for fast interior lookup, with a nearest-cell clamped pullback fallback for points lying on
    domain boundaries up to floating-point rounding ``tol``. Raises ``ValueError`` if any point
    lies outside ``domain`` by more than ``tol``.
    """
    tdim = domain.topology.dim
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    if pts.shape[0] == 0:
        n_fem = int(V_fem.dofmap.index_map.size_local * V_fem.dofmap.index_map_bs)
        return sp.csr_matrix((0, n_fem), dtype=np.float64)
    if pts.shape[1] == 2:
        pts_3d = np.column_stack([pts, np.zeros(pts.shape[0], dtype=np.float64)])
    elif pts.shape[1] == 3:
        pts_3d = np.ascontiguousarray(pts, dtype=np.float64)
    else:
        raise ValueError(f"Expected points of shape (N_p, 2) or (N_p, 3), got {pts.shape}.")

    n_pts = int(pts_3d.shape[0])
    n_fem = int(V_fem.dofmap.index_map.size_local * V_fem.dofmap.index_map_bs)
    n_cells = int(domain.topology.index_map(tdim).size_local)

    cmap = _geometry_cmap(domain)
    gdofs = _geometry_dofmap(domain)[:n_cells]
    x_geom = domain.geometry.x
    basix_el = V_fem.element.basix_element
    dofmap = V_fem.dofmap

    pts_geom = np.ascontiguousarray(pts_3d, dtype=x_geom.dtype)
    tree = dgeom.bb_tree(domain, tdim)
    cands = dgeom.compute_collisions_points(tree, pts_geom)
    coll = dgeom.compute_colliding_cells(domain, cands, pts_geom)

    # Lazily build KD-tree on cell corner centroids only if a boundary point misses bb_tree
    cell_name = domain.topology.cell_name()
    n_corners = 4 if cell_name == "quadrilateral" else (8 if cell_name == "hexahedron" else tdim + 1)
    kd_tree: cKDTree | None = None

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    for k in range(n_pts):
        pt = pts_3d[k]
        links = coll.links(k)
        if len(links) > 0:
            cell_idx = int(links[0])
            cell_coords = x_geom[gdofs[cell_idx]]
            xi = np.asarray(cmap.pull_back(pt.reshape(1, 3), cell_coords), dtype=np.float64)
            xi = xi.reshape(1, -1)[:, :tdim]
        else:
            if kd_tree is None:
                centroids = np.mean(x_geom[gdofs[:, :n_corners]], axis=1)
                kd_tree = cKDTree(centroids)
            k_q = min(int(max_fallback_candidates), n_cells)
            _, cand_cells = kd_tree.query(pt, k=k_q)
            cand_arr = np.atleast_1d(cand_cells)
            best_cell = -1
            best_xi = np.zeros(tdim, dtype=np.float64)
            best_dist = float("inf")
            for c_raw in cand_arr:
                c_i = int(c_raw)
                c_coords = x_geom[gdofs[c_i]]
                xi_raw = np.asarray(cmap.pull_back(pt.reshape(1, 3), c_coords), dtype=np.float64).reshape(-1)
                xi_proj = _project_to_ref_cell(xi_raw[:tdim], cell_name)
                x_pf = np.asarray(cmap.push_forward(xi_proj.reshape(1, -1), c_coords), dtype=np.float64)[0]
                d_err = float(np.linalg.norm(x_pf - pt))
                if d_err < best_dist:
                    best_dist = d_err
                    best_cell = c_i
                    best_xi = xi_proj
                    if best_dist <= 1e-13:
                        break
            if best_cell < 0 or best_dist > float(tol):
                raise ValueError(
                    f"Point {k} at {pt[:tdim].tolist()} lies outside mesh domain "
                    f"(closest distance {best_dist:.3e} > tol={tol:.3e})."
                )
            cell_idx = best_cell
            xi = best_xi.reshape(1, tdim)

        phi = basix_el.tabulate(0, xi)[0, 0, :, 0]
        cell_dofs = dofmap.cell_dofs(cell_idx)
        for p_loc, p_glob in enumerate(cell_dofs):
            p_int = int(p_glob)
            if p_int < n_fem:
                v = float(phi[p_loc])
                if abs(v) > 1e-15:
                    rows.append(k)
                    cols.append(p_int)
                    vals.append(v)

    return sp.csr_matrix(
        (
            np.asarray(vals, dtype=np.float64),
            (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32)),
        ),
        shape=(n_pts, n_fem),
        dtype=np.float64,
    )
