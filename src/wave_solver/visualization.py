"""ParaView-free visualization utilities for 1D, 2D, and 3D FEniCSx wave solutions."""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys
from typing import Any, Sequence

import matplotlib

if "matplotlib.pyplot" not in sys.modules and not os.environ.get("MPLBACKEND"):
    matplotlib.use("Agg")

import basix
from dolfinx import fem, geometry, mesh as dmesh
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

from wave_solver.config import SolutionHistory
from wave_solver.meshing import compute_cell_midpoints, compute_cfl_diagnostics
from wave_solver.sources import SpatialSourceLike, create_lagrange_space

__all__ = [
    "plot_snapshot_2d",
    "plot_snapshots_grid_2d",
    "animate_2d",
    "plot_adaptive_mesh_diagnostics",
    "plot_snapshot_1d",
    "plot_spacetime_1d",
    "evaluate_on_points",
    "plot_slice_3d",
    "plot_pyvista_3d",
]


def _geometry_dofmap(mesh: dmesh.Mesh) -> np.ndarray:
    """Return cell-to-geometry-node connectivity across DOLFINx 0.9–0.11+."""
    if hasattr(mesh.geometry, "dofmaps"):
        return np.asarray(mesh.geometry.dofmaps[0])
    return np.asarray(mesh.geometry.dofmap)


def _geometry_cmap(mesh: dmesh.Mesh) -> Any:
    """Return the mesh coordinate element across DOLFINx 0.9–0.11+."""
    if hasattr(mesh.geometry, "cmaps"):
        return mesh.geometry.cmaps[0]
    return mesh.geometry.cmap


def _geometry_degree(mesh: dmesh.Mesh) -> int:
    """Return polynomial degree of the mesh geometry coordinate map."""
    cmap = _geometry_cmap(mesh)
    return int(getattr(cmap, "degree", 1))


def _fe_degree(V: fem.FunctionSpace) -> int:
    """Return polynomial degree of ``V`` (defaults to 1 if unavailable)."""
    basix_el = getattr(V.element, "basix_element", None)
    if basix_el is not None and getattr(basix_el, "degree", None) is not None:
        return int(basix_el.degree)
    return 1


def _infer_space(
    mesh: dmesh.Mesh,
    V: fem.FunctionSpace | None,
    history: SolutionHistory | None = None,
) -> fem.FunctionSpace:
    """Return ``V`` if provided, else infer a Lagrange space from ``history.metadata``."""
    if V is not None:
        return V
    if history is not None:
        meta = getattr(history, "metadata", None) or {}
        deg = int(meta.get("degree", 1))
        variant = str(meta.get("lagrange_variant", "auto"))
        return create_lagrange_space(mesh, deg, lagrange_variant=variant)
    return fem.functionspace(mesh, ("Lagrange", 1))


def _is_scalar_cg1(V: fem.FunctionSpace, tdim: int) -> bool:
    """Check whether ``V`` is a scalar continuous Lagrange P1 space on a simplex mesh."""
    if V.dofmap.bs != 1:
        return False
    dof_list = np.asarray(V.dofmap.list)
    if dof_list.ndim != 2 or dof_list.shape[1] != tdim + 1:
        return False
    basix_el = getattr(V.element, "basix_element", None)
    if basix_el is not None:
        if getattr(basix_el, "degree", None) != 1:
            return False
        if getattr(basix_el, "discontinuous", False):
            return False
    return True


def _resolve_subdivide(
    mesh: dmesh.Mesh,
    V: fem.FunctionSpace,
    subdivide: int | None,
) -> tuple[bool, int]:
    """Decide whether to use high-order sub-triangulation and its subdivision level ``m``.

    Returns ``(use_subtri, m)``:
    - ``subdivide is None``: fast CG1 triangulation when ``V`` is scalar CG1 and geometry
      degree is 1; otherwise sub-triangulation with ``m = max(fe_degree, geom_degree, 1)``.
    - ``subdivide == 1``: downsample to CG1 triangulation.
    - ``subdivide >= 2``: always sub-triangulate with ``m = subdivide``.
    """
    if subdivide is not None:
        m = int(subdivide)
        if m < 1:
            raise ValueError(f"subdivide must be >= 1, got {subdivide}")
        if m == 1:
            return False, 1
        return True, m

    geom_deg = _geometry_degree(mesh)
    if _is_scalar_cg1(V, tdim=2) and geom_deg == 1:
        return False, 1
    return True, max(_fe_degree(V), geom_deg, 1)


def _reference_triangle_subdivision(m: int) -> tuple[np.ndarray, np.ndarray]:
    """Build a uniform barycentric lattice and positively oriented sub-triangles on the reference triangle.

    Returns ``(ref_pts, ref_tris)`` with shapes ``((m + 1) * (m + 2) // 2, 2)`` and ``(m * m, 3)``.
    """
    if m < 1:
        raise ValueError(f"subdivide must be >= 1, got {m}")
    pts: list[tuple[float, float]] = []
    idx: dict[tuple[int, int], int] = {}
    k = 0
    for j in range(m + 1):
        for i in range(m - j + 1):
            pts.append((i / m, j / m))
            idx[(i, j)] = k
            k += 1

    tris: list[tuple[int, int, int]] = []
    for j in range(m):
        for i in range(m - j):
            tris.append((idx[(i, j)], idx[(i + 1, j)], idx[(i, j + 1)]))
            if i < m - 1 - j:
                tris.append((idx[(i + 1, j)], idx[(i + 1, j + 1)], idx[(i, j + 1)]))

    return np.asarray(pts, dtype=np.float64), np.asarray(tris, dtype=np.int32)


def _reference_triangle_edge_indices(m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return reference lattice point indices along the 3 edges of a subdivision of order ``m``."""
    row_starts = [j * (m + 1) - j * (j - 1) // 2 for j in range(m + 1)]
    e0 = np.arange(m + 1, dtype=np.intp)
    e1 = np.array([row_starts[j] + (m - j) for j in range(m + 1)], dtype=np.intp)
    e2 = np.array([row_starts[j] for j in range(m, -1, -1)], dtype=np.intp)
    return e0, e1, e2


def _push_forward_reference_points_2d(
    mesh: dmesh.Mesh,
    ref_pts: np.ndarray,
) -> np.ndarray:
    """Evaluate physical ``(x, y)`` coordinates of ``ref_pts`` on every local 2D cell.

    Returns an array of shape ``(n_cells, n_ref, 2)`` using the mesh coordinate map so
    curved isoparametric elements (``mesh_order >= 2``) are mapped smoothly.
    """
    n_cells = mesh.topology.index_map(2).size_local
    n_ref = ref_pts.shape[0]
    if n_cells == 0:
        return np.empty((0, n_ref, 2), dtype=np.float64)

    cmap = _geometry_cmap(mesh)
    geom_dofmap = _geometry_dofmap(mesh)[:n_cells]
    cell_coords_2d = np.asarray(mesh.geometry.x[geom_dofmap, :2], dtype=np.float64)
    n_geom_dofs = geom_dofmap.shape[1]

    phi_g: np.ndarray | None = None
    if hasattr(cmap, "tabulate"):
        tab = np.asarray(cmap.tabulate(0, ref_pts), dtype=np.float64)
        if tab.ndim == 4 and tab.shape[1] == n_ref and tab.shape[2] == n_geom_dofs:
            phi_g = tab[0, :, :, 0]
    if phi_g is None:
        try:
            raw_variant = getattr(cmap, "variant", basix.LagrangeVariant.equispaced)
            variant = (
                basix.LagrangeVariant(raw_variant)
                if isinstance(raw_variant, int)
                else raw_variant
            )
            geom_be = basix.create_element(
                basix.ElementFamily.P,
                mesh.basix_cell(),
                int(cmap.degree),
                variant,
            )
            tab = np.asarray(geom_be.tabulate(0, ref_pts), dtype=np.float64)
            if tab.ndim == 4 and tab.shape[1] == n_ref and tab.shape[2] == n_geom_dofs:
                phi_g = tab[0, :, :, 0]
        except Exception:
            phi_g = None

    if phi_g is not None:
        return np.einsum("rk,ckd->crd", phi_g, cell_coords_2d)

    # Generic fallback via CoordinateElement.push_forward
    cell_coords_full = np.asarray(mesh.geometry.x[geom_dofmap], dtype=np.float64)
    out = np.empty((n_cells, n_ref, 2), dtype=np.float64)
    for c in range(n_cells):
        out[c] = cmap.push_forward(ref_pts, cell_coords_full[c])[:, :2]
    return out


def _build_subtriangulation_and_eval_matrix(
    mesh: dmesh.Mesh,
    V: fem.FunctionSpace,
    subdivide: int,
) -> tuple[mtri.Triangulation, np.ndarray, np.ndarray, np.ndarray]:
    """Build a 2D sub-triangulation, FE basis evaluation matrix, cell DOF map, and coarse edges.

    Returns ``(tri, phi_fe, dofmap_cells, edge_segments)`` where:
    - ``tri`` is a Matplotlib ``Triangulation`` of ``n_cells * subdivide**2`` sub-triangles
      following the curved mesh coordinate map;
    - ``phi_fe`` has shape ``(n_ref, n_local_dofs)`` so evaluating any synchronized DOF array
      ``arr`` at all sub-nodes is ``(arr[dofmap_cells] @ phi_fe.T).ravel()``;
    - ``dofmap_cells`` has shape ``(n_cells, n_local_dofs)``;
    - ``edge_segments`` has shape ``(n_unique_edges, subdivide + 1, 2)`` containing unique
      curved element edges for clean ``show_mesh=True`` overlays.
    """
    if V.dofmap.bs != 1:
        raise ValueError(f"2D scalar plotting requires block size 1, got bs={V.dofmap.bs}")
    basix_el = getattr(V.element, "basix_element", None)
    if basix_el is None:
        raise ValueError("Cannot sub-triangulate a FunctionSpace without a Basix element.")

    ref_pts, ref_tris = _reference_triangle_subdivision(subdivide)
    n_cells = mesh.topology.index_map(2).size_local
    n_ref = ref_pts.shape[0]

    phys_xy = _push_forward_reference_points_2d(mesh, ref_pts)  # (n_cells, n_ref, 2)
    x_sub = phys_xy[:, :, 0].ravel()
    y_sub = phys_xy[:, :, 1].ravel()

    offsets = (np.arange(n_cells, dtype=np.int32) * n_ref)[:, None, None]
    global_tris = (ref_tris[None, :, :] + offsets).reshape(-1, 3)
    tri = mtri.Triangulation(x_sub, y_sub, global_tris)

    phi_fe = np.asarray(basix_el.tabulate(0, ref_pts)[0, :, :, 0], dtype=np.float64)
    dofmap_cells = np.asarray(V.dofmap.list[:n_cells], dtype=np.intp)

    # Deduplicated curved element edges sampled at (subdivide + 1) points along each edge
    if n_cells > 0:
        e0_idx, e1_idx, e2_idx = _reference_triangle_edge_indices(subdivide)
        corners = _geometry_dofmap(mesh)[:n_cells, :3]
        pairs = np.vstack(
            [
                np.column_stack([corners[:, 0], corners[:, 1]]),
                np.column_stack([corners[:, 1], corners[:, 2]]),
                np.column_stack([corners[:, 2], corners[:, 0]]),
            ]
        )
        pairs.sort(axis=1)
        _, unique_edge_idx = np.unique(pairs, axis=0, return_index=True)
        all_edges = np.concatenate(
            [
                phys_xy[:, e0_idx, :],
                phys_xy[:, e1_idx, :],
                phys_xy[:, e2_idx, :],
            ],
            axis=0,
        )
        edge_segments = np.ascontiguousarray(all_edges[unique_edge_idx], dtype=np.float64)
    else:
        edge_segments = np.empty((0, subdivide + 1, 2), dtype=np.float64)

    return tri, phi_fe, dofmap_cells, edge_segments


def _sync_dof_array(
    V_in: fem.FunctionSpace,
    values: fem.Function | np.ndarray,
    tmp_fn: fem.Function | None = None,
) -> np.ndarray:
    """Return a real float64 DOF array with ghost entries synchronized."""
    if isinstance(values, fem.Function):
        if values.function_space.dofmap.index_map.num_ghosts > 0:
            values.x.scatter_forward()
        return np.asarray(np.real(values.x.array), dtype=np.float64)

    arr = np.asarray(np.real(values), dtype=np.float64).reshape(-1)
    n_owned = V_in.dofmap.index_map.size_local
    n_ghosts = V_in.dofmap.index_map.num_ghosts
    n_total = n_owned + n_ghosts
    if arr.shape[0] == n_total:
        return arr
    if arr.shape[0] == n_owned:
        if n_ghosts > 0:
            fn = tmp_fn if tmp_fn is not None else fem.Function(V_in)
            fn.x.array[:n_owned] = arr
            fn.x.scatter_forward()
            return np.asarray(np.real(fn.x.array), dtype=np.float64)
        return arr
    raise ValueError(
        f"Array length {arr.shape[0]} does not match FunctionSpace DOF count "
        f"(owned={n_owned}, total={n_total})."
    )


def _overlay_mesh(
    ax: Axes,
    tri: mtri.Triangulation,
    edge_segments: np.ndarray | None,
) -> None:
    """Overlay actual mesh element edges (straight via ``triplot`` or curved via ``LineCollection``)."""
    if edge_segments is None:
        ax.triplot(tri, color="k", linewidth=0.25, alpha=0.35)
    elif edge_segments.shape[0] > 0:
        lc = LineCollection(edge_segments, colors="k", linewidths=0.25, alpha=0.35)
        ax.add_collection(lc)


def _cg1_triangulation_from_space(mesh: dmesh.Mesh, V1: fem.FunctionSpace) -> mtri.Triangulation:
    """Build a Matplotlib ``Triangulation`` directly in CG1 DOF-coordinate space.

    In DOLFINx, DOF indices of a CG1 ``FunctionSpace`` do not generally match the row
    ordering of ``mesh.geometry.x``. Using ``V1.tabulate_dof_coordinates()`` together with
    ``V1.dofmap.list[:n_cells]`` guarantees exact correspondence between triangle vertices
    and nodal DOF arrays on arbitrary built-in, Gmsh, or partitioned meshes.
    """
    n_cells = mesh.topology.index_map(2).size_local
    dof_coords = V1.tabulate_dof_coordinates()
    triangles = np.asarray(V1.dofmap.list[:n_cells], dtype=np.int32).reshape(n_cells, 3)
    return mtri.Triangulation(dof_coords[:, 0], dof_coords[:, 1], triangles)


def _extract_vertex_values_and_triangulation(
    mesh: dmesh.Mesh,
    values: fem.Function | np.ndarray,
    V: fem.FunctionSpace | None = None,
    subdivide: int | None = None,
) -> tuple[mtri.Triangulation, np.ndarray, np.ndarray | None]:
    """Extract a 2D ``Triangulation``, aligned nodal values, and optional coarse mesh edges.

    Handles both ``dolfinx.fem.Function`` and 1D NumPy DOF arrays. Automatically uses
    high-order curved sub-triangulation for ``degree >= 2`` elements or ``mesh_order >= 2``
    meshes unless ``subdivide=1`` is explicitly requested.
    """
    if mesh.topology.dim != 2:
        raise ValueError(f"2D plotting requires a 2D mesh, got topological dim {mesh.topology.dim}")

    if isinstance(values, fem.Function):
        V_in = values.function_space
    else:
        V_in = V if V is not None else fem.functionspace(mesh, ("Lagrange", 1))

    use_subtri, m = _resolve_subdivide(mesh, V_in, subdivide)
    if use_subtri:
        arr = _sync_dof_array(V_in, values)
        tri, phi_fe, dofmap_cells, edge_segments = _build_subtriangulation_and_eval_matrix(
            mesh, V_in, m
        )
        vals = (arr[dofmap_cells] @ phi_fe.T).ravel()
        return tri, vals, edge_segments

    # Fast straight CG1 triangulation path (or explicit subdivide=1 downsampling)
    if isinstance(values, fem.Function):
        if _is_scalar_cg1(V_in, tdim=2):
            V1 = V_in
            vals = _sync_dof_array(V1, values)
        else:
            V1 = fem.functionspace(mesh, ("Lagrange", 1))
            u1 = fem.Function(V1)
            u1.interpolate(values)
            u1.x.scatter_forward()
            vals = np.asarray(np.real(u1.x.array), dtype=np.float64)
    else:
        arr = _sync_dof_array(V_in, values)
        if _is_scalar_cg1(V_in, tdim=2):
            V1 = V_in
            vals = arr
        else:
            fn = fem.Function(V_in)
            fn.x.array[:] = arr
            V1 = fem.functionspace(mesh, ("Lagrange", 1))
            u1 = fem.Function(V1)
            u1.interpolate(fn)
            u1.x.scatter_forward()
            vals = np.asarray(np.real(u1.x.array), dtype=np.float64)

    tri = _cg1_triangulation_from_space(mesh, V1)
    n_verts = tri.x.shape[0]
    return tri, vals[:n_verts], None


def _prepare_history_frames_2d(
    mesh: dmesh.Mesh,
    history: SolutionHistory,
    indices: Sequence[int],
    V: fem.FunctionSpace | None = None,
    subdivide: int | None = None,
) -> tuple[mtri.Triangulation, list[np.ndarray], np.ndarray | None]:
    """Convert selected 2D snapshots into aligned vertex arrays reusing one triangulation."""
    if mesh.topology.dim != 2:
        raise ValueError(f"2D plotting requires a 2D mesh, got topological dim {mesh.topology.dim}")

    V_in = _infer_space(mesh, V, history=history)
    use_subtri, m = _resolve_subdivide(mesh, V_in, subdivide)

    if use_subtri:
        tri, phi_fe, dofmap_cells, edge_segments = _build_subtriangulation_and_eval_matrix(
            mesh, V_in, m
        )
        tmp_fn = fem.Function(V_in) if V_in.dofmap.index_map.num_ghosts > 0 else None
        frames: list[np.ndarray] = []
        for idx in indices:
            arr = _sync_dof_array(V_in, history.u_snapshots[idx], tmp_fn=tmp_fn)
            frames.append((arr[dofmap_cells] @ phi_fe.T).ravel())
        return tri, frames, edge_segments

    if _is_scalar_cg1(V_in, tdim=2):
        V1 = V_in
        tri = _cg1_triangulation_from_space(mesh, V1)
        n_verts = tri.x.shape[0]
        tmp_fn = fem.Function(V1) if V1.dofmap.index_map.num_ghosts > 0 else None

        frames = []
        for idx in indices:
            arr = _sync_dof_array(V1, history.u_snapshots[idx], tmp_fn=tmp_fn)
            frames.append(arr[:n_verts].copy())
        return tri, frames, None

    # Explicit subdivide=1 on higher-order or non-CG1 space: interpolate onto CG1
    V1 = fem.functionspace(mesh, ("Lagrange", 1))
    tri = _cg1_triangulation_from_space(mesh, V1)
    n_verts = tri.x.shape[0]
    fn_src = fem.Function(V_in)
    fn_dst = fem.Function(V1)

    frames = []
    for idx in indices:
        arr = _sync_dof_array(V_in, history.u_snapshots[idx], tmp_fn=fn_src)
        fn_src.x.array[:] = arr
        fn_dst.interpolate(fn_src)
        fn_dst.x.scatter_forward()
        frames.append(np.asarray(np.real(fn_dst.x.array[:n_verts]), dtype=np.float64).copy())
    return tri, frames, None


def _extract_1d_coordinates_and_values(
    mesh: dmesh.Mesh,
    values: fem.Function | np.ndarray,
    V: fem.FunctionSpace | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted 1D DOF x-coordinates and corresponding scalar values."""
    if mesh.topology.dim != 1:
        raise ValueError(f"1D plotting requires a 1D mesh, got topological dim {mesh.topology.dim}")

    if isinstance(values, fem.Function):
        V_use = values.function_space
        n_dofs = V_use.dofmap.index_map.size_local
        arr = np.asarray(np.real(values.x.array[:n_dofs]), dtype=np.float64)
    else:
        arr = np.asarray(np.real(values), dtype=np.float64).reshape(-1)
        V_use = V if V is not None else fem.functionspace(mesh, ("Lagrange", 1))
        n_dofs = V_use.dofmap.index_map.size_local
        if arr.shape[0] < n_dofs:
            raise ValueError(
                f"Array length {arr.shape[0]} is smaller than local DOF count {n_dofs}."
            )
        arr = arr[:n_dofs]

    x_coords = np.asarray(V_use.tabulate_dof_coordinates()[:n_dofs, 0], dtype=np.float64)
    order = np.argsort(x_coords)
    return x_coords[order], arr[order]


def _compute_color_limits(
    arrays: Sequence[np.ndarray],
    symmetric_clim: bool,
) -> tuple[float, float]:
    """Compute non-degenerate ``(vmin, vmax)`` limits across one or more value arrays."""
    stacked = np.concatenate([np.asarray(a, dtype=np.float64).ravel() for a in arrays])
    finite = stacked[np.isfinite(stacked)]
    if finite.size == 0:
        return -1.0, 1.0
    if symmetric_clim:
        max_abs = float(np.max(np.abs(finite)))
        if max_abs <= 1e-15:
            max_abs = 1.0
        return -max_abs, max_abs
    vmin = float(np.min(finite))
    vmax = float(np.max(finite))
    if vmax - vmin <= 1e-15:
        pad = max(abs(vmin) * 1e-3, 1.0)
        return vmin - pad, vmax + pad
    return vmin, vmax


def _safe_tripcolor(
    ax: Axes,
    tri: mtri.Triangulation,
    vals: np.ndarray,
    cmap: str,
    vmin: float | None,
    vmax: float | None,
) -> tuple[Any, str]:
    """Call ``tripcolor`` with Gouraud shading, falling back to flat shading if degenerate."""
    try:
        tpc = ax.tripcolor(tri, vals, shading="gouraud", cmap=cmap, vmin=vmin, vmax=vmax)
        return tpc, "gouraud"
    except ValueError:
        face_vals = vals[tri.triangles].mean(axis=1)
        tpc = ax.tripcolor(tri, facecolors=face_vals, shading="flat", cmap=cmap, vmin=vmin, vmax=vmax)
        return tpc, "flat"


def _save_figure(fig: Figure, save_path: str | Path | None, dpi: int = 150) -> None:
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")


def plot_snapshot_2d(
    mesh: dmesh.Mesh,
    values: fem.Function | np.ndarray,
    ax: Axes | None = None,
    show_mesh: bool = False,
    cmap: str = "RdBu_r",
    vmin: float | None = None,
    vmax: float | None = None,
    title: str | None = None,
    colorbar: bool = True,
    save_path: str | Path | None = None,
    V: fem.FunctionSpace | None = None,
    subdivide: int | None = None,
) -> Figure:
    """Plot a single 2D scalar wave field snapshot using Matplotlib ``tripcolor``."""
    tri, vals, edge_segments = _extract_vertex_values_and_triangulation(
        mesh, values, V=V, subdivide=subdivide
    )

    if ax is None:
        dx = float(np.ptp(tri.x)) or 1.0
        dy = float(np.ptp(tri.y)) or 1.0
        aspect = dx / dy
        fig_w = 6.5
        fig_h = float(np.clip(fig_w / max(aspect, 0.35), 3.2, 6.5))
        fig, ax = plt.subplots(figsize=(fig_w, fig_h), constrained_layout=True)
    else:
        fig = ax.figure

    tpc, _ = _safe_tripcolor(ax, tri, vals, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    if show_mesh:
        _overlay_mesh(ax, tri, edge_segments)
    if title is not None:
        ax.set_title(title)
    if colorbar:
        fig.colorbar(tpc, ax=ax, shrink=0.85)

    _save_figure(fig, save_path, dpi=150)
    return fig


def plot_snapshots_grid_2d(
    mesh: dmesh.Mesh,
    history: SolutionHistory,
    indices: Sequence[int] | None = None,
    ncols: int = 4,
    show_mesh: bool = False,
    cmap: str = "RdBu_r",
    symmetric_clim: bool = True,
    save_path: str | Path | None = None,
    V: fem.FunctionSpace | None = None,
    subdivide: int | None = None,
) -> Figure:
    """Plot a grid of 2D snapshots with shared color limits and a single colorbar."""
    n_snaps = len(history.times)
    if n_snaps == 0:
        raise ValueError("SolutionHistory contains no snapshots.")

    if indices is None:
        n_show = min(8, n_snaps)
        sel_indices = np.unique(np.linspace(0, n_snaps - 1, n_show, dtype=int)).tolist()
    else:
        sel_indices = [int(i) for i in indices]
        if len(sel_indices) == 0:
            raise ValueError("indices must contain at least one snapshot index.")

    tri, frames, edge_segments = _prepare_history_frames_2d(
        mesh, history, sel_indices, V=V, subdivide=subdivide
    )
    vmin, vmax = _compute_color_limits(frames, symmetric_clim=symmetric_clim)

    n_panels = len(sel_indices)
    ncols_eff = max(1, min(int(ncols), n_panels))
    nrows = math.ceil(n_panels / ncols_eff)

    dx = float(np.ptp(tri.x)) or 1.0
    dy = float(np.ptp(tri.y)) or 1.0
    ratio = dx / dy
    panel_w = 3.5
    panel_h = float(np.clip(panel_w / max(ratio, 0.35), 2.1, 4.0))
    fig, axes = plt.subplots(
        nrows,
        ncols_eff,
        figsize=(ncols_eff * panel_w + 0.9, nrows * panel_h + 0.4),
        constrained_layout=True,
        squeeze=False,
    )
    axes_flat = axes.ravel()

    last_tpc = None
    active_axes: list[Axes] = []
    for panel_i, (snap_idx, vals) in enumerate(zip(sel_indices, frames)):
        ax = axes_flat[panel_i]
        active_axes.append(ax)
        last_tpc, _ = _safe_tripcolor(ax, tri, vals, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_aspect("equal")
        if show_mesh:
            _overlay_mesh(ax, tri, edge_segments)
        ax.set_title(f"t = {float(history.times[snap_idx]):.4g}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    for unused_ax in axes_flat[n_panels:]:
        unused_ax.set_visible(False)

    if last_tpc is not None:
        fig.colorbar(last_tpc, ax=active_axes, shrink=0.85, pad=0.02)

    _save_figure(fig, save_path, dpi=150)
    return fig


def animate_2d(
    mesh: dmesh.Mesh,
    history: SolutionHistory,
    save_path: str | Path,
    fps: int = 20,
    show_mesh: bool = False,
    cmap: str = "RdBu_r",
    symmetric_clim: bool = True,
    title_prefix: str = "Wave field u",
    max_frames: int = 120,
    V: fem.FunctionSpace | None = None,
    subdivide: int | None = None,
) -> Path:
    """Create and save a 2D animation (GIF via Pillow or MP4 via ffmpeg)."""
    n_snaps = len(history.times)
    if n_snaps == 0:
        raise ValueError("SolutionHistory contains no snapshots.")

    if n_snaps > max_frames:
        frame_indices = np.unique(
            np.linspace(0, n_snaps - 1, max(1, int(max_frames)), dtype=int)
        ).tolist()
    else:
        frame_indices = list(range(n_snaps))

    tri, frames, edge_segments = _prepare_history_frames_2d(
        mesh, history, frame_indices, V=V, subdivide=subdivide
    )
    frame_times = [float(history.times[i]) for i in frame_indices]
    vmin, vmax = _compute_color_limits(frames, symmetric_clim=symmetric_clim)

    dx = float(np.ptp(tri.x)) or 1.0
    dy = float(np.ptp(tri.y)) or 1.0
    aspect = dx / dy
    fig_w = 6.8
    fig_h = float(np.clip(fig_w / max(aspect, 0.35), 3.4, 6.5))

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), constrained_layout=True)
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        tpc, shading = _safe_tripcolor(ax, tri, frames[0], cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        if show_mesh:
            _overlay_mesh(ax, tri, edge_segments)
        title_text = ax.set_title(f"{title_prefix} (t = {frame_times[0]:.4f})")
        fig.colorbar(tpc, ax=ax, shrink=0.85)

        def _update(frame_idx: int) -> tuple[Any, ...]:
            vals = frames[frame_idx]
            if shading == "gouraud":
                tpc.set_array(vals)
            else:
                tpc.set_array(vals[tri.triangles].mean(axis=1))
            title_text.set_text(f"{title_prefix} (t = {frame_times[frame_idx]:.4f})")
            return (tpc, title_text)

        anim = FuncAnimation(
            fig,
            _update,
            frames=len(frames),
            interval=1000.0 / max(fps, 1),
            blit=False,
        )

        suffix = out_path.suffix.lower()
        if suffix in {".mp4", ".mkv", ".mov"}:
            writer: Any = FFMpegWriter(fps=fps)
        else:
            writer = PillowWriter(fps=fps)

        anim.save(str(out_path), writer=writer, dpi=120)
    finally:
        plt.close(fig)

    return out_path


def plot_adaptive_mesh_diagnostics(
    mesh: dmesh.Mesh,
    c: SpatialSourceLike,
    dt: float,
    save_path: str | Path | None = None,
) -> Figure:
    """Visualize local wave speed ``c(x)``, mesh size ``h_K``, and local CFL ``c_K * dt / h_K``."""
    diag = compute_cfl_diagnostics(mesh, c, dt)
    tdim = mesh.topology.dim

    stats_text = (
        f"min  = {diag.cfl_min:.4f}\n"
        f"max  = {diag.cfl_max:.4f}\n"
        f"mean = {diag.cfl_mean:.4f}\n"
        f"max/min = {diag.uniformity_ratio:.2f}"
    )

    if tdim == 2:
        n_cells = mesh.topology.index_map(2).size_local
        geom_dofmap = _geometry_dofmap(mesh)[:n_cells, :3]
        tri = mtri.Triangulation(mesh.geometry.x[:, 0], mesh.geometry.x[:, 1], geom_dofmap)

        dx = float(np.ptp(tri.x)) or 1.0
        dy = float(np.ptp(tri.y)) or 1.0
        aspect = dx / dy
        panel_w = 4.6
        panel_h = float(np.clip(panel_w / max(aspect, 0.4), 2.8, 4.8))
        fig, axes = plt.subplots(1, 3, figsize=(3 * panel_w, panel_h + 0.5), constrained_layout=True)

        # Panel 1: wave speed c(x)
        tpc0 = axes[0].tripcolor(tri, facecolors=diag.cell_speeds, shading="flat", cmap="viridis")
        axes[0].set_aspect("equal")
        axes[0].set_title("Wave speed c(x)")
        axes[0].set_xlabel("x")
        axes[0].set_ylabel("y")
        fig.colorbar(tpc0, ax=axes[0], shrink=0.8)

        # Panel 2: mesh size h_K with mesh overlay
        tpc1 = axes[1].tripcolor(tri, facecolors=diag.cell_sizes, shading="flat", cmap="plasma")
        axes[1].triplot(tri, color="k", linewidth=0.25, alpha=0.4)
        axes[1].set_aspect("equal")
        axes[1].set_title(f"Adapted mesh & h_K ({n_cells} cells)")
        axes[1].set_xlabel("x")
        axes[1].set_ylabel("y")
        fig.colorbar(tpc1, ax=axes[1], shrink=0.8)

        # Panel 3: local CFL field + summary stats box
        tpc2 = axes[2].tripcolor(tri, facecolors=diag.local_cfl, shading="flat", cmap="inferno")
        axes[2].set_aspect("equal")
        axes[2].set_title(f"Local CFL (dt = {dt:.4g})")
        axes[2].set_xlabel("x")
        axes[2].set_ylabel("y")
        fig.colorbar(tpc2, ax=axes[2], shrink=0.8)
        axes[2].text(
            0.03,
            0.97,
            stats_text,
            transform=axes[2].transAxes,
            va="top",
            ha="left",
            fontsize=8.5,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.85, edgecolor="0.4"),
        )
    elif tdim == 1:
        mid_x = compute_cell_midpoints(mesh)[0]
        order = np.argsort(mid_x)
        x_sorted = mid_x[order]

        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)

        # Panel 1: c(x) and h_K on twin y-axes
        ax_c = axes[0]
        ax_h = ax_c.twinx()
        l1 = ax_c.plot(x_sorted, diag.cell_speeds[order], color="tab:blue", linewidth=1.8, label="c(x)")
        l2 = ax_h.plot(
            x_sorted,
            diag.cell_sizes[order],
            color="tab:orange",
            linestyle="--",
            linewidth=1.6,
            label="h_K",
        )
        ax_c.set_xlabel("x")
        ax_c.set_ylabel("Wave speed c(x)", color="tab:blue")
        ax_h.set_ylabel("Cell size h_K", color="tab:orange")
        ax_c.set_title("Wave speed & local mesh size")
        ax_c.grid(True, alpha=0.3)
        lines = l1 + l2
        ax_c.legend(lines, [ln.get_label() for ln in lines], loc="best")

        # Panel 2: local CFL
        axes[1].plot(x_sorted, diag.local_cfl[order], color="tab:red", linewidth=1.8)
        axes[1].axhline(diag.cfl_mean, color="0.3", linestyle=":", linewidth=1.2, label="mean")
        axes[1].set_xlabel("x")
        axes[1].set_ylabel("Local CFL (c_K * dt / h_K)")
        axes[1].set_title(f"Local CFL profile (dt = {dt:.4g})")
        axes[1].grid(True, alpha=0.3)
        axes[1].text(
            0.03,
            0.97,
            stats_text,
            transform=axes[1].transAxes,
            va="top",
            ha="left",
            fontsize=8.5,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.85, edgecolor="0.4"),
        )
    elif tdim == 3:
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), constrained_layout=True)
        axes[0].hist(diag.cell_speeds, bins=30, color="tab:blue", alpha=0.8)
        axes[0].set_title("Cell wave speeds c_K")
        axes[0].set_xlabel("c_K")
        axes[0].set_ylabel("Cell count")

        axes[1].hist(diag.cell_sizes, bins=30, color="tab:purple", alpha=0.8)
        axes[1].set_title("Cell sizes h_K")
        axes[1].set_xlabel("h_K")

        axes[2].hist(diag.local_cfl, bins=30, color="tab:red", alpha=0.8)
        axes[2].set_title(f"Local CFL (dt = {dt:.4g})")
        axes[2].set_xlabel("c_K * dt / h_K")
        axes[2].text(
            0.97,
            0.95,
            stats_text,
            transform=axes[2].transAxes,
            va="top",
            ha="right",
            fontsize=8.5,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.85, edgecolor="0.4"),
        )
    else:
        raise ValueError(f"Unsupported topological dimension {tdim}")

    _save_figure(fig, save_path, dpi=150)
    return fig


def plot_snapshot_1d(
    mesh: dmesh.Mesh,
    values: fem.Function | np.ndarray,
    ax: Axes | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
    V: fem.FunctionSpace | None = None,
) -> Figure:
    """Plot a 1D wave field snapshot with DOFs sorted by spatial coordinate."""
    x_sorted, vals_sorted = _extract_1d_coordinates_and_values(mesh, values, V=V)

    if ax is None:
        fig, ax = plt.subplots(figsize=(7.0, 3.8), constrained_layout=True)
    else:
        fig = ax.figure

    ax.plot(x_sorted, vals_sorted, linewidth=1.8)
    ax.set_xlabel("x")
    ax.set_ylabel("u(x)")
    ax.grid(True, alpha=0.3)
    if title is not None:
        ax.set_title(title)

    _save_figure(fig, save_path, dpi=150)
    return fig


def plot_spacetime_1d(
    mesh: dmesh.Mesh,
    history: SolutionHistory,
    cmap: str = "RdBu_r",
    title: str | None = None,
    save_path: str | Path | None = None,
    V: fem.FunctionSpace | None = None,
) -> Figure:
    """Plot a 1D ``(x, t)`` space-time heatmap using Matplotlib ``pcolormesh``."""
    if mesh.topology.dim != 1:
        raise ValueError(f"1D space-time plot requires a 1D mesh, got dim {mesh.topology.dim}")
    if len(history.times) == 0:
        raise ValueError("SolutionHistory contains no snapshots.")

    V_use = _infer_space(mesh, V, history=history)
    n_dofs = V_use.dofmap.index_map.size_local
    if history.u_snapshots.shape[1] < n_dofs:
        raise ValueError(
            f"Snapshot length {history.u_snapshots.shape[1]} is smaller than local DOF count {n_dofs}."
        )
    x_coords = np.asarray(V_use.tabulate_dof_coordinates()[:n_dofs, 0], dtype=np.float64)
    order = np.argsort(x_coords)
    x_sorted = x_coords[order]

    snaps = np.asarray(np.real(history.u_snapshots[:, :n_dofs]), dtype=np.float64)
    Z = snaps[:, order]
    times = np.asarray(history.times, dtype=np.float64)
    vmin, vmax = _compute_color_limits([Z], symmetric_clim=True)

    fig, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
    if times.shape[0] == 1:
        t0 = float(times[0])
        t_edges = np.array([t0 - 0.5, t0 + 0.5], dtype=np.float64)
        x_edges = np.empty(x_sorted.size + 1, dtype=np.float64)
        x_edges[1:-1] = 0.5 * (x_sorted[:-1] + x_sorted[1:])
        x_edges[0] = x_sorted[0] - 0.5 * (x_sorted[1] - x_sorted[0])
        x_edges[-1] = x_sorted[-1] + 0.5 * (x_sorted[-1] - x_sorted[-2])
        pcm = ax.pcolormesh(x_edges, t_edges, Z, shading="flat", cmap=cmap, vmin=vmin, vmax=vmax)
    else:
        pcm = ax.pcolormesh(x_sorted, times, Z, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)

    ax.set_xlabel("x")
    ax.set_ylabel("t")
    ax.set_title(title if title is not None else "1D Wave Field Space-Time Diagram")
    fig.colorbar(pcm, ax=ax, label="u(t, x)")

    _save_figure(fig, save_path, dpi=150)
    return fig


def evaluate_on_points(
    mesh: dmesh.Mesh,
    u_func: fem.Function,
    points: np.ndarray,
) -> np.ndarray:
    """Evaluate a DOLFINx ``Function`` at arbitrary 3D points of shape ``(N, 3)``.

    Points outside the mesh receive ``np.nan``.
    """
    pts = np.asarray(points, dtype=mesh.geometry.x.dtype)
    if pts.ndim == 1 and pts.shape[0] == 3:
        pts = pts.reshape(1, 3)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {pts.shape}")

    n_pts = pts.shape[0]
    result = np.full(n_pts, np.nan, dtype=np.float64)
    if n_pts == 0:
        return result

    pts_c = np.ascontiguousarray(pts, dtype=mesh.geometry.x.dtype)
    bb_tree = geometry.bb_tree(mesh, mesh.topology.dim)
    candidates = geometry.compute_collisions_points(bb_tree, pts_c)
    colliding = geometry.compute_colliding_cells(mesh, candidates, pts_c)

    valid_indices: list[int] = []
    cells: list[int] = []
    for i in range(n_pts):
        links = colliding.links(i)
        if len(links) > 0:
            valid_indices.append(i)
            cells.append(int(links[0]))

    if valid_indices:
        valid_arr = np.asarray(valid_indices, dtype=np.intp)
        cells_arr = np.asarray(cells, dtype=np.int32)
        vals = u_func.eval(pts_c[valid_arr], cells_arr)
        result[valid_arr] = np.asarray(np.real(vals), dtype=np.float64).reshape(-1)

    return result


def plot_slice_3d(
    mesh: dmesh.Mesh,
    u_func: fem.Function,
    axis: str = "z",
    position: float = 0.5,
    resolution: int = 64,
    cmap: str = "RdBu_r",
    title: str | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """Plot a 2D planar slice of a 3D DOLFINx ``Function`` using Matplotlib."""
    if mesh.topology.dim != 3:
        raise ValueError(f"3D slice plotting requires a 3D mesh, got dim {mesh.topology.dim}")
    axis_l = axis.lower()
    if axis_l not in {"x", "y", "z"}:
        raise ValueError(f"axis must be 'x', 'y', or 'z', got {axis!r}")
    if resolution < 2:
        raise ValueError(f"resolution must be >= 2, got {resolution}")

    coords = mesh.geometry.x
    mins = np.min(coords, axis=0)
    maxs = np.max(coords, axis=0)

    axis_map = {"x": (0, (1, 2), ("y", "z")), "y": (1, (0, 2), ("x", "z")), "z": (2, (0, 1), ("x", "y"))}
    fixed_idx, (idx0, idx1), (lbl0, lbl1) = axis_map[axis_l]

    g0 = np.linspace(float(mins[idx0]), float(maxs[idx0]), int(resolution))
    g1 = np.linspace(float(mins[idx1]), float(maxs[idx1]), int(resolution))
    G0, G1 = np.meshgrid(g0, g1, indexing="xy")

    pts = np.empty((G0.size, 3), dtype=np.float64)
    pts[:, idx0] = G0.ravel()
    pts[:, idx1] = G1.ravel()
    pts[:, fixed_idx] = float(position)

    vals = evaluate_on_points(mesh, u_func, pts).reshape(G0.shape)
    masked = np.ma.masked_invalid(vals)
    vmin, vmax = _compute_color_limits([vals], symmetric_clim=True)

    fig, ax = plt.subplots(figsize=(6.2, 5.2), constrained_layout=True)
    pcm = ax.pcolormesh(G0, G1, masked, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_aspect("equal")
    ax.set_xlabel(lbl0)
    ax.set_ylabel(lbl1)
    ax.set_title(title if title is not None else f"3D slice at {axis_l} = {position:.4g}")
    fig.colorbar(pcm, ax=ax, shrink=0.85)

    _save_figure(fig, save_path, dpi=150)
    return fig


def plot_pyvista_3d(
    mesh: dmesh.Mesh,
    u_func: fem.Function,
    save_path: str | Path | None = None,
    window_size: tuple[int, int] = (800, 600),
    cmap: str = "RdBu_r",
) -> Any:
    """Render a 3D DOLFINx ``Function`` off-screen with optional PyVista."""
    try:
        import pyvista as pv
    except ImportError as exc:
        raise ImportError(
            "pyvista is optional; install/run via `pixi run -e viz3d ...`"
        ) from exc

    from dolfinx import plot as dplot

    topology, cell_types, geom = dplot.vtk_mesh(u_func.function_space)
    grid = pv.UnstructuredGrid(topology, cell_types, geom)
    field_name = u_func.name or "u"
    grid.point_data[field_name] = np.asarray(np.real(u_func.x.array[: geom.shape[0]]), dtype=np.float64)

    plotter = pv.Plotter(off_screen=True, window_size=[int(window_size[0]), int(window_size[1])])
    plotter.add_mesh(grid, scalars=field_name, cmap=cmap, show_edges=False)
    plotter.add_axes()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plotter.screenshot(str(out_path))

    return plotter
