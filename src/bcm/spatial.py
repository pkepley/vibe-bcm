"""Geometry-agnostic FEniCSx boundary control spaces, coupling matrices, and coarse curved projection."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import basix
import basix.ufl
from dolfinx import fem, mesh as dmesh
from dolfinx.fem import petsc as fem_petsc
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
import ufl

from wave_solver.meshing import _geometry_cmap, _geometry_dofmap
from wave_solver.sources import create_lagrange_space
from bcm.boundary_basis import (
    DiscreteReceiverArray,
    DiscreteReceiverGrid2D,
    GeometricBoundaryBasis,
    GeometricSurfaceBasis,
)


def _petsc_mat_to_csr(mat: Any) -> sp.csr_matrix:
    """Convert a serial PETSc AIJ matrix to a ``float64`` SciPy CSR matrix."""
    indptr, indices, data = mat.getValuesCSR()
    nrows, ncols = mat.getSize()
    return sp.csr_matrix(
        (
            np.asarray(data, dtype=np.float64).copy(),
            np.asarray(indices, dtype=np.int32).copy(),
            np.asarray(indptr, dtype=np.int32).copy(),
        ),
        shape=(int(nrows), int(ncols)),
        dtype=np.float64,
    )


def _select_active_facets(
    domain: dmesh.Mesh,
    facet_tags: dmesh.MeshTags | None = None,
    gamma_tags: int | Sequence[int] | None = None,
    marker: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Return sorted unique local facet indices defining the active boundary ``Gamma``."""
    tdim = domain.topology.dim
    fdim = tdim - 1
    domain.topology.create_connectivity(fdim, tdim)
    domain.topology.create_connectivity(tdim, fdim)

    if gamma_tags is not None:
        if facet_tags is None:
            raise ValueError("facet_tags must be provided when gamma_tags is specified.")
        tags = (int(gamma_tags),) if isinstance(gamma_tags, (int, np.integer)) else tuple(int(t) for t in gamma_tags)
        if not tags:
            raise ValueError("gamma_tags must be non-empty.")
        parts = [facet_tags.find(tag) for tag in tags]
        facets = np.unique(np.concatenate(parts)).astype(np.int32)
    elif marker is not None:
        facets = np.unique(dmesh.locate_entities_boundary(domain, fdim, marker)).astype(np.int32)
    else:
        facets = np.unique(dmesh.exterior_facet_indices(domain.topology)).astype(np.int32)

    if facets.size == 0:
        raise ValueError("Active boundary Gamma contains zero facets.")
    return facets


def _assemble_native_coupling_and_gram(
    domain: dmesh.Mesh,
    V_fem: fem.FunctionSpace,
    submesh: dmesh.Mesh,
    entity_map: Any,
    active_facets: np.ndarray,
    V_sub: fem.FunctionSpace,
    quadrature_degree: int | None = None,
) -> tuple[sp.csr_matrix, sp.csc_matrix]:
    """Assemble exact curved-boundary coupling ``C`` and submesh Gram matrix ``G_x``."""
    fdim = domain.topology.dim - 1
    quad_meta = {"quadrature_degree": int(quadrature_degree)} if quadrature_degree is not None else None

    active_tags = dmesh.meshtags(
        domain,
        fdim,
        active_facets.astype(np.int32),
        np.ones(active_facets.size, dtype=np.int32),
    )
    ds_gamma = ufl.Measure("ds", domain=domain, subdomain_data=active_tags, metadata=quad_meta)(1)
    dx_sub = ufl.Measure("dx", domain=submesh, metadata=quad_meta)

    phi_k = ufl.TestFunction(V_sub)
    varphi_p = ufl.TrialFunction(V_fem)
    C_form = fem.form(phi_k * varphi_p * ds_gamma, entity_maps=[entity_map])
    C_petsc = fem_petsc.assemble_matrix(C_form)
    C_petsc.assemble()
    try:
        C_csr = _petsc_mat_to_csr(C_petsc)
    finally:
        C_petsc.destroy()

    u_s = ufl.TrialFunction(V_sub)
    v_s = ufl.TestFunction(V_sub)
    Gx_form = fem.form(v_s * u_s * dx_sub)
    Gx_petsc = fem_petsc.assemble_matrix(Gx_form)
    Gx_petsc.assemble()
    try:
        Gx_csr = _petsc_mat_to_csr(Gx_petsc)
    finally:
        Gx_petsc.destroy()

    # Explicitly symmetrize G_x to remove 1e-16 floating-point assembly noise
    G_x = (0.5 * (Gx_csr + Gx_csr.T)).tocsc()
    return C_csr, G_x


def _assemble_native_stiffness(
    submesh: dmesh.Mesh,
    V_sub: fem.FunctionSpace,
    quadrature_degree: int | None = None,
) -> sp.csc_matrix:
    """Assemble exact tangential ``H^1(Gamma)`` stiffness matrix ``K_x`` on the boundary submesh."""
    quad_meta = {"quadrature_degree": int(quadrature_degree)} if quadrature_degree is not None else None
    dx_sub = ufl.Measure("dx", domain=submesh, metadata=quad_meta)
    u_s = ufl.TrialFunction(V_sub)
    v_s = ufl.TestFunction(V_sub)
    Kx_form = fem.form(ufl.inner(ufl.grad(u_s), ufl.grad(v_s)) * dx_sub)
    Kx_petsc = fem_petsc.assemble_matrix(Kx_form)
    Kx_petsc.assemble()
    try:
        Kx_csr = _petsc_mat_to_csr(Kx_petsc)
    finally:
        Kx_petsc.destroy()
    return (0.5 * (Kx_csr + Kx_csr.T)).tocsc()


def _assemble_native_harmonic_vectors(
    domain: dmesh.Mesh,
    entity_map: Any,
    active_facets: np.ndarray,
    V_sub: fem.FunctionSpace,
    quadrature_degree: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble ``b_x_coords[m, k] = int_Gamma x^m phi_k dS`` and ``d_normal[m, k] = int_Gamma nu_out_m phi_k dS``."""
    fdim = domain.topology.dim - 1
    quad_meta = {"quadrature_degree": int(quadrature_degree)} if quadrature_degree is not None else None
    active_tags = dmesh.meshtags(
        domain,
        fdim,
        active_facets.astype(np.int32),
        np.ones(active_facets.size, dtype=np.int32),
    )
    ds_gamma = ufl.Measure("ds", domain=domain, subdomain_data=active_tags, metadata=quad_meta)(1)
    n_out = ufl.FacetNormal(domain)
    x_dom = ufl.SpatialCoordinate(domain)
    phi_k = ufl.TestFunction(V_sub)
    n_xs = int(V_sub.dofmap.index_map.size_local * V_sub.dofmap.index_map_bs)
    gdim = int(domain.geometry.dim)

    b_x_coords = np.empty((gdim, n_xs), dtype=np.float64)
    d_normal = np.empty((gdim, n_xs), dtype=np.float64)
    for m in range(gdim):
        b_vec = fem.assemble_vector(fem.form(x_dom[m] * phi_k * ds_gamma, entity_maps=[entity_map]))
        b_x_coords[m, :] = np.asarray(b_vec.array[:n_xs], dtype=np.float64)
        d_vec = fem.assemble_vector(fem.form(n_out[m] * phi_k * ds_gamma, entity_maps=[entity_map]))
        d_normal[m, :] = np.asarray(d_vec.array[:n_xs], dtype=np.float64)
    return b_x_coords, d_normal


def assemble_normal_flux_operator(
    domain: dmesh.Mesh,
    V_fem: fem.FunctionSpace,
    *,
    facet_tags: dmesh.MeshTags | None = None,
    receiver_tags: int | Sequence[int] | None = None,
    marker: Callable[[np.ndarray], np.ndarray] | None = None,
    receivers: DiscreteReceiverArray | DiscreteReceiverGrid2D | None = None,
    outward_normals: np.ndarray | None = None,
    quadrature_degree: int | None = None,
) -> sp.csr_matrix:
    """Assemble sparse ``(gdim, N_fem)`` operator ``W_dnu`` such that ``(W_dnu @ u)[k] = int_R u * nu_out_k dS_e``.

    When ``receivers`` is None, integrates ``ufl.FacetNormal(domain)[k] * v * ds(R)`` directly
    on the curved boundary facets of ``domain`` (exact, zero projection error). When ``receivers``
    is provided, builds the discrete-receiver quadrature operator ``(w_R * nu_out[:, k]) @ E_R``.
    """
    n_fem = int(V_fem.dofmap.index_map.size_local * V_fem.dofmap.index_map_bs)
    gdim = int(domain.geometry.dim)

    if receivers is not None:
        E_R, _ = assemble_receiver_eval_matrix(
            domain,
            V_fem,
            receivers.coords,
            facet_tags=facet_tags,
            gamma_tags=receiver_tags,
            marker=marker,
        )
        nu = (
            np.asarray(outward_normals, dtype=np.float64).reshape(receivers.n_receivers, gdim)
            if outward_normals is not None
            else np.asarray(receivers.outward_normals, dtype=np.float64).reshape(receivers.n_receivers, gdim)
        )
        rows_w = np.vstack([receivers.weights * nu[:, k] for k in range(gdim)])  # (gdim, N_xr)
        return (sp.csr_matrix(rows_w) @ E_R).tocsr()

    active_facets = _select_active_facets(domain, facet_tags, receiver_tags, marker)
    fdim = domain.topology.dim - 1
    quad_meta = {"quadrature_degree": int(quadrature_degree)} if quadrature_degree is not None else None
    r_tags = dmesh.meshtags(
        domain,
        fdim,
        active_facets.astype(np.int32),
        np.ones(active_facets.size, dtype=np.int32),
    )
    ds_R = ufl.Measure("ds", domain=domain, subdomain_data=r_tags, metadata=quad_meta)(1)
    n_out = ufl.FacetNormal(domain)
    v = ufl.TestFunction(V_fem)

    W_dense = np.empty((gdim, n_fem), dtype=np.float64)
    for k in range(gdim):
        vec = fem.assemble_vector(fem.form(n_out[k] * v * ds_R))
        W_dense[k, :] = np.asarray(vec.array[:n_fem], dtype=np.float64)
    return sp.csr_matrix(W_dense, dtype=np.float64)


def _project_to_ref_simplex(xi: np.ndarray, tdim: int) -> np.ndarray:
    """Euclidean projection onto the reference simplex (interval, 2-simplex, or 3-simplex)."""
    if tdim == 1:
        return np.array([float(np.clip(xi[0], 0.0, 1.0))], dtype=np.float64)
    if tdim == 2:
        x0, x1 = float(xi[0]), float(xi[1])
        if x0 >= 0.0 and x1 >= 0.0 and x0 + x1 <= 1.0:
            return np.array([x0, x1], dtype=np.float64)
        # Candidate projections onto the three edges
        c1 = np.array([np.clip(x0, 0.0, 1.0), 0.0], dtype=np.float64)
        c2 = np.array([0.0, np.clip(x1, 0.0, 1.0)], dtype=np.float64)
        t = float(np.clip(0.5 * (x0 - x1 + 1.0), 0.0, 1.0))
        c3 = np.array([t, 1.0 - t], dtype=np.float64)
        candidates = (c1, c2, c3)
        best = min(candidates, key=lambda c: (c[0] - x0) ** 2 + (c[1] - x1) ** 2)
        return best
    if tdim == 3:
        x = np.asarray(xi[:3], dtype=np.float64)
        if np.all(x >= 0.0) and float(np.sum(x)) <= 1.0:
            return x.copy()
        # First clip negative coordinates; if sum <= 1 we hit a coordinate face/edge/origin
        xp = np.maximum(x, 0.0)
        if float(np.sum(xp)) <= 1.0:
            return xp
        # Otherwise project onto the probability simplex {v >= 0, sum(v) = 1} (Duchi et al. 2008)
        u = np.sort(x)[::-1]
        cssv = np.cumsum(u) - 1.0
        ind = np.arange(1, 4, dtype=np.float64)
        cond = u - cssv / ind > 0.0
        rho = int(np.flatnonzero(cond)[-1])
        theta = cssv[rho] / float(rho + 1)
        return np.maximum(x - theta, 0.0)
    raise ValueError(f"Unsupported reference simplex dimension {tdim}")


def _project_to_ref_cell(xi: np.ndarray, cell_name: str) -> np.ndarray:
    """Euclidean projection onto a reference simplex or tensor-product cell (quad/hex)."""
    if cell_name == "quadrilateral":
        return np.clip(np.asarray(xi[:2], dtype=np.float64), 0.0, 1.0)
    if cell_name == "hexahedron":
        return np.clip(np.asarray(xi[:3], dtype=np.float64), 0.0, 1.0)
    if cell_name == "interval":
        return _project_to_ref_simplex(xi, 1)
    if cell_name == "triangle":
        return _project_to_ref_simplex(xi, 2)
    if cell_name == "tetrahedron":
        return _project_to_ref_simplex(xi, 3)
    raise ValueError(f"Unsupported reference cell {cell_name!r}.")


def _initial_linear_simplex_guess(
    pt: np.ndarray,
    corners: np.ndarray,
    tdim: int,
    cell_name: str | None = None,
) -> np.ndarray:
    """Least-squares projection of ``pt`` onto the affine cell spanned by ``corners``."""
    v0 = corners[0]
    cname = cell_name if cell_name is not None else ("interval" if tdim == 1 else "triangle")
    if tdim == 1:
        edge = corners[1] - v0
        denom = float(np.dot(edge, edge))
        t = float(np.dot(pt - v0, edge)) / denom if denom > 1e-30 else 0.5
        return _project_to_ref_cell(np.array([t], dtype=np.float64), cname)
    if tdim == 2:
        # For both DOLFINx triangle (v0,v1,v2) and quad (v0=(0,0), v1=(1,0), v2=(0,1), v3=(1,1)),
        # the tangent vectors along xi_0 and xi_1 are (v1 - v0) and (v2 - v0).
        A = np.column_stack([corners[1] - v0, corners[2] - v0])  # (3, 2)
        ata = A.T @ A + 1e-30 * np.eye(2)
        xi = np.linalg.solve(ata, A.T @ (pt - v0))
        return _project_to_ref_cell(xi, cname)
    raise ValueError(f"Unsupported boundary cell topological dimension {tdim}")


def _closest_point_on_curved_cell(
    pt: np.ndarray,
    cell_coords: np.ndarray,
    geom_el: Any,
    tdim: int,
    max_iter: int = 10,
    cell_name: str | None = None,
) -> tuple[np.ndarray, float]:
    """Solve ``min_{xi in K_ref} ||F_e(xi) - pt||_2`` on a curved isoparametric cell."""
    cname = cell_name if cell_name is not None else ("interval" if tdim == 1 else "triangle")
    n_c = 4 if cname == "quadrilateral" else (tdim + 1)
    xi = _initial_linear_simplex_guess(pt, cell_coords[:n_c], tdim, cell_name=cname)
    tab = geom_el.tabulate(1, xi.reshape(1, -1))
    F = tab[0, 0, :, 0] @ cell_coords
    r = F - pt
    dist2 = float(np.dot(r, r))

    for _ in range(max_iter):
        J = np.empty((3, tdim), dtype=np.float64)
        for d in range(tdim):
            J[:, d] = tab[1 + d, 0, :, 0] @ cell_coords
        H = J.T @ J + 1e-14 * np.eye(tdim, dtype=np.float64)
        grad = J.T @ r
        try:
            delta = -np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            break

        if float(np.linalg.norm(delta)) < 1e-14:
            break

        step = 1.0
        improved = False
        for _bt in range(6):
            xi_cand = _project_to_ref_cell(xi + step * delta, cname)
            tab_cand = geom_el.tabulate(1, xi_cand.reshape(1, -1))
            F_cand = tab_cand[0, 0, :, 0] @ cell_coords
            r_cand = F_cand - pt
            dist2_cand = float(np.dot(r_cand, r_cand))
            if dist2_cand <= dist2 + 1e-15:
                step_norm = float(np.linalg.norm(xi_cand - xi))
                xi, tab, r, dist2 = xi_cand, tab_cand, r_cand, dist2_cand
                improved = True
                if step_norm < 1e-13:
                    return xi, float(np.sqrt(max(dist2, 0.0)))
                break
            step *= 0.5
        if not improved:
            break

    return xi, float(np.sqrt(max(dist2, 0.0)))


def build_coarse_to_fine_prolongation(
    fine_submesh: dmesh.Mesh,
    V_fine: fem.FunctionSpace,
    coarse_mesh: dmesh.Mesh,
    V_coarse: fem.FunctionSpace,
    max_candidates: int = 12,
) -> tuple[sp.csr_matrix, float]:
    """Build sparse prolongation ``P: V_coarse -> V_fine`` via curved closest-point projection.

    For each fine DOF coordinate ``x_a``, finds the closest point ``F_{e*}(xi*)`` on the curved
    coarse boundary mesh ``coarse_mesh`` and evaluates the Basix basis functions of ``V_coarse``
    at ``xi*``. Guarantees exact partition of unity ``P @ 1 == 1`` even when curved meshes
    differ by ``O(H^{q+1})``.
    """
    tdim = coarse_mesh.topology.dim
    if fine_submesh.topology.dim != tdim:
        raise ValueError(
            f"Coarse boundary mesh tdim={tdim} does not match fine boundary submesh "
            f"tdim={fine_submesh.topology.dim}."
        )

    n_fine = V_fine.dofmap.index_map.size_local * V_fine.dofmap.index_map_bs
    n_coarse = V_coarse.dofmap.index_map.size_local * V_coarse.dofmap.index_map_bs
    n_coarse_cells = coarse_mesh.topology.index_map(tdim).size_local

    cmap_c = _geometry_cmap(coarse_mesh)
    gdofs_c = _geometry_dofmap(coarse_mesh)[:n_coarse_cells]
    x_geom_c = coarse_mesh.geometry.x
    geom_el_c = basix.create_element(
        basix.ElementFamily.P, coarse_mesh.basix_cell(), cmap_c.degree, cmap_c.variant
    )

    # Build KD-tree on coarse cell corner centroids for fast candidate shortlisting
    c_cell_name = coarse_mesh.topology.cell_name()
    n_c_corners = 4 if c_cell_name == "quadrilateral" else (tdim + 1)
    centroids = np.mean(x_geom_c[gdofs_c[:, :n_c_corners]], axis=1)
    k_query = min(int(max_candidates), n_coarse_cells)
    tree = cKDTree(centroids)

    fine_coords = V_fine.tabulate_dof_coordinates()[:n_fine]
    _, cand_cells = tree.query(fine_coords, k=k_query)
    if k_query == 1:
        cand_cells = cand_cells.reshape(-1, 1)

    basix_el_c = V_coarse.element.basix_element
    dofmap_c = V_coarse.dofmap

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    max_dist = 0.0

    for a in range(n_fine):
        pt = fine_coords[a]
        best_cell = -1
        best_xi = np.zeros(tdim, dtype=np.float64)
        best_dist = float("inf")

        for cell_idx in cand_cells[a]:
            c_idx = int(cell_idx)
            xi_c, dist_c = _closest_point_on_curved_cell(
                pt, x_geom_c[gdofs_c[c_idx]], geom_el_c, tdim, cell_name=c_cell_name
            )
            if dist_c < best_dist:
                best_dist = dist_c
                best_xi = xi_c
                best_cell = c_idx
                if best_dist <= 1e-13:
                    break

        if best_dist > max_dist:
            max_dist = best_dist

        phi_vals = basix_el_c.tabulate(0, best_xi.reshape(1, -1))[0, 0, :, 0]
        cell_dofs = dofmap_c.cell_dofs(best_cell)
        for local_i, dof_k in enumerate(cell_dofs):
            v = float(phi_vals[local_i])
            if abs(v) > 1e-15:
                rows.append(a)
                cols.append(int(dof_k))
                vals.append(v)

    P = sp.csr_matrix(
        (np.asarray(vals, dtype=np.float64), (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
        shape=(n_fine, n_coarse),
        dtype=np.float64,
    )
    return P, float(max_dist)


def _extract_ordered_1d_chains(mesh_1d: dmesh.Mesh) -> list[tuple[list[tuple[int, bool]], bool]]:
    """Decompose a 1D manifold mesh into ordered chains of ``(cell_idx, reversed)`` and ``is_closed``."""
    mesh_1d.topology.create_connectivity(1, 0)
    mesh_1d.topology.create_connectivity(0, 1)
    c2v = mesh_1d.topology.connectivity(1, 0)
    n_cells = mesh_1d.topology.index_map(1).size_local

    adj: dict[int, list[tuple[int, int]]] = defaultdict(list)
    cell_verts: list[tuple[int, int]] = []
    for c in range(n_cells):
        vs = c2v.links(c)
        v0, v1 = int(vs[0]), int(vs[1])
        cell_verts.append((v0, v1))
        adj[v0].append((c, v1))
        adj[v1].append((c, v0))

    visited = [False] * n_cells
    chains: list[tuple[list[tuple[int, bool]], bool]] = []

    # First trace open chains starting from degree-1 (or non-2) vertices
    start_verts = [v for v, nbrs in adj.items() if len(nbrs) != 2]
    for start_v in start_verts:
        for edge_idx, next_v in adj[start_v]:
            if visited[edge_idx]:
                continue
            chain: list[tuple[int, bool]] = []
            cur_v = start_v
            cur_e = edge_idx
            nxt_v = next_v
            while True:
                visited[cur_e] = True
                v0, v1 = cell_verts[cur_e]
                chain.append((cur_e, cur_v == v1))
                cur_v = nxt_v
                if len(adj[cur_v]) != 2:
                    break
                advanced = False
                for cand_e, cand_v in adj[cur_v]:
                    if not visited[cand_e]:
                        cur_e = cand_e
                        nxt_v = cand_v
                        advanced = True
                        break
                if not advanced:
                    break
            chains.append((chain, False))

    # Then trace closed loops
    for c in range(n_cells):
        if visited[c]:
            continue
        v0, v1 = cell_verts[c]
        chain = [(c, False)]
        visited[c] = True
        cur_v = v1
        while cur_v != v0:
            advanced = False
            for cand_e, cand_v in adj[cur_v]:
                if not visited[cand_e]:
                    visited[cand_e] = True
                    ev0, ev1 = cell_verts[cand_e]
                    chain.append((cand_e, cur_v == ev1))
                    cur_v = cand_v
                    advanced = True
                    break
            if not advanced:
                break
        chains.append((chain, cur_v == v0))

    return chains


def coarsen_boundary_mesh_1d(
    fine_submesh: dmesh.Mesh,
    factor: int = 2,
    mesh_order: int | None = None,
) -> dmesh.Mesh:
    """Create a coarser curved 1D boundary mesh by merging every ``factor`` consecutive fine edges.

    Preserves exact curved boundary geometry by sampling the merged chains of fine isoparametric
    edges via ``push_forward``. Supports open arcs, closed loops, and multi-component boundaries.
    """
    if fine_submesh.topology.dim != 1:
        raise ValueError(
            f"coarsen_boundary_mesh_1d requires a 1D boundary mesh, got tdim={fine_submesh.topology.dim}."
        )
    if factor < 1:
        raise ValueError(f"factor must be >= 1, got {factor}")

    cmap = _geometry_cmap(fine_submesh)
    q = int(cmap.degree if mesh_order is None else mesh_order)
    if q < 1:
        raise ValueError(f"mesh_order must be >= 1, got {q}")

    gdim = fine_submesh.geometry.dim
    gdofs = _geometry_dofmap(fine_submesh)
    x_fine = fine_submesh.geometry.x

    chains = _extract_ordered_1d_chains(fine_submesh)

    # Equispaced interior reference points on [0, 1] for DOLFINx Lagrange interval order q:
    # DOLFINx orders interval nodes as [0.0, 1.0, 1/q, 2/q, ..., (q-1)/q]
    interior_s = np.linspace(0.0, 1.0, q + 1)[1:-1] if q >= 2 else np.empty(0, dtype=np.float64)

    def _eval_chain_point(group: list[tuple[int, bool]], s_global: float) -> np.ndarray:
        m = len(group)
        u = float(np.clip(s_global, 0.0, 1.0)) * m
        idx = min(int(np.floor(u)), m - 1)
        s_local = u - idx
        cell_i, rev = group[idx]
        xi_val = 1.0 - s_local if rev else s_local
        pt = cmap.push_forward(np.array([[xi_val]], dtype=np.float64), x_fine[gdofs[cell_i]])
        return pt[0, :gdim]

    node_coords: list[np.ndarray] = []
    cells_list: list[list[int]] = []

    for chain, is_closed in chains:
        n_edges = len(chain)
        min_coarse = 3 if is_closed else 1
        n_coarse = max(min_coarse, int(round(n_edges / float(factor))))
        n_coarse = min(n_coarse, n_edges)
        splits = np.linspace(0, n_edges, n_coarse + 1).round().astype(int)

        # Create endpoint vertices for this chain
        n_verts = n_coarse if is_closed else n_coarse + 1
        vert_ids: list[int] = []
        for k in range(n_verts):
            if k < n_coarse:
                group = chain[splits[k] : splits[k + 1]]
                pt = _eval_chain_point(group, 0.0)
            else:
                group = chain[splits[-2] : splits[-1]]
                pt = _eval_chain_point(group, 1.0)
            vert_ids.append(len(node_coords))
            node_coords.append(pt)

        for k in range(n_coarse):
            group = chain[splits[k] : splits[k + 1]]
            v_start = vert_ids[k]
            v_end = vert_ids[(k + 1) % n_coarse] if is_closed else vert_ids[k + 1]
            cell_nodes = [v_start, v_end]
            for s_int in interior_s:
                pt = _eval_chain_point(group, float(s_int))
                cell_nodes.append(len(node_coords))
                node_coords.append(pt)
            cells_list.append(cell_nodes)

    coords_arr = np.asarray(node_coords, dtype=np.float64)
    cells_arr = np.asarray(cells_list, dtype=np.int64)
    coord_el = basix.ufl.element("Lagrange", "interval", q, shape=(gdim,))
    domain_ufl = ufl.Mesh(coord_el)
    try:
        return dmesh.create_mesh(fine_submesh.comm, cells_arr, domain_ufl, coords_arr)
    except TypeError:  # pragma: no cover - DOLFINx <=0.9 fallback
        return dmesh.create_mesh(fine_submesh.comm, cells_arr, coords_arr, domain_ufl)


def _cell_sample_points(mesh: dmesh.Mesh, n_1d: int = 5) -> np.ndarray:
    """Return dense physical sample points on every cell of a 1D or 2D boundary mesh.

    Returns array of shape ``(n_cells, n_pts_per_cell, 3)`` including all cell endpoints/vertices.
    """
    tdim = mesh.topology.dim
    n_cells = mesh.topology.index_map(tdim).size_local
    cmap = _geometry_cmap(mesh)
    gdofs = _geometry_dofmap(mesh)[:n_cells]
    x_geom = mesh.geometry.x

    if tdim == 1:
        ref_pts = np.linspace(0.0, 1.0, n_1d, dtype=np.float64).reshape(-1, 1)
    elif mesh.topology.cell_name() == "quadrilateral":
        g = np.linspace(0.0, 1.0, n_1d, dtype=np.float64)
        G0, G1 = np.meshgrid(g, g, indexing="ij")
        ref_pts = np.column_stack([G0.ravel(), G1.ravel()])
    elif tdim == 2:
        pts_list = []
        for i in range(n_1d):
            for j in range(n_1d - i):
                pts_list.append([i / (n_1d - 1), j / (n_1d - 1)])
        ref_pts = np.asarray(pts_list, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported boundary mesh topological dimension {tdim}")

    geom_el = basix.create_element(
        basix.ElementFamily.P, mesh.basix_cell(), cmap.degree, cmap.variant
    )
    phi = geom_el.tabulate(0, ref_pts)[0, :, :, 0]  # (n_ref, n_gnodes)
    # Vectorized push-forward: (n_cells, n_ref, 3)
    cell_x = x_geom[gdofs]  # (n_cells, n_gnodes, 3)
    return np.einsum("rg,cgd->crd", phi, cell_x)


def _build_dof_support_cells(V: fem.FunctionSpace) -> list[np.ndarray]:
    """Map each owned DOF index ``j`` of ``V`` to the array of incident cell indices."""
    mesh = V.mesh
    tdim = mesh.topology.dim
    n_cells = mesh.topology.index_map(tdim).size_local
    n_dofs = V.dofmap.index_map.size_local * V.dofmap.index_map_bs
    dof_cells: list[list[int]] = [[] for _ in range(n_dofs)]
    for c in range(n_cells):
        for d in V.dofmap.cell_dofs(c):
            di = int(d)
            if di < n_dofs:
                dof_cells[di].append(c)
    return [np.unique(np.asarray(cs, dtype=np.int32)) for cs in dof_cells]


def _drop_open_boundary_endpoints(
    control_mesh: dmesh.Mesh,
    V_ctrl: fem.FunctionSpace,
) -> np.ndarray | None:
    """Return sorted interior DOF indices of ``V_ctrl`` dropping ``dGamma``, or ``None`` if closed."""
    ctrl_tdim = control_mesh.topology.dim
    ctrl_fdim = ctrl_tdim - 1
    control_mesh.topology.create_connectivity(ctrl_fdim, ctrl_tdim)
    bd_entities = dmesh.exterior_facet_indices(control_mesh.topology)
    if bd_entities.size == 0:
        return None
    endpoint_dofs = np.unique(
        fem.locate_dofs_topological(V_ctrl, ctrl_fdim, bd_entities)
    ).astype(np.int64)
    n_full = int(V_ctrl.dofmap.index_map.size_local * V_ctrl.dofmap.index_map_bs)
    keep = np.setdiff1d(np.arange(n_full, dtype=np.int64), endpoint_dofs)
    if keep.size == 0:
        raise ValueError("Dropping partial-boundary endpoints left zero active H_0^1(Gamma) DOFs.")
    return keep


@dataclass
class BoundaryControlSpace:
    """Spatial control basis on the active curved boundary ``Gamma subset dOmega``.

    Holds the FEniCSx boundary submesh, control function space ``V_ctrl``, exact Galerkin
    boundary coupling matrix ``C`` (shape ``(N_xs, N_fem)``), spatial Gram matrix ``G_x``
    (shape ``(N_xs, N_xs)``), spatial RHS ``b_x`` (``int_Gamma phi_j dS_e``), and geometric
    support information for strict support masking ``P_tau``.
    """

    submesh: dmesh.Mesh
    control_mesh: dmesh.Mesh
    V_ctrl: fem.FunctionSpace
    C: sp.csr_matrix
    G_x: sp.csc_matrix
    b_x: np.ndarray
    dof_coords: np.ndarray
    prolongation: sp.csr_matrix | None = None
    max_projection_distance: float = 0.0
    b_x_coords: np.ndarray | None = None
    d_normal: np.ndarray | None = None
    active_ctrl_dofs: np.ndarray | None = None
    K_x: sp.csc_matrix | None = None
    _ctrl_cell_samples: np.ndarray | None = None
    _ctrl_dof_cells: list[np.ndarray] | None = None
    _fine_cell_samples: np.ndarray | None = None
    _ctrl_to_fine_cells: list[np.ndarray] | None = None

    @property
    def n_xs(self) -> int:
        return int(self.C.shape[0])

    @property
    def n_fem(self) -> int:
        return int(self.C.shape[1])

    @property
    def measure(self) -> float:
        """Total Euclidean surface measure ``|Gamma| = sum(b_x)``."""
        return float(np.sum(self.b_x))

    @classmethod
    def from_domain(
        cls,
        domain: dmesh.Mesh,
        V_fem: fem.FunctionSpace,
        facet_tags: dmesh.MeshTags | None = None,
        gamma_tags: int | Sequence[int] | None = None,
        marker: Callable[[np.ndarray], np.ndarray] | None = None,
        control_degree: int = 1,
        lagrange_variant: str = "auto",
        quadrature_degree: int | None = None,
        zero_endpoints: bool = False,
    ) -> BoundaryControlSpace:
        """Construct ``V_Gamma`` directly on the codimension-1 curved boundary submesh of ``domain``."""
        active_facets = _select_active_facets(domain, facet_tags, gamma_tags, marker)
        fdim = domain.topology.dim - 1
        submesh, entity_map, _, _ = dmesh.create_submesh(domain, fdim, active_facets)

        V_ctrl = create_lagrange_space(submesh, control_degree, lagrange_variant=lagrange_variant)
        C, G_x = _assemble_native_coupling_and_gram(
            domain, V_fem, submesh, entity_map, active_facets, V_ctrl, quadrature_degree
        )
        K_x = _assemble_native_stiffness(submesh, V_ctrl, quadrature_degree)
        b_x_coords, d_normal = _assemble_native_harmonic_vectors(
            domain, entity_map, active_facets, V_ctrl, quadrature_degree
        )
        n_full = C.shape[0]
        b_x = np.asarray(G_x @ np.ones(n_full, dtype=np.float64), dtype=np.float64)
        dof_coords = np.asarray(V_ctrl.tabulate_dof_coordinates()[:n_full], dtype=np.float64)
        ctrl_dof_cells = _build_dof_support_cells(V_ctrl)

        active_ctrl_dofs: np.ndarray | None = None
        if zero_endpoints:
            keep = _drop_open_boundary_endpoints(submesh, V_ctrl)
            if keep is not None:
                active_ctrl_dofs = keep
                C = C[keep, :].tocsr()
                G_x = G_x[keep, :][:, keep].tocsc()
                K_x = K_x[keep, :][:, keep].tocsc()
                b_x = b_x[keep].copy()
                dof_coords = dof_coords[keep].copy()
                b_x_coords = b_x_coords[:, keep].copy()
                d_normal = d_normal[:, keep].copy()
                ctrl_dof_cells = [ctrl_dof_cells[int(j)] for j in keep]

        return cls(
            submesh=submesh,
            control_mesh=submesh,
            V_ctrl=V_ctrl,
            C=C,
            G_x=G_x,
            b_x=b_x,
            dof_coords=dof_coords,
            prolongation=None,
            max_projection_distance=0.0,
            b_x_coords=b_x_coords,
            d_normal=d_normal,
            active_ctrl_dofs=active_ctrl_dofs,
            K_x=K_x,
            _ctrl_cell_samples=_cell_sample_points(submesh),
            _ctrl_dof_cells=ctrl_dof_cells,
        )

    @classmethod
    def from_coarse_boundary_mesh(
        cls,
        domain: dmesh.Mesh,
        V_fem: fem.FunctionSpace,
        coarse_mesh: dmesh.Mesh,
        facet_tags: dmesh.MeshTags | None = None,
        gamma_tags: int | Sequence[int] | None = None,
        marker: Callable[[np.ndarray], np.ndarray] | None = None,
        control_degree: int = 1,
        lagrange_variant: str = "auto",
        fine_trace_degree: int | None = None,
        quadrature_degree: int | None = None,
        zero_endpoints: bool = False,
    ) -> BoundaryControlSpace:
        """Construct ``V_Gamma`` on an independent coarser boundary mesh projected onto ``Gamma_h``.

        Builds the exact fine boundary trace operators ``C_fine``, ``G_x_fine`` on ``Gamma_h``
        and the curved closest-point isoparametric prolongation ``P: V_coarse -> V_fine``, then
        forms ``C = P^T C_fine`` and ``G_x = P^T G_x_fine P`` so partition of unity, exact
        boundary measure ``|Gamma_h|``, and discrete reciprocity hold to machine precision.
        """
        active_facets = _select_active_facets(domain, facet_tags, gamma_tags, marker)
        fdim = domain.topology.dim - 1
        fine_submesh, entity_map, _, _ = dmesh.create_submesh(domain, fdim, active_facets)

        fem_deg = int(V_fem.element.basix_element.degree) if fine_trace_degree is None else int(fine_trace_degree)
        V_fine = create_lagrange_space(fine_submesh, fem_deg, lagrange_variant=lagrange_variant)
        C_fine, G_x_fine = _assemble_native_coupling_and_gram(
            domain, V_fem, fine_submesh, entity_map, active_facets, V_fine, quadrature_degree
        )
        b_x_coords_fine, d_normal_fine = _assemble_native_harmonic_vectors(
            domain, entity_map, active_facets, V_fine, quadrature_degree
        )

        V_coarse = create_lagrange_space(coarse_mesh, control_degree, lagrange_variant=lagrange_variant)
        P, max_dist = build_coarse_to_fine_prolongation(fine_submesh, V_fine, coarse_mesh, V_coarse)

        C = (P.T @ C_fine).tocsr()
        G_x_raw = (P.T @ G_x_fine @ P).tocsr()
        G_x = (0.5 * (G_x_raw + G_x_raw.T)).tocsc()
        K_x = _assemble_native_stiffness(coarse_mesh, V_coarse, quadrature_degree)
        b_x_coords = np.ascontiguousarray((P.T @ b_x_coords_fine.T).T, dtype=np.float64)
        d_normal = np.ascontiguousarray((P.T @ d_normal_fine.T).T, dtype=np.float64)

        n_full = C.shape[0]
        b_x = np.asarray(G_x @ np.ones(n_full, dtype=np.float64), dtype=np.float64)
        dof_coords = np.asarray(V_coarse.tabulate_dof_coordinates()[:n_full], dtype=np.float64)
        ctrl_dof_cells = _build_dof_support_cells(V_coarse)

        # Track both coarse support cells and fine cells touched by P[:, k] for strict support masking
        fine_dof_cells = _build_dof_support_cells(V_fine)
        P_csc = P.tocsc()
        ctrl_to_fine: list[np.ndarray] = []
        for k in range(n_full):
            start, end = P_csc.indptr[k], P_csc.indptr[k + 1]
            fine_dofs = P_csc.indices[start:end]
            fine_vals = P_csc.data[start:end]
            touched = [fine_dof_cells[int(fd)] for fd, val in zip(fine_dofs, fine_vals) if abs(val) > 1e-12]
            if touched:
                ctrl_to_fine.append(np.unique(np.concatenate(touched)))
            else:
                ctrl_to_fine.append(np.empty(0, dtype=np.int32))

        active_ctrl_dofs: np.ndarray | None = None
        if zero_endpoints:
            keep = _drop_open_boundary_endpoints(coarse_mesh, V_coarse)
            if keep is not None:
                active_ctrl_dofs = keep
                P = P[:, keep].tocsr()
                C = C[keep, :].tocsr()
                G_x = G_x[keep, :][:, keep].tocsc()
                K_x = K_x[keep, :][:, keep].tocsc()
                b_x = b_x[keep].copy()
                dof_coords = dof_coords[keep].copy()
                b_x_coords = b_x_coords[:, keep].copy()
                d_normal = d_normal[:, keep].copy()
                ctrl_dof_cells = [ctrl_dof_cells[int(j)] for j in keep]
                ctrl_to_fine = [ctrl_to_fine[int(j)] for j in keep]

        return cls(
            submesh=fine_submesh,
            control_mesh=coarse_mesh,
            V_ctrl=V_coarse,
            C=C,
            G_x=G_x,
            b_x=b_x,
            dof_coords=dof_coords,
            prolongation=P,
            max_projection_distance=max_dist,
            b_x_coords=b_x_coords,
            d_normal=d_normal,
            active_ctrl_dofs=active_ctrl_dofs,
            K_x=K_x,
            _ctrl_cell_samples=_cell_sample_points(coarse_mesh),
            _ctrl_dof_cells=ctrl_dof_cells,
            _fine_cell_samples=_cell_sample_points(fine_submesh),
            _ctrl_to_fine_cells=ctrl_to_fine,
        )

    def min_tau_on_supports(
        self,
        tau: float | int | Callable[[np.ndarray], np.ndarray] | fem.Function,
    ) -> np.ndarray:
        """Compute ``min_{x in supp(phi_j)} tau(x)`` for each spatial control DOF ``j``.

        Supports scalar constants, NumPy callables ``tau(x)`` accepting shape ``(3, M)``,
        or a ``dolfinx.fem.Function`` defined on ``self.V_ctrl``.
        """
        n_xs = self.n_xs
        if isinstance(tau, (int, float, np.floating, np.integer)):
            return np.full(n_xs, float(tau), dtype=np.float64)

        assert self._ctrl_cell_samples is not None and self._ctrl_dof_cells is not None

        if isinstance(tau, fem.Function):
            if tau.function_space is not self.V_ctrl and tau.function_space.mesh is not self.control_mesh:
                raise ValueError("fem.Function tau must be defined on control_space.control_mesh.")
            n_full_ctrl = self.V_ctrl.dofmap.index_map.size_local * self.V_ctrl.dofmap.index_map_bs
            dof_vals = np.asarray(tau.x.array[:n_full_ctrl], dtype=np.float64)
            dofmap = self.V_ctrl.dofmap
            n_cells = self.control_mesh.topology.index_map(self.control_mesh.topology.dim).size_local
            cell_mins = np.empty(n_cells, dtype=np.float64)
            for c in range(n_cells):
                cell_mins[c] = float(np.min(dof_vals[dofmap.cell_dofs(c)]))
            tau_min = np.empty(n_xs, dtype=np.float64)
            for j in range(n_xs):
                cells_j = self._ctrl_dof_cells[j]
                tau_min[j] = float(np.min(cell_mins[cells_j])) if cells_j.size > 0 else 0.0
            return tau_min

        if callable(tau):
            # Evaluate on coarse/control cell sample points
            c_pts = self._ctrl_cell_samples  # (n_cells, n_ref, 3)
            c_flat = np.ascontiguousarray(c_pts.reshape(-1, 3).T, dtype=np.float64)
            c_vals = np.asarray(tau(c_flat), dtype=np.float64).reshape(c_pts.shape[0], c_pts.shape[1])
            c_cell_mins = np.min(c_vals, axis=1)

            f_cell_mins: np.ndarray | None = None
            if self._fine_cell_samples is not None and self._ctrl_to_fine_cells is not None:
                f_pts = self._fine_cell_samples
                f_flat = np.ascontiguousarray(f_pts.reshape(-1, 3).T, dtype=np.float64)
                f_vals = np.asarray(tau(f_flat), dtype=np.float64).reshape(f_pts.shape[0], f_pts.shape[1])
                f_cell_mins = np.min(f_vals, axis=1)

            tau_min = np.empty(n_xs, dtype=np.float64)
            for j in range(n_xs):
                val = float("inf")
                cells_j = self._ctrl_dof_cells[j]
                if cells_j.size > 0:
                    val = min(val, float(np.min(c_cell_mins[cells_j])))
                if f_cell_mins is not None and self._ctrl_to_fine_cells is not None:
                    fcells_j = self._ctrl_to_fine_cells[j]
                    if fcells_j.size > 0:
                        val = min(val, float(np.min(f_cell_mins[fcells_j])))
                tau_min[j] = 0.0 if not np.isfinite(val) else val
            return tau_min

        raise TypeError(f"Unsupported tau specification of type {type(tau).__name__}")

    def nodal_tau_values(
        self,
        tau: float | int | Callable[[np.ndarray], np.ndarray] | fem.Function,
    ) -> np.ndarray:
        """Evaluate ``tau(x_j)`` directly at each spatial control DOF coordinate ``x_j``."""
        n_xs = self.n_xs
        if isinstance(tau, (int, float, np.floating, np.integer)):
            return np.full(n_xs, float(tau), dtype=np.float64)
        if isinstance(tau, fem.Function):
            if tau.function_space is not self.V_ctrl and tau.function_space.mesh is not self.control_mesh:
                raise ValueError("fem.Function tau must be defined on control_space.control_mesh.")
            if self.active_ctrl_dofs is not None:
                return np.asarray(tau.x.array[self.active_ctrl_dofs], dtype=np.float64).copy()
            return np.asarray(tau.x.array[:n_xs], dtype=np.float64).copy()
        if callable(tau):
            pts_3xN = np.ascontiguousarray(self.dof_coords[:n_xs].T, dtype=np.float64)
            vals = np.asarray(tau(pts_3xN), dtype=np.float64).reshape(-1)
            if vals.size != n_xs:
                raise ValueError(f"Expected {n_xs} nodal tau values, got shape {vals.shape}.")
            return vals
        raise TypeError(f"Unsupported tau specification of type {type(tau).__name__}")

    def interpolate_boundary_values(self, values: np.ndarray) -> fem.Function:
        """Construct a ``fem.Function`` on ``self.V_ctrl`` from nodal DOF values of length ``n_xs``."""
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
        if arr.size != self.n_xs:
            raise ValueError(f"Expected {self.n_xs} boundary DOF values, got {arr.size}.")
        fn = fem.Function(self.V_ctrl)
        fn.x.array[:] = 0.0
        if self.active_ctrl_dofs is not None:
            fn.x.array[self.active_ctrl_dofs] = arr
        else:
            fn.x.array[: self.n_xs] = arr
        fn.x.scatter_forward()
        return fn


def _pull_back_to_parent_cell(
    pts_3d: np.ndarray,
    cell_coords: np.ndarray,
    cmap_dom: Any,
    tdim_dom: int,
    cell_name: str | None = None,
) -> np.ndarray:
    """Pull physical points ``(M, 3)`` back to reference coordinates ``(M, tdim_dom)`` clamped to cell."""
    xi = np.asarray(cmap_dom.pull_back(pts_3d, cell_coords), dtype=np.float64)
    if xi.ndim == 1:
        xi = xi.reshape(1, -1)
    out = np.empty((xi.shape[0], tdim_dom), dtype=np.float64)
    if cell_name is not None:
        for i in range(xi.shape[0]):
            out[i] = _project_to_ref_cell(xi[i, :tdim_dom], cell_name)
    else:
        for i in range(xi.shape[0]):
            out[i] = _project_to_ref_simplex(xi[i, :tdim_dom], tdim_dom)
    return out


def _assemble_geometric_source_matrix_3d(
    domain: dmesh.Mesh,
    V_fem: fem.FunctionSpace,
    geom_basis: GeometricSurfaceBasis,
    *,
    facet_tags: dmesh.MeshTags | None = None,
    gamma_tags: int | Sequence[int] | None = None,
    marker: Callable[[np.ndarray], np.ndarray] | None = None,
    quad_order: int = 6,
) -> sp.csr_matrix:
    """Assemble 3D surface coupling ``C_src[j, p] = int_Gamma phi_j(x) varphi_p^data(x) dS``."""
    active_facets = _select_active_facets(domain, facet_tags, gamma_tags, marker)
    submesh, emap, _, _ = dmesh.create_submesh(domain, 2, active_facets)
    n_sub = submesh.topology.index_map(2).size_local
    mapped_facets = emap.sub_topology_to_topology(np.arange(n_sub, dtype=np.int32), inverse=False)

    domain.topology.create_connectivity(2, 3)
    f2c = domain.topology.connectivity(2, 3)

    dom_cell_name = domain.topology.cell_name()
    sub_cell_name = submesh.topology.cell_name()

    cmap_dom = _geometry_cmap(domain)
    gdofs_dom = _geometry_dofmap(domain)
    x_dom = domain.geometry.x

    cmap_sub = _geometry_cmap(submesh)
    gdofs_sub = _geometry_dofmap(submesh)[:n_sub]
    x_sub = submesh.geometry.x
    geom_el_sub = basix.create_element(
        basix.ElementFamily.P, submesh.basix_cell(), cmap_sub.degree, cmap_sub.variant
    )

    basix_fem = V_fem.element.basix_element
    dofmap_fem = V_fem.dofmap
    n_fem = dofmap_fem.index_map.size_local * dofmap_fem.index_map_bs
    n_xs = geom_basis.n_xs
    npu, npv = geom_basis.n_panels_u, geom_basis.n_panels_v

    is_quad_sub = sub_cell_name == "quadrilateral"
    if is_quad_sub:
        gp_1d, gw_1d = np.polynomial.legendre.leggauss(max(2, int(quad_order)))
        s_1d = 0.5 * (gp_1d + 1.0)
        w_1d = 0.5 * gw_1d
    else:
        q_pts_tri, q_wts_tri = basix.make_quadrature(submesh.basix_cell(), max(2, int(quad_order)))
        q_pts_tri = np.asarray(q_pts_tri, dtype=np.float64)
        q_wts_tri = np.asarray(q_wts_tri, dtype=np.float64)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    for s_idx in range(n_sub):
        parent_facet = int(mapped_facets[s_idx])
        parent_cells = f2c.links(parent_facet)
        if parent_cells.size == 0:
            continue
        parent_cell = int(parent_cells[0])

        facet_coords = x_sub[gdofs_sub[s_idx]]
        cell_coords = x_dom[gdofs_dom[parent_cell]]
        cell_dofs = dofmap_fem.cell_dofs(parent_cell)

        if is_quad_sub:
            # Split reference quad [0, 1]^2 at any interior panel knot lines of geom_basis
            # (for axis-aligned planar facets, maps cleanly along xi_0 and xi_1)
            c_u, c_v, _ = geom_basis.surface.project_points(facet_coords[:4])
            # Determine if facet edges align with u/v axes for exact knot splitting
            du0, dv0 = float(c_u[1] - c_u[0]), float(c_v[1] - c_v[0])
            du1, dv1 = float(c_u[2] - c_u[0]), float(c_v[2] - c_v[0])
            breaks_0 = [0.0, 1.0]
            breaks_1 = [0.0, 1.0]
            if abs(dv0) < 1e-10 and abs(du1) < 1e-10 and abs(du0) > 1e-12 and abs(dv1) > 1e-12:
                lo_u = int(np.floor(min(c_u[0], c_u[1]) * npu)) + 1
                hi_u = int(np.ceil(max(c_u[0], c_u[1]) * npu)) - 1
                for m_k in range(lo_u, hi_u + 1):
                    s_k = (m_k / float(npu) - c_u[0]) / du0
                    if 1e-7 < s_k < 1.0 - 1e-7:
                        breaks_0.append(float(s_k))
                lo_v = int(np.floor(min(c_v[0], c_v[2]) * npv)) + 1
                hi_v = int(np.ceil(max(c_v[0], c_v[2]) * npv)) - 1
                for m_k in range(lo_v, hi_v + 1):
                    s_k = (m_k / float(npv) - c_v[0]) / dv1
                    if 1e-7 < s_k < 1.0 - 1e-7:
                        breaks_1.append(float(s_k))
            elif abs(du0) < 1e-10 and abs(dv1) < 1e-10 and abs(dv0) > 1e-12 and abs(du1) > 1e-12:
                lo_v = int(np.floor(min(c_v[0], c_v[1]) * npv)) + 1
                hi_v = int(np.ceil(max(c_v[0], c_v[1]) * npv)) - 1
                for m_k in range(lo_v, hi_v + 1):
                    s_k = (m_k / float(npv) - c_v[0]) / dv0
                    if 1e-7 < s_k < 1.0 - 1e-7:
                        breaks_0.append(float(s_k))
                lo_u = int(np.floor(min(c_u[0], c_u[2]) * npu)) + 1
                hi_u = int(np.ceil(max(c_u[0], c_u[2]) * npu)) - 1
                for m_k in range(lo_u, hi_u + 1):
                    s_k = (m_k / float(npu) - c_u[0]) / du1
                    if 1e-7 < s_k < 1.0 - 1e-7:
                        breaks_1.append(float(s_k))
            breaks_0.sort()
            breaks_1.sort()

            q0_list: list[np.ndarray] = []
            w0_list: list[np.ndarray] = []
            for a, b in zip(breaks_0[:-1], breaks_0[1:]):
                if b - a > 1e-14:
                    q0_list.append(a + (b - a) * s_1d)
                    w0_list.append((b - a) * w_1d)
            q1_list: list[np.ndarray] = []
            w1_list: list[np.ndarray] = []
            for a, b in zip(breaks_1[:-1], breaks_1[1:]):
                if b - a > 1e-14:
                    q1_list.append(a + (b - a) * s_1d)
                    w1_list.append((b - a) * w_1d)
            q0 = np.concatenate(q0_list)
            w0 = np.concatenate(w0_list)
            q1 = np.concatenate(q1_list)
            w1 = np.concatenate(w1_list)
            Q0, Q1 = np.meshgrid(q0, q1, indexing="ij")
            q_pts = np.column_stack([Q0.ravel(), Q1.ravel()])
            q_wts = np.outer(w0, w1).ravel()
        else:
            q_pts = q_pts_tri
            q_wts = q_wts_tri

        tab_f = geom_el_sub.tabulate(1, q_pts)
        x_q = tab_f[0, :, :, 0] @ facet_coords  # (nq, 3)
        dx_d0 = tab_f[1, :, :, 0] @ facet_coords
        dx_d1 = tab_f[2, :, :, 0] @ facet_coords
        jac = np.linalg.norm(np.cross(dx_d0, dx_d1), axis=1)
        w_area = q_wts * jac

        u_q, v_q, _ = geom_basis.surface.project_points(x_q)
        Phi_ctrl = geom_basis.eval_basis(u_q, v_q)  # (nq, n_xs) sparse

        xi_q = _pull_back_to_parent_cell(x_q, cell_coords, cmap_dom, 3, cell_name=dom_cell_name)
        Phi_fem = basix_fem.tabulate(0, xi_q)[0, :, :, 0]

        active_j = np.unique(Phi_ctrl.indices)
        if active_j.size == 0:
            continue
        Phi_ctrl_act = Phi_ctrl[:, active_j].toarray()
        loc_block = (Phi_ctrl_act.T * w_area[None, :]) @ Phi_fem

        for i_loc, j_glob in enumerate(active_j):
            for p_loc, p_glob in enumerate(cell_dofs):
                p_int = int(p_glob)
                if p_int < n_fem:
                    val = float(loc_block[i_loc, p_loc])
                    if abs(val) > 1e-18:
                        rows.append(int(j_glob))
                        cols.append(p_int)
                        vals.append(val)

    return sp.coo_matrix(
        (
            np.asarray(vals, dtype=np.float64),
            (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32)),
        ),
        shape=(n_xs, n_fem),
        dtype=np.float64,
    ).tocsr()


def assemble_geometric_source_matrix(
    domain: dmesh.Mesh,
    V_fem: fem.FunctionSpace,
    geom_basis: GeometricBoundaryBasis | GeometricSurfaceBasis,
    *,
    facet_tags: dmesh.MeshTags | None = None,
    gamma_tags: int | Sequence[int] | None = None,
    marker: Callable[[np.ndarray], np.ndarray] | None = None,
    quad_order: int = 6,
) -> sp.csr_matrix:
    """Assemble ``C_src[j, p] = int_Gamma phi_j(x) varphi_p^data(x) dS`` on an arbitrary 2D or 3D FEM mesh."""
    tdim = domain.topology.dim
    if tdim == 3:
        if not isinstance(geom_basis, GeometricSurfaceBasis):
            raise TypeError(
                f"3D domains require GeometricSurfaceBasis, got {type(geom_basis).__name__}."
            )
        return _assemble_geometric_source_matrix_3d(
            domain,
            V_fem,
            geom_basis,
            facet_tags=facet_tags,
            gamma_tags=gamma_tags,
            marker=marker,
            quad_order=quad_order,
        )
    if tdim != 2:
        raise ValueError(f"assemble_geometric_source_matrix supports 2D or 3D domains, got tdim={tdim}.")
    if not isinstance(geom_basis, GeometricBoundaryBasis):
        raise TypeError(
            f"2D domains require GeometricBoundaryBasis, got {type(geom_basis).__name__}."
        )

    active_facets = _select_active_facets(domain, facet_tags, gamma_tags, marker)
    submesh, emap, _, _ = dmesh.create_submesh(domain, 1, active_facets)
    n_sub = submesh.topology.index_map(1).size_local
    mapped_facets = emap.sub_topology_to_topology(np.arange(n_sub, dtype=np.int32), inverse=False)

    domain.topology.create_connectivity(1, tdim)
    f2c = domain.topology.connectivity(1, tdim)

    cmap_dom = _geometry_cmap(domain)
    gdofs_dom = _geometry_dofmap(domain)
    x_dom = domain.geometry.x

    cmap_sub = _geometry_cmap(submesh)
    gdofs_sub = _geometry_dofmap(submesh)[:n_sub]
    x_sub = submesh.geometry.x
    geom_el_sub = basix.create_element(
        basix.ElementFamily.P, submesh.basix_cell(), cmap_sub.degree, cmap_sub.variant
    )

    basix_fem = V_fem.element.basix_element
    dofmap_fem = V_fem.dofmap
    n_fem = dofmap_fem.index_map.size_local * dofmap_fem.index_map_bs
    n_xs = geom_basis.n_xs
    n_panels = geom_basis.n_panels
    is_closed = geom_basis.curve.closed

    gp_ref, gw_ref = np.polynomial.legendre.leggauss(max(2, int(quad_order)))
    s_ref = 0.5 * (gp_ref + 1.0)
    w_ref = 0.5 * gw_ref

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    for s_idx in range(n_sub):
        parent_facet = int(mapped_facets[s_idx])
        parent_cells = f2c.links(parent_facet)
        if parent_cells.size == 0:
            continue
        parent_cell = int(parent_cells[0])

        facet_coords = x_sub[gdofs_sub[s_idx]]  # (n_gnodes_1d, 3)
        cell_coords = x_dom[gdofs_dom[parent_cell]]  # (n_gnodes_2d, 3)
        cell_dofs = dofmap_fem.cell_dofs(parent_cell)

        # Split [0, 1] at any interior panel knot of geom_basis to integrate C^0 kinks cleanly
        end_u, _ = geom_basis.curve.project_points(facet_coords[:2])
        u0, u1 = float(end_u[0]), float(end_u[1])
        du = u1 - u0
        if is_closed:
            if du > 0.5:
                du -= 1.0
            elif du < -0.5:
                du += 1.0
        u1_unw = u0 + du
        breaks = [0.0, 1.0]
        if abs(du) > 1e-12:
            lo_m = int(np.floor(min(u0, u1_unw) * n_panels)) + 1
            hi_m = int(np.ceil(max(u0, u1_unw) * n_panels)) - 1
            for m_k in range(lo_m, hi_m + 1):
                u_k = m_k / float(n_panels)
                s_k = (u_k - u0) / du
                if 1e-7 < s_k < 1.0 - 1e-7:
                    breaks.append(float(s_k))
        breaks.sort()

        s_pts_list: list[np.ndarray] = []
        w_pts_list: list[np.ndarray] = []
        for a, b in zip(breaks[:-1], breaks[1:]):
            ds_seg = b - a
            if ds_seg <= 1e-14:
                continue
            s_pts_list.append(a + ds_seg * s_ref)
            w_pts_list.append(ds_seg * w_ref)

        s_pts = np.concatenate(s_pts_list)
        w_pts = np.concatenate(w_pts_list)

        tab_f = geom_el_sub.tabulate(1, s_pts.reshape(-1, 1))
        x_q = tab_f[0, :, :, 0] @ facet_coords  # (nq, 3)
        dx_ds = tab_f[1, :, :, 0] @ facet_coords  # (nq, 3)
        jac = np.linalg.norm(dx_ds, axis=1)  # (nq,)
        w_arc = w_pts * jac

        u_q, _ = geom_basis.curve.project_points(x_q)
        Phi_ctrl = geom_basis.eval_basis(u_q)  # (nq, n_xs) sparse

        xi_q = _pull_back_to_parent_cell(x_q, cell_coords, cmap_dom, tdim)
        Phi_fem = basix_fem.tabulate(0, xi_q)[0, :, :, 0]  # (nq, n_loc_fem)

        # Local coupling block: (n_xs_active, n_loc_fem)
        active_j = np.unique(Phi_ctrl.indices)
        if active_j.size == 0:
            continue
        Phi_ctrl_act = Phi_ctrl[:, active_j].toarray()  # (nq, n_act_j)
        loc_block = (Phi_ctrl_act.T * w_arc[None, :]) @ Phi_fem  # (n_act_j, n_loc_fem)

        for i_loc, j_glob in enumerate(active_j):
            for p_loc, p_glob in enumerate(cell_dofs):
                p_int = int(p_glob)
                if p_int < n_fem:
                    val = float(loc_block[i_loc, p_loc])
                    if abs(val) > 1e-18:
                        rows.append(int(j_glob))
                        cols.append(p_int)
                        vals.append(val)

    return sp.coo_matrix(
        (np.asarray(vals, dtype=np.float64), (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
        shape=(n_xs, n_fem),
        dtype=np.float64,
    ).tocsr()


def assemble_receiver_eval_matrix(
    domain: dmesh.Mesh,
    V_fem: fem.FunctionSpace,
    receiver_coords: np.ndarray,
    *,
    facet_tags: dmesh.MeshTags | None = None,
    gamma_tags: int | Sequence[int] | None = None,
    marker: Callable[[np.ndarray], np.ndarray] | None = None,
    max_candidates: int = 12,
) -> tuple[sp.csr_matrix, float]:
    """Build sparse point-evaluation matrix ``E[m, p] = varphi_p^data(x_{r,m})`` on 2D or 3D boundaries.

    Projects each receiver coordinate ``x_{r,m}`` onto its closest curved boundary facet of
    ``domain`` (handling ``O(h^{q+1})`` curved-boundary sagitta without point misses), pulls back
    into the parent cell, and tabulates ``V_fem`` so ``E @ u_owned`` evaluates ``u_h(x_{r,m})``.
    """
    tdim = domain.topology.dim
    if tdim not in (2, 3):
        raise ValueError(f"assemble_receiver_eval_matrix supports 2D or 3D domains, got tdim={tdim}.")
    fdim = tdim - 1

    pts = np.asarray(receiver_coords, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    if pts.shape[1] == 2:
        pts_3d = np.column_stack([pts, np.zeros(pts.shape[0], dtype=np.float64)])
    else:
        pts_3d = np.ascontiguousarray(pts[:, :3], dtype=np.float64)

    active_facets = _select_active_facets(domain, facet_tags, gamma_tags, marker)
    submesh, emap, _, _ = dmesh.create_submesh(domain, fdim, active_facets)
    n_sub = submesh.topology.index_map(fdim).size_local
    mapped_facets = emap.sub_topology_to_topology(np.arange(n_sub, dtype=np.int32), inverse=False)

    domain.topology.create_connectivity(fdim, tdim)
    f2c = domain.topology.connectivity(fdim, tdim)

    dom_cell_name = domain.topology.cell_name()
    sub_cell_name = submesh.topology.cell_name()
    n_sub_corners = 4 if sub_cell_name == "quadrilateral" else (fdim + 1)

    cmap_dom = _geometry_cmap(domain)
    gdofs_dom = _geometry_dofmap(domain)
    x_dom = domain.geometry.x

    cmap_sub = _geometry_cmap(submesh)
    gdofs_sub = _geometry_dofmap(submesh)[:n_sub]
    x_sub = submesh.geometry.x
    geom_el_sub = basix.create_element(
        basix.ElementFamily.P, submesh.basix_cell(), cmap_sub.degree, cmap_sub.variant
    )

    centroids = np.mean(x_sub[gdofs_sub[:, :n_sub_corners]], axis=1)
    k_query = min(int(max_candidates), n_sub)
    tree = cKDTree(centroids)
    _, cand_facets = tree.query(pts_3d, k=k_query)
    if k_query == 1:
        cand_facets = cand_facets.reshape(-1, 1)

    basix_fem = V_fem.element.basix_element
    dofmap_fem = V_fem.dofmap
    n_fem = dofmap_fem.index_map.size_local * dofmap_fem.index_map_bs
    n_rec = pts_3d.shape[0]

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    max_snap = 0.0

    for m in range(n_rec):
        pt = pts_3d[m]
        best_s = -1
        best_xi_f = np.zeros(fdim, dtype=np.float64)
        best_dist = float("inf")
        for f_sub in cand_facets[m]:
            s_i = int(f_sub)
            xi_f, dist_f = _closest_point_on_curved_cell(
                pt, x_sub[gdofs_sub[s_i]], geom_el_sub, fdim, cell_name=sub_cell_name
            )
            if dist_f < best_dist:
                best_dist = dist_f
                best_xi_f = xi_f
                best_s = s_i
                if best_dist <= 1e-13:
                    break

        if best_dist > max_snap:
            max_snap = best_dist

        x_snap = geom_el_sub.tabulate(0, best_xi_f.reshape(1, fdim))[0, 0, :, 0] @ x_sub[gdofs_sub[best_s]]
        parent_facet = int(mapped_facets[best_s])
        parent_cell = int(f2c.links(parent_facet)[0])
        xi_cell = _pull_back_to_parent_cell(
            x_snap.reshape(1, 3), x_dom[gdofs_dom[parent_cell]], cmap_dom, tdim, cell_name=dom_cell_name
        )
        phi_vals = basix_fem.tabulate(0, xi_cell)[0, 0, :, 0]
        cell_dofs = dofmap_fem.cell_dofs(parent_cell)
        for p_loc, p_glob in enumerate(cell_dofs):
            p_int = int(p_glob)
            if p_int < n_fem:
                v = float(phi_vals[p_loc])
                if abs(v) > 1e-15:
                    rows.append(m)
                    cols.append(p_int)
                    vals.append(v)

    E = sp.csr_matrix(
        (np.asarray(vals, dtype=np.float64), (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
        shape=(n_rec, n_fem),
        dtype=np.float64,
    )
    return E, float(max_snap)


@dataclass
class GeometricAcquisitionSpace:
    """Mesh-independent control basis paired with forward-side source and discrete-receiver operators.

    The inversion uses only ``geom_basis`` (``G_x``, ``b_x``, ``dof_coords``, support masks);
    the forward data generator uses ``C_src`` for Neumann injection and ``C_rec = Q_rec @ E_rec``
    (discrete point sampling at ``receivers.coords`` + boundary quadrature) for trace acquisition.
    """

    geom_basis: GeometricBoundaryBasis | GeometricSurfaceBasis
    receivers: DiscreteReceiverArray | DiscreteReceiverGrid2D
    C_src: sp.csr_matrix
    E_rec: sp.csr_matrix
    Q_rec: sp.csr_matrix
    C_rec: sp.csr_matrix
    max_projection_distance: float = 0.0

    @property
    def C(self) -> sp.csr_matrix:
        """Alias for source coupling matrix ``C_src``."""
        return self.C_src

    @property
    def n_xs(self) -> int:
        return self.geom_basis.n_xs

    @property
    def n_fem(self) -> int:
        return int(self.C_src.shape[1])

    @property
    def n_receivers(self) -> int:
        return self.receivers.n_receivers

    @property
    def G_x(self) -> sp.csc_matrix:
        return self.geom_basis.G_x

    @property
    def K_x(self) -> sp.csc_matrix:
        return self.geom_basis.K_x

    @property
    def b_x(self) -> np.ndarray:
        return self.geom_basis.b_x

    @property
    def dof_coords(self) -> np.ndarray:
        return self.geom_basis.dof_coords

    @property
    def measure(self) -> float:
        return self.geom_basis.measure

    def min_tau_on_supports(self, tau: float | int | Callable[[np.ndarray], np.ndarray] | Any) -> np.ndarray:
        return self.geom_basis.min_tau_on_supports(tau)

    def nodal_tau_values(self, tau: float | int | Callable[[np.ndarray], np.ndarray] | Any) -> np.ndarray:
        return self.geom_basis.nodal_tau_values(tau)

    def coordinate_rhs(self) -> tuple[np.ndarray, ...]:
        return self.geom_basis.coordinate_rhs()

    def outward_normal_rhs(
        self, normals_fn: Callable[[np.ndarray], np.ndarray] | None = None
    ) -> np.ndarray:
        return self.geom_basis.outward_normal_rhs(normals_fn=normals_fn)

    @classmethod
    def build(
        cls,
        domain: dmesh.Mesh,
        V_fem: fem.FunctionSpace,
        geom_basis: GeometricBoundaryBasis | GeometricSurfaceBasis,
        receivers: DiscreteReceiverArray | DiscreteReceiverGrid2D | None = None,
        *,
        receiver_oversampling: float = 2.0,
        receiver_quadrature: str = "trapezoidal",
        facet_tags: dmesh.MeshTags | None = None,
        gamma_tags: int | Sequence[int] | None = None,
        marker: Callable[[np.ndarray], np.ndarray] | None = None,
        source_quad_order: int = 6,
    ) -> GeometricAcquisitionSpace:
        """Assemble decoupled ``C_src`` and discrete-receiver ``C_rec = Q_rec @ E_rec`` on ``domain``."""
        if receivers is None:
            if isinstance(geom_basis, GeometricSurfaceBasis):
                sub_per_panel = max(2, int(round(float(receiver_oversampling) * geom_basis.degree)))
                if receiver_quadrature == "simpson":
                    if sub_per_panel % 2 == 1:
                        sub_per_panel += 1
                    n_ru = sub_per_panel * geom_basis.n_panels_u + 1
                    n_rv = sub_per_panel * geom_basis.n_panels_v + 1
                elif receiver_quadrature == "gauss_panel":
                    n_ru = 2 * geom_basis.n_panels_u * max(1, int(round(float(receiver_oversampling) * 0.5)))
                    n_rv = 2 * geom_basis.n_panels_v * max(1, int(round(float(receiver_oversampling) * 0.5)))
                else:
                    n_ru = max(3, int(round(float(receiver_oversampling) * geom_basis.shape_2d[0])))
                    n_rv = max(3, int(round(float(receiver_oversampling) * geom_basis.shape_2d[1])))
                receivers = DiscreteReceiverGrid2D.uniform(
                    geom_basis.surface, n_u=n_ru, n_v=n_rv, quadrature=receiver_quadrature
                )
            else:
                sub_per_panel = max(2, int(round(float(receiver_oversampling) * geom_basis.degree)))
                if receiver_quadrature == "simpson":
                    if sub_per_panel % 2 == 1:
                        sub_per_panel += 1
                    n_rec = (
                        sub_per_panel * geom_basis.n_panels
                        if geom_basis.curve.closed
                        else sub_per_panel * geom_basis.n_panels + 1
                    )
                else:
                    n_rec = max(4, int(round(float(receiver_oversampling) * geom_basis.n_xs)))
                    if receiver_quadrature == "gauss_panel" and n_rec % 2 == 1:
                        n_rec += 1
                receivers = DiscreteReceiverArray.uniform(
                    geom_basis.curve, n_receivers=n_rec, quadrature=receiver_quadrature
                )
        C_src = assemble_geometric_source_matrix(
            domain,
            V_fem,
            geom_basis,
            facet_tags=facet_tags,
            gamma_tags=gamma_tags,
            marker=marker,
            quad_order=source_quad_order,
        )
        E_rec, max_snap = assemble_receiver_eval_matrix(
            domain,
            V_fem,
            receivers.coords,
            facet_tags=facet_tags,
            gamma_tags=gamma_tags,
            marker=marker,
        )
        Q_rec = receivers.projection_matrix(geom_basis)  # type: ignore[arg-type]
        C_rec = (Q_rec @ E_rec).tocsr()
        return cls(
            geom_basis=geom_basis,
            receivers=receivers,
            C_src=C_src,
            E_rec=E_rec,
            Q_rec=Q_rec,
            C_rec=C_rec,
            max_projection_distance=max_snap,
        )


def _tabulate_space_at_points(
    mesh: dmesh.Mesh,
    V_src: fem.FunctionSpace,
    pts: np.ndarray,
    max_candidates: int = 12,
) -> sp.csr_matrix:
    """Evaluate all basis functions of ``V_src`` on curved boundary ``mesh`` at points ``pts``."""
    tdim = mesh.topology.dim
    n_src = int(V_src.dofmap.index_map.size_local * V_src.dofmap.index_map_bs)
    n_cells = mesh.topology.index_map(tdim).size_local
    n_pts = int(pts.shape[0])
    if n_pts == 0:
        return sp.csr_matrix((0, n_src), dtype=np.float64)

    cmap = _geometry_cmap(mesh)
    gdofs = _geometry_dofmap(mesh)[:n_cells]
    x_geom = mesh.geometry.x
    geom_el = basix.create_element(
        basix.ElementFamily.P, mesh.basix_cell(), cmap.degree, cmap.variant
    )
    centroids = np.mean(x_geom[gdofs[:, : tdim + 1]], axis=1)
    k_query = min(int(max_candidates), n_cells)
    tree = cKDTree(centroids)
    _, cand_cells = tree.query(pts, k=k_query)
    if k_query == 1:
        cand_cells = cand_cells.reshape(-1, 1)

    basix_el = V_src.element.basix_element
    dofmap = V_src.dofmap

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for a in range(n_pts):
        pt = pts[a]
        best_cell = -1
        best_xi = np.zeros(tdim, dtype=np.float64)
        best_dist = float("inf")
        for cell_idx in cand_cells[a]:
            c_idx = int(cell_idx)
            xi_c, dist_c = _closest_point_on_curved_cell(pt, x_geom[gdofs[c_idx]], geom_el, tdim)
            if dist_c < best_dist:
                best_dist = dist_c
                best_xi = xi_c
                best_cell = c_idx
                if best_dist <= 1e-13:
                    break
        phi_vals = basix_el.tabulate(0, best_xi.reshape(1, -1))[0, 0, :, 0]
        cell_dofs = dofmap.cell_dofs(best_cell)
        for local_i, dof_k in enumerate(cell_dofs):
            v = float(phi_vals[local_i])
            if abs(v) > 1e-15:
                rows.append(a)
                cols.append(int(dof_k))
                vals.append(v)

    return sp.csr_matrix(
        (
            np.asarray(vals, dtype=np.float64),
            (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32)),
        ),
        shape=(n_pts, n_src),
        dtype=np.float64,
    )


def assemble_dirichlet_prolongation(
    domain: dmesh.Mesh,
    V_fem: fem.FunctionSpace,
    control_space: BoundaryControlSpace | GeometricAcquisitionSpace,
    boundary_dofs: np.ndarray,
    *,
    facet_tags: dmesh.MeshTags | None = None,
    gamma_tags: int | Sequence[int] | None = None,
    dirichlet_tags: int | Sequence[int] | None = None,
    marker: Callable[[np.ndarray], np.ndarray] | None = None,
    enforce_zero_on_partial_endpoints: bool = True,
    projection: str = "nodal",
) -> sp.csr_matrix:
    """Build sparse Dirichlet prolongation ``P: V_ctrl(Gamma) -> V_fem(dOmega)`` of shape ``(|B|, N_xs)``.

    Rows correspond to ``boundary_dofs`` (all exterior DOFs on ``dOmega``). Rows outside the
    active boundary ``Gamma`` (and shared corner/endpoint DOFs on ``dGamma`` when ``Gamma subsetneq dOmega``
    and ``enforce_zero_on_partial_endpoints=True``) are strictly zero so homogeneous Dirichlet
    values on ``dOmega \\ Gamma`` are preserved without corner discontinuities.

    - ``projection="nodal"`` (default): pointwise nodal interpolation ``P[b, j] = phi_j(x_b)``.
    - ``projection="l2"`` (recommended for decoupled ``GeometricAcquisitionSpace`` with discrete
      pointwise flux receivers): exact ``L^2(dOmega)`` projection ``M_{B,act} P[act, :] = C_src[:, act]^T``
      using exact panel-by-element Gauss quadrature ``C_src``, eliminating nodal-interpolation
      aliasing when independent control panels do not align with FEM boundary nodes.
    """
    if projection not in ("nodal", "l2"):
        raise ValueError(f"Unsupported projection {projection!r}; expected 'nodal' or 'l2'.")
    b_arr = np.asarray(boundary_dofs, dtype=np.int64).reshape(-1)
    n_B = int(b_arr.size)
    n_xs = int(control_space.n_xs)
    b_pos = {int(g): idx for idx, g in enumerate(b_arr)}

    tdim = domain.topology.dim
    fdim = tdim - 1
    active_facets = _select_active_facets(domain, facet_tags, gamma_tags, marker)
    if dirichlet_tags is not None:
        dir_facets = _select_active_facets(domain, facet_tags, dirichlet_tags)
    else:
        dir_facets = np.unique(dmesh.exterior_facet_indices(domain.topology)).astype(np.int32)
    gamma_dofs = np.unique(fem.locate_dofs_topological(V_fem, fdim, active_facets)).astype(np.int64)

    inactive_facets = np.setdiff1d(dir_facets, active_facets)
    if inactive_facets.size > 0 and enforce_zero_on_partial_endpoints:
        inactive_dofs = np.unique(
            fem.locate_dofs_topological(V_fem, fdim, inactive_facets)
        ).astype(np.int64)
        active_fem_dofs = np.setdiff1d(gamma_dofs, inactive_dofs)
    else:
        active_fem_dofs = gamma_dofs

    if active_fem_dofs.size == 0:
        return sp.csr_matrix((n_B, n_xs), dtype=np.float64)

    missing = [int(d) for d in active_fem_dofs if int(d) not in b_pos]
    if missing:
        raise ValueError(
            f"Active boundary Gamma has {len(missing)} DOF(s) outside boundary_dofs "
            f"(first missing={missing[0]}). Ensure gamma_tags is a subset of dirichlet_tags."
        )
    b_rows = np.array([b_pos[int(d)] for d in active_fem_dofs], dtype=np.int32)

    if projection == "l2" and isinstance(control_space, GeometricAcquisitionSpace):
        from dolfinx.fem import petsc as fem_petsc
        import scipy.sparse.linalg as spla

        n_fem = int(V_fem.dofmap.index_map.size_local * V_fem.dofmap.index_map_bs)
        u_tr = ufl.TrialFunction(V_fem)
        v_te = ufl.TestFunction(V_fem)
        if dirichlet_tags is not None:
            dir_mt = dmesh.meshtags(
                domain,
                fdim,
                dir_facets.astype(np.int32),
                np.ones(dir_facets.size, dtype=np.int32),
            )
            ds_dir = ufl.Measure("ds", domain=domain, subdomain_data=dir_mt)(1)
        else:
            ds_dir = ufl.ds
        M_petsc = fem_petsc.assemble_matrix(fem.form(u_tr * v_te * ds_dir))
        M_petsc.assemble()
        try:
            ai, aj, av = M_petsc.getValuesCSR()
            M_full = sp.csr_matrix((av, aj, ai), shape=(n_fem, n_fem), dtype=np.float64)
        finally:
            M_petsc.destroy()

        M_act = M_full[active_fem_dofs, :][:, active_fem_dofs].tocsc()
        M_act_lu = spla.splu(M_act)
        rhs = control_space.C_src[:, active_fem_dofs].toarray().T  # (n_act, n_xs)
        P_act = M_act_lu.solve(rhs)  # (n_act, n_xs)
        P_dense = np.zeros((n_B, n_xs), dtype=np.float64)
        P_dense[b_rows, :] = P_act
        P_dense[np.abs(P_dense) < 1e-14] = 0.0
        return sp.csr_matrix(P_dense, dtype=np.float64)

    fem_coords = np.asarray(V_fem.tabulate_dof_coordinates()[active_fem_dofs], dtype=np.float64)

    if isinstance(control_space, GeometricAcquisitionSpace):
        gb = control_space.geom_basis
        if isinstance(gb, GeometricSurfaceBasis):
            u_p, v_p, _ = gb.surface.project_points(fem_coords)
            Phi_act = gb.eval_basis(u_p, v_p).tocsr()
        else:
            u_p, _ = gb.curve.project_points(fem_coords)
            Phi_act = gb.eval_basis(u_p).tocsr()
    else:
        Phi_full = _tabulate_space_at_points(
            control_space.control_mesh, control_space.V_ctrl, fem_coords
        )
        if control_space.active_ctrl_dofs is not None:
            Phi_act = Phi_full[:, control_space.active_ctrl_dofs].tocsr()
        else:
            Phi_act = Phi_full.tocsr()

    Phi_coo = Phi_act.tocoo()
    mapped_rows = b_rows[Phi_coo.row]
    return sp.csr_matrix(
        (
            Phi_coo.data.astype(np.float64, copy=False),
            (mapped_rows, Phi_coo.col.astype(np.int32, copy=False)),
        ),
        shape=(n_B, n_xs),
        dtype=np.float64,
    )


def assemble_dirichlet_receiver_weights(
    domain: dmesh.Mesh,
    V_fem: fem.FunctionSpace,
    boundary_dofs: np.ndarray,
    *,
    facet_tags: dmesh.MeshTags | None = None,
    receiver_tags: int | Sequence[int] | None = None,
    marker: Callable[[np.ndarray], np.ndarray] | None = None,
    pde_form: str = "divergence",
) -> np.ndarray:
    """Build nodal receiver evaluation matrix ``Phi_R`` on ``R subset dOmega`` for D-to-N flux traces.

    Returns shape ``(1, |B|)`` containing ``[1_R]`` for ``pde_form='divergence'`` and shape
    ``(3, |B|)`` containing ``[1_R, x1_R, x2_R]`` for ``pde_form='non_divergence'``, with zero
    entries outside the receiver aperture ``R``.
    """
    if pde_form not in ("divergence", "non_divergence"):
        raise ValueError(f"Unsupported pde_form {pde_form!r}; expected 'divergence' or 'non_divergence'.")

    b_arr = np.asarray(boundary_dofs, dtype=np.int64).reshape(-1)
    n_B = int(b_arr.size)
    tdim = domain.topology.dim
    fdim = tdim - 1
    r_facets = _select_active_facets(domain, facet_tags, receiver_tags, marker)
    r_dofs = np.unique(fem.locate_dofs_topological(V_fem, fdim, r_facets)).astype(np.int64)
    in_R = np.isin(b_arr, r_dofs)

    if pde_form == "divergence":
        Phi_R = np.zeros((1, n_B), dtype=np.float64)
        Phi_R[0, in_R] = 1.0
        return Phi_R

    coords_B = np.asarray(V_fem.tabulate_dof_coordinates()[b_arr], dtype=np.float64)
    Phi_R = np.zeros((3, n_B), dtype=np.float64)
    Phi_R[0, in_R] = 1.0
    Phi_R[1, in_R] = coords_B[in_R, 0]
    Phi_R[2, in_R] = coords_B[in_R, 1]
    return Phi_R


def assemble_dirichlet_discrete_receiver_weights(
    receivers_R: DiscreteReceiverArray,
    *,
    pde_form: str = "divergence",
) -> np.ndarray:
    """Build quadrature weight matrix ``W_R`` integrating pointwise flux samples over ``receivers_R``.

    Returns shape ``(1, N_rec_R)`` containing ``[w_R]`` for ``pde_form='divergence'`` and shape
    ``(3, N_rec_R)`` containing ``[w_R, w_R * x1_R, w_R * x2_R]`` for ``pde_form='non_divergence'``,
    so ``S_phi = W_R @ U_rec_R`` approximates ``[-int_R phi * alpha * d_nu u dS]`` strictly from
    pointwise boundary flux readings ``U_rec_R``.
    """
    if pde_form not in ("divergence", "non_divergence"):
        raise ValueError(
            f"Unsupported pde_form {pde_form!r}; expected 'divergence' or 'non_divergence'."
        )
    w = np.asarray(receivers_R.weights, dtype=np.float64).reshape(-1)
    if pde_form == "divergence":
        return w.reshape(1, -1).copy()
    coords = np.asarray(receivers_R.coords, dtype=np.float64)
    return np.vstack([w, w * coords[:, 0], w * coords[:, 1]]).astype(np.float64, copy=False)


def _eval_c_at_points(c: Any, pts_3d: np.ndarray) -> np.ndarray:
    """Evaluate scalar/callable wave speed ``c`` at points of shape ``(N, 3)``."""
    if isinstance(c, (int, float, np.floating)):
        return np.full(pts_3d.shape[0], float(c), dtype=np.float64)
    if callable(c):
        vals = np.asarray(c(pts_3d.T), dtype=np.float64).reshape(-1)
        if vals.size != pts_3d.shape[0]:
            raise ValueError(
                f"Callable c returned {vals.size} values for {pts_3d.shape[0]} receiver points."
            )
        return vals
    raise TypeError(f"Unsupported wave speed c of type {type(c).__name__}; expected float or callable.")


def assemble_dirichlet_direct_flux_matrix(
    domain: dmesh.Mesh,
    V_fem: fem.FunctionSpace,
    receiver_coords: np.ndarray,
    outward_normals: np.ndarray,
    *,
    c: Any = 1.0,
    pde_form: str = "non_divergence",
    facet_tags: dmesh.MeshTags | None = None,
    gamma_tags: int | Sequence[int] | None = None,
    marker: Callable[[np.ndarray], np.ndarray] | None = None,
    max_candidates: int = 12,
) -> tuple[sp.csr_matrix, float]:
    """Build sparse pointwise normal-flux trace matrix ``E_dnu`` of shape ``(N_rec, N_fem)``.

    For each receiver point ``x_{r,m}`` with outward unit normal ``nu_m``, snaps ``x_{r,m}`` onto
    the closest curved boundary facet, pulls back to the parent 2D element, computes physical basis
    gradients ``grad varphi_p(x_{snap}) = J^{-T} grad_hat varphi_p(xi)``, and stores
    ``E_dnu[m, p] = -alpha(x_{snap}) * (nu_m . grad varphi_p(x_{snap}))``, where ``alpha = 1`` for
    ``pde_form='non_divergence'`` and ``alpha = c^2`` for ``pde_form='divergence'``.

    When applied to the full FEM nodal vector ``u_full = u_I + u_B``, ``(E_dnu @ u_full)[m]`` is the
    direct pointwise boundary flux reading ``-alpha(x_m) * d_nu u_h(x_m)`` (matching the sign of
    ``D`` and ``S_*``).
    """
    tdim = domain.topology.dim
    if tdim != 2:
        raise ValueError(
            f"assemble_dirichlet_direct_flux_matrix currently supports 2D domains, got tdim={tdim}."
        )
    if pde_form not in ("divergence", "non_divergence"):
        raise ValueError(
            f"Unsupported pde_form {pde_form!r}; expected 'divergence' or 'non_divergence'."
        )

    pts = np.asarray(receiver_coords, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    if pts.shape[1] == 2:
        pts_3d = np.column_stack([pts, np.zeros(pts.shape[0], dtype=np.float64)])
    else:
        pts_3d = np.ascontiguousarray(pts[:, :3], dtype=np.float64)

    nu_arr = np.asarray(outward_normals, dtype=np.float64)
    if nu_arr.ndim == 1:
        nu_arr = nu_arr.reshape(1, -1)
    nu_2d = np.ascontiguousarray(nu_arr[:, :2], dtype=np.float64)
    if nu_2d.shape[0] != pts_3d.shape[0]:
        raise ValueError(
            f"outward_normals count {nu_2d.shape[0]} != receiver_coords count {pts_3d.shape[0]}."
        )

    active_facets = _select_active_facets(domain, facet_tags, gamma_tags, marker)
    submesh, emap, _, _ = dmesh.create_submesh(domain, 1, active_facets)
    n_sub = submesh.topology.index_map(1).size_local
    mapped_facets = emap.sub_topology_to_topology(np.arange(n_sub, dtype=np.int32), inverse=False)

    domain.topology.create_connectivity(1, tdim)
    f2c = domain.topology.connectivity(1, tdim)

    cmap_dom = _geometry_cmap(domain)
    gdofs_dom = _geometry_dofmap(domain)
    x_dom = domain.geometry.x
    geom_el_dom = basix.create_element(
        basix.ElementFamily.P, domain.basix_cell(), cmap_dom.degree, cmap_dom.variant
    )

    cmap_sub = _geometry_cmap(submesh)
    gdofs_sub = _geometry_dofmap(submesh)[:n_sub]
    x_sub = submesh.geometry.x
    geom_el_sub = basix.create_element(
        basix.ElementFamily.P, submesh.basix_cell(), cmap_sub.degree, cmap_sub.variant
    )

    centroids = np.mean(x_sub[gdofs_sub[:, :2]], axis=1)
    k_query = min(int(max_candidates), n_sub)
    tree = cKDTree(centroids)
    _, cand_facets = tree.query(pts_3d, k=k_query)
    if k_query == 1:
        cand_facets = cand_facets.reshape(-1, 1)

    basix_fem = V_fem.element.basix_element
    dofmap_fem = V_fem.dofmap
    n_fem = dofmap_fem.index_map.size_local * dofmap_fem.index_map_bs
    n_rec = pts_3d.shape[0]

    snap_pts = np.empty((n_rec, 3), dtype=np.float64)
    snap_cells = np.empty(n_rec, dtype=np.int32)
    snap_xis = np.empty((n_rec, 2), dtype=np.float64)
    max_snap = 0.0

    for m in range(n_rec):
        pt = pts_3d[m]
        best_s = -1
        best_xi_f = np.zeros(1, dtype=np.float64)
        best_dist = float("inf")
        for f_sub in cand_facets[m]:
            s_i = int(f_sub)
            xi_f, dist_f = _closest_point_on_curved_cell(pt, x_sub[gdofs_sub[s_i]], geom_el_sub, 1)
            if dist_f < best_dist:
                best_dist = dist_f
                best_xi_f = xi_f
                best_s = s_i
                if best_dist <= 1e-13:
                    break
        if best_dist > max_snap:
            max_snap = best_dist
        x_snap = geom_el_sub.tabulate(0, best_xi_f.reshape(1, 1))[0, 0, :, 0] @ x_sub[gdofs_sub[best_s]]
        parent_facet = int(mapped_facets[best_s])
        parent_cell = int(f2c.links(parent_facet)[0])
        xi_cell = _pull_back_to_parent_cell(
            x_snap.reshape(1, 3), x_dom[gdofs_dom[parent_cell]], cmap_dom, tdim
        )
        snap_pts[m] = x_snap
        snap_cells[m] = parent_cell
        snap_xis[m] = xi_cell[0, :2]

    alpha_vals = (
        _eval_c_at_points(c, snap_pts) ** 2
        if pde_form == "divergence"
        else np.ones(n_rec, dtype=np.float64)
    )

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    for m in range(n_rec):
        parent_cell = int(snap_cells[m])
        xi_c = snap_xis[m : m + 1, :]
        cell_coords = x_dom[gdofs_dom[parent_cell]][:, :2]
        tab_g = geom_el_dom.tabulate(1, xi_c)
        dx_dxi0 = tab_g[1, 0, :, 0] @ cell_coords
        dx_dxi1 = tab_g[2, 0, :, 0] @ cell_coords
        J = np.column_stack([dx_dxi0, dx_dxi1])  # (2, 2)

        tab_phi = basix_fem.tabulate(1, xi_c)
        dphi_dxi = np.vstack([tab_phi[1, 0, :, 0], tab_phi[2, 0, :, 0]])  # (2, n_loc)
        grad_phi = np.linalg.solve(J.T, dphi_dxi)  # (2, n_loc)
        dnu_phi = -(float(alpha_vals[m])) * (nu_2d[m] @ grad_phi)  # (n_loc,)

        cell_dofs = dofmap_fem.cell_dofs(parent_cell)
        for p_loc, p_glob in enumerate(cell_dofs):
            p_int = int(p_glob)
            if p_int < n_fem:
                v = float(dnu_phi[p_loc])
                if abs(v) > 1e-15:
                    rows.append(m)
                    cols.append(p_int)
                    vals.append(v)

    E_dnu = sp.csr_matrix(
        (
            np.asarray(vals, dtype=np.float64),
            (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32)),
        ),
        shape=(n_rec, n_fem),
        dtype=np.float64,
    )
    return E_dnu, float(max_snap)


@dataclass
class ConsistentBoundaryFluxOperator:
    """Super-convergent Gresho-Sani pointwise boundary flux extractor ``g_h(x_m) = (E_rec_B @ M_B^{-1} (-r_B))[m]``.

    Solves the 1D boundary mass system ``M_B g_B = -r_B`` on ``dOmega`` (factored once via sparse LU)
    to recover the continuous ``O(h^{p+1})`` flux density ``g_h in V_h|_{dOmega}`` and evaluates it
    pointwise at independent receiver coordinates ``x_{r,m}``.
    """

    E_rec_B: sp.csr_matrix
    M_B_lu: Any
    boundary_dofs: np.ndarray
    max_projection_distance: float = 0.0

    @property
    def n_receivers(self) -> int:
        return int(self.E_rec_B.shape[0])

    def apply(self, r_B: np.ndarray) -> np.ndarray:
        """Convert variational reaction ``r_B`` to pointwise flux samples ``-alpha * d_nu u(x_{r,m})``."""
        g_B = self.M_B_lu.solve(-np.asarray(r_B, dtype=np.float64).reshape(-1))
        return np.asarray(self.E_rec_B @ g_B, dtype=np.float64)


def assemble_dirichlet_consistent_flux_operator(
    domain: dmesh.Mesh,
    V_fem: fem.FunctionSpace,
    boundary_dofs: np.ndarray,
    receiver_coords: np.ndarray,
    *,
    facet_tags: dmesh.MeshTags | None = None,
    gamma_tags: int | Sequence[int] | None = None,
    dirichlet_tags: int | Sequence[int] | None = None,
    marker: Callable[[np.ndarray], np.ndarray] | None = None,
) -> ConsistentBoundaryFluxOperator:
    """Assemble ``ConsistentBoundaryFluxOperator`` mapping ``r_B`` to pointwise flux at ``receiver_coords``."""
    from dolfinx.fem import petsc as fem_petsc
    import scipy.sparse.linalg as spla

    b_arr = np.asarray(boundary_dofs, dtype=np.int64).reshape(-1)
    n_fem = int(V_fem.dofmap.index_map.size_local * V_fem.dofmap.index_map_bs)

    u_tr = ufl.TrialFunction(V_fem)
    v_te = ufl.TestFunction(V_fem)
    if dirichlet_tags is not None:
        fdim = domain.topology.dim - 1
        dir_facets = _select_active_facets(domain, facet_tags, dirichlet_tags)
        dir_mt = dmesh.meshtags(
            domain,
            fdim,
            dir_facets.astype(np.int32),
            np.ones(dir_facets.size, dtype=np.int32),
        )
        ds_dir = ufl.Measure("ds", domain=domain, subdomain_data=dir_mt)(1)
    else:
        ds_dir = ufl.ds
    a_bdy = fem.form(u_tr * v_te * ds_dir)
    M_petsc = fem_petsc.assemble_matrix(a_bdy)
    M_petsc.assemble()
    try:
        ai, aj, av = M_petsc.getValuesCSR()
        M_full = sp.csr_matrix((av, aj, ai), shape=(n_fem, n_fem), dtype=np.float64)
    finally:
        M_petsc.destroy()

    M_B = M_full[b_arr, :][:, b_arr].tocsc()
    M_B_lu = spla.splu(M_B)

    E_full, max_snap = assemble_receiver_eval_matrix(
        domain,
        V_fem,
        receiver_coords,
        facet_tags=facet_tags,
        gamma_tags=gamma_tags,
        marker=marker,
    )
    E_rec_B = E_full[:, b_arr].tocsr()
    return ConsistentBoundaryFluxOperator(
        E_rec_B=E_rec_B,
        M_B_lu=M_B_lu,
        boundary_dofs=b_arr.copy(),
        max_projection_distance=float(max_snap),
    )
