"""General curved-domain FEniCSx factored viscous eikonal Travel-Time Oracle."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import concurrent.futures
from dataclasses import dataclass, field
import hashlib
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
from typing import Any, Literal
import warnings

import basix
from dolfinx import fem, geometry as dgeom, mesh as dmesh
from dolfinx.fem import petsc as fem_petsc
import numpy as np
from petsc4py import PETSc
from scipy.spatial import cKDTree
import ufl

from bcm.spatial import _select_active_facets
from bcm.travel_time.base import TravelTimeOracle
from wave_solver.meshing import _geometry_cmap, _geometry_dofmap
from wave_solver.sources import (
    SpatialSourceLike,
    create_lagrange_space,
    interpolate_spatial_into,
)


@dataclass
class EikonalSolveDiagnostics:
    """Convergence and viscosity-continuation diagnostics for a single eikonal solve."""

    betas: tuple[float, ...]
    epsilons: list[float] = field(default_factory=list)
    converged_reasons: list[int] = field(default_factory=list)
    iterations: list[int] = field(default_factory=list)
    residual_norms: list[float] = field(default_factory=list)
    used_fallback: bool = False
    last_two_gamma_linf_diff: float = 0.0

    @property
    def all_converged(self) -> bool:
        return bool(self.converged_reasons) and all(r > 0 for r in self.converged_reasons)

    @property
    def max_residual(self) -> float:
        return max(self.residual_norms) if self.residual_norms else float("inf")


def _compute_median_circumradius(domain: dmesh.Mesh) -> float:
    """Compute characteristic mesh size ``h_mesh`` as the median cell circumradius."""
    tdim = domain.topology.dim
    n_cells = domain.topology.index_map(tdim).size_local
    corner_dofs = _geometry_dofmap(domain)[:n_cells, : tdim + 1]
    coords = domain.geometry.x[corner_dofs]
    if tdim == 2:
        v0, v1, v2 = coords[:, 0, :2], coords[:, 1, :2], coords[:, 2, :2]
        a = np.linalg.norm(v1 - v0, axis=1)
        b = np.linalg.norm(v2 - v1, axis=1)
        c = np.linalg.norm(v0 - v2, axis=1)
        area = 0.5 * np.abs((v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1]) - (v1[:, 1] - v0[:, 1]) * (v2[:, 0] - v0[:, 0]))
        r_circ = (a * b * c) / np.maximum(4.0 * area, 1e-15)
        return float(np.median(r_circ))
    if tdim == 1:
        return float(np.median(0.5 * np.linalg.norm(coords[:, 1] - coords[:, 0], axis=1)))
    raise ValueError(f"Unsupported topological dimension {tdim} for eikonal circumradius.")


def _subdivided_triangle_quadrature(subdivisions: int, degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Build a composite Gauss quadrature rule on the reference triangle split into ``subdivisions^2`` sub-triangles."""
    k = max(1, int(subdivisions))
    base_pts, base_wts = basix.make_quadrature(basix.CellType.triangle, max(1, int(degree)))
    base_pts = np.asarray(base_pts, dtype=np.float64)
    base_wts = np.asarray(base_wts, dtype=np.float64)
    inv_k = 1.0 / float(k)
    wt_scale = inv_k * inv_k

    all_pts: list[np.ndarray] = []
    all_wts: list[np.ndarray] = []

    for i in range(k):
        for j in range(k - i):
            # Upward sub-triangle: (i/k, j/k), ((i+1)/k, j/k), (i/k, (j+1)/k)
            p_up = np.empty_like(base_pts)
            p_up[:, 0] = (i + base_pts[:, 0]) * inv_k
            p_up[:, 1] = (j + base_pts[:, 1]) * inv_k
            all_pts.append(p_up)
            all_wts.append(base_wts * wt_scale)

            # Downward sub-triangle if strictly interior to reference triangle
            if i + j < k - 1:
                # Vertices: ((i+1)/k, (j+1)/k), (i/k, (j+1)/k), ((i+1)/k, j/k)
                p_dn = np.empty_like(base_pts)
                p_dn[:, 0] = (i + 1.0 - base_pts[:, 0]) * inv_k
                p_dn[:, 1] = (j + 1.0 - base_pts[:, 1]) * inv_k
                all_pts.append(p_dn)
                all_wts.append(base_wts * wt_scale)

    return np.vstack(all_pts), np.concatenate(all_wts)


def _pad_to_3d(pts: np.ndarray) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] == 3:
        return np.ascontiguousarray(arr, dtype=np.float64)
    if arr.shape[1] == 2:
        out = np.zeros((arr.shape[0], 3), dtype=np.float64)
        out[:, :2] = arr
        return out
    raise ValueError(f"Expected point array of shape (M, 2) or (M, 3), got {arr.shape}.")


def _point_cache_key(pt: np.ndarray, gdim: int) -> tuple[float, ...]:
    arr = np.asarray(pt, dtype=np.float64).reshape(-1)[:gdim]
    return tuple(round(float(v), 10) for v in arr)


def _worker_solve_eikonal_chunk(
    args: tuple[dict[str, Any], np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Top-level picklable worker solving factored eikonal for a subset of boundary points."""
    spec, src_indices, pts_gamma = args
    from mpi4py import MPI

    built = spec["mesh_factory"](comm=MPI.COMM_SELF)
    if hasattr(built, "mesh"):
        domain = built.mesh
        facet_tags = built.facet_tags
    else:
        domain = built
        facet_tags = None

    oracle = FEniCSxEikonalOracle(
        domain=domain,
        c=spec["c"],
        facet_tags=facet_tags,
        gamma_tags=spec.get("gamma_tags"),
        eikonal_degree=int(spec.get("eikonal_degree", 2)),
        betas_point=tuple(spec.get("betas_point", (2.0, 0.5, 0.12, 0.03, 0.01))),
        betas_gamma=tuple(spec.get("betas_gamma", (1.5, 0.5, 0.16))),
        snes_rtol=float(spec.get("snes_rtol", 1e-11)),
        snes_atol=float(spec.get("snes_atol", 1e-11)),
        snes_max_it=int(spec.get("snes_max_it", 50)),
    )
    try:
        n_sub = int(src_indices.size)
        n_all = int(pts_gamma.shape[0])
        rows = np.empty((n_sub, n_all), dtype=np.float64)
        tau_block = np.empty((n_sub, oracle._n_dofs), dtype=np.float64)
        for local_i, j in enumerate(src_indices):
            x0 = pts_gamma[int(j)]
            tau_arr, _c0, _diag = oracle._solve_point_factor(x0)
            tau_block[local_i, :] = tau_arr
            rows[local_i, :] = oracle.distance_from_point(x0, pts_gamma)
        return src_indices, rows, tau_block
    finally:
        oracle.close()


class FEniCSxEikonalOracle(TravelTimeOracle):
    """Default curved-domain, variable-speed Travel-Time Oracle using FEniCSx + PETSc SNES.

    Uses:
    - Multiplicative factored viscous eikonal ``u(x) = u_0(x) * tau(x)`` with PETSc SNES
      Newton-linesearch continuation for point-source distances ``d_g(x_0, p)``.
    - Screened-Poisson Varadhan warm start + viscous eikonal SNES polish for ``d_g(p, Gamma)``.
    - Subdivided curved-cell composite Gauss quadrature for unweighted Euclidean volumes
      ``Vol_e(M(tau))``.
    """

    def __init__(
        self,
        domain: dmesh.Mesh,
        c: SpatialSourceLike = 1.0,
        *,
        facet_tags: dmesh.MeshTags | None = None,
        gamma_tags: int | Sequence[int] | None = None,
        marker: Callable[[np.ndarray], np.ndarray] | None = None,
        eikonal_degree: int = 2,
        betas_point: Sequence[float] = (2.0, 0.5, 0.12, 0.03, 0.01),
        betas_gamma: Sequence[float] = (1.5, 0.5, 0.16),
        snes_rtol: float = 1e-11,
        snes_atol: float = 1e-11,
        snes_max_it: int = 50,
        quad_subdivisions: int = 4,
        quad_degree: int = 3,
        cache_dir: str | Path | None = None,
        n_workers: int = 1,
        worker_spec: dict[str, Any] | None = None,
    ) -> None:
        if domain.comm.size > 1:
            raise ValueError("FEniCSxEikonalOracle requires a serial (MPI.COMM_SELF) mesh.")
        if eikonal_degree < 1:
            raise ValueError(f"eikonal_degree must be >= 1, got {eikonal_degree}.")

        self.domain = domain
        self.gdim = int(domain.geometry.dim)
        self.tdim = int(domain.topology.dim)
        self.facet_tags = facet_tags
        self.gamma_tags = gamma_tags
        self.marker = marker
        self.eikonal_degree = int(eikonal_degree)
        self.betas_point = tuple(float(b) for b in betas_point)
        self.betas_gamma = tuple(float(b) for b in betas_gamma)
        self.snes_rtol = float(snes_rtol)
        self.snes_atol = float(snes_atol)
        self.snes_max_it = int(snes_max_it)
        self.quad_subdivisions = int(quad_subdivisions)
        self.quad_degree = int(quad_degree)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.n_workers = max(1, int(n_workers))
        self._worker_spec = dict(worker_spec) if worker_spec is not None else None

        # Continuous Lagrange eikonal space
        self.V_eik = create_lagrange_space(domain, self.eikonal_degree, lagrange_variant="equispaced")
        self._n_dofs = int(self.V_eik.dofmap.index_map.size_local * self.V_eik.dofmap.index_map_bs)
        self._dof_coords = np.asarray(self.V_eik.tabulate_dof_coordinates()[: self._n_dofs], dtype=np.float64)
        self._dof_tree = cKDTree(self._dof_coords[:, : self.gdim])

        # Interpolate wave speed c(x) into V_eik
        self.c_func = fem.Function(self.V_eik, name="eikonal_speed")
        interpolate_spatial_into(self.c_func, c)
        c_arr = np.asarray(self.c_func.x.array[: self._n_dofs], dtype=np.float64)
        if np.any(c_arr <= 0.0) or not np.all(np.isfinite(c_arr)):
            raise ValueError("Wave speed c(x) must be strictly positive and finite everywhere.")
        self.c_min = float(np.min(c_arr))
        self.c_max = float(np.max(c_arr))
        self.h_mesh = _compute_median_circumradius(domain)
        self.eta = 1e-10 * self.h_mesh
        self.delta = 1e-6 / self.c_max

        # Active boundary Gamma facets & DOFs
        self.active_facets = _select_active_facets(domain, facet_tags, gamma_tags, marker)
        fdim = self.tdim - 1
        self.gamma_dofs = np.asarray(
            fem.locate_dofs_topological(self.V_eik, fdim, self.active_facets), dtype=np.int32
        )
        self.gamma_coords = self._dof_coords[self.gamma_dofs, : self.gdim].copy()

        # Geometry trees for point evaluation and domain membership
        self._bb_tree = dgeom.bb_tree(domain, self.tdim)
        n_cells = domain.topology.index_map(self.tdim).size_local
        self._all_cells = np.arange(n_cells, dtype=np.int32)
        self._midpoint_tree = dgeom.create_midpoint_tree(domain, self.tdim, self._all_cells)
        self._boundary_snap_tol = max(1e-2 * self.h_mesh, 1e-5)

        # In-memory caches
        self._point_cache: dict[tuple[float, ...], tuple[np.ndarray, float, EikonalSolveDiagnostics]] = {}
        self._point_quad_cache: dict[tuple[float, ...], np.ndarray] = {}
        self._gamma_field: fem.Function | None = None
        self._gamma_diagnostics: EikonalSolveDiagnostics | None = None
        self._gamma_quad_vals: np.ndarray | None = None
        self._last_point_diagnostics: EikonalSolveDiagnostics | None = None
        self._last_d_gamma_asymmetry: float = 0.0
        self._quad_data: dict[str, np.ndarray] | None = None
        self._gamma_boundary_quad_u: np.ndarray | None = None

        # Pre-compute deterministic fingerprint for optional disk cache
        self._fingerprint = self._compute_fingerprint()

        # Reusable compiled point-source SNES solver (built lazily on first point solve)
        self._point_problem: Any = None
        self._tau_fn: fem.Function | None = None
        self._x0_const: fem.Constant | None = None
        self._c0_const: fem.Constant | None = None
        self._eps_const: fem.Constant | None = None
        self._point_bcs: list[fem.DirichletBC] = []
        self._eval_fn = fem.Function(self.V_eik, name="eikonal_eval")

    def _compute_fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(np.asarray(self.domain.geometry.x, dtype=np.float64).tobytes())
        h.update(np.asarray(self.active_facets, dtype=np.int32).tobytes())
        h.update(np.asarray(self.c_func.x.array[: self._n_dofs], dtype=np.float64).tobytes())
        h.update(
            f"deg={self.eikonal_degree}|bp={self.betas_point}|bg={self.betas_gamma}".encode("ascii")
        )
        return h.hexdigest()[:16]

    def close(self) -> None:
        """Release PETSc solver resources held by this oracle."""
        self._point_problem = None

    def __enter__(self) -> FEniCSxEikonalOracle:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    @property
    def last_point_diagnostics(self) -> EikonalSolveDiagnostics | None:
        """Diagnostics from the most recent ``distance_from_point`` solve."""
        return self._last_point_diagnostics

    @property
    def gamma_diagnostics(self) -> EikonalSolveDiagnostics | None:
        """Diagnostics from the ``distance_to_gamma`` solve."""
        return self._gamma_diagnostics

    @property
    def last_d_gamma_asymmetry(self) -> float:
        """Raw ``||D_Gamma - D_Gamma^T||_inf`` recorded before symmetrization."""
        return float(self._last_d_gamma_asymmetry)

    def _locate_cells(
        self,
        pts_3d: np.ndarray,
        *,
        allow_boundary_snap: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Locate containing cell index for each 3D point, optionally snapping curved-boundary points."""
        candidates = dgeom.compute_collisions_points(self._bb_tree, pts_3d)
        colliding = dgeom.compute_colliding_cells(self.domain, candidates, pts_3d)
        n_pts = pts_3d.shape[0]
        cells = np.full(n_pts, -1, dtype=np.int32)
        missing_idx: list[int] = []
        for i in range(n_pts):
            links = colliding.links(i)
            if len(links) > 0:
                cells[i] = int(links[0])
            else:
                missing_idx.append(i)

        eval_pts = pts_3d.copy()
        if missing_idx and allow_boundary_snap:
            miss_arr = np.asarray(missing_idx, dtype=np.int64)
            miss_pts = pts_3d[miss_arr]
            closest_cells = dgeom.compute_closest_entity(
                self._bb_tree, self._midpoint_tree, self.domain, miss_pts
            )
            # Verify point is genuinely close to the mesh (within curved-boundary tolerance)
            dists_dof, near_dofs = self._dof_tree.query(miss_pts[:, : self.gdim], k=1)
            for k, idx_i in enumerate(miss_arr):
                if float(dists_dof[k]) <= max(self._boundary_snap_tol, 0.75 * self.h_mesh):
                    cells[idx_i] = int(closest_cells[k])
                    # Snap slightly exterior curved-boundary point onto nearest mesh DOF only if needed
                    # Only snap coordinates if practically coincident with a mesh DOF
                    if float(dists_dof[k]) <= 1e-4 * self.h_mesh:
                        eval_pts[idx_i] = self._dof_coords[int(near_dofs[k])]
        return cells, eval_pts

    def contains_point(self, x: np.ndarray) -> bool:
        pts_3d = _pad_to_3d(x)
        candidates = dgeom.compute_collisions_points(self._bb_tree, pts_3d)
        colliding = dgeom.compute_colliding_cells(self.domain, candidates, pts_3d)
        if len(colliding.links(0)) > 0:
            return True
        # Allow tiny curved-boundary sagitta tolerance relative to closest cell
        closest_cell = dgeom.compute_closest_entity(
            self._bb_tree, self._midpoint_tree, self.domain, pts_3d
        )
        sq_dist = float(dgeom.squared_distance(self.domain, self.tdim, closest_cell, pts_3d)[0])
        return sq_dist <= (1e-3 * self.h_mesh) ** 2

    def _eval_function_at_points(self, fn: fem.Function, eval_pts: np.ndarray) -> np.ndarray:
        pts_3d = _pad_to_3d(eval_pts)
        cells, safe_pts = self._locate_cells(pts_3d, allow_boundary_snap=True)
        if np.any(cells < 0):
            bad = np.flatnonzero(cells < 0)
            raise ValueError(f"Points outside mesh domain at indices {bad[:5].tolist()}: {pts_3d[bad[0]]}")
        vals = fn.eval(safe_pts, cells)
        return np.asarray(vals, dtype=np.float64).reshape(-1)

    def _eval_speed_at_point(self, x0: np.ndarray) -> float:
        return float(self._eval_function_at_points(self.c_func, np.asarray(x0, dtype=np.float64).reshape(1, -1))[0])

    def _ensure_point_solver(self) -> None:
        if self._point_problem is not None:
            return

        self._tau_fn = fem.Function(self.V_eik, name="eikonal_tau")
        self._x0_const = fem.Constant(self.domain, np.zeros(self.gdim, dtype=PETSc.ScalarType))
        self._c0_const = fem.Constant(self.domain, PETSc.ScalarType(1.0))
        self._eps_const = fem.Constant(self.domain, PETSc.ScalarType(self.betas_point[0] * self.h_mesh / self.c_min))

        x = ufl.SpatialCoordinate(self.domain)
        v = ufl.TestFunction(self.V_eik)
        r2 = sum((x[d] - self._x0_const[d]) ** 2 for d in range(self.gdim))
        u0 = ufl.sqrt(r2 + self.eta * self.eta) / self._c0_const
        grad_u = self._tau_fn * ufl.grad(u0) + u0 * ufl.grad(self._tau_fn)
        norm_grad_u = ufl.sqrt(ufl.inner(grad_u, grad_u) + self.delta * self.delta)

        F_form = (norm_grad_u - 1.0 / self.c_func) * v * ufl.dx + self._eps_const * ufl.inner(
            ufl.grad(self._tau_fn), ufl.grad(v)
        ) * ufl.dx
        J_form = ufl.derivative(F_form, self._tau_fn)

        petsc_opts = {
            "snes_type": "newtonls",
            "snes_linesearch_type": "bt",
            "snes_rtol": self.snes_rtol,
            "snes_atol": self.snes_atol,
            "snes_stol": 1e-14,
            "snes_max_it": self.snes_max_it,
            "ksp_type": "preonly",
            "pc_type": "lu",
        }
        prefix = f"eik_pt_{id(self) & 0xFFFF:x}_"
        self._point_bcs = []
        self._point_problem = fem_petsc.NonlinearProblem(
            F_form,
            self._tau_fn,
            bcs=self._point_bcs,
            J=J_form,
            petsc_options_prefix=prefix,
            petsc_options=petsc_opts,
        )

    def _disk_cache_path(self, key_name: str) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"eikonal_{self._fingerprint}_{key_name}.npz"

    def _solve_point_factor(self, x0: np.ndarray) -> tuple[np.ndarray, float, EikonalSolveDiagnostics]:
        x0_arr = np.asarray(x0, dtype=np.float64).reshape(-1)[: self.gdim]
        key = _point_cache_key(x0_arr, self.gdim)
        cached = self._point_cache.get(key)
        if cached is not None:
            self._last_point_diagnostics = cached[2]
            return cached

        # Optional disk cache lookup
        pt_tag = hashlib.sha256(repr(key).encode("ascii")).hexdigest()[:12]
        disk_path = self._disk_cache_path(f"pt_{pt_tag}")
        if disk_path is not None and disk_path.exists():
            with np.load(disk_path, allow_pickle=False) as data:
                tau_arr = np.asarray(data["tau"], dtype=np.float64)
                c0_val = float(data["c0"])
                diag = EikonalSolveDiagnostics(
                    betas=self.betas_point,
                    epsilons=data["epsilons"].tolist(),
                    converged_reasons=data["reasons"].tolist(),
                    iterations=data["iterations"].tolist(),
                    residual_norms=data["residuals"].tolist(),
                    used_fallback=bool(data["used_fallback"]),
                    last_two_gamma_linf_diff=float(data["last_two_gamma_linf_diff"]),
                )
            entry = (tau_arr, c0_val, diag)
            self._point_cache[key] = entry
            self._last_point_diagnostics = diag
            return entry

        self._ensure_point_solver()
        assert self._tau_fn is not None
        assert self._x0_const is not None
        assert self._c0_const is not None
        assert self._eps_const is not None
        assert self._point_problem is not None

        c0_val = self._eval_speed_at_point(x0_arr)
        self._x0_const.value[:] = x0_arr
        self._c0_const.value = PETSc.ScalarType(c0_val)

        # Pin tau = 1.0 at the DOF closest to x0
        _, pin_idx = self._dof_tree.query(x0_arr, k=1)
        pin_dof = np.array([int(pin_idx)], dtype=np.int32)
        self._point_bcs[:] = [fem.dirichletbc(PETSc.ScalarType(1.0), pin_dof, self.V_eik)]

        # Initialize tau^(0) = 1.0
        self._tau_fn.x.array[:] = 1.0
        self._tau_fn.x.scatter_forward()

        diag = EikonalSolveDiagnostics(betas=self.betas_point)
        prev_tau = self._tau_fn.x.array[: self._n_dofs].copy()
        prev_u_gamma: np.ndarray | None = None
        r_gamma = np.sqrt(
            np.sum((self.gamma_coords - x0_arr[None, :]) ** 2, axis=1) + self.eta * self.eta
        ) / c0_val

        for step_idx, beta in enumerate(self.betas_point):
            eps_k = float(beta) * self.h_mesh / self.c_min
            self._eps_const.value = PETSc.ScalarType(eps_k)
            diag.epsilons.append(eps_k)

            self._point_problem.solve()
            snes = self._point_problem.solver
            reason = int(snes.getConvergedReason())
            n_it = int(snes.getIterationNumber())
            res_norm = float(snes.getFunctionNorm())
            diag.converged_reasons.append(reason)
            diag.iterations.append(n_it)
            diag.residual_norms.append(res_norm)

            cur_tau = self._tau_fn.x.array[: self._n_dofs].copy()
            if reason <= 0 or not np.all(np.isfinite(cur_tau)) or np.any(cur_tau <= 0.0):
                if step_idx == 0:
                    raise RuntimeError(
                        f"Factored eikonal SNES failed at initial beta={beta} for x0={x0_arr.tolist()} "
                        f"(reason={reason}, res={res_norm:.3e})."
                    )
                warnings.warn(
                    f"Factored eikonal SNES did not converge at beta={beta} (reason={reason}, res={res_norm:.3e}); "
                    f"falling back to previous continuation step.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._tau_fn.x.array[: self._n_dofs] = prev_tau
                self._tau_fn.x.scatter_forward()
                diag.used_fallback = True
                break

            cur_u_gamma = r_gamma * cur_tau[self.gamma_dofs]
            if prev_u_gamma is not None:
                diag.last_two_gamma_linf_diff = float(np.max(np.abs(cur_u_gamma - prev_u_gamma)))
            prev_u_gamma = cur_u_gamma
            prev_tau = cur_tau

        tau_final = prev_tau.copy()
        entry = (tau_final, c0_val, diag)
        self._point_cache[key] = entry
        self._last_point_diagnostics = diag

        if disk_path is not None:
            disk_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                disk_path,
                tau=tau_final,
                c0=np.float64(c0_val),
                epsilons=np.asarray(diag.epsilons, dtype=np.float64),
                reasons=np.asarray(diag.converged_reasons, dtype=np.int32),
                iterations=np.asarray(diag.iterations, dtype=np.int32),
                residuals=np.asarray(diag.residual_norms, dtype=np.float64),
                used_fallback=np.bool_(diag.used_fallback),
                last_two_gamma_linf_diff=np.float64(diag.last_two_gamma_linf_diff),
            )

        return entry

    def distance_from_point(self, x0: np.ndarray, eval_pts: np.ndarray) -> np.ndarray:
        x0_arr = np.asarray(x0, dtype=np.float64).reshape(-1)[: self.gdim]
        pts = np.asarray(eval_pts, dtype=np.float64)
        if pts.ndim == 1:
            pts = pts.reshape(1, -1)
        pts_gdim = pts[:, : self.gdim]

        tau_arr, c0_val, _diag = self._solve_point_factor(x0_arr)
        self._eval_fn.x.array[: self._n_dofs] = tau_arr
        self._eval_fn.x.scatter_forward()
        tau_vals = self._eval_function_at_points(self._eval_fn, pts_gdim)

        r2 = np.sum((pts_gdim - x0_arr[None, :]) ** 2, axis=1)
        u0_vals = np.sqrt(r2 + self.eta * self.eta) / c0_val
        return np.maximum(0.0, u0_vals * tau_vals)

    def _solve_distance_to_gamma(self) -> fem.Function:
        if self._gamma_field is not None:
            return self._gamma_field

        disk_path = self._disk_cache_path("gamma_dist")
        if disk_path is not None and disk_path.exists():
            with np.load(disk_path, allow_pickle=False) as data:
                u_fn = fem.Function(self.V_eik, name="eikonal_u_gamma")
                u_fn.x.array[: self._n_dofs] = np.asarray(data["u_gamma"], dtype=np.float64)
                u_fn.x.scatter_forward()
                self._gamma_field = u_fn
                self._gamma_diagnostics = EikonalSolveDiagnostics(
                    betas=self.betas_gamma,
                    epsilons=data["epsilons"].tolist(),
                    converged_reasons=data["reasons"].tolist(),
                    iterations=data["iterations"].tolist(),
                    residual_norms=data["residuals"].tolist(),
                    used_fallback=bool(data["used_fallback"]),
                    last_two_gamma_linf_diff=float(data["last_two_gamma_linf_diff"]),
                )
                return u_fn

        # 1. Varadhan screened-Poisson warm start: int (eps0^2 c^2 grad w . grad v + w v) dx = 0, w|_Gamma = 1
        eps0 = 2.0 * self.h_mesh / self.c_min
        w_trial = ufl.TrialFunction(self.V_eik)
        v = ufl.TestFunction(self.V_eik)
        a_var = ((eps0 * eps0) * (self.c_func * self.c_func) * ufl.inner(ufl.grad(w_trial), ufl.grad(v)) + w_trial * v) * ufl.dx
        L_var = fem.Constant(self.domain, PETSc.ScalarType(0.0)) * v * ufl.dx
        bc_w = fem.dirichletbc(PETSc.ScalarType(1.0), self.gamma_dofs, self.V_eik)

        var_prob = fem_petsc.LinearProblem(
            a_var,
            L_var,
            bcs=[bc_w],
            petsc_options_prefix=f"eik_var_{id(self) & 0xFFFF:x}_",
            petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
        )
        w_sol = var_prob.solve()
        w_arr = np.asarray(w_sol.x.array[: self._n_dofs], dtype=np.float64)

        u_fn = fem.Function(self.V_eik, name="eikonal_u_gamma")
        u0_arr = -eps0 * np.log(np.maximum(w_arr, 1e-15))
        u0_arr[self.gamma_dofs] = 0.0
        u_fn.x.array[: self._n_dofs] = np.maximum(0.0, u0_arr)
        u_fn.x.scatter_forward()

        # 2. Polish with viscous eikonal SNES continuation, u|_Gamma = 0
        # Use delta_gamma = 1e-3 / c_max (5e-7 bias at |grad u|=1/c, avoids 1e6 Hessian spike at cut-locus |grad u|=0)
        delta_gamma = 1e-3 / self.c_max
        eps_c = fem.Constant(self.domain, PETSc.ScalarType(self.betas_gamma[0] * self.h_mesh / self.c_min))
        norm_grad = ufl.sqrt(ufl.inner(ufl.grad(u_fn), ufl.grad(u_fn)) + delta_gamma * delta_gamma)
        F_gam = (norm_grad - 1.0 / self.c_func) * v * ufl.dx + eps_c * ufl.inner(ufl.grad(u_fn), ufl.grad(v)) * ufl.dx
        J_gam = ufl.derivative(F_gam, u_fn)
        bc_u = fem.dirichletbc(PETSc.ScalarType(0.0), self.gamma_dofs, self.V_eik)

        gam_prob = fem_petsc.NonlinearProblem(
            F_gam,
            u_fn,
            bcs=[bc_u],
            J=J_gam,
            petsc_options_prefix=f"eik_gam_{id(self) & 0xFFFF:x}_",
            petsc_options={
                "snes_type": "newtonls",
                "snes_linesearch_type": "bt",
                "snes_rtol": self.snes_rtol,
                "snes_atol": self.snes_atol,
                "snes_stol": 1e-14,
                "snes_max_it": self.snes_max_it,
                "ksp_type": "preonly",
                "pc_type": "lu",
            },
        )

        diag = EikonalSolveDiagnostics(betas=self.betas_gamma)
        prev_u = u_fn.x.array[: self._n_dofs].copy()
        for step_idx, beta in enumerate(self.betas_gamma):
            eps_k = float(beta) * self.h_mesh / self.c_min
            eps_c.value = PETSc.ScalarType(eps_k)
            diag.epsilons.append(eps_k)

            gam_prob.solve()
            snes = gam_prob.solver
            reason = int(snes.getConvergedReason())
            n_it = int(snes.getIterationNumber())
            res_norm = float(snes.getFunctionNorm())
            diag.converged_reasons.append(reason)
            diag.iterations.append(n_it)
            diag.residual_norms.append(res_norm)

            cur_u = u_fn.x.array[: self._n_dofs].copy()
            if reason <= 0 or not np.all(np.isfinite(cur_u)):
                if step_idx == 0:
                    raise RuntimeError(
                        f"Boundary-set eikonal SNES failed at initial beta={beta} "
                        f"(reason={reason}, res={res_norm:.3e})."
                    )
                warnings.warn(
                    f"Boundary-set eikonal SNES did not converge at beta={beta} (reason={reason}); "
                    f"falling back to previous continuation step.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                u_fn.x.array[: self._n_dofs] = prev_u
                u_fn.x.scatter_forward()
                diag.used_fallback = True
                break

            if step_idx > 0:
                diag.last_two_gamma_linf_diff = float(np.max(np.abs(cur_u - prev_u)))
            prev_u = cur_u

        # 3. Deferred-correction polish: cancel smooth-region O(eps) viscous bias while preserving
        # full viscosity at the cut locus (where c * |grad u| < 0.70) for unconditional SNES stability.
        u_prev_fn = fem.Function(self.V_eik, name="eikonal_u_gamma_prev")
        u_prev_fn.x.array[: self._n_dofs] = prev_u
        u_prev_fn.x.scatter_forward()
        g_prev = ufl.sqrt(ufl.inner(ufl.grad(u_prev_fn), ufl.grad(u_prev_fn)) + delta_gamma * delta_gamma)
        phi_smooth = 0.98 * ufl.max_value(0.0, ufl.min_value(1.0, (self.c_func * g_prev - 0.70) / 0.25))
        F_dc = (norm_grad - 1.0 / self.c_func) * v * ufl.dx + eps_c * ufl.inner(
            ufl.grad(u_fn) - phi_smooth * ufl.grad(u_prev_fn), ufl.grad(v)
        ) * ufl.dx
        J_dc = ufl.derivative(F_dc, u_fn)
        dc_prob = fem_petsc.NonlinearProblem(
            F_dc,
            u_fn,
            bcs=[bc_u],
            J=J_dc,
            petsc_options_prefix=f"eik_gdc_{id(self) & 0xFFFF:x}_",
            petsc_options={
                "snes_type": "newtonls",
                "snes_linesearch_type": "bt",
                "snes_rtol": self.snes_rtol,
                "snes_atol": self.snes_atol,
                "snes_stol": 1e-14,
                "snes_max_it": self.snes_max_it,
                "ksp_type": "preonly",
                "pc_type": "lu",
            },
        )
        for _dc_step in range(2):
            dc_prob.solve()
            snes_dc = dc_prob.solver
            reason_dc = int(snes_dc.getConvergedReason())
            res_dc = float(snes_dc.getFunctionNorm())
            cur_u = u_fn.x.array[: self._n_dofs].copy()
            if reason_dc <= 0 or not np.all(np.isfinite(cur_u)):
                u_fn.x.array[: self._n_dofs] = prev_u
                u_fn.x.scatter_forward()
                break
            diag.converged_reasons.append(reason_dc)
            diag.iterations.append(int(snes_dc.getIterationNumber()))
            diag.residual_norms.append(res_dc)
            diag.last_two_gamma_linf_diff = float(np.max(np.abs(cur_u - prev_u)))
            prev_u = cur_u
            u_prev_fn.x.array[: self._n_dofs] = prev_u
            u_prev_fn.x.scatter_forward()

        u_fn.x.array[: self._n_dofs] = np.maximum(0.0, prev_u)
        u_fn.x.array[self.gamma_dofs] = 0.0
        u_fn.x.scatter_forward()

        self._gamma_field = u_fn
        self._gamma_diagnostics = diag

        if disk_path is not None:
            disk_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                disk_path,
                u_gamma=u_fn.x.array[: self._n_dofs].copy(),
                epsilons=np.asarray(diag.epsilons, dtype=np.float64),
                reasons=np.asarray(diag.converged_reasons, dtype=np.int32),
                iterations=np.asarray(diag.iterations, dtype=np.int32),
                residuals=np.asarray(diag.residual_norms, dtype=np.float64),
                used_fallback=np.bool_(diag.used_fallback),
                last_two_gamma_linf_diff=np.float64(diag.last_two_gamma_linf_diff),
            )

        return u_fn

    def distance_to_gamma(self, eval_pts: np.ndarray) -> np.ndarray:
        u_gamma = self._solve_distance_to_gamma()
        vals = self._eval_function_at_points(u_gamma, eval_pts)
        return np.maximum(0.0, vals)

    def boundary_distance_matrix(self, pts_gamma: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_gamma, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] < self.gdim:
            raise ValueError(f"Expected pts_gamma of shape (N, d) with d >= {self.gdim}, got {pts.shape}.")
        pts_g = np.ascontiguousarray(pts[:, : self.gdim], dtype=np.float64)
        n_pts = int(pts_g.shape[0])

        # Optional disk cache for full boundary distance matrix
        mat_tag = hashlib.sha256(pts_g.tobytes()).hexdigest()[:12]
        disk_path = self._disk_cache_path(f"Dgamma_{mat_tag}")
        if disk_path is not None and disk_path.exists():
            with np.load(disk_path, allow_pickle=False) as data:
                D_sym = np.asarray(data["D"], dtype=np.float64)
                self._last_d_gamma_asymmetry = float(data["asymmetry"])
                return D_sym

        D_raw = np.empty((n_pts, n_pts), dtype=np.float64)

        if self.n_workers > 1 and self._worker_spec is not None and n_pts >= 4:
            eff_workers = min(self.n_workers, n_pts)
            chunks = [arr for arr in np.array_split(np.arange(n_pts, dtype=np.int64), eff_workers) if arr.size > 0]
            worker_env = dict(os.environ)
            for var in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            ):
                worker_env[var] = "1"

            with tempfile.TemporaryDirectory(prefix="eik_workers_") as tmpdir:
                tmp = Path(tmpdir)

                def _run_worker(w_idx: int, idx_chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                    in_pkl = tmp / f"in_{w_idx}.pkl"
                    out_npz = tmp / f"out_{w_idx}.npz"
                    with in_pkl.open("wb") as fh:
                        pickle.dump((self._worker_spec, idx_chunk, pts_g), fh, protocol=pickle.HIGHEST_PROTOCOL)
                    proc = subprocess.run(
                        [sys.executable, "-m", "bcm.travel_time._eikonal_worker", str(in_pkl), str(out_npz)],
                        env=worker_env,
                        capture_output=True,
                        text=True,
                    )
                    if proc.returncode != 0:
                        raise RuntimeError(
                            f"Eikonal worker {w_idx} failed (exit {proc.returncode}):\n"
                            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                        )
                    with np.load(out_npz, allow_pickle=False) as d:
                        return (
                            np.asarray(d["src_indices"], dtype=np.int64),
                            np.asarray(d["rows"], dtype=np.float64),
                            np.asarray(d["tau_block"], dtype=np.float64),
                        )

                with concurrent.futures.ThreadPoolExecutor(max_workers=len(chunks)) as pool:
                    futures = [pool.submit(_run_worker, wi, ch) for wi, ch in enumerate(chunks)]
                    for fut in futures:
                        idx_ch, rows_ch, tau_ch = fut.result()
                        D_raw[idx_ch, :] = rows_ch
                        for loc_i, j in enumerate(idx_ch):
                            pt_j = pts_g[int(j)]
                            key_j = _point_cache_key(pt_j, self.gdim)
                            if key_j not in self._point_cache:
                                c0_j = self._eval_speed_at_point(pt_j)
                                self._point_cache[key_j] = (
                                    tau_ch[loc_i].copy(),
                                    c0_j,
                                    EikonalSolveDiagnostics(betas=self.betas_point),
                                )
        else:
            for i in range(n_pts):
                D_raw[i, :] = self.distance_from_point(pts_g[i], pts_g)

        np.fill_diagonal(D_raw, 0.0)
        asym = float(np.max(np.abs(D_raw - D_raw.T))) if n_pts > 0 else 0.0
        self._last_d_gamma_asymmetry = asym
        D_sym = 0.5 * (D_raw + D_raw.T)
        np.fill_diagonal(D_sym, 0.0)

        if disk_path is not None:
            disk_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(disk_path, D=D_sym, asymmetry=np.float64(asym))
        return D_sym

    def _ensure_quadrature_data(self) -> dict[str, np.ndarray]:
        if self._quad_data is not None:
            return self._quad_data
        if self.tdim != 2:
            raise NotImplementedError("Curved composite quadrature for exact_domain_volume currently supports 2D.")

        ref_pts, ref_wts = _subdivided_triangle_quadrature(self.quad_subdivisions, self.quad_degree)
        n_cells = self.domain.topology.index_map(self.tdim).size_local
        cmap = _geometry_cmap(self.domain)
        gdofs = _geometry_dofmap(self.domain)[:n_cells]
        cell_x = self.domain.geometry.x[gdofs]  # (n_cells, n_gnodes, 3)

        geom_el = basix.create_element(
            basix.ElementFamily.P, self.domain.basix_cell(), cmap.degree, cmap.variant
        )
        g_tab = geom_el.tabulate(1, ref_pts)  # (3, Q_cell, n_gnodes, 1)
        g_val = g_tab[0, :, :, 0]
        g_d0 = g_tab[1, :, :, 0]
        g_d1 = g_tab[2, :, :, 0]

        X_q = np.einsum("qg,cgd->cqd", g_val, cell_x[:, :, :2])  # (n_cells, Q_cell, 2)
        J0 = np.einsum("qg,cgd->cqd", g_d0, cell_x[:, :, :2])
        J1 = np.einsum("qg,cgd->cqd", g_d1, cell_x[:, :, :2])
        detJ = np.abs(J0[:, :, 0] * J1[:, :, 1] - J0[:, :, 1] * J1[:, :, 0])
        W_q = (detJ * ref_wts[None, :]).reshape(-1)

        v_tab = self.V_eik.element.basix_element.tabulate(0, ref_pts)[0, :, :, 0]  # (Q_cell, n_local)
        dofmap = self.V_eik.dofmap
        cell_dofs = np.vstack([dofmap.cell_dofs(c) for c in range(n_cells)]).astype(np.int32)

        c_dofs = np.asarray(self.c_func.x.array[: self._n_dofs], dtype=np.float64)
        c_q = (c_dofs[cell_dofs] @ v_tab.T).reshape(-1)
        W_q_riem = W_q / (c_q * c_q)

        self._quad_data = {
            "X_q": np.ascontiguousarray(X_q.reshape(-1, 2), dtype=np.float64),
            "W_q": np.ascontiguousarray(W_q, dtype=np.float64),
            "W_q_riem": np.ascontiguousarray(W_q_riem, dtype=np.float64),
            "v_tab": np.ascontiguousarray(v_tab, dtype=np.float64),
            "cell_dofs": cell_dofs,
        }
        return self._quad_data

    def _eval_dofs_on_quad(self, dof_vec: np.ndarray) -> np.ndarray:
        qd = self._ensure_quadrature_data()
        cell_vals = dof_vec[qd["cell_dofs"]]  # (n_cells, n_local)
        return (cell_vals @ qd["v_tab"].T).reshape(-1)

    def _point_field_on_quad(self, x0: np.ndarray) -> np.ndarray:
        x0_arr = np.asarray(x0, dtype=np.float64).reshape(-1)[: self.gdim]
        key = _point_cache_key(x0_arr, self.gdim)
        cached = self._point_quad_cache.get(key)
        if cached is not None:
            return cached
        tau_arr, c0_val, _ = self._solve_point_factor(x0_arr)
        qd = self._ensure_quadrature_data()
        tau_q = self._eval_dofs_on_quad(tau_arr)
        r2 = np.sum((qd["X_q"] - x0_arr[None, :2]) ** 2, axis=1)
        u_q = np.maximum(0.0, (np.sqrt(r2 + self.eta * self.eta) / c0_val) * tau_q)
        self._point_quad_cache[key] = u_q
        return u_q

    def _gamma_field_on_quad(self) -> np.ndarray:
        if self._gamma_quad_vals is not None:
            return self._gamma_quad_vals
        u_gam = self._solve_distance_to_gamma()
        self._gamma_quad_vals = np.maximum(0.0, self._eval_dofs_on_quad(u_gam.x.array[: self._n_dofs]))
        return self._gamma_quad_vals

    def _ensure_boundary_node_quad_fields(self) -> np.ndarray:
        if self._gamma_boundary_quad_u is not None:
            return self._gamma_boundary_quad_u
        n_g = self.gamma_coords.shape[0]
        qd = self._ensure_quadrature_data()
        U = np.empty((n_g, qd["W_q"].size), dtype=np.float64)
        for j in range(n_g):
            U[j, :] = self._point_field_on_quad(self.gamma_coords[j])
        self._gamma_boundary_quad_u = U
        return U

    def exact_domain_volume(
        self,
        tau_fn: Callable[[np.ndarray], np.ndarray],
        *,
        volume_weight: Literal["euclidean", "riemannian"] = "euclidean",
    ) -> float:
        """Return curved Euclidean ``Vol_e(M(tau))`` or Riemannian ``Vol_g(M(tau)) = int c^{-2} dx``."""
        if volume_weight not in ("euclidean", "riemannian"):
            raise ValueError(
                f"volume_weight must be 'euclidean' or 'riemannian', got {volume_weight!r}."
            )
        qd = self._ensure_quadrature_data()
        W_q = qd["W_q_riem"] if volume_weight == "riemannian" else qd["W_q"]

        if isinstance(tau_fn, (int, float, np.floating, np.integer)):
            s_val = float(tau_fn)
            if s_val <= 0.0:
                return 0.0
            u_gam = self._gamma_field_on_quad()
            return float(np.sum(W_q[u_gam <= s_val]))

        # Exact Lemma 7 evaluation for structured TauProfile (slab + finite cone peaks)
        if getattr(tau_fn, "is_exact_cap_profile", False):
            slab_depth = float(getattr(tau_fn, "slab_depth", 0.0))
            peaks: tuple[tuple[np.ndarray, float], ...] = tuple(getattr(tau_fn, "peaks", ()))
            phi = np.full(W_q.size, np.inf, dtype=np.float64)
            if slab_depth > 0.0:
                phi = np.minimum(phi, self._gamma_field_on_quad() - slab_depth)
            for p_k, R_k in peaks:
                if R_k > 0.0:
                    phi = np.minimum(phi, self._point_field_on_quad(p_k) - float(R_k))
            return float(np.sum(W_q[phi <= 0.0]))

        # General arbitrary callable fallback: evaluate over all Gamma boundary DOF fields + floor
        z_3xN = np.zeros((3, self.gamma_coords.shape[0]), dtype=np.float64)
        z_3xN[: self.gdim, :] = self.gamma_coords.T
        tau_vals = np.asarray(tau_fn(z_3xN), dtype=np.float64).reshape(-1)
        pos = tau_vals > 0.0
        if not np.any(pos):
            return 0.0

        U_g = self._ensure_boundary_node_quad_fields()
        phi = np.min(U_g[pos] - tau_vals[pos, None], axis=0)
        tau_floor = float(np.min(tau_vals))
        if tau_floor > 0.0:
            phi = np.minimum(phi, self._gamma_field_on_quad() - tau_floor)
        return float(np.sum(W_q[phi <= 0.0]))
