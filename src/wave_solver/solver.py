"""Core FEM wave equation solver in FEniCSx with Newmark, composition, and RK4 integrators."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import itertools
import math
import time
from typing import Any
import warnings

from dolfinx import fem, mesh as dmesh
from dolfinx.fem import petsc as fem_petsc
import numpy as np
from petsc4py import PETSc
import scipy.sparse as sp
import ufl
from ufl.algorithms import expand_derivatives

from wave_solver.config import SolutionHistory, SolverConfig, TimeStepperConfig
from wave_solver.meshing import OBSTACLE_TAG, estimate_critical_dt
from wave_solver.sources import (
    WaveProblem,
    build_speed_ufl,
    compile_time_source,
    create_lagrange_space,
    interpolate_spatial_into,
    resolve_lagrange_variant,
)

_SIMPLICIAL_CELLS = frozenset({"interval", "triangle", "tetrahedron"})
_TENSOR_PRODUCT_CELLS = frozenset({"quadrilateral", "hexahedron"})
_KSP_PREFIX_COUNTER = itertools.count(1)

# Symmetric Crank-Nicolson composition stage weights
_YOSHIDA4_W1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
_YOSHIDA4_W2 = 1.0 - 2.0 * _YOSHIDA4_W1

_SUZUKI4_S = 1.0 / (4.0 - 4.0 ** (1.0 / 3.0))

_YOSHIDA6_W1 = -1.17767998417887010
_YOSHIDA6_W2 = 0.23557321335935699
_YOSHIDA6_W3 = 0.78451361047755998
_YOSHIDA6_W0 = 1.0 - 2.0 * (_YOSHIDA6_W1 + _YOSHIDA6_W2 + _YOSHIDA6_W3)

_COMPOSITION_WEIGHTS: dict[str, tuple[float, ...]] = {
    "yoshida4": (_YOSHIDA4_W1, _YOSHIDA4_W2, _YOSHIDA4_W1),
    "suzuki4": (_SUZUKI4_S, _SUZUKI4_S, 1.0 - 4.0 * _SUZUKI4_S, _SUZUKI4_S, _SUZUKI4_S),
    "yoshida6": (
        _YOSHIDA6_W3,
        _YOSHIDA6_W2,
        _YOSHIDA6_W1,
        _YOSHIDA6_W0,
        _YOSHIDA6_W1,
        _YOSHIDA6_W2,
        _YOSHIDA6_W3,
    ),
}


def _is_zero_ufl(expr: Any) -> bool:
    """Return True if ``expr`` is identically zero as a Python scalar or UFL constant."""
    if expr is None:
        return True
    if isinstance(expr, (int, float, np.floating, np.integer)):
        return float(expr) == 0.0
    if isinstance(expr, ufl.constantvalue.Zero):
        return True
    if isinstance(expr, ufl.constantvalue.ScalarValue) and float(expr) == 0.0:
        return True
    return False


def _destroy_petsc(obj: Any) -> None:
    """Safely destroy a PETSc object if non-None."""
    if obj is not None:
        obj.destroy()


def _as_petsc_vec(vec_or_fn: PETSc.Vec | fem.Function | None, default: PETSc.Vec) -> PETSc.Vec:
    """Normalize a PETSc.Vec, dolfinx Function, or None into a PETSc.Vec."""
    if vec_or_fn is None:
        return default
    if isinstance(vec_or_fn, fem.Function):
        return vec_or_fn.x.petsc_vec
    return vec_or_fn


def _petsc_mat_to_csr(mat: PETSc.Mat) -> sp.csr_matrix:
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


@dataclass(frozen=True)
class DirichletBoundaryBlocks:
    """Symmetrized boundary coupling blocks extracted for semi-discrete Dirichlet lifting.

    ``boundary_dofs`` (``B``) and ``interior_dofs`` (``I``) partition owned FEM DOFs.
    ``M_IB`` and ``M_BI`` are ``None`` when ``mass_lumping=True`` (diagonal mass).
    """

    boundary_dofs: np.ndarray
    interior_dofs: np.ndarray
    K_IB: sp.csr_matrix
    K_BI: sp.csr_matrix
    K_BB: sp.csr_matrix
    M_IB: sp.csr_matrix | None
    M_BI: sp.csr_matrix | None
    M_BB: sp.csr_matrix


@dataclass(frozen=True)
class NitscheBoundaryOperators:
    """Precomputed Symmetric Nitsche (theta=+1) boundary forcing and reaction operators.

    ``L_B`` has shape ``(n_owned, |B|)``, ``F_nitsche = -L_B.T`` has shape ``(|B|, n_owned)``,
    and ``G_nitsche`` has shape ``(|B|, |B|)``.
    """

    L_B: sp.csr_matrix
    F_nitsche: sp.csr_matrix
    G_nitsche: sp.csr_matrix
    gamma: float
    boundary_dofs: np.ndarray


def _check_nitsche_spd(mat: PETSc.Mat, gamma: float, gamma_factor: float) -> None:
    """Verify that the Symmetric Nitsche stiffness matrix ``K_h`` is strictly SPD.

    Uses MUMPS exact inertia (``ICNTL(24)=1`` + ``Mat.getInertia()``) to catch both
    negative and zero eigenvalues. Falls back to SciPy ``eigsh`` if MUMPS is unavailable.
    """
    ksp = PETSc.KSP().create(mat.getComm())
    try:
        ksp.setOperators(mat)
        ksp.setType("preonly")
        pc = ksp.getPC()
        pc.setType("cholesky")
        pc.setFactorSolverType("mumps")
        pc.setFactorSetUpSolverType()
        factor = pc.getFactorMatrix()
        factor.setMumpsIcntl(24, 1)
        ksp.setUp()
        n_neg, n_zero, _n_pos = factor.getInertia()
    except PETSc.Error:
        import scipy.sparse.linalg as spla

        K_csr = _petsc_mat_to_csr(mat)
        K_sym = 0.5 * (K_csr + K_csr.T)
        if K_sym.shape[0] <= 2:
            lam_min = float(np.linalg.eigvalsh(K_sym.toarray())[0])
        else:
            lam_min = float(spla.eigsh(K_sym, k=1, which="SA", return_eigenvectors=False)[0])
        if lam_min <= 0.0:
            raise ValueError(
                f"Symmetric Nitsche stiffness matrix K_h is not SPD "
                f"(lambda_min={lam_min:.3e} at gamma={gamma:g}, "
                f"nitsche_gamma_factor={gamma_factor:g}). "
                "Increase SolverConfig.nitsche_gamma_factor."
            ) from None
        return
    finally:
        ksp.destroy()

    if n_neg > 0 or n_zero > 0:
        raise ValueError(
            f"Symmetric Nitsche stiffness matrix K_h is not SPD "
            f"(inertia: n_neg={n_neg}, n_zero={n_zero} at gamma={gamma:g}, "
            f"nitsche_gamma_factor={gamma_factor:g}). "
            "Increase SolverConfig.nitsche_gamma_factor."
        )


class WaveSolver:
    """Dimension-agnostic CG-FEM solver for the variable-speed Neumann wave equation.

    Solves the semi-discrete Galerkin system:
        M a(t) + K u(t) = b(t)
    using the Newmark-(beta, gamma) acceleration-form time integrator, supporting
    exact or row-sum lumped mass, implicit or explicit stepping, and pre-factorized
    or iterative PETSc solvers.
    """

    def __init__(
        self,
        problem: WaveProblem,
        time_config: TimeStepperConfig,
        solver_config: SolverConfig | None = None,
    ) -> None:
        self.problem = problem
        self.time_config = time_config
        self.solver_config = solver_config if solver_config is not None else SolverConfig()

        mesh = problem.mesh
        cfg = self.solver_config

        if (
            problem.bc_type == "dirichlet"
            and cfg.dirichlet_method == "nitsche"
            and time_config.is_explicit
        ):
            raise ValueError(
                f"dirichlet_method='nitsche' is incompatible with explicit time stepper "
                f"{time_config.method!r} (beta={time_config.beta}); Nitsche penalty terms "
                "severely restrict explicit CFL limits (68%-76.5% reduction). Use an implicit "
                "stepper (e.g., average_acceleration / newmark_cn or suzuki4)."
            )

        cell_name = mesh.topology.cell_name()
        if cfg.mass_lumping and cfg.degree > 1:
            if cell_name in _SIMPLICIAL_CELLS:
                raise ValueError(
                    f"Row-sum mass lumping is not supported for CG degree {cfg.degree} on "
                    f"simplicial ({cell_name}) meshes because row-sum lumping yields zero or "
                    "negative diagonal entries for CG degree >= 2 simplices. Use degree=1 or "
                    "mass_lumping=False."
                )

        eff_lagrange_variant = cfg.lagrange_variant
        if (
            cfg.mass_lumping
            and cell_name in _TENSOR_PRODUCT_CELLS
            and cfg.degree >= 2
            and cfg.lagrange_variant == "auto"
        ):
            eff_lagrange_variant = "gll_warped"
        self._eff_lagrange_variant = eff_lagrange_variant

        self.V = create_lagrange_space(mesh, cfg.degree, lagrange_variant=eff_lagrange_variant)
        self.u = fem.Function(self.V, name="u")
        self.v = fem.Function(self.V, name="v")
        self.a = fem.Function(self.V, name="a")

        self.t: float = 0.0
        self.dt_crit: float | None = None

        self._assembled: bool = False
        self._setup_time: float = 0.0

        # Assembled operators, solvers, and reusable scratch vectors
        self._c_func: fem.Function | None = None
        self._c_expr: Any = None
        self._t_const: fem.Constant | None = None
        self._alpha_const: fem.Constant | None = None
        self._source_updaters: list[Callable[[float], None]] = []
        self._L_form: fem.Form | None = None

        self._K: PETSc.Mat | None = None
        self._M: PETSc.Mat | None = None
        self._A: PETSc.Mat | None = None
        self._M_ksp: PETSc.KSP | None = None
        self._A_ksp: PETSc.KSP | None = None
        self._stage_mats: list[PETSc.Mat] = []
        self._stage_ksps: list[PETSc.KSP] = []
        self._comp_stages: list[tuple[float, PETSc.KSP]] = []

        self._m_lumped: PETSc.Vec | None = None
        self._inv_m_lumped: PETSc.Vec | None = None
        self._dirichlet_bc: fem.DirichletBC | None = None
        self._dirichlet_blocks: DirichletBoundaryBlocks | None = None
        self._nitsche_ops: NitscheBoundaryOperators | None = None

        self._b: PETSc.Vec | None = None
        self._r: PETSc.Vec | None = None
        self._Ku: PETSc.Vec | None = None
        self._u_tilde: PETSc.Vec | None = None
        self._v_tilde: PETSc.Vec | None = None
        self._work: PETSc.Vec | None = None
        self._mass_in: PETSc.Vec | None = None
        self._mass_out: PETSc.Vec | None = None
        self._rk_u0: PETSc.Vec | None = None
        self._rk_v0: PETSc.Vec | None = None
        self._rk_kv: PETSc.Vec | None = None

    def __enter__(self) -> WaveSolver:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.destroy()

    @property
    def dirichlet_blocks(self) -> DirichletBoundaryBlocks | None:
        """Symmetrized boundary lifting/flux blocks when ``bc_type='dirichlet'`` and ``dirichlet_method='lifting'``."""
        return self._dirichlet_blocks

    @property
    def nitsche_ops(self) -> NitscheBoundaryOperators | None:
        """Precomputed Symmetric Nitsche operators when ``bc_type='dirichlet'`` and ``dirichlet_method='nitsche'``."""
        return self._nitsche_ops

    @property
    def dirichlet_boundary_dofs(self) -> np.ndarray | None:
        """Sorted exterior Dirichlet DOF indices ``B`` for either lifting or Nitsche mode."""
        if self._nitsche_ops is not None:
            return self._nitsche_ops.boundary_dofs
        if self._dirichlet_blocks is not None:
            return self._dirichlet_blocks.boundary_dofs
        return None

    def _create_direct_ksp(self, mat: PETSc.Mat, role: str) -> PETSc.KSP:
        """Create and set up a pre-factorized direct Cholesky (or LU fallback) PETSc KSP."""
        ksp = PETSc.KSP().create(self.problem.mesh.comm)
        ksp.setOperators(mat)
        ksp.setType("preonly")
        pc = ksp.getPC()
        # Prefer SPD Cholesky with MUMPS (works in serial & MPI), fall back to LU
        for pc_type, solver_pkg in (
            ("cholesky", "mumps"),
            ("cholesky", None),
            ("lu", "mumps"),
            ("lu", None),
        ):
            try:
                pc.setType(pc_type)
                if solver_pkg is not None:
                    pc.setFactorSolverType(solver_pkg)
                ksp.setUp()
                return ksp
            except PETSc.Error:
                pc.reset()
                continue
        ksp.destroy()
        raise RuntimeError(f"Failed to configure direct PETSc solver for {role}.")

    def _create_cg_mass_ksp(
        self, mat: PETSc.Mat, pc_candidates: tuple[str, ...]
    ) -> PETSc.KSP:
        """Create a lightweight preconditioned CG KSP tuned for the SPD mass matrix."""
        ksp = PETSc.KSP().create(self.problem.mesh.comm)
        ksp.setOperators(mat)
        ksp.setType("cg")
        ksp.setTolerances(rtol=1e-13, atol=1e-15, max_it=1000)
        pc = ksp.getPC()
        for pc_type in pc_candidates:
            try:
                pc.setType(pc_type)
                ksp.setUp()
                return ksp
            except PETSc.Error:
                pc.reset()
                continue
        ksp.destroy()
        raise RuntimeError("Failed to configure CG PETSc solver for mass matrix.")

    def _create_mass_ksp(self, mat: PETSc.Mat) -> PETSc.KSP:
        """Create and set up a PETSc KSP for the consistent mass matrix ``M``."""
        cfg = self.solver_config
        tc = self.time_config
        mode = cfg.mass_solver
        is_serial = self.problem.mesh.comm.size == 1

        if mode == "same":
            return self._create_ksp(mat, role="m")
        if mode == "direct":
            return self._create_direct_ksp(mat, role="m")
        if mode == "cg_jacobi":
            return self._create_cg_mass_ksp(mat, ("jacobi",))
        if mode == "cg_icc":
            return self._create_cg_mass_ksp(
                mat, ("icc", "jacobi") if is_serial else ("jacobi",)
            )

        # mode == "auto"
        if cfg.linear_solver == "custom":
            return self._create_ksp(mat, role="m")
        if tc.is_explicit and cfg.linear_solver == "direct":
            return self._create_direct_ksp(mat, role="m")
        return self._create_cg_mass_ksp(
            mat, ("icc", "jacobi") if is_serial else ("jacobi",)
        )

    def _create_ksp(self, mat: PETSc.Mat, role: str) -> PETSc.KSP:
        """Create and set up a reusable PETSc KSP for an SPD operator ``mat``."""
        cfg = self.solver_config
        if cfg.linear_solver == "direct":
            return self._create_direct_ksp(mat, role=role)

        comm = self.problem.mesh.comm
        ksp = PETSc.KSP().create(comm)
        ksp.setOperators(mat)

        if cfg.linear_solver == "cg":
            ksp.setType("cg")
            rtol = 1e-13 if cfg.degree >= 2 else 1e-12
            atol = 1e-15 if cfg.degree >= 2 else 1e-14
            ksp.setTolerances(rtol=rtol, atol=atol, max_it=2000)
            pc = ksp.getPC()
            use_3d_ho_hypre = cfg.degree >= 2 and self.problem.mesh.topology.dim == 3
            pc_candidates = (
                ("hypre_3d", "hypre", "gamg", "jacobi")
                if use_3d_ho_hypre
                else ("hypre", "gamg", "jacobi")
            )
            for candidate in pc_candidates:
                try:
                    if candidate == "hypre_3d":
                        pc.setType("hypre")
                        pc.setHYPREType("boomeramg")
                        prefix = f"wave_{role}_{next(_KSP_PREFIX_COUNTER)}_"
                        ksp.setOptionsPrefix(prefix)
                        opts = PETSc.Options()
                        opt_key = f"{prefix}pc_hypre_boomeramg_strong_threshold"
                        opts[opt_key] = 0.5
                        try:
                            pc.setFromOptions()
                            ksp.setUp()
                        finally:
                            if opt_key in opts:
                                del opts[opt_key]
                        return ksp
                    pc.setType(candidate)
                    if candidate == "hypre":
                        pc.setHYPREType("boomeramg")
                    ksp.setUp()
                    return ksp
                except PETSc.Error:
                    pc.reset()
                    continue
            ksp.destroy()
            raise RuntimeError(f"Failed to configure CG PETSc solver for {role}.")

        # cfg.linear_solver == "custom"
        prefix = f"wave_{role}_{next(_KSP_PREFIX_COUNTER)}_"
        ksp.setOptionsPrefix(prefix)
        opts = PETSc.Options()
        petsc_opts = cfg.petsc_options or {}
        added_keys: list[str] = []
        try:
            for key, val in petsc_opts.items():
                full_key = f"{prefix}{key}"
                if val is None:
                    opts[full_key] = None
                else:
                    opts[full_key] = val
                added_keys.append(full_key)
            ksp.setFromOptions()
            ksp.setUp()
        finally:
            for full_key in added_keys:
                if full_key in opts:
                    del opts[full_key]
        return ksp

    def _apply_M(self, x: PETSc.Vec, y: PETSc.Vec) -> None:
        """Compute ``y = M x`` using exact or lumped mass."""
        if self.solver_config.mass_lumping:
            assert self._m_lumped is not None
            y.pointwiseMult(self._m_lumped, x)
        else:
            assert self._M is not None
            self._M.mult(x, y)

    def _apply_M_inv(self, x: PETSc.Vec, y: PETSc.Vec) -> None:
        """Compute ``y = M^{-1} x`` using lumped diagonal reciprocal or pre-factorized M KSP."""
        if self.solver_config.mass_lumping:
            assert self._inv_m_lumped is not None
            y.pointwiseMult(self._inv_m_lumped, x)
        else:
            if self._M_ksp is None:
                assert self._M is not None
                self._M_ksp = self._create_mass_ksp(self._M)
            self._M_ksp.solve(x, y)
            reason = self._M_ksp.getConvergedReason()
            if reason < 0:
                raise RuntimeError(f"Mass matrix solve failed to converge (reason={reason}).")

    def _assemble_rhs(self, t_val: float) -> None:
        """Assemble the forcing + Neumann boundary vector ``b(t_val)`` in-place into ``self._b``."""
        assert self._b is not None
        if self._L_form is None:
            self._b.set(0.0)
            return

        assert self._t_const is not None
        self._t_const.value = PETSc.ScalarType(t_val)
        for updater in self._source_updaters:
            updater(t_val)

        with self._b.localForm() as loc:
            loc.set(0.0)
            fem.assemble_vector(loc.array, self._L_form)
        self._b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        self._b.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)

    def assemble(self) -> None:
        """Assemble mass, stiffness, RHS linear form, and pre-factorized linear solvers."""
        if self._assembled:
            self.destroy()

        t0 = time.perf_counter()

        mesh = self.problem.mesh
        cfg = self.solver_config
        tc = self.time_config

        speed_degree = cfg.source_space_degree if cfg.source_space_degree is not None else cfg.degree
        c_expr, self._c_func = build_speed_ufl(
            mesh,
            self.problem.c,
            space_degree=speed_degree,
            lagrange_variant=self._eff_lagrange_variant,
        )
        self._c_expr = c_expr

        cell_name = mesh.topology.cell_name()
        is_sem_gll = (
            cfg.mass_lumping
            and cell_name in _TENSOR_PRODUCT_CELLS
            and (cfg.quadrature_rule is None or cfg.quadrature_rule.upper() == "GLL")
        )
        quad_meta_dict: dict[str, Any] = {}
        if is_sem_gll:
            quad_meta_dict["quadrature_rule"] = "GLL"
            quad_meta_dict["quadrature_degree"] = (
                int(cfg.quadrature_degree)
                if cfg.quadrature_degree is not None
                else max(1, 2 * cfg.degree - 1)
            )
        else:
            if cfg.quadrature_rule is not None:
                quad_meta_dict["quadrature_rule"] = cfg.quadrature_rule
            if cfg.quadrature_degree is not None:
                quad_meta_dict["quadrature_degree"] = int(cfg.quadrature_degree)
        quad_meta = quad_meta_dict if quad_meta_dict else None
        ds_quad_meta = (
            {"quadrature_degree": int(cfg.quadrature_degree)}
            if cfg.quadrature_degree is not None
            else None
        )

        u_trial = ufl.TrialFunction(self.V)
        w_test = ufl.TestFunction(self.V)
        dx = ufl.Measure("dx", domain=mesh, metadata=quad_meta)

        if self.problem.pde_form == "divergence":
            mass_weight: Any = 1.0
            stiff_weight: Any = c_expr**2
        else:  # "non_divergence": int c^{-2} u_tt w dx + int grad(u) . grad(w) dx = int f w ds
            mass_weight = 1.0 / (c_expr * c_expr)
            stiff_weight = 1.0

        is_dirichlet = self.problem.bc_type == "dirichlet"
        is_nitsche = is_dirichlet and cfg.dirichlet_method == "nitsche"
        is_lifting = is_dirichlet and not is_nitsche
        bcs: list[fem.DirichletBC] = []
        B_dofs: np.ndarray | None = None
        I_dofs: np.ndarray | None = None
        dir_tags: tuple[int, ...] | None = None
        if is_dirichlet:
            if mesh.comm.size > 1:
                raise RuntimeError(
                    f"bc_type='dirichlet' ({cfg.dirichlet_method}) currently requires a single-rank communicator."
                )
            tdim = mesh.topology.dim
            fdim = tdim - 1
            mesh.topology.create_connectivity(fdim, tdim)
            obs_facets = (
                self.problem.facet_tags.find(OBSTACLE_TAG)
                if self.problem.facet_tags is not None
                else np.empty(0, dtype=np.int32)
            )
            if self.problem.dirichlet_tags is not None:
                if self.problem.facet_tags is None:
                    raise ValueError(
                        "problem.facet_tags must be provided when dirichlet_tags is specified."
                    )
                dir_tags = (
                    (int(self.problem.dirichlet_tags),)
                    if isinstance(self.problem.dirichlet_tags, (int, np.integer))
                    else tuple(int(t) for t in self.problem.dirichlet_tags)
                )
                if not dir_tags:
                    raise ValueError("dirichlet_tags must be non-empty when specified.")
                parts = [self.problem.facet_tags.find(tag) for tag in dir_tags]
                dir_facets = np.unique(np.concatenate(parts)).astype(np.int32)
                if dir_facets.size == 0:
                    raise ValueError(f"dirichlet_tags={dir_tags} matched zero facets.")
            else:
                if obs_facets.size > 0:
                    raise ValueError(
                        f"Perforated mesh contains OBSTACLE_TAG={OBSTACLE_TAG} facets (sound-hard "
                        "obstacle boundary), but problem.dirichlet_tags is None. Pass explicit "
                        "outer-boundary dirichlet_tags so OBSTACLE_TAG facets are never silently "
                        "clamped."
                    )
                dir_facets = dmesh.exterior_facet_indices(mesh.topology)
            B_dofs = np.sort(
                fem.locate_dofs_topological(self.V, fdim, dir_facets)
            ).astype(np.int32)
            if dir_tags is not None and obs_facets.size > 0 and OBSTACLE_TAG not in dir_tags:
                obs_dofs = fem.locate_dofs_topological(self.V, fdim, obs_facets)
                if np.intersect1d(B_dofs, obs_dofs).size > 0:
                    raise ValueError(
                        f"OBSTACLE_TAG={OBSTACLE_TAG} DOFs were inadvertently included in "
                        f"Dirichlet boundary set B_dofs for dirichlet_tags={dir_tags}."
                    )
            if is_lifting:
                n_owned = int(self.V.dofmap.index_map.size_local * self.V.dofmap.index_map_bs)
                I_dofs = np.setdiff1d(np.arange(n_owned, dtype=np.int32), B_dofs)
                self._dirichlet_bc = fem.dirichletbc(PETSc.ScalarType(0.0), B_dofs, self.V)
                bcs = [self._dirichlet_bc]

        # Stiffness matrix K
        K_bulk_ufl = stiff_weight * ufl.dot(ufl.grad(u_trial), ufl.grad(w_test)) * dx
        nitsche_bdy_ufl: Any = None
        K_IB = K_BI = K_BB = None
        if is_nitsche:
            assert B_dofs is not None
            tdim = mesh.topology.dim
            ncells = mesh.topology.index_map(tdim).size_local
            V_dg0 = fem.functionspace(mesh, ("DG", 0))
            h_K = fem.Function(V_dg0)
            h_K.x.array[:ncells] = mesh.h(tdim, np.arange(ncells, dtype=np.int32))
            h_K.x.scatter_forward()

            n_vec = ufl.FacetNormal(mesh)
            gamma_val = float(cfg.nitsche_gamma_factor) * float(cfg.degree * (cfg.degree + 1))
            if dir_tags is not None:
                ds_outer = ufl.Measure(
                    "ds",
                    domain=mesh,
                    subdomain_data=self.problem.facet_tags,
                    metadata=ds_quad_meta,
                )(dir_tags)
            else:
                ds_outer = ufl.Measure("ds", domain=mesh, metadata=ds_quad_meta)

            nitsche_bdy_ufl = (
                -ufl.dot(stiff_weight * ufl.grad(u_trial), n_vec) * w_test
                - u_trial * ufl.dot(stiff_weight * ufl.grad(w_test), n_vec)
                + (gamma_val / h_K) * stiff_weight * u_trial * w_test
            ) * ds_outer
            K_nitsche_form = fem.form(K_bulk_ufl + nitsche_bdy_ufl)
            self._K = fem_petsc.assemble_matrix(K_nitsche_form)
            self._K.assemble()
            _check_nitsche_spd(self._K, gamma_val, cfg.nitsche_gamma_factor)

            L_B_form = fem.form(
                (
                    -u_trial * ufl.dot(stiff_weight * ufl.grad(w_test), n_vec)
                    + (gamma_val / h_K) * stiff_weight * u_trial * w_test
                )
                * ds_outer
            )
            L_B_petsc = fem_petsc.assemble_matrix(L_B_form)
            L_B_petsc.assemble()
            try:
                L_B_full = _petsc_mat_to_csr(L_B_petsc)
            finally:
                L_B_petsc.destroy()
            L_B_csr = L_B_full[:, B_dofs].tocsr()
            F_nitsche_csr = (-L_B_csr.T).tocsr()

            G_form = fem.form((gamma_val / h_K) * stiff_weight * u_trial * w_test * ds_outer)
            G_petsc = fem_petsc.assemble_matrix(G_form)
            G_petsc.assemble()
            try:
                G_full = _petsc_mat_to_csr(G_petsc)
            finally:
                G_petsc.destroy()
            G_sub = G_full[B_dofs, :][:, B_dofs].tocsr()
            G_nitsche_csr = (0.5 * (G_sub + G_sub.T)).tocsr()

            self._nitsche_ops = NitscheBoundaryOperators(
                L_B=L_B_csr,
                F_nitsche=F_nitsche_csr,
                G_nitsche=G_nitsche_csr,
                gamma=gamma_val,
                boundary_dofs=B_dofs,
            )
            self._dirichlet_blocks = None
        elif is_lifting:
            assert B_dofs is not None and I_dofs is not None
            K_form = fem.form(K_bulk_ufl)
            K_full_petsc = fem_petsc.assemble_matrix(K_form)
            K_full_petsc.assemble()
            try:
                K_csr = _petsc_mat_to_csr(K_full_petsc)
            finally:
                K_full_petsc.destroy()
            K_sym = 0.5 * (K_csr + K_csr.T)
            K_IB = K_sym[I_dofs, :][:, B_dofs].tocsr()
            K_BI = K_IB.T.tocsr()
            K_BB = K_sym[B_dofs, :][:, B_dofs].tocsr()
            self._K = fem_petsc.assemble_matrix(K_form, bcs=bcs, diag=0.0)
            self._K.assemble()
        else:
            K_form = fem.form(K_bulk_ufl)
            self._K = fem_petsc.assemble_matrix(K_form)
            self._K.assemble()

        # Mass matrix M or row-sum lumped mass vector m_L
        M_IB = M_BI = M_BB = None
        if cfg.mass_lumping:
            self._m_lumped = fem_petsc.create_vector(self.V)
            m_form = fem.form(mass_weight * w_test * dx)
            with self._m_lumped.localForm() as loc:
                loc.set(0.0)
                fem.assemble_vector(loc.array, m_form)
            self._m_lumped.ghostUpdate(
                addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE
            )
            self._m_lumped.ghostUpdate(
                addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD
            )

            min_diag = float(self._m_lumped.min()[1])
            if min_diag <= 0.0:
                raise ValueError(
                    f"Lumped mass diagonal contains non-positive entry (min={min_diag:.3e})."
                )
            if is_lifting:
                assert B_dofs is not None
                with self._m_lumped.localForm() as loc:
                    m_full_B = np.asarray(loc.array[B_dofs], dtype=np.float64).copy()
                    loc.array[B_dofs] = 1.0
                self._m_lumped.ghostUpdate(
                    addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD
                )
                M_IB = None
                M_BI = None
                M_BB = sp.diags(m_full_B, format="csr", dtype=np.float64)
            self._inv_m_lumped = self._m_lumped.copy()
            self._inv_m_lumped.reciprocal()
            self._inv_m_lumped.ghostUpdate(
                addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD
            )
        else:
            M_form = fem.form(mass_weight * u_trial * w_test * dx)
            if is_lifting:
                assert B_dofs is not None and I_dofs is not None
                M_full_petsc = fem_petsc.assemble_matrix(M_form)
                M_full_petsc.assemble()
                try:
                    M_csr = _petsc_mat_to_csr(M_full_petsc)
                finally:
                    M_full_petsc.destroy()
                M_sym = 0.5 * (M_csr + M_csr.T)
                M_IB = M_sym[I_dofs, :][:, B_dofs].tocsr()
                M_BI = M_IB.T.tocsr()
                M_BB = M_sym[B_dofs, :][:, B_dofs].tocsr()
                self._M = fem_petsc.assemble_matrix(M_form, bcs=bcs, diag=1.0)
                self._M.assemble()
            else:
                self._M = fem_petsc.assemble_matrix(M_form)
                self._M.assemble()
            # Eagerly factorize M only for explicit schemes; implicit schemes lazy-init _M_ksp if r0 != 0
            if tc.is_explicit:
                self._M_ksp = self._create_mass_ksp(self._M)
            else:
                self._M_ksp = None

        if is_lifting:
            assert (
                B_dofs is not None
                and I_dofs is not None
                and K_IB is not None
                and K_BI is not None
                and K_BB is not None
                and M_BB is not None
            )
            self._dirichlet_blocks = DirichletBoundaryBlocks(
                boundary_dofs=B_dofs,
                interior_dofs=I_dofs,
                K_IB=K_IB,
                K_BI=K_BI,
                K_BB=K_BB,
                M_IB=M_IB,
                M_BI=M_BI,
                M_BB=M_BB,
            )

        # RHS linear form L(w) = int F(t, x) w dx + int f(t, x) w ds
        self._t_const = fem.Constant(mesh, PETSc.ScalarType(0.0))
        self._source_updaters = []

        if cfg.source_space_degree is None or cfg.source_space_degree == cfg.degree:
            V_src = self.V
        else:
            V_src = create_lagrange_space(
                mesh, cfg.source_space_degree, lagrange_variant=self._eff_lagrange_variant
            )

        rhs_terms: list[Any] = []

        compiled_F = compile_time_source(
            mesh, V_src, self.problem.F, self._t_const, name="interior_source"
        )
        if compiled_F is not None:
            expr_F = (
                compiled_F.expr
                if compiled_F.updater is not None
                else expand_derivatives(ufl.as_ufl(compiled_F.expr))
            )
            if not _is_zero_ufl(expr_F):
                rhs_terms.append(mass_weight * expr_F * w_test * dx)
                if compiled_F.updater is not None:
                    self._source_updaters.append(compiled_F.updater)

        if isinstance(self.problem.f, Mapping):
            if self.problem.facet_tags is None:
                raise ValueError(
                    "problem.facet_tags must be provided when boundary source f is a Mapping "
                    "from facet tag IDs to boundary sources."
                )
            ds = ufl.Measure(
                "ds", domain=mesh, subdomain_data=self.problem.facet_tags, metadata=ds_quad_meta
            )
            for tag, src in self.problem.f.items():
                compiled_f = compile_time_source(
                    mesh, V_src, src, self._t_const, name=f"boundary_source_{tag}"
                )
                if compiled_f is not None:
                    expr_f = (
                        compiled_f.expr
                        if compiled_f.updater is not None
                        else expand_derivatives(ufl.as_ufl(compiled_f.expr))
                    )
                    if not _is_zero_ufl(expr_f):
                        rhs_terms.append(expr_f * w_test * ds(int(tag)))
                        if compiled_f.updater is not None:
                            self._source_updaters.append(compiled_f.updater)
        else:
            compiled_f = compile_time_source(
                mesh, V_src, self.problem.f, self._t_const, name="boundary_source"
            )
            if compiled_f is not None:
                ds = ufl.Measure("ds", domain=mesh, metadata=ds_quad_meta)
                expr_f = (
                    compiled_f.expr
                    if compiled_f.updater is not None
                    else expand_derivatives(ufl.as_ufl(compiled_f.expr))
                )
                if not _is_zero_ufl(expr_f):
                    rhs_terms.append(expr_f * w_test * ds)
                    if compiled_f.updater is not None:
                        self._source_updaters.append(compiled_f.updater)

        if rhs_terms:
            L_ufl = rhs_terms[0]
            for term in rhs_terms[1:]:
                L_ufl = L_ufl + term
            self._L_form = fem.form(L_ufl)
        else:
            self._L_form = None

        # Effective implicit operator(s) A(alpha) = M + alpha * K compiled ONCE via fem.Constant
        needs_implicit = tc.is_composition or (tc.method == "newmark" and tc.beta > 0.0)
        if needs_implicit:
            self._alpha_const = fem.Constant(mesh, PETSc.ScalarType(0.0))
            stiff_ufl = K_bulk_ufl + nitsche_bdy_ufl if is_nitsche else K_bulk_ufl
            if cfg.mass_lumping:
                assert self._m_lumped is not None
                A_form = fem.form(self._alpha_const * stiff_ufl)
            else:
                A_form = fem.form(mass_weight * u_trial * w_test * dx + self._alpha_const * stiff_ufl)

            def _assemble_implicit_mat(alpha_val: float) -> PETSc.Mat:
                assert self._alpha_const is not None
                self._alpha_const.value = PETSc.ScalarType(alpha_val)
                if is_lifting:
                    diag_val = 0.0 if cfg.mass_lumping else 1.0
                    mat = fem_petsc.assemble_matrix(A_form, bcs=bcs, diag=diag_val)
                else:
                    mat = fem_petsc.assemble_matrix(A_form)
                mat.assemble()
                if cfg.mass_lumping:
                    assert self._m_lumped is not None
                    mat.setOption(PETSc.Mat.Option.NEW_NONZERO_ALLOCATION_ERR, False)
                    mat.setDiagonal(self._m_lumped, addv=PETSc.InsertMode.ADD_VALUES)
                    mat.assemble()
                return mat

            if tc.is_composition:
                weights = _COMPOSITION_WEIGHTS[tc.method]
                ksp_by_key: dict[float, PETSc.KSP] = {}
                self._stage_mats = []
                self._stage_ksps = []
                self._comp_stages = []
                for w in weights:
                    key = round(abs(w), 12)
                    if key not in ksp_by_key:
                        alpha = 0.25 * (w * tc.dt) ** 2
                        mat = _assemble_implicit_mat(alpha)
                        ksp = self._create_ksp(mat, role=f"a{len(self._stage_ksps)}")
                        self._stage_mats.append(mat)
                        self._stage_ksps.append(ksp)
                        ksp_by_key[key] = ksp
                    self._comp_stages.append((w, ksp_by_key[key]))
            else:
                alpha = tc.beta * tc.dt * tc.dt
                self._A = _assemble_implicit_mat(alpha)
                self._A_ksp = self._create_ksp(self._A, role="a")

        # Reusable scratch vectors
        self._b = fem_petsc.create_vector(self.V)
        self._r = fem_petsc.create_vector(self.V)
        self._Ku = fem_petsc.create_vector(self.V)
        self._u_tilde = fem_petsc.create_vector(self.V)
        self._v_tilde = fem_petsc.create_vector(self.V)
        self._work = fem_petsc.create_vector(self.V)
        self._mass_in = fem_petsc.create_vector(self.V)
        self._mass_out = fem_petsc.create_vector(self.V)
        if tc.method == "rk4":
            self._rk_u0 = fem_petsc.create_vector(self.V)
            self._rk_v0 = fem_petsc.create_vector(self.V)
            self._rk_kv = fem_petsc.create_vector(self.V)

        # CFL stability check for conditionally stable schemes
        self.dt_crit = None
        if cfg.check_cfl and not tc.is_unconditionally_stable:
            n_iter = max(cfg.cfl_power_iters, 80 if cfg.degree >= 2 else cfg.cfl_power_iters)
            dt_crit_cd = estimate_critical_dt(
                self._K,
                self._apply_M_inv,
                self._apply_M,
                self.u.x.petsc_vec,
                n_iter=n_iter,
            )
            if tc.method == "rk4":
                self.dt_crit = math.sqrt(2.0) * dt_crit_cd
            elif tc.gamma < 0.5 - 1e-14:
                self.dt_crit = 0.0
            elif tc.beta > 0.0:
                denom = 0.25 * (tc.gamma + 0.5) ** 2 - tc.beta
                self.dt_crit = dt_crit_cd * (0.5 / math.sqrt(denom)) if denom > 0.0 else dt_crit_cd
            else:
                self.dt_crit = dt_crit_cd

            if tc.dt > 0.99 * self.dt_crit:
                warnings.warn(
                    f"Time step dt={tc.dt:.6g} exceeds 0.99 * dt_crit={0.99 * self.dt_crit:.6g} "
                    f"(estimated dt_crit={self.dt_crit:.6g}) for method={tc.method!r} "
                    f"(beta={tc.beta}, gamma={tc.gamma}). "
                    "The explicit/conditionally stable integration may become unstable.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        self._assembled = True
        self._setup_time = time.perf_counter() - t0

    def compute_energy(
        self,
        u_vec: PETSc.Vec | fem.Function | None = None,
        v_vec: PETSc.Vec | fem.Function | None = None,
    ) -> float:
        """Compute discrete mechanical energy ``0.5 * (v^T M v + u^T K u)``."""
        if not self._assembled:
            raise RuntimeError("WaveSolver must be assembled before calling compute_energy().")

        assert self._K is not None and self._work is not None
        u_v = _as_petsc_vec(u_vec, self.u.x.petsc_vec)
        v_v = _as_petsc_vec(v_vec, self.v.x.petsc_vec)

        self._apply_M(v_v, self._work)
        kinetic = 0.5 * float(v_v.dot(self._work).real)

        self._K.mult(u_v, self._work)
        potential = 0.5 * float(u_v.dot(self._work).real)

        return kinetic + potential

    def apply_mass_vector(self, u_owned: np.ndarray) -> np.ndarray:
        """Compute owned entries of ``M u`` (consistent or lumped, matching ``problem.pde_form``).

        Safe to call inside ``rhs_fn`` callbacks during ``solve_with_rhs_callable`` (uses dedicated
        scratch vectors that do not alias time-stepping predictor/residual buffers).
        """
        if not self._assembled:
            raise RuntimeError("WaveSolver must be assembled before calling apply_mass_vector().")

        assert self._mass_in is not None and self._mass_out is not None
        n_owned = self.V.dofmap.index_map.size_local * self.V.dofmap.index_map_bs
        arr = np.asarray(u_owned, dtype=np.float64).reshape(-1)
        if arr.shape[0] != n_owned:
            raise ValueError(
                f"Expected owned DOF vector of length {n_owned}, got {arr.shape[0]}."
            )

        with self._mass_in.localForm() as loc:
            loc.array[:n_owned] = arr
        self._mass_in.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
        self._apply_M(self._mass_in, self._mass_out)
        with self._mass_out.localForm() as loc:
            return np.asarray(loc.array[:n_owned], dtype=np.float64).copy()

    def mass_inner_product(self, u1: np.ndarray, u2: np.ndarray) -> float:
        """Compute the discrete mass inner product ``u1^T M u2`` for owned DOF arrays."""
        if not self._assembled:
            raise RuntimeError("WaveSolver must be assembled before calling mass_inner_product().")

        assert self._work is not None and self._u_tilde is not None and self._v_tilde is not None
        n_owned = self.V.dofmap.index_map.size_local * self.V.dofmap.index_map_bs
        arr1 = np.asarray(u1, dtype=np.float64).reshape(-1)
        arr2 = np.asarray(u2, dtype=np.float64).reshape(-1)
        if arr1.shape[0] != n_owned or arr2.shape[0] != n_owned:
            raise ValueError(
                f"Expected owned DOF vectors of length {n_owned}, got {arr1.shape[0]} and {arr2.shape[0]}."
            )

        with self._u_tilde.localForm() as loc:
            loc.array[:n_owned] = arr1
        self._u_tilde.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)

        with self._v_tilde.localForm() as loc:
            loc.array[:n_owned] = arr2
        self._v_tilde.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)

        self._apply_M(self._v_tilde, self._work)
        val = float(self._u_tilde.dot(self._work).real)
        if self._dirichlet_blocks is not None:
            blk = self._dirichlet_blocks
            u1_B = arr1[blk.boundary_dofs]
            u2_B = arr2[blk.boundary_dofs]
            if np.any(u1_B != 0.0) or np.any(u2_B != 0.0):
                val -= float(np.dot(u1_B, u2_B))
                val += float(np.dot(u1_B, blk.M_BB @ u2_B))
                if blk.M_IB is not None and blk.M_BI is not None:
                    u1_I = arr1[blk.interior_dofs]
                    u2_I = arr2[blk.interior_dofs]
                    val += float(np.dot(u1_I, blk.M_IB @ u2_B))
                    val += float(np.dot(u1_B, blk.M_BI @ u2_I))
        return val

    def stiffness_inner_product(self, u1: np.ndarray, u2: np.ndarray) -> float:
        """Compute the discrete stiffness inner product ``u1^T K u2`` for owned DOF arrays.

        Under ``bc_type='dirichlet'`` with ``dirichlet_method='nitsche'``, this evaluates the
        symmetric Nitsche bilinear form ``a_h(u1, u2)`` (including boundary penalty terms when
        ``u|_dM != 0``), preserving ``energy_inner_product(u, v) == 2 * compute_energy()``.
        """
        if not self._assembled:
            raise RuntimeError("WaveSolver must be assembled before calling stiffness_inner_product().")

        assert self._K is not None and self._work is not None
        assert self._u_tilde is not None and self._v_tilde is not None
        n_owned = self.V.dofmap.index_map.size_local * self.V.dofmap.index_map_bs
        arr1 = np.asarray(u1, dtype=np.float64).reshape(-1)
        arr2 = np.asarray(u2, dtype=np.float64).reshape(-1)
        if arr1.shape[0] != n_owned or arr2.shape[0] != n_owned:
            raise ValueError(
                f"Expected owned DOF vectors of length {n_owned}, got {arr1.shape[0]} and {arr2.shape[0]}."
            )

        with self._u_tilde.localForm() as loc:
            loc.array[:n_owned] = arr1
        self._u_tilde.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)

        with self._v_tilde.localForm() as loc:
            loc.array[:n_owned] = arr2
        self._v_tilde.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)

        self._K.mult(self._v_tilde, self._work)
        val = float(self._u_tilde.dot(self._work).real)
        if self._dirichlet_blocks is not None:
            blk = self._dirichlet_blocks
            u1_B = arr1[blk.boundary_dofs]
            u2_B = arr2[blk.boundary_dofs]
            if np.any(u1_B != 0.0) or np.any(u2_B != 0.0):
                u1_I = arr1[blk.interior_dofs]
                u2_I = arr2[blk.interior_dofs]
                val += float(np.dot(u1_B, blk.K_BB @ u2_B))
                val += float(np.dot(u1_I, blk.K_IB @ u2_B))
                val += float(np.dot(u1_B, blk.K_BI @ u2_I))
        return val

    def _run_time_loop(
        self,
        rhs_setter: Callable[[float], None],
        n_steps: int,
        record_every: int,
        on_record: Callable[[int, float, np.ndarray], None] | None = None,
        callback: Callable[[int, float, fem.Function, fem.Function], None] | None = None,
        record_final: bool = True,
        on_record_with_accel: Callable[[int, float, np.ndarray, np.ndarray | None], None] | None = None,
    ) -> None:
        """Execute time stepping from ``t = 0`` for ``n_steps`` steps using ``rhs_setter``."""
        assert self._K is not None
        assert self._b is not None and self._r is not None and self._Ku is not None
        assert self._u_tilde is not None and self._v_tilde is not None

        tc = self.time_config
        cfg = self.solver_config
        dt = tc.dt
        beta = tc.beta
        gamma = tc.gamma

        u_vec = self.u.x.petsc_vec
        v_vec = self.v.x.petsc_vec
        a_vec = self.a.x.petsc_vec
        u_tilde = self._u_tilde
        v_tilde = self._v_tilde

        # Consistent initial acceleration: M a_0 = b(0) - K u_0
        rhs_setter(0.0)
        self._K.mult(u_vec, self._Ku)
        self._b.copy(result=self._r)
        self._r.axpy(-1.0, self._Ku)
        if float(self._r.norm()) == 0.0:
            a_vec.set(0.0)
        else:
            self._apply_M_inv(self._r, a_vec)
        self.a.x.scatter_forward()

        n_owned = self.V.dofmap.index_map.size_local * self.V.dofmap.index_map_bs
        rec_idx = 0
        if on_record is not None:
            on_record(rec_idx, 0.0, self.u.x.array[:n_owned])
            rec_idx += 1
        elif on_record_with_accel is not None:
            a0 = None if cfg.mass_lumping else self.a.x.array[:n_owned]
            on_record_with_accel(rec_idx, 0.0, self.u.x.array[:n_owned], a0)
            rec_idx += 1

        method = tc.method
        is_composition = tc.is_composition

        if method == "newmark":
            coeff_a_u = dt * dt * (0.5 - beta)
            coeff_a_v = dt * (1.0 - gamma)
            beta_dt2 = beta * dt * dt
            gamma_dt = gamma * dt
            explicit_lumped = (beta == 0.0) and cfg.mass_lumping
            explicit_exact = (beta == 0.0) and (not cfg.mass_lumping)
        elif method == "rk4":
            assert (
                self._rk_u0 is not None
                and self._rk_v0 is not None
                and self._rk_kv is not None
            )
            rk_u0 = self._rk_u0
            rk_v0 = self._rk_v0
            rk_kv = self._rk_kv
            half_dt = 0.5 * dt
            dt6 = dt / 6.0
            dt3 = dt / 3.0
        elif is_composition:
            n_stages = len(self._comp_stages)
            last_stage = n_stages - 1
        else:
            raise ValueError(f"Unsupported time integration method: {method!r}")

        for step in range(1, n_steps + 1):
            t_next = step * dt

            if method == "newmark":
                # Predictors
                u_vec.copy(result=u_tilde)
                u_tilde.axpy(dt, v_vec)
                if coeff_a_u != 0.0:
                    u_tilde.axpy(coeff_a_u, a_vec)

                v_vec.copy(result=v_tilde)
                if coeff_a_v != 0.0:
                    v_tilde.axpy(coeff_a_v, a_vec)

                # Set RHS at t_{n+1} and form residual r = b(t_{n+1}) - K u_tilde
                rhs_setter(t_next)
                self._K.mult(u_tilde, self._Ku)
                self._b.copy(result=self._r)
                self._r.axpy(-1.0, self._Ku)

                # Solve A a_{n+1} = r
                if explicit_lumped:
                    assert self._inv_m_lumped is not None
                    a_vec.pointwiseMult(self._inv_m_lumped, self._r)
                elif explicit_exact:
                    assert self._M_ksp is not None
                    self._M_ksp.solve(self._r, a_vec)
                    reason = self._M_ksp.getConvergedReason()
                    if reason < 0:
                        raise RuntimeError(
                            f"Explicit mass KSP solve failed at step {step} (reason={reason})."
                        )
                else:
                    assert self._A_ksp is not None
                    self._A_ksp.solve(self._r, a_vec)
                    reason = self._A_ksp.getConvergedReason()
                    if reason < 0:
                        raise RuntimeError(
                            f"Implicit KSP solve failed at step {step} (reason={reason})."
                        )

                # Correctors
                u_tilde.copy(result=u_vec)
                if beta_dt2 != 0.0:
                    u_vec.axpy(beta_dt2, a_vec)

                v_tilde.copy(result=v_vec)
                if gamma_dt != 0.0:
                    v_vec.axpy(gamma_dt, a_vec)

            elif is_composition:
                t_cur = (step - 1) * dt
                for stage_idx, (w_j, ksp_j) in enumerate(self._comp_stages):
                    h_j = w_j * dt
                    t_sub = t_next if stage_idx == last_stage else t_cur + h_j
                    t_cur = t_sub

                    quarter_h2 = 0.25 * h_j * h_j
                    half_h = 0.5 * h_j

                    u_vec.copy(result=u_tilde)
                    u_tilde.axpy(h_j, v_vec)
                    u_tilde.axpy(quarter_h2, a_vec)

                    v_vec.copy(result=v_tilde)
                    v_tilde.axpy(half_h, a_vec)

                    rhs_setter(t_sub)
                    self._K.mult(u_tilde, self._Ku)
                    self._b.copy(result=self._r)
                    self._r.axpy(-1.0, self._Ku)

                    ksp_j.solve(self._r, a_vec)
                    reason = ksp_j.getConvergedReason()
                    if reason < 0:
                        raise RuntimeError(
                            f"Composition stage {stage_idx + 1} KSP solve failed at step {step} "
                            f"(reason={reason})."
                        )

                    u_tilde.copy(result=u_vec)
                    u_vec.axpy(quarter_h2, a_vec)

                    v_tilde.copy(result=v_vec)
                    v_vec.axpy(half_h, a_vec)

            else:  # rk4
                t_mid = (step - 0.5) * dt
                u_vec.copy(result=rk_u0)
                v_vec.copy(result=rk_v0)

                # Stage 1 at t_n: _b already holds b(t_n)
                self._K.mult(rk_u0, self._Ku)
                self._b.copy(result=self._r)
                self._r.axpy(-1.0, self._Ku)
                self._apply_M_inv(self._r, rk_kv)

                u_vec.axpy(dt6, rk_v0)
                v_vec.axpy(dt6, rk_kv)

                rk_u0.copy(result=u_tilde)
                u_tilde.axpy(half_dt, rk_v0)
                rk_v0.copy(result=v_tilde)
                v_tilde.axpy(half_dt, rk_kv)

                # Stage 2 at t_n + 0.5*dt
                rhs_setter(t_mid)
                self._K.mult(u_tilde, self._Ku)
                self._b.copy(result=self._r)
                self._r.axpy(-1.0, self._Ku)
                self._apply_M_inv(self._r, rk_kv)

                u_vec.axpy(dt3, v_tilde)
                v_vec.axpy(dt3, rk_kv)

                rk_u0.copy(result=u_tilde)
                u_tilde.axpy(half_dt, v_tilde)
                rk_v0.copy(result=v_tilde)
                v_tilde.axpy(half_dt, rk_kv)

                # Stage 3 at t_n + 0.5*dt: reuse _b
                self._K.mult(u_tilde, self._Ku)
                self._b.copy(result=self._r)
                self._r.axpy(-1.0, self._Ku)
                self._apply_M_inv(self._r, rk_kv)

                u_vec.axpy(dt3, v_tilde)
                v_vec.axpy(dt3, rk_kv)

                rk_u0.copy(result=u_tilde)
                u_tilde.axpy(dt, v_tilde)
                rk_v0.copy(result=v_tilde)
                v_tilde.axpy(dt, rk_kv)

                # Stage 4 at t_{n+1}
                rhs_setter(t_next)
                self._K.mult(u_tilde, self._Ku)
                self._b.copy(result=self._r)
                self._r.axpy(-1.0, self._Ku)
                self._apply_M_inv(self._r, rk_kv)

                u_vec.axpy(dt6, v_tilde)
                v_vec.axpy(dt6, rk_kv)

            self.t = t_next

            should_record = (record_every > 0 and step % record_every == 0) or (
                record_final and step == n_steps
            )
            if should_record:
                if on_record is not None:
                    on_record(rec_idx, t_next, self.u.x.array[:n_owned])
                    rec_idx += 1
                elif on_record_with_accel is not None:
                    if cfg.mass_lumping:
                        a_rec = None
                    else:
                        if method == "rk4":
                            # Stage 4 already evaluated rhs_setter(t_next) into self._b
                            self._K.mult(u_vec, self._Ku)
                            self._b.copy(result=self._r)
                            self._r.axpy(-1.0, self._Ku)
                            if float(self._r.norm()) == 0.0:
                                a_vec.set(0.0)
                            else:
                                self._apply_M_inv(self._r, a_vec)
                        a_rec = self.a.x.array[:n_owned]
                    on_record_with_accel(rec_idx, t_next, self.u.x.array[:n_owned], a_rec)
                    rec_idx += 1

            if callback is not None:
                self.u.x.scatter_forward()
                self.v.x.scatter_forward()
                callback(step, t_next, self.u, self.v)

        # Keep self.a consistent with (u, b) at t_end for RK4
        if method == "rk4" and n_steps > 0:
            self._K.mult(u_vec, self._Ku)
            self._b.copy(result=self._r)
            self._r.axpy(-1.0, self._Ku)
            if float(self._r.norm()) == 0.0:
                a_vec.set(0.0)
            else:
                self._apply_M_inv(self._r, a_vec)

        # Ensure ghost entries on u, v, a are fully synchronized upon return
        self.u.x.scatter_forward()
        self.v.x.scatter_forward()
        self.a.x.scatter_forward()

    def solve_with_rhs_callable(
        self,
        rhs_fn: Callable[[float, PETSc.Vec], bool],
        n_steps: int | None = None,
        record_every: int = 1,
        on_record: Callable[[int, float, np.ndarray], None] | None = None,
        return_final_u: bool = False,
        zero_initial_conditions: bool = True,
        on_record_with_accel: Callable[[int, float, np.ndarray, np.ndarray | None], None] | None = None,
    ) -> np.ndarray | None:
        """Run time stepping using a pre-assembled RHS vector callable without UFL reassembly.

        Parameters
        ----------
        rhs_fn:
            Callable ``(t, out_vec) -> is_nonzero`` that writes the Galerkin load vector
            ``b(t)`` into ``out_vec``. Returning ``False`` indicates an identically zero
            RHS and triggers a fast zero-fill.
        n_steps:
            Number of time steps to execute. Defaults to ``self.time_config.num_steps``.
        record_every:
            Invoke ``on_record`` at ``t = 0`` and every ``record_every`` steps (``0`` disables
            intermediate recording).
        on_record:
            Optional callback ``(rec_idx, t, u_owned)`` invoked synchronously at recorded steps.
        return_final_u:
            If True, return a ``float64`` copy of owned DOF values ``u`` at final step.
        zero_initial_conditions:
            If True (default for Boundary Control), initialize ``u(0) = v(0) = 0`` directly.
            Otherwise interpolate ``self.problem.u0`` and ``self.problem.v0``.
        """
        if not self._assembled:
            self.assemble()

        assert self._b is not None
        steps = self.time_config.num_steps if n_steps is None else int(n_steps)
        if steps < 0:
            raise ValueError(f"n_steps must be non-negative, got {steps}")

        if zero_initial_conditions:
            self.u.x.array[:] = 0.0
            self.v.x.array[:] = 0.0
            self.u.x.scatter_forward()
            self.v.x.scatter_forward()
        else:
            interpolate_spatial_into(self.u, self.problem.u0)
            interpolate_spatial_into(self.v, self.problem.v0)
        self.t = 0.0

        b_vec = self._b

        def _rhs_setter(t_val: float) -> None:
            nonzero = rhs_fn(t_val, b_vec)
            if not nonzero:
                b_vec.set(0.0)

        self._run_time_loop(
            rhs_setter=_rhs_setter,
            n_steps=steps,
            record_every=record_every,
            on_record=on_record,
            callback=None,
            record_final=False,
            on_record_with_accel=on_record_with_accel,
        )

        if return_final_u:
            n_owned = self.V.dofmap.index_map.size_local * self.V.dofmap.index_map_bs
            return self.u.x.array[:n_owned].astype(np.float64, copy=True)
        return None

    def solve(
        self,
        callback: Callable[[int, float, fem.Function, fem.Function], None] | None = None,
    ) -> SolutionHistory:
        """Run the configured time integration from ``t = 0`` to ``n_steps * dt``."""
        if not self._assembled:
            self.assemble()

        t_solve_start = time.perf_counter()

        tc = self.time_config
        cfg = self.solver_config
        n_steps = tc.num_steps

        # Initial conditions u_0, v_0
        interpolate_spatial_into(self.u, self.problem.u0)
        interpolate_spatial_into(self.v, self.problem.v0)
        self.t = 0.0

        n_owned = self.V.dofmap.index_map.size_local * self.V.dofmap.index_map_bs

        times: list[float] = []
        u_snaps: list[np.ndarray] = []
        v_snaps: list[np.ndarray] | None = [] if cfg.record_velocity else None
        energies: list[float] | None = [] if cfg.compute_energy else None

        def _record(_rec_idx: int, t_val: float, u_owned: np.ndarray) -> None:
            times.append(t_val)
            u_snaps.append(u_owned.astype(np.float64, copy=True))
            if v_snaps is not None:
                v_snaps.append(self.v.x.array[:n_owned].astype(np.float64, copy=True))
            if energies is not None:
                energies.append(self.compute_energy())

        self._run_time_loop(
            rhs_setter=self._assemble_rhs,
            n_steps=n_steps,
            record_every=cfg.record_every,
            on_record=_record,
            callback=callback,
            record_final=True,
        )

        solve_time = time.perf_counter() - t_solve_start

        return SolutionHistory(
            times=np.asarray(times, dtype=np.float64),
            u_snapshots=np.vstack(u_snaps),
            v_snapshots=np.vstack(v_snaps) if v_snaps is not None else None,
            energies=np.asarray(energies, dtype=np.float64) if energies is not None else None,
            setup_time=self._setup_time,
            solve_time=solve_time,
            n_steps=n_steps,
            dt=tc.dt,
            dt_crit=self.dt_crit,
            metadata={
                "method": tc.method,
                "pde_form": self.problem.pde_form,
                "bc_type": self.problem.bc_type,
                "dirichlet_method": (
                    cfg.dirichlet_method if self.problem.bc_type == "dirichlet" else None
                ),
                "nitsche_gamma_factor": (
                    cfg.nitsche_gamma_factor
                    if (self.problem.bc_type == "dirichlet" and cfg.dirichlet_method == "nitsche")
                    else None
                ),
                "order": tc.order,
                "beta": tc.beta,
                "gamma": tc.gamma,
                "degree": cfg.degree,
                "lagrange_variant": resolve_lagrange_variant(cfg.degree, self._eff_lagrange_variant),
                "quadrature_degree": cfg.quadrature_degree,
                "quadrature_rule": cfg.quadrature_rule,
                "mass_lumping": cfg.mass_lumping,
                "mass_solver": cfg.mass_solver,
                "linear_solver": cfg.linear_solver,
                "n_dofs_local": n_owned,
                "n_dofs_global": self.V.dofmap.index_map.size_global * self.V.dofmap.index_map_bs,
            },
        )

    def destroy(self) -> None:
        """Free all internally allocated PETSc matrices, vectors, and KSP solvers."""
        _destroy_petsc(self._A_ksp)
        _destroy_petsc(self._M_ksp)
        for ksp in self._stage_ksps:
            _destroy_petsc(ksp)
        for mat in self._stage_mats:
            _destroy_petsc(mat)
        _destroy_petsc(self._A)
        _destroy_petsc(self._M)
        _destroy_petsc(self._K)
        _destroy_petsc(self._m_lumped)
        _destroy_petsc(self._inv_m_lumped)
        _destroy_petsc(self._b)
        _destroy_petsc(self._r)
        _destroy_petsc(self._Ku)
        _destroy_petsc(self._u_tilde)
        _destroy_petsc(self._v_tilde)
        _destroy_petsc(self._work)
        _destroy_petsc(self._mass_in)
        _destroy_petsc(self._mass_out)
        _destroy_petsc(self._rk_u0)
        _destroy_petsc(self._rk_v0)
        _destroy_petsc(self._rk_kv)

        self._A_ksp = None
        self._M_ksp = None
        self._stage_ksps = []
        self._stage_mats = []
        self._comp_stages = []
        self._A = None
        self._M = None
        self._K = None
        self._m_lumped = None
        self._inv_m_lumped = None
        self._dirichlet_bc = None
        self._dirichlet_blocks = None
        self._nitsche_ops = None
        self._b = None
        self._r = None
        self._Ku = None
        self._u_tilde = None
        self._v_tilde = None
        self._work = None
        self._mass_in = None
        self._mass_out = None
        self._rk_u0 = None
        self._rk_v0 = None
        self._rk_kv = None
        self._L_form = None
        self._t_const = None
        self._alpha_const = None
        self._source_updaters = []
        self._c_func = None
        self._c_expr = None
        self._assembled = False
