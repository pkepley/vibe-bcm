"""Abstractions for wave speed, initial conditions, interior forcing, and boundary sources."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import inspect
from typing import Any, Callable, Literal, Mapping

import basix
import basix.ufl
from dolfinx import fem, mesh as dmesh
from petsc4py import PETSc
import numpy as np
import ufl


def resolve_lagrange_variant(degree: int, lagrange_variant: str = "auto") -> str:
    """Resolve ``lagrange_variant='auto'`` to a concrete Basix Lagrange variant name.

    Uses ``equispaced`` for ``degree <= 2`` and ``gll_warped`` for ``degree >= 3``
    to prevent Runge oscillations and poor conditioning at high polynomial order.
    """
    if lagrange_variant == "auto":
        return "equispaced" if degree <= 2 else "gll_warped"
    return lagrange_variant


def create_lagrange_space(
    domain: dmesh.Mesh,
    degree: int,
    lagrange_variant: str = "auto",
) -> fem.FunctionSpace:
    """Create a scalar CG Lagrange ``FunctionSpace`` with optional Basix node variant."""
    if degree < 1:
        raise ValueError(f"FEM degree must be >= 1, got {degree}")
    resolved = resolve_lagrange_variant(degree, lagrange_variant)
    if resolved == "equispaced":
        return fem.functionspace(domain, ("Lagrange", degree))
    variant_enum = getattr(basix.LagrangeVariant, resolved, None)
    if variant_enum is None:
        raise ValueError(f"Unsupported Basix LagrangeVariant: {resolved!r}")
    el = basix.ufl.element("Lagrange", domain.basix_cell(), degree, variant_enum)
    return fem.functionspace(domain, el)


def get_interpolation_points(V: fem.FunctionSpace) -> np.ndarray:
    """Return element interpolation points across DOLFINx 0.9 and 0.10+."""
    pts = V.element.interpolation_points
    return pts() if callable(pts) else pts


class UFLSpatialExpression:
    """Factory producing a time-independent UFL expression ``fn(x)``."""

    def __init__(self, fn: Callable[[Any], Any]) -> None:
        self.fn = fn

    def build(self, domain: dmesh.Mesh) -> Any:
        x = ufl.SpatialCoordinate(domain)
        return self.fn(x)


class UFLTimeExpression:
    """Factory producing a time-dependent UFL expression ``fn(t, x)`` or ``fn(t, x, n)``.

    ``t`` is a ``dolfinx.fem.Constant`` whose value is updated in-place at each time step,
    giving exact quadrature-point evaluation with zero JIT recompilation.
    """

    def __init__(self, fn: Callable[..., Any]) -> None:
        self.fn = fn
        sig = inspect.signature(fn)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        self._n_args = 3 if has_varargs else len(params)

    def build(self, domain: dmesh.Mesh, t_const: fem.Constant) -> Any:
        x = ufl.SpatialCoordinate(domain)
        if self._n_args >= 3:
            n = ufl.FacetNormal(domain)
            return self.fn(t_const, x, n)
        return self.fn(t_const, x)


SpatialSourceLike = float | int | fem.Function | UFLSpatialExpression | Callable[[np.ndarray], np.ndarray] | Any
TimeSourceLike = (
    None
    | float
    | int
    | UFLTimeExpression
    | Callable[[float, np.ndarray], np.ndarray]
    | Any
)
BoundarySourceLike = TimeSourceLike | Mapping[int, TimeSourceLike]


VALID_PDE_FORMS = frozenset({"divergence", "non_divergence"})
VALID_BC_TYPES = frozenset({"neumann", "dirichlet"})


@dataclass
class WaveProblem:
    """Full specification of the acoustic wave equation problem.

    Supports two weak forms via ``pde_form``:
    - ``"divergence"`` (default):
        u_tt - div(c(x)^2 * grad(u)) = F(t, x)   in (0, T) x Omega
        c(x)^2 * du/dn               = f(t, x)   on (0, T) x dOmega  (bc_type="neumann")
    - ``"non_divergence"`` (2D Laplace-Beltrami / Proposition 6):
        u_tt - c(x)^2 * Delta u      = F(t, x)   in (0, T) x Omega
        du/dn                        = f(t, x)   on (0, T) x dOmega  (bc_type="neumann")
    and two boundary condition types via ``bc_type``:
    - ``"neumann"`` (default): natural Neumann boundary loading on all DOFs.
    - ``"dirichlet"``: strong homogeneous Dirichlet elimination on exterior boundary DOFs ``B``
      (for semi-discrete Dirichlet lifting on interior DOFs ``I`` with cached boundary blocks).
    with initial conditions ``u(0, x) = u0(x)``, ``u_t(0, x) = v0(x)``.
    """

    mesh: dmesh.Mesh
    c: SpatialSourceLike = 1.0
    u0: SpatialSourceLike | None = None
    v0: SpatialSourceLike | None = None
    F: TimeSourceLike = None
    f: BoundarySourceLike = None
    facet_tags: dmesh.MeshTags | None = None
    pde_form: Literal["divergence", "non_divergence"] = "divergence"
    bc_type: Literal["neumann", "dirichlet"] = "neumann"
    dirichlet_tags: int | Sequence[int] | None = None

    def __post_init__(self) -> None:
        if self.pde_form not in VALID_PDE_FORMS:
            raise ValueError(
                f"pde_form must be one of {sorted(VALID_PDE_FORMS)}, got {self.pde_form!r}"
            )
        if self.bc_type not in VALID_BC_TYPES:
            raise ValueError(
                f"bc_type must be one of {sorted(VALID_BC_TYPES)}, got {self.bc_type!r}"
            )
        if self.dirichlet_tags is not None:
            if self.facet_tags is None:
                raise ValueError(
                    "problem.facet_tags must be provided when dirichlet_tags is specified."
                )
            tags = (
                (int(self.dirichlet_tags),)
                if isinstance(self.dirichlet_tags, (int, np.integer))
                else tuple(int(t) for t in self.dirichlet_tags)
            )
            if not tags:
                raise ValueError("dirichlet_tags must be non-empty when specified.")


def build_speed_ufl(
    domain: dmesh.Mesh,
    c: SpatialSourceLike,
    space_degree: int = 1,
    lagrange_variant: str = "auto",
) -> tuple[Any, fem.Function | None]:
    """Convert a wave speed specification into a UFL expression (and optional Function)."""
    if isinstance(c, (int, float, np.floating, np.integer)):
        val = float(c)
        if val <= 0.0:
            raise ValueError(f"Wave speed c must be strictly positive, got {val}")
        return fem.Constant(domain, PETSc.ScalarType(val)), None
    if isinstance(c, fem.Function):
        return c, c
    if isinstance(c, UFLSpatialExpression):
        return c.build(domain), None
    if isinstance(c, ufl.core.expr.Expr):
        return c, None
    if callable(c):
        Vc = create_lagrange_space(domain, space_degree, lagrange_variant=lagrange_variant)
        c_func = fem.Function(Vc, name="wave_speed")
        c_func.interpolate(c)
        if np.any(c_func.x.array <= 0.0):
            raise ValueError("Wave speed c(x) must be strictly positive everywhere on the mesh.")
        return c_func, c_func
    raise TypeError(f"Unsupported wave speed specification of type {type(c).__name__}")


def interpolate_spatial_into(target: fem.Function, source: SpatialSourceLike | None) -> None:
    """Populate ``target`` from a scalar, callable, Function, or UFL expression."""
    target.x.array[:] = 0.0
    if source is None:
        target.x.scatter_forward()
        return
    if isinstance(source, (int, float, np.floating, np.integer)):
        target.x.array[:] = PETSc.ScalarType(source)
        target.x.scatter_forward()
        return
    if isinstance(source, fem.Function):
        target.interpolate(source)
        target.x.scatter_forward()
        return
    if isinstance(source, UFLSpatialExpression):
        expr = source.build(target.function_space.mesh)
        compiled = fem.Expression(expr, get_interpolation_points(target.function_space))
        target.interpolate(compiled)
        target.x.scatter_forward()
        return
    if isinstance(source, ufl.core.expr.Expr):
        compiled = fem.Expression(source, get_interpolation_points(target.function_space))
        target.interpolate(compiled)
        target.x.scatter_forward()
        return
    if callable(source):
        target.interpolate(source)
        target.x.scatter_forward()
        return
    raise TypeError(f"Unsupported spatial source of type {type(source).__name__}")


@dataclass
class CompiledTimeSource:
    """Runtime handle holding a UFL expression plus any per-step update hook."""

    expr: Any
    updater: Callable[[float], None] | None = None


def compile_time_source(
    domain: dmesh.Mesh,
    V_source: fem.FunctionSpace,
    source: TimeSourceLike,
    t_const: fem.Constant,
    name: str = "source",
) -> CompiledTimeSource | None:
    """Compile a time-dependent source into a UFL expression and optional updater."""
    if source is None:
        return None
    if isinstance(source, (int, float, np.floating, np.integer)):
        if float(source) == 0.0:
            return None
        return CompiledTimeSource(expr=fem.Constant(domain, PETSc.ScalarType(source)), updater=None)
    if isinstance(source, UFLTimeExpression):
        return CompiledTimeSource(expr=source.build(domain, t_const), updater=None)
    if isinstance(source, ufl.core.expr.Expr):
        return CompiledTimeSource(expr=source, updater=None)
    if callable(source):
        fn = fem.Function(V_source, name=name)

        def _update(t_val: float) -> None:
            fn.interpolate(lambda x: source(t_val, x))
            fn.x.scatter_forward()

        return CompiledTimeSource(expr=fn, updater=_update)
    raise TypeError(f"Unsupported time source of type {type(source).__name__}")


def eval_speed_at_points(
    c: SpatialSourceLike,
    points: np.ndarray,
    domain: dmesh.Mesh | None = None,
) -> np.ndarray:
    """Evaluate wave speed ``c`` at points of shape ``(3, N)`` returning shape ``(N,)``."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] != 3:
        raise ValueError(f"points must have shape (3, N), got {pts.shape}")
    n_pts = pts.shape[1]

    if isinstance(c, (int, float, np.floating, np.integer)):
        return np.full(n_pts, float(c), dtype=np.float64)
    if isinstance(c, fem.Function):
        from dolfinx import geometry

        mesh = c.function_space.mesh
        bb_tree = geometry.bb_tree(mesh, mesh.topology.dim)
        pts_T = np.ascontiguousarray(pts.T, dtype=mesh.geometry.x.dtype)
        candidates = geometry.compute_collisions_points(bb_tree, pts_T)
        colliding = geometry.compute_colliding_cells(mesh, candidates, pts_T)
        cells = np.empty(n_pts, dtype=np.int32)
        for i in range(n_pts):
            links = colliding.links(i)
            if len(links) == 0:
                raise ValueError(f"Point {pts_T[i]} lies outside the mesh domain.")
            cells[i] = links[0]
        vals = c.eval(pts_T, cells)
        return np.asarray(vals, dtype=np.float64).reshape(-1)
    if isinstance(c, (UFLSpatialExpression, ufl.core.expr.Expr)):
        if domain is None:
            raise ValueError("domain must be provided to evaluate a UFL wave speed expression.")
        Vc = fem.functionspace(domain, ("Lagrange", 1))
        fn = fem.Function(Vc)
        interpolate_spatial_into(fn, c)
        return eval_speed_at_points(fn, pts, domain=domain)
    if callable(c):
        vals = np.asarray(c(pts), dtype=np.float64)
        if vals.ndim == 0:
            return np.full(n_pts, float(vals), dtype=np.float64)
        return vals.reshape(-1)
    raise TypeError(f"Unsupported wave speed specification of type {type(c).__name__}")
