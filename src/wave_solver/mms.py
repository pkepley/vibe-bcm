"""Method of Manufactured Solutions (MMS) helpers and exact error norms."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import Any

from dolfinx import fem, mesh as dmesh
from mpi4py import MPI
import numpy as np
from petsc4py import PETSc
import ufl
from ufl.algorithms import expand_derivatives

from wave_solver.sources import UFLSpatialExpression, UFLTimeExpression, WaveProblem


@dataclass(frozen=True)
class ErrorMetrics:
    """Quadrature-integrated L2 and H1 error metrics against an exact UFL expression."""

    l2_error: float
    l2_rel_error: float
    h1_semi_error: float
    h1_error: float
    l2_norm_exact: float


def _as_domain_ufl(expr: Any, domain: dmesh.Mesh) -> Any:
    """Wrap pure Python numbers or UFL scalar/zero constants in a domain-bound fem.Constant."""
    if isinstance(expr, (int, float, np.floating, np.integer)):
        return fem.Constant(domain, PETSc.ScalarType(float(expr)))
    expr_ufl = ufl.as_ufl(expr)
    if isinstance(expr_ufl, ufl.constantvalue.Zero):
        return fem.Constant(domain, PETSc.ScalarType(0.0))
    if isinstance(expr_ufl, ufl.constantvalue.ScalarValue):
        return fem.Constant(domain, PETSc.ScalarType(float(expr_ufl)))
    return expr_ufl


class ManufacturedSolution:
    """Symbolic Method of Manufactured Solutions generator using UFL differentiation.

    Given a manufactured solution ``u_fn(t, x)`` and wave speed ``c_fn`` (scalar or
    callable ``c_fn(x)``), automatically derives exact initial conditions ``u0``, ``v0``,
    interior forcing ``F = u_tt - div(c(x)^2 * grad(u))``, and Neumann boundary flux
    ``f = c(x)^2 * dot(grad(u), n)``.
    """

    def __init__(
        self,
        u_fn: Callable[[Any, Any], Any],
        c_fn: float | int | Callable[[Any], Any] = 1.0,
        u_t_fn: Callable[[Any, Any], Any] | None = None,
        u_tt_fn: Callable[[Any, Any], Any] | None = None,
    ) -> None:
        self.u_fn = u_fn
        self.c_fn = c_fn
        self.u_t_fn = u_t_fn
        self.u_tt_fn = u_tt_fn

    def _eval_c_ufl(self, domain: dmesh.Mesh, x: Any) -> Any:
        if isinstance(self.c_fn, (int, float, np.floating, np.integer)):
            return fem.Constant(domain, PETSc.ScalarType(float(self.c_fn)))
        return _as_domain_ufl(self.c_fn(x), domain)

    def _eval_u_t_ufl(self, domain: dmesh.Mesh, t_var: Any, x: Any) -> Any:
        if self.u_t_fn is not None:
            return expand_derivatives(ufl.as_ufl(self.u_t_fn(t_var, x)))
        u_expr = ufl.as_ufl(self.u_fn(t_var, x))
        return expand_derivatives(ufl.diff(u_expr, t_var))

    def _eval_u_tt_ufl(self, domain: dmesh.Mesh, t_var: Any, x: Any) -> Any:
        if self.u_tt_fn is not None:
            return expand_derivatives(ufl.as_ufl(self.u_tt_fn(t_var, x)))
        u_t = self._eval_u_t_ufl(domain, t_var, x)
        return expand_derivatives(ufl.diff(u_t, t_var))

    def build_problem(
        self,
        mesh: dmesh.Mesh,
        facet_tags: dmesh.MeshTags | None = None,
    ) -> WaveProblem:
        """Build a complete ``WaveProblem`` with exact MMS forcing, Neumann BC, and ICs."""
        c_spec: Any = (
            float(self.c_fn)
            if isinstance(self.c_fn, (int, float, np.floating, np.integer))
            else UFLSpatialExpression(self.c_fn)
        )

        def _u0_fn(x: Any) -> Any:
            t0 = fem.Constant(mesh, PETSc.ScalarType(0.0))
            t0_var = ufl.variable(t0)
            val = expand_derivatives(ufl.as_ufl(self.u_fn(t0_var, x)))
            return _as_domain_ufl(val, mesh)

        def _v0_fn(x: Any) -> Any:
            t0 = fem.Constant(mesh, PETSc.ScalarType(0.0))
            t0_var = ufl.variable(t0)
            val = self._eval_u_t_ufl(mesh, t0_var, x)
            return _as_domain_ufl(val, mesh)

        def _F_fn(t_const: fem.Constant, x: Any) -> Any:
            t_var = ufl.variable(t_const)
            u_expr = _as_domain_ufl(self.u_fn(t_var, x), mesh)
            u_tt = self._eval_u_tt_ufl(mesh, t_var, x)
            c_expr = self._eval_c_ufl(mesh, x)
            return expand_derivatives(u_tt - ufl.div(c_expr**2 * ufl.grad(u_expr)))

        def _f_fn(t_const: fem.Constant, x: Any, n: Any) -> Any:
            t_var = ufl.variable(t_const)
            u_expr = _as_domain_ufl(self.u_fn(t_var, x), mesh)
            c_expr = self._eval_c_ufl(mesh, x)
            return expand_derivatives(c_expr**2 * ufl.dot(ufl.grad(u_expr), n))

        return WaveProblem(
            mesh=mesh,
            c=c_spec,
            u0=UFLSpatialExpression(_u0_fn),
            v0=UFLSpatialExpression(_v0_fn),
            F=UFLTimeExpression(_F_fn),
            f=UFLTimeExpression(_f_fn),
            facet_tags=facet_tags,
        )

    def exact_ufl(self, mesh: dmesh.Mesh, t_val: float) -> Any:
        """Return the exact UFL expression ``u(t_val, x)`` bound to ``mesh``."""
        x = ufl.SpatialCoordinate(mesh)
        t_const = fem.Constant(mesh, PETSc.ScalarType(float(t_val)))
        t_var = ufl.variable(t_const)
        val = expand_derivatives(ufl.as_ufl(self.u_fn(t_var, x)))
        return _as_domain_ufl(val, mesh)

    def exact_grad_ufl(self, mesh: dmesh.Mesh, t_val: float) -> Any:
        """Return the exact spatial gradient UFL expression ``grad(u(t_val, x))``."""
        return ufl.grad(self.exact_ufl(mesh, t_val))


def compute_errors(
    u_num: fem.Function,
    exact_ufl: Any,
    degree_raise: int = 3,
) -> ErrorMetrics:
    """Compute exact quadrature-integrated L2 and H1 errors of ``u_num`` against ``exact_ufl``."""
    mesh = u_num.function_space.mesh
    el_deg = u_num.function_space.ufl_element().degree
    deg = int(el_deg() if callable(el_deg) else el_deg)
    qdeg = max(2, 2 * (deg + int(degree_raise)))

    dx = ufl.Measure("dx", domain=mesh, metadata={"quadrature_degree": qdeg})
    exact_expr = _as_domain_ufl(exact_ufl, mesh)

    diff = u_num - exact_expr
    grad_diff = ufl.grad(diff)

    l2_sq_local = fem.assemble_scalar(fem.form(ufl.inner(diff, diff) * dx))
    h1_semi_sq_local = fem.assemble_scalar(fem.form(ufl.inner(grad_diff, grad_diff) * dx))
    exact_sq_local = fem.assemble_scalar(fem.form(ufl.inner(exact_expr, exact_expr) * dx))

    l2_sq = max(0.0, float(mesh.comm.allreduce(l2_sq_local, op=MPI.SUM).real))
    h1_semi_sq = max(0.0, float(mesh.comm.allreduce(h1_semi_sq_local, op=MPI.SUM).real))
    exact_sq = max(0.0, float(mesh.comm.allreduce(exact_sq_local, op=MPI.SUM).real))

    l2_error = math.sqrt(l2_sq)
    h1_semi_error = math.sqrt(h1_semi_sq)
    h1_error = math.sqrt(l2_sq + h1_semi_sq)
    l2_norm_exact = math.sqrt(exact_sq)

    if l2_norm_exact > 0.0:
        l2_rel_error = l2_error / l2_norm_exact
    else:
        l2_rel_error = 0.0 if l2_error == 0.0 else float("inf")

    return ErrorMetrics(
        l2_error=l2_error,
        l2_rel_error=l2_rel_error,
        h1_semi_error=h1_semi_error,
        h1_error=h1_error,
        l2_norm_exact=l2_norm_exact,
    )


def compute_convergence_rates(
    hs: Sequence[float],
    errors: Sequence[float],
) -> np.ndarray:
    """Compute pairwise experimental orders of convergence ``log(e_i / e_{i+1}) / log(h_i / h_{i+1})``."""
    h_arr = np.asarray(hs, dtype=np.float64)
    e_arr = np.asarray(errors, dtype=np.float64)
    if h_arr.ndim != 1 or e_arr.ndim != 1 or h_arr.size != e_arr.size:
        raise ValueError("hs and errors must be 1D sequences of the same length.")
    if h_arr.size < 2:
        raise ValueError("At least two (h, error) pairs are required to compute convergence rates.")
    return np.log(e_arr[:-1] / e_arr[1:]) / np.log(h_arr[:-1] / h_arr[1:])
