"""2D Method of Manufactured Solutions (MMS) verification tests."""

from __future__ import annotations

import math

import numpy as np
import pytest
import ufl

from wave_solver.config import SolverConfig, TimeStepperConfig
from wave_solver.meshing import (
    create_adapted_disk_2d,
    create_adapted_rectangle_2d,
    create_uniform_mesh,
)
from wave_solver.mms import (
    ManufacturedSolution,
    compute_convergence_rates,
    compute_errors,
)
from wave_solver.solver import WaveSolver
from wave_solver.sources import WaveProblem


ALL_SCHEME_COMBINATIONS = [
    (0.5, False),
    (0.5, True),
    (0.25, False),
    (0.25, True),
    (0.0, False),
    (0.0, True),
]


@pytest.mark.parametrize("beta,mass_lumping", ALL_SCHEME_COMBINATIONS)
def test_polynomial_exactness_2d(beta: float, mass_lumping: bool) -> None:
    """Quadratic-in-t, linear-in-x polynomial exactness across all 6 schemes.

    Using u(t, x) = (1 + 0.5*t + 0.25*t^2) + (1 + 0.5*t) * (2*x - 3*y) gives
    spatially varying u0, v0, non-zero time-dependent inhomogeneous Neumann BCs
    on all 4 edges, and spatially constant acceleration u_tt = 0.5 so both
    consistent and row-sum lumped mass reproduce u to machine precision.
    """
    mesh = create_uniform_mesh(2, 6)
    mms = ManufacturedSolution(
        u_fn=lambda t, x: (
            (1.0 + 0.5 * t + 0.25 * t**2)
            + (1.0 + 0.5 * t) * (2.0 * x[0] - 3.0 * x[1])
        ),
        c_fn=1.5,
    )
    problem = mms.build_problem(mesh)
    time_cfg = TimeStepperConfig(dt=0.01, t_end=0.2, beta=beta, gamma=0.5)
    solver_cfg = SolverConfig(degree=1, mass_lumping=mass_lumping, record_every=0)

    with WaveSolver(problem, time_cfg, solver_cfg) as solver:
        history = solver.solve()
        errors = compute_errors(solver.u, mms.exact_ufl(mesh, history.final_time))

    assert errors.l2_error < 1e-11
    assert errors.h1_semi_error < 1e-10


@pytest.mark.parametrize("beta", [0.5, 0.25, 0.0])
def test_polynomial_exactness_2d_exact_mass_linear_accel(beta: float) -> None:
    """Consistent mass is also machine-exact for spatially linear acceleration."""
    mesh = create_uniform_mesh(2, 6)
    mms = ManufacturedSolution(
        u_fn=lambda t, x: (1.0 + 0.5 * t + 0.25 * t**2) * (1.0 + 2.0 * x[0] - 3.0 * x[1]),
        c_fn=1.5,
    )
    problem = mms.build_problem(mesh)
    time_cfg = TimeStepperConfig(dt=0.01, t_end=0.2, beta=beta, gamma=0.5)
    solver_cfg = SolverConfig(degree=1, mass_lumping=False, record_every=0)

    with WaveSolver(problem, time_cfg, solver_cfg) as solver:
        history = solver.solve()
        errors = compute_errors(solver.u, mms.exact_ufl(mesh, history.final_time))

    assert errors.l2_error < 1e-11
    assert errors.h1_semi_error < 1e-10


@pytest.mark.parametrize("beta,mass_lumping", ALL_SCHEME_COMBINATIONS)
def test_variable_c_convergence_2d(beta: float, mass_lumping: bool) -> None:
    """Verify O(h^2) L2 and O(h) H1 convergence for variable c(x) and Neumann BCs."""
    mms = ManufacturedSolution(
        u_fn=lambda t, x: (
            ufl.cos(2.0 * t + 0.3)
            * ufl.sin(2.0 * x[0] + 0.5)
            * ufl.cos(1.5 * x[1] - 0.2)
        ),
        c_fn=lambda x: 1.0 + 0.4 * ufl.sin(math.pi * x[0]) * ufl.cos(math.pi * x[1]),
    )

    ns = [8, 16, 32]
    hs = [1.0 / n for n in ns]
    t_end = 0.4
    l2_errors: list[float] = []
    h1_errors: list[float] = []

    for n in ns:
        mesh = create_uniform_mesh(2, n)
        problem = mms.build_problem(mesh)
        n_steps = 3 * n if beta == 0.0 else n
        dt = t_end / n_steps
        time_cfg = TimeStepperConfig(dt=dt, t_end=t_end, beta=beta, gamma=0.5, n_steps=n_steps)
        solver_cfg = SolverConfig(degree=1, mass_lumping=mass_lumping, record_every=0)

        with WaveSolver(problem, time_cfg, solver_cfg) as solver:
            history = solver.solve()
            errors = compute_errors(solver.u, mms.exact_ufl(mesh, history.final_time))

        l2_errors.append(errors.l2_error)
        h1_errors.append(errors.h1_semi_error)

    l2_rates = compute_convergence_rates(hs, l2_errors)
    h1_rates = compute_convergence_rates(hs, h1_errors)

    assert l2_rates[-1] >= 1.85, f"Expected L2 rate >= 1.85, got {l2_rates}"
    assert h1_rates[-1] >= 0.90, f"Expected H1 rate >= 0.90, got {h1_rates}"


def test_callable_sources_and_tagged_boundary_2d() -> None:
    """Verify Python callable c/u0/v0/F and tagged boundary dict f on a Gmsh rectangle."""
    bundle = create_adapted_rectangle_2d(
        x0=0.0, y0=0.0, lx=1.0, ly=1.0, c_func=1.0, h_scale=0.10, h_min=0.02, h_max=0.2
    )
    assert bundle.facet_tags is not None

    def c_fn(x: np.ndarray) -> np.ndarray:
        return 1.0 + 0.3 * x[0]

    def spatial(x: np.ndarray) -> np.ndarray:
        return 1.0 + 0.5 * x[0] - 0.3 * x[1] + 0.4 * x[0] ** 2 - 0.2 * x[1] ** 2

    def spatial_x(x: np.ndarray) -> np.ndarray:
        return 0.5 + 0.8 * x[0]

    def spatial_y(x: np.ndarray) -> np.ndarray:
        return -0.3 - 0.4 * x[1]

    def g(t: float) -> float:
        return math.cos(2.0 * t + 0.2)

    def g_t(t: float) -> float:
        return -2.0 * math.sin(2.0 * t + 0.2)

    def g_tt(t: float) -> float:
        return -4.0 * math.cos(2.0 * t + 0.2)

    def u0(x: np.ndarray) -> np.ndarray:
        return g(0.0) * spatial(x)

    def v0(x: np.ndarray) -> np.ndarray:
        return g_t(0.0) * spatial(x)

    def F_src(t: float, x: np.ndarray) -> np.ndarray:
        c = c_fn(x)
        # div(c^2 grad S) = d(c^2)/dx * S_x + c^2 * (S_xx + S_yy), S_xx + S_yy = 0.4
        div_term = 0.6 * c * spatial_x(x) + (c**2) * 0.4
        return g_tt(t) * spatial(x) - g(t) * div_term

    # Gmsh rectangle tags: 1=bottom (n=(0,-1)), 2=right (n=(1,0)), 3=top (n=(0,1)), 4=left (n=(-1,0))
    f_tagged = {
        1: lambda t, x: -(c_fn(x) ** 2) * g(t) * spatial_y(x),
        2: lambda t, x: (c_fn(x) ** 2) * g(t) * spatial_x(x),
        3: lambda t, x: (c_fn(x) ** 2) * g(t) * spatial_y(x),
        4: lambda t, x: -(c_fn(x) ** 2) * g(t) * spatial_x(x),
    }

    problem = WaveProblem(
        mesh=bundle.mesh,
        c=c_fn,
        u0=u0,
        v0=v0,
        F=F_src,
        f=f_tagged,
        facet_tags=bundle.facet_tags,
    )
    time_cfg = TimeStepperConfig.newmark_half(dt=0.02, t_end=0.3, n_steps=15)
    solver_cfg = SolverConfig(degree=1, mass_lumping=False, record_every=0, source_space_degree=2)

    with WaveSolver(problem, time_cfg, solver_cfg) as solver:
        history = solver.solve()
        x = ufl.SpatialCoordinate(bundle.mesh)
        t_final = history.final_time
        u_exact = math.cos(2.0 * t_final + 0.2) * (
            1.0 + 0.5 * x[0] - 0.3 * x[1] + 0.4 * x[0] ** 2 - 0.2 * x[1] ** 2
        )
        errors = compute_errors(solver.u, u_exact)

    assert errors.l2_rel_error < 0.015


def test_curved_disk_mms_2d() -> None:
    """Verify MMS accuracy and ~4x L2 error reduction on a curved 2D Gmsh disk."""
    def c_callable(x):
        return 1.0 + 0.25 * x[0] - 0.15 * x[1]
    mms = ManufacturedSolution(
        u_fn=lambda t, x: (
            ufl.cos(1.5 * t + 0.2)
            * ufl.sin(1.2 * x[0] + 0.3)
            * ufl.cos(1.1 * x[1] - 0.1)
        ),
        c_fn=lambda x: 1.0 + 0.25 * x[0] - 0.15 * x[1],
    )

    h_scales = [0.16, 0.08]
    dts = [0.04, 0.02]
    t_end = 0.24
    l2_errors: list[float] = []
    l2_rel_errors: list[float] = []

    for h_scale, dt in zip(h_scales, dts, strict=True):
        bundle = create_adapted_disk_2d(
            center=(0.0, 0.0),
            radius=1.0,
            c_func=c_callable,
            h_scale=h_scale,
            h_min=0.01,
            h_max=0.4,
        )
        problem = mms.build_problem(bundle.mesh)
        n_steps = round(t_end / dt)
        time_cfg = TimeStepperConfig.newmark_half(dt=dt, t_end=t_end, n_steps=n_steps)
        solver_cfg = SolverConfig(degree=1, mass_lumping=False, record_every=0)

        with WaveSolver(problem, time_cfg, solver_cfg) as solver:
            history = solver.solve()
            errors = compute_errors(solver.u, mms.exact_ufl(bundle.mesh, history.final_time))

        l2_errors.append(errors.l2_error)
        l2_rel_errors.append(errors.l2_rel_error)

    assert l2_errors[0] / l2_errors[1] >= 3.0, (
        f"Expected ~4x L2 error reduction on disk, got {l2_errors}"
    )
    assert l2_rel_errors[1] < 0.02
