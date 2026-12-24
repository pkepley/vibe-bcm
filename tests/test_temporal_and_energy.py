"""Pure temporal convergence order, discrete energy conservation, and edge-case tests."""

from __future__ import annotations

import math

import numpy as np
import pytest
import ufl

from wave_solver.config import SolverConfig, TimeStepperConfig
from wave_solver.meshing import create_uniform_mesh
from wave_solver.mms import (
    ManufacturedSolution,
    compute_convergence_rates,
    compute_errors,
)
from wave_solver.solver import WaveSolver
from wave_solver.sources import UFLSpatialExpression, WaveProblem


@pytest.mark.parametrize(
    "beta,mass_lumping",
    [
        (0.5, False),
        (0.5, True),
        (0.25, False),
        (0.0, True),
    ],
)
def test_pure_temporal_order(beta: float, mass_lumping: bool) -> None:
    """Verify pure O(dt^2) temporal convergence when spatial error is identically zero.

    Using u(t, x) = cos(3*t) + (1 + 0.2*t)*(0.5*x + 0.3*y) gives zero spatial error
    for both consistent and row-sum lumped CG1 mass (since u_tt = -9*cos(3*t) is
    spatially constant) while keeping non-zero time-dependent Neumann boundary fluxes.
    """
    mesh = create_uniform_mesh(2, 3)
    mms = ManufacturedSolution(
        u_fn=lambda t, x: ufl.cos(3.0 * t) + (1.0 + 0.2 * t) * (0.5 * x[0] + 0.3 * x[1]),
        c_fn=1.0,
    )
    problem = mms.build_problem(mesh)

    dts = [0.04, 0.02, 0.01]
    t_end = 0.4
    l2_errors: list[float] = []

    for dt in dts:
        n_steps = round(t_end / dt)
        time_cfg = TimeStepperConfig(dt=dt, t_end=t_end, beta=beta, gamma=0.5, n_steps=n_steps)
        solver_cfg = SolverConfig(degree=1, mass_lumping=mass_lumping, record_every=0)
        with WaveSolver(problem, time_cfg, solver_cfg) as solver:
            history = solver.solve()
            errors = compute_errors(solver.u, mms.exact_ufl(mesh, history.final_time))
        l2_errors.append(errors.l2_error)

    rates = compute_convergence_rates(dts, l2_errors)
    assert 1.90 <= rates[-1] <= 2.10, f"Expected temporal rate in [1.90, 2.10], got {rates}"


@pytest.mark.parametrize("beta", [0.5, 0.25, 0.0])
def test_pure_temporal_order_linear_spatial_exact_mass(beta: float) -> None:
    """Verify pure O(dt^2) order with spatially linear u_tt for consistent mass."""
    mesh = create_uniform_mesh(2, 3)
    mms = ManufacturedSolution(
        u_fn=lambda t, x: ufl.cos(3.0 * t) * (1.0 + 0.5 * x[0] + 0.3 * x[1]),
        c_fn=1.0,
    )
    problem = mms.build_problem(mesh)

    dts = [0.04, 0.02, 0.01]
    t_end = 0.4
    l2_errors: list[float] = []

    for dt in dts:
        n_steps = round(t_end / dt)
        time_cfg = TimeStepperConfig(dt=dt, t_end=t_end, beta=beta, gamma=0.5, n_steps=n_steps)
        solver_cfg = SolverConfig(degree=1, mass_lumping=False, record_every=0)
        with WaveSolver(problem, time_cfg, solver_cfg) as solver:
            history = solver.solve()
            errors = compute_errors(solver.u, mms.exact_ufl(mesh, history.final_time))
        l2_errors.append(errors.l2_error)

    rates = compute_convergence_rates(dts, l2_errors)
    assert 1.90 <= rates[-1] <= 2.10, f"Expected temporal rate in [1.90, 2.10], got {rates}"


def test_energy_conservation() -> None:
    """Verify exact/bounded discrete energy conservation for free waves (F=0, f=0)."""
    mesh = create_uniform_mesh(2, 10)
    c_expr = UFLSpatialExpression(
        lambda x: 1.0 + 0.3 * ufl.sin(math.pi * x[0]) * ufl.cos(math.pi * x[1])
    )
    def u0_fn(x):
        return np.cos(np.pi * x[0]) * np.cos(np.pi * x[1])
    problem = WaveProblem(mesh=mesh, c=c_expr, u0=u0_fn, v0=0.0, F=None, f=None)

    # 1. Average acceleration (beta=0.25, gamma=0.5): exact discrete energy conservation
    with WaveSolver(
        problem,
        TimeStepperConfig.average_acceleration(dt=0.01, t_end=0.5, n_steps=50),
        SolverConfig(degree=1, mass_lumping=False, compute_energy=True, record_every=1),
    ) as solver:
        hist_cn = solver.solve()

    assert hist_cn.energies is not None
    e_cn = hist_cn.energies
    assert np.all(e_cn > 0.0)
    rel_drift_cn = float(np.max(np.abs(e_cn - e_cn[0])) / e_cn[0])
    assert rel_drift_cn < 1e-10, f"Expected exact trapezoidal energy conservation, drift={rel_drift_cn}"

    # 2. Implicit Newmark beta=0.5 with lumped mass: bounded oscillatory energy
    with WaveSolver(
        problem,
        TimeStepperConfig.newmark_half(dt=0.005, t_end=0.5, n_steps=100),
        SolverConfig(degree=1, mass_lumping=True, compute_energy=True, record_every=1),
    ) as solver:
        hist_half = solver.solve()

    assert hist_half.energies is not None
    e_half = hist_half.energies
    assert np.all(e_half > 0.0)
    rel_drift_half = float(np.max(np.abs(e_half - e_half[0])) / e_half[0])
    assert rel_drift_half < 0.05, f"Newmark beta=0.5 energy drift too large: {rel_drift_half}"

    # 3. Explicit central difference beta=0.0 with lumped mass (safe dt << dt_crit)
    with WaveSolver(
        problem,
        TimeStepperConfig.central_difference(dt=0.005, t_end=0.5, n_steps=100),
        SolverConfig(degree=1, mass_lumping=True, compute_energy=True, record_every=1),
    ) as solver:
        hist_exp = solver.solve()

    assert hist_exp.energies is not None
    e_exp = hist_exp.energies
    assert np.all(e_exp > 0.0)
    rel_drift_exp = float(np.max(np.abs(e_exp - e_exp[0])) / e_exp[0])
    assert rel_drift_exp < 0.05, f"Explicit central-difference energy drift too large: {rel_drift_exp}"


def test_lumped_mass_cg2_raises() -> None:
    """Row-sum mass lumping on CG2 triangles must raise ValueError."""
    mesh = create_uniform_mesh(2, 4)
    problem = WaveProblem(mesh=mesh, c=1.0)
    time_cfg = TimeStepperConfig.newmark_half(dt=0.01, t_end=0.02, n_steps=2)
    solver_cfg = SolverConfig(degree=2, mass_lumping=True)

    with pytest.raises(ValueError):
        with WaveSolver(problem, time_cfg, solver_cfg) as solver:
            solver.assemble()


def test_cfl_warning_on_unstable_explicit() -> None:
    """Explicit beta=0 with dt >> dt_crit must emit a RuntimeWarning when check_cfl=True."""
    mesh = create_uniform_mesh(2, 6)
    problem = WaveProblem(mesh=mesh, c=1.0, u0=lambda x: np.cos(np.pi * x[0]))
    time_cfg = TimeStepperConfig.central_difference(dt=0.5, t_end=1.0, n_steps=2)
    solver_cfg = SolverConfig(degree=1, mass_lumping=True, check_cfl=True, record_every=0)

    with pytest.warns(RuntimeWarning):
        with WaveSolver(problem, time_cfg, solver_cfg) as solver:
            solver.solve()
