"""Dimension-agnostic 1D and 3D tetrahedral MMS and adaptive meshing tests."""

from __future__ import annotations

import math

import numpy as np
import pytest
import ufl

from wave_solver.config import SolverConfig, TimeStepperConfig
from wave_solver.meshing import (
    compute_cell_sizes,
    create_adapted_box_3d,
    create_uniform_mesh,
)
from wave_solver.mms import (
    ManufacturedSolution,
    compute_convergence_rates,
    compute_errors,
)
from wave_solver.solver import WaveSolver


@pytest.mark.parametrize("mass_lumping", [False, True])
def test_mms_1d_variable_c(mass_lumping: bool) -> None:
    """Verify O(h^2) L2 convergence in 1D with variable c(x) and inhomogeneous Neumann BCs."""
    mms = ManufacturedSolution(
        u_fn=lambda t, x: ufl.cos(2.0 * t + 0.25) * ufl.sin(2.5 * x[0] + 0.4),
        c_fn=lambda x: 1.0 + 0.5 * ufl.sin(math.pi * x[0]),
    )

    ns = [16, 32, 64]
    hs = [1.0 / n for n in ns]
    t_end = 0.4
    l2_errors: list[float] = []
    h1_errors: list[float] = []

    for n in ns:
        mesh = create_uniform_mesh(1, n)
        problem = mms.build_problem(mesh)
        dt = t_end / n
        time_cfg = TimeStepperConfig.newmark_half(dt=dt, t_end=t_end, n_steps=n)
        solver_cfg = SolverConfig(degree=1, mass_lumping=mass_lumping, record_every=0)

        with WaveSolver(problem, time_cfg, solver_cfg) as solver:
            history = solver.solve()
            errors = compute_errors(solver.u, mms.exact_ufl(mesh, history.final_time))

        l2_errors.append(errors.l2_error)
        h1_errors.append(errors.h1_semi_error)

    l2_rates = compute_convergence_rates(hs, l2_errors)
    h1_rates = compute_convergence_rates(hs, h1_errors)

    assert l2_rates[-1] >= 1.85, f"Expected 1D L2 rate >= 1.85, got {l2_rates}"
    assert h1_rates[-1] >= 0.90, f"Expected 1D H1 rate >= 0.90, got {h1_rates}"


@pytest.mark.parametrize(
    "beta,mass_lumping",
    [
        (0.5, False),
        (0.5, True),
        (0.0, True),
    ],
)
def test_mms_3d_tetrahedral_variable_c(beta: float, mass_lumping: bool) -> None:
    """Verify 3D tetrahedral MMS accuracy and convergence with variable c(x) and Neumann BCs."""
    mms = ManufacturedSolution(
        u_fn=lambda t, x: (
            ufl.cos(1.5 * t + 0.2)
            * ufl.sin(1.8 * x[0] + 0.3)
            * ufl.cos(1.4 * x[1] - 0.2)
            * ufl.sin(1.6 * x[2] + 0.5)
        ),
        c_fn=lambda x: 1.0 + 0.3 * x[0] * x[1] + 0.2 * x[2],
    )

    ns = [4, 8]
    t_end = 0.2
    l2_errors: list[float] = []
    l2_rel_errors: list[float] = []

    for n in ns:
        mesh = create_uniform_mesh(3, n)
        problem = mms.build_problem(mesh)
        n_steps = 2 * n if beta == 0.0 else n
        dt = t_end / n_steps
        time_cfg = TimeStepperConfig(dt=dt, t_end=t_end, beta=beta, gamma=0.5, n_steps=n_steps)
        solver_cfg = SolverConfig(degree=1, mass_lumping=mass_lumping, record_every=0)

        with WaveSolver(problem, time_cfg, solver_cfg) as solver:
            history = solver.solve()
            errors = compute_errors(solver.u, mms.exact_ufl(mesh, history.final_time))

        l2_errors.append(errors.l2_error)
        l2_rel_errors.append(errors.l2_rel_error)

    reduction = l2_errors[0] / l2_errors[1]
    assert reduction >= 3.2, f"Expected >= 3.2x 3D L2 reduction from n=4 to n=8, got {reduction:.2f}"
    assert l2_rel_errors[1] < 0.05, f"Expected 3D L2 rel error < 0.05 on n=8, got {l2_rel_errors[1]}"


def test_create_adapted_box_3d() -> None:
    """Verify create_adapted_box_3d builds a valid 3D tetrahedral mesh with positive cell sizes."""
    bundle = create_adapted_box_3d(
        origin=(0.0, 0.0, 0.0),
        lengths=(1.0, 1.0, 1.0),
        c_func=lambda x: 1.0 + 0.5 * x[0],
        h_scale=0.25,
        h_min=0.05,
        h_max=0.5,
    )
    mesh = bundle.mesh
    assert mesh.topology.dim == 3
    assert mesh.geometry.dim == 3
    assert mesh.topology.index_map(3).size_local > 0

    cell_sizes = compute_cell_sizes(mesh)
    assert len(cell_sizes) == mesh.topology.index_map(3).size_local
    assert np.all(cell_sizes > 0.0)
    assert bundle.facet_tags is not None
    assert set(np.unique(bundle.facet_tags.values)).issubset({1, 2, 3, 4, 5, 6})
    assert len(np.unique(bundle.facet_tags.values)) == 6
