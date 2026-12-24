"""Adaptive variable-c meshing, CFL uniformity, and critical timestep tests."""

from __future__ import annotations

import math

from dolfinx import fem
import numpy as np
import scipy.linalg
import ufl

from wave_solver.config import SolverConfig, TimeStepperConfig
from wave_solver.meshing import (
    compute_cell_midpoints,
    compute_cell_sizes,
    compute_cfl_diagnostics,
    create_adapted_mesh_1d,
    create_adapted_rectangle_2d,
    create_uniform_mesh,
)
from wave_solver.mms import ManufacturedSolution, compute_errors
from wave_solver.solver import WaveSolver
from wave_solver.sources import UFLSpatialExpression, WaveProblem


def test_adapted_mesh_1d_cfl_uniformity() -> None:
    """1D equidistributed mesh achieves near-uniform local CFL under 4x wave-speed contrast."""
    def c_func(x):
        return 0.5 + 1.5 * x[0]

    mesh_unif = create_uniform_mesh(1, 40)
    mesh_adap = create_adapted_mesh_1d(0.0, 1.0, c_func, h_scale=0.025)

    diag_unif = compute_cfl_diagnostics(mesh_unif, c_func, dt=0.005)
    diag_adap = compute_cfl_diagnostics(mesh_adap, c_func, dt=0.005)

    assert diag_unif.uniformity_ratio > 3.0
    assert diag_adap.uniformity_ratio < 1.35
    assert diag_adap.uniformity_ratio < 0.45 * diag_unif.uniformity_ratio


def test_adapted_mesh_2d_cfl_uniformity() -> None:
    """2D Gmsh adaptive mesh refines slow lens region and lowers CFL uniformity ratio."""
    # 3.5x contrast Gaussian low-speed inclusion: c=0.5 at (0.5, 0.5), c~1.75 at corners
    def c_func(x):
        return 1.75 - 1.25 * np.exp(
            -((x[0] - 0.5) ** 2 + (x[1] - 0.5) ** 2) / (2.0 * 0.16**2)
        )

    mesh_unif = create_uniform_mesh(2, 20)
    bundle_adap = create_adapted_rectangle_2d(
        x0=0.0,
        y0=0.0,
        lx=1.0,
        ly=1.0,
        c_func=c_func,
        h_scale=0.06,
        h_min=0.01,
        h_max=0.25,
    )

    diag_unif = compute_cfl_diagnostics(mesh_unif, c_func, dt=0.005)
    diag_adap = compute_cfl_diagnostics(bundle_adap.mesh, c_func, dt=0.005)

    assert diag_adap.uniformity_ratio < 0.65 * diag_unif.uniformity_ratio

    midpoints = compute_cell_midpoints(bundle_adap.mesh)
    cell_sizes = compute_cell_sizes(bundle_adap.mesh)
    r2 = (midpoints[0] - 0.5) ** 2 + (midpoints[1] - 0.5) ** 2
    h_center = float(np.mean(cell_sizes[r2 < 0.02]))
    h_corners = float(np.mean(cell_sizes[r2 > 0.25]))
    assert h_center < 0.65 * h_corners


def test_estimate_critical_dt_vs_exact_eigenvalue() -> None:
    """Verify solver.dt_crit matches 2/sqrt(lambda_max(M_L^{-1} K)) and separates stable/unstable dt."""
    mesh = create_uniform_mesh(2, 5)
    c_expr = UFLSpatialExpression(lambda x: 1.0 + 0.4 * x[0])
    def u0_fn(x):
        return (
            np.sin(5.0 * np.pi * x[0]) * np.sin(5.0 * np.pi * x[1])
            + 0.5 * np.cos(4.0 * np.pi * x[0]) * np.cos(3.0 * np.pi * x[1])
        )
    problem = WaveProblem(mesh=mesh, c=c_expr, u0=u0_fn, v0=0.0)

    # Assemble via WaveSolver and compare power-iteration dt_crit against exact dense eigvalsh
    with WaveSolver(
        problem,
        TimeStepperConfig.central_difference(dt=0.01, t_end=0.02, n_steps=2),
        SolverConfig(degree=1, mass_lumping=True, check_cfl=True, cfl_power_iters=80),
    ) as solver:
        solver.assemble()
        dt_crit_est = solver.dt_crit
        V = solver.V

        u_tr = ufl.TrialFunction(V)
        v_te = ufl.TestFunction(V)
        x = ufl.SpatialCoordinate(mesh)
        c_ufl = 1.0 + 0.4 * x[0]

        K_dense = fem.assemble_matrix(
            fem.form((c_ufl**2) * ufl.dot(ufl.grad(u_tr), ufl.grad(v_te)) * ufl.dx)
        ).to_dense()
        m_lumped = fem.assemble_vector(fem.form(v_te * ufl.dx)).array
        M_lumped_dense = np.diag(m_lumped)

    assert dt_crit_est is not None
    lam_max = float(np.max(scipy.linalg.eigvalsh(K_dense, M_lumped_dense)))
    dt_crit_exact = 2.0 / math.sqrt(lam_max)

    rel_err = abs(dt_crit_est - dt_crit_exact) / dt_crit_exact
    assert rel_err < 0.03, (
        f"Estimated dt_crit={dt_crit_est:.6f} differs from exact {dt_crit_exact:.6f} by {rel_err:.2%}"
    )

    # Stable explicit run at 0.85 * dt_crit over 40 steps
    dt_stable = 0.85 * dt_crit_exact
    with WaveSolver(
        problem,
        TimeStepperConfig.central_difference(dt=dt_stable, t_end=40 * dt_stable, n_steps=40),
        SolverConfig(degree=1, mass_lumping=True, check_cfl=False, record_every=40),
    ) as solver:
        hist_stable = solver.solve()

    u0_norm = float(np.max(np.abs(hist_stable.u_snapshots[0])))
    u_stable_norm = float(np.max(np.abs(hist_stable.final_u)))
    assert np.all(np.isfinite(hist_stable.final_u))
    assert u_stable_norm < 10.0 * u0_norm

    # Unstable explicit run at 1.25 * dt_crit over 40 steps should blow up
    dt_unstable = 1.25 * dt_crit_exact
    with WaveSolver(
        problem,
        TimeStepperConfig.central_difference(dt=dt_unstable, t_end=40 * dt_unstable, n_steps=40),
        SolverConfig(degree=1, mass_lumping=True, check_cfl=False, record_every=40),
    ) as solver:
        hist_unstable = solver.solve()

    u_unstable = hist_unstable.final_u
    blew_up = (not np.all(np.isfinite(u_unstable))) or (
        float(np.max(np.abs(u_unstable))) > 100.0 * u0_norm
    )
    assert blew_up, "Expected explicit scheme to blow up at 1.25 * dt_crit over 40 steps"


def test_mms_on_adapted_mesh_2d() -> None:
    """Verify MMS accuracy on a variable-c adapted 2D Gmsh rectangle."""
    def c_callable(x):
        return 1.0 + 0.35 * np.sin(np.pi * x[0]) * np.cos(np.pi * x[1])
    bundle = create_adapted_rectangle_2d(
        x0=0.0,
        y0=0.0,
        lx=1.0,
        ly=1.0,
        c_func=c_callable,
        h_scale=0.08,
        h_min=0.01,
        h_max=0.25,
    )

    mms = ManufacturedSolution(
        u_fn=lambda t, x: (
            ufl.cos(2.0 * t + 0.1)
            * ufl.sin(2.0 * x[0] + 0.4)
            * ufl.cos(1.5 * x[1] - 0.3)
        ),
        c_fn=lambda x: 1.0 + 0.35 * ufl.sin(math.pi * x[0]) * ufl.cos(math.pi * x[1]),
    )
    problem = mms.build_problem(bundle.mesh)
    time_cfg = TimeStepperConfig.newmark_half(dt=0.02, t_end=0.3, n_steps=15)
    solver_cfg = SolverConfig(degree=1, mass_lumping=True, record_every=0)

    with WaveSolver(problem, time_cfg, solver_cfg) as solver:
        history = solver.solve()
        errors = compute_errors(solver.u, mms.exact_ufl(bundle.mesh, history.final_time))

    assert errors.l2_rel_error < 0.02
