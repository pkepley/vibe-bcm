"""Higher-order finite element (CG P2/P3), isoparametric mesh, and 4th/6th-order time-stepping tests."""

from __future__ import annotations

import math
from pathlib import Path

from dolfinx import fem
import matplotlib
import numpy as np
import pytest
import scipy.linalg
import ufl

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from wave_solver.config import SolverConfig, TimeStepperConfig
from wave_solver.meshing import (
    compute_cell_sizes,
    compute_cfl_diagnostics,
    create_adapted_ball_3d,
    create_adapted_disk_2d,
    create_uniform_mesh,
)
from wave_solver.mms import (
    ManufacturedSolution,
    compute_convergence_rates,
    compute_errors,
)
from wave_solver.solver import WaveSolver
from wave_solver.sources import (
    UFLSpatialExpression,
    WaveProblem,
    resolve_lagrange_variant,
)
from wave_solver.visualization import (
    animate_2d,
    plot_adaptive_mesh_diagnostics,
    plot_snapshot_1d,
    plot_snapshot_2d,
    plot_snapshots_grid_2d,
    plot_spacetime_1d,
)


def _make_time_config(method: str, dt: float, t_end: float, n_steps: int) -> TimeStepperConfig:
    factories = {
        "yoshida4": TimeStepperConfig.yoshida4,
        "suzuki4": TimeStepperConfig.suzuki4,
        "yoshida6": TimeStepperConfig.yoshida6,
        "rk4": TimeStepperConfig.rk4,
    }
    return factories[method](dt=dt, t_end=t_end, n_steps=n_steps)


@pytest.mark.parametrize(
    "method,expected_order,dts",
    [
        ("yoshida4", 4, [0.1, 0.05, 0.025]),
        ("suzuki4", 4, [0.1, 0.05, 0.025]),
        ("rk4", 4, [0.02, 0.01, 0.005]),
        ("yoshida6", 6, [0.05, 0.025, 0.0125]),
    ],
)
def test_high_order_temporal_convergence(
    method: str, expected_order: int, dts: list[float]
) -> None:
    """Verify pure O(dt^4) and O(dt^6) temporal convergence with time-dependent forcing & BCs.

    Using a spatially quadratic exact solution in CG P2 makes spatial error identically zero,
    isolating pure temporal error for non-autonomous F(t, x) and Neumann flux f(t, x).
    """
    mesh = create_uniform_mesh(2, 3)
    mms = ManufacturedSolution(
        u_fn=lambda t, x: (
            ufl.cos(3.0 * t + 0.2) * (1.0 + 0.5 * x[0] - 0.3 * x[1] + 0.4 * x[0] ** 2 + 0.25 * x[0] * x[1])
        ),
        c_fn=lambda x: 1.0 + 0.2 * x[0],
    )
    problem = mms.build_problem(mesh)

    t_end = 0.4
    l2_errors: list[float] = []
    for dt in dts:
        n_steps = round(t_end / dt)
        time_cfg = _make_time_config(method, dt=dt, t_end=t_end, n_steps=n_steps)
        assert time_cfg.order == expected_order
        solver_cfg = SolverConfig(degree=2, mass_lumping=False, record_every=0)
        with WaveSolver(problem, time_cfg, solver_cfg) as solver:
            history = solver.solve()
            assert history.metadata["method"] == method
            assert history.metadata["order"] == expected_order
            errors = compute_errors(solver.u, mms.exact_ufl(mesh, history.final_time))
        l2_errors.append(errors.l2_error)

    rates = compute_convergence_rates(dts, l2_errors)
    assert rates[-1] >= expected_order - 0.20, (
        f"Expected temporal order ~{expected_order} for {method}, got rates={rates}, errors={l2_errors}"
    )


def test_suzuki4_substeps_stay_within_time_interval() -> None:
    """Verify suzuki4 evaluates callable sources strictly inside [0, t_end]."""
    mesh = create_uniform_mesh(1, 8)
    t_end = 0.3
    eval_times: list[float] = []

    def F_src(t: float, x: np.ndarray) -> np.ndarray:
        eval_times.append(float(t))
        assert -1e-14 <= t <= t_end + 1e-14, f"Suzuki4 evaluated source outside [0, {t_end}]: t={t}"
        return np.sin(2.0 * math.pi * t) * np.cos(math.pi * x[0])

    problem = WaveProblem(mesh=mesh, c=1.0, u0=0.0, v0=0.0, F=F_src)
    time_cfg = TimeStepperConfig.suzuki4(dt=0.05, t_end=t_end, n_steps=6)
    solver_cfg = SolverConfig(degree=2, mass_lumping=False, record_every=0)
    with WaveSolver(problem, time_cfg, solver_cfg) as solver:
        solver.solve()

    assert len(eval_times) > 0
    assert min(eval_times) >= -1e-14
    assert max(eval_times) <= t_end + 1e-14


@pytest.mark.parametrize("method", ["yoshida4", "suzuki4", "yoshida6"])
def test_composition_exact_energy_conservation_p2(method: str) -> None:
    """Symmetric CN compositions conserve discrete energy to machine precision for P2 free waves."""
    mesh = create_uniform_mesh(2, 6)
    c_expr = UFLSpatialExpression(
        lambda x: 1.0 + 0.3 * ufl.sin(math.pi * x[0]) * ufl.cos(math.pi * x[1])
    )
    def u0_fn(x):
        return np.cos(np.pi * x[0]) * np.cos(np.pi * x[1])
    problem = WaveProblem(mesh=mesh, c=c_expr, u0=u0_fn, v0=0.0, F=None, f=None)

    time_cfg = _make_time_config(method, dt=0.025, t_end=0.5, n_steps=20)
    solver_cfg = SolverConfig(
        degree=2,
        mass_lumping=False,
        compute_energy=True,
        record_every=1,
    )
    with WaveSolver(problem, time_cfg, solver_cfg) as solver:
        history = solver.solve()

    assert history.energies is not None
    e = history.energies
    assert np.all(e > 0.0)
    rel_drift = float(np.max(np.abs(e - e[0])) / e[0])
    assert rel_drift < 1e-11, f"{method} relative energy drift too large: {rel_drift}"


@pytest.mark.parametrize("degree,expected_variant", [(2, "equispaced"), (3, "gll_warped")])
def test_polynomial_exactness_high_order_2d(degree: int, expected_variant: str) -> None:
    """Verify machine-precision polynomial exactness for P2 and P3 (gll_warped) elements."""
    mesh = create_uniform_mesh(2, 4)
    if degree == 2:
        def u_spatial(x):
            return 1.0 + 0.7 * x[0] - 0.4 * x[1] + 0.8 * x[0] ** 2 - 0.5 * x[0] * x[1] + 0.3 * x[1] ** 2
    else:
        def u_spatial(x):
            return (
                    1.0
                    + 0.5 * x[0]
                    - 0.3 * x[1]
                    + 0.4 * x[0] ** 2
                    - 0.6 * x[0] ** 3
                    + 0.35 * x[0] * x[1] ** 2
                    + 0.2 * x[1] ** 3
                )

    mms = ManufacturedSolution(
        u_fn=lambda t, x: (1.0 + 0.4 * t + 0.3 * t**2) * u_spatial(x),
        c_fn=1.2,
    )
    problem = mms.build_problem(mesh)
    time_cfg = TimeStepperConfig.suzuki4(dt=0.05, t_end=0.2, n_steps=4)
    solver_cfg = SolverConfig(degree=degree, mass_lumping=False, record_every=0)

    assert resolve_lagrange_variant(degree, "auto") == expected_variant

    with WaveSolver(problem, time_cfg, solver_cfg) as solver:
        history = solver.solve()
        assert history.metadata["lagrange_variant"] == expected_variant
        errors = compute_errors(solver.u, mms.exact_ufl(mesh, history.final_time))

    assert errors.l2_error < 1e-11
    assert errors.h1_semi_error < 1e-10


@pytest.mark.parametrize("degree", [2, 3])
def test_mms_1d_high_order_convergence(degree: int) -> None:
    """Verify O(h^(p+1)) L2 and O(h^p) H1 convergence in 1D for P2 and P3 with variable c(x)."""
    mms = ManufacturedSolution(
        u_fn=lambda t, x: ufl.cos(2.0 * t + 0.25) * ufl.sin(2.5 * x[0] + 0.4),
        c_fn=lambda x: 1.0 + 0.4 * ufl.sin(math.pi * x[0]),
    )

    ns = [8, 16, 32] if degree == 2 else [6, 12, 24]
    hs = [1.0 / n for n in ns]
    t_end = 0.3
    l2_errors: list[float] = []
    h1_errors: list[float] = []

    for n in ns:
        mesh = create_uniform_mesh(1, n)
        problem = mms.build_problem(mesh)
        n_steps = max(6, n // 2)
        dt = t_end / n_steps
        time_cfg = (
            TimeStepperConfig.suzuki4(dt=dt, t_end=t_end, n_steps=n_steps)
            if degree == 2
            else TimeStepperConfig.yoshida6(dt=dt, t_end=t_end, n_steps=n_steps)
        )
        solver_cfg = SolverConfig(
            degree=degree,
            mass_lumping=False,
            quadrature_degree=2 * degree + 3,
            record_every=0,
        )
        with WaveSolver(problem, time_cfg, solver_cfg) as solver:
            history = solver.solve()
            errors = compute_errors(solver.u, mms.exact_ufl(mesh, history.final_time))
        l2_errors.append(errors.l2_error)
        h1_errors.append(errors.h1_semi_error)

    l2_rates = compute_convergence_rates(hs, l2_errors)
    h1_rates = compute_convergence_rates(hs, h1_errors)

    assert l2_rates[-1] >= degree + 0.80, f"Expected 1D P{degree} L2 rate >= {degree + 0.80}, got {l2_rates}"
    assert h1_rates[-1] >= degree - 0.15, f"Expected 1D P{degree} H1 rate >= {degree - 0.15}, got {h1_rates}"


@pytest.mark.parametrize("degree", [2, 3])
def test_mms_2d_high_order_convergence(degree: int) -> None:
    """Verify O(h^(p+1)) L2 and O(h^p) H1 convergence in 2D for P2 and P3 with variable c(x)."""
    mms = ManufacturedSolution(
        u_fn=lambda t, x: (
            ufl.cos(2.0 * t + 0.3)
            * ufl.sin(2.0 * x[0] + 0.5)
            * ufl.cos(1.5 * x[1] - 0.2)
        ),
        c_fn=lambda x: 1.0 + 0.35 * ufl.sin(math.pi * x[0]) * ufl.cos(math.pi * x[1]),
    )

    ns = [4, 8, 16] if degree == 2 else [4, 8, 12]
    hs = [1.0 / n for n in ns]
    t_end = 0.25
    l2_errors: list[float] = []
    h1_errors: list[float] = []

    for n in ns:
        mesh = create_uniform_mesh(2, n)
        problem = mms.build_problem(mesh)
        n_steps = max(5, n)
        dt = t_end / n_steps
        time_cfg = (
            TimeStepperConfig.suzuki4(dt=dt, t_end=t_end, n_steps=n_steps)
            if degree == 2
            else TimeStepperConfig.yoshida6(dt=dt, t_end=t_end, n_steps=n_steps)
        )
        solver_cfg = SolverConfig(
            degree=degree,
            mass_lumping=False,
            quadrature_degree=2 * degree + 3,
            record_every=0,
        )
        with WaveSolver(problem, time_cfg, solver_cfg) as solver:
            history = solver.solve()
            errors = compute_errors(solver.u, mms.exact_ufl(mesh, history.final_time))
        l2_errors.append(errors.l2_error)
        h1_errors.append(errors.h1_semi_error)

    l2_rates = compute_convergence_rates(hs, l2_errors)
    h1_rates = compute_convergence_rates(hs, h1_errors)

    assert l2_rates[-1] >= degree + 0.75, f"Expected 2D P{degree} L2 rate >= {degree + 0.75}, got {l2_rates}"
    assert h1_rates[-1] >= degree - 0.20, f"Expected 2D P{degree} H1 rate >= {degree - 0.20}, got {h1_rates}"


@pytest.mark.parametrize("linear_solver", ["direct", "cg"])
def test_mms_3d_tetrahedral_p2_convergence(linear_solver: str) -> None:
    """Verify 3D tetrahedral P2 MMS achieves ~8x L2 error reduction on mesh halving."""
    mms = ManufacturedSolution(
        u_fn=lambda t, x: (
            ufl.cos(1.4 * t + 0.2)
            * ufl.sin(1.6 * x[0] + 0.3)
            * ufl.cos(1.3 * x[1] - 0.2)
            * ufl.sin(1.5 * x[2] + 0.4)
        ),
        c_fn=lambda x: 1.0 + 0.25 * x[0] * x[1] + 0.15 * x[2],
    )

    ns = [2, 4]
    t_end = 0.2
    l2_errors: list[float] = []
    l2_rel_errors: list[float] = []

    for n in ns:
        mesh = create_uniform_mesh(3, n)
        problem = mms.build_problem(mesh)
        n_steps = 4
        dt = t_end / n_steps
        time_cfg = TimeStepperConfig.suzuki4(dt=dt, t_end=t_end, n_steps=n_steps)
        solver_cfg = SolverConfig(
            degree=2,
            mass_lumping=False,
            linear_solver=linear_solver,
            record_every=0,
        )
        with WaveSolver(problem, time_cfg, solver_cfg) as solver:
            history = solver.solve()
            errors = compute_errors(solver.u, mms.exact_ufl(mesh, history.final_time))
        l2_errors.append(errors.l2_error)
        l2_rel_errors.append(errors.l2_rel_error)

    reduction = l2_errors[0] / l2_errors[1]
    assert reduction >= 6.5, (
        f"Expected >= 6.5x 3D P2 L2 reduction ({linear_solver}), got {reduction:.2f} ({l2_errors})"
    )
    assert l2_rel_errors[1] < 0.01


def test_isoparametric_curved_disk_p2_beats_straight_mesh() -> None:
    """Isoparametric order-2 disk mesh recovers O(h^3) P2 accuracy vs straight-sided O(h^2) stall.

    Uses u(t, x, y) = cos(2*t + 0.2) * cos(pi * (x^2 + y^2)), whose exact normal derivative
    vanishes identically on the true unit circle r = 1 (physical homogeneous Neumann BC f = 0).
    A straight-sided order-1 mesh stalls at O(h^2) (~4x) due to polygonal boundary error, whereas
    an isoparametric order-2 mesh achieves O(h^3) (~7-8x) and much smaller error.
    """
    def c_callable(x):
        return 1.0 + 0.2 * x[0] - 0.15 * x[1]
    mms = ManufacturedSolution(
        u_fn=lambda t, x: ufl.cos(2.0 * t + 0.2) * ufl.cos(math.pi * (x[0] ** 2 + x[1] ** 2)),
        c_fn=lambda x: 1.0 + 0.2 * x[0] - 0.15 * x[1],
    )

    h_scales = [0.28, 0.14]
    t_end = 0.2
    err_iso: list[float] = []
    err_straight: list[float] = []

    for h_scale in h_scales:
        for mesh_order, bucket in ((2, err_iso), (1, err_straight)):
            bundle = create_adapted_disk_2d(
                center=(0.0, 0.0),
                radius=1.0,
                c_func=c_callable,
                h_scale=h_scale,
                h_min=0.02,
                h_max=0.5,
                mesh_order=mesh_order,
            )
            prob_mms = mms.build_problem(bundle.mesh)
            # Impose the true physical BC f = 0 on the boundary
            problem = WaveProblem(
                mesh=bundle.mesh,
                c=prob_mms.c,
                u0=prob_mms.u0,
                v0=prob_mms.v0,
                F=prob_mms.F,
                f=0.0,
            )
            time_cfg = TimeStepperConfig.suzuki4(dt=0.04, t_end=t_end, n_steps=5)
            solver_cfg = SolverConfig(degree=2, mass_lumping=False, record_every=0)
            with WaveSolver(problem, time_cfg, solver_cfg) as solver:
                history = solver.solve()
                errors = compute_errors(solver.u, mms.exact_ufl(bundle.mesh, history.final_time))
            bucket.append(errors.l2_error)

    iso_reduction = err_iso[0] / err_iso[1]
    straight_reduction = err_straight[0] / err_straight[1]
    assert iso_reduction >= 6.0, (
        f"Expected ~8x L2 reduction on isoparametric order-2 disk, got {iso_reduction:.2f} ({err_iso})"
    )
    assert straight_reduction < 5.0, (
        f"Expected straight order-1 disk to stall near O(h^2), got {straight_reduction:.2f}"
    )
    assert err_iso[1] < 0.25 * err_straight[1], (
        f"Expected isoparametric order-2 disk ({err_iso[1]:.3e}) to beat straight order-1 ({err_straight[1]:.3e})"
    )


def test_curved_ball_3d_isoparametric_and_cfl_diagnostics() -> None:
    """Verify order-2 3D ball volume accuracy, positive cell sizes, and p-scaled CFL diagnostics."""
    def c_fn(x):
        return 1.0 + 0.2 * x[0]
    bundle = create_adapted_ball_3d(
        center=(0.0, 0.0, 0.0),
        radius=1.0,
        c_func=c_fn,
        h_scale=0.45,
        h_min=0.1,
        h_max=0.8,
        mesh_order=2,
    )
    mesh = bundle.mesh
    vol = float(fem.assemble_scalar(fem.form(fem.Constant(mesh, 1.0) * ufl.dx)))
    exact_vol = 4.0 * math.pi / 3.0
    assert abs(vol - exact_vol) / exact_vol < 0.01

    sizes = compute_cell_sizes(mesh)
    assert np.all(sizes > 0.0)

    diag = compute_cfl_diagnostics(mesh, c_fn, dt=0.01, degree=2)
    assert diag.degree == 2
    assert math.isclose(diag.p_scaled_cfl_max, 4.0 * diag.cfl_max, rel_tol=1e-12)


def test_rk4_dt_crit_and_cfl_warning_p2() -> None:
    """Verify RK4 critical dt matches 2*sqrt(2)/sqrt(lambda_max(M^{-1}K)) for P2 and emits warnings."""
    mesh = create_uniform_mesh(2, 4)
    problem = WaveProblem(mesh=mesh, c=1.0, u0=lambda x: np.cos(np.pi * x[0]), v0=0.0)

    with WaveSolver(
        problem,
        TimeStepperConfig.rk4(dt=0.005, t_end=0.01, n_steps=2),
        SolverConfig(degree=2, mass_lumping=False, check_cfl=True, cfl_power_iters=100),
    ) as solver:
        solver.assemble()
        dt_crit_est = solver.dt_crit
        V = solver.V
        u_tr = ufl.TrialFunction(V)
        v_te = ufl.TestFunction(V)
        K_dense = fem.assemble_matrix(fem.form(ufl.dot(ufl.grad(u_tr), ufl.grad(v_te)) * ufl.dx)).to_dense()
        M_dense = fem.assemble_matrix(fem.form(u_tr * v_te * ufl.dx)).to_dense()

    assert dt_crit_est is not None
    lam_max = float(np.max(scipy.linalg.eigvalsh(K_dense, M_dense)))
    dt_crit_exact = 2.0 * math.sqrt(2.0) / math.sqrt(lam_max)
    assert abs(dt_crit_est - dt_crit_exact) / dt_crit_exact < 0.03

    with pytest.warns(RuntimeWarning):
        with WaveSolver(
            problem,
            TimeStepperConfig.rk4(dt=2.0 * dt_crit_exact, t_end=4.0 * dt_crit_exact, n_steps=2),
            SolverConfig(degree=2, mass_lumping=False, check_cfl=True, record_every=0),
        ) as solver:
            solver.assemble()


def test_mass_solver_options_and_rk4_lumped_cg1() -> None:
    """Verify all mass_solver options agree on P2 and RK4 works with CG1 lumped mass."""
    mesh = create_uniform_mesh(2, 5)
    mms = ManufacturedSolution(
        u_fn=lambda t, x: ufl.cos(2.0 * t) * ufl.cos(math.pi * x[0]) * ufl.cos(math.pi * x[1]),
        c_fn=1.0,
    )
    problem = mms.build_problem(mesh)
    time_cfg = TimeStepperConfig.yoshida4(dt=0.05, t_end=0.1, n_steps=2)

    ref_u: np.ndarray | None = None
    for mass_solver in ("auto", "direct", "cg_jacobi", "cg_icc", "same"):
        with WaveSolver(
            problem,
            time_cfg,
            SolverConfig(degree=2, mass_lumping=False, mass_solver=mass_solver, record_every=0),
        ) as solver:
            hist = solver.solve()
            if ref_u is None:
                ref_u = hist.final_u.copy()
            else:
                np.testing.assert_allclose(hist.final_u, ref_u, atol=1e-11, rtol=1e-11)

    # RK4 + CG1 lumped mass on a moderately resolved mesh
    mesh_cg1 = create_uniform_mesh(2, 12)
    problem_cg1 = mms.build_problem(mesh_cg1)
    with WaveSolver(
        problem_cg1,
        TimeStepperConfig.rk4(dt=0.01, t_end=0.1, n_steps=10),
        SolverConfig(degree=1, mass_lumping=True, record_every=0),
    ) as solver:
        hist_rk4_lumped = solver.solve()
        err = compute_errors(solver.u, mms.exact_ufl(mesh_cg1, hist_rk4_lumped.final_time))
    assert err.l2_rel_error < 0.03


def test_high_order_visualization_curved_disk_and_1d(tmp_path: Path) -> None:
    """Smoke-test high-order 2D sub-triangulation on a curved disk and 1D P3 plotting with V=None."""
    def c_fn(x):
        return 1.0 + 0.3 * x[0]
    bundle = create_adapted_disk_2d(
        center=(0.0, 0.0),
        radius=1.0,
        c_func=c_fn,
        h_scale=0.35,
        h_min=0.1,
        h_max=0.6,
        mesh_order=2,
    )
    def u0_fn(x):
        return np.exp(-6.0 * (x[0] ** 2 + x[1] ** 2))
    problem = WaveProblem(mesh=bundle.mesh, c=c_fn, u0=u0_fn, v0=0.0)

    with WaveSolver(
        problem,
        TimeStepperConfig.yoshida4(dt=0.04, t_end=0.12, n_steps=3),
        SolverConfig(degree=3, mass_lumping=False, record_every=1),
    ) as solver:
        history = solver.solve()

        snap_auto = tmp_path / "disk_p3_auto.png"
        plot_snapshot_2d(
            bundle.mesh,
            solver.u,
            show_mesh=True,
            title="P3 Curved Disk (auto)",
            save_path=snap_auto,
        )
        assert snap_auto.exists() and snap_auto.stat().st_size > 1000

        snap_cg1 = tmp_path / "disk_p3_sub1.png"
        plot_snapshot_2d(
            bundle.mesh,
            solver.u,
            subdivide=1,
            show_mesh=True,
            save_path=snap_cg1,
        )
        assert snap_cg1.exists() and snap_cg1.stat().st_size > 1000

        # Auto-infer V from history.metadata when V=None
        grid_path = tmp_path / "disk_p3_grid.png"
        plot_snapshots_grid_2d(
            bundle.mesh,
            history,
            ncols=2,
            show_mesh=True,
            save_path=grid_path,
        )
        assert grid_path.exists() and grid_path.stat().st_size > 1000

        gif_path = tmp_path / "disk_p3_anim.gif"
        animate_2d(
            bundle.mesh,
            history,
            save_path=gif_path,
            fps=4,
            show_mesh=True,
        )
        assert gif_path.exists() and gif_path.stat().st_size > 1000

        diag_path = tmp_path / "disk_order2_diag.png"
        plot_adaptive_mesh_diagnostics(bundle.mesh, c=c_fn, dt=0.04, save_path=diag_path)
        assert diag_path.exists() and diag_path.stat().st_size > 1000

    # 1D P3 with V=None
    mesh_1d = create_uniform_mesh(1, 10)
    prob_1d = WaveProblem(
        mesh=mesh_1d,
        c=1.0,
        u0=lambda x: np.exp(-30.0 * (x[0] - 0.5) ** 2),
        v0=0.0,
    )
    with WaveSolver(
        prob_1d,
        TimeStepperConfig.suzuki4(dt=0.04, t_end=0.12, n_steps=3),
        SolverConfig(degree=3, mass_lumping=False, record_every=1),
    ) as solver_1d:
        hist_1d = solver_1d.solve()
        p1 = tmp_path / "p3_1d.png"
        p2 = tmp_path / "p3_1d_st.png"
        plot_snapshot_1d(mesh_1d, solver_1d.u, save_path=p1)
        plot_spacetime_1d(mesh_1d, hist_1d, save_path=p2)
        assert p1.exists() and p1.stat().st_size > 1000
        assert p2.exists() and p2.stat().st_size > 1000

    plt.close("all")
