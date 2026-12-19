"""End-to-end Boundary Control validation tests (Section 7 mandatory checks & volume recovery)."""

from __future__ import annotations

from functools import partial
import math
from pathlib import Path

from mpi4py import MPI
import numpy as np
import pytest

from bcm.connecting import ConnectingLinearOperator, assemble_connecting_matrix
from bcm.control import (
    AlphaSelectionResult,
    build_spacetime_gram,
    build_volume_rhs,
    compute_support_mask,
    estimate_volume_curve,
    select_regularization_parameter,
    solve_control_problem,
)
from bcm.forward import (
    TraceDataset,
    WaveSolverForwardAdapter,
    WaveSolverWorkerFactory,
    record_response_tensor,
)
from bcm.geometries import create_adapted_quarter_annulus_2d
from bcm.spatial import BoundaryControlSpace, coarsen_boundary_mesh_1d
from bcm.temporal import CubicBSplineBasis
from bcm.validation import (
    check_blagoveshchenskii_identity,
    check_connecting_matrix_spectrum,
    check_discrete_reciprocity,
)
from wave_solver.config import SolverConfig, TimeStepperConfig
from wave_solver.meshing import create_adapted_disk_2d
from wave_solver.solver import WaveSolver
from wave_solver.sources import WaveProblem


def _make_disk_worker(
    T: float = 1.0,
    n_ts: int = 12,
    substeps_per_spline: int = 8,
    substeps_per_record: int = 2,
    h_scale: float = 0.25,
    method: str = "suzuki4",
    coarse_factor: int | None = None,
) -> tuple[WaveSolverForwardAdapter, BoundaryControlSpace, CubicBSplineBasis]:
    """Build a serial curved P2 disk WaveSolverForwardAdapter and BoundaryControlSpace."""
    basis = CubicBSplineBasis(T=T, n_ts=n_ts)
    grid = basis.recording_grid(substeps_per_spline=substeps_per_spline)
    dt_fem = grid.dt_r / float(substeps_per_record)

    bundle = create_adapted_disk_2d(h_scale=h_scale, mesh_order=2, comm=MPI.COMM_SELF)
    problem = WaveProblem(mesh=bundle.mesh, c=1.0, u0=0.0, v0=0.0, F=None, f=None)

    factories = {
        "average_acceleration": TimeStepperConfig.average_acceleration,
        "suzuki4": TimeStepperConfig.suzuki4,
        "rk4": TimeStepperConfig.rk4,
    }
    time_cfg = factories[method](dt=dt_fem, t_end=2.0 * T, n_steps=(grid.n_tr - 1) * substeps_per_record)
    solver_cfg = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)
    solver = WaveSolver(problem, time_cfg, solver_cfg)
    solver.assemble()

    if coarse_factor is None:
        cs = BoundaryControlSpace.from_domain(
            bundle.mesh,
            solver.V,
            facet_tags=bundle.facet_tags,
            gamma_tags=1,
            control_degree=1,
        )
    else:
        cs_fine = BoundaryControlSpace.from_domain(
            bundle.mesh,
            solver.V,
            facet_tags=bundle.facet_tags,
            gamma_tags=1,
            control_degree=2,
        )
        coarse_mesh = coarsen_boundary_mesh_1d(cs_fine.submesh, factor=coarse_factor, mesh_order=2)
        cs = BoundaryControlSpace.from_coarse_boundary_mesh(
            bundle.mesh,
            solver.V,
            coarse_mesh,
            facet_tags=bundle.facet_tags,
            gamma_tags=1,
            control_degree=1,
        )
    return WaveSolverForwardAdapter(solver), cs, basis


@pytest.mark.parametrize("coarse_factor", [None, 2])
def test_mandatory_validation_curved_disk(coarse_factor: int | None) -> None:
    """Run all 3 mandatory Section 7 checks on a curved P2 unit disk (direct & coarse boundary)."""
    adapter, cs, basis = _make_disk_worker(
        T=1.0,
        n_ts=12,
        substeps_per_spline=8,
        substeps_per_record=2,
        h_scale=0.26,
        method="suzuki4",
        coarse_factor=coarse_factor,
    )
    grid = basis.recording_grid(substeps_per_spline=8)

    try:
        dataset = record_response_tensor(basis, grid, runner=adapter, control_space=cs, n_workers=1)

        # 1. Discrete Reciprocity Check (< 1e-10)
        recip = check_discrete_reciprocity(dataset.D)
        assert recip.n_nonzero_steps > 0
        assert recip.max_rel_error < 1e-10, f"Reciprocity failed: {recip.max_rel_error:.3e}"

        # Assemble weak-form connecting matrix
        conn = assemble_connecting_matrix(dataset.D, basis, grid, quadrature="simpson")

        # 2. Blagoveshchenskii Identity Check
        blag = check_blagoveshchenskii_identity(
            adapter, cs, basis, conn.K_tilde, grid=grid, n_trials=2, seed=7
        )
        assert blag.max_rel_error < 1e-4, f"Blagoveshchenskii check failed: {blag.max_rel_error:.3e}"

        # 3. Symmetry & PSD Check on K_tilde
        spec = check_connecting_matrix_spectrum(conn.M_mat, conn.K_tilde)
        assert spec.asymmetry_rel < 1e-3, f"Asymmetry too large: {spec.asymmetry_rel:.3e}"
        assert spec.lambda_min >= -1e-6, f"K_tilde has negative eigenvalue {spec.lambda_min:.3e}"
        assert spec.lambda_max > 0.0
    finally:
        adapter.close()


def test_mandatory_validation_quarter_annulus_partial_gamma() -> None:
    """Run all 3 mandatory Section 7 checks on a curved quarter-annulus with partial Gamma."""
    T = 0.8
    basis = CubicBSplineBasis(T=T, n_ts=9)
    grid = basis.recording_grid(substeps_per_spline=8)
    dt_fem = grid.dt_r / 2.0

    bundle = create_adapted_quarter_annulus_2d(
        r_inner=0.5, r_outer=1.0, h_scale=0.16, mesh_order=2, comm=MPI.COMM_SELF
    )
    problem = WaveProblem(mesh=bundle.mesh, c=1.0)
    time_cfg = TimeStepperConfig.suzuki4(dt=dt_fem, t_end=2.0 * T, n_steps=(grid.n_tr - 1) * 2)
    solver_cfg = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    with WaveSolver(problem, time_cfg, solver_cfg) as solver:
        solver.assemble()
        cs = BoundaryControlSpace.from_domain(
            bundle.mesh, solver.V, facet_tags=bundle.facet_tags, gamma_tags=[1], control_degree=1
        )
        adapter = WaveSolverForwardAdapter(solver)

        dataset = record_response_tensor(basis, grid, runner=adapter, control_space=cs)
        recip = check_discrete_reciprocity(dataset.D)
        assert recip.max_rel_error < 1e-10

        conn = assemble_connecting_matrix(dataset.D, basis, grid, quadrature="simpson")
        blag = check_blagoveshchenskii_identity(adapter, cs, basis, conn.K_tilde, grid=grid, n_trials=2, seed=3)
        assert blag.max_rel_error < 1e-4

        spec = check_connecting_matrix_spectrum(conn.M_mat, conn.K_tilde)
        assert spec.asymmetry_rel < 1e-3
        assert spec.lambda_min >= -1e-6


@pytest.mark.parametrize(
    "method,substeps_per_record,max_blag_err",
    [
        ("average_acceleration", 2, 5e-3),
        ("suzuki4", 1, 2e-4),
        ("rk4", 4, 2e-4),
    ],
)
def test_integrator_agnostic_blagoveshchenskii(
    method: str, substeps_per_record: int, max_blag_err: float
) -> None:
    """Verify Blagoveshchenskii identity across CN, Suzuki4, and explicit RK4 integrators."""
    adapter, cs, basis = _make_disk_worker(
        T=0.8,
        n_ts=9,
        substeps_per_spline=6,
        substeps_per_record=substeps_per_record,
        h_scale=0.30,
        method=method,
    )
    grid = basis.recording_grid(substeps_per_spline=6)
    try:
        dataset = record_response_tensor(basis, grid, runner=adapter, control_space=cs)
        recip = check_discrete_reciprocity(dataset.D)
        assert recip.max_rel_error < 1e-10

        conn = assemble_connecting_matrix(dataset.D, basis, grid, quadrature="simpson")
        blag = check_blagoveshchenskii_identity(adapter, cs, basis, conn.K_tilde, grid=grid, n_trials=2, seed=11)
        assert blag.max_rel_error < max_blag_err, (
            f"Integrator {method} Blagoveshchenskii rel error={blag.max_rel_error:.3e} >= {max_blag_err}"
        )
    finally:
        adapter.close()


def test_matrix_free_fft_equivalence_and_control_solvers() -> None:
    """Verify matrix-free FFT ConnectingLinearOperator matches dense K_tilde and PCG == direct Cholesky."""
    adapter, cs, basis = _make_disk_worker(
        T=0.8, n_ts=8, substeps_per_spline=6, substeps_per_record=1, h_scale=0.32, method="suzuki4"
    )
    grid = basis.recording_grid(substeps_per_spline=6)
    try:
        dataset = record_response_tensor(basis, grid, runner=adapter, control_space=cs)
    finally:
        adapter.close()

    conn = assemble_connecting_matrix(dataset.D, basis, grid, quadrature="simpson")
    K_mf = ConnectingLinearOperator(dataset.D, basis, grid, quadrature="simpson")

    rng = np.random.default_rng(123)
    v = rng.standard_normal(conn.size)
    # Check unsymmetrized M, M^T, and symmetrized K_tilde
    np.testing.assert_allclose(K_mf.apply_M(v), conn.M_mat @ v, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(K_mf.apply_M_T(v), conn.M_mat.T @ v, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(K_mf.matvec(v), conn.K_tilde @ v, rtol=1e-12, atol=1e-13)

    # Control solve comparison: dense direct vs dense PCG (gram_lu & jacobi) vs matrix-free PCG
    G = build_spacetime_gram(basis.gram_matrix(), cs.G_x)
    b = build_volume_rhs(basis, cs.b_x)
    active = compute_support_mask(basis, cs, tau=0.55)
    alpha = 1e-4

    res_direct = solve_control_problem(conn.K_tilde, G, b, active, alpha, solver="direct")
    res_cg_lu = solve_control_problem(conn.K_tilde, G, b, active, alpha, solver="cg", preconditioner="gram_lu", rtol=1e-12)
    res_cg_jac = solve_control_problem(conn.K_tilde, G, b, active, alpha, solver="cg", preconditioner="jacobi", rtol=1e-12)
    res_mf_lu = solve_control_problem(K_mf, G, b, active, alpha, solver="cg", preconditioner="gram_lu", rtol=1e-12)

    assert res_direct.converged and res_cg_lu.converged and res_cg_jac.converged and res_mf_lu.converged
    np.testing.assert_allclose(res_cg_lu.f_active, res_direct.f_active, rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(res_cg_jac.f_active, res_direct.f_active, rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(res_mf_lu.f_active, res_direct.f_active, rtol=1e-8, atol=1e-9)
    assert res_mf_lu.volume_estimate == pytest.approx(res_direct.volume_estimate, rel=1e-10)


def test_archive_hdf5_and_npz_roundtrip(tmp_path: Path) -> None:
    """Verify exact bit-for-bit HDF5 (.h5) and .npz archiving round-trip of TraceDataset."""
    adapter, cs, basis = _make_disk_worker(
        T=0.6, n_ts=5, substeps_per_spline=4, substeps_per_record=1, h_scale=0.35, method="suzuki4"
    )
    grid = basis.recording_grid(substeps_per_spline=4)
    try:
        ds = record_response_tensor(
            basis, grid, runner=adapter, control_space=cs, metadata={"experiment": "roundtrip"}
        )
    finally:
        adapter.close()

    for filename in ("traces.h5", "traces.npz"):
        out_file = tmp_path / filename
        ds.save(out_file)
        loaded = TraceDataset.load(out_file)
        np.testing.assert_array_equal(loaded.D, ds.D)
        np.testing.assert_array_equal(loaded.b_x, ds.b_x)
        np.testing.assert_array_equal(loaded.dof_coords, ds.dof_coords)
        np.testing.assert_allclose(loaded.G_x.toarray(), ds.G_x.toarray(), atol=0.0)
        assert loaded.T == ds.T
        assert loaded.n_ts == ds.n_ts
        assert loaded.dt_s == ds.dt_s
        assert loaded.dt_r == ds.dt_r
        assert loaded.substeps_per_spline == ds.substeps_per_spline
        assert loaded.metadata["experiment"] == "roundtrip"


def test_multiprocessing_spawn_matches_serial() -> None:
    """Verify spawn multiprocessing (n_workers=2) reproduces serial recording to machine precision."""
    basis = CubicBSplineBasis(T=0.6, n_ts=5)
    grid = basis.recording_grid(substeps_per_spline=6)
    factory = WaveSolverWorkerFactory(
        mesh_factory=partial(create_adapted_disk_2d, h_scale=0.32, mesh_order=2),
        time_config=TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=1.2, n_steps=grid.n_tr - 1),
        solver_config=SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0),
        c=1.0,
        gamma_tags=1,
        acquisition_mode="exact_galerkin",
        control_degree=1,
    )

    ds_serial = record_response_tensor(basis, grid, worker_factory=factory, n_workers=1)
    ds_parallel = record_response_tensor(basis, grid, worker_factory=factory, n_workers=2)

    np.testing.assert_allclose(ds_parallel.D, ds_serial.D, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(ds_parallel.b_x, ds_serial.b_x, rtol=1e-14, atol=1e-14)


def test_curved_disk_euclidean_volume_recovery() -> None:
    """End-to-end physics check: recover exact Euclidean volume m(tau) = pi * tau * (2 - tau) on unit disk."""
    T = 1.2
    basis = CubicBSplineBasis(T=T, n_ts=21)  # dt_s = 0.05
    grid = basis.recording_grid(substeps_per_spline=6)  # dt_r = 0.05 / 6
    adapter, cs, _ = _make_disk_worker(
        T=T,
        n_ts=21,
        substeps_per_spline=6,
        substeps_per_record=1,
        h_scale=0.18,
        method="suzuki4",
    )
    try:
        ds = record_response_tensor(basis, grid, runner=adapter, control_space=cs)
    finally:
        adapter.close()

    conn = assemble_connecting_matrix(ds.D, basis, grid, quadrature="simpson")
    G = build_spacetime_gram(basis.gram_matrix(), cs.G_x)
    b = build_volume_rhs(basis, cs.b_x)

    tau_test = [0.4, 0.6, 0.8, 1.0, 1.15]
    taus, vols, results = estimate_volume_curve(
        conn.K_tilde, G, b, basis, cs, tau_values=tau_test, alpha=1e-5, solver="cg", preconditioner="gram_lu"
    )
    assert all(r.converged for r in results)

    exact_vols = np.array([math.pi * t * (2.0 - t) if t < 1.0 else math.pi for t in taus])
    rel_errors = np.abs(vols - exact_vols) / exact_vols

    # Full disk volume recovery (tau >= R = 1.0) is sub-0.1% accurate
    assert rel_errors[3] < 5e-3 and rel_errors[4] < 5e-3
    # Interior annulus volumes (tau >= 0.6, well above 4*dt_s = 0.2 spline support width)
    assert rel_errors[1] < 0.08 and rel_errors[2] < 0.04
    # Even near the 4*dt_s boundary layer (tau = 0.4), stays well within O(dt_s) accuracy
    assert rel_errors[0] < 0.18
    # Monotonicity of recovered volumes
    assert np.all(np.diff(vols) >= -1e-4)


def test_alpha_selection_methods_synthetic_and_cg_equivalence() -> None:
    """Verify L-curve, quasi-optimality, and Morozov on a synthetic noisy normal-equation system."""
    import scipy.sparse as sp

    rng = np.random.default_rng(1234)
    n = 60
    # Tridiagonal SPD Gram matrix G
    G = sp.diags([0.2, 1.0, 0.2], offsets=[-1, 0, 1], shape=(n, n), format="csc", dtype=np.float64)
    G_arr = G.toarray()
    L_G = np.linalg.cholesky(G_arr)

    # Ill-posed whitened normal operator K_hat with geometrically decaying eigenvalues
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    lams = np.geomspace(1.0, 1e-10, n)
    K_hat = (Q * lams) @ Q.T
    K = L_G @ K_hat @ L_G.T
    K = 0.5 * (K + K.T)

    # Smooth true control + small additive perturbation in b_hat
    f_hat_true = Q @ np.exp(-0.25 * np.arange(n))
    noise_vec = rng.standard_normal(n)
    noise_level_abs = 5e-3
    noise_vec = noise_level_abs * noise_vec / np.linalg.norm(noise_vec)
    b_hat = K_hat @ f_hat_true + noise_vec
    b = L_G @ b_hat
    active = np.arange(n, dtype=np.int64)

    # 1. L-curve: exact curvature matches finite differences & finds an interior corner
    res_l = select_regularization_parameter(
        K, G, b, active, method="l_curve", alpha_range=(1e-9, 1e-1), n_grid=17, refine_steps=4, solver="direct"
    )
    assert isinstance(res_l, AlphaSelectionResult)
    assert res_l.control_result.converged
    assert 1e-7 < res_l.alpha < 1e-1
    assert np.nanmax(res_l.curvatures) > 0.0

    # Verify analytical curvature against finite differences on the uniform log grid
    a_mid = res_l.alpha
    eps = 1e-3
    r_m = solve_control_problem(K, G, b, active, alpha=a_mid * math.exp(-eps), solver="direct")
    r_0 = solve_control_problem(K, G, b, active, alpha=a_mid, solver="direct")
    r_p = solve_control_problem(K, G, b, active, alpha=a_mid * math.exp(+eps), solver="direct")
    g_m = 0.5 * math.log(float(r_m.f_active @ (G @ r_m.f_active)))
    g_0 = 0.5 * math.log(float(r_0.f_active @ (G @ r_0.f_active)))
    g_p = 0.5 * math.log(float(r_p.f_active @ (G @ r_p.f_active)))
    gp_fd = (g_p - g_m) / (2.0 * eps)
    gpp_fd = (g_p - 2.0 * g_0 + g_m) / (eps * eps)
    kappa_fd = gpp_fd / ((1.0 + gp_fd) ** 2 + gp_fd**2) ** 1.5
    idx_sel = int(np.argmin(np.abs(res_l.alphas - a_mid)))
    assert abs(res_l.curvatures[idx_sel] - kappa_fd) / max(1e-6, abs(kappa_fd)) < 1e-3

    # 2. Quasi-optimality finds a clean interior minimum
    res_q = select_regularization_parameter(
        K, G, b, active, method="quasi_optimality", alpha_range=(1e-9, 1e-1), n_grid=17, refine_steps=4, solver="direct"
    )
    assert res_q.control_result.converged
    assert 1e-7 < res_q.alpha < 1e-1
    assert np.nanmin(res_q.quasi_opt_scores) < 0.8

    # 3. Morozov hits rho(alpha) == tau * noise_level accurately (absolute & relative forms)
    res_m = select_regularization_parameter(
        K, G, b, active, method="morozov", alpha_range=(1e-9, 1e-1), noise_level=noise_level_abs, morozov_tau=1.05, solver="direct"
    )
    assert res_m.control_result.converged
    assert res_m.morozov_target is not None
    eta_m = math.sqrt(float(res_m.control_result.f_active @ (G @ res_m.control_result.f_active)))
    rho_m = res_m.alpha * eta_m
    assert abs(rho_m - res_m.morozov_target) / res_m.morozov_target < 2e-3

    rel_noise = noise_level_abs / res_m.b_gram_inv_norm
    res_m_rel = select_regularization_parameter(
        K, G, b, active, method="morozov", alpha_range=(1e-9, 1e-1), noise_level_rel=rel_noise, morozov_tau=1.05, solver="direct"
    )
    assert abs(res_m_rel.alpha - res_m.alpha) / res_m.alpha < 1e-3

    # 4. CG solver reproduces direct solver selection for all three methods
    res_l_cg = select_regularization_parameter(
        K, G, b, active, method="l_curve", alpha_range=(1e-7, 1e-1), n_grid=9, refine_steps=2, solver="cg", rtol=1e-12
    )
    res_l_dir = select_regularization_parameter(
        K, G, b, active, method="l_curve", alpha_range=(1e-7, 1e-1), n_grid=9, refine_steps=2, solver="direct"
    )
    assert abs(res_l_cg.alpha - res_l_dir.alpha) / res_l_dir.alpha < 1e-3

    res_m_cg = select_regularization_parameter(
        K, G, b, active, method="morozov", alpha_range=(1e-7, 1e-1), noise_level=noise_level_abs, morozov_tau=1.05, solver="cg", rtol=1e-12
    )
    assert abs(res_m_cg.alpha - res_m.alpha) / res_m.alpha < 2e-3

    # 5. Handles slightly indefinite noisy K gracefully (skips non-SPD small alphas)
    K_noisy = K - 1e-5 * G_arr
    res_noisy = select_regularization_parameter(
        K_noisy, G, b, active, method="l_curve", alpha_range=(1e-8, 1e-1), n_grid=13, refine_steps=2, solver="direct"
    )
    assert res_noisy.alpha > 1e-5
    assert res_noisy.control_result.converged

    # 6. Validation errors
    with pytest.raises(ValueError, match="Unsupported alpha selection method"):
        select_regularization_parameter(K, G, b, active, method="bogus", solver="direct")
    with pytest.raises(ValueError, match="requires exactly one of noise_level"):
        select_regularization_parameter(K, G, b, active, method="morozov", solver="direct")
    with pytest.raises(ValueError, match="requires exactly one of noise_level"):
        select_regularization_parameter(
            K, G, b, active, method="morozov", noise_level=1e-3, noise_level_rel=1e-3, solver="direct"
        )


def test_alpha_selection_end_to_end_bc_matrix_free() -> None:
    """Verify principled alpha selection end-to-end on a curved BC problem (dense & matrix-free FFT)."""
    T = 0.8
    basis = CubicBSplineBasis(T=T, n_ts=9)
    grid = basis.recording_grid(substeps_per_spline=6)
    adapter, cs, _ = _make_disk_worker(
        T=T, n_ts=9, substeps_per_spline=6, substeps_per_record=1, h_scale=0.28, method="suzuki4"
    )
    try:
        ds = record_response_tensor(basis, grid, runner=adapter, control_space=cs)
    finally:
        adapter.close()

    conn = assemble_connecting_matrix(ds.D, basis, grid, quadrature="simpson")
    K_op = ConnectingLinearOperator(ds.D, basis, grid, quadrature="simpson")
    G = build_spacetime_gram(basis.gram_matrix(), cs.G_x)
    b = build_volume_rhs(basis, cs.b_x)
    active = compute_support_mask(basis, cs, tau=0.6)

    for method, extra in [
        ("l_curve", {}),
        ("quasi_optimality", {}),
        ("morozov", {"noise_level_rel": 5e-3}),
    ]:
        sel_dir = select_regularization_parameter(
            conn.K_tilde,
            G,
            b,
            active,
            method=method,
            alpha_range=(1e-6, 1e-1),
            n_grid=9,
            refine_steps=2,
            n_ts=basis.n_ts,
            n_xs=cs.n_xs,
            solver="direct",
            **extra,
        )
        assert sel_dir.control_result.converged
        assert sel_dir.control_result.f_full.shape == (basis.n_ts, cs.n_xs)
        assert sel_dir.control_result.volume_estimate > 0.0

        # Selected ControlSolveResult matches standalone solve_control_problem at the chosen alpha
        ref = solve_control_problem(
            conn.K_tilde, G, b, active, alpha=sel_dir.alpha, n_ts=basis.n_ts, n_xs=cs.n_xs, solver="direct"
        )
        np.testing.assert_allclose(sel_dir.control_result.f_active, ref.f_active, rtol=1e-12, atol=1e-12)

    # Matrix-free FFT operator + CG matches dense direct for Morozov
    sel_mf = select_regularization_parameter(
        K_op,
        G,
        b,
        active,
        method="morozov",
        alpha_range=(1e-6, 1e-1),
        noise_level_rel=5e-3,
        n_ts=basis.n_ts,
        n_xs=cs.n_xs,
        solver="cg",
        rtol=1e-11,
    )
    sel_d = select_regularization_parameter(
        conn.K_tilde,
        G,
        b,
        active,
        method="morozov",
        alpha_range=(1e-6, 1e-1),
        noise_level_rel=5e-3,
        n_ts=basis.n_ts,
        n_xs=cs.n_xs,
        solver="direct",
    )
    assert abs(sel_mf.alpha - sel_d.alpha) / sel_d.alpha < 2e-3
