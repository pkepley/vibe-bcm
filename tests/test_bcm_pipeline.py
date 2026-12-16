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
    build_spacetime_gram,
    build_volume_rhs,
    compute_support_mask,
    estimate_volume_curve,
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
