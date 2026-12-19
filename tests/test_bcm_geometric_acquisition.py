"""Tests for Phase 2: c-independent geometric control basis, discrete receiver array, and spline resampling."""

from __future__ import annotations

from functools import partial
import math
from pathlib import Path

from mpi4py import MPI
import numpy as np
import pytest
import scipy.linalg

from bcm.boundary_basis import (
    CircularArcCurve,
    DiscreteReceiverArray,
    GeometricBoundaryBasis,
    LineSegmentCurve,
    SpatialBasisProtocol,
)
from bcm.connecting import assemble_connecting_matrix
from bcm.control import build_spacetime_gram, build_volume_rhs, compute_support_mask, estimate_volume_curve
from bcm.forward import (
    TraceDataset,
    WaveSolverForwardAdapter,
    WaveSolverWorkerFactory,
    record_response_tensor,
)
from bcm.geometries import (
    GaussianLensSpeed,
    create_adapted_disk_with_arc_2d,
    create_adapted_rectangle_with_active_top_2d,
)
from bcm.spatial import (
    BoundaryControlSpace,
    GeometricAcquisitionSpace,
    assemble_geometric_source_matrix,
    assemble_receiver_eval_matrix,
)
from bcm.temporal import CubicBSplineBasis
from bcm.validation import check_discrete_reciprocity, check_generalized_spectrum
from wave_solver.config import SolverConfig, TimeStepperConfig
from wave_solver.meshing import create_adapted_disk_2d
from wave_solver.solver import WaveSolver
from wave_solver.sources import WaveProblem, create_lagrange_space


@pytest.mark.parametrize("degree", [1, 2])
def test_geometric_boundary_basis_segment_arc_and_closed_circle(degree: int) -> None:
    """Verify partition of unity, exact measure, SPD G_x, support masks, and JSON round-trip."""
    curves = [
        LineSegmentCurve(start=(-1.5, 0.0), end=(1.5, 0.0)),
        CircularArcCurve(center=(0.0, 0.0), radius=1.0, theta0=0.0, theta1=0.5 * math.pi, closed=False),
        CircularArcCurve(center=(0.0, 0.0), radius=1.0, theta0=0.0, closed=True),
    ]
    for curve in curves:
        basis = GeometricBoundaryBasis(curve=curve, n_panels=12, degree=degree)
        assert isinstance(basis, SpatialBasisProtocol)
        assert basis.measure == pytest.approx(curve.length, rel=1e-14)

        # Partition of unity at dense evaluation points
        u_eval = np.linspace(0.0, 1.0, 200)
        Phi = basis.eval_basis(u_eval)
        row_sums = np.asarray(Phi @ np.ones(basis.n_xs)).reshape(-1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-14)

        # G_x symmetric positive definite & G_x @ 1 == b_x
        Gx = basis.G_x.toarray()
        np.testing.assert_allclose(Gx, Gx.T, atol=1e-15)
        assert float(scipy.linalg.eigvalsh(Gx)[0]) > 0.0
        np.testing.assert_allclose(Gx @ np.ones(basis.n_xs), basis.b_x, atol=1e-14)

        # Serialization roundtrip
        rt = GeometricBoundaryBasis.from_dict(basis.to_dict())
        assert rt.n_xs == basis.n_xs
        assert rt.measure == pytest.approx(basis.measure, rel=1e-15)
        np.testing.assert_allclose(rt.dof_coords, basis.dof_coords, atol=1e-15)
        np.testing.assert_allclose(rt.b_x, basis.b_x, atol=1e-15)
        np.testing.assert_allclose(rt.G_x.toarray(), Gx, atol=1e-15)


def test_receiver_eval_and_source_coupling_on_curved_disk() -> None:
    """Verify E @ u reproduces exact polynomials on curved P2 boundary and C_rec != C_src."""
    bundle = create_adapted_disk_2d(h_scale=0.22, mesh_order=2, comm=MPI.COMM_SELF)
    V = create_lagrange_space(bundle.mesh, 2)

    curve = CircularArcCurve(center=(0.0, 0.0), radius=1.0, closed=True)
    geom_basis = GeometricBoundaryBasis.uniform(curve, n_xs=24, degree=1)
    receivers = DiscreteReceiverArray.uniform(curve, n_receivers=48, quadrature="trapezoidal")

    acq = GeometricAcquisitionSpace.build(
        bundle.mesh, V, geom_basis, receivers=receivers, facet_tags=bundle.facet_tags, gamma_tags=1
    )
    assert acq.max_projection_distance < 1e-3

    # Exact constant reproduction: E @ 1 == 1, C_rec @ 1 == Q @ 1
    ones_fem = np.ones(acq.n_fem, dtype=np.float64)
    np.testing.assert_allclose(acq.E_rec @ ones_fem, 1.0, atol=1e-13)
    # C_src @ 1 matches geom_basis.b_x up to O(h^3) curved-mesh geometry error
    np.testing.assert_allclose(acq.C_src @ ones_fem, geom_basis.b_x, rtol=5e-3, atol=1e-3)
    # Quadratic polynomial reproduction on curved boundary via E_rec
    from dolfinx import fem

    u_fn = fem.Function(V)
    u_fn.interpolate(lambda x: 1.0 + 0.5 * x[0] - 0.3 * x[1] + 0.4 * x[0] * x[1])
    u_owned = u_fn.x.array[: acq.n_fem]
    rc = receivers.coords
    exact_vals = 1.0 + 0.5 * rc[:, 0] - 0.3 * rc[:, 1] + 0.4 * rc[:, 0] * rc[:, 1]
    np.testing.assert_allclose(acq.E_rec @ u_owned, exact_vals, atol=2e-3)

    # C_rec = Q @ E is genuinely distinct from C_src (not exact Galerkin matched)
    diff_norm = float(scipy.linalg.norm((acq.C_rec - acq.C_src).toarray()))
    assert diff_norm > 1e-5


def test_c_invariance_of_control_basis_ic6(tmp_path: Path) -> None:
    """IC-6 test: two very different wave speeds c1, c2 on the same geometry yield bit-identical control basis."""
    arc = CircularArcCurve(center=(0.0, 0.0), radius=1.0, theta0=0.0, theta1=0.5 * math.pi, closed=False)
    geom_basis = GeometricBoundaryBasis.uniform(arc, n_xs=15, degree=1)
    basis_t = CubicBSplineBasis(T=0.6, n_ts=6)
    grid = basis_t.recording_grid(substeps_per_spline=4)

    # Speed 1: constant c = 1; Speed 2: strong anomaly reaching right onto Gamma!
    c1 = 1.0
    c2 = GaussianLensSpeed(c0=1.0, lenses=((0.95, 0.25, 0.25, -0.45), (0.20, 0.95, 0.25, +0.60)))

    datasets: list[TraceDataset] = []
    for idx, c_spec in enumerate((c1, c2)):
        factory = WaveSolverWorkerFactory(
            mesh_factory=partial(
                create_adapted_disk_with_arc_2d, c_func=c_spec, h_scale=0.22, mesh_order=2
            ),
            # Intentionally non-commensurate dt_fem!
            time_config=TimeStepperConfig.suzuki4(dt=grid.dt_r * 0.73, t_end=1.3),
            solver_config=SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0),
            c=c_spec,
            gamma_tags=1,
            geom_basis=geom_basis,
            receiver_oversampling=2.0,
        )
        ds = record_response_tensor(
            basis_t,
            grid,
            worker_factory=factory,
            n_workers=1,
            store_receiver_traces=True,
            archive_path=tmp_path / f"c{idx}.h5",
        )
        datasets.append(TraceDataset.load(tmp_path / f"c{idx}.h5"))

    ds1, ds2 = datasets
    assert ds1.control_basis is not None and ds2.control_basis is not None
    assert ds1.metadata["data_provenance"]["acquisition_mode"] == "discrete_receivers"
    assert ds1.metadata["inversion_discretization"]["has_geometric_basis"] is True
    assert ds1.U_rec is not None and ds1.receiver_coords is not None

    # Bit-identical inversion spatial basis regardless of c(x)!
    np.testing.assert_array_equal(ds1.dof_coords, ds2.dof_coords)
    np.testing.assert_array_equal(ds1.b_x, ds2.b_x)
    np.testing.assert_array_equal(ds1.G_x.toarray(), ds2.G_x.toarray())
    np.testing.assert_array_equal(ds1.receiver_coords, ds2.receiver_coords)

    # Identical support masks for spatially varying tau without any DOLFINx mesh!
    tau_fn = lambda x: np.maximum(0.0, 0.45 - np.hypot(x[0] - 1.0, x[1]))
    m1 = compute_support_mask(basis_t, ds1.control_basis, tau_fn, support_mode="centered")
    m2 = compute_support_mask(basis_t, ds2.control_basis, tau_fn, support_mode="centered")
    np.testing.assert_array_equal(m1, m2)

    # But the recorded traces D differ substantially (different physical media)
    assert float(np.linalg.norm(ds1.D - ds2.D)) / float(np.linalg.norm(ds1.D)) > 0.05


def test_discrete_receivers_noncommensurate_parallel_and_volume_recovery(tmp_path: Path) -> None:
    """Default discrete_receivers mode: non-commensurate dt_fem, parallel == serial, NPZ/H5 roundtrip, volume recovery."""
    T = 1.2
    basis = CubicBSplineBasis(T=T, n_ts=17)  # dt_s = 0.06
    grid = basis.recording_grid(substeps_per_spline=6)  # dt_r = 0.01
    dt_fem = grid.dt_r / math.sqrt(2.0)  # intentionally irrational ratio!

    circle = CircularArcCurve(center=(0.0, 0.0), radius=1.0, closed=True)
    geom_basis = GeometricBoundaryBasis.uniform(circle, n_xs=28, degree=1)

    factory = WaveSolverWorkerFactory(
        mesh_factory=partial(create_adapted_disk_2d, h_scale=0.22, mesh_order=2),
        time_config=TimeStepperConfig.suzuki4(dt=dt_fem, t_end=2.0 * T + 2.0 * dt_fem),
        solver_config=SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0),
        c=1.0,
        gamma_tags=1,
        geom_basis=geom_basis,
        receiver_oversampling=2.0,
    )

    ds_ser = record_response_tensor(
        basis, grid, worker_factory=factory, n_workers=1, store_receiver_traces=True
    )
    ds_par = record_response_tensor(
        basis, grid, worker_factory=factory, n_workers=2, store_receiver_traces=True
    )

    # Causal t=0 clamp & parallel == serial parity
    np.testing.assert_array_equal(ds_ser.D[:, :, 0], 0.0)
    np.testing.assert_allclose(ds_par.D, ds_ser.D, rtol=1e-13, atol=1e-13)
    assert ds_ser.U_rec is not None and ds_par.U_rec is not None
    np.testing.assert_allclose(ds_par.U_rec, ds_ser.U_rec, rtol=1e-13, atol=1e-13)

    # Archive round-trip (both .h5 and .npz)
    for fname in ("disc.h5", "disc.npz"):
        p = tmp_path / fname
        ds_ser.save(p)
        loaded = TraceDataset.load(p)
        assert loaded.control_basis is not None
        assert loaded.U_rec is not None and loaded.receiver_coords is not None
        np.testing.assert_array_equal(loaded.D, ds_ser.D)
        np.testing.assert_array_equal(loaded.U_rec, ds_ser.U_rec)
        np.testing.assert_array_equal(loaded.receiver_coords, ds_ser.receiver_coords)
        np.testing.assert_allclose(loaded.control_basis.G_x.toarray(), geom_basis.G_x.toarray(), atol=1e-15)

    # Non-zero acquisition reciprocity/asymmetry floor (unlike exact Galerkin's 1e-14), yet small & accurate!
    recip = check_discrete_reciprocity(ds_ser.D)
    conn = assemble_connecting_matrix(ds_ser.D, basis, grid, quadrature="simpson")
    assert recip.max_rel_error > 1e-5
    assert recip.max_rel_error < 5e-2
    assert conn.asymmetry_rel < 5e-2

    # Refining receiver array density (oversampling 2x -> 4x) reduces reciprocity discrepancy
    factory_dense = WaveSolverWorkerFactory(
        mesh_factory=partial(create_adapted_disk_2d, h_scale=0.22, mesh_order=2),
        time_config=TimeStepperConfig.suzuki4(dt=dt_fem, t_end=2.0 * T + 2.0 * dt_fem),
        solver_config=SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0),
        c=1.0,
        gamma_tags=1,
        geom_basis=geom_basis,
        receiver_oversampling=4.0,
    )
    ds_dense = record_response_tensor(basis, grid, worker_factory=factory_dense, n_workers=2)
    recip_dense = check_discrete_reciprocity(ds_dense.D)
    assert recip_dense.max_rel_error < recip.max_rel_error

    # Volume recovery using ONLY ds_ser.control_basis (no DOLFINx mesh!)
    assert ds_ser.control_basis is not None
    G = build_spacetime_gram(basis.gram_matrix(), ds_ser.control_basis.G_x)
    b = build_volume_rhs(basis, ds_ser.control_basis.b_x)
    spec = check_generalized_spectrum(conn.K_tilde, G)
    alpha = max(1e-4, 2.0 * spec.spd_alpha_floor)

    taus, vols, results = estimate_volume_curve(
        conn.K_tilde, G, b, basis, ds_ser.control_basis, [0.6, 0.8, 1.0, 1.15], alpha=alpha, solver="direct"
    )
    assert all(r.converged for r in results)
    exact = np.array([math.pi * t * (2.0 - t) if t < 1.0 else math.pi for t in taus])
    rel_err = np.abs(vols - exact) / exact
    assert rel_err[2] < 0.02 and rel_err[3] < 0.02
    assert rel_err[0] < 0.12 and rel_err[1] < 0.06


def test_default_acquisition_mode_requires_geom_basis() -> None:
    """Default discrete_receivers mode refuses to silently fall back to the FEM mesh."""
    basis = CubicBSplineBasis(T=0.5, n_ts=4)
    grid = basis.recording_grid(substeps_per_spline=4)
    with pytest.raises(ValueError, match="requires geom_basis"):
        WaveSolverWorkerFactory(
            mesh_factory=partial(create_adapted_disk_2d, h_scale=0.4, mesh_order=2),
            time_config=TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=1.0),
            solver_config=SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0),
        )
