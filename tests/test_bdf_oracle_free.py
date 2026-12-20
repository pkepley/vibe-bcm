"""Tests for Phase 3: oracle-free BDF estimation, first-arrival picking, and IC-3 oracle guard."""

from __future__ import annotations

from functools import partial
import math
import os

from mpi4py import MPI
import numpy as np
import pytest

from bcm.bdf import (
    BoundaryDistanceLookup,
    VolumeCache,
    compute_boundary_distance_curve,
    compute_overlap_curve,
    estimate_single_distance,
    make_first_arrival_provider,
    make_tau_local_cap,
    pick_boundary_distances_from_traces,
)
from bcm.boundary_basis import CircularArcCurve, GeometricBoundaryBasis, LineSegmentCurve
from bcm.connecting import assemble_connecting_matrix
from bcm.control import (
    BCVolumeEstimator,
    build_spacetime_gram,
    build_volume_rhs,
    select_regularization_parameter,
)
from bcm.forward import WaveSolverWorkerFactory, record_response_tensor
from bcm.geometries import (
    create_adapted_disk_with_arc_2d,
    create_adapted_rectangle_with_active_top_2d,
    make_test3_speed,
)
from bcm.noise import estimate_operator_noise_norm, inject_trace_noise
from bcm.temporal import CubicBSplineBasis
from bcm.travel_time import AnalyticalOracle, FEniCSxEikonalOracle
from bcm.validation import check_generalized_spectrum
from wave_solver.config import SolverConfig, TimeStepperConfig

_N_WORKERS = min(8, max(1, os.cpu_count() or 1))


def test_ic3_oracle_guard_blocks_bc_estimator() -> None:
    """Passing a ground-truth TravelTimeOracle to a BCVolumeEstimator BDF path must raise ValueError."""
    seg = LineSegmentCurve(start=(-1.0, 0.0), end=(1.0, 0.0))
    gb = GeometricBoundaryBasis.uniform(seg, n_xs=9, degree=1)
    basis = CubicBSplineBasis(T=0.6, n_ts=5)
    G = build_spacetime_gram(basis.gram_matrix(), gb.G_x)
    b = build_volume_rhs(basis, gb.b_x)
    n = basis.n_ts * gb.n_xs
    K_dummy = np.eye(n, dtype=np.float64)
    est = BCVolumeEstimator(K_dummy, G, b, basis, gb, solver="direct")
    oracle = AnalyticalOracle.flat_rectangle()
    y = np.array([0.0, 0.0])
    z = np.array([0.2, 0.0])

    with pytest.raises(ValueError, match="IC-3"):
        compute_boundary_distance_curve(
            est.compute_domain_volume, y, 0.2, 0.05, z.reshape(1, 2), 0.6, basis.dt_s, 1e-4, oracle=oracle
        )
    with pytest.raises(ValueError, match="IC-3"):
        estimate_single_distance(
            est, y, 0.2, 0.05, z, 0.6, basis.dt_s, 1e-4, dist_lookup=BoundaryDistanceLookup.from_oracle(oracle)
        )
    with pytest.raises(ValueError, match="IC-3"):
        compute_overlap_curve(
            est.compute_domain_volume, y, 0.2, 0.05, z, 0.6, basis.dt_s, 1e-4, oracle=oracle
        )

    # Exact-volume evaluation with oracle remains allowed
    res_ex = compute_boundary_distance_curve(
        lambda tau, _a: oracle.exact_domain_volume(tau),
        y,
        0.2,
        0.04,
        z.reshape(1, 2),
        0.6,
        basis.dt_s,
        0.0,
        oracle=oracle,
        xtol=2e-3,
    )
    assert math.isfinite(float(res_ex.d_hat[0]))

    # Local metric-free target cap helper sanity check
    tau_loc = make_tau_local_cap(y, s=0.2, h=0.05, eps_radius=0.1, T=0.6)
    pts_test = np.array([[0.0, 0.05, 0.3], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    np.testing.assert_allclose(tau_loc(pts_test), [0.25, 0.25, 0.20])


def test_oracle_free_bdf_flat_rectangle_discrete_receivers_clean_and_noisy() -> None:
    """End-to-end oracle-free BDF on Test 1 using discrete_receivers (noise-free and 1e-3 noise)."""
    T, dt_s = 1.0, 0.0125
    s, h = 0.30, 0.045
    basis = CubicBSplineBasis.from_dt_s(T, dt_s)
    grid = basis.recording_grid(substeps_per_spline=4)
    dt_fem = grid.dt_r * 0.83  # non-commensurate

    seg = LineSegmentCurve(start=(-1.5, 0.0), end=(1.5, 0.0))
    gb = GeometricBoundaryBasis.uniform(seg, n_xs=61, degree=1)
    factory = WaveSolverWorkerFactory(
        mesh_factory=partial(
            create_adapted_rectangle_with_active_top_2d,
            x_bounds=(-3.0, 3.0),
            y_bounds=(-1.5, 0.0),
            gamma_x=(-1.5, 1.5),
            h_scale=0.14,
            h_gamma=0.04,
            transition_width=0.22,
            mesh_order=1,
        ),
        time_config=TimeStepperConfig.suzuki4(dt=dt_fem, t_end=2.0 * T + 2.0 * dt_fem),
        solver_config=SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0),
        c=1.0,
        gamma_tags=1,
        geom_basis=gb,
        receiver_oversampling=2.0,
    )
    ds = record_response_tensor(
        basis, grid, worker_factory=factory, n_workers=_N_WORKERS, store_receiver_traces=True
    )
    assert ds.control_basis is not None and ds.U_rec is not None and ds.receiver_coords is not None

    # Evaluation-only ground truth (never passed to BC!)
    an = AnalyticalOracle.flat_rectangle()
    y = np.array([0.0, 0.0])
    xs = np.linspace(-0.60, 0.60, 7)
    z_pts = np.column_stack([xs, np.zeros_like(xs)])
    r_true = np.sqrt(xs * xs + s * s)
    D_true_gamma = an.boundary_distance_matrix(ds.control_basis.dof_coords[:, :2])

    G = build_spacetime_gram(basis.gram_matrix(), ds.control_basis.G_x)
    b = build_volume_rhs(basis, ds.control_basis.b_x)

    for noise_lvl in (0.0, 1e-3):
        D_use = inject_trace_noise(ds.D, noise_lvl, seed=11).D_noisy
        U_use = inject_trace_noise(ds.U_rec, noise_lvl, seed=12).D_noisy
        fa = pick_boundary_distances_from_traces(
            D_use,
            grid.times,
            ds.control_basis.dof_coords,
            dt_s,
            G_x=ds.control_basis.G_x,
            U_rec=U_use,
            receiver_coords=ds.receiver_coords,
        )
        # Validate picked D_gamma metric properties and accuracy
        np.testing.assert_allclose(fa.D_gamma, fa.D_gamma.T, atol=1e-14)
        np.testing.assert_allclose(np.diag(fa.D_gamma), 0.0, atol=1e-14)
        mask_d = (D_true_gamma > 0.1) & (D_true_gamma < 1.4)
        d_rmse = float(np.sqrt(np.mean((fa.D_gamma[mask_d] - D_true_gamma[mask_d]) ** 2)))
        assert d_rmse < 0.06, f"First-arrival D_gamma RMSE too high ({d_rmse:.4f}) at noise={noise_lvl}"

        conn = assemble_connecting_matrix(D_use, basis, grid, quadrature="simpson")
        spec_full = check_generalized_spectrum(conn.K_tilde, G)
        est_op = estimate_operator_noise_norm(
            basis, grid, G, method="from_antisymmetric", D=D_use, n_draws=3, seed=5
        )
        alpha_floor = max(1.2 * est_op.delta_op, 1.2 * spec_full.spd_alpha_floor)
        alpha = max(1e-4, alpha_floor)

        est = BCVolumeEstimator(
            conn.K_tilde,
            G,
            b,
            basis,
            ds.control_basis,
            solver="direct",
            support_mode="centered",
            alpha_floor=spec_full.spd_alpha_floor,
        )
        lookup = BoundaryDistanceLookup.from_provider(
            fa.pts_gamma, make_first_arrival_provider(fa), is_exact_metric=False
        )
        res_bc = compute_boundary_distance_curve(
            volume_fn=est.compute_domain_volume,
            y=y,
            s=s,
            h=h,
            z_pts=z_pts,
            T=T,
            dt_s=dt_s,
            alpha=alpha,
            dist_lookup=lookup,
            xtol=3e-3,
        )
        assert not np.any(res_bc.out_of_horizon)
        rmse_tot = float(np.sqrt(np.mean((res_bc.d_hat - r_true) ** 2)))
        assert rmse_tot < 0.055, f"Oracle-free Test 1 BDF RMSE={rmse_tot:.4f} at noise={noise_lvl}"


def test_oracle_free_bdf_heterogeneous_disk_independent_reference() -> None:
    """End-to-end oracle-free BDF on heterogeneous curved disk (Test 3) with independent finer eikonal mesh."""
    T, dt_s = 0.75, 0.0125
    s, h = 0.25, 0.045
    basis = CubicBSplineBasis.from_dt_s(T, dt_s)
    grid = basis.recording_grid(substeps_per_spline=4)
    dt_fem = grid.dt_r * 0.79  # non-commensurate

    speed = make_test3_speed()
    arc = CircularArcCurve(
        center=(0.0, 0.0), radius=1.0, theta0=-2.0 * math.pi / 3.0, theta1=2.0 * math.pi / 3.0, closed=False
    )
    gb = GeometricBoundaryBasis.uniform(arc, n_xs=81, degree=1)
    factory = WaveSolverWorkerFactory(
        mesh_factory=partial(
            create_adapted_disk_with_arc_2d,
            radius=1.0,
            arc_angles=(-2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0),
            c_func=speed,
            h_scale=0.10,
            h_gamma=0.032,
            transition_width=0.20,
            mesh_order=2,
        ),
        time_config=TimeStepperConfig.suzuki4(dt=dt_fem, t_end=2.0 * T + 2.0 * dt_fem),
        solver_config=SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0),
        c=speed,
        gamma_tags=1,
        geom_basis=gb,
        receiver_oversampling=2.0,
    )
    ds = record_response_tensor(
        basis, grid, worker_factory=factory, n_workers=_N_WORKERS, store_receiver_traces=True
    )
    assert ds.control_basis is not None and ds.U_rec is not None and ds.receiver_coords is not None

    # Pick boundary travel times strictly from data (with 1e-3 noise)
    D_noisy = inject_trace_noise(ds.D, 1e-3, seed=21).D_noisy
    U_noisy = inject_trace_noise(ds.U_rec, 1e-3, seed=22).D_noisy
    fa = pick_boundary_distances_from_traces(
        D_noisy,
        grid.times,
        ds.control_basis.dof_coords,
        dt_s,
        G_x=ds.control_basis.G_x,
        U_rec=U_noisy,
        receiver_coords=ds.receiver_coords,
    )
    conn = assemble_connecting_matrix(D_noisy, basis, grid, quadrature="simpson")
    G = build_spacetime_gram(basis.gram_matrix(), ds.control_basis.G_x)
    b = build_volume_rhs(basis, ds.control_basis.b_x)
    spec_full = check_generalized_spectrum(conn.K_tilde, G)
    est_op = estimate_operator_noise_norm(
        basis, grid, G, method="from_antisymmetric", D=D_noisy, n_draws=3, seed=5
    )
    alpha = max(1e-4, 1.2 * est_op.delta_op, 1.2 * spec_full.spd_alpha_floor)

    est = BCVolumeEstimator(
        conn.K_tilde, G, b, basis, ds.control_basis, solver="direct", support_mode="centered"
    )
    lookup = BoundaryDistanceLookup.from_provider(
        fa.pts_gamma, make_first_arrival_provider(fa), is_exact_metric=False
    )
    y = np.array([1.0, 0.0])
    nu = np.array([-1.0, 0.0])
    thetas = np.linspace(-0.55, 0.55, 7)
    z_pts = np.column_stack([np.cos(thetas), np.sin(thetas)])

    # Oracle-free BDF curve + overlap diagnostics (zero oracle access!)
    vol_cache = VolumeCache()
    res_bc = compute_boundary_distance_curve(
        volume_fn=est.compute_domain_volume,
        y=y,
        s=s,
        h=h,
        z_pts=z_pts,
        T=T,
        dt_s=dt_s,
        alpha=alpha,
        dist_lookup=lookup,
        cache=vol_cache,
        xtol=3e-3,
    )
    ov_bc = compute_overlap_curve(
        volume_fn=est.compute_domain_volume,
        y=y,
        s=s,
        h=h,
        z=z_pts[-1],
        T=T,
        dt_s=dt_s,
        alpha=alpha,
        dist_lookup=lookup,
        n_samples=11,
        cache=vol_cache,
    )
    assert not np.any(res_bc.out_of_horizon)
    assert math.isfinite(ov_bc.d_isotonic_crossing)

    # Independent finer eikonal mesh for evaluation ONLY (IC-5)
    eik_bundle = create_adapted_disk_with_arc_2d(
        radius=1.0,
        arc_angles=(-2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0),
        c_func=speed,
        h_scale=0.06,
        mesh_order=2,
        comm=MPI.COMM_SELF,
    )
    sub_idx = np.linspace(0, ds.control_basis.n_xs - 1, 13).round().astype(int)
    with FEniCSxEikonalOracle(
        eik_bundle.mesh, c=speed, facet_tags=eik_bundle.facet_tags, gamma_tags=1, eikonal_degree=2
    ) as oracle:
        r_true = oracle.true_bdf(y, nu, s, z_pts, speed.c_and_grad, cut_locus_tol=5e-3)
        D_true_sub = oracle.boundary_distance_matrix(ds.control_basis.dof_coords[sub_idx, :2])

    D_pick_sub = fa.D_gamma[np.ix_(sub_idx, sub_idx)]
    mask_d = (D_true_sub > 0.08) & (D_true_sub < 1.2)
    d_gamma_rmse = float(np.sqrt(np.mean((D_pick_sub[mask_d] - D_true_sub[mask_d]) ** 2)))
    assert d_gamma_rmse < 0.04, f"Heterogeneous first-arrival D_gamma RMSE={d_gamma_rmse:.4f}"

    rmse_tot = float(np.sqrt(np.mean((res_bc.d_hat - r_true) ** 2)))
    assert rmse_tot < 0.05, f"Oracle-free Test 3 heterogeneous BDF RMSE={rmse_tot:.4f}"
    # Monotone expansion away from anchor y = (1, 0) on both sides
    assert res_bc.d_hat[3] < res_bc.d_hat[1] < res_bc.d_hat[0]
    assert res_bc.d_hat[3] < res_bc.d_hat[5] < res_bc.d_hat[6]
