"""Staged 3D tests for Hex Q2 GLL BCM acquisition, fast FFT connecting operator, 3D BDF, 3D wave speed recovery, and 3D redatuming."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
import math
import os
from pathlib import Path

from mpi4py import MPI
import numpy as np
import pytest

from bcm import (
    AffineGaussianSpeed3D,
    BCVolumeEstimator,
    BoundaryDistanceLookup,
    ConnectingLinearOperator,
    CubicBSplineBasis,
    DiscreteReceiverGrid2D,
    GeometricAcquisitionSpace,
    GeometricSurfaceBasis,
    LocalCollarPropagator,
    PlanarRectPatch,
    TraceDataset,
    WaveSolverForwardAdapter,
    WaveSolverWorkerFactory,
    assemble_connecting_matrix,
    assemble_normal_flux_operator,
    assemble_subhorizon_connecting_matrix,
    build_collar_grid,
    build_harmonic_functionals,
    build_moving_receivers_operator,
    build_point_eval_matrix,
    build_spacetime_gram,
    build_volume_rhs,
    check_blagoveshchenskii_identity,
    check_discrete_reciprocity,
    check_harmonic_functional_identity,
    compute_boundary_distance_curve,
    compute_support_mask,
    control_basis_from_dict,
    create_local_box_collar_mesh_3d,
    exact_linear_depth_distance_3d,
    factor_collar_system,
    interpolate_to_cartesian,
    make_first_arrival_provider,
    make_tau_cap,
    make_tau_union_caps,
    move_receiver_snapshot,
    move_source_snapshot,
    pick_boundary_distances_from_traces,
    project_boundary_source,
    reconstruct_coordinate_transform,
    record_response_tensor,
    recover_wave_speed,
    solve_interior_source,
    synthesize_boundary_trace,
)
from wave_solver import (
    SolverConfig,
    TimeStepperConfig,
    WaveProblem,
    WaveSolver,
    create_box_with_active_top_3d,
)

_N_WORKERS = min(8, max(1, os.cpu_count() or 1))


def test_3d_surface_basis_and_receiver_grid_properties() -> None:
    """Verify PlanarRectPatch, GeometricSurfaceBasis (Q1/Q2, H01), DiscreteReceiverGrid2D, and serialization."""
    patch = PlanarRectPatch(x_bounds=(-1.0, 2.0), y_bounds=(-0.5, 1.5), z=0.25)
    assert patch.area == pytest.approx(6.0)

    for deg in (1, 2):
        sb = GeometricSurfaceBasis(patch, n_panels_u=3, n_panels_v=2, degree=deg)
        assert sb.measure == pytest.approx(patch.area, rel=1e-12)
        G_arr = sb.G_x.toarray()
        np.testing.assert_allclose(G_arr, G_arr.T, atol=1e-15)
        K_arr = sb.K_x.toarray()
        np.testing.assert_allclose(K_arr, K_arr.T, atol=1e-15)
        # Partition of unity
        rng = np.random.default_rng(deg)
        u_q = rng.uniform(0.0, 1.0, 25)
        v_q = rng.uniform(0.0, 1.0, 25)
        Phi = sb.eval_basis(u_q, v_q).toarray()
        np.testing.assert_allclose(np.sum(Phi, axis=1), 1.0, atol=1e-13)
        # Exact coordinate & normal integrals
        bx1, bx2, bx3 = sb.coordinate_rhs()
        assert float(np.sum(bx1)) == pytest.approx(0.5 * patch.area, rel=1e-12)
        assert float(np.sum(bx2)) == pytest.approx(0.5 * patch.area, rel=1e-12)
        assert float(np.sum(bx3)) == pytest.approx(0.25 * patch.area, rel=1e-12)
        d_nu = sb.outward_normal_rhs()
        assert d_nu.shape == (3, sb.n_xs)
        np.testing.assert_allclose(d_nu[0], 0.0, atol=1e-15)
        np.testing.assert_allclose(d_nu[1], 0.0, atol=1e-15)
        np.testing.assert_allclose(d_nu[2], sb.b_x, atol=1e-14)
        # Serialization round-trip
        sb_rt = control_basis_from_dict(sb.to_dict())
        assert isinstance(sb_rt, GeometricSurfaceBasis)
        assert sb_rt.n_xs == sb.n_xs
        np.testing.assert_allclose(sb_rt.b_x, sb.b_x, atol=1e-15)
        # Receiver grid quadrature exactness for constants
        rec = DiscreteReceiverGrid2D.uniform(patch, n_u=6, n_v=4, quadrature="gauss_panel")
        Q = rec.projection_matrix(sb)
        np.testing.assert_allclose(Q @ np.ones(rec.n_receivers), sb.b_x, rtol=1e-12, atol=1e-14)

    sb_h01 = GeometricSurfaceBasis.uniform(patch, n_u=3, n_v=2, degree=1, zero_endpoints=True)
    assert sb_h01.n_xs == 6
    assert sb_h01.zero_endpoints


def test_3d_stage0_identities_and_batched_fft(tmp_path: Path) -> None:
    """Verify 3D Hex Q2 GLL reciprocity, Blagoveshchenskii, batched FFT, 3D harmonic functionals, and HDF5 archive."""
    c_fn = AffineGaussianSpeed3D(
        c0=1.0,
        grad=(0.0, 0.0, -0.35),
        lenses=((0.0, 0.0, -0.35, 0.30, -0.15),),
    )
    T = 0.50
    basis = CubicBSplineBasis.from_dt_s(T=T, dt_s=0.05)  # n_ts = 7
    grid = basis.recording_grid(substeps_per_spline=4)  # dt_r = 0.0125, n_tr = 81
    dt_fem = grid.dt_r / 2.0

    patch_g = PlanarRectPatch(x_bounds=(-0.6, 0.6), y_bounds=(-0.6, 0.6), z=0.0)
    patch_r = PlanarRectPatch(x_bounds=(-1.2, 1.2), y_bounds=(-1.2, 1.2), z=0.0)
    gb = GeometricSurfaceBasis.uniform(patch_g, n_u=5, n_v=5, degree=1)
    rec_g = DiscreteReceiverGrid2D.uniform(patch_g, n_u=8, n_v=8, quadrature="gauss_panel")
    rec_r = DiscreteReceiverGrid2D.uniform(patch_r, n_u=16, n_v=16, quadrature="gauss_panel")

    mesh_factory = partial(
        create_box_with_active_top_3d,
        x_bounds=(-1.6, 1.6),
        y_bounds=(-1.6, 1.6),
        z_bounds=(-1.0, 0.0),
        gamma_x=(-0.6, 0.6),
        gamma_y=(-0.6, 0.6),
        receiver_x=(-1.2, 1.2),
        receiver_y=(-1.2, 1.2),
        cell_type="hex",
        n=(12, 12, 5),
    )

    tc = TimeStepperConfig.rk4(dt=dt_fem, t_end=2.0 * T, n_steps=(grid.n_tr - 1) * 2)
    sc = SolverConfig(degree=2, mass_lumping=True, record_every=0, check_cfl=True)
    factory = WaveSolverWorkerFactory(
        mesh_factory=mesh_factory,
        time_config=tc,
        solver_config=sc,
        c=c_fn,
        gamma_tags=1,
        acquisition_mode="discrete_receivers",
        geom_basis=gb,
        receivers=rec_g,
        pde_form="non_divergence",
        record_normal_flux=True,
        receiver_aperture_tags=(1, 3),
        extended_receivers=rec_r,
    )

    h5_path = tmp_path / "test_3d_stage0.h5"
    ds = record_response_tensor(
        basis,
        grid,
        worker_factory=factory,
        n_workers=_N_WORKERS,
        store_receiver_traces=True,
        archive_path=h5_path,
    )
    assert ds.S_normal is not None and ds.S_normal.shape == (3, gb.n_xs, grid.n_tr)

    # HDF5 round-trip preserves 3D surface basis and 3-component S_normal
    ds_loaded = TraceDataset.load(h5_path)
    assert isinstance(ds_loaded.control_basis, GeometricSurfaceBasis)
    assert ds_loaded.S_normal is not None and ds_loaded.S_normal.shape == (3, gb.n_xs, grid.n_tr)
    np.testing.assert_allclose(ds_loaded.D, ds.D, atol=1e-15)
    np.testing.assert_allclose(ds_loaded.S_normal, ds.S_normal, atol=1e-15)

    # Reciprocity
    rec = check_discrete_reciprocity(ds.D)
    assert rec.max_rel_error < 5e-3, f"3D discrete reciprocity error too high: {rec.max_rel_error:.3e}"

    # Dense connecting matrix & batched-matmul FFT equivalence
    conn = assemble_connecting_matrix(ds.D, basis, grid, quadrature="simpson")
    op_fft = ConnectingLinearOperator(ds.D, basis, grid, quadrature="simpson")
    v_test = np.random.default_rng(3).standard_normal(conn.size)
    err_fft = float(np.linalg.norm(op_fft @ v_test - conn.K_tilde @ v_test) / np.linalg.norm(conn.K_tilde @ v_test))
    assert err_fft < 1e-13, f"Batched-matmul FFT operator mismatch: {err_fft:.3e}"

    # Blagoveshchenskii + 3D Proposition 6 harmonic functional identities (1, x1, x2, x3)
    adapter, acq = factory()
    try:
        blag = check_blagoveshchenskii_identity(
            adapter, acq, basis, conn.K_tilde, grid=grid, n_trials=2, seed=4
        )
        assert blag.max_rel_error < 5e-3, f"3D Blagoveshchenskii error {blag.max_rel_error:.3e}"

        funcs = build_harmonic_functionals(acq, ds, quadrature="simpson")
        assert funcs.gdim == 3 and funcs.q_x3 is not None
        h_rep = check_harmonic_functional_identity(
            adapter, acq, ds, funcs, n_trials=2, rng=5
        )
        assert h_rep.rel_errors_x3 is not None
        assert h_rep.max_rel_error < 2e-2, f"3D harmonic functional error {h_rep.max_rel_error:.3e}"
    finally:
        adapter.close()

    # Exact slab-Schur equivalence against per-mask direct Cholesky (and BCVolumeEstimator.prepare_slab)
    G = build_spacetime_gram(basis.gram_matrix(), gb.G_x)
    y_test = np.array([[0.0, 0.0, 0.0], [0.25, -0.25, 0.0], [-0.25, 0.25, 0.0]])
    s_test = np.array([0.15, 0.25])
    dist_euc = lambda a, pts: np.linalg.norm(pts - a[None, :], axis=1)

    ct_schur = reconstruct_coordinate_transform(
        gb, ds, conn.K_tilde, G, funcs, dist_euc, y_test, s_test, h=0.10, alpha=1e-4,
        n_workers=2, use_slab_schur=True,
    )
    ct_ref = reconstruct_coordinate_transform(
        gb, ds, conn.K_tilde, G, funcs, dist_euc, y_test, s_test, h=0.10, alpha=1e-4,
        n_workers=1, use_slab_schur=False,
    )
    assert ct_schur.solve_info["used_slab_schur"] is True
    assert ct_ref.solve_info["used_slab_schur"] is False
    np.testing.assert_allclose(ct_schur.volumes, ct_ref.volumes, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(ct_schur.coords, ct_ref.coords, rtol=1e-10, atol=1e-12)

    # Verify BCVolumeEstimator.prepare_slab exact equivalence (s=0.25 >= min_active_tau=0.20)
    est_a = BCVolumeEstimator(conn.K_tilde, G, funcs.q_one, basis, gb, solver="direct", support_mode="nodal")
    est_b = BCVolumeEstimator(conn.K_tilde, G, funcs.q_one, basis, gb, solver="direct", support_mode="nodal")
    est_a.prepare_slab(0.25, 1e-4)
    d_y = lambda x: np.linalg.norm(x.T - y_test[0], axis=1)
    d_z = lambda x: np.linalg.norm(x.T - y_test[1], axis=1)
    tau_u = make_tau_union_caps(y_test[0], 0.25, 0.10, y_test[1], 0.25, d_y, d_z, T)
    v_a = est_a.compute_domain_volume(tau_u, 1e-4)
    v_b = est_b.compute_domain_volume(tau_u, 1e-4)
    assert est_a.n_slab_schur_solves >= 1
    assert abs(v_a - v_b) <= 1e-10 * max(1.0, abs(v_b))


def test_3d_oracle_free_bdf_and_wavespeed_recovery() -> None:
    """End-to-end 3D oracle-free BDF reconstruction and 3D Proposition 6 wave speed recovery on a 3D box."""
    T, dt_s = 0.70, 0.035  # 20 intervals, n_ts = 17
    basis = CubicBSplineBasis.from_dt_s(T=T, dt_s=dt_s)
    grid = basis.recording_grid(substeps_per_spline=4)  # dt_r = 0.00875, n_tr = 161
    dt_fem = grid.dt_r / 2.0

    patch_g = PlanarRectPatch(x_bounds=(-1.0, 1.0), y_bounds=(-1.0, 1.0), z=0.0)
    patch_r = PlanarRectPatch(x_bounds=(-1.7, 1.7), y_bounds=(-1.7, 1.7), z=0.0)
    gb = GeometricSurfaceBasis.uniform(patch_g, n_u=9, n_v=9, degree=1)  # 81 sources, h_x=0.25
    rec_g = DiscreteReceiverGrid2D.uniform(patch_g, n_u=16, n_v=16, quadrature="gauss_panel")
    rec_r = DiscreteReceiverGrid2D.uniform(patch_r, n_u=24, n_v=24, quadrature="gauss_panel")

    # Constant c = 1.0 gives exact analytical 3D ground truth for both BDF and Phi_c(y, s)
    c_true = 1.0
    mesh_factory = partial(
        create_box_with_active_top_3d,
        x_bounds=(-2.1, 2.1),
        y_bounds=(-2.1, 2.1),
        z_bounds=(-1.0, 0.0),
        gamma_x=(-1.0, 1.0),
        gamma_y=(-1.0, 1.0),
        receiver_x=(-1.7, 1.7),
        receiver_y=(-1.7, 1.7),
        cell_type="hex",
        n=(16, 16, 6),
    )
    tc = TimeStepperConfig.central_difference(dt=dt_fem, t_end=2.0 * T, n_steps=(grid.n_tr - 1) * 2)
    sc = SolverConfig(degree=2, mass_lumping=True, record_every=0, check_cfl=True)
    factory = WaveSolverWorkerFactory(
        mesh_factory=mesh_factory,
        time_config=tc,
        solver_config=sc,
        c=c_true,
        gamma_tags=1,
        acquisition_mode="discrete_receivers",
        geom_basis=gb,
        receivers=rec_g,
        pde_form="non_divergence",
        record_normal_flux=True,
        receiver_aperture_tags=(1, 3),
        extended_receivers=rec_r,
    )

    ds = record_response_tensor(
        basis, grid, worker_factory=factory, n_workers=_N_WORKERS, store_receiver_traces=True
    )
    assert ds.U_rec is not None and ds.receiver_coords is not None

    # 1. Oracle-free 3D first-arrival boundary distance picking
    fa = pick_boundary_distances_from_traces(
        ds.D,
        grid.times,
        gb.dof_coords,
        dt_s,
        G_x=gb.G_x,
        U_rec=ds.U_rec,
        receiver_coords=ds.receiver_coords,
    )
    assert fa.pts_gamma.shape == (gb.n_xs, 3)
    D_true = np.linalg.norm(gb.dof_coords[:, None, :] - gb.dof_coords[None, :, :], axis=2) / c_true
    mask_d = (D_true > 0.35) & (D_true < 1.2)
    fa_rmse = float(np.sqrt(np.mean((fa.D_gamma[mask_d] - D_true[mask_d]) ** 2)))
    assert fa_rmse < 0.08, f"3D first-arrival D_gamma RMSE too high: {fa_rmse:.4f}"

    conn = assemble_connecting_matrix(ds.D, basis, grid, quadrature="simpson")
    G = build_spacetime_gram(basis.gram_matrix(), gb.G_x)
    b = build_volume_rhs(basis, gb.b_x)

    # 2. Oracle-free 3D BDF curve along an x-transect on Gamma (y_2 = 0, z = 0)
    s_bdf, h_bdf, alpha_bdf = 0.24, 0.08, 1e-4
    y_anchor = np.array([0.0, 0.0, 0.0])
    xs_bdf = np.linspace(-0.50, 0.50, 5)
    z_pts = np.column_stack([xs_bdf, np.zeros_like(xs_bdf), np.zeros_like(xs_bdf)])
    d_true_bdf = np.sqrt(xs_bdf * xs_bdf + (s_bdf + 0.5 * h_bdf) ** 2) / c_true

    est = BCVolumeEstimator(conn.K_tilde, G, b, basis, gb, solver="direct", support_mode="centered")
    lookup = BoundaryDistanceLookup.from_provider(
        fa.pts_gamma, make_first_arrival_provider(fa), is_exact_metric=False
    )
    assert lookup.gdim == 3
    res_bdf = compute_boundary_distance_curve(
        est.compute_domain_volume,
        y=y_anchor,
        s=s_bdf,
        h=h_bdf,
        z_pts=z_pts,
        T=T,
        dt_s=dt_s,
        alpha=alpha_bdf,
        dist_lookup=lookup,
        xtol=4e-3,
    )
    assert not np.any(res_bdf.out_of_horizon)
    assert est.n_slab_schur_solves > 0
    bdf_rmse = float(np.sqrt(np.mean((res_bdf.d_hat - d_true_bdf) ** 2)))
    assert bdf_rmse < 0.07, f"3D oracle-free BDF RMSE too high: {bdf_rmse:.4f}"

    # 3. End-to-end 3D Proposition 6 coordinate transform + 3D wave speed recovery
    funcs = build_harmonic_functionals(gb, ds, quadrature="simpson")
    # Place rays on control nodes inside [-0.25, 0.25]^2 (as in demo_wavespeed_halfspace.py)
    ys_1d = np.array([-0.25, 0.0, 0.25], dtype=np.float64)
    YX, YY = np.meshgrid(ys_1d, ys_1d, indexing="ij")
    y_rays = np.column_stack([YX.ravel(), YY.ravel(), np.zeros(YX.size)])  # (9, 3)
    s_grid = np.linspace(0.14, 0.46, 8)
    ct = reconstruct_coordinate_transform(
        gb,
        ds,
        conn.K_tilde,
        G,
        funcs,
        lookup,
        y_rays,
        s_grid,
        h=0.10,
        alpha=1e-4,
        support_mode="nodal",
        n_workers=4,
        use_slab_schur=True,
    )
    assert ct.coords.shape == (9, 8, 3)
    assert ct.solve_info["used_slab_schur"] is True

    # Exact Phi_c(y, s_eff) = (y_x, y_y, -s_eff) for c = 1
    phi_true = np.empty_like(ct.coords)
    phi_true[:, :, 0] = y_rays[:, 0:1]
    phi_true[:, :, 1] = y_rays[:, 1:2]
    phi_true[:, :, 2] = -ct.s_eff[None, :]
    valid_ct = ct.valid_mask
    assert int(np.sum(valid_ct)) >= 50
    phi_rmse = float(np.sqrt(np.mean(np.sum((ct.coords[valid_ct] - phi_true[valid_ct]) ** 2, axis=1))))
    assert phi_rmse < 0.08, f"3D coordinate transform RMSE too high: {phi_rmse:.4f}"

    ws = recover_wave_speed(ct, y_grid_shape=(3, 3), mask_jacobian_folds=True)
    assert ws.c_hat.shape == (9, 8)
    c_vals = ws.c_hat[ws.valid_mask]
    c_rmse = float(np.sqrt(np.mean((c_vals - c_true) ** 2)))
    assert c_rmse < 0.12, f"3D recovered wave speed RMSE too high: {c_rmse:.4f}"

    # Verify 3D Cartesian interpolation
    grid_c = interpolate_to_cartesian(
        ws,
        np.linspace(-0.2, 0.2, 3),
        np.linspace(-0.2, 0.2, 3),
        np.linspace(-0.4, -0.25, 3),
    )
    assert grid_c.shape == (3, 3, 3)
    assert np.any(np.isfinite(grid_c))


def test_3d_redatuming_collar_and_step1() -> None:
    """Verify 3D CollarGrid, exact_linear_depth_distance_3d, local 3D box mesh, LocalCollarPropagator, and Step 1."""
    c_speed = AffineGaussianSpeed3D(c0=1.0, grad=(0.0, 0.0, -1.0), lenses=())
    r = 0.35
    gx, gy = (-0.8, 0.8), (-0.8, 0.8)

    xs = np.linspace(-0.4, 0.4, 5)
    ys = np.linspace(-0.4, 0.4, 5)
    zs = np.linspace(-0.35, -0.05, 4)
    collar = build_collar_grid(
        r=r,
        c=c_speed,
        pde_form="divergence",
        x_coords=xs,
        y_coords=ys,
        z_coords=zs,
        distance_fn=lambda p: exact_linear_depth_distance_3d(p, gx, gy, c0=1.0, slope=1.0),
    )
    assert collar.gdim == 3
    assert collar.grid_shape == (4, 5, 5)
    assert collar.n_points == 100

    # Verify exact vertical geodesic formula inside patch
    d_check = exact_linear_depth_distance_3d(
        np.array([[0.0, 0.0, -0.30]]), gx, gy, c0=1.0, slope=1.0
    )[0]
    assert d_check == pytest.approx(math.log(1.30), rel=1e-12)

    T, dt_s = 0.70, 0.07
    basis = CubicBSplineBasis.from_dt_s(T=T, dt_s=dt_s)
    patch = PlanarRectPatch(x_bounds=gx, y_bounds=gy, z=0.0)
    gb = GeometricSurfaceBasis.uniform(patch, n_u=4, n_v=4, degree=1)

    bundle_loc = create_local_box_collar_mesh_3d(
        x_bounds_full=(-1.5, 1.5),
        y_bounds_full=(-1.5, 1.5),
        z_bounds_full=(-1.0, 0.0),
        gamma_x=gx,
        gamma_y=gy,
        r=r,
        c_func=c_speed,
        cell_type="hex",
        n=(10, 10, 5),
        slope_linear=1.0,
        comm=MPI.COMM_SELF,
    )
    assert float(np.min(bundle_loc.mesh.geometry.x[:, 2])) > -1.0 + 1e-6

    tc_loc = TimeStepperConfig.central_difference(dt=dt_s / 8.0, t_end=r + dt_s)
    sc = SolverConfig(degree=2, mass_lumping=True, record_every=0, check_cfl=True)
    prob_loc = WaveProblem(mesh=bundle_loc.mesh, c=c_speed, pde_form="divergence")

    with WaveSolver(prob_loc, tc_loc, sc) as s_loc:
        s_loc.assemble()
        ad_loc = WaveSolverForwardAdapter(s_loc)
        acq_loc = GeometricAcquisitionSpace.build(
            bundle_loc.mesh, s_loc.V, gb, facet_tags=bundle_loc.facet_tags, gamma_tags=1
        )
        E_loc = build_point_eval_matrix(bundle_loc.mesh, s_loc.V, collar.points)
        local_prop = LocalCollarPropagator.precompute(ad_loc, acq_loc.C_src, E_loc, basis, r=r)
        assert local_prop.U_loc.shape == (gb.n_xs, local_prop.n_r + 1, collar.n_points)

        # Verify linear superposition exactness on Omega_loc
        rng = np.random.default_rng(7)
        h_mat = np.zeros((basis.n_ts, gb.n_xs), dtype=np.float64)
        active = compute_support_mask(basis, gb, r)
        h_flat = h_mat.reshape(-1)
        h_flat[active] = rng.standard_normal(active.size)
        u_fast = local_prop.evaluate(h_mat, tau=T, basis=basis)
        u_direct = E_loc @ ad_loc.run_control_to_T(h_flat, basis, acq_loc.C_src)
        rel_err = float(np.linalg.norm(u_fast - u_direct) / np.linalg.norm(u_direct))
        assert rel_err < 1e-11, f"3D LocalCollarPropagator superposition err={rel_err:.3e}"

        # Verify project_boundary_source & point_indices-restricted L_tensor smoke check
        f_coeffs = project_boundary_source(
            g_t=lambda t: math.exp(-((t - 0.2) / 0.1) ** 2),
            s_x=lambda pts: np.exp(-(pts[:, 0] ** 2 + pts[:, 1] ** 2) / 0.15),
            basis=basis,
            control_space=gb,
        )
        assert f_coeffs.shape == (basis.n_ts, gb.n_xs)
        K_dummy = np.eye(basis.n_ts * gb.n_xs, dtype=np.float64)
        G_T = build_spacetime_gram(basis.gram_matrix(), gb.G_x)
        sub_pts = np.array([0, 10, 50, 99], dtype=np.int64)
        L_full = build_moving_receivers_operator(
            K_dummy, G_T, active, local_prop, 1e-3, basis_T=basis, use_exact_local_for_early_times=True
        )
        L_sub = build_moving_receivers_operator(
            K_dummy,
            G_T,
            active,
            local_prop,
            1e-3,
            basis_T=basis,
            use_exact_local_for_early_times=True,
            point_indices=sub_pts,
        )
        np.testing.assert_allclose(L_sub, L_full[:, :, sub_pts], atol=1e-15)
        u_snap, _ = move_receiver_snapshot(
            f_coeffs, basis.n_intervals, K_dummy, G_T, active, local_prop, 1e-3, basis_T=basis
        )
        assert u_snap.shape == (collar.n_points,)


def _make_3d_local_collar_worker(
    gx: tuple[float, float],
    gy: tuple[float, float],
    r: float,
    dt_s: float,
    c_speed: AffineGaussianSpeed3D,
    gb: GeometricSurfaceBasis,
    collar_points: np.ndarray,
) -> tuple[WaveSolverForwardAdapter, object, object]:
    bundle_loc = create_local_box_collar_mesh_3d(
        x_bounds_full=(-1.8, 1.8),
        y_bounds_full=(-1.8, 1.8),
        z_bounds_full=(-1.0, 0.0),
        gamma_x=gx,
        gamma_y=gy,
        r=r,
        c_func=c_speed,
        cell_type="hex",
        n=(12, 12, 6),
        z_loc=-0.72,
        slope_linear=1.0,
        comm=MPI.COMM_SELF,
    )
    tc_loc = TimeStepperConfig.central_difference(dt=dt_s / 8.0, t_end=r + dt_s)
    sc = SolverConfig(degree=2, mass_lumping=True, record_every=0, check_cfl=True)
    prob_loc = WaveProblem(mesh=bundle_loc.mesh, c=c_speed, pde_form="divergence")
    s_loc = WaveSolver(prob_loc, tc_loc, sc)
    s_loc.assemble()
    ad_loc = WaveSolverForwardAdapter(s_loc)
    acq_loc = GeometricAcquisitionSpace.build(
        bundle_loc.mesh, s_loc.V, gb, facet_tags=bundle_loc.facet_tags, gamma_tags=1
    )
    E_loc = build_point_eval_matrix(bundle_loc.mesh, s_loc.V, collar_points)
    return ad_loc, acq_loc.C_src, E_loc


def test_3d_redatuming_step1_and_step2_end_to_end() -> None:
    """Verify parallel LocalCollarPropagator, 3D Step 1 (Moving Receivers), and 3D Step 2 (Moving Sources)."""
    c_speed = AffineGaussianSpeed3D(c0=1.0, grad=(0.0, 0.0, -1.0), lenses=())
    T, dt_s, r = 1.40, 0.07, 0.35
    N_T = round(T / dt_s)  # 20
    N_half = N_T // 2  # 10
    gx, gy = (-1.4, 1.4), (-1.4, 1.4)

    basis_T = CubicBSplineBasis.from_dt_s(T=T, dt_s=dt_s, right_unclamped=0)
    grid_T = basis_T.recording_grid(substeps_per_spline=4)
    dt_fem_full = grid_T.dt_r / 2.0

    patch = PlanarRectPatch(x_bounds=gx, y_bounds=gy, z=0.0)
    gb = GeometricSurfaceBasis.uniform(patch, n_u=6, n_v=6, degree=1)  # 36 sources
    rec_g = DiscreteReceiverGrid2D.uniform(patch, n_u=16, n_v=16, quadrature="gauss_panel")

    xs = np.linspace(-0.6, 0.6, 7)
    ys = np.linspace(-0.6, 0.6, 7)
    zs = np.linspace(-0.34, -0.04, 5)
    collar = build_collar_grid(
        r=r,
        c=c_speed,
        pde_form="divergence",
        x_coords=xs,
        y_coords=ys,
        z_coords=zs,
        distance_fn=lambda p: exact_linear_depth_distance_3d(p, gx, gy, c0=1.0, slope=1.0),
    )

    mesh_full_factory = partial(
        create_box_with_active_top_3d,
        x_bounds=(-1.8, 1.8),
        y_bounds=(-1.8, 1.8),
        z_bounds=(-1.0, 0.0),
        gamma_x=gx,
        gamma_y=gy,
        cell_type="hex",
        n=(14, 14, 7),
    )
    tc_full = TimeStepperConfig.central_difference(
        dt=dt_fem_full, t_end=2.0 * T, n_steps=(grid_T.n_tr - 1) * 2
    )
    sc = SolverConfig(degree=2, mass_lumping=True, record_every=0, check_cfl=True)
    fac_full = WaveSolverWorkerFactory(
        mesh_factory=mesh_full_factory,
        time_config=tc_full,
        solver_config=sc,
        c=c_speed,
        gamma_tags=1,
        acquisition_mode="discrete_receivers",
        geom_basis=gb,
        receivers=rec_g,
        pde_form="divergence",
    )
    ds = record_response_tensor(basis_T, grid_T, worker_factory=fac_full, n_workers=_N_WORKERS)
    D_sym = 0.5 * (ds.D + np.transpose(ds.D, (1, 0, 2)))
    conn_T = assemble_connecting_matrix(D_sym, basis_T, grid_T, quadrature="simpson")
    G_T = build_spacetime_gram(basis_T.gram_matrix(), gb.G_x)
    active_T = compute_support_mask(basis_T, gb, r)

    ds_sym = replace(ds, D=D_sym)
    conn_half, basis_half, _ = assemble_subhorizon_connecting_matrix(
        ds_sym, T_sub=0.5 * T, right_unclamped=0, quadrature="simpson"
    )
    G_half = build_spacetime_gram(basis_half.gram_matrix(), gb.G_x)
    active_half = compute_support_mask(basis_half, gb, r)

    # Parallel LocalCollarPropagator matches serial to machine precision
    loc_worker = partial(_make_3d_local_collar_worker, gx, gy, r, dt_s, c_speed, gb, collar.points)
    prop_par = LocalCollarPropagator.precompute_parallel(loc_worker, basis_T, r=r, n_workers=2)
    prop_ser = LocalCollarPropagator.precompute_parallel(loc_worker, basis_T, r=r, n_workers=1)
    np.testing.assert_allclose(prop_par.U_loc, prop_ser.U_loc, atol=1e-13, rtol=1e-12)

    # Full-domain oracle solver (evaluation only)
    ad_full, acq_full = fac_full()
    try:
        E_full = build_point_eval_matrix(ad_full.solver.problem.mesh, ad_full.solver.V, collar.points)

        # ---- Step 1: Moving Receivers (L) at t = 1.12 (after bottom-wall reflection!) ----
        f_coeffs = project_boundary_source(
            g_t=lambda t: math.exp(-((t - 0.25) / 0.12) ** 2),
            s_x=lambda pts: np.exp(-(pts[:, 0] ** 2 + pts[:, 1] ** 2) / 0.12),
            basis=basis_T,
            control_space=gb,
        )
        u_ref_all = np.zeros((N_T + 1, collar.n_points), dtype=np.float64)
        CT_full = acq_full.C_src.T.tocsr()
        n_owned = ad_full.solver.V.dofmap.index_map.size_local

        def _rhs_f(t_val: float, out_vec: object) -> bool:
            idx_a, vals_a = basis_T.eval_active(t_val)
            if idx_a.size == 0:
                return False
            with out_vec.localForm() as loc:  # type: ignore[attr-defined]
                loc.array[:n_owned] = CT_full @ (vals_a @ f_coeffs[idx_a, :])
            return True

        ad_full.solver.solve_with_rhs_callable(
            _rhs_f,
            n_steps=N_T * 8,
            record_every=8,
            on_record=lambda k, _t, u: u_ref_all.__setitem__(k, E_full @ u),
            zero_initial_conditions=True,
        )
        fac_T = factor_collar_system(conn_T.K_tilde, G_T, active_T, 2e-4)
        l_eval = round(1.12 / dt_s)
        u_rec, _ = move_receiver_snapshot(
            f_coeffs, l_eval, conn_T.K_tilde, G_T, active_T, prop_par, 2e-4, basis_T=basis_T, factor=fac_T
        )
        u_ref = u_ref_all[l_eval]
        corr_s1 = collar.inner_product(u_rec, u_ref) / (collar.norm(u_rec) * collar.norm(u_ref))
        assert corr_s1 > 0.85, f"3D Step 1 Moving Receivers correlation too low: {corr_s1:.4f}"

        # ---- Step 2: Moving Sources (L_cal) ----
        L_tensor = build_moving_receivers_operator(
            conn_T.K_tilde, G_T, active_T, prop_par, 3e-4,
            basis_T=basis_T, use_exact_local_for_early_times=True,
        )
        g_t = lambda t: math.exp(-((t - 0.16) / 0.08) ** 2) if t > 0.0 else 0.0
        s_x = lambda x: np.exp(-(x[0] ** 2 + x[1] ** 2 + (x[2] + 0.18) ** 2) / (0.16 ** 2))
        t_grid_T = np.linspace(0.0, T, N_T + 1)
        oracle_s2 = solve_interior_source(
            ad_full, t_grid_T, g_t=g_t, s_x=s_x, C=acq_full.C_rec, E_collar=E_full, return_final_u=False
        )
        assert oracle_s2.W_gamma is not None and oracle_s2.W_collar is not None

        s_col = np.exp(
            -(collar.points[:, 0] ** 2 + collar.points[:, 1] ** 2 + (collar.points[:, 2] + 0.18) ** 2)
            / (0.16 ** 2)
        )
        F_vals = np.array([g_t(float(t)) for t in t_grid_T], dtype=np.float64)[:, None] * s_col[None, :]
        W_spatial_F, _ = synthesize_boundary_trace(F_vals, L_tensor, collar, gb.G_x, basis_T)
        W_gamma_syn = gb.G_x @ W_spatial_F.T
        w_syn = W_gamma_syn[:, : N_half + 1]
        w_ref_g = oracle_s2.W_gamma[:, : N_half + 1]
        corr_eq40 = float(np.sum(w_syn * w_ref_g) / (np.linalg.norm(w_syn) * np.linalg.norm(w_ref_g)))
        assert corr_eq40 > 0.90, f"3D Eq. (40) synthesized boundary trace correlation too low: {corr_eq40:.4f}"

        fac_half = factor_collar_system(conn_half.K_tilde, G_half, active_half, 3e-4)
        l_s2 = round(0.42 / dt_s)
        w_rec, _ = move_source_snapshot(
            F_vals,
            l_s2,
            L_tensor,
            collar,
            conn_half.K_tilde,
            G_half,
            gb.G_x,
            active_half,
            prop_par,
            3e-4,
            basis_T=basis_T,
            basis_half=basis_half,
            factor_half=fac_half,
            W_spatial_F=W_spatial_F,
        )
        w_ref = oracle_s2.W_collar[:, l_s2]
        corr_s2 = collar.inner_product(w_rec, w_ref) / (collar.norm(w_rec) * collar.norm(w_ref))
        assert corr_s2 > 0.80, f"3D Step 2 Moving Sources correlation too low: {corr_s2:.4f}"
    finally:
        ad_full.close()
