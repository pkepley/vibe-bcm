"""Tests for Investigation 3b: true discrete-receiver pointwise normal-flux D-to-N acquisition."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import pytest

from bcm import (
    BSplineBasis,
    CircularArcCurve,
    DiscreteReceiverArray,
    GeometricBoundaryBasis,
    LineSegmentCurve,
    TraceDataset,
    WaveSolverWorkerFactory,
    assemble_connecting_matrix,
    build_harmonic_functionals,
    build_volume_rhs_from_dataset,
    check_blagoveshchenskii_identity,
    check_discrete_reciprocity,
    check_harmonic_functional_identity,
    check_volume_functional_identity,
    create_adapted_rectangle_with_active_top_2d,
    inject_dataset_noise,
    make_halfspace_paper_speed,
    make_two_lens_speed,
    pick_boundary_distances_from_traces,
    record_response_tensor,
)
from wave_solver import BoundaryRefinementSpec, SolverConfig, TimeStepperConfig
from wave_solver.meshing import compute_cell_midpoints, compute_cell_sizes, create_adapted_disk_2d


def test_boundary_refinement_spec_supersamples_near_receivers() -> None:
    """Verify BoundaryRefinementSpec refines FEM edges near receivers while keeping bulk coarse."""
    from mpi4py import MPI

    curve = CircularArcCurve(center=(0.0, 0.0), radius=1.0, closed=True)
    rec = DiscreteReceiverArray.uniform(curve, n_receivers=64, quadrature="gauss_panel")
    spec = BoundaryRefinementSpec.from_panel_width(
        rec.coords, h_panel=0.15, elements_per_panel=2.5, transition_width=0.25
    )
    b_coarse = create_adapted_disk_2d(
        center=(0.0, 0.0), radius=1.0, c_func=1.0, h_scale=0.18, h_min=0.12, h_max=0.22,
        comm=MPI.COMM_SELF, mesh_order=2,
    )
    b_ref = create_adapted_disk_2d(
        center=(0.0, 0.0), radius=1.0, c_func=1.0, h_scale=0.18, h_min=0.12, h_max=0.22,
        comm=MPI.COMM_SELF, mesh_order=2, boundary_refinement=spec,
    )
    mids = compute_cell_midpoints(b_ref.mesh)
    sizes = compute_cell_sizes(b_ref.mesh)
    radii = np.hypot(mids[0], mids[1])
    h_near_bdy = float(np.median(sizes[radii > 0.90]))
    h_interior = float(np.median(sizes[radii < 0.45]))
    assert b_ref.mesh.topology.index_map(2).size_local > b_coarse.mesh.topology.index_map(2).size_local
    assert h_near_bdy < 0.6 * h_interior
    assert h_near_bdy < 1.2 * spec.h_target


def _const_one(x: np.ndarray) -> np.ndarray:
    return np.ones(x.shape[1], dtype=np.float64)


def test_direct_gradient_operator_exact_on_polynomials() -> None:
    """Verify assemble_dirichlet_direct_flux_matrix reproduces exact -nu . grad u on curved P2 disk."""
    curve = CircularArcCurve(center=(0.0, 0.0), radius=1.0, closed=True)
    gb = GeometricBoundaryBasis(curve, n_panels=12, degree=1)
    mesh_fn = partial(
        create_adapted_disk_2d,
        center=(0.0, 0.0),
        radius=1.0,
        c_func=_const_one,
        h_scale=0.14,
        h_min=0.12,
        h_max=0.16,
        mesh_order=2,
    )
    tc = TimeStepperConfig.suzuki4(dt=0.01, t_end=0.1)
    sc = SolverConfig(degree=2)
    fac = WaveSolverWorkerFactory(
        mesh_factory=mesh_fn,
        time_config=tc,
        solver_config=sc,
        c=1.0,
        gamma_tags=1,
        acquisition_mode="discrete_receivers",
        geom_basis=gb,
        receiver_oversampling=4.0,
        receiver_quadrature="gauss_panel",
        pde_form="non_divergence",
        bc_type="dirichlet",
        dirichlet_flux_mode="direct_gradient",
    )
    ad, sp_acq = fac()
    try:
        assert ad.E_dnu_gamma is not None
        coords = ad.solver.V.tabulate_dof_coordinates()
        rec_c = sp_acq.receivers.coords
        rec_nu = sp_acq.receivers.outward_normals

        # Linear u = 2*x1 - 3*x2 -> -nu . grad u = -(2*nu1 - 3*nu2) (machine exact)
        u_lin = 2.0 * coords[:, 0] - 3.0 * coords[:, 1]
        g_lin = ad.E_dnu_gamma @ u_lin
        g_lin_ex = -(2.0 * rec_nu[:, 0] - 3.0 * rec_nu[:, 1])
        np.testing.assert_allclose(g_lin, g_lin_ex, atol=1e-12)

        # Quadratic u = 0.5*(x1^2 + x2^2) -> -nu . grad u = -r = -1 on unit circle (up to P2 curved sagitta)
        u_quad = 0.5 * (coords[:, 0] ** 2 + coords[:, 1] ** 2)
        g_quad = ad.E_dnu_gamma @ u_quad
        g_quad_ex = -(rec_c[:, 0] * rec_nu[:, 0] + rec_c[:, 1] * rec_nu[:, 1])
        np.testing.assert_allclose(g_quad, g_quad_ex, atol=5e-3)
    finally:
        ad.close()


@pytest.mark.parametrize("pde_form", ["non_divergence", "divergence"])
def test_stage0_dton_consistent_flux_curved_disk(pde_form: str, tmp_path: Path) -> None:
    """Verify Stage 0 identities, U_rec archiving, and blind picking for consistent_flux D-to-N."""
    T = 0.60
    basis = BSplineBasis.from_dt_s(T, 0.03, degree=4)
    grid = basis.recording_grid(substeps_per_spline=6)
    c_fn = make_two_lens_speed()
    curve = CircularArcCurve(center=(0.0, 0.0), radius=1.0, closed=True)
    gb = GeometricBoundaryBasis(curve, n_panels=16, degree=1)
    mesh_fn = partial(
        create_adapted_disk_2d,
        center=(0.0, 0.0),
        radius=1.0,
        c_func=c_fn,
        h_scale=0.11,
        h_min=0.07,
        h_max=0.14,
        mesh_order=2,
    )
    tc = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T)
    sc = SolverConfig(degree=2)

    fac = WaveSolverWorkerFactory(
        mesh_factory=mesh_fn,
        time_config=tc,
        solver_config=sc,
        c=c_fn,
        gamma_tags=1,
        acquisition_mode="discrete_receivers",
        geom_basis=gb,
        receiver_oversampling=16.0,
        receiver_quadrature="gauss_panel",
        pde_form=pde_form,
        bc_type="dirichlet",
        dirichlet_flux_mode="consistent_flux",
    )
    archive = tmp_path / f"dton_cflux_{pde_form}.h5"
    ds = record_response_tensor(
        basis,
        grid,
        worker_factory=fac,
        n_workers=2,
        store_receiver_traces=True,
        archive_path=archive,
    )
    assert ds.U_rec is not None
    assert ds.U_rec.shape == (256, 16, grid.n_tr)
    assert ds.receiver_coords is not None and ds.receiver_coords.shape[0] == 256
    assert ds.metadata["data_provenance"]["dirichlet_flux_mode"] == "consistent_flux"

    # Verify HDF5 round-trip preserves U_rec and metadata
    ds_loaded = TraceDataset.load(archive)
    assert ds_loaded.U_rec is not None
    np.testing.assert_allclose(ds_loaded.U_rec, ds.U_rec, atol=1e-15)
    assert ds_loaded.spline_degree == 4

    conn = assemble_connecting_matrix(ds.D, ds.basis, ds.grid, quadrature="simpson")
    assert conn.asymmetry_rel < 5e-3

    ad, sp_chk = fac()
    try:
        blag = check_blagoveshchenskii_identity(
            ad, sp_chk, ds.basis, conn.K_tilde, grid=ds.grid, n_trials=2, seed=0
        )
        assert blag.max_rel_error < 5e-3

        if pde_form == "non_divergence":
            funcs = build_harmonic_functionals(sp_chk, ds, quadrature="simpson")
            harm = check_harmonic_functional_identity(ad, sp_chk, ds, funcs, rng=0, n_trials=2)
            assert harm.max_rel_error < 2e-3

            # Verify D is algebraically Q_rec @ U_rec (true 3b discrete-receiver contract)
            D_reproj = np.einsum("km,mjn->kjn", sp_chk.Q_rec.toarray(), ds.U_rec)
            D_reproj[:, :, 0] = 0.0
            np.testing.assert_allclose(ds.D, D_reproj, rtol=1e-12, atol=1e-12)
        else:
            q_one = build_volume_rhs_from_dataset(ds, quadrature="simpson")
            vol = check_volume_functional_identity(ad, sp_chk, ds, q_one, rng=0, n_trials=2)
            assert vol.max_rel_error < 1e-3
    finally:
        ad.close()

    # Verify blind first-arrival picker works cleanly on both clean and noisy pointwise U_rec
    fa_clean = pick_boundary_distances_from_traces(
        ds.D,
        ds.grid.times,
        ds.dof_coords,
        ds.dt_s,
        G_x=ds.G_x,
        U_rec=ds.U_rec,
        receiver_coords=ds.receiver_coords,
        bc_type="dirichlet",
        spline_degree=ds.spline_degree,
    )
    assert np.all(np.isfinite(fa_clean.D_gamma))
    np.testing.assert_allclose(fa_clean.D_gamma, fa_clean.D_gamma.T, atol=1e-14)
    np.testing.assert_allclose(np.diag(fa_clean.D_gamma), 0.0, atol=1e-14)

    ds_noisy, _ = inject_dataset_noise(ds, noise_level_rel=1e-3, seed=0)
    fa_noisy = pick_boundary_distances_from_traces(
        ds_noisy.D,
        ds_noisy.grid.times,
        ds_noisy.dof_coords,
        ds_noisy.dt_s,
        G_x=ds_noisy.G_x,
        U_rec=ds_noisy.U_rec,
        receiver_coords=ds_noisy.receiver_coords,
        bc_type="dirichlet",
        spline_degree=ds_noisy.spline_degree,
    )
    assert np.all(np.isfinite(fa_noisy.D_gamma))


def test_stage0_dton_consistent_flux_extended_aperture_rectangle() -> None:
    """Verify Stage 0 harmonic & Blagoveshchenskii identities with partial boundary + extended_receivers."""
    T = 0.50
    basis = BSplineBasis.from_dt_s(T, 0.025, degree=4)
    grid = basis.recording_grid(substeps_per_spline=6)
    tc = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T)
    sc = SolverConfig(degree=2)

    gam_curve = LineSegmentCurve(start=(-1.0, 0.0), end=(1.0, 0.0), outward_normal_vec=(0.0, 1.0))
    R_curve = LineSegmentCurve(start=(-2.0, 0.0), end=(2.0, 0.0), outward_normal_vec=(0.0, 1.0))
    gb = GeometricBoundaryBasis(gam_curve, n_panels=12, degree=1)
    rec_R = DiscreteReceiverArray.uniform(R_curve, n_receivers=256, quadrature="gauss_panel")
    c_hs = make_halfspace_paper_speed()
    mesh_fn = partial(
        create_adapted_rectangle_with_active_top_2d,
        x_bounds=(-2.5, 2.5),
        y_bounds=(-1.5, 0.0),
        gamma_x=(-1.0, 1.0),
        receiver_x=(-2.0, 2.0),
        c_func=c_hs,
        h_scale=0.14,
        h_min=0.10,
        h_max=0.18,
        mesh_order=1,
    )

    fac = WaveSolverWorkerFactory(
        mesh_factory=mesh_fn,
        time_config=tc,
        solver_config=sc,
        c=c_hs,
        gamma_tags=1,
        receiver_aperture_tags=(1, 3),
        extended_receivers=rec_R,
        acquisition_mode="discrete_receivers",
        geom_basis=gb,
        receiver_oversampling=12.0,
        receiver_quadrature="gauss_panel",
        pde_form="non_divergence",
        bc_type="dirichlet",
        dirichlet_flux_mode="consistent_flux",
    )
    ds = record_response_tensor(
        basis, grid, worker_factory=fac, n_workers=2, store_receiver_traces=True
    )
    assert ds.U_rec is not None
    assert ds.S_one is not None and ds.S_x1 is not None and ds.S_x2 is not None
    rec = check_discrete_reciprocity(ds.D)
    assert rec.max_rel_error < 5e-2
    conn = assemble_connecting_matrix(ds.D, ds.basis, ds.grid, quadrature="simpson")
    assert conn.asymmetry_rel < 1e-2

    ad, sp_chk = fac()
    try:
        blag = check_blagoveshchenskii_identity(
            ad, sp_chk, ds.basis, conn.K_tilde, grid=ds.grid, n_trials=2, seed=0
        )
        funcs = build_harmonic_functionals(sp_chk, ds, quadrature="simpson")
        harm = check_harmonic_functional_identity(ad, sp_chk, ds, funcs, rng=0, n_trials=2)
        assert blag.max_rel_error < 1e-2
        assert harm.max_rel_error < 8e-3
    finally:
        ad.close()
