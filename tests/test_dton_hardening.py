"""Focused verification tests for the D-to-N surgical hardening deltas.

Covers:
  1. Delta 1: OBSTACLE_TAG=99 silent-clamping guard on perforated meshes.
  2. Delta 2: Opt-in Symmetric Nitsche (theta=+1) backend, explicit-stepper & SPD inertia
     guardrails, < 1e-12 consistent-mass reciprocity on 2nd-order Newmark CN, Stage 0
     identities, agreement with strong lifting (suzuki4), consistent_flux, rough pulses
     (psi_0_d2=None), and data_provenance metadata.
  3. Delta 3: Partial-boundary extended aperture R warning in WaveSolverWorkerFactory.
  4. Delta 4: WaveSolverForwardAdapter.run_control_trajectory for bc_type='dirichlet'
     (both lifting and Nitsche, right_unclamped=0 and right_unclamped=2, plus t_end=2T).
"""

from __future__ import annotations

from functools import partial
import os
import warnings

from dolfinx import fem
from mpi4py import MPI
import numpy as np
import pytest

from bcm.boundary_basis import CircularArcCurve, GeometricBoundaryBasis
from bcm.connecting import assemble_connecting_matrix
from bcm.control import build_volume_rhs_from_dataset
from bcm.forward import WaveSolverWorkerFactory, record_response_tensor
from bcm.geometries import make_two_lens_speed
from bcm.inversion.harmonic_functional import build_harmonic_functionals
from bcm.temporal import BSplineBasis
from bcm.validation import (
    check_blagoveshchenskii_identity,
    check_discrete_reciprocity,
    check_harmonic_functional_identity,
    check_volume_functional_identity,
)
from wave_solver.config import SolverConfig, TimeStepperConfig
from wave_solver.meshing import (
    OBSTACLE_TAG,
    DiskObstacle,
    create_adapted_disk_2d,
    create_adapted_rectangle_2d,
    create_perforated_rectangle_2d,
)
from wave_solver.solver import WaveSolver
from wave_solver.sources import WaveProblem

_N_WORKERS = min(4, os.cpu_count() or 1)


def test_perforated_mesh_obstacle_tag_guard() -> None:
    """Delta 1: perforated mesh rejects dirichlet_tags=None and keeps OBSTACLE_TAG sound-hard."""
    obs = (DiskObstacle((0.5, 0.5), 0.20),)
    mesh_fn = partial(create_perforated_rectangle_2d, obstacles=obs, h_scale=0.14)
    mb = mesh_fn(comm=MPI.COMM_SELF)
    assert mb.facet_tags is not None
    assert OBSTACLE_TAG in np.unique(mb.facet_tags.values)

    tc_guard = TimeStepperConfig.suzuki4(dt=0.01, t_end=0.1)
    sc_guard = SolverConfig(degree=2)
    prob_bad = WaveProblem(
        mesh=mb.mesh, c=1.0, facet_tags=mb.facet_tags, bc_type="dirichlet", dirichlet_tags=None
    )
    with WaveSolver(prob_bad, tc_guard, sc_guard) as sol_bad:
        with pytest.raises(ValueError, match="OBSTACLE_TAG"):
            sol_bad.assemble()

    # With explicit outer dirichlet_tags=(1, 2, 3, 4), OBSTACLE_TAG stays sound-hard for both methods
    T = 0.4
    basis = BSplineBasis(T=T, n_ts=4, degree=3)  # dt_s = 0.4 / 7
    grid = basis.recording_grid(substeps_per_spline=8)

    configs = [
        ("lifting", TimeStepperConfig.suzuki4, 1),
        ("nitsche", TimeStepperConfig.average_acceleration, 4),
    ]
    for method, tc_factory, sub_rec in configs:
        dt_fem = grid.dt_r / float(sub_rec)
        tc = tc_factory(dt=dt_fem, t_end=2.0 * T, n_steps=(grid.n_tr - 1) * sub_rec)
        sc = SolverConfig(
            degree=2,
            dirichlet_method=method,
            nitsche_gamma_factor=4.0,
            linear_solver="direct",
            record_every=0,
        )
        fac = WaveSolverWorkerFactory(
            mesh_factory=mesh_fn,
            time_config=tc,
            solver_config=sc,
            c=1.0,
            gamma_tags=(1, 2, 3, 4),
            dirichlet_tags=(1, 2, 3, 4),
            acquisition_mode="exact_galerkin",
            control_degree=1,
            pde_form="divergence",
            bc_type="dirichlet",
        )
        adapter, cs = fac()
        try:
            b_dofs = adapter.solver.dirichlet_boundary_dofs
            assert b_dofs is not None
            ft = adapter.solver.problem.facet_tags
            assert ft is not None
            obs_dofs = fem.locate_dofs_topological(adapter.solver.V, 1, ft.find(OBSTACLE_TAG))
            assert obs_dofs.size > 0
            assert np.intersect1d(b_dofs, obs_dofs).size == 0

            ds = record_response_tensor(basis, grid, runner=adapter, control_space=cs, n_workers=1)
            assert ds.metadata["data_provenance"]["dirichlet_method"] == method
            conn = assemble_connecting_matrix(ds.D, basis, grid, quadrature="simpson")
            blag = check_blagoveshchenskii_identity(
                adapter, cs, basis, conn.K_tilde, grid=grid, n_trials=2, seed=5
            )
            assert blag.max_rel_error < 1e-3, (
                f"Perforated square ({method}) Blagoveshchenskii error {blag.max_rel_error:.3e}"
            )
            q_one = build_volume_rhs_from_dataset(ds, quadrature="simpson")
            vrep = check_volume_functional_identity(adapter, cs, ds, q_one, rng=9, n_trials=2)
            assert vrep.max_rel_error < 1e-3, (
                f"Perforated square ({method}) volume identity error {vrep.max_rel_error:.3e}"
            )
        finally:
            adapter.close()


@pytest.mark.parametrize("pde_form", ["divergence", "non_divergence"])
def test_nitsche_guardrails_and_reciprocity(pde_form: str) -> None:
    """Delta 2: explicit ban, SPD inertia guard, <1e-12 CN reciprocity, Stage 0, consistent_flux."""
    c_fn = make_two_lens_speed()

    # 1. Guardrails: explicit steppers rejected; under-penalized gamma caught by MUMPS inertia; F == -L_B.T
    mb_coarse = create_adapted_disk_2d(radius=1.0, h_scale=0.35, mesh_order=2, comm=MPI.COMM_SELF)
    prob_c = WaveProblem(
        mesh=mb_coarse.mesh,
        c=c_fn,
        facet_tags=mb_coarse.facet_tags,
        pde_form=pde_form,
        bc_type="dirichlet",
        dirichlet_tags=1,
    )
    sc_n = SolverConfig(degree=2, dirichlet_method="nitsche", nitsche_gamma_factor=4.0)
    with pytest.raises(ValueError, match="explicit"):
        WaveSolver(prob_c, TimeStepperConfig.rk4(dt=0.002, t_end=0.02), sc_n)
    with pytest.raises(ValueError, match="explicit"):
        WaveSolver(prob_c, TimeStepperConfig.central_difference(dt=0.002, t_end=0.02), sc_n)

    sc_bad_gamma = SolverConfig(degree=2, dirichlet_method="nitsche", nitsche_gamma_factor=1e-3)
    with WaveSolver(
        prob_c, TimeStepperConfig.average_acceleration(dt=0.01, t_end=0.05), sc_bad_gamma
    ) as sol_bad:
        with pytest.raises(ValueError, match="nitsche_gamma_factor"):
            sol_bad.assemble()

    with WaveSolver(
        prob_c, TimeStepperConfig.average_acceleration(dt=0.01, t_end=0.05), sc_n
    ) as sol_ok:
        sol_ok.assemble()
        assert sol_ok.dirichlet_blocks is None
        ops = sol_ok.nitsche_ops
        assert ops is not None
        diff = ops.F_nitsche + ops.L_B.T
        assert (float(np.max(np.abs(diff.data))) if diff.nnz else 0.0) == 0.0

    # 2. Curved P2 heterogeneous disk: CN substeps=4 reciprocity, Stage 0, and agreement with lifting (suzuki4)
    T = 0.6
    basis = BSplineBasis(T=T, n_ts=5, degree=3)
    grid = basis.recording_grid(substeps_per_spline=10)
    mesh_fn = partial(
        create_adapted_disk_2d,
        center=(0.0, 0.0),
        radius=1.0,
        c_func=c_fn,
        h_scale=0.16,
        h_min=0.10,
        h_max=0.20,
        mesh_order=2,
    )

    tc_cn4 = TimeStepperConfig.average_acceleration(
        dt=grid.dt_r / 4.0, t_end=2.0 * T, n_steps=(grid.n_tr - 1) * 4
    )
    fac_nitsche = WaveSolverWorkerFactory(
        mesh_factory=mesh_fn,
        time_config=tc_cn4,
        solver_config=SolverConfig(degree=2, dirichlet_method="nitsche", nitsche_gamma_factor=4.0),
        c=c_fn,
        gamma_tags=1,
        acquisition_mode="exact_galerkin",
        control_degree=1,
        pde_form=pde_form,
        bc_type="dirichlet",
    )
    ds_n = record_response_tensor(basis, grid, worker_factory=fac_nitsche, n_workers=_N_WORKERS)
    prov_n = ds_n.metadata["data_provenance"]
    assert prov_n["dirichlet_method"] == "nitsche"
    assert prov_n["nitsche_gamma_factor"] == pytest.approx(4.0)

    rec_n = check_discrete_reciprocity(ds_n.D)
    assert rec_n.max_rel_error < 1e-12, (
        f"Nitsche CN substeps=4 ({pde_form}) reciprocity {rec_n.max_rel_error:.3e} >= 1e-12"
    )

    conn_n = assemble_connecting_matrix(ds_n.D, basis, grid, quadrature="simpson")
    ad_n, cs_n = fac_nitsche()
    try:
        blag_n = check_blagoveshchenskii_identity(
            ad_n, cs_n, basis, conn_n.K_tilde, grid=grid, n_trials=3, seed=7
        )
        assert blag_n.max_rel_error < 1e-3, (
            f"Nitsche CN ({pde_form}) Blagoveshchenskii error {blag_n.max_rel_error:.3e}"
        )
        if pde_form == "divergence":
            q_one = build_volume_rhs_from_dataset(ds_n, quadrature="simpson")
            vrep = check_volume_functional_identity(ad_n, cs_n, ds_n, q_one, rng=11, n_trials=3)
            assert vrep.max_rel_error < 1e-3, (
                f"Nitsche CN (divergence) volume error {vrep.max_rel_error:.3e}"
            )
        else:
            funcs = build_harmonic_functionals(cs_n, ds_n, quadrature="simpson")
            hrep = check_harmonic_functional_identity(ad_n, cs_n, ds_n, funcs, rng=13, n_trials=3)
            assert hrep.max_rel_error < 1e-3, (
                f"Nitsche CN (non_divergence) harmonic error {hrep.max_rel_error:.3e}"
            )

        # Verify energy_inner_product == 2 * compute_energy() and rough-pulse psi_0_d2=None support
        f_probe = np.zeros(basis.n_ts * cs_n.n_xs, dtype=np.float64)
        f_probe[0] = 1.0
        u_T, v_T = ad_n.run_control_to_T(f_probe, basis, grid=grid, return_velocity=True)
        e_ip = ad_n.energy_inner_product(u_T, v_T)
        e_solver = 2.0 * ad_n.solver.compute_energy()
        assert abs(e_ip - e_solver) / max(1.0, abs(e_solver)) < 1e-13

        assert ad_n.P_dirichlet is not None
        tr_rough = ad_n.record_dirichlet_source(
            p_j=ad_n.P_dirichlet.tocsc().getcol(0),
            psi_0=basis.eval_psi0,
            psi_0_d2=None,
            grid=grid,
            P_rec=ad_n.P_dirichlet,
            support_end=basis.support_end_psi0,
        )
        assert isinstance(tr_rough, np.ndarray)
        np.testing.assert_allclose(tr_rough, ds_n.D[:, 0, :], rtol=0.0, atol=1e-14)
    finally:
        ad_n.close()

    # Lifting at the same CN substeps=4 has O(dt^2) reciprocity error (strictly larger than Nitsche)
    fac_lift_cn = WaveSolverWorkerFactory(
        mesh_factory=mesh_fn,
        time_config=tc_cn4,
        solver_config=SolverConfig(degree=2, dirichlet_method="lifting"),
        c=c_fn,
        gamma_tags=1,
        acquisition_mode="exact_galerkin",
        control_degree=1,
        pde_form=pde_form,
        bc_type="dirichlet",
    )
    ds_lc = record_response_tensor(basis, grid, worker_factory=fac_lift_cn, n_workers=_N_WORKERS)
    rec_lc = check_discrete_reciprocity(ds_lc.D)
    assert rec_lc.max_rel_error > 1e-6, (
        f"Expected lifting CN substeps=4 reciprocity > 1e-6, got {rec_lc.max_rel_error:.3e}"
    )

    # Agreement against lifting (suzuki4) on D and K_tilde (calibrated: rel_D ~0.165, rel_K ~0.013)
    tc_suz2 = TimeStepperConfig.suzuki4(
        dt=grid.dt_r / 2.0, t_end=2.0 * T, n_steps=(grid.n_tr - 1) * 2
    )
    fac_lift_suz = WaveSolverWorkerFactory(
        mesh_factory=mesh_fn,
        time_config=tc_suz2,
        solver_config=SolverConfig(degree=2, dirichlet_method="lifting"),
        c=c_fn,
        gamma_tags=1,
        acquisition_mode="exact_galerkin",
        control_degree=1,
        pde_form=pde_form,
        bc_type="dirichlet",
    )
    ds_ls = record_response_tensor(basis, grid, worker_factory=fac_lift_suz, n_workers=_N_WORKERS)
    conn_ls = assemble_connecting_matrix(ds_ls.D, basis, grid, quadrature="simpson")
    rel_D = float(np.linalg.norm(ds_n.D - ds_ls.D) / np.linalg.norm(ds_ls.D))
    rel_K = float(np.linalg.norm(conn_n.K_tilde - conn_ls.K_tilde) / np.linalg.norm(conn_ls.K_tilde))
    assert rel_D < 0.35, f"Nitsche vs lifting ({pde_form}) rel_D={rel_D:.3e} >= 0.35"
    assert rel_K < 0.03, f"Nitsche vs lifting ({pde_form}) rel_K={rel_K:.3e} >= 0.03"

    # 3. consistent_flux mode works seamlessly with Nitsche
    gb_closed = GeometricBoundaryBasis(
        curve=CircularArcCurve(center=(0.0, 0.0), radius=1.0, closed=True),
        n_panels=12,
        degree=1,
    )
    fac_cf = WaveSolverWorkerFactory(
        mesh_factory=partial(create_adapted_disk_2d, radius=1.0, h_scale=0.22, mesh_order=2),
        time_config=tc_cn4,
        solver_config=SolverConfig(degree=2, dirichlet_method="nitsche", nitsche_gamma_factor=4.0),
        c=c_fn,
        gamma_tags=1,
        acquisition_mode="discrete_receivers",
        geom_basis=gb_closed,
        receiver_oversampling=4.0,
        receiver_quadrature="gauss_panel",
        pde_form=pde_form,
        bc_type="dirichlet",
        dirichlet_flux_mode="consistent_flux",
    )
    ds_cf = record_response_tensor(
        basis, grid, worker_factory=fac_cf, n_workers=_N_WORKERS, store_receiver_traces=True
    )
    assert ds_cf.U_rec is not None and np.all(np.isfinite(ds_cf.U_rec))
    assert ds_cf.metadata["data_provenance"]["dirichlet_flux_mode"] == "consistent_flux"
    assert ds_cf.metadata["data_provenance"]["dirichlet_method"] == "nitsche"
    conn_cf = assemble_connecting_matrix(ds_cf.D, basis, grid, quadrature="simpson")
    ad_cf, sp_cf = fac_cf()
    try:
        blag_cf = check_blagoveshchenskii_identity(
            ad_cf, sp_cf, basis, conn_cf.K_tilde, grid=grid, n_trials=2, seed=17
        )
        assert blag_cf.max_rel_error < 5e-2, (
            f"Nitsche consistent_flux ({pde_form}) Blagoveshchenskii error {blag_cf.max_rel_error:.3e}"
        )
    finally:
        ad_cf.close()


def test_partial_boundary_aperture_warning() -> None:
    """Delta 3: omitting receiver_aperture_tags on partial-boundary D-to-N emits UserWarning."""
    mesh_disk = partial(create_adapted_disk_2d, radius=1.0, h_scale=0.35, mesh_order=2)
    tc = TimeStepperConfig.suzuki4(dt=0.01, t_end=0.1)
    sc = SolverConfig(degree=2)

    # 1. Open arc in GeometricAcquisitionSpace -> warns
    gb_open = GeometricBoundaryBasis(
        curve=CircularArcCurve(center=(0.0, 0.0), radius=1.0, theta0=-0.6, theta1=0.6, closed=False),
        n_panels=4,
        degree=1,
    )
    fac_open = WaveSolverWorkerFactory(
        mesh_factory=mesh_disk,
        time_config=tc,
        solver_config=sc,
        geom_basis=gb_open,
        bc_type="dirichlet",
        dirichlet_tags=1,
        receiver_aperture_tags=None,
    )
    with pytest.warns(UserWarning, match="receiver_aperture_tags"):
        ad_open, _ = fac_open()
    ad_open.close()

    # 2. Tag-based partial boundary in exact_galerkin -> warns
    mesh_rect = partial(create_adapted_rectangle_2d, lx=1.0, ly=1.0, h_scale=0.25)
    fac_partial_tag = WaveSolverWorkerFactory(
        mesh_factory=mesh_rect,
        time_config=tc,
        solver_config=sc,
        gamma_tags=1,
        acquisition_mode="exact_galerkin",
        bc_type="dirichlet",
        receiver_aperture_tags=None,
    )
    with pytest.warns(UserWarning, match="receiver_aperture_tags"):
        ad_pt, _ = fac_partial_tag()
    ad_pt.close()

    # 3. Closed boundary (and perforated closed outer boundary) -> no aperture warning
    gb_closed = GeometricBoundaryBasis(
        curve=CircularArcCurve(center=(0.0, 0.0), radius=1.0, closed=True),
        n_panels=6,
        degree=1,
    )
    fac_closed = WaveSolverWorkerFactory(
        mesh_factory=mesh_disk,
        time_config=tc,
        solver_config=sc,
        geom_basis=gb_closed,
        bc_type="dirichlet",
        dirichlet_tags=1,
        receiver_aperture_tags=None,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ad_c, _ = fac_closed()
    ad_c.close()
    assert not any("receiver_aperture_tags" in str(w.message) for w in caught)

    obs = (DiskObstacle((0.5, 0.5), 0.2),)
    mesh_perf = partial(create_perforated_rectangle_2d, obstacles=obs, h_scale=0.25)
    fac_perf_full = WaveSolverWorkerFactory(
        mesh_factory=mesh_perf,
        time_config=tc,
        solver_config=sc,
        gamma_tags=(1, 2, 3, 4),
        dirichlet_tags=(1, 2, 3, 4),
        acquisition_mode="exact_galerkin",
        bc_type="dirichlet",
        receiver_aperture_tags=None,
    )
    with warnings.catch_warnings(record=True) as caught_p:
        warnings.simplefilter("always")
        ad_p, _ = fac_perf_full()
    ad_p.close()
    assert not any("receiver_aperture_tags" in str(w.message) for w in caught_p)


@pytest.mark.parametrize("dirichlet_method", ["lifting", "nitsche"])
@pytest.mark.parametrize("right_unclamped", [0, 2])
def test_dirichlet_run_control_trajectory(dirichlet_method: str, right_unclamped: int) -> None:
    """Delta 4: run_control_trajectory matches run_control_to_T to <1e-13 and replays to 2T."""
    T = 0.5
    basis = BSplineBasis(T=T, n_ts=5, degree=3, right_unclamped=right_unclamped)
    grid = basis.recording_grid(substeps_per_spline=6)
    mesh_fn = partial(create_adapted_disk_2d, radius=1.0, h_scale=0.35, mesh_order=2)
    tc = TimeStepperConfig.average_acceleration(dt=grid.dt_r, t_end=2.0 * T, n_steps=grid.n_tr - 1)
    sc = SolverConfig(degree=2, dirichlet_method=dirichlet_method, nitsche_gamma_factor=4.0)

    fac = WaveSolverWorkerFactory(
        mesh_factory=mesh_fn,
        time_config=tc,
        solver_config=sc,
        c=1.0,
        gamma_tags=1,
        acquisition_mode="exact_galerkin",
        control_degree=1,
        pde_form="divergence",
        bc_type="dirichlet",
    )
    adapter, cs = fac()
    try:
        rng = np.random.default_rng(100 + right_unclamped)
        f_coeffs = rng.standard_normal(basis.n_ts * cs.n_xs)

        u_T, v_T = adapter.run_control_to_T(f_coeffs, basis, grid=grid, return_velocity=True)
        # Non-dividing record_every=7 exercises the post-loop final-frame append path
        times, u_snaps, v_snaps = adapter.run_control_trajectory(
            f_coeffs, basis, t_end=T, grid=grid, record_every=7
        )
        assert times[0] == pytest.approx(0.0)
        assert times[-1] == pytest.approx(T, rel=0.0, abs=1e-12)
        assert u_snaps.shape == (len(times), u_T.size)
        assert v_snaps.shape == (len(times), v_T.size)

        rel_u = float(np.linalg.norm(u_snaps[-1] - u_T) / max(1.0, np.linalg.norm(u_T)))
        rel_v = float(np.linalg.norm(v_snaps[-1] - v_T) / max(1.0, np.linalg.norm(v_T)))
        assert rel_u < 1e-13, (
            f"run_control_trajectory ({dirichlet_method}, ru={right_unclamped}) u mismatch {rel_u:.3e}"
        )
        assert rel_v < 1e-13, (
            f"run_control_trajectory ({dirichlet_method}, ru={right_unclamped}) v mismatch {rel_v:.3e}"
        )

        # Smoke test continuous replay into (T, 2T] free radiation
        times_2T, u_2T, v_2T = adapter.run_control_trajectory(
            f_coeffs, basis, t_end=2.0 * T, grid=grid, record_every=10
        )
        assert times_2T[-1] == pytest.approx(2.0 * T, rel=0.0, abs=1e-12)
        assert np.all(np.isfinite(u_2T)) and np.all(np.isfinite(v_2T))
        if dirichlet_method == "lifting":
            b_dofs = adapter.solver.dirichlet_boundary_dofs
            assert b_dofs is not None
            # At t = 2T, all splines have vanished even for right_unclamped=2
            assert float(np.max(np.abs(u_2T[-1, b_dofs]))) == 0.0
            assert float(np.max(np.abs(v_2T[-1, b_dofs]))) == 0.0
    finally:
        adapter.close()
