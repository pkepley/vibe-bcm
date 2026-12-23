"""Staged verification suite (Stages 0-3) for Dirichlet-to-Neumann (D-to-N) BC support.

Covers:
  - Unit checks: analytical cubic B-spline d2, H_0^1(Gamma) basis & prolongation,
    HDF5/NPZ archive round-trip for bc_type="dirichlet" and S_one/S_x1/S_x2.
  - Stage 0: Operator & functional identities parametrized over both PDE forms
    ("divergence", "non_divergence") and all wave_solver time-stepping backends
    (Newmark explicit/CN/half, Yoshida4, Suzuki4, Yoshida6, RK4; consistent & lumped),
    plus cross-stepper consistency and Newmark reciprocity refinement.
  - Stage 1: Constant-speed curved unit disk (c = 1, Gamma = R = dOmega) for both
    D-to-N BDF ("divergence") and D-to-N wave speed ("non_divergence").
  - Stage 2: Heterogeneous TWO_LENS_SPEED disk comparing D-to-N vs. N-to-D spectra,
    relative-alpha sweeps, oracle-free BDF & wave speed accuracy, and noise robustness
    at 1e-3 and 1e-2 injected into both D and S_phi.
  - Stage 3: Partial boundary & extended receiver aperture R supset Gamma verifying
    H_0^1(Gamma) corner-blowup elimination and the necessity of integrating S_phi over R.
"""

from __future__ import annotations

from functools import partial
import math
import os
from pathlib import Path

from mpi4py import MPI
import numpy as np
import pytest

from bcm import (
    AnalyticalOracle,
    BCVolumeEstimator,
    BoundaryControlSpace,
    BoundaryDistanceLookup,
    CircularArcCurve,
    CubicBSplineBasis,
    FEniCSxEikonalOracle,
    GeometricBoundaryBasis,
    LineSegmentCurve,
    TraceDataset,
    WaveSolverForwardAdapter,
    WaveSolverWorkerFactory,
    assemble_connecting_matrix,
    bspline_d2,
    build_harmonic_functionals,
    build_spacetime_gram,
    build_volume_rhs_from_dataset,
    check_blagoveshchenskii_identity,
    check_connecting_matrix_spectrum,
    check_discrete_reciprocity,
    check_generalized_spectrum,
    check_harmonic_functional_identity,
    check_volume_functional_identity,
    compute_boundary_distance_curve,
    contract_receiver_functional,
    create_adapted_rectangle_with_active_top_2d,
    eval_cubic_bspline_d2,
    inject_dataset_noise,
    make_first_arrival_provider,
    make_halfspace_paper_speed,
    make_two_lens_speed,
    pick_boundary_distances_from_traces,
    reconstruct_coordinate_transform,
    record_response_tensor,
    recover_wave_speed,
    relative_alpha_metrics,
)
from wave_solver import SolverConfig, TimeStepperConfig
from wave_solver.meshing import create_adapted_disk_2d

_N_WORKERS = min(4, max(1, os.cpu_count() or 1))


# ---------------------------------------------------------------------------
# Unit tests: bspline_d2, H01 basis, contract_receiver_functional, archive round-trip
# ---------------------------------------------------------------------------


def test_bspline_d2_accuracy_and_continuity() -> None:
    """Verify analytical bspline_d2 matches centered finite differences and vanishes at endpoints."""
    dt_s = 0.04
    basis = CubicBSplineBasis(T=0.4, n_ts=7)
    assert basis.eval_psi0_d2(0.0) == 0.0
    assert basis.eval_psi0_d2(4.0 * dt_s) == 0.0
    assert basis.eval_psi0_d2(-0.1) == 0.0
    assert basis.eval_psi0_d2(5.0 * dt_s) == 0.0

    # Check scalar vs vector consistency and finite-difference accuracy away from kinks
    ts = np.linspace(0.0, 4.0 * dt_s, 161)
    d2_vec = bspline_d2(ts, dt_s)
    d2_sca = np.array([bspline_d2(float(t), dt_s) for t in ts])
    np.testing.assert_allclose(d2_vec, d2_sca, rtol=0.0, atol=1e-15)

    eps = 1e-4 * dt_s
    t_interior = np.array([0.3, 0.7, 1.4, 1.8, 2.2, 2.9, 3.3, 3.7]) * dt_s
    fd = (
        basis.eval_psi0(t_interior + eps)
        - 2.0 * basis.eval_psi0(t_interior)
        + basis.eval_psi0(t_interior - eps)
    ) / (eps * eps)
    np.testing.assert_allclose(basis.eval_psi0_d2(t_interior), fd, rtol=1e-6, atol=1e-8)

    # Integral of psi_0'' over [0, 4*dt_s] is zero
    assert abs(float(np.trapezoid(d2_vec, ts))) < 1e-12

    # Check eval_active_d2 matches manual sum across shifted splines
    for t_q in (0.013, 0.077, 0.195, 0.311):
        idx, vals = basis.eval_active_d2(t_q)
        full = np.array([float(bspline_d2(t_q - ti, basis.dt_s)) for ti in basis.knots])
        rec = np.zeros_like(full)
        rec[idx] = vals
        np.testing.assert_allclose(rec, full, rtol=1e-13, atol=1e-12)


def test_h01_geometric_basis_and_serialization() -> None:
    """Verify H_0^1(Gamma) open basis drops endpoints, preserves exact integrals, and round-trips JSON."""
    seg = LineSegmentCurve(start=(-1.0, 0.0), end=(1.0, 0.0), outward_normal_vec=(0.0, 1.0))
    gb_full = GeometricBoundaryBasis(seg, n_panels=10, degree=1, zero_endpoints=False)
    gb_h01 = gb_full.with_zero_endpoints()

    assert gb_h01.zero_endpoints is True
    assert gb_h01.n_xs == gb_full.n_xs - 2
    np.testing.assert_allclose(gb_h01.b_x, gb_full.b_x[1:-1], atol=1e-15)
    np.testing.assert_allclose(gb_h01.G_x.toarray(), gb_full.G_x.toarray()[1:-1, 1:-1], atol=1e-15)
    np.testing.assert_allclose(gb_h01.outward_normal_rhs(), gb_full.outward_normal_rhs()[:, 1:-1], atol=1e-15)

    # Evaluates strictly to zero at u = 0 and u = 1
    end_vals = gb_h01.eval_basis(np.array([0.0, 1.0])).toarray()
    np.testing.assert_allclose(end_vals, 0.0, atol=1e-15)

    # Closed curve is unchanged
    circ = CircularArcCurve(center=(0.0, 0.0), radius=1.0, closed=True)
    gb_c = GeometricBoundaryBasis(circ, n_panels=12, degree=1)
    assert gb_c.with_zero_endpoints() is gb_c

    # Serialization round-trip
    gb_rt = GeometricBoundaryBasis.from_dict(gb_h01.to_dict())
    assert gb_rt.zero_endpoints is True
    assert gb_rt.n_xs == gb_h01.n_xs
    np.testing.assert_allclose(gb_rt.b_x, gb_h01.b_x, atol=1e-15)


def test_trace_dataset_dton_archive_roundtrip_and_parallel_match(tmp_path: Path) -> None:
    """Verify D-to-N TraceDataset HDF5/NPZ round-trip and serial vs. parallel worker equality."""
    T = 0.4
    basis = CubicBSplineBasis(T=T, n_ts=5)  # dt_s = 0.05
    grid = basis.recording_grid(substeps_per_spline=10)  # dt_r = 0.005
    tc = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T)
    sc = SolverConfig(degree=2)
    mesh_fn = partial(
        create_adapted_disk_2d,
        radius=1.0,
        c_func=1.0,
        h_scale=0.40,
        h_min=0.15,
        h_max=0.45,
        mesh_order=2,
    )
    fac = WaveSolverWorkerFactory(
        mesh_factory=mesh_fn,
        time_config=tc,
        solver_config=sc,
        c=1.0,
        gamma_tags=1,
        acquisition_mode="exact_galerkin",
        control_degree=1,
        pde_form="non_divergence",
        bc_type="dirichlet",
    )
    ds_ser = record_response_tensor(basis, grid, worker_factory=fac, n_workers=1)
    ds_par = record_response_tensor(basis, grid, worker_factory=fac, n_workers=2)

    assert ds_ser.bc_type == "dirichlet"
    assert ds_ser.pde_form == "non_divergence"
    assert ds_ser.S_one is not None and ds_ser.S_one.shape == (ds_ser.n_xs, grid.n_tr)
    assert ds_ser.S_x1 is not None and ds_ser.S_x1.shape == (ds_ser.n_xs, grid.n_tr)
    assert ds_ser.S_x2 is not None and ds_ser.S_x2.shape == (ds_ser.n_xs, grid.n_tr)

    np.testing.assert_allclose(ds_par.D, ds_ser.D, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(ds_par.S_one, ds_ser.S_one, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(ds_par.S_x1, ds_ser.S_x1, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(ds_par.S_x2, ds_ser.S_x2, rtol=1e-13, atol=1e-14)

    for suffix in (".h5", ".npz"):
        p = tmp_path / f"dton_roundtrip{suffix}"
        ds_ser.save(p)
        loaded = TraceDataset.load(p)
        assert loaded.bc_type == "dirichlet"
        assert loaded.pde_form == "non_divergence"
        assert loaded.S_one is not None and loaded.S_x1 is not None and loaded.S_x2 is not None
        np.testing.assert_allclose(loaded.D, ds_ser.D, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(loaded.S_one, ds_ser.S_one, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(loaded.S_x1, ds_ser.S_x1, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(loaded.S_x2, ds_ser.S_x2, rtol=0.0, atol=1e-15)


# ---------------------------------------------------------------------------
# Stage 0 — Operator & Functional Identities (Parametrized Over All Time Steppers)
# ---------------------------------------------------------------------------

# (name, method_factory, mass_lumping, substeps_per_rec, fem_degree, mesh_order, recip_tol)
_STAGE0_STEPPERS = [
    ("newmark_cd_lumped", TimeStepperConfig.central_difference, True, 1, 1, 1, 1e-12),
    ("newmark_cn_lumped", TimeStepperConfig.average_acceleration, True, 1, 1, 1, 1e-12),
    ("newmark_cn_consistent", TimeStepperConfig.average_acceleration, False, 2, 2, 2, 5e-4),
    ("newmark_half_consistent", TimeStepperConfig.newmark_half, False, 4, 2, 2, 5e-4),
    ("yoshida4_consistent", TimeStepperConfig.yoshida4, False, 4, 2, 2, 1e-3),
    ("suzuki4_consistent", TimeStepperConfig.suzuki4, False, 2, 2, 2, 1e-8),
    ("suzuki4_lumped", TimeStepperConfig.suzuki4, True, 1, 1, 1, 1e-12),
    ("yoshida6_consistent", TimeStepperConfig.yoshida6, False, 1, 2, 2, 5e-5),
    ("rk4_consistent", TimeStepperConfig.rk4, False, 4, 2, 2, 1e-8),
    ("rk4_lumped", TimeStepperConfig.rk4, True, 1, 1, 1, 1e-12),
]


@pytest.mark.parametrize("pde_form", ["divergence", "non_divergence"])
@pytest.mark.parametrize(
    "name,tc_factory,mass_lumping,sub_rec,fem_deg,mesh_order,recip_tol",
    _STAGE0_STEPPERS,
    ids=[s[0] for s in _STAGE0_STEPPERS],
)
def test_stage0_dton_identities_all_steppers(
    pde_form: str,
    name: str,
    tc_factory,
    mass_lumping: bool,
    sub_rec: int,
    fem_deg: int,
    mesh_order: int,
    recip_tol: float,
) -> None:
    """Stage 0: discrete reciprocity, Blagoveshchenskii, PSD spectrum, and volume/harmonic identities."""
    c_fn = make_two_lens_speed()
    T = 0.6
    basis = CubicBSplineBasis(T=T, n_ts=9)  # dt_s = 0.05
    grid = basis.recording_grid(substeps_per_spline=10)  # dt_r = 0.005 <= dt_s / 10
    dt_fem = grid.dt_r / float(sub_rec)

    mesh_fn = partial(
        create_adapted_disk_2d,
        center=(0.0, 0.0),
        radius=1.0,
        c_func=c_fn,
        h_scale=0.35,
        h_min=0.12,
        h_max=0.40,
        mesh_order=mesh_order,
    )
    tc = tc_factory(dt=dt_fem, t_end=2.0 * T, n_steps=(grid.n_tr - 1) * sub_rec)
    sc = SolverConfig(degree=fem_deg, mass_lumping=mass_lumping, linear_solver="direct", record_every=0)
    fac = WaveSolverWorkerFactory(
        mesh_factory=mesh_fn,
        time_config=tc,
        solver_config=sc,
        c=c_fn,
        gamma_tags=1,
        acquisition_mode="exact_galerkin",
        control_degree=1,
        pde_form=pde_form,
        bc_type="dirichlet",
    )
    adapter, cs = fac()
    try:
        ds = record_response_tensor(basis, grid, runner=adapter, control_space=cs, n_workers=1)
        assert ds.bc_type == "dirichlet"
        assert ds.pde_form == pde_form

        # 1. Discrete reciprocity
        rec = check_discrete_reciprocity(ds.D)
        assert rec.max_rel_error < recip_tol, (
            f"Stage 0 ({pde_form}, {name}) reciprocity {rec.max_rel_error:.3e} >= {recip_tol:.1e}"
        )

        # 2. Blagoveshchenskii identity & PSD spectrum
        conn = assemble_connecting_matrix(ds.D, basis, grid, quadrature="simpson")
        spec = check_connecting_matrix_spectrum(conn.M_mat, conn.K_tilde)
        assert spec.lambda_min / spec.lambda_max > -1e-4, (
            f"Stage 0 ({pde_form}, {name}) negative spectrum ratio {spec.lambda_min / spec.lambda_max:.3e}"
        )
        blag = check_blagoveshchenskii_identity(
            adapter, cs, basis, conn.K_tilde, grid=grid, n_trials=3, seed=7
        )
        assert blag.max_rel_error < 1e-3, (
            f"Stage 0 ({pde_form}, {name}) Blagoveshchenskii error {blag.max_rel_error:.3e}"
        )

        # 3. Volume & harmonic functional identities
        if pde_form == "divergence":
            q_one = build_volume_rhs_from_dataset(ds, quadrature="simpson")
            vrep = check_volume_functional_identity(adapter, cs, ds, q_one, rng=11, n_trials=3)
            assert vrep.max_rel_error < 1e-3, (
                f"Stage 0 (divergence, {name}) volume functional error {vrep.max_rel_error:.3e}"
            )
        else:
            funcs = build_harmonic_functionals(cs, ds, quadrature="simpson")
            assert funcs.bc_type == "dirichlet"
            assert funcs.path_used == "S_dirichlet"
            hrep = check_harmonic_functional_identity(adapter, cs, ds, funcs, rng=13, n_trials=3)
            assert hrep.max_rel_error < 1e-3, (
                f"Stage 0 (non_divergence, {name}) harmonic functional error {hrep.max_rel_error:.3e} "
                f"(one={hrep.rel_errors_one.max():.2e}, x1={hrep.rel_errors_x1.max():.2e}, "
                f"x2={hrep.rel_errors_x2.max():.2e})"
            )
    finally:
        adapter.close()


def test_stage0_cross_stepper_consistency_and_newmark_reciprocity_convergence() -> None:
    """Verify all consistent-mass steppers agree on D and q_phi, and CN reciprocity converges at O(dt^2)."""
    c_fn = make_two_lens_speed()
    T = 0.5
    basis = CubicBSplineBasis(T=T, n_ts=7)  # dt_s = 0.05
    grid = basis.recording_grid(substeps_per_spline=10)  # dt_r = 0.005

    mesh_fn = partial(
        create_adapted_disk_2d,
        center=(0.0, 0.0),
        radius=1.0,
        c_func=c_fn,
        h_scale=0.38,
        h_min=0.14,
        h_max=0.42,
        mesh_order=2,
    )

    def _run_stepper(tc_factory, sub_rec: int):
        dt_fem = grid.dt_r / float(sub_rec)
        fac = WaveSolverWorkerFactory(
            mesh_factory=mesh_fn,
            time_config=tc_factory(dt=dt_fem, t_end=2.0 * T, n_steps=(grid.n_tr - 1) * sub_rec),
            solver_config=SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0),
            c=c_fn,
            gamma_tags=1,
            acquisition_mode="exact_galerkin",
            control_degree=1,
            pde_form="non_divergence",
            bc_type="dirichlet",
        )
        ad, cs = fac()
        try:
            ds = record_response_tensor(basis, grid, runner=ad, control_space=cs, n_workers=1)
            funcs = build_harmonic_functionals(cs, ds, quadrature="simpson")
            return ds, funcs
        finally:
            ad.close()

    ds_suz, fn_suz = _run_stepper(TimeStepperConfig.suzuki4, 1)
    ds_y6, fn_y6 = _run_stepper(TimeStepperConfig.yoshida6, 1)
    ds_rk4, fn_rk4 = _run_stepper(TimeStepperConfig.rk4, 4)
    ds_cn1, fn_cn1 = _run_stepper(TimeStepperConfig.average_acceleration, 1)
    ds_cn2, _ = _run_stepper(TimeStepperConfig.average_acceleration, 2)

    d_norm = float(np.linalg.norm(ds_y6.D))
    for label, ds_cmp, fn_cmp, tol_d, tol_q in (
        ("suzuki4", ds_suz, fn_suz, 5e-4, 5e-4),
        ("rk4", ds_rk4, fn_rk4, 5e-4, 5e-4),
        ("cn_sub1", ds_cn1, fn_cn1, 5e-2, 5e-3),
    ):
        err_d = float(np.linalg.norm(ds_cmp.D - ds_y6.D)) / d_norm
        err_q1 = float(np.linalg.norm(fn_cmp.q_one - fn_y6.q_one)) / float(np.linalg.norm(fn_y6.q_one))
        err_qx1 = float(np.linalg.norm(fn_cmp.q_x1 - fn_y6.q_x1)) / float(np.linalg.norm(fn_y6.q_x1))
        assert err_d < tol_d, f"Cross-stepper D mismatch ({label}): {err_d:.3e}"
        assert err_q1 < tol_q and err_qx1 < tol_q, (
            f"Cross-stepper q mismatch ({label}): q1={err_q1:.3e}, qx1={err_qx1:.3e}"
        )

    # Second-order O(dt^2) reduction of consistent-mass CN reciprocity asymmetry upon halving dt_fem
    r_cn1 = check_discrete_reciprocity(ds_cn1.D).max_rel_error
    r_cn2 = check_discrete_reciprocity(ds_cn2.D).max_rel_error
    assert r_cn2 < 0.35 * r_cn1, (
        f"Expected ~4x O(dt^2) CN reciprocity reduction, got r_cn1={r_cn1:.3e}, r_cn2={r_cn2:.3e}"
    )


# ---------------------------------------------------------------------------
# Stage 1 — Constant-Speed Unit Disk (c = 1, Gamma = R = dOmega)
# ---------------------------------------------------------------------------


def test_stage1_dton_constant_disk_bdf_and_wavespeed() -> None:
    """Stage 1: D-to-N BDF (divergence, RMSE < 0.03) and wave speed (non_divergence, RMSE < 0.05) on unit disk."""
    T = 0.75
    basis = CubicBSplineBasis(T=T, n_ts=57)  # dt_s = 0.0125
    grid = basis.recording_grid(substeps_per_spline=10)  # dt_r = 0.00125
    tc = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T, n_steps=grid.n_tr - 1)
    sc = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)
    mesh_fn = partial(
        create_adapted_disk_2d,
        center=(0.0, 0.0),
        radius=1.0,
        c_func=1.0,
        h_scale=0.14,
        h_min=0.05,
        h_max=0.20,
        mesh_order=2,
    )

    # Note: for c == 1 identically, divergence and non_divergence PDEs are algebraically identical,
    # so we test both explicitly: BDF with pde_form="divergence" and wave speed with pde_form="non_divergence".
    # 1A. D-to-N BDF (divergence)
    fac_div = WaveSolverWorkerFactory(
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
    ds_div = record_response_tensor(basis, grid, worker_factory=fac_div, n_workers=_N_WORKERS)
    ad_d, cs_d = fac_div()
    ad_d.close()

    conn_d = assemble_connecting_matrix(ds_div.D, basis, grid, quadrature="simpson")
    G = build_spacetime_gram(basis.gram_matrix(), cs_d.G_x)
    est = BCVolumeEstimator.from_dataset(
        ds_div, conn_d.K_tilde, G, cs_d, solver="direct", support_mode="centered"
    )
    fa_d = pick_boundary_distances_from_traces(
        ds_div.D, grid.times, cs_d.dof_coords, basis.dt_s, G_x=cs_d.G_x, bc_type="dirichlet"
    )
    lookup_d = BoundaryDistanceLookup.from_provider(
        fa_d.pts_gamma, make_first_arrival_provider(fa_d), is_exact_metric=False
    )

    y = np.array([1.0, 0.0], dtype=np.float64)
    nu = np.array([-1.0, 0.0], dtype=np.float64)
    s, h = 0.25, 0.04
    thetas = np.linspace(-0.55, 0.55, 9)
    z_pts = np.column_stack([np.cos(thetas), np.sin(thetas)])

    spec_d = check_generalized_spectrum(conn_d.K_tilde, G)
    alpha_bdf = max(1e-3, 1.5 * spec_d.spd_alpha_floor)
    bdf_res = compute_boundary_distance_curve(
        volume_fn=est.compute_domain_volume,
        y=y,
        s=s,
        h=h,
        z_pts=z_pts,
        T=T,
        dt_s=basis.dt_s,
        alpha=alpha_bdf,
        dist_lookup=lookup_d,
        xtol=2e-3,
    )
    assert not np.any(bdf_res.out_of_horizon)
    an = AnalyticalOracle.disk(radius=1.0, arc_angles=(0.0, 2.0 * math.pi), c0=1.0)
    r_true = an.true_bdf(y, nu, s, z_pts, an.c_and_grad)
    bdf_exact_h = compute_boundary_distance_curve(
        volume_fn=lambda tau, _a: an.exact_domain_volume(tau),
        y=y,
        s=s,
        h=h,
        z_pts=z_pts,
        T=T,
        dt_s=basis.dt_s,
        alpha=alpha_bdf,
        oracle=an,
        xtol=1e-4,
    )
    pure_bc_rmse = float(np.sqrt(np.mean((bdf_res.d_hat - bdf_exact_h.d_hat) ** 2)))
    bdf_rmse = float(np.sqrt(np.mean((bdf_res.d_hat - r_true) ** 2)))
    assert pure_bc_rmse < 0.025, f"Stage 1 D-to-N pure BC BDF RMSE={pure_bc_rmse:.4f} exceeds 0.025"
    assert bdf_rmse < 0.03, f"Stage 1 D-to-N BDF RMSE={bdf_rmse:.4f} exceeds 0.03"

    # 1B. D-to-N Wave Speed (non_divergence)
    fac_nd = WaveSolverWorkerFactory(
        mesh_factory=mesh_fn,
        time_config=tc,
        solver_config=sc,
        c=1.0,
        gamma_tags=1,
        acquisition_mode="exact_galerkin",
        control_degree=1,
        pde_form="non_divergence",
        bc_type="dirichlet",
    )
    ds_nd = record_response_tensor(basis, grid, worker_factory=fac_nd, n_workers=_N_WORKERS)
    conn_nd = assemble_connecting_matrix(ds_nd.D, basis, grid, quadrature="simpson")
    funcs_nd = build_harmonic_functionals(cs_d, ds_nd, quadrature="simpson")
    assert funcs_nd.bc_type == "dirichlet"

    all_xy = np.asarray(cs_d.dof_coords[:, :2], dtype=np.float64)
    angles_all = np.mod(np.arctan2(all_xy[:, 1], all_xy[:, 0]), 2.0 * math.pi)
    order_ang = np.argsort(angles_all)
    pick_idx = order_ang[np.linspace(0, order_ang.size, 12, endpoint=False).astype(int)]
    y_coords = all_xy[pick_idx]
    s_grid = np.linspace(0.05, 0.55, 21)
    h_ws = 6.0 * basis.dt_s

    def _chord_provider(y_pt: np.ndarray, target_pts: np.ndarray) -> np.ndarray:
        return np.linalg.norm(target_pts - y_pt[None, :], axis=1)

    ct = reconstruct_coordinate_transform(
        space=cs_d,
        dataset=ds_nd,
        K_tilde=conn_nd.K_tilde,
        G=G,
        functionals=funcs_nd,
        distance_provider=_chord_provider,
        y_coords=y_coords,
        s_grid=s_grid,
        h=h_ws,
        alpha=1e-2,
        solver="direct",
        n_workers=_N_WORKERS,
    )
    assert np.all(ct.valid_mask)

    phi_exact_eff = (1.0 - ct.s_eff[None, :, None]) * y_coords[:, None, :]
    err_eff = np.linalg.norm(ct.coords - phi_exact_eff, axis=2)
    rmse_phi = float(np.sqrt(np.mean(err_eff**2)))
    per_ray_rmse = np.sqrt(np.mean(err_eff**2, axis=1))
    assert rmse_phi < 3e-2, f"Stage 1 D-to-N Phi RMSE={rmse_phi:.4e} exceeds 3e-2"
    assert float(np.std(per_ray_rmse)) < 6e-3, f"Angular asymmetry too large: {per_ray_rmse}"

    ws = recover_wave_speed(ct, lam=None, anchor_boundary=True, mask_jacobian_folds=True, periodic_y=True)
    interior_s = (s_grid >= 0.10 - 1e-12) & (s_grid <= 0.45 + 1e-12)
    mask_int = ws.valid_mask & interior_s[None, :]
    assert np.all(mask_int[:, interior_s])
    c_rmse = float(np.sqrt(np.mean((ws.c_hat[mask_int] - 1.0) ** 2)))
    assert c_rmse < 0.05, f"Stage 1 D-to-N wave speed RMSE={c_rmse:.4e} exceeds 0.05"


# ---------------------------------------------------------------------------
# Stage 2 — Heterogeneous TWO_LENS_SPEED Disk (D-to-N vs. N-to-D Comparison)
# ---------------------------------------------------------------------------


def test_stage2_dton_vs_ntod_two_lens_comparison_and_noise() -> None:
    """Stage 2: Compare D-to-N vs. N-to-D spectra, relative-alpha BDF & wave speed, and 1e-3 / 1e-2 noise."""
    c_fn = make_two_lens_speed()
    T = 0.70
    basis = CubicBSplineBasis(T=T, n_ts=53)  # dt_s = 0.0125
    grid = basis.recording_grid(substeps_per_spline=10)  # dt_r = 0.00125
    tc = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T, n_steps=grid.n_tr - 1)
    sc = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)
    mesh_fn = partial(
        create_adapted_disk_2d,
        center=(0.0, 0.0),
        radius=1.0,
        c_func=c_fn,
        h_scale=0.14,
        h_min=0.05,
        h_max=0.20,
        mesh_order=2,
    )

    curve = CircularArcCurve(center=(0.0, 0.0), radius=1.0, closed=True)
    gb = GeometricBoundaryBasis(curve, n_panels=48, degree=1)

    # Record D-to-N and N-to-D on divergence form (BDF)
    fac_div_d2n = WaveSolverWorkerFactory(
        mesh_factory=mesh_fn,
        time_config=tc,
        solver_config=sc,
        c=c_fn,
        gamma_tags=1,
        acquisition_mode="discrete_receivers",
        geom_basis=gb,
        pde_form="divergence",
        bc_type="dirichlet",
    )
    fac_div_n2d = WaveSolverWorkerFactory(
        mesh_factory=mesh_fn,
        time_config=tc,
        solver_config=sc,
        c=c_fn,
        gamma_tags=1,
        acquisition_mode="discrete_receivers",
        geom_basis=gb,
        pde_form="divergence",
        bc_type="neumann",
    )
    ds_div_d2n = record_response_tensor(basis, grid, worker_factory=fac_div_d2n, n_workers=_N_WORKERS)
    ds_div_n2d = record_response_tensor(basis, grid, worker_factory=fac_div_n2d, n_workers=_N_WORKERS)

    G = build_spacetime_gram(basis.gram_matrix(), gb.G_x)
    conn_d2n = assemble_connecting_matrix(ds_div_d2n.D, basis, grid, quadrature="simpson")
    conn_n2d = assemble_connecting_matrix(ds_div_n2d.D, basis, grid, quadrature="simpson")

    spec_d2n = check_generalized_spectrum(conn_d2n.K_tilde, G)
    spec_n2d = check_generalized_spectrum(conn_n2d.K_tilde, G)
    # D-to-N connecting operator is order 0 vs compact N-to-D -> dramatically higher spectral scale
    assert spec_d2n.lambda_max > spec_n2d.lambda_max

    m_d2n = relative_alpha_metrics(1e-3, conn_d2n.K_tilde, G)
    m_n2d = relative_alpha_metrics(1e-4, conn_n2d.K_tilde, G)
    assert math.isfinite(m_d2n["alpha_rel_spectral"]) and math.isfinite(m_d2n["alpha_rel_trace"])
    assert math.isfinite(m_n2d["alpha_rel_spectral"]) and math.isfinite(m_n2d["alpha_rel_trace"])

    # Independent finer eikonal oracle for EVALUATION ONLY (never passed to BC!)
    eik_bundle = create_adapted_disk_2d(
        center=(0.0, 0.0),
        radius=1.0,
        c_func=c_fn,
        h_scale=0.06,
        h_min=0.03,
        h_max=0.08,
        comm=MPI.COMM_SELF,
        mesh_order=2,
    )
    y = np.array([1.0, 0.0], dtype=np.float64)
    nu = np.array([-1.0, 0.0], dtype=np.float64)
    s_bdf, h_bdf = 0.22, 0.05
    thetas = np.linspace(-0.45, 0.45, 7)
    z_pts = np.column_stack([np.cos(thetas), np.sin(thetas)])
    with FEniCSxEikonalOracle(
        eik_bundle.mesh, c=c_fn, facet_tags=eik_bundle.facet_tags, gamma_tags=1, eikonal_degree=2
    ) as oracle:
        r_true_bdf = oracle.true_bdf(y, nu, s_bdf, z_pts, c_fn.c_and_grad, cut_locus_tol=5e-3)

    # Oracle-free D-to-N BDF across clean, 1e-3, and 1e-2 noise (injected into both D and S_one)
    bdf_rmses: dict[float, float] = {}
    for noise_rel, rel_alpha in ((0.0, 2e-3), (1e-3, 5e-3), (1e-2, 2e-2)):
        ds_use, _ = inject_dataset_noise(ds_div_d2n, noise_level_rel=noise_rel, seed=19)
        conn_use = assemble_connecting_matrix(ds_use.D, basis, grid, quadrature="simpson")
        spec_u = check_generalized_spectrum(conn_use.K_tilde, G)
        alpha_u = max(rel_alpha * spec_u.lambda_max, 1.5 * spec_u.spd_alpha_floor)

        fa = pick_boundary_distances_from_traces(
            ds_use.D, grid.times, gb.dof_coords, basis.dt_s, G_x=gb.G_x, bc_type="dirichlet"
        )
        lookup = BoundaryDistanceLookup.from_provider(
            fa.pts_gamma, make_first_arrival_provider(fa), is_exact_metric=False
        )
        est = BCVolumeEstimator.from_dataset(
            ds_use, conn_use.K_tilde, G, gb, solver="direct", support_mode="centered"
        )
        res_bdf = compute_boundary_distance_curve(
            volume_fn=est.compute_domain_volume,
            y=y,
            s=s_bdf,
            h=h_bdf,
            z_pts=z_pts,
            T=T,
            dt_s=basis.dt_s,
            alpha=alpha_u,
            dist_lookup=lookup,
            xtol=3e-3,
        )
        assert not np.any(res_bdf.out_of_horizon)
        rmse = float(np.sqrt(np.mean((res_bdf.d_hat - r_true_bdf) ** 2)))
        bdf_rmses[noise_rel] = rmse
        max_tol = 0.05 if noise_rel == 0.0 else (0.07 if noise_rel <= 1e-3 else 0.12)
        assert rmse < max_tol, f"Stage 2 D-to-N BDF RMSE={rmse:.4f} at noise={noise_rel} (tol={max_tol})"

    # Non-divergence wave speed recovery on TWO_LENS_SPEED (D-to-N, clean + 1e-3 + 1e-2 noise)
    fac_nd_d2n = WaveSolverWorkerFactory(
        mesh_factory=mesh_fn,
        time_config=tc,
        solver_config=sc,
        c=c_fn,
        gamma_tags=1,
        acquisition_mode="discrete_receivers",
        geom_basis=gb,
        pde_form="non_divergence",
        bc_type="dirichlet",
    )
    ds_nd_d2n = record_response_tensor(basis, grid, worker_factory=fac_nd_d2n, n_workers=_N_WORKERS)

    all_xy = np.asarray(gb.dof_coords[:, :2], dtype=np.float64)
    angles_all = np.mod(np.arctan2(all_xy[:, 1], all_xy[:, 0]), 2.0 * math.pi)
    order_ang = np.argsort(angles_all)
    y_ws = all_xy[order_ang[np.linspace(0, order_ang.size, 12, endpoint=False).astype(int)]]
    s_ws = np.linspace(0.06, 0.44, 15)
    h_ws = 5.0 * basis.dt_s

    for noise_rel, rel_alpha, lam_val, c_tol in (
        (0.0, 3e-3, 5e-4, 0.28),
        (1e-3, 6e-3, 2e-3, 0.30),
        (1e-2, 1.5e-2, 4e-2, 0.35),
    ):
        ds_u, _ = inject_dataset_noise(ds_nd_d2n, noise_level_rel=noise_rel, seed=29)
        conn_u = assemble_connecting_matrix(ds_u.D, basis, grid, quadrature="simpson")
        spec_u = check_generalized_spectrum(conn_u.K_tilde, G)
        alpha_u = max(rel_alpha * spec_u.lambda_max, 1.5 * spec_u.spd_alpha_floor)
        funcs_u = build_harmonic_functionals(gb, ds_u, quadrature="simpson")

        fa_u = pick_boundary_distances_from_traces(
            ds_u.D, grid.times, gb.dof_coords, basis.dt_s, G_x=gb.G_x, bc_type="dirichlet"
        )
        ct_u = reconstruct_coordinate_transform(
            space=gb,
            dataset=ds_u,
            K_tilde=conn_u.K_tilde,
            G=G,
            functionals=funcs_u,
            distance_provider=make_first_arrival_provider(fa_u),
            y_coords=y_ws,
            s_grid=s_ws,
            h=h_ws,
            alpha=alpha_u,
            solver="direct",
            n_workers=_N_WORKERS,
        )
        ws_u = recover_wave_speed(
            ct_u, lam=lam_val, anchor_boundary=True, mask_jacobian_folds=True, periodic_y=True
        )
        interior = (s_ws >= 0.10) & (s_ws <= 0.36)
        mask_i = ws_u.valid_mask & interior[None, :]
        assert np.sum(mask_i) >= 40
        pts_i = ws_u.coords[mask_i]
        c_true_i = c_fn(np.vstack([pts_i[:, 0], pts_i[:, 1], np.zeros(pts_i.shape[0])]))
        c_rmse = float(np.sqrt(np.mean((ws_u.c_hat[mask_i] - c_true_i) ** 2)))
        assert math.isfinite(c_rmse) and c_rmse < c_tol, (
            f"Stage 2 D-to-N wave speed RMSE={c_rmse:.4f} at noise={noise_rel} (tol={c_tol})"
        )


# ---------------------------------------------------------------------------
# Stage 3 — Partial Boundary & Extended Aperture R supset Gamma
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pde_form", ["divergence", "non_divergence"])
def test_stage3_partial_boundary_h01_clamping_and_extended_aperture(pde_form: str) -> None:
    """Stage 3: H_0^1(Gamma) prevents corner blowup and extended aperture R is required for Stage 0 identities."""
    c_fn = make_halfspace_paper_speed()
    T = 0.5
    basis = CubicBSplineBasis(T=T, n_ts=17)  # dt_s = 0.025
    grid = basis.recording_grid(substeps_per_spline=10)  # dt_r = 0.0025
    tc = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T, n_steps=grid.n_tr - 1)
    sc = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    # Gamma = [-1.2, 1.2] x {0} (tag 1), R = [-2.5, 2.5] x {0} (tags 1, 3);
    # distance from Gamma to dOmega \ R is >= 1.3 > T = 0.45 and box depth 1.5 with h_scale=0.14
    # (~11 P2 elements deep) prevents implicit-resolvent precursor from reaching the bottom.
    T = 0.45
    basis = CubicBSplineBasis(T=T, n_ts=15)  # dt_s = 0.025
    grid = basis.recording_grid(substeps_per_spline=10)  # dt_r = 0.0025
    tc = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T, n_steps=grid.n_tr - 1)
    mesh_fn = partial(
        create_adapted_rectangle_with_active_top_2d,
        x_bounds=(-3.5, 3.5),
        y_bounds=(-1.5, 0.0),
        gamma_x=(-1.2, 1.2),
        receiver_x=(-2.5, 2.5),
        c_func=c_fn,
        h_scale=0.14,
        h_min=0.06,
        h_max=0.20,
        mesh_order=1,
    )

    # 1. Verify H_0^1(Gamma) endpoint clamping eliminates corner blowup in r_B
    if pde_form == "divergence":
        fac_clamped = WaveSolverWorkerFactory(
            mesh_factory=mesh_fn,
            time_config=tc,
            solver_config=sc,
            c=c_fn,
            gamma_tags=1,
            acquisition_mode="exact_galerkin",
            control_degree=1,
            pde_form=pde_form,
            bc_type="dirichlet",
            enforce_h01=True,
            receiver_aperture_tags=(1, 3),
        )
        fac_unclamped = WaveSolverWorkerFactory(
            mesh_factory=mesh_fn,
            time_config=tc,
            solver_config=sc,
            c=c_fn,
            gamma_tags=1,
            acquisition_mode="exact_galerkin",
            control_degree=1,
            pde_form=pde_form,
            bc_type="dirichlet",
            enforce_h01=False,
            receiver_aperture_tags=(1, 3),
        )
        ad_c, cs_c = fac_clamped()
        ad_u, cs_u = fac_unclamped()
        try:
            assert cs_c.n_xs == cs_u.n_xs - 2
            # Compare max reaction norm on boundary when exciting endpoint vs nearest interior DOF
            assert ad_c.P_dirichlet is not None and ad_u.P_dirichlet is not None
            # Find an endpoint DOF of unclamped space (at x1 == +-1.2)
            ep_idx = int(np.argmax(np.abs(cs_u.dof_coords[:, 0])))
            int_idx = int(np.argmin(np.abs(cs_c.dof_coords[:, 0])))
            d_ep, _ = ad_u.record_dirichlet_source(
                ad_u.P_dirichlet.tocsc().getcol(ep_idx),
                basis.eval_psi0,
                basis.eval_psi0_d2,
                grid,
                ad_u.P_dirichlet,
                ad_u.Phi_R_dirichlet,
                support_end=basis.support_end_psi0,
            )
            d_int, _ = ad_c.record_dirichlet_source(
                ad_c.P_dirichlet.tocsc().getcol(int_idx),
                basis.eval_psi0,
                basis.eval_psi0_d2,
                grid,
                ad_c.P_dirichlet,
                ad_c.Phi_R_dirichlet,
                support_end=basis.support_end_psi0,
            )
            # Endpoint jump into homogeneous dOmega \ Gamma causes a sharp corner flux spike
            # compared to the smooth interior H_0^1 basis function.
            peak_ep = float(np.max(np.abs(d_ep)))
            peak_int = float(np.max(np.abs(d_int)))
            assert peak_ep > 1.3 * peak_int, (
                f"Expected unclamped endpoint flux spike > 1.3x interior peak "
                f"(got peak_ep={peak_ep:.3e}, peak_int={peak_int:.3e})"
            )
        finally:
            ad_c.close()
            ad_u.close()

    # 2. Compare truncated aperture (Gamma only, tag=1) vs extended aperture (R, tags=(1, 3))
    fac_R = WaveSolverWorkerFactory(
        mesh_factory=mesh_fn,
        time_config=tc,
        solver_config=sc,
        c=c_fn,
        gamma_tags=1,
        acquisition_mode="exact_galerkin",
        control_degree=1,
        pde_form=pde_form,
        bc_type="dirichlet",
        enforce_h01=True,
        receiver_aperture_tags=(1, 3),
    )
    fac_Gamma = WaveSolverWorkerFactory(
        mesh_factory=mesh_fn,
        time_config=tc,
        solver_config=sc,
        c=c_fn,
        gamma_tags=1,
        acquisition_mode="exact_galerkin",
        control_degree=1,
        pde_form=pde_form,
        bc_type="dirichlet",
        enforce_h01=True,
        receiver_aperture_tags=1,
    )
    ad_R, cs_R = fac_R()
    ad_G, cs_G = fac_Gamma()
    try:
        ds_R = record_response_tensor(basis, grid, runner=ad_R, control_space=cs_R, n_workers=1)
        ds_G = record_response_tensor(basis, grid, runner=ad_G, control_space=cs_G, n_workers=1)

        if pde_form == "divergence":
            q_R = build_volume_rhs_from_dataset(ds_R, quadrature="simpson")
            q_G = build_volume_rhs_from_dataset(ds_G, quadrature="simpson")
            rep_R = check_volume_functional_identity(ad_R, cs_R, ds_R, q_R, rng=55, n_trials=3)
            rep_G = check_volume_functional_identity(ad_G, cs_G, ds_G, q_G, rng=55, n_trials=3)
            assert rep_R.max_rel_error < 1e-3, (
                f"Stage 3 extended-R volume identity failed: {rep_R.max_rel_error:.3e}"
            )
            assert rep_G.max_rel_error > 1e-2, (
                f"Expected truncated-Gamma volume identity to fail (> 1e-2), got {rep_G.max_rel_error:.3e}"
            )
        else:
            fn_R = build_harmonic_functionals(cs_R, ds_R, quadrature="simpson")
            fn_G = build_harmonic_functionals(cs_G, ds_G, quadrature="simpson")
            rep_R = check_harmonic_functional_identity(ad_R, cs_R, ds_R, fn_R, rng=77, n_trials=3)
            rep_G = check_harmonic_functional_identity(ad_G, cs_G, ds_G, fn_G, rng=77, n_trials=3)
            assert rep_R.max_rel_error < 1e-3, (
                f"Stage 3 extended-R harmonic identity failed: {rep_R.max_rel_error:.3e}"
            )
            assert rep_G.max_rel_error > 1e-2, (
                f"Expected truncated-Gamma harmonic identity to fail (> 1e-2), got {rep_G.max_rel_error:.3e}"
            )
    finally:
        ad_R.close()
        ad_G.close()
