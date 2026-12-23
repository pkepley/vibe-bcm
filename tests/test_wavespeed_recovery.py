"""Staged validation tests (Stages 0, 1, and 4) for non-divergence mode and Proposition 6 wave speed recovery."""

from __future__ import annotations

from functools import partial
import math
from pathlib import Path

from mpi4py import MPI
import numpy as np
import pytest

from bcm import (
    AnalyticalOracle,
    BoundaryControlSpace,
    CircularArcCurve,
    CoordinateTransformResult,
    CubicBSplineBasis,
    FEniCSxEikonalOracle,
    GeometricAcquisitionSpace,
    GeometricBoundaryBasis,
    LineSegmentCurve,
    TraceDataset,
    WaveSolverForwardAdapter,
    WaveSolverWorkerFactory,
    assemble_connecting_matrix,
    assemble_normal_flux_operator,
    build_harmonic_functionals,
    build_spacetime_gram,
    build_volume_rhs,
    check_blagoveshchenskii_identity,
    check_discrete_reciprocity,
    check_harmonic_functional_identity,
    create_adapted_rectangle_with_active_top_2d,
    inject_dataset_noise,
    interpolate_to_cartesian,
    make_first_arrival_provider,
    make_halfspace_paper_speed,
    make_two_lens_speed,
    oracle_boundary_distance_provider,
    pick_boundary_distances_from_traces,
    reconstruct_coordinate_transform,
    record_response_tensor,
    recover_wave_speed,
)
from wave_solver import SolverConfig, TimeStepperConfig, WaveProblem, WaveSolver
from wave_solver.meshing import create_adapted_disk_2d


def _disk_mesh_factory(h_scale: float = 0.14, c_func=1.0, mesh_order: int = 2, comm=MPI.COMM_SELF):
    return create_adapted_disk_2d(
        center=(0.0, 0.0),
        radius=1.0,
        c_func=c_func,
        h_scale=h_scale,
        h_min=0.04,
        h_max=0.25,
        comm=comm,
        mesh_order=mesh_order,
    )


def _rect_mesh_factory(
    x_bounds=(-3.0, 3.0),
    y_bounds=(-1.6, 0.0),
    gamma_x=(-1.2, 1.2),
    receiver_x=(-2.2, 2.2),
    h_scale: float = 0.20,
    c_func=1.0,
    comm=MPI.COMM_SELF,
):
    return create_adapted_rectangle_with_active_top_2d(
        x_bounds=x_bounds,
        y_bounds=y_bounds,
        gamma_x=gamma_x,
        receiver_x=receiver_x,
        c_func=c_func,
        h_scale=h_scale,
        h_min=0.05,
        h_max=0.35,
        comm=comm,
        mesh_order=1,
    )


# ---------------------------------------------------------------------------
# Unit tests: non-divergence forward mode, oracle Riemannian volume, archive
# ---------------------------------------------------------------------------


def test_non_divergence_energy_reciprocity_and_blagoveshchenskii() -> None:
    """Verify non-divergence forward solver conserves Riemannian energy and satisfies reciprocity/Blagoveshchenskii."""
    c_fn = make_two_lens_speed()
    bundle = create_adapted_disk_2d(
        center=(0.0, 0.0),
        radius=1.0,
        c_func=c_fn,
        h_scale=0.22,
        h_min=0.08,
        h_max=0.30,
        comm=MPI.COMM_SELF,
        mesh_order=2,
    )

    # 1. Free-vibration energy conservation: E = 0.5 * int (c^{-2} v^2 + |grad u|^2) dx
    tc_e = TimeStepperConfig.suzuki4(dt=0.02, t_end=0.40)
    sc_e = SolverConfig(degree=2, compute_energy=True, record_every=1)
    prob_e = WaveProblem(
        mesh=bundle.mesh,
        c=c_fn,
        u0=lambda x: np.exp(-6.0 * (x[0] ** 2 + x[1] ** 2)),
        v0=0.0,
        pde_form="non_divergence",
    )
    with WaveSolver(prob_e, tc_e, sc_e) as solver_e:
        hist = solver_e.solve()
    assert hist.metadata["pde_form"] == "non_divergence"
    assert hist.energies is not None
    e_drift = float(np.max(np.abs(hist.energies - hist.energies[0])) / hist.energies[0])
    assert e_drift < 1e-11, f"Non-divergence energy drift {e_drift:.3e} too large"

    # 2. Discrete reciprocity + Blagoveshchenskii identity in non-divergence mode
    T = 0.6
    basis = CubicBSplineBasis(T=T, n_ts=17)  # dt_s = 0.03
    grid = basis.recording_grid(substeps_per_spline=4)  # dt_r = 0.0075
    tc = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T)
    sc = SolverConfig(degree=2)
    prob = WaveProblem(mesh=bundle.mesh, c=c_fn, pde_form="non_divergence")
    with WaveSolver(prob, tc, sc) as solver:
        solver.assemble()
        adapter = WaveSolverForwardAdapter(solver)
        cs = BoundaryControlSpace.from_domain(
            bundle.mesh,
            solver.V,
            facet_tags=bundle.facet_tags,
            gamma_tags=1,
            control_degree=1,
        )
        ds = record_response_tensor(basis, grid, runner=adapter, control_space=cs, n_workers=1)
        assert ds.pde_form == "non_divergence"
        rec = check_discrete_reciprocity(ds.D)
        assert rec.max_rel_error < 1e-10, f"Reciprocity error {rec.max_rel_error:.3e}"

        conn = assemble_connecting_matrix(ds.D, basis, grid, quadrature="simpson")
        blag = check_blagoveshchenskii_identity(adapter, cs, basis, conn.K_tilde, grid=grid, n_trials=2, seed=7)
        assert blag.max_rel_error < 1e-4, f"Blagoveshchenskii error {blag.max_rel_error:.3e}"


def test_oracle_riemannian_volume_measure() -> None:
    """Verify AnalyticalOracle and FEniCSxEikonalOracle support volume_weight='riemannian'."""
    # AnalyticalOracle with constant speed c0 = 1.5
    c0 = 1.5
    ao = AnalyticalOracle.disk(radius=1.0, arc_angles=(0.0, 2.0 * math.pi), c0=c0)
    vol_e = ao.exact_domain_volume(1.0, volume_weight="euclidean")
    vol_g = ao.exact_domain_volume(1.0, volume_weight="riemannian")
    assert abs(vol_e - math.pi) < 1e-10
    assert abs(vol_g - math.pi / (c0 * c0)) < 1e-10

    with pytest.raises(ValueError, match="volume_weight"):
        ao.exact_domain_volume(0.5, volume_weight="invalid")  # type: ignore[arg-type]

    # FEniCSxEikonalOracle with spatially varying speed c(x) on curved unit disk
    c_fn = make_two_lens_speed()
    bundle = create_adapted_disk_2d(
        center=(0.0, 0.0),
        radius=1.0,
        c_func=c_fn,
        h_scale=0.16,
        h_min=0.06,
        h_max=0.22,
        comm=MPI.COMM_SELF,
        mesh_order=2,
    )
    with FEniCSxEikonalOracle(bundle.mesh, c=c_fn, facet_tags=bundle.facet_tags, gamma_tags=1) as oracle:
        # Large tau covers entire disk -> compare against exact FEniCSx integral int_Omega c^{-2} dx
        vol_e_disk = oracle.exact_domain_volume(5.0, volume_weight="euclidean")
        vol_g_disk = oracle.exact_domain_volume(5.0, volume_weight="riemannian")

        from dolfinx import fem
        import ufl

        exact_riem = float(
            fem.assemble_scalar(fem.form((1.0 / (oracle.c_func * oracle.c_func)) * ufl.dx))
        )
        assert abs(vol_e_disk - math.pi) / math.pi < 2e-4
        assert abs(vol_g_disk - exact_riem) / exact_riem < 2e-4
        # For two lenses, Riemannian volume differs substantially from Euclidean pi
        assert abs(vol_g_disk - vol_e_disk) > 0.05


def test_trace_dataset_nondiv_archive_roundtrip(tmp_path: Path) -> None:
    """Verify HDF5 and NPZ serialization round-trips pde_form, S_normal, receiver_weights, b_x_coords, d_normal."""
    basis = CubicBSplineBasis(T=0.6, n_ts=9)
    grid = basis.recording_grid(substeps_per_spline=4)
    curve = CircularArcCurve(center=(0.0, 0.0), radius=1.0, closed=True)
    gb = GeometricBoundaryBasis(curve, n_panels=16, degree=1)
    mesh_fn = partial(
        create_adapted_disk_2d,
        center=(0.0, 0.0),
        radius=1.0,
        c_func=1.0,
        h_scale=0.28,
        h_min=0.04,
        h_max=0.30,
        mesh_order=2,
    )
    tc = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * basis.T)
    sc = SolverConfig(degree=2)
    factory = WaveSolverWorkerFactory(
        mesh_factory=mesh_fn,
        time_config=tc,
        solver_config=sc,
        c=1.0,
        gamma_tags=1,
        acquisition_mode="discrete_receivers",
        geom_basis=gb,
        pde_form="non_divergence",
        record_normal_flux=True,
    )
    ds = record_response_tensor(
        basis,
        grid,
        worker_factory=factory,
        n_workers=2,
        store_receiver_traces=True,
    )
    assert ds.pde_form == "non_divergence"
    assert ds.S_normal is not None and ds.S_normal.shape == (2, gb.n_xs, grid.n_tr)
    assert ds.receiver_weights is not None
    assert ds.b_x_coords is not None and ds.b_x_coords.shape == (2, gb.n_xs)
    assert ds.d_normal is not None and ds.d_normal.shape == (2, gb.n_xs)

    for suffix in (".h5", ".npz"):
        p = tmp_path / f"roundtrip{suffix}"
        ds.save(p)
        loaded = TraceDataset.load(p)
        assert loaded.pde_form == "non_divergence"
        assert loaded.S_normal is not None
        np.testing.assert_allclose(loaded.S_normal, ds.S_normal, rtol=0.0, atol=1e-15)
        assert loaded.receiver_weights is not None
        np.testing.assert_allclose(loaded.receiver_weights, ds.receiver_weights, rtol=0.0, atol=1e-15)
        assert loaded.b_x_coords is not None
        np.testing.assert_allclose(loaded.b_x_coords, ds.b_x_coords, rtol=0.0, atol=1e-15)
        assert loaded.d_normal is not None
        np.testing.assert_allclose(loaded.d_normal, ds.d_normal, rtol=0.0, atol=1e-15)


# ---------------------------------------------------------------------------
# Stage 0 — Harmonic Functional Identity (all 3 paths + extended aperture R)
# ---------------------------------------------------------------------------


def test_stage0_harmonic_functional_identity_curved_disk_all_paths() -> None:
    """Stage 0: verify |B(f, phi) - I_exact(phi)| / |I_exact(phi)| < 1e-3 across Paths 1, 2, and 3 on a heterogeneous curved disk."""
    c_fn = make_two_lens_speed()
    T = 0.6
    basis = CubicBSplineBasis(T=T, n_ts=21)  # dt_s = 0.025
    grid = basis.recording_grid(substeps_per_spline=4)  # dt_r = 0.00625
    tc = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T)
    sc = SolverConfig(degree=2)

    # 1. Exact Galerkin curved disk (Path 1 S_normal & Path 2 projected D)
    mesh_fn = partial(_disk_mesh_factory, h_scale=0.20, c_func=c_fn, mesh_order=2)
    factory_gal = WaveSolverWorkerFactory(
        mesh_factory=mesh_fn,
        time_config=tc,
        solver_config=sc,
        c=c_fn,
        gamma_tags=1,
        acquisition_mode="exact_galerkin",
        control_degree=1,
        pde_form="non_divergence",
        record_normal_flux=True,
    )
    adapter, cs = factory_gal()
    try:
        ds_gal = record_response_tensor(basis, grid, runner=adapter, control_space=cs, n_workers=1)
        for path in ("S_normal", "projected_D"):
            funcs = build_harmonic_functionals(cs, ds_gal, quadrature="simpson", prefer_path=path)
            assert funcs.path_used == path
            rep = check_harmonic_functional_identity(adapter, cs, ds_gal, funcs, rng=42, n_trials=3)
            assert rep.max_rel_error < 1e-3, (
                f"Stage 0 curved disk ({path}) failed: max_rel_error={rep.max_rel_error:.3e}, "
                f"one={rep.rel_errors_one}, x1={rep.rel_errors_x1}, x2={rep.rel_errors_x2}"
            )
    finally:
        adapter.close()

    # 2. Discrete receivers curved disk (Path 1 S_normal, Path 3 U_rec, and Path 2 D)
    curve = CircularArcCurve(center=(0.0, 0.0), radius=1.0, closed=True)
    gb = GeometricBoundaryBasis(curve, n_panels=36, degree=1)
    factory_disc = WaveSolverWorkerFactory(
        mesh_factory=mesh_fn,
        time_config=tc,
        solver_config=sc,
        c=c_fn,
        gamma_tags=1,
        acquisition_mode="discrete_receivers",
        geom_basis=gb,
        receiver_oversampling=4.0,
        receiver_quadrature="simpson",
        pde_form="non_divergence",
        record_normal_flux=True,
    )
    adapter_d, acq_d = factory_disc()
    try:
        ds_disc = record_response_tensor(
            basis, grid, runner=adapter_d, control_space=acq_d, n_workers=1, store_receiver_traces=True
        )
        for path in ("S_normal", "discrete_receivers", "projected_D"):
            funcs = build_harmonic_functionals(acq_d, ds_disc, quadrature="simpson", prefer_path=path)
            assert funcs.path_used == path
            rep = check_harmonic_functional_identity(adapter_d, acq_d, ds_disc, funcs, rng=123, n_trials=3)
            assert rep.max_rel_error < 1e-3, (
                f"Stage 0 discrete-receiver curved disk ({path}) failed: "
                f"max_rel_error={rep.max_rel_error:.3e}"
            )
    finally:
        adapter_d.close()


def test_stage0_harmonic_functional_extended_aperture_rectangle() -> None:
    """Stage 0: verify partial-boundary Gamma subsetneq R subset dOmega with extended-aperture S_normal."""
    c_fn = make_halfspace_paper_speed()
    T = 0.5
    basis = CubicBSplineBasis(T=T, n_ts=17)  # dt_s = 0.025
    grid = basis.recording_grid(substeps_per_spline=4)  # dt_r = 0.00625
    tc = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T)
    sc = SolverConfig(degree=2)

    # Gamma = [-1.2, 1.2] x {0}, R = [-2.2, 2.2] x {0} (tags 1 and 3); sides/bottom far away for T=0.5
    mesh_fn = partial(
        _rect_mesh_factory,
        x_bounds=(-3.0, 3.0),
        y_bounds=(-1.2, 0.0),
        gamma_x=(-1.2, 1.2),
        receiver_x=(-2.2, 2.2),
        h_scale=0.22,
        c_func=c_fn,
    )
    gamma_curve = LineSegmentCurve(start=(-1.2, 0.0), end=(1.2, 0.0), outward_normal_vec=(0.0, 1.0))
    gb = GeometricBoundaryBasis(gamma_curve, n_panels=16, degree=1)
    factory = WaveSolverWorkerFactory(
        mesh_factory=mesh_fn,
        time_config=tc,
        solver_config=sc,
        c=c_fn,
        gamma_tags=1,
        acquisition_mode="discrete_receivers",
        geom_basis=gb,
        pde_form="non_divergence",
        record_normal_flux=True,
        receiver_aperture_tags=(1, 3),
        normal_flux_mode="galerkin",
    )
    adapter, acq = factory()
    try:
        ds = record_response_tensor(basis, grid, runner=adapter, control_space=acq, n_workers=1)
        funcs = build_harmonic_functionals(acq, ds, quadrature="simpson", prefer_path="S_normal")
        rep = check_harmonic_functional_identity(adapter, acq, ds, funcs, rng=99, n_trials=3)
        assert rep.max_rel_error < 1e-3, (
            f"Stage 0 extended-aperture half-space failed: max_rel_error={rep.max_rel_error:.3e}, "
            f"one={rep.rel_errors_one}, x1={rep.rel_errors_x1}, x2={rep.rel_errors_x2}"
        )
    finally:
        adapter.close()


# ---------------------------------------------------------------------------
# Stage 1 — Constant Speed c = 1 on Unit Disk + Stage 4 Guards & Noise Sweep
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def unit_disk_stage1_fixture():
    """Record constant-speed curved unit disk dataset (exact Galerkin code-verification mode) for Stage 1."""
    T = 0.75
    basis = CubicBSplineBasis(T=T, n_ts=57)  # dt_s = 0.0125 -> 4*dt_s = 0.05 = s_min
    grid = basis.recording_grid(substeps_per_spline=4)  # dt_r = 0.003125
    tc = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T)
    sc = SolverConfig(degree=2)

    mesh_fn = partial(
        create_adapted_disk_2d,
        center=(0.0, 0.0),
        radius=1.0,
        c_func=1.0,
        h_scale=0.12,
        h_min=0.04,
        h_max=0.20,
        mesh_order=2,
    )
    factory = WaveSolverWorkerFactory(
        mesh_factory=mesh_fn,
        time_config=tc,
        solver_config=sc,
        c=1.0,
        gamma_tags=1,
        acquisition_mode="exact_galerkin",
        control_degree=1,
        pde_form="non_divergence",
        record_normal_flux=True,
    )
    ds = record_response_tensor(
        basis,
        grid,
        worker_factory=factory,
        n_workers=4,
    )
    adapter, cs = factory()
    adapter.close()
    conn = assemble_connecting_matrix(ds.D, basis, grid, quadrature="simpson")
    G = build_spacetime_gram(basis.gram_matrix(), cs.G_x)
    funcs = build_harmonic_functionals(cs, ds, quadrature="simpson")
    return {
        "T": T,
        "basis": basis,
        "grid": grid,
        "space": cs,
        "dataset": ds,
        "K_tilde": conn.K_tilde,
        "G": G,
        "functionals": funcs,
    }


@pytest.fixture(scope="module")
def unit_disk_stage4_discrete_fixture():
    """Record constant-speed unit disk dataset with IC-1 discrete receivers for Stage 4 blind noisy test."""
    T = 0.75
    basis = CubicBSplineBasis(T=T, n_ts=57)
    grid = basis.recording_grid(substeps_per_spline=4)
    tc = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T)
    sc = SolverConfig(degree=2)

    curve = CircularArcCurve(center=(0.0, 0.0), radius=1.0, closed=True)
    gb = GeometricBoundaryBasis(curve, n_panels=60, degree=1)
    mesh_fn = partial(
        create_adapted_disk_2d,
        center=(0.0, 0.0),
        radius=1.0,
        c_func=1.0,
        h_scale=0.14,
        h_min=0.04,
        h_max=0.25,
        mesh_order=2,
    )
    factory = WaveSolverWorkerFactory(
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
        record_normal_flux=True,
    )
    ds = record_response_tensor(
        basis,
        grid,
        worker_factory=factory,
        n_workers=4,
        store_receiver_traces=True,
    )
    conn = assemble_connecting_matrix(ds.D, basis, grid, quadrature="simpson")
    G = build_spacetime_gram(basis.gram_matrix(), gb.G_x)
    funcs = build_harmonic_functionals(gb, ds, quadrature="simpson")
    return {
        "T": T,
        "basis": basis,
        "grid": grid,
        "space": gb,
        "dataset": ds,
        "K_tilde": conn.K_tilde,
        "G": G,
        "functionals": funcs,
    }


def test_stage1_constant_speed_unit_disk(unit_disk_stage1_fixture) -> None:
    """Stage 1: exact Phi_1(y, s_eff) = (1 - s_eff) y and c_hat = 1.0 on curved unit disk."""
    fx = unit_disk_stage1_fixture
    basis: CubicBSplineBasis = fx["basis"]
    space: GeometricBoundaryBasis = fx["space"]
    ds: TraceDataset = fx["dataset"]
    K_tilde: np.ndarray = fx["K_tilde"]
    G = fx["G"]
    funcs = fx["functionals"]

    h = 6.0 * basis.dt_s  # 0.075 (well-resolved cap width vs h_x while keeping s_max + h < T)
    alpha_stage1 = 1.0e-5
    s_grid = np.linspace(0.05, 0.55, 21)
    # Sort boundary nodes by polar angle and sample 12 evenly spaced rays around the unit circle
    all_coords = np.asarray(space.dof_coords[:, :2], dtype=np.float64)
    angles_all = np.mod(np.arctan2(all_coords[:, 1], all_coords[:, 0]), 2.0 * math.pi)
    order_ang = np.argsort(angles_all)
    pick_idx = order_ang[np.linspace(0, order_ang.size, 12, endpoint=False).astype(int)]
    y_coords = all_coords[pick_idx]

    # Exact 2-arg Euclidean chord distance provider (verification mode)
    def _chord_provider(y_pt: np.ndarray, target_pts: np.ndarray) -> np.ndarray:
        return np.linalg.norm(target_pts - y_pt[None, :], axis=1)

    res_serial = reconstruct_coordinate_transform(
        space=space,
        dataset=ds,
        K_tilde=K_tilde,
        G=G,
        functionals=funcs,
        distance_provider=_chord_provider,
        y_coords=y_coords,
        s_grid=s_grid,
        h=h,
        alpha=alpha_stage1,
        solver="direct",
        n_workers=1,
    )
    assert np.all(res_serial.valid_mask), "Expected all Stage 1 unit-disk points to be valid"

    # Parallel worker consistency check (n_workers=2 matches serial to machine precision)
    res_par = reconstruct_coordinate_transform(
        space=space,
        dataset=ds,
        K_tilde=K_tilde,
        G=G,
        functionals=funcs,
        distance_provider=_chord_provider,
        y_coords=y_coords,
        s_grid=s_grid,
        h=h,
        alpha=alpha_stage1,
        solver="direct",
        n_workers=2,
    )
    np.testing.assert_allclose(res_par.coords, res_serial.coords, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(res_par.volumes, res_serial.volumes, rtol=1e-12, atol=1e-13)

    # Compare against shifted s_eff = s + h/2 vs unshifted s
    phi_exact_eff = (1.0 - res_serial.s_eff[None, :, None]) * y_coords[:, None, :]
    phi_exact_raw = (1.0 - s_grid[None, :, None]) * y_coords[:, None, :]

    err_eff = np.linalg.norm(res_serial.coords - phi_exact_eff, axis=2)
    err_raw = np.linalg.norm(res_serial.coords - phi_exact_raw, axis=2)
    rmse_eff = float(np.sqrt(np.mean(err_eff**2)))
    rmse_raw = float(np.sqrt(np.mean(err_raw**2)))

    assert rmse_eff < 1.5e-2, f"Stage 1 Phi RMSE={rmse_eff:.4e} exceeds 1.5e-2"
    assert rmse_eff < rmse_raw, (
        f"Expected s_eff = s + h/2 RMSE ({rmse_eff:.4e}) < unshifted s RMSE ({rmse_raw:.4e})"
    )

    # Radial symmetry across angles theta (verifies curved outward normals cos(theta), sin(theta))
    per_ray_rmse = np.sqrt(np.mean(err_eff**2, axis=1))
    assert float(np.std(per_ray_rmse)) < 3e-3, (
        f"Unexpected angular asymmetry across theta: per_ray_rmse={per_ray_rmse}"
    )

    # Wave speed recovery via 1D cubic smoothing spline
    ws = recover_wave_speed(res_serial, lam=None, anchor_boundary=True, mask_jacobian_folds=True, periodic_y=True)
    interior_s = (s_grid >= 0.10 - 1e-12) & (s_grid <= 0.45 + 1e-12)
    mask_int = ws.valid_mask & interior_s[None, :]
    assert np.all(mask_int[:, interior_s]), "Expected all interior Stage 1 depths valid"
    c_rmse = float(np.sqrt(np.mean((ws.c_hat[mask_int] - 1.0) ** 2)))
    assert c_rmse < 0.05, f"Stage 1 wave speed RMSE={c_rmse:.4e} exceeds 0.05"

    # Cartesian interpolation check
    x1_g = np.linspace(-0.7, 0.7, 29)
    x2_g = np.linspace(-0.7, 0.7, 29)
    c_cart = interpolate_to_cartesian(ws, x1_g, x2_g)
    assert c_cart.shape == (29, 29)
    X1, X2 = np.meshgrid(x1_g, x2_g, indexing="xy")
    R = np.hypot(X1, X2)
    annulus = (R >= 0.50) & (R <= 0.85) & np.isfinite(c_cart)
    assert np.sum(annulus) > 50
    assert float(np.sqrt(np.mean((c_cart[annulus] - 1.0) ** 2))) < 0.06
    # Outside outer valid ring should be NaN
    assert np.isnan(c_cart[0, 0])


def test_stage4_guards_and_blind_noisy_pipeline(unit_disk_stage4_discrete_fixture) -> None:
    """Stage 4: pde_form guard, TravelTimeOracle rejection, and blind noisy inversion sweep."""
    from dataclasses import replace

    fx = unit_disk_stage4_discrete_fixture
    basis: CubicBSplineBasis = fx["basis"]
    space: GeometricBoundaryBasis = fx["space"]
    ds: TraceDataset = fx["dataset"]
    K_tilde: np.ndarray = fx["K_tilde"]
    G = fx["G"]
    funcs = fx["functionals"]

    # 1. pde_form != 'non_divergence' must raise ValueError
    ds_div = replace(ds, pde_form="divergence")
    with pytest.raises(ValueError, match="non_divergence"):
        build_harmonic_functionals(space, ds_div)

    y_small = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    s_small = np.linspace(0.08, 0.48, 9)
    h = 4.0 * basis.dt_s

    with pytest.raises(ValueError, match="non_divergence"):
        reconstruct_coordinate_transform(
            space,
            ds_div,
            K_tilde,
            G,
            funcs,
            lambda y, z: np.linalg.norm(z - y[None, :], axis=1),
            y_small,
            s_small,
            h=h,
            alpha=1e-4,
        )

    # 2. Direct TravelTimeOracle must be rejected with TypeError
    ao = AnalyticalOracle.disk(radius=1.0, arc_angles=(0.0, 2.0 * math.pi), c0=1.0)
    with pytest.raises(TypeError, match="TravelTimeOracle"):
        reconstruct_coordinate_transform(
            space, ds, K_tilde, G, funcs, ao, y_small, s_small, h=h, alpha=1e-4  # type: ignore[arg-type]
        )

    # Wrapping via oracle_boundary_distance_provider works for verification
    res_wrapped = reconstruct_coordinate_transform(
        space,
        ds,
        K_tilde,
        G,
        funcs,
        oracle_boundary_distance_provider(ao),
        y_small,
        s_small,
        h=h,
        alpha=1e-4,
    )
    assert np.all(res_wrapped.valid_mask)

    # 3. Full blind pipeline (first-arrival picker + noisy D & S_normal at 1e-3 and 1e-2)
    thetas = np.linspace(0.0, 2.0 * math.pi, 10, endpoint=False)
    y_coords = np.column_stack([np.cos(thetas), np.sin(thetas)])
    s_grid = np.linspace(0.08, 0.48, 13)

    rmses: dict[float, float] = {}
    for noise_rel, alpha_val, lam_val in (
        (1e-3, 3e-4, 1e-3),
        (1e-2, 3e-3, 1e-2),
    ):
        ds_noisy, _ = inject_dataset_noise(ds, noise_level_rel=noise_rel, seed=17)
        conn_n = assemble_connecting_matrix(ds_noisy.D, basis, ds.grid, quadrature="simpson")
        funcs_n = build_harmonic_functionals(space, ds_noisy, quadrature="simpson")

        fa = pick_boundary_distances_from_traces(
            ds_noisy.D,
            ds.grid.times,
            ds.dof_coords,
            ds.dt_s,
            G_x=ds.G_x,
            U_rec=ds_noisy.U_rec,
            receiver_coords=ds.receiver_coords,
        )
        provider_fa = make_first_arrival_provider(fa)

        coord_n = reconstruct_coordinate_transform(
            space=space,
            dataset=ds_noisy,
            K_tilde=conn_n.K_tilde,
            G=G,
            functionals=funcs_n,
            distance_provider=provider_fa,
            y_coords=y_coords,
            s_grid=s_grid,
            h=h,
            alpha=alpha_val,
            solver="direct",
            n_workers=2,
        )
        ws_n = recover_wave_speed(coord_n, lam=lam_val, anchor_boundary=True)
        interior = (s_grid >= 0.12) & (s_grid <= 0.42)
        mask_i = ws_n.valid_mask & interior[None, :]
        assert np.sum(mask_i) >= 40
        c_rmse = float(np.sqrt(np.mean((ws_n.c_hat[mask_i] - 1.0) ** 2)))
        assert np.isfinite(c_rmse) and c_rmse < 0.25, (
            f"Blind noisy recovery blew up at noise={noise_rel}: RMSE={c_rmse:.4f}"
        )
        rmses[noise_rel] = c_rmse

    # Smooth degradation: 1e-3 noise stays well-behaved and below 0.12
    assert rmses[1e-3] < 0.12, f"1e-3 noisy RMSE too high: {rmses[1e-3]:.4f}"


def test_wavespeed_jacobian_fold_masking_and_short_rays() -> None:
    """Verify Jacobian fold detection and 4-point ray fallback without boundary anchor."""
    y_coords = np.column_stack([np.linspace(-1.0, 1.0, 5), np.zeros(5)])
    s_grid = np.linspace(0.1, 0.4, 4)
    s_eff = s_grid + 0.01

    # Synthetic constant-speed grid: Phi(y, s) = (y, -s)
    coords = np.zeros((5, 4, 2), dtype=np.float64)
    for i in range(5):
        coords[i, :, 0] = y_coords[i, 0]
        coords[i, :, 1] = -s_eff

    ct = CoordinateTransformResult(
        y_coords=y_coords,
        s_grid=s_grid,
        s_eff=s_eff,
        h=0.02,
        alpha=1e-4,
        coords=coords,
        volumes=np.ones((5, 4)),
        valid_mask=np.ones((5, 4), dtype=bool),
        solve_info={},
    )
    # 4 points with anchor_boundary=False exercises CubicSpline fallback cleanly
    ws_4 = recover_wave_speed(ct, lam=None, anchor_boundary=False)
    assert np.all(ws_4.valid_mask)
    np.testing.assert_allclose(ws_4.c_hat, 1.0, atol=1e-12)

    # Introduce an artificial fold at deepest slice on center ray (x1 crosses neighbors)
    s_grid_6 = np.linspace(0.1, 0.6, 6)
    s_eff_6 = s_grid_6 + 0.01
    coords_fold = np.zeros((5, 6, 2), dtype=np.float64)
    for i in range(5):
        coords_fold[i, :, 0] = y_coords[i, 0] * (1.0 - 2.2 * s_eff_6)  # folds past s_eff > 1/2.2 ~ 0.45
        coords_fold[i, :, 1] = -s_eff_6

    ct_fold = CoordinateTransformResult(
        y_coords=y_coords,
        s_grid=s_grid_6,
        s_eff=s_eff_6,
        h=0.02,
        alpha=1e-4,
        coords=coords_fold,
        volumes=np.ones((5, 6)),
        valid_mask=np.ones((5, 6), dtype=bool),
        solve_info={},
    )
    ws_fold = recover_wave_speed(ct_fold, lam=1e-8, anchor_boundary=True, mask_jacobian_folds=True)
    assert ws_fold.spline_params["n_folds_masked"] > 0
    # Shallow slices (s_eff < 0.35) remain valid, deepest folded slice is masked
    assert np.all(ws_fold.valid_mask[:, :2])
    assert not np.any(ws_fold.valid_mask[:, -1])


def test_wavespeed_volume_weighted_and_discrepancy_guarded_spline() -> None:
    """Verify cap-volume weighting and 2nd-difference Morozov discrepancy guard in recover_wave_speed."""
    n_y, n_s = 8, 25
    y_coords = np.column_stack([np.linspace(-0.7, 0.7, n_y), np.zeros(n_y)])
    s_grid = np.linspace(0.05, 0.65, n_s)
    s_eff = s_grid + 0.02

    # Smooth curved rays with exact speed c(s) = 1.0 + 0.4 * s_eff (vertical x_2 = -(s + 0.2 s^2))
    coords_clean = np.zeros((n_y, n_s, 2), dtype=np.float64)
    for i in range(n_y):
        coords_clean[i, :, 0] = y_coords[i, 0]
        coords_clean[i, :, 1] = -(s_eff + 0.2 * s_eff**2)
    c_true = 1.0 + 0.4 * s_eff  # (n_s,)

    # Heteroscedastic volumes: shallow caps large (~1.0), deep caps small (~0.15)
    vol_profile = np.linspace(1.2, 0.15, n_s)
    volumes = np.tile(vol_profile[None, :], (n_y, 1))

    # 1. Clean data: weighted + discrepancy-guarded spline remains accurate
    ct_clean = CoordinateTransformResult(
        y_coords=y_coords,
        s_grid=s_grid,
        s_eff=s_eff,
        h=0.04,
        alpha=1e-3,
        coords=coords_clean,
        volumes=volumes,
        valid_mask=np.ones((n_y, n_s), dtype=bool),
        solve_info={},
    )
    ws_clean = recover_wave_speed(
        ct_clean, lam=None, anchor_boundary=True, weight_by_volume=True, discrepancy_guard=True
    )
    assert np.all(ws_clean.valid_mask)
    assert ws_clean.spline_params["n_discrepancy_triggered"] == 0
    rmse_clean = float(np.sqrt(np.mean((ws_clean.c_hat - c_true[None, :]) ** 2)))
    assert rmse_clean < 5e-3, f"Expected accurate clean recovery, got RMSE={rmse_clean:.4e}"

    # 2. Heteroscedastic noise (~ 0.004 / V) mimicking small-volume denominator amplification:
    #    weighted + discrepancy-guarded spline should outperform unweighted plain GCV.
    rng = np.random.default_rng(123)
    noise_std = 0.004 / volumes[:, :, None]
    coords_noisy = coords_clean + rng.normal(0.0, noise_std, size=coords_clean.shape)
    ct_noisy = CoordinateTransformResult(
        y_coords=y_coords,
        s_grid=s_grid,
        s_eff=s_eff,
        h=0.04,
        alpha=1e-3,
        coords=coords_noisy,
        volumes=volumes,
        valid_mask=np.ones((n_y, n_s), dtype=bool),
        solve_info={},
    )
    ws_plain = recover_wave_speed(ct_noisy, lam=None, anchor_boundary=True)
    ws_robust = recover_wave_speed(
        ct_noisy, lam=None, anchor_boundary=True, weight_by_volume=True, discrepancy_guard=True
    )
    rmse_plain = float(np.sqrt(np.mean((ws_plain.c_hat - c_true[None, :]) ** 2)))
    rmse_robust = float(np.sqrt(np.mean((ws_robust.c_hat - c_true[None, :]) ** 2)))
    assert ws_robust.spline_params["n_discrepancy_triggered"] > 0
    assert rmse_robust < rmse_plain, (
        f"Expected weighted+discrepancy spline ({rmse_robust:.4f}) to beat plain GCV ({rmse_plain:.4f})"
    )

    # 3. Parameter validation guards
    with pytest.raises(ValueError, match="volume_weight_power"):
        recover_wave_speed(ct_clean, volume_weight_power=-1.0)
    with pytest.raises(ValueError, match="anchor_weight"):
        recover_wave_speed(ct_clean, anchor_weight=0.0)
    with pytest.raises(ValueError, match="discrepancy_tau"):
        recover_wave_speed(ct_clean, discrepancy_tau=-0.1)
