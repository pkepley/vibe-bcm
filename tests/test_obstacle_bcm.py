"""Staged verification suite (Stages 0-3) for the Inverse Obstacle Problem via BCM (arXiv:1210.0689).

Stages:
  - Unit tests: obstacle descriptors, perforated Gmsh tags, dirichlet_tags guard,
    radius extraction, and analytical hull metrics.
  - Stage 0: Perforated-domain operator & identity sanity (reciprocity, Blagoveshchenskii,
    PSD spectrum, and sound-hard volume identity) across square & disk, N-to-D & D-to-N,
    and divergence & non-divergence PDE forms.
  - Stage 1 (Benchmark 1): Exact paper reproduction on [0, 1]^2 (c=1, T=1.0, bottom edge)
    with independent non-nested meshes: slab calibration (noiseless, 14 dB, 7 dB SNR),
    disk & rotated-square probing/hulls, and D-to-N with extended receiver aperture R.
  - Stage 2 (Benchmarks 2 & 3): Curved constant-speed disk (full vs partial arc, N-to-D &
    D-to-N) and heterogeneous two-lens disk (FEniCSxEikonalOracle geodesic probing under
    both divergence and non-divergence forms, N-to-D & D-to-N).
  - Stage 3 (Benchmark 4): Multi-obstacle two-disk corridor resolution & hull vs. obstacle
    distinction (single-sided vs. full boundary).
"""

from __future__ import annotations

from functools import partial
import math
import os
import pickle

from dolfinx import fem
from mpi4py import MPI
import numpy as np
import pytest

from bcm import (
    AffineGaussianSpeed,
    BSplineBasis,
    BoundaryControlSpace,
    CalibratedVolumeEstimator,
    CircularArcCurve,
    CubicBSplineBasis,
    DiskObstacle,
    EllipseObstacle,
    FEniCSxEikonalOracle,
    GeometricBoundaryBasis,
    LineSegmentCurve,
    OBSTACLE_TAG,
    PolygonObstacle,
    WaveSolverForwardAdapter,
    WaveSolverWorkerFactory,
    assemble_connecting_matrix,
    build_volume_rhs_from_dataset,
    check_blagoveshchenskii_identity,
    check_connecting_matrix_spectrum,
    check_discrete_reciprocity,
    check_volume_functional_identity,
    coarsen_boundary_mesh_1d,
    compute_exact_accessible_hull,
    create_perforated_disk_2d,
    create_perforated_rectangle_2d,
    evaluate_hull_metrics,
    extract_obstacle_free_radius,
    inject_dataset_noise,
    make_disk_eval_grid,
    make_rectangle_eval_grid,
    make_two_lens_speed,
    noise_level_rel_to_snr_db,
    probe_obstacle_radii,
    reconstruct_accessible_hull,
    record_response_tensor,
    snr_db_to_noise_level_rel,
)
from wave_solver import (
    BoundaryRefinementSpec,
    SolverConfig,
    TimeStepperConfig,
    WaveProblem,
    WaveSolver,
    create_adapted_disk_2d,
)

_N_WORKERS = min(4, max(1, os.cpu_count() or 1))


_SQUARE_SPEED = AffineGaussianSpeed(c0=1.0, grad=(0.2, 0.1))


# ---------------------------------------------------------------------------
# Unit tests: descriptors, perforated meshing, dirichlet_tags guard, hull API
# ---------------------------------------------------------------------------


def test_unit_obstacle_descriptors_and_pickling() -> None:
    """Verify containment, exact distances, boundary sampling, and picklability."""
    disk = DiskObstacle(center=(0.5, 0.5), radius=0.3)
    sq = PolygonObstacle.rotated_square(center=(0.5, 0.5), side=0.424, angle=math.pi / 4.0)
    ell_h = EllipseObstacle(center=(0.5, 0.5), rx=0.25, ry=0.15, angle=0.3)
    ell_v = EllipseObstacle(center=(0.5, 0.5), rx=0.12, ry=0.22, angle=-0.2)

    for obs in (disk, sq, ell_h, ell_v):
        assert pickle.loads(pickle.dumps(obs)) == obs
        assert bool(obs.contains_points(np.array([[0.5, 0.5]]))[0])
        assert not bool(obs.contains_points(np.array([[0.01, 0.01]]))[0])
        assert obs.distance_to_point(np.array([0.5, 0.5])) == 0.0
        bpts = obs.sample_boundary(128)
        assert bpts.shape[1] == 2 and bpts.shape[0] >= 128

    # Exact Euclidean distance checks
    assert math.isclose(disk.distance_to_point(np.array([0.5, 0.0])), 0.2, rel_tol=1e-12)
    assert math.isclose(
        disk.distance_to_point(np.array([0.0, 0.0])), math.sqrt(0.5) - 0.3, rel_tol=1e-12
    )
    # Rotated square bottom vertex is at (0.5, 0.5 - 0.424/sqrt(2))
    half_diag = 0.424 / math.sqrt(2.0)
    assert math.isclose(
        sq.distance_to_point(np.array([0.5, 0.0])), 0.5 - half_diag, rel_tol=1e-12
    )
    # Ellipse distance matches dense boundary minimum
    p_test = np.array([0.1, 0.2])
    d_ell = ell_h.distance_to_point(p_test)
    d_dense = float(np.min(np.linalg.norm(ell_h.sample_boundary(4096) - p_test[None, :], axis=1)))
    assert abs(d_ell - d_dense) < 1e-6


def test_unit_perforated_meshes_and_dirichlet_guard() -> None:
    """Verify perforated mesh tags and that dirichlet_tags excludes obstacle DOFs from B_dofs."""
    obs_rect = (DiskObstacle((0.5, 0.5), 0.25),)
    mb_r = create_perforated_rectangle_2d(obstacles=obs_rect, h_scale=0.12, comm=MPI.COMM_SELF)
    assert mb_r.facet_tags is not None
    assert set(np.unique(mb_r.facet_tags.values).tolist()) == {1, 2, 3, 4, OBSTACLE_TAG}

    obs_disk = (DiskObstacle((0.2, 0.25), 0.22),)
    mb_d = create_perforated_disk_2d(
        obstacles=obs_disk,
        arc_angles=(-2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0),
        h_scale=0.15,
        mesh_order=2,
        comm=MPI.COMM_SELF,
    )
    assert mb_d.facet_tags is not None
    assert set(np.unique(mb_d.facet_tags.values).tolist()) == {1, 2, OBSTACLE_TAG}

    tc = TimeStepperConfig.suzuki4(dt=0.01, t_end=0.1)
    sc = SolverConfig(degree=2)

    # Guarded: dirichlet_tags=(1, 2) keeps OBSTACLE_TAG DOFs strictly in interior_dofs (sound-hard)
    prob_safe = WaveProblem(
        mesh=mb_d.mesh,
        c=1.0,
        facet_tags=mb_d.facet_tags,
        bc_type="dirichlet",
        dirichlet_tags=(1, 2),
    )
    with WaveSolver(prob_safe, tc, sc) as sol_safe:
        sol_safe.assemble()
        blk = sol_safe.dirichlet_blocks
        assert blk is not None
        obs_dofs = fem.locate_dofs_topological(sol_safe.V, 1, mb_d.facet_tags.find(OBSTACLE_TAG))
        assert obs_dofs.size > 0
        assert np.intersect1d(blk.boundary_dofs, obs_dofs).size == 0
        assert np.all(np.isin(obs_dofs, blk.interior_dofs))

    # Unguarded (dirichlet_tags=None) WOULD clamp obstacle DOFs — demonstrating necessity of the guard
    prob_unguarded = WaveProblem(
        mesh=mb_d.mesh, c=1.0, facet_tags=mb_d.facet_tags, bc_type="dirichlet"
    )
    with WaveSolver(prob_unguarded, tc, sc) as sol_un:
        sol_un.assemble()
        blk_un = sol_un.dirichlet_blocks
        assert blk_un is not None
        obs_dofs = fem.locate_dofs_topological(sol_un.V, 1, mb_d.facet_tags.find(OBSTACLE_TAG))
        assert np.all(np.isin(obs_dofs, blk_un.boundary_dofs))


def test_unit_radius_extraction_snr_and_hull_metrics() -> None:
    """Verify SNR dB conversion, radius extraction modes, and analytical hull metrics."""
    assert math.isclose(snr_db_to_noise_level_rel(14.0), 10.0 ** (-14.0 / 20.0), rel_tol=1e-14)
    assert math.isclose(snr_db_to_noise_level_rel(7.0), 10.0 ** (-7.0 / 20.0), rel_tol=1e-14)
    assert math.isclose(noise_level_rel_to_snr_db(snr_db_to_noise_level_rel(14.0)), 14.0, rel_tol=1e-12)

    radii = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    dv_clean = np.array([0.0005, -0.001, -0.015, -0.04, -0.08])
    assert extract_obstacle_free_radius(radii, dv_clean, eps=0.005, rule="abs") == 0.2
    assert extract_obstacle_free_radius(radii, dv_clean, eps=0.005, rule="one_sided") == 0.2

    # Positive noise spike at r=0.1: abs triggers at 0.1 if first_crossing, one_sided ignores it
    dv_spike = np.array([0.02, -0.001, -0.015, -0.04, -0.08])
    assert (
        extract_obstacle_free_radius(
            radii, dv_spike, eps=0.005, rule="one_sided", crossing_mode="first_crossing"
        )
        == 0.2
    )
    assert (
        extract_obstacle_free_radius(
            radii, dv_spike, eps=0.005, rule="abs", crossing_mode="first_crossing", persistence=2
        )
        == 0.2
    )

    grid = make_rectangle_eval_grid(nx=120, ny=120)
    obs = DiskObstacle((0.5, 0.5), 0.3)
    y_pts = np.column_stack([np.linspace(0.0, 1.0, 41), np.zeros(41)])
    ex_hull, ex_r = compute_exact_accessible_hull(
        grid.points, grid.domain_mask, y_pts, T=1.0, obstacles=(obs,)
    )
    rec_exact = reconstruct_accessible_hull(grid.points, grid.domain_mask, y_pts, ex_r)
    m = evaluate_hull_metrics(rec_exact, ex_hull, grid.domain_mask, cell_area=grid.cell_area)
    assert m.iou == 1.0 and m.dice == 1.0 and m.fp_area == 0.0 and m.fn_area == 0.0

    # Slightly shrunk radii produce pure false positives (over-estimated hull)
    rec_shrunk = reconstruct_accessible_hull(
        grid.points, grid.domain_mask, y_pts, np.maximum(0.0, ex_r - 0.03)
    )
    m2 = evaluate_hull_metrics(rec_shrunk, ex_hull, grid.domain_mask, cell_area=grid.cell_area)
    assert m2.fp_area > 0.0 and m2.fn_area == 0.0 and 0.80 < m2.iou < 1.0


# ---------------------------------------------------------------------------
# Stage 0: Perforated-Domain Operator & Identity Sanity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("domain_kind", ["square", "disk"])
@pytest.mark.parametrize("bc_type", ["neumann", "dirichlet"])
@pytest.mark.parametrize("pde_form", ["divergence", "non_divergence"])
def test_stage0_perforated_operator_and_volume_identities(
    domain_kind: str,
    bc_type: str,
    pde_form: str,
) -> None:
    """Stage 0: reciprocity < 1e-10, Blagoveshchenskii < 1e-3, PSD spectrum, and volume identity < 1e-3."""
    T = 0.6
    basis = CubicBSplineBasis(T=T, n_ts=9)  # dt_s = 0.05
    grid = basis.recording_grid(substeps_per_spline=10)  # dt_r = 0.005
    tc = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T, n_steps=grid.n_tr - 1)
    # Row-sum lumped P1 gives exact machine-precision reciprocity (< 1e-12) for both N-to-D and D-to-N
    sc = SolverConfig(degree=1, mass_lumping=True, linear_solver="direct", record_every=0)

    if domain_kind == "square":
        c_fn = _SQUARE_SPEED
        mesh_fn = partial(
            create_perforated_rectangle_2d,
            x0=0.0,
            y0=0.0,
            lx=1.0,
            ly=1.0,
            obstacles=(DiskObstacle((0.5, 0.5), 0.2),),
            c_func=c_fn,
            h_scale=0.12,
            h_min=0.06,
            h_max=0.16,
            mesh_order=1,
        )
        gamma_tags = 1
        dirichlet_tags: tuple[int, ...] = (1, 2, 3, 4)
        receiver_tags: tuple[int, ...] = (1, 2, 3, 4)
    else:
        c_fn = make_two_lens_speed()
        mesh_fn = partial(
            create_perforated_disk_2d,
            center=(0.0, 0.0),
            radius=1.0,
            obstacles=(DiskObstacle((0.2, 0.2), 0.2),),
            c_func=c_fn,
            h_scale=0.22,
            h_min=0.10,
            h_max=0.28,
            mesh_order=1,
        )
        gamma_tags = 1
        dirichlet_tags = (1,)
        receiver_tags = (1,)

    factory = WaveSolverWorkerFactory(
        mesh_factory=mesh_fn,
        time_config=tc,
        solver_config=sc,
        c=c_fn,
        gamma_tags=gamma_tags,
        acquisition_mode="exact_galerkin",
        control_degree=1,
        pde_form=pde_form,
        bc_type=bc_type,
        dirichlet_tags=dirichlet_tags if bc_type == "dirichlet" else None,
        receiver_aperture_tags=receiver_tags if bc_type == "dirichlet" else None,
    )

    dataset = record_response_tensor(basis, grid, worker_factory=factory, n_workers=_N_WORKERS)
    conn = assemble_connecting_matrix(dataset.D, basis, grid)

    # 1. Discrete reciprocity < 1e-10
    recip = check_discrete_reciprocity(dataset.D)
    assert recip.max_rel_error < 1e-10, (
        f"Stage 0 reciprocity failed ({domain_kind}, {bc_type}, {pde_form}): "
        f"{recip.max_rel_error:.3e}"
    )

    # 2. Spectrum PSD check: lambda_min / lambda_max > -1e-4
    spec = check_connecting_matrix_spectrum(conn.M_mat, conn.K_tilde)
    assert spec.lambda_max > 0.0
    assert spec.lambda_min / spec.lambda_max > -1e-4, (
        f"Stage 0 PSD check failed ({domain_kind}, {bc_type}, {pde_form}): "
        f"lmin/lmax={spec.lambda_min / spec.lambda_max:.3e}"
    )

    # 3. Blagoveshchenskii & sound-hard volume identity < 1e-3
    adapter, space = factory()
    try:
        blag = check_blagoveshchenskii_identity(
            adapter, space, basis, conn.K_tilde, grid=grid, n_trials=3, seed=7
        )
        assert blag.max_rel_error < 1e-3, (
            f"Stage 0 Blagoveshchenskii failed ({domain_kind}, {bc_type}, {pde_form}): "
            f"{blag.max_rel_error:.3e}"
        )

        q_one = build_volume_rhs_from_dataset(dataset)
        vol_rep = check_volume_functional_identity(
            adapter, space, dataset, q_one, rng=11, n_trials=3
        )
        assert vol_rep.max_rel_error < 1e-3, (
            f"Stage 0 sound-hard volume identity failed ({domain_kind}, {bc_type}, {pde_form}): "
            f"{vol_rep.max_rel_error:.3e}"
        )
    finally:
        adapter.close()


# ---------------------------------------------------------------------------
# Stage 1: Exact Paper Reproduction (Benchmark 1)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def stage1_datasets() -> dict[str, object]:
    """Generate independent-mesh datasets for Benchmark 1 (background, disk, rotated square, D-to-N)."""
    T = 1.0
    basis = BSplineBasis.from_dt_s(T=T, dt_s=0.025, degree=3, right_unclamped=2)
    grid = basis.recording_grid(substeps_per_spline=6)  # dt_r = 0.025 / 6 ~ 0.00417
    tc = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T, n_steps=grid.n_tr - 1)
    sc = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    gamma_curve = LineSegmentCurve(
        start=(0.0, 0.0), end=(1.0, 0.0), outward_normal_vec=(0.0, -1.0)
    )
    geom_basis_n2d = GeometricBoundaryBasis(gamma_curve, n_panels=18, degree=1)

    obs_disk = DiskObstacle(center=(0.5, 0.5), radius=0.3)
    obs_sq = PolygonObstacle.rotated_square(center=(0.5, 0.5), side=0.424, angle=math.pi / 4.0)

    # Inverse-crime guard: independent, non-nested meshes (distinct h_scale & mesh_order)
    mesh_bg = partial(
        create_perforated_rectangle_2d,
        obstacles=(),
        c_func=1.0,
        h_scale=0.060,
        h_min=0.03,
        h_max=0.08,
        mesh_order=1,
    )
    mesh_disk = partial(
        create_perforated_rectangle_2d,
        obstacles=(obs_disk,),
        c_func=1.0,
        h_scale=0.048,
        h_min=0.02,
        h_max=0.065,
        mesh_order=2,
    )
    mesh_sq = partial(
        create_perforated_rectangle_2d,
        obstacles=(obs_sq,),
        c_func=1.0,
        h_scale=0.048,
        h_min=0.02,
        h_max=0.065,
        mesh_order=1,
    )

    common_n2d = dict(
        time_config=tc,
        solver_config=sc,
        c=1.0,
        gamma_tags=1,
        acquisition_mode="discrete_receivers",
        geom_basis=geom_basis_n2d,
        receiver_oversampling=4.0,
        receiver_quadrature="simpson",
        pde_form="divergence",
        bc_type="neumann",
    )
    ds_bg = record_response_tensor(
        basis, grid, worker_factory=WaveSolverWorkerFactory(mesh_factory=mesh_bg, **common_n2d), n_workers=_N_WORKERS
    )
    ds_disk = record_response_tensor(
        basis, grid, worker_factory=WaveSolverWorkerFactory(mesh_factory=mesh_disk, **common_n2d), n_workers=_N_WORKERS
    )
    ds_sq = record_response_tensor(
        basis, grid, worker_factory=WaveSolverWorkerFactory(mesh_factory=mesh_sq, **common_n2d), n_workers=_N_WORKERS
    )

    # Also verify optional D-to-N with extended causal receiver aperture R = dM on Benchmark 1a
    common_d2n = dict(
        time_config=tc,
        solver_config=sc,
        c=1.0,
        gamma_tags=1,
        acquisition_mode="discrete_receivers",
        geom_basis=geom_basis_n2d.with_zero_endpoints(),
        receiver_oversampling=4.0,
        receiver_quadrature="simpson",
        pde_form="divergence",
        bc_type="dirichlet",
        dirichlet_tags=(1, 2, 3, 4),
        receiver_aperture_tags=(1, 2, 3, 4),
        enforce_h01=True,
    )
    ds_bg_d2n = record_response_tensor(
        basis, grid, worker_factory=WaveSolverWorkerFactory(mesh_factory=mesh_bg, **common_d2n), n_workers=_N_WORKERS
    )
    ds_disk_d2n = record_response_tensor(
        basis, grid, worker_factory=WaveSolverWorkerFactory(mesh_factory=mesh_disk, **common_d2n), n_workers=_N_WORKERS
    )

    return {
        "T": T,
        "obs_disk": obs_disk,
        "obs_sq": obs_sq,
        "ds_bg": ds_bg,
        "ds_disk": ds_disk,
        "ds_sq": ds_sq,
        "ds_bg_d2n": ds_bg_d2n,
        "ds_disk_d2n": ds_disk_d2n,
    }


def test_stage1_slab_calibration_noiseless_14db_7db(stage1_datasets: dict[str, object]) -> None:
    """Stage 1: Slab calibration on Sigma_circle for noiseless, 14 dB SNR, and 7 dB SNR."""
    ds_bg = stage1_datasets["ds_bg"]
    ds_disk = stage1_datasets["ds_disk"]
    radii = np.linspace(0.1, 0.5, 17)
    before = radii <= 0.2 + 1e-12
    after = radii >= 0.35 - 1e-12

    # 1. Noiseless calibration
    est_clean = CalibratedVolumeEstimator(ds_disk, ds_bg, support_mode="nodal")
    alpha_clean = max(1e-4, 2.0 * est_clean.spd_alpha_floor())
    slab_clean = est_clean.evaluate_slab_curve(radii, alpha=alpha_clean)
    assert np.max(np.abs(slab_clean.delta_v[before])) < 3e-3
    assert np.all(slab_clean.delta_v[after] < -0.025)
    assert slab_clean.delta_v[-1] < -0.09

    # 2. 14 dB SNR (~20% RMS noise injected into obstacle dataset only)
    ds_14db, _ = inject_dataset_noise(ds_disk, snr_db_to_noise_level_rel(14.0), seed=14)
    est_14db = CalibratedVolumeEstimator(ds_14db, ds_bg, support_mode="nodal")
    alpha_14 = max(1e-3, 2.5 * est_14db.spd_alpha_floor())
    slab_14 = est_14db.evaluate_slab_curve(radii, alpha=alpha_14)
    assert np.max(np.abs(slab_14.delta_v[before])) < 1.5e-2
    assert np.all(slab_14.delta_v[after] < -0.010)
    assert slab_14.delta_v[-1] < -0.05

    # 3. 7 dB SNR (~45% RMS noise): regularization stabilizes solve while calibration removes bias
    ds_7db, _ = inject_dataset_noise(ds_disk, snr_db_to_noise_level_rel(7.0), seed=7)
    est_7db = CalibratedVolumeEstimator(ds_7db, ds_bg, support_mode="nodal")
    alpha_7 = max(5e-3, 2.5 * est_7db.spd_alpha_floor())
    slab_7 = est_7db.evaluate_slab_curve(radii, alpha=alpha_7)
    # Exact obstacle-free slab volume at r = 0.2 on [0, 1]^2 is 0.2
    idx_02 = int(np.argmin(np.abs(radii - 0.2)))
    uncalibrated_bias = abs(slab_7.v_background[idx_02] - 0.2)
    calibrated_err = abs(slab_7.delta_v[idx_02])
    assert uncalibrated_bias > 1e-2  # strong regularization causes systematic underestimation
    assert calibrated_err < 0.5 * uncalibrated_bias  # background calibration cancels bias
    assert slab_7.delta_v[-1] < -0.02
    assert slab_7.delta_v[-1] < float(np.min(slab_7.delta_v[before])) - 0.015


def test_stage1_disk_and_rotated_square_hulls(stage1_datasets: dict[str, object]) -> None:
    """Stage 1: Probing & accessible hull for disk (noiseless, 14 dB, D-to-N) and rotated square."""
    T = float(stage1_datasets["T"])
    ds_bg = stage1_datasets["ds_bg"]
    ds_disk = stage1_datasets["ds_disk"]
    ds_sq = stage1_datasets["ds_sq"]
    obs_disk = stage1_datasets["obs_disk"]
    obs_sq = stage1_datasets["obs_sq"]

    grid = make_rectangle_eval_grid(nx=160, ny=160)
    probe_pts = np.column_stack([np.linspace(0.05, 0.95, 19), np.zeros(19)])
    dense_gamma = np.column_stack([np.linspace(0.0, 1.0, 101), np.zeros(101)])
    radii = np.linspace(0.1, 0.5, 25)

    # (a) Disk obstacle — noiseless N-to-D
    exact_disk, _ = compute_exact_accessible_hull(
        grid.points, grid.domain_mask, dense_gamma, T=T, obstacles=(obs_disk,)
    )
    est_disk = CalibratedVolumeEstimator(ds_disk, ds_bg, support_mode="nodal")
    alpha_clean = max(1e-4, 2.0 * est_disk.spd_alpha_floor())
    probe_disk = probe_obstacle_radii(
        est_disk, probe_pts, radii, alpha=alpha_clean, eps=1.5e-3, rule="one_sided"
    )
    rec_disk = reconstruct_accessible_hull(
        grid.points, grid.domain_mask, probe_pts, probe_disk.estimated_radii
    )
    m_disk = evaluate_hull_metrics(rec_disk, exact_disk, grid.domain_mask, grid.cell_area)
    assert m_disk.iou > 0.85, f"Stage 1a noiseless disk IoU too low: {m_disk.iou:.3f}"

    # (a) Disk obstacle — 14 dB SNR N-to-D
    ds_14db, _ = inject_dataset_noise(ds_disk, snr_db_to_noise_level_rel(14.0), seed=14)
    est_14db = CalibratedVolumeEstimator(ds_14db, ds_bg, support_mode="nodal")
    alpha_14 = max(1e-3, 2.5 * est_14db.spd_alpha_floor())
    probe_14 = probe_obstacle_radii(
        est_14db, probe_pts, radii, alpha=alpha_14, eps=2e-3, rule="one_sided"
    )
    rec_14 = reconstruct_accessible_hull(
        grid.points, grid.domain_mask, probe_pts, probe_14.estimated_radii
    )
    m_14 = evaluate_hull_metrics(rec_14, exact_disk, grid.domain_mask, grid.cell_area)
    assert m_14.iou > 0.75, f"Stage 1a 14 dB disk IoU too low: {m_14.iou:.3f}"

    # (b) Rotated square obstacle — noiseless N-to-D
    exact_sq, _ = compute_exact_accessible_hull(
        grid.points, grid.domain_mask, dense_gamma, T=T, obstacles=(obs_sq,)
    )
    est_sq = CalibratedVolumeEstimator(ds_sq, ds_bg, support_mode="nodal")
    alpha_sq = max(1e-4, 2.0 * est_sq.spd_alpha_floor())
    probe_sq = probe_obstacle_radii(
        est_sq, probe_pts, radii, alpha=alpha_sq, eps=1.5e-3, rule="one_sided"
    )
    rec_sq = reconstruct_accessible_hull(
        grid.points, grid.domain_mask, probe_pts, probe_sq.estimated_radii
    )
    m_sq = evaluate_hull_metrics(rec_sq, exact_sq, grid.domain_mask, grid.cell_area)
    assert m_sq.iou > 0.85, f"Stage 1b noiseless rotated-square IoU too low: {m_sq.iou:.3f}"

    # (a) Optional D-to-N with extended receiver aperture R = dM
    est_d2n = CalibratedVolumeEstimator(
        stage1_datasets["ds_disk_d2n"],
        stage1_datasets["ds_bg_d2n"],
        support_mode="nodal",
        sobolev_beta_t=1e-3,
        sobolev_beta_x=1e-3,
    )
    alpha_d2n = max(1e-3, 2.0 * est_d2n.spd_alpha_floor())
    probe_d2n = probe_obstacle_radii(
        est_d2n, probe_pts, radii, alpha=alpha_d2n, eps=2e-3, rule="one_sided"
    )
    rec_d2n = reconstruct_accessible_hull(
        grid.points, grid.domain_mask, probe_pts, probe_d2n.estimated_radii
    )
    m_d2n = evaluate_hull_metrics(rec_d2n, exact_disk, grid.domain_mask, grid.cell_area)
    assert m_d2n.iou > 0.80, f"Stage 1a D-to-N disk IoU too low: {m_d2n.iou:.3f}"


# ---------------------------------------------------------------------------
# Stage 2: Curved & Heterogeneous Generalization (Benchmarks 2 & 3)
# ---------------------------------------------------------------------------


def test_stage2_benchmark2_curved_disk_full_and_partial_aperture() -> None:
    """Stage 2 (Benchmark 2): Constant-speed curved unit disk, full vs partial arc, N-to-D & D-to-N."""
    T = 1.0
    basis = BSplineBasis.from_dt_s(T=T, dt_s=0.025, degree=3, right_unclamped=2)
    grid = basis.recording_grid(substeps_per_spline=6)
    tc = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T, n_steps=grid.n_tr - 1)
    sc = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    obs = DiskObstacle(center=(0.2, 0.25), radius=0.25)
    eval_grid = make_disk_eval_grid(nx=160, ny=160)
    obs_mask = eval_grid.obstacle_mask((obs,))
    radii = np.linspace(0.15, 1.0, 35)

    # --- (a) Full aperture Gamma = dM ---
    curve_full = CircularArcCurve(center=(0.0, 0.0), radius=1.0, closed=True)
    gb_full = GeometricBoundaryBasis(curve_full, n_panels=28, degree=1)
    bref_full = BoundaryRefinementSpec.from_panel_width(
        gb_full.dof_coords, h_panel=curve_full.length / 28.0, elements_per_panel=2.5
    )
    mesh_bg_full = partial(
        create_perforated_disk_2d,
        obstacles=(),
        h_scale=0.14,
        h_min=0.04,
        h_max=0.18,
        mesh_order=2,
        boundary_refinement=bref_full,
    )
    mesh_obs_full = partial(
        create_perforated_disk_2d,
        obstacles=(obs,),
        h_scale=0.11,
        h_min=0.03,
        h_max=0.15,
        mesh_order=2,
        boundary_refinement=bref_full,
    )
    thetas_full = np.linspace(0.0, 2.0 * math.pi, 28, endpoint=False)
    probes_full = np.column_stack([np.cos(thetas_full), np.sin(thetas_full)])
    dense_full = np.column_stack(
        [np.cos(np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False)),
         np.sin(np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False))]
    )
    exact_hull_full, _ = compute_exact_accessible_hull(
        eval_grid.points, eval_grid.domain_mask, dense_full, T=T, obstacles=(obs,)
    )
    # Full aperture should have essentially no shadow beyond the obstacle itself
    m_shadow = evaluate_hull_metrics(exact_hull_full, obs_mask, eval_grid.domain_mask, eval_grid.cell_area)
    assert m_shadow.iou > 0.95

    hulls_full: dict[str, np.ndarray] = {}
    for bc_type in ("neumann", "dirichlet"):
        fac_kw = dict(
            time_config=tc,
            solver_config=sc,
            c=1.0,
            gamma_tags=1,
            acquisition_mode="discrete_receivers",
            geom_basis=gb_full,
            receiver_oversampling=4.0,
            receiver_quadrature="simpson",
            pde_form="divergence",
            bc_type=bc_type,
            dirichlet_tags=(1,) if bc_type == "dirichlet" else None,
        )
        ds_bg = record_response_tensor(
            basis, grid, worker_factory=WaveSolverWorkerFactory(mesh_factory=mesh_bg_full, **fac_kw), n_workers=_N_WORKERS
        )
        ds_obs = record_response_tensor(
            basis, grid, worker_factory=WaveSolverWorkerFactory(mesh_factory=mesh_obs_full, **fac_kw), n_workers=_N_WORKERS
        )
        est = CalibratedVolumeEstimator(
            ds_obs,
            ds_bg,
            support_mode="nodal",
            sobolev_beta_t=1e-3 if bc_type == "dirichlet" else 0.0,
            sobolev_beta_x=1e-3 if bc_type == "dirichlet" else 0.0,
        )
        alpha = max(1e-3 if bc_type == "dirichlet" else 2e-4, 2.0 * est.spd_alpha_floor())
        eps = 2.5e-3 if bc_type == "dirichlet" else 5e-4
        pr = probe_obstacle_radii(est, probes_full, radii, alpha=alpha, eps=eps, rule="one_sided")
        rec = reconstruct_accessible_hull(eval_grid.points, eval_grid.domain_mask, probes_full, pr.estimated_radii)
        m = evaluate_hull_metrics(rec, exact_hull_full, eval_grid.domain_mask, eval_grid.cell_area)
        assert m.iou > 0.80, f"Benchmark 2a ({bc_type}) full-aperture IoU too low: {m.iou:.3f}"
        hulls_full[bc_type] = rec

    agree_full = evaluate_hull_metrics(
        hulls_full["dirichlet"], hulls_full["neumann"], eval_grid.domain_mask, eval_grid.cell_area
    )
    assert agree_full.iou > 0.78, f"Benchmark 2a N-to-D vs D-to-N agreement low: {agree_full.iou:.3f}"

    # --- (b) Partial aperture arc theta in [-2*pi/3, 2*pi/3] ---
    arc = (-2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0)
    curve_part = CircularArcCurve(center=(0.0, 0.0), radius=1.0, theta0=arc[0], theta1=arc[1], closed=False)
    gb_part = GeometricBoundaryBasis(curve_part, n_panels=24, degree=1)
    bref_part = BoundaryRefinementSpec.from_panel_width(
        gb_part.dof_coords, h_panel=curve_part.length / 24.0, elements_per_panel=2.5
    )
    mesh_bg_part = partial(
        create_perforated_disk_2d,
        obstacles=(),
        arc_angles=arc,
        h_scale=0.14,
        h_min=0.04,
        h_max=0.18,
        mesh_order=2,
        boundary_refinement=bref_part,
    )
    mesh_obs_part = partial(
        create_perforated_disk_2d,
        obstacles=(obs,),
        arc_angles=arc,
        h_scale=0.11,
        h_min=0.03,
        h_max=0.15,
        mesh_order=2,
        boundary_refinement=bref_part,
    )
    # Probe at boundary control nodes of Gamma (avoiding mid-panel cone-tip clipping)
    probes_part_all = gb_part.dof_coords[:, :2].copy()
    probes_part_int = gb_part.dof_coords[1:-1, :2].copy()
    exact_hull_part, _ = compute_exact_accessible_hull(
        eval_grid.points, eval_grid.domain_mask, probes_part_all, T=T, obstacles=(obs,)
    )
    exact_hull_part_h01, _ = compute_exact_accessible_hull(
        eval_grid.points, eval_grid.domain_mask, probes_part_int, T=T, obstacles=(obs,)
    )
    # Partial arc hull is strictly larger than full-aperture obstacle due to back shadow
    assert np.sum(exact_hull_part) > np.sum(obs_mask)

    hulls_part: dict[str, np.ndarray] = {}
    for bc_type in ("neumann", "dirichlet"):
        gb_use = gb_part.with_zero_endpoints() if bc_type == "dirichlet" else gb_part
        probes_use = probes_part_int if bc_type == "dirichlet" else probes_part_all
        ex_hull_use = exact_hull_part_h01 if bc_type == "dirichlet" else exact_hull_part
        fac_kw = dict(
            time_config=tc,
            solver_config=sc,
            c=1.0,
            gamma_tags=1,
            acquisition_mode="discrete_receivers",
            geom_basis=gb_use,
            receiver_oversampling=4.0,
            receiver_quadrature="simpson",
            pde_form="divergence",
            bc_type=bc_type,
            dirichlet_tags=(1, 2) if bc_type == "dirichlet" else None,
            receiver_aperture_tags=(1, 2) if bc_type == "dirichlet" else None,
            enforce_h01=True,
        )
        ds_bg = record_response_tensor(
            basis, grid, worker_factory=WaveSolverWorkerFactory(mesh_factory=mesh_bg_part, **fac_kw), n_workers=_N_WORKERS
        )
        ds_obs = record_response_tensor(
            basis, grid, worker_factory=WaveSolverWorkerFactory(mesh_factory=mesh_obs_part, **fac_kw), n_workers=_N_WORKERS
        )
        est = CalibratedVolumeEstimator(
            ds_obs,
            ds_bg,
            support_mode="nodal",
            sobolev_beta_t=1e-3 if bc_type == "dirichlet" else 0.0,
            sobolev_beta_x=1e-3 if bc_type == "dirichlet" else 0.0,
        )
        alpha = max(1e-3 if bc_type == "dirichlet" else 2e-4, 2.0 * est.spd_alpha_floor())
        eps = 3.0e-3 if bc_type == "dirichlet" else 2.5e-3
        pr = probe_obstacle_radii(est, probes_use, radii, alpha=alpha, eps=eps, rule="one_sided")
        rec = reconstruct_accessible_hull(eval_grid.points, eval_grid.domain_mask, probes_use, pr.estimated_radii)
        m = evaluate_hull_metrics(rec, ex_hull_use, eval_grid.domain_mask, eval_grid.cell_area)
        assert m.iou > 0.78, f"Benchmark 2b ({bc_type}) partial-aperture IoU too low: {m.iou:.3f}"
        # Store interior-probe hull for fair N-to-D vs D-to-N comparison
        if bc_type == "neumann":
            hulls_part[bc_type] = reconstruct_accessible_hull(
                eval_grid.points, eval_grid.domain_mask, probes_part_int, pr.estimated_radii[1:-1]
            )
        else:
            hulls_part[bc_type] = rec

    agree_part = evaluate_hull_metrics(
        hulls_part["dirichlet"], hulls_part["neumann"], eval_grid.domain_mask, eval_grid.cell_area
    )
    assert agree_part.iou > 0.78, f"Benchmark 2b N-to-D vs D-to-N agreement low: {agree_part.iou:.3f}"


def test_stage2_benchmark3_heterogeneous_two_lens_disk() -> None:
    """Stage 2 (Benchmark 3): Heterogeneous two-lens disk, divergence vs non-divergence, N-to-D & D-to-N."""
    c_fn = make_two_lens_speed()
    T = 0.9
    basis = BSplineBasis.from_dt_s(T=T, dt_s=0.025, degree=3, right_unclamped=2)
    grid = basis.recording_grid(substeps_per_spline=6)
    tc = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T, n_steps=grid.n_tr - 1)
    sc = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    obs = DiskObstacle(center=(-0.25, 0.1), radius=0.2)
    curve = CircularArcCurve(center=(0.0, 0.0), radius=1.0, closed=True)
    gb = GeometricBoundaryBasis(curve, n_panels=28, degree=1)
    bref = BoundaryRefinementSpec.from_panel_width(
        gb.dof_coords, h_panel=curve.length / 28.0, elements_per_panel=2.5
    )
    mesh_bg = partial(
        create_perforated_disk_2d,
        obstacles=(),
        c_func=c_fn,
        h_scale=0.14,
        h_min=0.04,
        h_max=0.20,
        mesh_order=2,
        boundary_refinement=bref,
    )
    mesh_obs = partial(
        create_perforated_disk_2d,
        obstacles=(obs,),
        c_func=c_fn,
        h_scale=0.11,
        h_min=0.03,
        h_max=0.16,
        mesh_order=2,
        boundary_refinement=bref,
    )

    thetas = np.linspace(0.0, 2.0 * math.pi, 28, endpoint=False)
    probes = np.column_stack([np.cos(thetas), np.sin(thetas)])
    radii = np.linspace(0.15, 0.9, 31)
    eval_grid = make_disk_eval_grid(nx=140, ny=140)

    # Background FEniCSxEikonalOracle on obstacle-free unit disk
    eik_bundle = create_adapted_disk_2d(
        center=(0.0, 0.0), radius=1.0, c_func=c_fn, h_scale=0.09, h_min=0.04, h_max=0.14, mesh_order=2, comm=MPI.COMM_SELF
    )
    with FEniCSxEikonalOracle(
        eik_bundle.mesh,
        c=c_fn,
        facet_tags=eik_bundle.facet_tags,
        gamma_tags=1,
        eikonal_degree=2,
        betas_point=(2.0, 0.5, 0.12, 0.04),
    ) as oracle:
        exact_hull, exact_radii = compute_exact_accessible_hull(
            eval_grid.points,
            eval_grid.domain_mask,
            probes,
            T=T,
            obstacles=(obs,),
            distance_provider=oracle,
        )

        results: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for pde_form in ("divergence", "non_divergence"):
            for bc_type in ("neumann", "dirichlet"):
                fac_kw = dict(
                    time_config=tc,
                    solver_config=sc,
                    c=c_fn,
                    gamma_tags=1,
                    acquisition_mode="discrete_receivers",
                    geom_basis=gb,
                    receiver_oversampling=4.0,
                    receiver_quadrature="simpson",
                    pde_form=pde_form,
                    bc_type=bc_type,
                    dirichlet_tags=(1,) if bc_type == "dirichlet" else None,
                )
                ds_bg = record_response_tensor(
                    basis,
                    grid,
                    worker_factory=WaveSolverWorkerFactory(mesh_factory=mesh_bg, **fac_kw),
                    n_workers=_N_WORKERS,
                )
                ds_obs = record_response_tensor(
                    basis,
                    grid,
                    worker_factory=WaveSolverWorkerFactory(mesh_factory=mesh_obs, **fac_kw),
                    n_workers=_N_WORKERS,
                )
                est = CalibratedVolumeEstimator(
                    ds_obs,
                    ds_bg,
                    support_mode="nodal",
                    sobolev_beta_t=1e-3 if bc_type == "dirichlet" else 0.0,
                    sobolev_beta_x=1e-3 if bc_type == "dirichlet" else 0.0,
                )
                alpha = max(1e-3 if bc_type == "dirichlet" else 2e-4, 2.0 * est.spd_alpha_floor())
                # In non_divergence form dV = c^{-2} dx; obstacle lies inside the fast lens (c ~ 1.4 -> c^{-2} ~ 0.5)
                vol_scale = 0.5 if pde_form == "non_divergence" else 1.0
                eps = vol_scale * (2.0e-3 if bc_type == "dirichlet" else 5e-4)
                pr = probe_obstacle_radii(
                    est, probes, radii, alpha=alpha, eps=eps, distance_provider=oracle, rule="one_sided"
                )
                rec = reconstruct_accessible_hull(
                    eval_grid.points,
                    eval_grid.domain_mask,
                    probes,
                    pr.estimated_radii,
                    distance_provider=oracle,
                )
                m = evaluate_hull_metrics(rec, exact_hull, eval_grid.domain_mask, eval_grid.cell_area)
                assert m.iou > 0.72, (
                    f"Benchmark 3 ({pde_form}, {bc_type}) IoU too low: {m.iou:.3f} "
                    f"(fp={m.fp_area:.4f}, fn={m.fn_area:.4f}, dice={m.dice:.3f})"
                )
                results[(pde_form, bc_type)] = (pr.v_background, pr.estimated_radii, rec)

        # Raw volume curves differ substantially between divergence (dx) and non_divergence (c^{-2} dx)
        v_div = results[("divergence", "neumann")][0]
        v_nondiv = results[("non_divergence", "neumann")][0]
        rel_vol_diff = float(np.linalg.norm(v_div - v_nondiv) / np.linalg.norm(v_div))
        assert rel_vol_diff > 0.15, (
            f"Expected distinct raw volume measures dx vs c^-2 dx, got rel diff {rel_vol_diff:.3e}"
        )

        # Yet recovered radii and reconstructed hulls agree across both PDE forms and BC types
        for bc_type in ("neumann", "dirichlet"):
            r_div = results[("divergence", bc_type)][1]
            r_non = results[("non_divergence", bc_type)][1]
            assert float(np.mean(np.abs(r_div - r_non))) < 0.06
            m_pde = evaluate_hull_metrics(
                results[("divergence", bc_type)][2],
                results[("non_divergence", bc_type)][2],
                eval_grid.domain_mask,
                eval_grid.cell_area,
            )
            assert m_pde.iou > 0.78, (
                f"Benchmark 3 div vs non_div hull agreement low ({bc_type}): {m_pde.iou:.3f}"
            )


# ---------------------------------------------------------------------------
# Stage 3: Multi-Obstacle Resolution (Benchmark 4)
# ---------------------------------------------------------------------------


def test_stage3_benchmark4_two_disjoint_disks() -> None:
    """Stage 3 (Benchmark 4): Two disjoint disks on [0, 1]^2, single-sided vs full boundary."""
    T = 1.0
    # N-to-D supports quadratic temporal B-splines (degree=2), halving the leading ramp delay
    basis = BSplineBasis.from_dt_s(T=T, dt_s=0.02, degree=2, right_unclamped=1)
    grid = basis.recording_grid(substeps_per_spline=5)
    tc = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T, n_steps=grid.n_tr - 1)
    sc = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    obs_pair = (
        DiskObstacle(center=(0.3, 0.55), radius=0.15),
        DiskObstacle(center=(0.7, 0.55), radius=0.15),
    )
    eval_grid = make_rectangle_eval_grid(nx=160, ny=160)
    obs_mask = eval_grid.obstacle_mask(obs_pair)
    radii = np.linspace(0.1, 0.55, 46)

    mesh_bg = partial(
        create_perforated_rectangle_2d,
        obstacles=(),
        h_scale=0.060,
        h_min=0.03,
        h_max=0.08,
        mesh_order=1,
    )
    mesh_obs = partial(
        create_perforated_rectangle_2d,
        obstacles=obs_pair,
        h_scale=0.048,
        h_min=0.02,
        h_max=0.065,
        mesh_order=2,
    )

    # --- (a) Single-sided bottom edge Gamma = (0, 1) x {0} ---
    gamma_curve = LineSegmentCurve(
        start=(0.0, 0.0), end=(1.0, 0.0), outward_normal_vec=(0.0, -1.0)
    )
    gb_bot = GeometricBoundaryBasis(gamma_curve, n_panels=20, degree=1)
    common_bot = dict(
        time_config=tc,
        solver_config=sc,
        c=1.0,
        gamma_tags=1,
        acquisition_mode="discrete_receivers",
        geom_basis=gb_bot,
        receiver_oversampling=4.0,
        receiver_quadrature="simpson",
        pde_form="divergence",
        bc_type="neumann",
    )
    ds_bg_bot = record_response_tensor(
        basis, grid, worker_factory=WaveSolverWorkerFactory(mesh_factory=mesh_bg, **common_bot), n_workers=_N_WORKERS
    )
    ds_obs_bot = record_response_tensor(
        basis, grid, worker_factory=WaveSolverWorkerFactory(mesh_factory=mesh_obs, **common_bot), n_workers=_N_WORKERS
    )

    probes_bot = np.column_stack([np.linspace(0.05, 0.95, 19), np.zeros(19)])
    dense_bot = np.column_stack([np.linspace(0.0, 1.0, 101), np.zeros(101)])
    exact_hull_bot, _ = compute_exact_accessible_hull(
        eval_grid.points, eval_grid.domain_mask, dense_bot, T=T, obstacles=obs_pair
    )
    est_bot = CalibratedVolumeEstimator(ds_obs_bot, ds_bg_bot, support_mode="nodal")
    alpha_bot = max(1e-4, 2.0 * est_bot.spd_alpha_floor())
    pr_bot = probe_obstacle_radii(est_bot, probes_bot, radii, alpha=alpha_bot, eps=5e-4, rule="one_sided")
    rec_bot = reconstruct_accessible_hull(
        eval_grid.points, eval_grid.domain_mask, probes_bot, pr_bot.estimated_radii
    )
    m_bot = evaluate_hull_metrics(rec_bot, exact_hull_bot, eval_grid.domain_mask, eval_grid.cell_area)
    assert m_bot.iou > 0.85, f"Benchmark 4 single-sided IoU too low: {m_bot.iou:.3f}"

    # Corridor indentation check: center probe x=0.5 reaches further than probes directly under disks x=0.3, 0.7
    idx_left = int(np.argmin(np.abs(probes_bot[:, 0] - 0.3)))
    idx_mid = int(np.argmin(np.abs(probes_bot[:, 0] - 0.5)))
    idx_right = int(np.argmin(np.abs(probes_bot[:, 0] - 0.7)))
    assert pr_bot.estimated_radii[idx_mid] > pr_bot.estimated_radii[idx_left] + 0.015
    assert pr_bot.estimated_radii[idx_mid] > pr_bot.estimated_radii[idx_right] + 0.015

    # --- (b) Full boundary dM = tags (1, 2, 3, 4) ---
    # Matching outer-edge h_scale gives identical 1D boundary nodes on d[0,1]^2 while
    # Gmsh generates independent 2D interior triangulations around the curved cutouts.
    mesh_bg_full = partial(
        create_perforated_rectangle_2d,
        obstacles=(),
        h_scale=0.065,
        h_min=0.03,
        h_max=0.08,
        mesh_order=2,
    )
    mesh_obs_full = partial(
        create_perforated_rectangle_2d,
        obstacles=obs_pair,
        h_scale=0.065,
        h_min=0.03,
        h_max=0.08,
        mesh_order=2,
    )
    common_full = dict(
        time_config=tc,
        solver_config=sc,
        c=1.0,
        gamma_tags=(1, 2, 3, 4),
        acquisition_mode="exact_galerkin",
        control_degree=1,
        pde_form="divergence",
        bc_type="neumann",
    )
    fac_bg_full = WaveSolverWorkerFactory(mesh_factory=mesh_bg_full, **common_full)
    fac_obs_full = WaveSolverWorkerFactory(mesh_factory=mesh_obs_full, **common_full)
    ds_bg_full = record_response_tensor(basis, grid, worker_factory=fac_bg_full, n_workers=_N_WORKERS)
    ds_obs_full = record_response_tensor(basis, grid, worker_factory=fac_obs_full, n_workers=_N_WORKERS)

    ad_tmp, cs_bg_full = fac_bg_full()
    ad_tmp.close()

    # Align ds_obs_full boundary DOF ordering to ds_bg_full (exact same 1D boundary nodes, permuted after occ.cut)
    from dataclasses import replace
    from scipy.spatial import cKDTree

    dists_match, perm = cKDTree(ds_obs_full.dof_coords[:, :2]).query(ds_bg_full.dof_coords[:, :2], k=1)
    assert float(np.max(dists_match)) < 1e-12
    ds_obs_full = replace(
        ds_obs_full,
        D=ds_obs_full.D[perm, :, :][:, perm, :].copy(),
        G_x=ds_obs_full.G_x[perm, :][:, perm].tocsc(),
        b_x=ds_obs_full.b_x[perm].copy(),
        dof_coords=ds_obs_full.dof_coords[perm].copy(),
    )

    probes_full = cs_bg_full.dof_coords[:, :2].copy()
    s_dense = np.linspace(0.0, 1.0, 61)
    dense_full = np.vstack(
        [
            np.column_stack([s_dense, np.zeros_like(s_dense)]),
            np.column_stack([np.ones_like(s_dense), s_dense]),
            np.column_stack([s_dense, np.ones_like(s_dense)]),
            np.column_stack([np.zeros_like(s_dense), s_dense]),
        ]
    )
    exact_hull_full, _ = compute_exact_accessible_hull(
        eval_grid.points, eval_grid.domain_mask, dense_full, T=T, obstacles=obs_pair
    )
    est_full = CalibratedVolumeEstimator(
        ds_obs_full, ds_bg_full, control_space=cs_bg_full, support_mode="nodal"
    )
    alpha_full = max(1e-5, 2.0 * est_full.spd_alpha_floor())
    pr_full = probe_obstacle_radii(
        est_full, probes_full, radii, alpha=alpha_full, eps=1e-4, rule="one_sided"
    )
    rec_full = reconstruct_accessible_hull(
        eval_grid.points, eval_grid.domain_mask, probes_full, pr_full.estimated_radii
    )
    m_full = evaluate_hull_metrics(rec_full, exact_hull_full, eval_grid.domain_mask, eval_grid.cell_area)
    assert m_full.iou > 0.80, f"Benchmark 4 full-boundary IoU too low: {m_full.iou:.3f}"

    # Verify hull vs. obstacle distinction:
    # 1. Full dM dramatically removes the back shadow compared to single-sided Gamma
    assert m_full.reconstructed_hull_area < 0.70 * m_bot.reconstructed_hull_area
    # 2. Even with full dM, ball-complement hull H_Sigma(dM) strictly contains the narrow neck between disks
    obs_area = float(np.sum(obs_mask)) * eval_grid.cell_area
    assert m_full.exact_hull_area > obs_area * 1.05
    # 3. Front and back indentations between the two disks are carved out (point (0.5, 0.38) and (0.5, 0.72) are obstacle-free)
    for pt_free in (np.array([0.5, 0.38]), np.array([0.5, 0.72])):
        idx_pt = int(np.argmin(np.linalg.norm(eval_grid.points - pt_free[None, :], axis=1)))
        assert not bool(rec_full[idx_pt]), f"Expected corridor approach point {pt_free} to be obstacle-free."
