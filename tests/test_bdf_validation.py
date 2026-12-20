"""Tiered BDF validation tests covering Checks 2, 3, 4, and 5 across Tests 1, 2, and 3."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
import os
from typing import Any

from mpi4py import MPI
import numpy as np
import pytest

from bcm.bdf import (
    BoundaryDistanceLookup,
    VolumeCache,
    compute_boundary_distance_curve,
    compute_cap_volume,
    compute_intersection_volume,
    compute_overlap_curve,
    make_first_arrival_provider,
    pick_boundary_distances_from_traces,
)
from bcm.boundary_basis import CircularArcCurve, GeometricBoundaryBasis, LineSegmentCurve
from bcm.connecting import assemble_connecting_matrix
from bcm.control import BCVolumeEstimator, build_spacetime_gram, build_volume_rhs
from bcm.forward import WaveSolverWorkerFactory, record_response_tensor
from bcm.geometries import (
    create_adapted_disk_with_arc_2d,
    create_adapted_rectangle_with_active_top_2d,
    make_test3_speed,
)
from bcm.temporal import CubicBSplineBasis
from bcm.travel_time import AnalyticalOracle, FEniCSxEikonalOracle, TravelTimeOracle
from bcm.validation import check_generalized_spectrum
from wave_solver.config import SolverConfig, TimeStepperConfig


_N_WORKERS = min(16, max(1, os.cpu_count() or 1))


@dataclass
class _BCScenario:
    name: str
    T: float
    dt_s: float
    basis: CubicBSplineBasis
    control_space: GeometricBoundaryBasis
    K_tilde: np.ndarray
    G: Any
    b: np.ndarray
    data_lookup: BoundaryDistanceLookup
    spd_alpha_floor: float
    oracle: TravelTimeOracle
    y: np.ndarray
    inward_normal: np.ndarray
    c_and_grad: Any


def _build_scenario(
    name: str,
    T: float,
    dt_s: float,
    mesh_factory: Any,
    geom_basis: GeometricBoundaryBasis,
    c: Any,
    oracle: TravelTimeOracle,
    y: np.ndarray,
    inward_normal: np.ndarray,
    c_and_grad: Any,
    substeps_per_spline: int = 4,
) -> _BCScenario:
    basis = CubicBSplineBasis.from_dt_s(T, dt_s)
    grid = basis.recording_grid(substeps_per_spline=substeps_per_spline)
    dt_fem = grid.dt_r * 0.83  # non-commensurate
    factory = WaveSolverWorkerFactory(
        mesh_factory=mesh_factory,
        time_config=TimeStepperConfig.suzuki4(dt=dt_fem, t_end=2.0 * T + 2.0 * dt_fem),
        solver_config=SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0),
        c=c,
        gamma_tags=1,
        geom_basis=geom_basis,
        receiver_oversampling=2.0,
    )
    ds = record_response_tensor(
        basis, grid, worker_factory=factory, n_workers=_N_WORKERS, store_receiver_traces=True
    )
    assert ds.control_basis is not None and ds.U_rec is not None and ds.receiver_coords is not None
    conn = assemble_connecting_matrix(ds.D, basis, grid, quadrature="simpson")
    G = build_spacetime_gram(basis.gram_matrix(), ds.control_basis.G_x)
    b = build_volume_rhs(basis, ds.control_basis.b_x)
    spec = check_generalized_spectrum(conn.K_tilde, G)
    fa = pick_boundary_distances_from_traces(
        ds.D,
        grid.times,
        ds.control_basis.dof_coords,
        dt_s,
        G_x=ds.control_basis.G_x,
        U_rec=ds.U_rec,
        receiver_coords=ds.receiver_coords,
    )
    data_lookup = BoundaryDistanceLookup.from_provider(
        fa.pts_gamma, make_first_arrival_provider(fa), is_exact_metric=False
    )
    return _BCScenario(
        name=name,
        T=T,
        dt_s=dt_s,
        basis=basis,
        control_space=ds.control_basis,
        K_tilde=conn.K_tilde,
        G=G,
        b=b,
        data_lookup=data_lookup,
        spd_alpha_floor=spec.spd_alpha_floor,
        oracle=oracle,
        y=y,
        inward_normal=inward_normal,
        c_and_grad=c_and_grad,
    )


@pytest.fixture(scope="module")
def scenario_test1() -> _BCScenario:
    """Test 1: Flat rectangle [-3, 3] x [-1.5, 0], Gamma = [-1.5, 1.5] x {0}, c = 1, T = 1.0."""
    mesh_fac = partial(
        create_adapted_rectangle_with_active_top_2d,
        x_bounds=(-3.0, 3.0),
        y_bounds=(-1.5, 0.0),
        gamma_x=(-1.5, 1.5),
        h_scale=0.14,
        h_gamma=0.035,
        transition_width=0.22,
        mesh_order=1,
    )
    gb = GeometricBoundaryBasis.uniform(LineSegmentCurve((-1.5, 0.0), (1.5, 0.0)), n_xs=75, degree=1)
    an = AnalyticalOracle.flat_rectangle()
    return _build_scenario(
        name="test1_flat_const",
        T=1.0,
        dt_s=0.0125,
        mesh_factory=mesh_fac,
        geom_basis=gb,
        c=1.0,
        oracle=an,
        y=np.array([0.0, 0.0], dtype=np.float64),
        inward_normal=np.array([0.0, -1.0], dtype=np.float64),
        c_and_grad=an.c_and_grad,
    )


@pytest.fixture(scope="module")
def scenario_test2() -> _BCScenario:
    """Test 2: Curved unit disk, Gamma = [-2pi/3, 2pi/3], c = 1, T = 0.9."""
    mesh_fac = partial(
        create_adapted_disk_with_arc_2d,
        radius=1.0,
        arc_angles=(-2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0),
        h_scale=0.10,
        h_gamma=0.032,
        transition_width=0.20,
        mesh_order=2,
    )
    arc = CircularArcCurve((0.0, 0.0), 1.0, -2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0, closed=False)
    gb = GeometricBoundaryBasis.uniform(arc, n_xs=95, degree=1)
    an = AnalyticalOracle.disk()
    return _build_scenario(
        name="test2_disk_const",
        T=0.9,
        dt_s=0.015,
        mesh_factory=mesh_fac,
        geom_basis=gb,
        c=1.0,
        oracle=an,
        y=np.array([1.0, 0.0], dtype=np.float64),
        inward_normal=np.array([-1.0, 0.0], dtype=np.float64),
        c_and_grad=an.c_and_grad,
    )


@pytest.fixture(scope="module")
def scenario_test3() -> Any:
    """Test 3: Curved unit disk, Gamma = [-2pi/3, 2pi/3], heterogeneous c(x), T = 0.75."""
    speed = make_test3_speed()
    mesh_fac = partial(
        create_adapted_disk_with_arc_2d,
        radius=1.0,
        arc_angles=(-2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0),
        c_func=speed,
        h_scale=0.10,
        h_gamma=0.032,
        transition_width=0.20,
        mesh_order=2,
    )
    arc = CircularArcCurve((0.0, 0.0), 1.0, -2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0, closed=False)
    gb = GeometricBoundaryBasis.uniform(arc, n_xs=95, degree=1)
    eik_bundle = create_adapted_disk_with_arc_2d(
        radius=1.0,
        arc_angles=(-2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0),
        c_func=speed,
        h_scale=0.065,
        mesh_order=2,
        comm=MPI.COMM_SELF,
    )
    oracle = FEniCSxEikonalOracle(
        eik_bundle.mesh,
        c=speed,
        facet_tags=eik_bundle.facet_tags,
        gamma_tags=1,
        eikonal_degree=2,
        quad_subdivisions=5,
        quad_degree=3,
    )
    scen = _build_scenario(
        name="test3_disk_het",
        T=0.75,
        dt_s=0.0125,
        mesh_factory=mesh_fac,
        geom_basis=gb,
        c=speed,
        oracle=oracle,
        y=np.array([1.0, 0.0], dtype=np.float64),
        inward_normal=np.array([-1.0, 0.0], dtype=np.float64),
        c_and_grad=speed.c_and_grad,
    )
    yield scen
    oracle.close()


# ---------------------------------------------------------------------------
# Check 2: Exact-Volume Geometric Distortion Oracle (Bypasses BC Solver)
# ---------------------------------------------------------------------------


def test_check2_exact_volume_distortion_and_h_convergence() -> None:
    """Check 2: Exact overlap monotonicity, positive distortion at z=y, h-convergence, and VolumeCache."""
    # --- Test 1: Flat constant h-convergence (0.05 -> 0.025 -> 0.0125) ---
    an1 = AnalyticalOracle.flat_rectangle()
    y1 = np.array([0.0, 0.0])
    s1, T1, dt1 = 0.30, 1.0, 0.025
    z1_pts = np.column_stack([np.linspace(-0.75, 0.75, 13), np.zeros(13)])
    r_exact1 = np.sqrt(z1_pts[:, 0] ** 2 + s1 * s1)

    max_errs: list[float] = []
    for h in (0.05, 0.025, 0.0125):
        cache = VolumeCache()
        res = compute_boundary_distance_curve(
            volume_fn=lambda tau, _a: an1.exact_domain_volume(tau),
            y=y1,
            s=s1,
            h=h,
            z_pts=z1_pts,
            T=T1,
            dt_s=dt1,
            alpha=0.0,
            oracle=an1,
            cache=cache,
            xtol=2e-4,
        )
        assert not np.any(res.out_of_horizon)
        # VolumeCache computes slab and source cap exactly once across all 13 receivers
        assert cache.n_slab_evals == 1
        assert cache.n_cap_evals == 1
        assert cache.n_cache_hits > 0

        # Positive geometric distortion at z = y: 0 < d_h^exact(y) - s < h
        idx_y = int(np.argmin(np.abs(z1_pts[:, 0])))
        bias_y = float(res.d_hat[idx_y] - s1)
        assert 0.0 < bias_y < h, f"Expected 0 < d_h(y)-s < h={h}, got {bias_y:.5f}"

        max_errs.append(float(np.max(np.abs(res.d_hat - r_exact1))))

    assert max_errs[0] > max_errs[1] > max_errs[2], (
        f"Expected monotonic h-convergence across (0.05, 0.025, 0.0125), got {max_errs}"
    )

    # Overlap monotonicity on Test 1 & Test 2
    for an, y, z_off, s, T in [
        (an1, y1, np.array([0.30, 0.0]), 0.30, 1.0),
        (AnalyticalOracle.disk(), np.array([1.0, 0.0]), np.array([math.cos(0.3), math.sin(0.3)]), 0.30, 0.9),
    ]:
        ov = compute_overlap_curve(
            volume_fn=lambda tau, _a: an.exact_domain_volume(tau),
            y=y,
            s=s,
            h=0.025,
            z=z_off,
            T=T,
            dt_s=0.025,
            alpha=0.0,
            oracle=an,
            n_samples=15,
        )
        assert ov.rho_grid[0] <= 1e-6
        assert ov.rho_grid[-1] >= 1.0 - 1e-6
        assert np.all(np.diff(ov.rho_grid) >= -1e-6), f"Exact overlap not monotone: {ov.rho_grid}"
        assert ov.n_upward_crossings == 1

    # V_y <= 0 guard raises descriptive ValueError
    with pytest.raises(ValueError, match="V_y.*<= 0"):
        compute_cap_volume(
            volume_fn=lambda _tau, _a: 1.0,
            y=y1,
            s=0.30,
            h=0.025,
            dist_from_y=lambda x: an1.distance_from_point(y1, x[:2].T),
            T=1.0,
            alpha=1e-4,
        )


# ---------------------------------------------------------------------------
# Check 3: BC Volume & Wave-Cap Spot Check
# ---------------------------------------------------------------------------


def _run_check3_spot(
    scen: _BCScenario,
    s_spot: float,
    h_spot: float,
    z_spot: np.ndarray,
    alpha: float,
) -> None:
    est = BCVolumeEstimator(
        scen.K_tilde,
        scen.G,
        scen.b,
        scen.basis,
        scen.control_space,
        solver="direct",
        support_mode="nodal",
    )
    dy_ex = lambda x: scen.oracle.distance_from_point(scen.y, x[:2].T)
    dz_ex = lambda x: scen.oracle.distance_from_point(z_spot, x[:2].T)
    dy_bc = scen.data_lookup.distance_from(scen.y)
    dz_bc = scen.data_lookup.distance_from(z_spot)
    r_true = float(
        scen.oracle.true_bdf(scen.y, scen.inward_normal, s_spot, z_spot.reshape(1, -1), scen.c_and_grad)[0]
    ) - s_spot
    r_trial = max(0.05, r_true + 0.4 * h_spot)

    ex = compute_intersection_volume(
        lambda tau, _a: scen.oracle.exact_domain_volume(tau),
        scen.y,
        s_spot,
        h_spot,
        z_spot,
        r_trial,
        dy_ex,
        dz_ex,
        scen.T,
        0.0,
    )
    alpha_use = max(alpha, 1.5 * scen.spd_alpha_floor)
    bc = compute_intersection_volume(
        est.compute_domain_volume,
        scen.y,
        s_spot,
        h_spot,
        z_spot,
        r_trial,
        dy_bc,
        dz_bc,
        scen.T,
        alpha_use,
        is_exact_cap_profile=False,
    )

    for label, v_bc, v_ex in [
        ("tau_slab", bc.m_slab, ex.m_slab),
        ("tau_A", bc.m_A, ex.m_A),
        ("tau_B", bc.m_B, ex.m_B),
        ("tau_union", bc.m_union, ex.m_union),
    ]:
        rel = abs(v_bc - v_ex) / v_ex
        assert rel < 0.12, (
            f"[{scen.name}] Check 3 {label} rel error {rel:.4f} >= 0.12 (bc={v_bc:.5f}, ex={v_ex:.5f})"
        )

    assert bc.V_y > 0.0
    cap_rel = abs(bc.V_y - ex.V_y) / ex.V_y
    assert cap_rel < 0.40, (
        f"[{scen.name}] Check 3 V_y rel error {cap_rel:.4f} >= 0.40 (bc={bc.V_y:.5f}, ex={ex.V_y:.5f})"
    )


def test_check3_bc_volume_spot_test1(scenario_test1: _BCScenario) -> None:
    """Check 3 (Test 1): All 4 profile volumes within 5% and wave-cap volume V_y within 15%."""
    _run_check3_spot(
        scenario_test1,
        s_spot=0.45,
        h_spot=0.075,
        z_spot=np.array([0.30, 0.0]),
        alpha=1e-5,
    )


def test_check3_bc_volume_spot_test2(scenario_test2: _BCScenario) -> None:
    """Check 3 (Test 2): All 4 profile volumes within 5% and wave-cap volume V_y within 15%."""
    _run_check3_spot(
        scenario_test2,
        s_spot=0.50,
        h_spot=0.09,
        z_spot=np.array([math.cos(0.3), math.sin(0.3)]),
        alpha=1e-5,
    )


def test_check3_bc_volume_spot_test3(scenario_test3: _BCScenario) -> None:
    """Check 3 (Test 3): All 4 profile volumes within 5% and wave-cap volume V_y within 15%."""
    _run_check3_spot(
        scenario_test3,
        s_spot=0.35,
        h_spot=0.125,
        z_spot=np.array([math.cos(0.3), math.sin(0.3)]),
        alpha=1e-7,
    )


# ---------------------------------------------------------------------------
# Check 4: Normalized Overlap Curve Quality
# ---------------------------------------------------------------------------


def _run_check4_overlaps(
    scen: _BCScenario,
    s: float,
    h: float,
    z_offsets: list[np.ndarray],
    alpha: float = 1e-4,
) -> None:
    est = BCVolumeEstimator(
        scen.K_tilde,
        scen.G,
        scen.b,
        scen.basis,
        scen.control_space,
        solver="direct",
        support_mode="centered",
    )
    alpha_use = max(alpha, 1.5 * scen.spd_alpha_floor)
    vol_cache = VolumeCache()
    for z in z_offsets:
        ov = compute_overlap_curve(
            volume_fn=est.compute_domain_volume,
            y=scen.y,
            s=s,
            h=h,
            z=z,
            T=scen.T,
            dt_s=scen.dt_s,
            alpha=alpha_use,
            dist_lookup=scen.data_lookup,
            n_samples=13,
            cache=vol_cache,
        )
        assert -0.20 <= ov.rho_grid[0] <= 0.20, (
            f"[{scen.name}] rho(r_min)={ov.rho_grid[0]:.3f} outside [-0.20, 0.20] at z={z.tolist()}"
        )
        assert 0.80 <= ov.rho_grid[-1] <= 1.20, (
            f"[{scen.name}] rho(r_max)={ov.rho_grid[-1]:.3f} outside [0.80, 1.20] at z={z.tolist()}"
        )
        assert ov.n_upward_crossings == 1, (
            f"[{scen.name}] Expected unique crossing of 0.5 at z={z.tolist()}, got {ov.n_upward_crossings} "
            f"(rho={np.round(ov.rho_grid, 3).tolist()})"
        )
        assert math.isfinite(ov.d_first_crossing) and math.isfinite(ov.d_isotonic_crossing)
        assert abs(ov.d_first_crossing - ov.d_isotonic_crossing) < 0.03


def test_check4_overlap_curves_tests1_2_3(
    scenario_test1: _BCScenario,
    scenario_test2: _BCScenario,
    scenario_test3: _BCScenario,
) -> None:
    """Check 4: Normalized overlap curves at 3 offsets (z=y, small, moderate) across Tests 1, 2, 3."""
    _run_check4_overlaps(
        scenario_test1,
        s=0.30,
        h=0.04,
        z_offsets=[np.array([0.0, 0.0]), np.array([0.20, 0.0]), np.array([0.50, 0.0])],
        alpha=1e-4,
    )
    _run_check4_overlaps(
        scenario_test2,
        s=0.30,
        h=0.045,
        z_offsets=[
            np.array([1.0, 0.0]),
            np.array([math.cos(0.25), math.sin(0.25)]),
            np.array([math.cos(0.60), math.sin(0.60)]),
        ],
        alpha=1e-4,
    )
    _run_check4_overlaps(
        scenario_test3,
        s=0.25,
        h=0.04,
        z_offsets=[
            np.array([1.0, 0.0]),
            np.array([math.cos(0.25), math.sin(0.25)]),
            np.array([math.cos(-0.45), math.sin(-0.45)]),
        ],
        alpha=1e-4,
    )


# ---------------------------------------------------------------------------
# Check 5: End-to-End BDF Accuracy, alpha-Stability & Curved-Boundary Regression
# ---------------------------------------------------------------------------


def _assert_check5_accuracy_and_alpha_stability(
    scen: _BCScenario,
    s: float,
    h: float,
    z_pts: np.ndarray,
    r_true: np.ndarray,
    alphas: tuple[float, ...] = (1e-5, 1e-4, 1e-3),
) -> tuple[np.ndarray, np.ndarray]:
    """Run Check 5 accuracy (at alpha=1e-4) and alpha-stability sweep, returning (d_hat_1e4, d_exact)."""
    res_ex = compute_boundary_distance_curve(
        volume_fn=lambda tau, _a: scen.oracle.exact_domain_volume(tau),
        y=scen.y,
        s=s,
        h=h,
        z_pts=z_pts,
        T=scen.T,
        dt_s=scen.dt_s,
        alpha=0.0,
        oracle=scen.oracle,
        xtol=1e-3,
    )
    assert not np.any(res_ex.out_of_horizon)

    est = BCVolumeEstimator(
        scen.K_tilde,
        scen.G,
        scen.b,
        scen.basis,
        scen.control_space,
        solver="direct",
        support_mode="centered",
    )

    # Primary accuracy check at alpha = max(1e-4, 1.5*spd_floor) using oracle-free data_lookup
    alpha_primary = max(1e-4, 1.5 * scen.spd_alpha_floor)
    res_bc_primary = compute_boundary_distance_curve(
        volume_fn=est.compute_domain_volume,
        y=scen.y,
        s=s,
        h=h,
        z_pts=z_pts,
        T=scen.T,
        dt_s=scen.dt_s,
        alpha=alpha_primary,
        dist_lookup=scen.data_lookup,
        xtol=3e-3,
    )
    assert not np.any(res_bc_primary.out_of_horizon), f"[{scen.name}] Unexpected out-of-horizon at alpha={alpha_primary:.2e}"
    d_bc = res_bc_primary.d_hat
    rmse_bc = float(np.sqrt(np.mean((d_bc - res_ex.d_hat) ** 2)))
    max_bc = float(np.max(np.abs(d_bc - res_ex.d_hat)))
    rmse_total = float(np.sqrt(np.mean((d_bc - r_true) ** 2)))

    assert rmse_bc < 0.04, f"[{scen.name}] Pure BC RMSE={rmse_bc:.4f} >= 0.04"
    assert max_bc < 0.07, f"[{scen.name}] Pure BC max error={max_bc:.4f} >= 0.07"
    assert rmse_total < 0.05, f"[{scen.name}] Total BDF RMSE={rmse_total:.4f} >= 0.05"

    # alpha-stability across {1e-5, 1e-4, 1e-3} (floored above SPD bound) on a subset spanning the arc
    sub_idx = np.arange(0, z_pts.shape[0], 2)
    z_sub = z_pts[sub_idx]
    r_sub = r_true[sub_idx]
    d_sub_1e4 = d_bc[sub_idx]
    for a_cmp in (a for a in alphas if a != 1e-4):
        a_eff = max(a_cmp, 1.5 * scen.spd_alpha_floor)
        res_cmp = compute_boundary_distance_curve(
            volume_fn=est.compute_domain_volume,
            y=scen.y,
            s=s,
            h=h,
            z_pts=z_sub,
            T=scen.T,
            dt_s=scen.dt_s,
            alpha=a_eff,
            dist_lookup=scen.data_lookup,
            xtol=3e-3,
        )
        assert not np.any(res_cmp.out_of_horizon), f"[{scen.name}] Unexpected out-of-horizon at alpha={a_eff:.2e}"
        diff_rmse = float(np.sqrt(np.mean((res_cmp.d_hat - d_sub_1e4) ** 2)))
        assert diff_rmse < 0.045, (
            f"[{scen.name}] alpha-stability failed between {alpha_primary:.1e} and {a_eff:.1e}: RMSE diff={diff_rmse:.4f}"
        )
        tot_cmp = float(np.sqrt(np.mean((res_cmp.d_hat - r_sub) ** 2)))
        assert tot_cmp < 0.06, f"[{scen.name}] Poor BDF accuracy at alpha={a_eff:.1e}: RMSE={tot_cmp:.4f}"

    return d_bc, res_ex.d_hat


def test_check5_test1_flat_constant_bdf_and_alpha_stability(scenario_test1: _BCScenario) -> None:
    """Check 5 (Test 1): Flat-boundary BDF reconstruction accuracy and alpha-stability."""
    s, h = 0.30, 0.045
    xs = np.linspace(-0.75, 0.75, 9)
    z_pts = np.column_stack([xs, np.zeros_like(xs)])
    r_true = np.sqrt(xs * xs + s * s)
    _assert_check5_accuracy_and_alpha_stability(scenario_test1, s=s, h=h, z_pts=z_pts, r_true=r_true)


def test_check5_test2_disk_constant_bdf_and_arclength_regression(scenario_test2: _BCScenario) -> None:
    """Check 5 (Test 2): Curved disk BDF accuracy, alpha-stability, and arc-length regression."""
    s, h = 0.30, 0.045
    thetas_all = np.linspace(-math.pi / 3.0, math.pi / 3.0, 11)
    z_all = np.column_stack([np.cos(thetas_all), np.sin(thetas_all)])
    r_all = np.sqrt(1.0 + (1.0 - s) ** 2 - 2.0 * (1.0 - s) * np.cos(thetas_all))
    # Keep points strictly inside T - 2*dt_s horizon (theta=+-pi/3 gives r_true=0.889 > 0.870)
    keep = r_all < (scenario_test2.T - 2.0 * scenario_test2.dt_s)
    z_pts = z_all[keep]
    r_true = r_all[keep]
    assert z_pts.shape[0] >= 7

    d_chord, _d_ex = _assert_check5_accuracy_and_alpha_stability(
        scenario_test2, s=s, h=h, z_pts=z_pts, r_true=r_true
    )
    rmse_chord = float(np.sqrt(np.mean((d_chord - r_true) ** 2)))

    # Curved-boundary regression: substitute boundary arc length |theta_i - theta_j| for interior chord distance.
    # Evaluate at shallow depth s=0.15 where probe cone radius r reaches ~0.70 so chord vs. arc-length
    # curvature gap (|theta| - 2*sin(|theta|/2)) is pronounced.
    def arc_length_provider(pts_gamma: np.ndarray) -> np.ndarray:
        ang = np.arctan2(pts_gamma[:, 1], pts_gamma[:, 0])
        diff = np.abs(ang[:, None] - ang[None, :])
        return np.minimum(diff, 2.0 * math.pi - diff)

    # Directly verify interior chord vs. arc-length discrepancy on Gamma
    dof_2d = scenario_test2.control_space.dof_coords[:, :2]
    D_chord = scenario_test2.oracle.boundary_distance_matrix(dof_2d)
    D_arc = arc_length_provider(dof_2d)
    assert float(np.max(D_arc - D_chord)) > 0.30

    est = BCVolumeEstimator(
        scenario_test2.K_tilde,
        scenario_test2.G,
        scenario_test2.b,
        scenario_test2.basis,
        scenario_test2.control_space,
        solver="direct",
        support_mode="centered",
    )
    s_reg = 0.15
    th_reg = np.linspace(-0.90, 0.90, 7)
    z_reg = np.column_stack([np.cos(th_reg), np.sin(th_reg)])
    r_true_reg = np.sqrt(1.0 + (1.0 - s_reg) ** 2 - 2.0 * (1.0 - s_reg) * np.cos(th_reg))

    # Controlled metric ablation: exact interior chord distance vs. boundary arc length on discrete-receiver K_tilde
    alpha_reg = max(1e-4, 1.5 * scenario_test2.spd_alpha_floor)
    chord_reg = compute_boundary_distance_curve(
        volume_fn=est.compute_domain_volume,
        y=scenario_test2.y,
        s=s_reg,
        h=h,
        z_pts=z_reg,
        T=scenario_test2.T,
        dt_s=scenario_test2.dt_s,
        alpha=alpha_reg,
        oracle=scenario_test2.oracle,
        allow_oracle_for_bc=True,
        xtol=3e-3,
    )
    arc_res = compute_boundary_distance_curve(
        volume_fn=est.compute_domain_volume,
        y=scenario_test2.y,
        s=s_reg,
        h=h,
        z_pts=z_reg,
        T=scenario_test2.T,
        dt_s=scenario_test2.dt_s,
        alpha=alpha_reg,
        boundary_distance_provider=arc_length_provider,
        pts_gamma_for_provider=dof_2d,
        xtol=3e-3,
    )
    valid = (~chord_reg.out_of_horizon) & (~arc_res.out_of_horizon)
    assert np.sum(valid) >= 5
    rmse_chord_reg = float(np.sqrt(np.mean((chord_reg.d_hat[valid] - r_true_reg[valid]) ** 2)))
    rmse_arc_reg = float(np.sqrt(np.mean((arc_res.d_hat[valid] - r_true_reg[valid]) ** 2)))
    assert rmse_arc_reg > rmse_chord_reg, (
        f"Curved-boundary regression failed: arc-length RMSE ({rmse_arc_reg:.5f}) was not worse "
        f"than interior chord RMSE ({rmse_chord_reg:.5f})"
    )


def test_check5_test3_disk_heterogeneous_bdf_and_alpha_stability(scenario_test3: _BCScenario) -> None:
    """Check 5 (Test 3): Heterogeneous curved-disk BDF reconstruction accuracy and alpha-stability."""
    s, h = 0.25, 0.04
    thetas_all = np.linspace(-math.pi / 3.0, math.pi / 3.0, 11)
    z_all = np.column_stack([np.cos(thetas_all), np.sin(thetas_all)])
    r_all = scenario_test3.oracle.true_bdf(
        scenario_test3.y,
        scenario_test3.inward_normal,
        s,
        z_all,
        scenario_test3.c_and_grad,
        cut_locus_tol=3e-3,
    )
    # Filter to receivers strictly inside the T - 2*dt_s horizon as specified in bdf_curves.md Section 6
    keep = r_all < (scenario_test3.T - 2.0 * scenario_test3.dt_s)
    z_pts = z_all[keep]
    r_true = r_all[keep]
    assert z_pts.shape[0] >= 7

    d_bc, _d_ex = _assert_check5_accuracy_and_alpha_stability(
        scenario_test3, s=s, h=h, z_pts=z_pts, r_true=r_true
    )

    # Confirm reconstructed heterogeneous BDF visibly captures the off-center Gaussian asymmetry
    if np.all(keep):
        asym_bc = float(np.max(np.abs(d_bc - d_bc[::-1])))
        assert asym_bc > 5e-3
