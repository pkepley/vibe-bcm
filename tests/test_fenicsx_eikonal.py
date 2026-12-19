"""Check 0 & Check 1 tests for the swappable Travel-Time Oracle and FEniCSx Eikonal backend."""

from __future__ import annotations

from functools import partial
import math
from pathlib import Path

from mpi4py import MPI
import numpy as np
import pytest

from bcm.bdf import compute_boundary_distance_curve, make_tau_cap, make_tau_slab
from bcm.geometries import (
    create_adapted_disk_with_arc_2d,
    create_adapted_rectangle_with_active_top_2d,
    make_test3_speed,
)
from bcm.travel_time import (
    AnalyticalOracle,
    FEniCSxEikonalOracle,
    build_travel_time_oracle,
)


def _test1_z_pts() -> np.ndarray:
    xs = np.linspace(-0.75, 0.75, 13)
    return np.column_stack([xs, np.zeros_like(xs)])


def _disk_arc_pts(theta_min: float, theta_max: float, n: int) -> np.ndarray:
    thetas = np.linspace(theta_min, theta_max, n)
    return np.column_stack([np.cos(thetas), np.sin(thetas)])


def test_check0_snes_convergence_and_epsilon_stability_heterogeneous() -> None:
    """Check 0.1: All continuation steps converge with residual < 1e-10 and final two eps steps differ < 1e-3."""
    speed = make_test3_speed()
    bundle = create_adapted_disk_with_arc_2d(
        radius=1.0,
        arc_angles=(-2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0),
        c_func=speed,
        h_scale=0.10,
        mesh_order=2,
        comm=MPI.COMM_SELF,
    )
    with FEniCSxEikonalOracle(
        bundle.mesh,
        c=speed,
        facet_tags=bundle.facet_tags,
        gamma_tags=1,
        eikonal_degree=2,
    ) as oracle:
        y = np.array([1.0, 0.0], dtype=np.float64)
        z_pts = _disk_arc_pts(-math.pi / 3.0, math.pi / 3.0, 17)
        d_vals = oracle.distance_from_point(y, z_pts)
        assert np.all(np.isfinite(d_vals)) and np.all(d_vals >= 0.0)

        pt_diag = oracle.last_point_diagnostics
        assert pt_diag is not None
        assert pt_diag.all_converged, f"SNES reasons: {pt_diag.converged_reasons}"
        assert not pt_diag.used_fallback
        assert pt_diag.max_residual < 1e-10, f"Max SNES residual {pt_diag.max_residual:.3e} >= 1e-10"
        assert pt_diag.last_two_gamma_linf_diff < 1e-3, (
            f"Final two eps steps differed by {pt_diag.last_two_gamma_linf_diff:.3e} >= 1e-3"
        )

        # Also check distance_to_gamma Varadhan + SNES polish convergence
        x_int = np.array([[0.7, 0.0], [0.5, 0.2]], dtype=np.float64)
        d_gam = oracle.distance_to_gamma(x_int)
        assert np.all(d_gam > 0.0)
        gam_diag = oracle.gamma_diagnostics
        assert gam_diag is not None
        assert gam_diag.all_converged
        assert gam_diag.max_residual < 1e-10


def test_check0_symmetry_disk_cache_and_parallel_consistency(tmp_path: Path) -> None:
    """Check 0.2: ||D_Gamma - D_Gamma^T||_inf < 1e-3, disk caching, and parallel worker identity."""
    speed = make_test3_speed()
    mesh_factory = partial(
        create_adapted_disk_with_arc_2d,
        radius=1.0,
        arc_angles=(-2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0),
        c_func=speed,
        h_scale=0.14,
        mesh_order=2,
    )
    bundle = mesh_factory(comm=MPI.COMM_SELF)
    pts_gamma = _disk_arc_pts(-math.pi / 3.0, math.pi / 3.0, 9)

    with FEniCSxEikonalOracle(
        bundle.mesh,
        c=speed,
        facet_tags=bundle.facet_tags,
        gamma_tags=1,
        eikonal_degree=2,
        cache_dir=tmp_path,
        n_workers=1,
    ) as oracle_serial:
        D_serial = oracle_serial.boundary_distance_matrix(pts_gamma)
        assert oracle_serial.last_d_gamma_asymmetry < 1e-3, (
            f"Raw D_Gamma asymmetry {oracle_serial.last_d_gamma_asymmetry:.3e} >= 1e-3"
        )
        np.testing.assert_allclose(D_serial, D_serial.T, atol=1e-15)
        np.testing.assert_allclose(np.diag(D_serial), 0.0, atol=1e-15)

    # Reload from disk cache
    with FEniCSxEikonalOracle(
        bundle.mesh,
        c=speed,
        facet_tags=bundle.facet_tags,
        gamma_tags=1,
        eikonal_degree=2,
        cache_dir=tmp_path,
        n_workers=1,
    ) as oracle_cached:
        D_cached = oracle_cached.boundary_distance_matrix(pts_gamma)
        np.testing.assert_array_equal(D_cached, D_serial)

    # Parallel multi-process worker run matches serial to machine precision
    worker_spec = {
        "mesh_factory": mesh_factory,
        "c": speed,
        "gamma_tags": 1,
        "eikonal_degree": 2,
    }
    with FEniCSxEikonalOracle(
        bundle.mesh,
        c=speed,
        facet_tags=bundle.facet_tags,
        gamma_tags=1,
        eikonal_degree=2,
        n_workers=2,
        worker_spec=worker_spec,
    ) as oracle_par:
        D_par = oracle_par.boundary_distance_matrix(pts_gamma)
        np.testing.assert_allclose(D_par, D_serial, rtol=1e-11, atol=1e-11)


def test_check0_analytical_agreement_flat_and_disk_and_cap_volume() -> None:
    """Check 0.3: < 2e-3 distance agreement on Test 1 & Test 2 and < 1% disk wave-cap volume error."""
    # --- Test 1: Flat rectangle constant speed ---
    rect = create_adapted_rectangle_with_active_top_2d(
        x_bounds=(-3.0, 3.0),
        y_bounds=(-1.5, 0.0),
        gamma_x=(-1.5, 1.5),
        h_scale=0.14,
        mesh_order=1,
        comm=MPI.COMM_SELF,
    )
    an_flat = build_travel_time_oracle("analytical", geometry="flat_rectangle")
    with build_travel_time_oracle(
        "fenicsx",
        domain=rect.mesh,
        c=1.0,
        facet_tags=rect.facet_tags,
        gamma_tags=1,
        eikonal_degree=2,
    ) as eik_flat:
        z_flat = _test1_z_pts()
        D_an = an_flat.boundary_distance_matrix(z_flat)
        D_eik = eik_flat.boundary_distance_matrix(z_flat)
        assert float(np.max(np.abs(D_eik - D_an))) < 2e-3

        x_interior = np.array([[0.0, -0.30], [0.4, -0.45], [-0.8, -0.20]], dtype=np.float64)
        dg_an = an_flat.distance_to_gamma(x_interior)
        dg_eik = eik_flat.distance_to_gamma(x_interior)
        assert float(np.max(np.abs(dg_eik - dg_an))) < 2e-3

    # --- Test 2: Curved disk constant speed (interior chord distance & wave-cap area) ---
    disk = create_adapted_disk_with_arc_2d(
        radius=1.0,
        arc_angles=(-2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0),
        h_scale=0.075,
        mesh_order=2,
        comm=MPI.COMM_SELF,
    )
    an_disk = build_travel_time_oracle("analytical", geometry="disk")
    with build_travel_time_oracle(
        "fenicsx",
        domain=disk.mesh,
        c=1.0,
        facet_tags=disk.facet_tags,
        gamma_tags=1,
        eikonal_degree=2,
        quad_subdivisions=5,
        quad_degree=3,
    ) as eik_disk:
        z_disk = _disk_arc_pts(-math.pi / 3.0, math.pi / 3.0, 17)
        D_an_d = an_disk.boundary_distance_matrix(z_disk)
        D_eik_d = eik_disk.boundary_distance_matrix(z_disk)
        assert float(np.max(np.abs(D_eik_d - D_an_d))) < 2e-3

        # Verify chord distance is strictly smaller than arc length away from y
        y = np.array([1.0, 0.0], dtype=np.float64)
        thetas = np.linspace(-math.pi / 3.0, math.pi / 3.0, 17)
        expected_chord = 2.0 * np.sin(0.5 * np.abs(thetas))
        d_from_y = eik_disk.distance_from_point(y, z_disk)
        assert float(np.max(np.abs(d_from_y - expected_chord))) < 2e-3

        # Wave-cap Euclidean area check: agrees within 1% on constant-speed disk
        s, h, T = 0.30, 0.05, 0.9
        tau_slab = make_tau_slab(s, T)
        tau_cap = make_tau_cap(
            y, s, h, lambda x: an_disk.distance_from_point(y, x[:2].T), T
        )
        vol_slab_an = an_disk.exact_domain_volume(tau_slab)
        vol_cap_an = an_disk.exact_domain_volume(tau_cap) - vol_slab_an
        vol_slab_eik = eik_disk.exact_domain_volume(tau_slab)
        vol_cap_eik = eik_disk.exact_domain_volume(tau_cap) - vol_slab_eik

        assert abs(vol_slab_eik - vol_slab_an) / vol_slab_an < 1e-2
        assert abs(vol_cap_eik - vol_cap_an) / vol_cap_an < 1e-2, (
            f"Disk wave-cap area mismatch: eik={vol_cap_eik:.6f} vs exact={vol_cap_an:.6f}"
        )


def test_check0_swappability_test1_bdf_pipeline() -> None:
    """Check 0.4: BDF pipeline with backend='analytical' vs backend='fenicsx' agrees within 2e-3."""
    rect = create_adapted_rectangle_with_active_top_2d(
        x_bounds=(-3.0, 3.0),
        y_bounds=(-1.5, 0.0),
        gamma_x=(-1.5, 1.5),
        h_scale=0.10,
        mesh_order=1,
        comm=MPI.COMM_SELF,
    )
    y = np.array([0.0, 0.0], dtype=np.float64)
    s, h, T, dt_s = 0.30, 0.025, 1.0, 0.025
    z_pts = np.column_stack([np.linspace(-0.6, 0.6, 9), np.zeros(9)])

    an = build_travel_time_oracle("analytical", geometry="flat_rectangle")
    res_an = compute_boundary_distance_curve(
        volume_fn=lambda tau, _a: an.exact_domain_volume(tau),
        y=y,
        s=s,
        h=h,
        z_pts=z_pts,
        T=T,
        dt_s=dt_s,
        alpha=0.0,
        oracle=an,
        xtol=5e-4,
    )

    with build_travel_time_oracle(
        "fenicsx",
        domain=rect.mesh,
        c=1.0,
        facet_tags=rect.facet_tags,
        gamma_tags=1,
        eikonal_degree=2,
        quad_subdivisions=5,
        quad_degree=3,
    ) as eik:
        res_eik = compute_boundary_distance_curve(
            volume_fn=lambda tau, _a: eik.exact_domain_volume(tau),
            y=y,
            s=s,
            h=h,
            z_pts=z_pts,
            T=T,
            dt_s=dt_s,
            alpha=0.0,
            oracle=eik,
            xtol=5e-4,
        )

    assert not np.any(res_an.out_of_horizon)
    assert not np.any(res_eik.out_of_horizon)
    max_diff = float(np.max(np.abs(res_eik.d_hat - res_an.d_hat)))
    assert max_diff < 2e-3, f"Swappable backend BDF max diff={max_diff:.4e} >= 2e-3"


def test_check1_oracle_self_consistency_tests1_2_3() -> None:
    """Check 1: True BDF accuracy on Tests 1 & 2, and cut-locus, mesh convergence, & symmetry breaking on Test 3."""
    # --- Test 1 exact BDF: sqrt(z1^2 + s^2) ---
    rect = create_adapted_rectangle_with_active_top_2d(h_scale=0.14, mesh_order=1, comm=MPI.COMM_SELF)
    y1 = np.array([0.0, 0.0])
    nu1 = np.array([0.0, -1.0])
    z1 = _test1_z_pts()
    c_const = lambda pt: (1.0, np.zeros(2, dtype=np.float64))
    with FEniCSxEikonalOracle(rect.mesh, c=1.0, facet_tags=rect.facet_tags, gamma_tags=1) as eik1:
        for s in (0.15, 0.30, 0.45):
            r_eik = eik1.true_bdf(y1, nu1, s, z1, c_const)
            r_exact = np.sqrt(z1[:, 0] ** 2 + s * s)
            assert float(np.max(np.abs(r_eik - r_exact))) < 2e-3

    # --- Test 2 exact BDF: sqrt(1 + (1-s)^2 - 2(1-s)cos(theta)) ---
    disk2 = create_adapted_disk_with_arc_2d(
        radius=1.0, arc_angles=(-2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0), h_scale=0.10, mesh_order=2, comm=MPI.COMM_SELF
    )
    y2 = np.array([1.0, 0.0])
    nu2 = np.array([-1.0, 0.0])
    thetas = np.linspace(-math.pi / 3.0, math.pi / 3.0, 17)
    z2 = np.column_stack([np.cos(thetas), np.sin(thetas)])
    with FEniCSxEikonalOracle(disk2.mesh, c=1.0, facet_tags=disk2.facet_tags, gamma_tags=1) as eik2:
        for s in (0.15, 0.30, 0.50):
            r_eik = eik2.true_bdf(y2, nu2, s, z2, c_const)
            r_exact = np.sqrt(1.0 + (1.0 - s) ** 2 - 2.0 * (1.0 - s) * np.cos(thetas))
            assert float(np.max(np.abs(r_eik - r_exact))) < 2e-3

    # --- Test 3 heterogeneous curved disk ---
    speed3 = make_test3_speed()
    disk3_coarse = create_adapted_disk_with_arc_2d(
        radius=1.0,
        arc_angles=(-2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0),
        c_func=speed3,
        h_scale=0.10,
        mesh_order=2,
        comm=MPI.COMM_SELF,
    )
    disk3_fine = create_adapted_disk_with_arc_2d(
        radius=1.0,
        arc_angles=(-2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0),
        c_func=speed3,
        h_scale=0.05,
        mesh_order=2,
        comm=MPI.COMM_SELF,
    )

    with (
        FEniCSxEikonalOracle(disk3_coarse.mesh, c=speed3, facet_tags=disk3_coarse.facet_tags, gamma_tags=1) as eik3_c,
        FEniCSxEikonalOracle(disk3_fine.mesh, c=speed3, facet_tags=disk3_fine.facet_tags, gamma_tags=1) as eik3_f,
    ):
        for s in (0.15, 0.25, 0.35):
            x_ys = eik3_f.normal_geodesic_point(y2, nu2, s, speed3.c_and_grad)
            d_gam_f = float(eik3_f.distance_to_gamma(x_ys.reshape(1, -1))[0])
            assert abs(d_gam_f - s) < 3e-3, f"Cut-locus / ray-eikonal error at s={s}: {abs(d_gam_f - s):.4e}"

            r_c = eik3_c.true_bdf(y2, nu2, s, z2, speed3.c_and_grad, cut_locus_tol=5e-3)
            r_f = eik3_f.true_bdf(y2, nu2, s, z2, speed3.c_and_grad, cut_locus_tol=3e-3)
            mesh_diff = float(np.max(np.abs(r_f - r_c)))
            assert mesh_diff < 1e-3, f"Test 3 mesh convergence diff={mesh_diff:.4e} >= 1e-3 at s={s}"

            # Symmetry breaking from off-center Gaussian (grows with depth s toward lens at (0.2, 0.25))
            sym_diff = float(np.max(np.abs(r_f - r_f[::-1])))
            min_asym = 1e-2 if s >= 0.25 else 5e-3
            assert sym_diff > min_asym, f"Expected symmetry breaking > {min_asym} at s={s}, got {sym_diff:.4e}"

        # Ray exit guard: integrating past the disk diameter must raise RuntimeError
        with pytest.raises(RuntimeError, match="exited Omega"):
            eik3_c.normal_geodesic_point(y2, nu2, 3.0, speed3.c_and_grad)
