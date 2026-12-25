"""End-to-end Proposition 6 wave speed reconstruction & D-to-N temporal resolution ablation suite.

Fast CI tests (run by default with ``-m "not slow"``):
  1. ``test_wavespeed_constant_disk_temporal_configs``: Constant-speed curved P2 unit disk
     (c = 1, non_divergence) for both N-to-D (p=3, suzuki4, auto) and D-to-N (p=5, suzuki4, auto).
  2. ``test_wavespeed_ic1_non_commensurate_dton``: True IC-1 decoupled D-to-N wave speed recovery
     on a finer non-nested mesh with non-commensurate dt_s / dt_fem = 13.7, degree=5, suzuki4,
     CubicSpline resampling, and 1e-3 relative Gaussian noise on D and S_phi.

Slow benchmark ablation (run with ``-m slow -s``):
  3. ``test_wavespeed_two_lens_temporal_ablation``: Before/after D-to-N comparison on the
     heterogeneous ``make_two_lens_speed()`` curved P2 disk comparing coarse baselines
     (p=3, newmark(0.5)/newmark(0.25), s=10, simpson) against hardened configs
     (p=5, suzuki4 s=10 & yoshida6 s=8, auto) across a relative-alpha sweep.
"""

from __future__ import annotations

from functools import partial
import math
import os
import warnings

from mpi4py import MPI
import numpy as np
import pytest
import scipy.linalg

from bcm import (
    BSplineBasis,
    CircularArcCurve,
    FEniCSxEikonalOracle,
    GeometricBoundaryBasis,
    WaveSolverWorkerFactory,
    assemble_connecting_matrix,
    build_harmonic_functionals,
    build_spacetime_gram,
    check_blagoveshchenskii_identity,
    check_connecting_matrix_spectrum,
    check_discrete_reciprocity,
    check_generalized_spectrum,
    check_harmonic_functional_identity,
    inject_dataset_noise,
    make_first_arrival_provider,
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


def _ordered_disk_rays(space: GeometricBoundaryBasis, n_rays: int) -> np.ndarray:
    all_xy = np.asarray(space.dof_coords[:, :2], dtype=np.float64)
    angles = np.mod(np.arctan2(all_xy[:, 1], all_xy[:, 0]), 2.0 * math.pi)
    order = np.argsort(angles)
    pick = order[np.linspace(0, order.size, min(n_rays, order.size), endpoint=False).astype(int)]
    return all_xy[pick]


def _trace_precut_geodesics(
    oracle: FEniCSxEikonalOracle,
    y_coords: np.ndarray,
    s_eff: np.ndarray,
    c_fn,
    cut_locus_tol: float = 5e-3,
) -> tuple[np.ndarray, np.ndarray]:
    n_y = y_coords.shape[0]
    n_s = s_eff.size
    phi_exact = np.full((n_y, n_s, 2), np.nan, dtype=np.float64)
    before_cut = np.zeros((n_y, n_s), dtype=bool)
    for i in range(n_y):
        y_i = y_coords[i]
        inward_n = -y_i / max(float(np.linalg.norm(y_i)), 1e-15)
        for j in range(n_s):
            s_val = float(s_eff[j])
            try:
                pt = oracle.normal_geodesic_point(y_i, inward_n, s_val, c_fn.c_and_grad)
            except RuntimeError:
                break
            d_gam = float(oracle.distance_to_gamma(pt.reshape(1, -1))[0])
            if abs(d_gam - s_val) <= cut_locus_tol:
                phi_exact[i, j, :] = pt[:2]
                before_cut[i, j] = True
            else:
                break
    return phi_exact, before_cut


# ---------------------------------------------------------------------------
# Fast CI — Constant-Speed Unit Disk (N-to-D & D-to-N)
# ---------------------------------------------------------------------------


def test_wavespeed_constant_disk_temporal_configs() -> None:
    """Spec §5.3.1: Constant-speed unit disk (c=1, non_divergence) under recommended N-to-D & D-to-N temporal configs."""
    T = 0.75
    dt_s = 0.015  # 50 intervals
    substeps = 10
    curve = CircularArcCurve(center=(0.0, 0.0), radius=1.0, closed=True)
    # h_panel = 2*pi/36 ~ 0.175 >= 2 * h_scale (0.085) avoids panel/mesh Moire aliasing
    gb = GeometricBoundaryBasis(curve, n_panels=36, degree=1)
    mesh_fn = partial(
        create_adapted_disk_2d,
        center=(0.0, 0.0),
        radius=1.0,
        c_func=1.0,
        h_scale=0.085,
        h_min=0.06,
        h_max=0.11,
        mesh_order=2,
    )
    sc = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)
    y_coords = _ordered_disk_rays(gb, n_rays=12)
    s_grid = np.linspace(0.09, 0.45, 13)  # exact 2*dt_s = 0.03 spacing (min_active_tau = 6*dt_s = 0.09)

    def _chord_provider(y_pt: np.ndarray, target_pts: np.ndarray) -> np.ndarray:
        return np.linalg.norm(target_pts - y_pt[None, :], axis=1)

    for bc_type, deg, alpha_cfg in (("neumann", 3, 5e-5), ("dirichlet", 5, None)):
        basis = BSplineBasis.from_dt_s(T, dt_s, degree=deg, right_unclamped=0)
        grid = basis.recording_grid(substeps_per_spline=substeps)
        tc = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T, n_steps=grid.n_tr - 1)
        fac = WaveSolverWorkerFactory(
            mesh_factory=mesh_fn,
            time_config=tc,
            solver_config=sc,
            c=1.0,
            gamma_tags=1,
            acquisition_mode="discrete_receivers",
            geom_basis=gb,
            receiver_oversampling=8.0,
            receiver_quadrature="gauss_panel",
            pde_form="non_divergence",
            bc_type=bc_type,  # type: ignore[arg-type]
            record_normal_flux=(bc_type == "neumann"),
        )
        ds = record_response_tensor(basis, grid, worker_factory=fac, n_workers=_N_WORKERS)
        rec = check_discrete_reciprocity(ds.D)
        conn = assemble_connecting_matrix(ds.D, basis, grid, quadrature="auto")
        assert conn.quadrature == "trapezoidal"
        G = build_spacetime_gram(basis.gram_matrix(), gb.G_x)
        gs = check_generalized_spectrum(conn.K_tilde, G)
        funcs = build_harmonic_functionals(gb, ds, quadrature="auto")

        # Stage-0 checks (under discrete_receivers, x1/x2 have ~1-3e-3 P1-panel vs P2-circle spatial floor,
        # while q_one has zero normal projection error and hits < 1e-6)
        ad_chk, sp_chk = fac()
        try:
            harm = check_harmonic_functional_identity(ad_chk, sp_chk, ds, funcs, rng=7, n_trials=2)
            assert float(np.max(harm.rel_errors_one)) < 1e-5
            assert harm.max_rel_error < 4e-3, f"{bc_type} Stage-0 harmonic err={harm.max_rel_error:.3e}"
        finally:
            ad_chk.close()
        assert rec.max_rel_error < (5e-2 if bc_type == "neumann" else 1e-5)

        alpha_use = (
            max(float(alpha_cfg), 2.0 * gs.spd_alpha_floor)
            if alpha_cfg is not None
            else max(3e-3 * gs.lambda_max, 2.0 * gs.spd_alpha_floor)
        )
        h_cap = 8.0 * dt_s  # 0.12 (well resolved vs h_panel=0.175 while s_max + h = 0.57 < T)
        ct = reconstruct_coordinate_transform(
            space=gb,
            dataset=ds,
            K_tilde=conn.K_tilde,
            G=G,
            functionals=funcs,
            distance_provider=_chord_provider,
            y_coords=y_coords,
            s_grid=s_grid,
            h=h_cap,
            alpha=alpha_use,
            solver="direct",
            n_workers=_N_WORKERS,
        )
        assert np.all(ct.valid_mask), f"{bc_type}: expected all constant-disk points valid"
        phi_exact = (1.0 - ct.s_eff[None, :, None]) * y_coords[:, None, :]
        phi_rmse = float(np.sqrt(np.mean(np.sum((ct.coords - phi_exact) ** 2, axis=2))))

        ws = recover_wave_speed(
            ct,
            lam=None,
            anchor_boundary=True,
            mask_jacobian_folds=True,
            periodic_y=True,
            weight_by_volume=True,
            discrepancy_guard=True,
        )
        interior = (s_grid >= 0.12 - 1e-12) & (s_grid <= 0.42 + 1e-12)
        mask_i = ws.valid_mask & interior[None, :]
        assert np.all(mask_i[:, interior])
        c_rmse = float(np.sqrt(np.mean((ws.c_hat[mask_i] - 1.0) ** 2)))
        print(
            f"\n[Constant Disk ({bc_type}, p={deg}, suzuki4, quad={conn.quadrature})] "
            f"rec={rec.max_rel_error:.2e}, harm={harm.max_rel_error:.2e}, "
            f"spd_floor/lmax={gs.spd_alpha_floor / gs.lambda_max:.2e}, "
            f"Phi_RMSE={phi_rmse:.4f}, c_RMSE={c_rmse:.4f}"
        )
        assert phi_rmse < 3.5e-2
        assert c_rmse < 0.05


# ---------------------------------------------------------------------------
# Fast CI — IC-1 Decoupled Non-Commensurate Noisy D-to-N Recovery
# ---------------------------------------------------------------------------


def test_wavespeed_ic1_non_commensurate_dton() -> None:
    """Spec §5.3.2: IC-1 decoupled D-to-N wave speed recovery (finer mesh, dt_s/dt_fem=13.7, p=5, clean & 1e-3 noise)."""
    T = 0.75
    dt_s = 0.015  # 50 intervals
    basis = BSplineBasis.from_dt_s(T, dt_s, degree=5, right_unclamped=0)
    grid = basis.recording_grid(substeps_per_spline=10)
    dt_fem = dt_s / 13.7  # genuinely non-commensurate ratio!

    curve = CircularArcCurve(center=(0.0, 0.0), radius=1.0, closed=True)
    gb = GeometricBoundaryBasis(curve, n_panels=36, degree=1)
    # Finer non-nested forward mesh (h_scale=0.075 < 0.45 * h_panel -> >2 FEM elements per panel)
    mesh_fn = partial(
        create_adapted_disk_2d,
        center=(0.0, 0.0),
        radius=1.0,
        c_func=1.0,
        h_scale=0.075,
        h_min=0.05,
        h_max=0.095,
        mesh_order=2,
    )
    tc = TimeStepperConfig.suzuki4(dt=dt_fem, t_end=2.0 * T + 2.0 * dt_fem)
    sc = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)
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
    )
    ds_clean = record_response_tensor(basis, grid, worker_factory=fac, n_workers=_N_WORKERS)
    rec_clean = check_discrete_reciprocity(ds_clean.D)
    assert rec_clean.max_rel_error < 1e-5

    G = build_spacetime_gram(basis.gram_matrix(), gb.G_x)
    y_coords = _ordered_disk_rays(gb, n_rays=12)
    s_grid = np.linspace(0.09, 0.45, 13)  # exact 2*dt_s = 0.03 spacing
    h_cap = 8.0 * dt_s
    interior = (s_grid >= 0.12 - 1e-12) & (s_grid <= 0.42 + 1e-12)

    # Verify both clean IC-1 (strict RMSE < 0.05) and 1e-3 noisy IC-1 (RMSE < 0.06, no blowup)
    for noise_rel, alpha_rel, rmse_tol in (
        (0.0, 3e-3, 0.05),
        (1e-3, 4e-3, 0.06),
    ):
        if noise_rel > 0.0:
            ds_use, _ = inject_dataset_noise(ds_clean, noise_level_rel=noise_rel, seed=42)
        else:
            ds_use = ds_clean
        conn = assemble_connecting_matrix(ds_use.D, basis, grid, quadrature="auto")
        gs = check_generalized_spectrum(conn.K_tilde, G)
        funcs = build_harmonic_functionals(gb, ds_use, quadrature="auto")
        fa = pick_boundary_distances_from_traces(
            ds_use.D,
            grid.times,
            gb.dof_coords,
            basis.dt_s,
            G_x=gb.G_x,
            bc_type="dirichlet",
            spline_degree=5,
        )
        dist_provider = make_first_arrival_provider(fa)
        alpha_val = max(alpha_rel * gs.lambda_max, 1.5 * gs.spd_alpha_floor)
        ct = reconstruct_coordinate_transform(
            space=gb,
            dataset=ds_use,
            K_tilde=conn.K_tilde,
            G=G,
            functionals=funcs,
            distance_provider=dist_provider,
            y_coords=y_coords,
            s_grid=s_grid,
            h=h_cap,
            alpha=alpha_val,
            solver="direct",
            n_workers=_N_WORKERS,
        )
        ws = recover_wave_speed(
            ct,
            lam=None,
            anchor_boundary=True,
            mask_jacobian_folds=True,
            periodic_y=True,
            weight_by_volume=True,
            discrepancy_guard=True,
        )
        mask_i = ws.valid_mask & interior[None, :]
        assert np.sum(mask_i) >= 100
        c_rmse = float(np.sqrt(np.mean((ws.c_hat[mask_i] - 1.0) ** 2)))
        phi_exact = (1.0 - ct.s_eff[None, :, None]) * y_coords[:, None, :]
        phi_rmse = float(np.sqrt(np.mean(np.sum((ct.coords[mask_i] - phi_exact[mask_i]) ** 2, axis=1))))
        print(
            f"\n[IC-1 Non-Commensurate D-to-N (ratio=13.7, noise={noise_rel:.0e}, alpha_rel={alpha_rel:.1e})] "
            f"rec_clean={rec_clean.max_rel_error:.2e}, Phi_RMSE={phi_rmse:.4f}, c_RMSE={c_rmse:.4f}"
        )
        assert math.isfinite(c_rmse) and c_rmse < rmse_tol


# ---------------------------------------------------------------------------
# Slow Benchmark — Heterogeneous TWO_LENS_SPEED Before / After D-to-N Ablation
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_wavespeed_two_lens_temporal_ablation() -> None:
    """Spec §5.3.3: Before/after D-to-N wave speed ablation on make_two_lens_speed() across an alpha sweep."""
    c_fn = make_two_lens_speed()
    T = 0.70
    dt_s = 0.0125  # 56 intervals
    substeps = 10
    curve = CircularArcCurve(center=(0.0, 0.0), radius=1.0, closed=True)
    gb = GeometricBoundaryBasis(curve, n_panels=52, degree=1)
    mesh_fn = partial(
        create_adapted_disk_2d,
        center=(0.0, 0.0),
        radius=1.0,
        c_func=c_fn,
        h_scale=0.12,
        h_min=0.045,
        h_max=0.15,
        mesh_order=2,
    )
    sc = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    # Independent finer eikonal oracle strictly for ground-truth evaluation (never passed to inversion)
    ref_bundle = create_adapted_disk_2d(
        center=(0.0, 0.0),
        radius=1.0,
        c_func=c_fn,
        h_scale=0.055,
        h_min=0.025,
        h_max=0.075,
        comm=MPI.COMM_SELF,
        mesh_order=2,
    )
    oracle_ref = FEniCSxEikonalOracle(
        ref_bundle.mesh,
        c=c_fn,
        facet_tags=ref_bundle.facet_tags,
        gamma_tags=1,
        eikonal_degree=2,
    )

    y_coords = _ordered_disk_rays(gb, n_rays=16)
    s_grid = np.linspace(0.075, 0.450, 16)
    h_cap = 5.0 * dt_s
    s_eff = s_grid + 0.5 * h_cap
    interior_s = (s_grid >= 0.10 - 1e-12) & (s_grid <= 0.375 + 1e-12)

    # (label, degree, tc_factory, substeps_per_knot, quadrature)
    configs = [
        ("before_p3_nm50_s10_simp", 3, TimeStepperConfig.newmark_half, 10, "simpson"),
        ("before_p3_cn_s10_simp", 3, TimeStepperConfig.average_acceleration, 10, "simpson"),
        ("after_p5_suz4_s10_auto", 5, TimeStepperConfig.suzuki4, 10, "auto"),
        ("after_p5_y6_s8_auto", 5, TimeStepperConfig.yoshida6, 8, "auto"),
    ]
    # Generalized relative alpha sweep: alpha = alpha_rel * lambda_max(K_tilde, G)
    alpha_rels = (1e-2, 3e-3, 1e-3, 3e-4, 1e-4)

    stage0_summary: dict[str, dict[str, float]] = {}
    sweep_summary: dict[tuple[str, float], dict[str, float]] = {}

    try:
        phi_exact, before_cut = _trace_precut_geodesics(oracle_ref, y_coords, s_eff, c_fn)

        for label, deg, tc_factory, s_k, quad in configs:
            basis = BSplineBasis.from_dt_s(T, dt_s, degree=deg, right_unclamped=0)
            grid = basis.recording_grid(substeps_per_spline=substeps)
            dt_fem = dt_s / float(s_k)
            tc = tc_factory(dt=dt_fem, t_end=2.0 * T + 2.0 * dt_fem)
            fac = WaveSolverWorkerFactory(
                mesh_factory=mesh_fn,
                time_config=tc,
                solver_config=sc,
                c=c_fn,
                gamma_tags=1,
                acquisition_mode="discrete_receivers",
                geom_basis=gb,
                receiver_oversampling=4.0,
                receiver_quadrature="gauss_panel",
                pde_form="non_divergence",
                bc_type="dirichlet",
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                ds = record_response_tensor(basis, grid, worker_factory=fac, n_workers=_N_WORKERS)

            rec = check_discrete_reciprocity(ds.D)
            conn = assemble_connecting_matrix(ds.D, basis, grid, quadrature=quad)
            spec = check_connecting_matrix_spectrum(conn.M_mat, conn.K_tilde)
            G = build_spacetime_gram(basis.gram_matrix(), gb.G_x)
            gs = check_generalized_spectrum(conn.K_tilde, G)
            funcs = build_harmonic_functionals(gb, ds, quadrature=quad)

            ad_chk, sp_chk = fac()
            try:
                blag = check_blagoveshchenskii_identity(
                    ad_chk, sp_chk, basis, conn.K_tilde, grid=grid, n_trials=2, seed=7
                )
                harm = check_harmonic_functional_identity(
                    ad_chk, sp_chk, ds, funcs, rng=13, n_trials=2
                )
            finally:
                ad_chk.close()

            neg_eig_floor = abs(min(0.0, spec.lambda_min)) / max(spec.lambda_max, 1e-30)
            gen_spd_floor = gs.spd_alpha_floor / max(gs.lambda_max, 1e-30)
            stage0_summary[label] = {
                "reciprocity": rec.max_rel_error,
                "blag_err": blag.max_rel_error,
                "harm_err": harm.max_rel_error,
                "neg_eig_floor": neg_eig_floor,
                "gen_spd_floor": gen_spd_floor,
                "lmax_gen": gs.lambda_max,
            }

            # Blind first-arrival distance provider from D-to-N traces
            fa = pick_boundary_distances_from_traces(
                ds.D,
                grid.times,
                gb.dof_coords,
                basis.dt_s,
                G_x=gb.G_x,
                bc_type="dirichlet",
                spline_degree=deg,
            )
            dist_provider = make_first_arrival_provider(fa)

            for a_rel in alpha_rels:
                alpha_val = a_rel * gs.lambda_max
                m_rel = relative_alpha_metrics(alpha_val, conn.K_tilde, G)
                try:
                    ct = reconstruct_coordinate_transform(
                        space=gb,
                        dataset=ds,
                        K_tilde=conn.K_tilde,
                        G=G,
                        functionals=funcs,
                        distance_provider=dist_provider,
                        y_coords=y_coords,
                        s_grid=s_grid,
                        h=h_cap,
                        alpha=alpha_val,
                        solver="direct",
                        n_workers=_N_WORKERS,
                    )
                    ws = recover_wave_speed(
                        ct,
                        lam=None,
                        anchor_boundary=True,
                        mask_jacobian_folds=True,
                        periodic_y=True,
                        weight_by_volume=True,
                        discrepancy_guard=True,
                    )
                    both_phi = ct.valid_mask & before_cut & interior_s[None, :]
                    both_c = ws.valid_mask & before_cut & interior_s[None, :]
                    phi_rmse = (
                        float(
                            np.sqrt(
                                np.mean(np.sum((ct.coords[both_phi] - phi_exact[both_phi]) ** 2, axis=1))
                            )
                        )
                        if np.sum(both_phi) >= 20
                        else float("nan")
                    )
                    if np.sum(both_c) >= 20:
                        pts_c = ws.coords[both_c]
                        c_true_c = c_fn(
                            np.vstack([pts_c[:, 0], pts_c[:, 1], np.zeros(pts_c.shape[0])])
                        )
                        c_rmse = float(np.sqrt(np.mean((ws.c_hat[both_c] - c_true_c) ** 2)))
                    else:
                        c_rmse = float("nan")
                    valid_frac = float(np.sum(both_c)) / max(1.0, float(np.sum(before_cut & interior_s[None, :])))
                    spd_ok = True
                except (scipy.linalg.LinAlgError, RuntimeError):
                    phi_rmse = float("nan")
                    c_rmse = float("nan")
                    valid_frac = 0.0
                    spd_ok = False

                sweep_summary[(label, a_rel)] = {
                    "alpha_rel_K2": m_rel["alpha_rel_spectral"],
                    "phi_rmse": phi_rmse,
                    "c_rmse": c_rmse,
                    "valid_frac": valid_frac,
                    "spd_ok": float(spd_ok),
                }
    finally:
        oracle_ref.close()

    # Print concise Stage-0 and end-to-end before/after summary tables
    print("\n=== TWO_LENS_SPEED D-to-N Temporal Ablation — Stage-0 Operator Fidelity ===")
    print(
        f"{'config':25s} | {'reciprocity':>11s} | {'blag_err':>10s} | "
        f"{'harm_err':>10s} | {'neg_eig_flr':>11s} | {'gen_spd_flr':>11s}"
    )
    print("-" * 92)
    for label, _, _, _, _ in configs:
        s0 = stage0_summary[label]
        print(
            f"{label:25s} | {s0['reciprocity']:11.3e} | {s0['blag_err']:10.3e} | "
            f"{s0['harm_err']:10.3e} | {s0['neg_eig_floor']:11.3e} | {s0['gen_spd_floor']:11.3e}"
        )

    print("\n=== TWO_LENS_SPEED D-to-N Temporal Ablation — Wave Speed RMSE Across Relative Alpha ===")
    print(
        f"{'config':25s} | {'a/lmax_G':>9s} | {'a/||K||2':>9s} | "
        f"{'Phi_RMSE':>9s} | {'c_RMSE':>9s} | {'valid':>6s}"
    )
    print("-" * 80)
    for label, _, _, _, _ in configs:
        for a_rel in alpha_rels:
            sw = sweep_summary[(label, a_rel)]
            phi_s = f"{sw['phi_rmse']:9.4f}" if math.isfinite(sw["phi_rmse"]) else f"{'INDEF':>9s}"
            c_s = f"{sw['c_rmse']:9.4f}" if math.isfinite(sw["c_rmse"]) else f"{'INDEF':>9s}"
            print(
                f"{label:25s} | {a_rel:9.1e} | {sw['alpha_rel_K2']:9.1e} | "
                f"{phi_s} | {c_s} | {100.0 * sw['valid_frac']:5.1f}%"
            )

    # Assertions: hardened configs strictly beat coarse baselines on Stage-0 fidelity & small-alpha stability
    base_cn = stage0_summary["before_p3_cn_s10_simp"]
    base_nm50 = stage0_summary["before_p3_nm50_s10_simp"]
    for hard_lbl in ("after_p5_suz4_s10_auto", "after_p5_y6_s8_auto"):
        h_s0 = stage0_summary[hard_lbl]
        assert h_s0["reciprocity"] < 1e-5
        assert h_s0["blag_err"] < 1e-5
        assert h_s0["blag_err"] < 1e-3 * base_cn["blag_err"]
        assert h_s0["harm_err"] < 1e-3  # bounded by P1-panel vs P2-curved-mesh projection floor
        assert h_s0["neg_eig_floor"] < 1e-7
        assert h_s0["neg_eig_floor"] < 1e-2 * base_cn["neg_eig_floor"]
        assert h_s0["neg_eig_floor"] < 1e-2 * base_nm50["neg_eig_floor"]

        # Hardened configs remain strictly SPD and strictly beat coarse baselines across small alpha
        for a_chk in (3e-3, 1e-3, 3e-4):
            sw_h = sweep_summary[(hard_lbl, a_chk)]
            sw_b = sweep_summary[("before_p3_cn_s10_simp", a_chk)]
            assert sw_h["spd_ok"] == 1.0
            assert math.isfinite(sw_h["c_rmse"]) and sw_h["c_rmse"] < 0.045
            assert sw_h["phi_rmse"] < 0.65 * sw_b["phi_rmse"]
            assert sw_h["c_rmse"] < 0.85 * sw_b["c_rmse"]

        # Best c_RMSE over the sweep strictly improves on baseline
        best_hard = min(
            sweep_summary[(hard_lbl, a)]["c_rmse"]
            for a in alpha_rels
            if math.isfinite(sweep_summary[(hard_lbl, a)]["c_rmse"])
        )
        best_base = min(
            sweep_summary[("before_p3_cn_s10_simp", a)]["c_rmse"]
            for a in alpha_rels
            if math.isfinite(sweep_summary[("before_p3_cn_s10_simp", a)]["c_rmse"])
        )
        assert best_hard < best_base
