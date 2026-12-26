"""End-to-end Boundary Distance Function (BDF) benchmark and diagnostic visualization script.

Runs Tests 1, 2, and 3 from ``plans/bcm/bdf_curves.md``:
  - Test 1: Flat rectangle constant speed (baseline + Check 2 h-convergence)
  - Test 2: Curved unit disk constant speed (interior chord distance + arc-length regression)
  - Test 3: Curved unit disk heterogeneous speed (FEniCSx eikonal oracle, no analytical BDF)

Saves headless diagnostic PNGs and cached HDF5 trace datasets to ``outputs/``.
"""

from __future__ import annotations

import argparse
from functools import partial
import math
import os
from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from mpi4py import MPI
import numpy as np

from bcm import (
    AnalyticalOracle,
    BCVolumeEstimator,
    BoundaryDistanceLookup,
    CircularArcCurve,
    BSplineBasis,
    FEniCSxEikonalOracle,
    GeometricBoundaryBasis,
    LineSegmentCurve,
    TraceDataset,
    VolumeCache,
    WaveSolverWorkerFactory,
    assemble_connecting_matrix,
    build_spacetime_gram,
    build_spacetime_sobolev_gram,
    build_volume_rhs_from_dataset,
    check_discrete_reciprocity,
    check_generalized_spectrum,
    compute_boundary_distance_curve,
    compute_overlap_curve,
    create_adapted_disk_with_arc_2d,
    create_adapted_rectangle_with_active_top_2d,
    estimate_operator_noise_norm,
    inject_dataset_noise,
    make_first_arrival_provider,
    make_test3_speed,
    pick_boundary_distances_from_traces,
    record_response_tensor,
)
from wave_solver import SolverConfig, TimeStepperConfig


def _load_or_record(
    cache_path: Path | None,
    basis: BSplineBasis,
    grid: Any,
    factory: WaveSolverWorkerFactory,
    n_workers: int,
    metadata: dict[str, Any],
    store_receiver_traces: bool = True,
) -> tuple[TraceDataset, Any]:
    expected_n_xs = factory.geom_basis.n_xs if factory.geom_basis is not None else None
    if cache_path is not None and cache_path.exists():
        ds = TraceDataset.load(cache_path)
        cb_ok = (ds.control_basis is not None) if factory.acquisition_mode == "discrete_receivers" else True
        nxs_ok = (expected_n_xs is None) or (ds.n_xs == expected_n_xs)
        if cb_ok and nxs_ok and ds.n_ts == basis.n_ts and ds.n_tr == grid.n_tr and ds.spline_degree == basis.degree:
            print(f"  Loaded cached traces from {cache_path}")
            if ds.control_basis is not None:
                return ds, ds.control_basis
            adapter, cs = factory()
            adapter.close()
            return ds, cs

    t0 = time.perf_counter()
    ds = record_response_tensor(
        basis,
        grid,
        worker_factory=factory,
        n_workers=n_workers,
        store_receiver_traces=(
            store_receiver_traces
            and factory.acquisition_mode == "discrete_receivers"
            and factory.bc_type == "neumann"
        ),
        archive_path=cache_path,
        metadata=metadata,
    )
    print(f"  Recorded traces in {time.perf_counter() - t0:.1f}s (N_xs={ds.n_xs}, N_ts={basis.n_ts})")
    if ds.control_basis is not None:
        return ds, ds.control_basis
    adapter, cs = factory()
    adapter.close()
    return ds, cs


def _plot_test1_h_convergence(out_dir: Path) -> None:
    an = AnalyticalOracle.flat_rectangle()
    y = np.array([0.0, 0.0], dtype=np.float64)
    s, T, dt_s = 0.30, 1.0, 0.025
    xs = np.linspace(-0.75, 0.75, 31)
    z_pts = np.column_stack([xs, np.zeros_like(xs)])
    r_exact = np.sqrt(xs * xs + s * s)

    hs = [0.05, 0.025, 0.0125]
    curves: dict[float, np.ndarray] = {}
    max_errs: list[float] = []
    for h in hs:
        res = compute_boundary_distance_curve(
            volume_fn=lambda tau, _a: an.exact_domain_volume(tau),
            y=y,
            s=s,
            h=h,
            z_pts=z_pts,
            T=T,
            dt_s=dt_s,
            alpha=0.0,
            oracle=an,
            xtol=2e-4,
        )
        curves[h] = res.d_hat
        max_errs.append(float(np.max(np.abs(res.d_hat - r_exact))))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(xs, r_exact, "k-", lw=2.0, label="Exact $r_{x(y,s)}(z)$")
    for h in hs:
        axes[0].plot(xs, curves[h], "--", lw=1.5, label=f"$d_h^{{\\mathrm{{exact}}}}$ ($h={h}$)")
    axes[0].set_xlabel("$z_1$")
    axes[0].set_ylabel("Boundary distance")
    axes[0].set_title("Check 2: Exact-Volume BDF ($s=0.30$)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for h in hs:
        axes[1].plot(xs, curves[h] - r_exact, lw=1.5, label=f"$h={h}$ (max={np.max(np.abs(curves[h]-r_exact)):.4f})")
    axes[1].axhline(0.0, color="k", lw=0.8, alpha=0.5)
    axes[1].set_xlabel("$z_1$")
    axes[1].set_ylabel("$d_h^{\\mathrm{exact}}(z) - r_{x(y,s)}(z)$")
    axes[1].set_title("Check 2: Geometric Distortion Convergence ($h \\to 0$)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    out_path = out_dir / "bdf_test1_h_convergence.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved Check 2 plot: {out_path} (max errs={max_errs})")


def _run_test_scenario(
    test_id: int,
    out_dir: Path,
    n_workers: int,
    use_cache: bool,
    quick: bool,
    acquisition_mode: str = "discrete_receivers",
    noise_level_rel: float = 0.0,
    noise_seed: int = 0,
    bc_type: str = "neumann",
    spline_degree: int | None = None,
    right_unclamped: int | None = None,
    reg_norm: str = "l2",
) -> dict[str, Any]:
    alphas = (1e-4, 1e-3, 1e-2) if bc_type == "dirichlet" else (1e-5, 1e-4, 1e-3)
    alpha_mid = alphas[1]
    p_deg: int = (
        int(spline_degree)
        if spline_degree is not None
        else (5 if bc_type == "dirichlet" else 3)
    )
    r_unc: int = (
        int(right_unclamped)
        if right_unclamped is not None
        else ((p_deg + 1) // 2 if bc_type == "dirichlet" else 0)
    )
    is_dton_refined = bc_type == "dirichlet"
    deg_suffix = f"_p{p_deg}" if p_deg != 3 else ""
    fine_suffix = "_fine" if is_dton_refined else ""
    bc_suffix = ("_dton" if bc_type == "dirichlet" else "") + deg_suffix + fine_suffix
    extra_sfx = (f"_u{r_unc}" if r_unc > 0 else "") + (
        "_h1" if reg_norm == "h1" else ""
    )
    if test_id == 1:
        name = "Test 1: Flat Constant"
        T = 1.0
        dt_s = (1.0 / 120.0) if is_dton_refined else 0.0125
        s, h = 0.30, 0.045
        mesh_fac = partial(
            create_adapted_rectangle_with_active_top_2d,
            x_bounds=(-3.0, 3.0),
            y_bounds=(-1.5, 0.0),
            gamma_x=(-1.5, 1.5),
            h_scale=0.09 if is_dton_refined else 0.14,
            h_gamma=0.016 if is_dton_refined else 0.032,
            transition_width=0.22,
            mesh_order=1,
        )
        geom_basis = GeometricBoundaryBasis.uniform(
            LineSegmentCurve(start=(-1.5, 0.0), end=(1.5, 0.0)), n_xs=95, degree=1
        )
        c_spec: Any = 1.0
        oracle: Any = AnalyticalOracle.flat_rectangle()
        y = np.array([0.0, 0.0])
        nu = np.array([0.0, -1.0])
        c_and_grad = oracle.c_and_grad
        coords_1d = np.linspace(-0.75, 0.75, 11 if quick else 21)
        z_all = np.column_stack([coords_1d, np.zeros_like(coords_1d)])
        xlabel = "$z_1$"
        diag_offsets = [np.array([0.0, 0.0]), np.array([0.25, 0.0]), np.array([0.55, 0.0])]
        diag_labels = ["$z=y$", "$z_1=0.25$", "$z_1=0.55$"]
    elif test_id == 2:
        name = "Test 2: Curved Disk Constant"
        T = 0.9
        dt_s = 0.010 if is_dton_refined else 0.015
        s, h = 0.30, 0.045
        mesh_fac = partial(
            create_adapted_disk_with_arc_2d,
            radius=1.0,
            arc_angles=(-2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0),
            h_scale=0.075 if is_dton_refined else 0.10,
            h_gamma=0.017 if is_dton_refined else 0.025,
            transition_width=0.20,
            mesh_order=2,
            include_midpoint_vertex=True,
        )
        geom_basis = GeometricBoundaryBasis.uniform(
            CircularArcCurve((0.0, 0.0), 1.0, -2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0, closed=False),
            n_xs=121,
            degree=1,
        )
        c_spec = 1.0
        oracle = AnalyticalOracle.disk()
        y = np.array([1.0, 0.0])
        nu = np.array([-1.0, 0.0])
        c_and_grad = oracle.c_and_grad
        coords_1d = np.linspace(-math.pi / 3.0, math.pi / 3.0, 11 if quick else 17)
        z_all = np.column_stack([np.cos(coords_1d), np.sin(coords_1d)])
        xlabel = "$\\theta_z$ (rad)"
        diag_offsets = [
            np.array([1.0, 0.0]),
            np.array([math.cos(0.25), math.sin(0.25)]),
            np.array([math.cos(0.60), math.sin(0.60)]),
        ]
        diag_labels = ["$\\theta=0$", "$\\theta=0.25$", "$\\theta=0.60$"]
    elif test_id == 3:
        name = "Test 3: Curved Disk Heterogeneous"
        T = 0.75
        dt_s = (0.75 / 90.0) if is_dton_refined else 0.0125
        s, h = 0.25, 0.04
        speed = make_test3_speed()
        mesh_fac = partial(
            create_adapted_disk_with_arc_2d,
            radius=1.0,
            arc_angles=(-2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0),
            c_func=speed,
            h_scale=0.075 if is_dton_refined else 0.10,
            h_gamma=0.017 if is_dton_refined else 0.025,
            transition_width=0.20,
            mesh_order=2,
            include_midpoint_vertex=True,
        )
        geom_basis = GeometricBoundaryBasis.uniform(
            CircularArcCurve((0.0, 0.0), 1.0, -2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0, closed=False),
            n_xs=121,
            degree=1,
        )
        c_spec = speed
        eik_bundle = create_adapted_disk_with_arc_2d(
            radius=1.0,
            arc_angles=(-2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0),
            c_func=speed,
            h_scale=0.06,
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
        y = np.array([1.0, 0.0])
        nu = np.array([-1.0, 0.0])
        c_and_grad = speed.c_and_grad
        coords_1d = np.linspace(-math.pi / 3.0, math.pi / 3.0, 11 if quick else 17)
        z_all = np.column_stack([np.cos(coords_1d), np.sin(coords_1d)])
        xlabel = "$\\theta_z$ (rad)"
        diag_offsets = [
            np.array([1.0, 0.0]),
            np.array([math.cos(0.25), math.sin(0.25)]),
            np.array([math.cos(-0.45), math.sin(-0.45)]),
        ]
        diag_labels = ["$\\theta=0$", "$\\theta=+0.25$", "$\\theta=-0.45$"]
    else:
        raise ValueError(f"Unsupported test_id {test_id}")

    print("\n" + "=" * 72)
    print(
        f"{name} (T={T}, dt_s={dt_s:.4f}, s={s}, h={h}, bc={bc_type}, "
        f"mode={acquisition_mode}, noise={noise_level_rel:.1e})"
    )
    print("=" * 72)

    try:
        basis = BSplineBasis.from_dt_s(T, dt_s, degree=p_deg)
        sub_sp = 10 if bc_type == "dirichlet" else (4 if acquisition_mode == "discrete_receivers" else 2)
        grid = basis.recording_grid(substeps_per_spline=sub_sp)
        r_tags = (1, 2) if bc_type == "dirichlet" else None
        if acquisition_mode == "discrete_receivers":
            dt_fem = grid.dt_r * 0.83
            time_cfg = TimeStepperConfig.suzuki4(dt=dt_fem, t_end=2.0 * T + 2.0 * dt_fem)
            factory = WaveSolverWorkerFactory(
                mesh_factory=mesh_fac,
                time_config=time_cfg,
                solver_config=SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0),
                c=c_spec,
                gamma_tags=1,
                acquisition_mode="discrete_receivers",
                geom_basis=geom_basis,
                receiver_oversampling=2.0,
                bc_type=bc_type,  # type: ignore[arg-type]
                receiver_aperture_tags=r_tags,
            )
            cache_suffix = f"_discrete{bc_suffix}_traces.h5"
        else:
            factory = WaveSolverWorkerFactory(
                mesh_factory=mesh_fac,
                time_config=TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T, n_steps=grid.n_tr - 1),
                solver_config=SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0),
                c=c_spec,
                gamma_tags=1,
                acquisition_mode="exact_galerkin",
                control_degree=1,
                bc_type=bc_type,  # type: ignore[arg-type]
                receiver_aperture_tags=r_tags,
            )
            cache_suffix = f"{bc_suffix}_traces.h5"

        cache_path = (out_dir / f"bdf_test{test_id}{cache_suffix}") if use_cache else None
        ds, cs = _load_or_record(
            cache_path, basis, grid, factory, n_workers, metadata={"test_id": test_id, "name": name}
        )
        if r_unc != 0:
            ds = ds.with_right_unclamped(r_unc)
            basis = ds.basis
            grid = ds.grid

        # Optional noise injection (0.0 -> exact noise-free copy, injects into D, U_rec, and S_*)
        ds_use, _ = inject_dataset_noise(ds, noise_level_rel, seed=noise_seed)
        D_use = ds_use.D
        U_use = ds_use.U_rec
        recip = check_discrete_reciprocity(D_use)
        conn = assemble_connecting_matrix(D_use, basis, grid, quadrature="auto")
        if reg_norm == "h1":
            h_x_c = float(cs.h_panel) if hasattr(cs, "h_panel") else float(
                np.median(np.sort(np.linalg.norm(cs.dof_coords[:, None, :2] - cs.dof_coords[None, :, :2], axis=2), axis=1)[:, 1])
            )
            G = build_spacetime_sobolev_gram(
                basis.gram_matrix(), cs.G_x, basis.stiffness_matrix(), cs.K_x,
                beta_t=0.0, beta_x=(2.0 * h_x_c) ** 2,
            )
        else:
            G = build_spacetime_gram(basis.gram_matrix(), cs.G_x)
        b = build_volume_rhs_from_dataset(ds_use, quadrature="auto")
        spec_full = check_generalized_spectrum(conn.K_tilde, G)
        est_op = estimate_operator_noise_norm(
            basis, grid, G, method="from_antisymmetric", D=D_use, n_draws=3, seed=5
        )
        alpha_floor = max(1.2 * est_op.delta_op, 1.5 * spec_full.spd_alpha_floor)
        print(
            f"  [Diagnostics] recip={recip.max_rel_error:.2e}, asym={conn.asymmetry_rel:.2e}, "
            f"gen_lmin={spec_full.lambda_min:.2e}, delta_op={est_op.delta_op:.2e}, alpha_floor={alpha_floor:.2e}"
        )

        # Oracle-free data-driven boundary travel times (IC-3)
        fa = pick_boundary_distances_from_traces(
            D_use,
            grid.times,
            cs.dof_coords,
            dt_s,
            G_x=cs.G_x,
            U_rec=U_use,
            receiver_coords=ds.receiver_coords,
            bc_type=bc_type,  # type: ignore[arg-type]
        )
        data_lookup = BoundaryDistanceLookup.from_provider(
            fa.pts_gamma, make_first_arrival_provider(fa), is_exact_metric=False
        )
        est = BCVolumeEstimator(
            conn.K_tilde, G, b, basis, cs, solver="direct", support_mode="centered", alpha_floor=spec_full.spd_alpha_floor
        )

        # Check 4 diagnostic overlaps (oracle-free on BC path; oracle ONLY for exact-volume ceiling)
        overlaps_bc = []
        overlaps_ex = []
        vc_bc, vc_ex = VolumeCache(), VolumeCache()
        alpha_ov = max(alpha_mid, alpha_floor)
        for z_d in diag_offsets:
            overlaps_bc.append(
                compute_overlap_curve(
                    est.compute_domain_volume, y, s, h, z_d, T, dt_s, alpha_ov, dist_lookup=data_lookup, n_samples=15, cache=vc_bc
                )
            )
            overlaps_ex.append(
                compute_overlap_curve(
                    lambda tau, _a: oracle.exact_domain_volume(tau),
                    y,
                    s,
                    h,
                    z_d,
                    T,
                    dt_s,
                    0.0,
                    oracle=oracle,
                    n_samples=25,
                    cache=vc_ex,
                )
            )

        # Check 5 oracle-free BDF curves across alpha (no true_bdf receiver pre-filtering!)
        bc_curves: dict[float, np.ndarray] = {}
        bc_horizon: dict[float, np.ndarray] = {}
        for alpha in alphas:
            a_eff = max(alpha, alpha_floor)
            res_bc = compute_boundary_distance_curve(
                est.compute_domain_volume,
                y,
                s,
                h,
                z_all,
                T,
                dt_s,
                a_eff,
                dist_lookup=data_lookup,
                xtol=2e-3,
            )
            bc_curves[alpha] = res_bc.d_hat
            bc_horizon[alpha] = res_bc.out_of_horizon

        # Evaluation-only ground truth & Check 2 exact-volume ceiling
        r_all = oracle.true_bdf(y, nu, s, z_all, c_and_grad, cut_locus_tol=5e-3)
        res_ex_all = compute_boundary_distance_curve(
            volume_fn=lambda tau, _a: oracle.exact_domain_volume(tau),
            y=y,
            s=s,
            h=h,
            z_pts=z_all,
            T=T,
            dt_s=dt_s,
            alpha=0.0,
            oracle=oracle,
            xtol=1e-3,
        )
        keep = (~bc_horizon[alpha_mid]) & (~res_ex_all.out_of_horizon)
        coords_keep = coords_1d[keep]
        z_keep = z_all[keep]
        r_true = r_all[keep]
        d_ex_keep = res_ex_all.d_hat[keep]

        d_mid = bc_curves[alpha_mid][keep]
        rmse_bc = float(np.sqrt(np.mean((d_mid - d_ex_keep) ** 2)))
        max_bc = float(np.max(np.abs(d_mid - d_ex_keep)))
        rmse_tot = float(np.sqrt(np.mean((d_mid - r_true) ** 2)))
        print(
            f"  [Check 5] alpha={max(alpha_mid, alpha_floor):.1e}: RMSE(bc, dh_exact)={rmse_bc:.4f}, "
            f"max={max_bc:.4f}, RMSE(bc, true)={rmse_tot:.4f}"
        )

        arc_curve: np.ndarray | None = None
        if test_id == 2:
            def _arc_provider(pts: np.ndarray) -> np.ndarray:
                ang = np.arctan2(pts[:, 1], pts[:, 0])
                diff = np.abs(ang[:, None] - ang[None, :])
                return np.minimum(diff, 2.0 * math.pi - diff)

            arc_res = compute_boundary_distance_curve(
                est.compute_domain_volume,
                y,
                s,
                h,
                z_keep,
                T,
                dt_s,
                max(alpha_mid, alpha_floor),
                boundary_distance_provider=_arc_provider,
                pts_gamma_for_provider=cs.dof_coords[:, :2],
                xtol=2e-3,
            )
            arc_curve = arc_res.d_hat
            valid = ~arc_res.out_of_horizon
            rmse_arc = float(np.sqrt(np.mean((arc_curve[valid] - r_true[valid]) ** 2)))
            print(f"  [Check 5 Regression] Arc-length RMSE={rmse_arc:.4f} vs data-picked RMSE={rmse_tot:.4f}")

        mode_desc = "discrete receivers" if acquisition_mode == "discrete_receivers" else "exact Galerkin"
        noise_desc = "noise-free" if noise_level_rel == 0.0 else rf"noise $\sigma_{{\mathrm{{rel}}}}={noise_level_rel:.1e}$"
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7))
        axes[0].plot(coords_keep, r_true, "k-", lw=2.2, label="True $r_{x(y,s)}(z)$")
        axes[0].plot(coords_keep, d_ex_keep, "k--", lw=1.6, label="$d_h^{\\mathrm{exact}}$")
        styles = {alphas[0]: ("tab:blue", "o-"), alphas[1]: ("tab:red", "s-"), alphas[2]: ("tab:green", "^-")}
        for alpha in alphas:
            col, sty = styles[alpha]
            a_eff = max(alpha, alpha_floor)
            axes[0].plot(coords_keep, bc_curves[alpha][keep], sty, color=col, ms=4, lw=1.3, label=f"BC $\\alpha={a_eff:.1e}$")
        if arc_curve is not None:
            axes[0].plot(coords_keep, arc_curve, "x:", color="tab:purple", lw=1.5, label="Arc-length (regression)")
        axes[0].set_xlabel(xlabel)
        axes[0].set_ylabel("Boundary distance")
        axes[0].set_title(f"Oracle-Free BDF ({bc_type}, $s={s}, h={h}$)")
        axes[0].legend(fontsize=8)
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(coords_keep, d_mid - d_ex_keep, "s-", color="tab:red", ms=4, label=f"Pure BC err (RMSE={rmse_bc:.4f})")
        axes[1].plot(coords_keep, d_mid - r_true, "o--", color="tab:blue", ms=4, label=f"Total err (RMSE={rmse_tot:.4f})")
        axes[1].axhline(0.0, color="k", lw=0.8, alpha=0.5)
        axes[1].set_xlabel(xlabel)
        axes[1].set_ylabel("Error")
        axes[1].set_title(rf"Reconstruction Errors ($\alpha={max(alpha_mid, alpha_floor):.1e}$)")
        axes[1].legend(fontsize=8)
        axes[1].grid(True, alpha=0.3)

        unc_tag = f", r={r_unc}" if r_unc > 0 else ""
        reg_tag = f", {reg_norm.upper()}" if reg_norm == "h1" else ""
        fig.suptitle(f"{name} ({bc_type}{unc_tag}{reg_tag}, {mode_desc}, {noise_desc})", fontsize=11.5)
        fig.tight_layout()
        fig_path = out_dir / f"bdf_curves_test{test_id}{bc_suffix}{extra_sfx}.png"
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)
        print(f"  Saved BDF plot: {fig_path}")

        return {
            "name": name,
            "diag_labels": diag_labels,
            "overlaps_bc": overlaps_bc,
            "overlaps_ex": overlaps_ex,
            "rmse_bc": rmse_bc,
            "rmse_tot": rmse_tot,
        }
    finally:
        if hasattr(oracle, "close"):
            oracle.close()


def _plot_overlap_diagnostics(
    results: list[dict[str, Any]],
    out_dir: Path,
    *,
    acquisition_mode: str = "discrete_receivers",
    noise_level_rel: float = 0.0,
    bc_type: str = "neumann",
    extra_sfx: str = "",
) -> None:
    n_rows = len(results)
    if n_rows == 0:
        return
    bc_suffix = "_dton" if bc_type == "dirichlet" else ""
    mode_desc = "discrete receivers" if acquisition_mode == "discrete_receivers" else "exact Galerkin"
    noise_desc = "noise-free" if noise_level_rel == 0.0 else rf"noise $\sigma_{{\mathrm{{rel}}}}={noise_level_rel:.1e}$"
    fig, axes = plt.subplots(n_rows, 3, figsize=(13, 3.5 * n_rows), squeeze=False)
    for row, res in enumerate(results):
        for col in range(3):
            ax = axes[row, col]
            ov_ex = res["overlaps_ex"][col]
            ov_bc = res["overlaps_bc"][col]
            ax.plot(ov_ex.r_grid, ov_ex.rho_grid, "k-", lw=1.8, label="Exact $\\rho(r)$")
            ax.plot(ov_bc.r_grid, ov_bc.rho_grid, "o-", color="tab:red", ms=3.5, lw=1.3, label="BC $\\hat{\\rho}(r)$")
            ax.plot(ov_bc.r_grid, ov_bc.rho_isotonic, "--", color="tab:blue", lw=1.2, label="Isotonic")
            ax.axhline(0.5, color="gray", ls=":", lw=1.0)
            ax.set_title(f"{res['name']} — {res['diag_labels'][col]}", fontsize=9)
            ax.set_xlabel("$r$")
            ax.set_ylabel("$\\rho(r)$")
            ax.set_ylim(-0.15, 1.15)
            ax.grid(True, alpha=0.3)
            if row == 0 and col == 0:
                ax.legend(fontsize=7.5)
    fig.suptitle(f"Check 4: Normalized Overlap Diagnostics ({bc_type}, {mode_desc}, {noise_desc})", fontsize=11.5)
    fig.tight_layout()
    out_path = out_dir / f"bdf_overlap_diagnostics{bc_suffix}{extra_sfx}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved Check 4 overlap diagnostics: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="BDF Curve Reconstruction & Verification Demo")
    parser.add_argument("--tests", type=int, nargs="+", default=[1, 2, 3], choices=[1, 2, 3])
    parser.add_argument("--workers", type=int, default=min(16, max(1, os.cpu_count() or 1)))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--no-cache-traces", action="store_true", help="Re-record traces even if cached HDF5 exists")
    parser.add_argument("--quick", action="store_true", help="Use fewer receiver points for a faster run")
    parser.add_argument(
        "--bc-type",
        choices=("neumann", "dirichlet"),
        default="neumann",
        help="Boundary data type: 'neumann' (N-to-D, default) or 'dirichlet' (D-to-N)",
    )
    parser.add_argument(
        "--spline-degree",
        type=int,
        choices=(3, 4, 5),
        default=None,
        help="Temporal cardinal B-spline degree p (default: 5 for D-to-N, 3 for N-to-D).",
    )
    parser.add_argument(
        "--acquisition-mode",
        choices=("discrete_receivers", "exact_galerkin"),
        default="discrete_receivers",
        help="Boundary acquisition mode (default: discrete_receivers; exact_galerkin for verification)",
    )
    parser.add_argument(
        "--noise-level-rel",
        type=float,
        default=0.0,
        help="Relative trace noise level injected before inversion (0.0 = noise-free)",
    )
    parser.add_argument(
        "--right-unclamped",
        type=int,
        default=None,
        help="Number of right-endpoint temporal splines crossing t=T (default: (p+1)//2 for D-to-N, 0 for N-to-D).",
    )
    parser.add_argument(
        "--reg-norm",
        choices=("l2", "h1"),
        default=None,
        help="Tikhonov penalty norm: 'l2' or space-time Sobolev 'h1' (default: 'h1' for D-to-N, 'l2' for N-to-D).",
    )
    parser.add_argument("--noise-seed", type=int, default=0, help="PRNG seed for trace noise injection")
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.reg_norm is None:
        args.reg_norm = "h1" if args.bc_type == "dirichlet" else "l2"

    if 1 in args.tests:
        _plot_test1_h_convergence(out_dir)

    results = [
        _run_test_scenario(
            tid,
            out_dir,
            args.workers,
            not args.no_cache_traces,
            args.quick,
            acquisition_mode=args.acquisition_mode,
            noise_level_rel=args.noise_level_rel,
            noise_seed=args.noise_seed,
            bc_type=args.bc_type,
            spline_degree=args.spline_degree,
            right_unclamped=args.right_unclamped,
            reg_norm=args.reg_norm,
        )
        for tid in args.tests
    ]
    p_deg_top = (
        int(args.spline_degree)
        if args.spline_degree is not None
        else (5 if args.bc_type == "dirichlet" else 3)
    )
    r_unc_top = (
        int(args.right_unclamped)
        if args.right_unclamped is not None
        else ((p_deg_top + 1) // 2 if args.bc_type == "dirichlet" else 0)
    )
    deg_sfx_top = (f"_p{p_deg_top}" if p_deg_top != 3 else "") + ("_fine" if args.bc_type == "dirichlet" else "")
    extra_sfx_top = deg_sfx_top + (f"_u{r_unc_top}" if r_unc_top > 0 else "") + (
        "_h1" if args.reg_norm == "h1" else ""
    )
    _plot_overlap_diagnostics(
        results,
        out_dir,
        acquisition_mode=args.acquisition_mode,
        noise_level_rel=args.noise_level_rel,
        bc_type=args.bc_type,
        extra_sfx=extra_sfx_top,
    )


if __name__ == "__main__":
    main()
