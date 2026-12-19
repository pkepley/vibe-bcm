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
    CubicBSplineBasis,
    FEniCSxEikonalOracle,
    TraceDataset,
    VolumeCache,
    WaveSolverWorkerFactory,
    assemble_connecting_matrix,
    build_spacetime_gram,
    build_volume_rhs,
    compute_boundary_distance_curve,
    compute_intersection_volume,
    compute_overlap_curve,
    create_adapted_disk_with_arc_2d,
    create_adapted_rectangle_with_active_top_2d,
    make_test3_speed,
    record_response_tensor,
)
from wave_solver import SolverConfig, TimeStepperConfig


def _load_or_record(
    cache_path: Path | None,
    basis: CubicBSplineBasis,
    grid: Any,
    factory: WaveSolverWorkerFactory,
    n_workers: int,
    metadata: dict[str, Any],
) -> tuple[TraceDataset, Any]:
    adapter, cs = factory()
    adapter.close()
    if cache_path is not None and cache_path.exists():
        ds = TraceDataset.load(cache_path)
        if ds.n_xs == cs.n_xs and ds.n_ts == basis.n_ts and ds.n_tr == grid.n_tr:
            print(f"  Loaded cached traces from {cache_path}")
            return ds, cs
    t0 = time.perf_counter()
    ds = record_response_tensor(
        basis,
        grid,
        worker_factory=factory,
        n_workers=n_workers,
        archive_path=cache_path,
        metadata=metadata,
    )
    print(f"  Recorded traces in {time.perf_counter() - t0:.1f}s (N_xs={cs.n_xs}, N_ts={basis.n_ts})")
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
) -> dict[str, Any]:
    alphas = (1e-5, 1e-4, 1e-3)
    if test_id == 1:
        name = "Test 1: Flat Constant"
        T, dt_s = 1.0, 0.0125
        s, h = 0.30, 0.045
        mesh_fac = partial(
            create_adapted_rectangle_with_active_top_2d,
            x_bounds=(-3.0, 3.0),
            y_bounds=(-1.5, 0.0),
            gamma_x=(-1.5, 1.5),
            h_scale=0.14,
            h_gamma=0.032,
            transition_width=0.22,
            mesh_order=1,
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
        T, dt_s = 0.9, 0.015
        s, h = 0.30, 0.045
        mesh_fac = partial(
            create_adapted_disk_with_arc_2d,
            radius=1.0,
            arc_angles=(-2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0),
            h_scale=0.10,
            h_gamma=0.025,
            transition_width=0.20,
            mesh_order=2,
            include_midpoint_vertex=True,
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
        T, dt_s = 0.75, 0.0125
        s, h = 0.25, 0.04
        speed = make_test3_speed()
        mesh_fac = partial(
            create_adapted_disk_with_arc_2d,
            radius=1.0,
            arc_angles=(-2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0),
            c_func=speed,
            h_scale=0.10,
            h_gamma=0.025,
            transition_width=0.20,
            mesh_order=2,
            include_midpoint_vertex=True,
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
    print(f"{name} (T={T}, dt_s={dt_s:.4f}, s={s}, h={h})")
    print("=" * 72)

    try:
        basis = CubicBSplineBasis.from_dt_s(T, dt_s)
        grid = basis.recording_grid(substeps_per_spline=2)
        factory = WaveSolverWorkerFactory(
            mesh_factory=mesh_fac,
            time_config=TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T, n_steps=grid.n_tr - 1),
            solver_config=SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0),
            c=c_spec,
            gamma_tags=1,
            control_degree=1,
        )
        cache_path = (out_dir / f"bdf_test{test_id}_traces.h5") if use_cache else None
        ds, cs = _load_or_record(
            cache_path, basis, grid, factory, n_workers, metadata={"test_id": test_id, "name": name}
        )
        conn = assemble_connecting_matrix(ds.D, basis, grid, quadrature="simpson")
        G = build_spacetime_gram(basis.gram_matrix(), cs.G_x)
        b = build_volume_rhs(basis, cs.b_x)
        est = BCVolumeEstimator(conn.K_tilde, G, b, basis, cs, solver="direct", support_mode="centered")

        # True reference BDF & horizon filter
        r_all = oracle.true_bdf(y, nu, s, z_all, c_and_grad, cut_locus_tol=5e-3)
        keep = r_all < (T - 2.0 * dt_s)
        coords_keep = coords_1d[keep]
        z_keep = z_all[keep]
        r_true = r_all[keep]

        # Check 2 exact-volume BDF ceiling
        res_ex = compute_boundary_distance_curve(
            volume_fn=lambda tau, _a: oracle.exact_domain_volume(tau),
            y=y,
            s=s,
            h=h,
            z_pts=z_keep,
            T=T,
            dt_s=dt_s,
            alpha=0.0,
            oracle=oracle,
            xtol=1e-3,
        )

        # Check 4 diagnostic overlaps
        overlaps_bc = []
        overlaps_ex = []
        vc_bc, vc_ex = VolumeCache(), VolumeCache()
        for z_d in diag_offsets:
            overlaps_bc.append(
                compute_overlap_curve(
                    est.compute_domain_volume, y, s, h, z_d, T, dt_s, 1e-4, oracle=oracle, n_samples=15, cache=vc_bc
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

        # Check 5 BDF curves across alpha in {1e-5, 1e-4, 1e-3}
        bc_curves: dict[float, np.ndarray] = {}
        for alpha in alphas:
            res_bc = compute_boundary_distance_curve(
                est.compute_domain_volume,
                y,
                s,
                h,
                z_keep,
                T,
                dt_s,
                alpha,
                oracle=oracle,
                xtol=2e-3,
            )
            bc_curves[alpha] = res_bc.d_hat

        d_1e4 = bc_curves[1e-4]
        rmse_bc = float(np.sqrt(np.mean((d_1e4 - res_ex.d_hat) ** 2)))
        max_bc = float(np.max(np.abs(d_1e4 - res_ex.d_hat)))
        rmse_tot = float(np.sqrt(np.mean((d_1e4 - r_true) ** 2)))
        print(
            f"  [Check 5] alpha=1e-4: RMSE(bc, dh_exact)={rmse_bc:.4f}, "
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
                1e-4,
                boundary_distance_provider=_arc_provider,
                pts_gamma_for_provider=cs.dof_coords[:, :2],
                xtol=2e-3,
            )
            arc_curve = arc_res.d_hat
            valid = ~arc_res.out_of_horizon
            rmse_arc = float(np.sqrt(np.mean((arc_curve[valid] - r_true[valid]) ** 2)))
            print(f"  [Check 5 Regression] Arc-length RMSE={rmse_arc:.4f} vs chord RMSE={rmse_tot:.4f}")

        # Plot BDF curve & errors for this test
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
        axes[0].plot(coords_keep, r_true, "k-", lw=2.2, label="True $r_{x(y,s)}(z)$")
        axes[0].plot(coords_keep, res_ex.d_hat, "k--", lw=1.6, label="$d_h^{\\mathrm{exact}}$")
        styles = {1e-5: ("tab:blue", "o-"), 1e-4: ("tab:red", "s-"), 1e-3: ("tab:green", "^-")}
        for alpha in alphas:
            col, sty = styles[alpha]
            axes[0].plot(coords_keep, bc_curves[alpha], sty, color=col, ms=4, lw=1.3, label=f"BC $\\alpha={alpha:.0e}$")
        if arc_curve is not None:
            axes[0].plot(coords_keep, arc_curve, "x:", color="tab:purple", lw=1.5, label="Arc-length (regression)")
        axes[0].set_xlabel(xlabel)
        axes[0].set_ylabel("Boundary distance")
        axes[0].set_title(f"{name}: BDF Curve ($s={s}, h={h}$)")
        axes[0].legend(fontsize=8)
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(coords_keep, d_1e4 - res_ex.d_hat, "s-", color="tab:red", ms=4, label=f"Pure BC err (RMSE={rmse_bc:.4f})")
        axes[1].plot(coords_keep, d_1e4 - r_true, "o--", color="tab:blue", ms=4, label=f"Total err (RMSE={rmse_tot:.4f})")
        axes[1].axhline(0.0, color="k", lw=0.8, alpha=0.5)
        axes[1].set_xlabel(xlabel)
        axes[1].set_ylabel("Error")
        axes[1].set_title(f"{name}: Reconstruction Errors ($\\alpha=10^{{-4}}$)")
        axes[1].legend(fontsize=8)
        axes[1].grid(True, alpha=0.3)

        fig.tight_layout()
        fig_path = out_dir / f"bdf_curves_test{test_id}.png"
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


def _plot_overlap_diagnostics(results: list[dict[str, Any]], out_dir: Path) -> None:
    n_rows = len(results)
    if n_rows == 0:
        return
    fig, axes = plt.subplots(n_rows, 3, figsize=(13, 3.4 * n_rows), squeeze=False)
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
    fig.tight_layout()
    out_path = out_dir / "bdf_overlap_diagnostics.png"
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
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if 1 in args.tests:
        _plot_test1_h_convergence(out_dir)

    results = [
        _run_test_scenario(tid, out_dir, args.workers, not args.no_cache_traces, args.quick)
        for tid in args.tests
    ]
    _plot_overlap_diagnostics(results, out_dir)


if __name__ == "__main__":
    main()
