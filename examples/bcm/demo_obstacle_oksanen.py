"""End-to-end Inverse Obstacle Problem BCM benchmark & diagnostic script (arXiv:1210.0689).

Runs Benchmarks 1-4 from ``plans/bcm/Inverse_Obstacle_Problem_Implementation_Spec.md``:
  1. Paper exact on [0, 1]^2 (c=1, T=1.0, bottom edge): slab calibration at noiseless,
     14 dB, and 7 dB SNR + disk & rotated-square hulls (N-to-D & D-to-N with extended R).
  2. Curved constant-speed unit disk: full boundary vs partial arc [-2pi/3, 2pi/3]
     (N-to-D & D-to-N).
  3. Heterogeneous two-lens unit disk: curved geodesic balls via FEniCSxEikonalOracle
     under both divergence (dV = dx) and non-divergence (dV = c^{-2} dx) forms.
  4. Multi-obstacle two disjoint disks on [0, 1]^2: single-sided vs full boundary
     corridor resolution and hull-vs-obstacle distinction.

Saves cached HDF5 traces and headless diagnostic PNG figures to ``outputs/``.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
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
from scipy.spatial import cKDTree

from bcm import (
    BSplineBasis,
    CalibratedVolumeEstimator,
    CircularArcCurve,
    DiskObstacle,
    FEniCSxEikonalOracle,
    GeometricBoundaryBasis,
    LineSegmentCurve,
    PolygonObstacle,
    TraceDataset,
    WaveSolverWorkerFactory,
    compute_exact_accessible_hull,
    create_perforated_disk_2d,
    create_perforated_rectangle_2d,
    evaluate_hull_metrics,
    inject_dataset_noise,
    make_disk_eval_grid,
    make_rectangle_eval_grid,
    make_two_lens_speed,
    probe_obstacle_radii,
    reconstruct_accessible_hull,
    record_response_tensor,
    snr_db_to_noise_level_rel,
)
from wave_solver import (
    BoundaryRefinementSpec,
    SolverConfig,
    TimeStepperConfig,
    create_adapted_disk_2d,
)


def _load_or_record(
    cache_path: Path | None,
    basis: BSplineBasis,
    grid: Any,
    factory: WaveSolverWorkerFactory,
    n_workers: int,
    metadata: dict[str, Any],
    *,
    use_cache: bool = True,
) -> TraceDataset:
    expected_n_xs = factory.geom_basis.n_xs if factory.geom_basis is not None else None
    if use_cache and cache_path is not None and cache_path.exists():
        ds = TraceDataset.load(cache_path)
        nxs_ok = (expected_n_xs is None) or (ds.n_xs == expected_n_xs)
        if (
            nxs_ok
            and ds.n_ts == basis.n_ts
            and ds.n_tr == grid.n_tr
            and ds.bc_type == factory.bc_type
            and ds.pde_form == factory.pde_form
            and ds.spline_degree == basis.degree
            and ds.right_unclamped == basis.right_unclamped
        ):
            print(f"  [cache] Loaded {cache_path.name}")
            return ds

    t0 = time.perf_counter()
    ds = record_response_tensor(
        basis,
        grid,
        worker_factory=factory,
        n_workers=n_workers,
        archive_path=cache_path if use_cache else None,
        metadata=metadata,
    )
    print(
        f"  [solve] Recorded {cache_path.name if cache_path else 'dataset'} "
        f"in {time.perf_counter() - t0:.1f}s (N_xs={ds.n_xs}, N_ts={basis.n_ts}, "
        f"bc={ds.bc_type}, pde={ds.pde_form})"
    )
    return ds


def _plot_hull_panel(
    ax: Any,
    eval_grid: Any,
    rec_hull: np.ndarray,
    exact_hull: np.ndarray,
    obstacles: tuple[Any, ...],
    title: str,
    *,
    probe_points: np.ndarray | None = None,
    domain_circle: tuple[float, float, float] | None = None,
) -> None:
    """Render reconstructed hull vs exact hull contour and true obstacle boundary."""
    dom = eval_grid.reshape_mask(eval_grid.domain_mask)
    rec_2d = eval_grid.reshape_mask(rec_hull)
    ex_2d = eval_grid.reshape_mask(exact_hull)

    img = np.full((*eval_grid.shape, 4), np.nan, dtype=np.float64)
    # RGBA color coding inside M:
    #   TN (obstacle-free): light gray
    #   TP (correct hull): steel blue
    #   FP (over-estimated hull): orange
    #   FN (missed hull): crimson
    tp = rec_2d & ex_2d & dom
    fp = rec_2d & (~ex_2d) & dom
    fn = (~rec_2d) & ex_2d & dom
    tn = (~rec_2d) & (~ex_2d) & dom
    img[tn] = (0.93, 0.94, 0.96, 1.0)
    img[tp] = (0.20, 0.45, 0.72, 0.90)
    img[fp] = (0.95, 0.62, 0.18, 0.85)
    img[fn] = (0.84, 0.22, 0.25, 0.85)
    img[~dom] = (1.0, 1.0, 1.0, 0.0)

    extent = (
        float(eval_grid.X.min()),
        float(eval_grid.X.max()),
        float(eval_grid.Y.min()),
        float(eval_grid.Y.max()),
    )
    ax.imshow(img, origin="lower", extent=extent, interpolation="nearest")
    ax.contour(eval_grid.X, eval_grid.Y, ex_2d.astype(float), levels=[0.5], colors="black", linewidths=1.3, linestyles="--")

    for obs in obstacles:
        bpts = obs.sample_boundary(256)
        bpts_closed = np.vstack([bpts, bpts[0:1]])
        ax.plot(bpts_closed[:, 0], bpts_closed[:, 1], color="lime", lw=1.8, label=None)

    if domain_circle is not None:
        cx, cy, r = domain_circle
        th = np.linspace(0.0, 2.0 * math.pi, 256)
        ax.plot(cx + r * np.cos(th), cy + r * np.sin(th), color="0.35", lw=1.0)

    if probe_points is not None:
        ax.scatter(probe_points[:, 0], probe_points[:, 1], s=14, c="navy", zorder=5)

    ax.set_aspect("equal")
    ax.set_title(title, fontsize=9.5)
    ax.set_xlabel("x")
    ax.set_ylabel("y")


def run_benchmark1(out_dir: Path, n_workers: int, use_cache: bool) -> None:
    print("\n=== Benchmark 1: Paper Exact ([0, 1]^2, c=1, T=1.0, bottom edge) ===")
    T = 1.0
    basis = BSplineBasis.from_dt_s(T=T, dt_s=0.025, degree=3, right_unclamped=2)
    grid = basis.recording_grid(substeps_per_spline=6)
    tc = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T, n_steps=grid.n_tr - 1)
    basis_d2n = BSplineBasis.from_dt_s(T=T, dt_s=0.025, degree=5, right_unclamped=3)
    grid_d2n = basis_d2n.recording_grid(substeps_per_spline=10)
    tc_d2n = TimeStepperConfig.suzuki4(dt=grid_d2n.dt_r, t_end=2.0 * T, n_steps=grid_d2n.n_tr - 1)
    sc = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    gamma_curve = LineSegmentCurve(start=(0.0, 0.0), end=(1.0, 0.0), outward_normal_vec=(0.0, -1.0))
    gb_n2d = GeometricBoundaryBasis(gamma_curve, n_panels=18, degree=1)

    obs_disk = DiskObstacle(center=(0.5, 0.5), radius=0.3)
    obs_sq = PolygonObstacle.rotated_square(center=(0.5, 0.5), side=0.424, angle=math.pi / 4.0)

    mesh_bg = partial(create_perforated_rectangle_2d, obstacles=(), h_scale=0.060, h_min=0.03, h_max=0.08, mesh_order=1)
    mesh_disk = partial(create_perforated_rectangle_2d, obstacles=(obs_disk,), h_scale=0.048, h_min=0.02, h_max=0.065, mesh_order=2)
    mesh_sq = partial(create_perforated_rectangle_2d, obstacles=(obs_sq,), h_scale=0.048, h_min=0.02, h_max=0.065, mesh_order=1)

    common_n2d = dict(
        time_config=tc,
        solver_config=sc,
        c=1.0,
        gamma_tags=1,
        acquisition_mode="discrete_receivers",
        geom_basis=gb_n2d,
        receiver_oversampling=4.0,
        receiver_quadrature="simpson",
        pde_form="divergence",
        bc_type="neumann",
    )
    ds_bg = _load_or_record(out_dir / "obs_b1_bg_n2d.h5", basis, grid, WaveSolverWorkerFactory(mesh_factory=mesh_bg, **common_n2d), n_workers, {"benchmark": "1_bg"}, use_cache=use_cache)
    ds_disk = _load_or_record(out_dir / "obs_b1_disk_n2d.h5", basis, grid, WaveSolverWorkerFactory(mesh_factory=mesh_disk, **common_n2d), n_workers, {"benchmark": "1a_disk"}, use_cache=use_cache)
    ds_sq = _load_or_record(out_dir / "obs_b1_sq_n2d.h5", basis, grid, WaveSolverWorkerFactory(mesh_factory=mesh_sq, **common_n2d), n_workers, {"benchmark": "1b_sq"}, use_cache=use_cache)

    common_d2n = dict(
        time_config=tc_d2n,
        solver_config=sc,
        c=1.0,
        gamma_tags=1,
        acquisition_mode="discrete_receivers",
        geom_basis=gb_n2d.with_zero_endpoints(),
        receiver_oversampling=4.0,
        receiver_quadrature="simpson",
        pde_form="divergence",
        bc_type="dirichlet",
        dirichlet_tags=(1, 2, 3, 4),
        receiver_aperture_tags=(1, 2, 3, 4),
        enforce_h01=True,
    )
    ds_bg_d2n = _load_or_record(out_dir / "obs_b1_bg_d2n_p5.h5", basis_d2n, grid_d2n, WaveSolverWorkerFactory(mesh_factory=mesh_bg, **common_d2n), n_workers, {"benchmark": "1_bg_d2n"}, use_cache=use_cache)
    ds_disk_d2n = _load_or_record(out_dir / "obs_b1_disk_d2n_p5.h5", basis_d2n, grid_d2n, WaveSolverWorkerFactory(mesh_factory=mesh_disk, **common_d2n), n_workers, {"benchmark": "1a_disk_d2n"}, use_cache=use_cache)

    # Slab calibration across noiseless / 14 dB / 7 dB
    r_slab = np.linspace(0.1, 0.5, 17)
    est_clean = CalibratedVolumeEstimator(ds_disk, ds_bg, support_mode="nodal")
    a_clean = max(1e-4, 2.0 * est_clean.spd_alpha_floor())
    slab_clean = est_clean.evaluate_slab_curve(r_slab, alpha=a_clean)

    ds_14, _ = inject_dataset_noise(ds_disk, snr_db_to_noise_level_rel(14.0), seed=14)
    est_14 = CalibratedVolumeEstimator(ds_14, ds_bg, support_mode="nodal")
    a_14 = max(1e-3, 2.5 * est_14.spd_alpha_floor())
    slab_14 = est_14.evaluate_slab_curve(r_slab, alpha=a_14)

    ds_7, _ = inject_dataset_noise(ds_disk, snr_db_to_noise_level_rel(7.0), seed=7)
    est_7 = CalibratedVolumeEstimator(ds_7, ds_bg, support_mode="nodal")
    a_7 = max(5e-3, 2.5 * est_7.spd_alpha_floor())
    slab_7 = est_7.evaluate_slab_curve(r_slab, alpha=a_7)

    # Probing & hulls
    ev = make_rectangle_eval_grid(nx=160, ny=160)
    probes = np.column_stack([np.linspace(0.05, 0.95, 19), np.zeros(19)])
    dense = np.column_stack([np.linspace(0.0, 1.0, 101), np.zeros(101)])
    r_probe = np.linspace(0.1, 0.5, 25)

    ex_disk, _ = compute_exact_accessible_hull(ev.points, ev.domain_mask, dense, T=T, obstacles=(obs_disk,))
    ex_sq, _ = compute_exact_accessible_hull(ev.points, ev.domain_mask, dense, T=T, obstacles=(obs_sq,))

    pr_clean = probe_obstacle_radii(est_clean, probes, r_probe, alpha=a_clean, eps=1.5e-3, rule="one_sided")
    rec_clean = reconstruct_accessible_hull(ev.points, ev.domain_mask, probes, pr_clean.estimated_radii)
    m_clean = evaluate_hull_metrics(rec_clean, ex_disk, ev.domain_mask, ev.cell_area)

    pr_14 = probe_obstacle_radii(est_14, probes, r_probe, alpha=a_14, eps=2.0e-3, rule="one_sided")
    rec_14 = reconstruct_accessible_hull(ev.points, ev.domain_mask, probes, pr_14.estimated_radii)
    m_14 = evaluate_hull_metrics(rec_14, ex_disk, ev.domain_mask, ev.cell_area)

    est_sq = CalibratedVolumeEstimator(ds_sq, ds_bg, support_mode="nodal")
    a_sq = max(1e-4, 2.0 * est_sq.spd_alpha_floor())
    pr_sq = probe_obstacle_radii(est_sq, probes, r_probe, alpha=a_sq, eps=1.5e-3, rule="one_sided")
    rec_sq = reconstruct_accessible_hull(ev.points, ev.domain_mask, probes, pr_sq.estimated_radii)
    m_sq = evaluate_hull_metrics(rec_sq, ex_sq, ev.domain_mask, ev.cell_area)

    est_d2n = CalibratedVolumeEstimator(ds_disk_d2n, ds_bg_d2n, support_mode="nodal", sobolev_beta_t=1e-3, sobolev_beta_x=1e-3)
    a_d2n = max(1e-3, 2.0 * est_d2n.spd_alpha_floor())
    pr_d2n = probe_obstacle_radii(est_d2n, probes, r_probe, alpha=a_d2n, eps=2.0e-3, rule="one_sided")
    rec_d2n = reconstruct_accessible_hull(ev.points, ev.domain_mask, probes, pr_d2n.estimated_radii)
    m_d2n = evaluate_hull_metrics(rec_d2n, ex_disk, ev.domain_mask, ev.cell_area)

    print(
        f"  Disk clean IoU={m_clean.iou:.3f} (Dice={m_clean.dice:.3f}) | "
        f"Disk 14dB IoU={m_14.iou:.3f} | Disk D2N IoU={m_d2n.iou:.3f} | "
        f"Rotated Square IoU={m_sq.iou:.3f}"
    )

    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), constrained_layout=True)
    # Top row: slab curves (raw 7dB + calibrated clean/14dB/7dB)
    ax0 = axes[0, 0]
    ax0.plot(r_slab, r_slab, "k--", label="Exact bg V(tau_r)=r")
    ax0.plot(r_slab, slab_7.v_background, "b-o", ms=3, label="V_bg (7 dB alpha)")
    ax0.plot(r_slab, slab_7.v_obstacle, "r-s", ms=3, label="V_obs (7 dB)")
    ax0.axvline(0.2, color="0.5", ls=":")
    ax0.set_title("7 dB Raw Volumes (Tikhonov Bias)")
    ax0.set_xlabel("r")
    ax0.set_ylabel("Volume")
    ax0.legend(fontsize=7.5)
    ax0.grid(True, alpha=0.3)

    for ax, slab, lbl in (
        (axes[0, 1], slab_clean, f"Calibrated ΔV (Noiseless, α={a_clean:.1e})"),
        (axes[0, 2], slab_14, f"Calibrated ΔV (14 dB SNR, α={a_14:.1e})"),
        (axes[0, 3], slab_7, f"Calibrated ΔV (7 dB SNR, α={a_7:.1e})"),
    ):
        ax.axhline(0.0, color="k", lw=0.8)
        ax.axvline(0.2, color="0.4", ls=":", label="Obstacle edge r=0.2")
        ax.plot(slab.radii, slab.delta_v, "b-o", ms=3.5)
        ax.set_title(lbl, fontsize=9)
        ax.set_xlabel("r")
        ax.set_ylabel("ΔV_α(τ_r)")
        ax.legend(fontsize=7.5)
        ax.grid(True, alpha=0.3)

    _plot_hull_panel(axes[1, 0], ev, rec_clean, ex_disk, (obs_disk,), f"Disk N-to-D Noiseless\nIoU={m_clean.iou:.3f}, Dice={m_clean.dice:.3f}", probe_points=probes)
    _plot_hull_panel(axes[1, 1], ev, rec_14, ex_disk, (obs_disk,), f"Disk N-to-D 14 dB SNR\nIoU={m_14.iou:.3f}, Dice={m_14.dice:.3f}", probe_points=probes)
    _plot_hull_panel(axes[1, 2], ev, rec_d2n, ex_disk, (obs_disk,), f"Disk D-to-N (Ext. R=∂M)\nIoU={m_d2n.iou:.3f}, Dice={m_d2n.dice:.3f}", probe_points=probes)
    _plot_hull_panel(axes[1, 3], ev, rec_sq, ex_sq, (obs_sq,), f"Rotated Square N-to-D\nIoU={m_sq.iou:.3f}, Dice={m_sq.dice:.3f}", probe_points=probes)

    fig.suptitle("Benchmark 1 (Oksanen arXiv:1210.0689): Slab Calibration & Accessible Hulls", fontsize=12)
    out_png = out_dir / "obstacle_oksanen_benchmark1.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"  Saved {out_png}")


def run_benchmark2(out_dir: Path, n_workers: int, use_cache: bool) -> None:
    print("\n=== Benchmark 2: Curved Disk (c=1, T=1.0, full vs partial arc, N-to-D & D-to-N) ===")
    T = 1.0
    basis_n2d = BSplineBasis.from_dt_s(T=T, dt_s=0.025, degree=3, right_unclamped=2)
    grid_n2d = basis_n2d.recording_grid(substeps_per_spline=6)
    tc_n2d = TimeStepperConfig.suzuki4(dt=grid_n2d.dt_r, t_end=2.0 * T, n_steps=grid_n2d.n_tr - 1)
    basis_d2n = BSplineBasis.from_dt_s(T=T, dt_s=0.025, degree=5, right_unclamped=3)
    grid_d2n = basis_d2n.recording_grid(substeps_per_spline=10)
    tc_d2n = TimeStepperConfig.suzuki4(dt=grid_d2n.dt_r, t_end=2.0 * T, n_steps=grid_d2n.n_tr - 1)
    sc = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    obs = DiskObstacle(center=(0.2, 0.25), radius=0.25)
    ev = make_disk_eval_grid(nx=160, ny=160)
    radii = np.linspace(0.15, 1.0, 35)

    # Full circle
    curve_full = CircularArcCurve(center=(0.0, 0.0), radius=1.0, closed=True)
    gb_full = GeometricBoundaryBasis(curve_full, n_panels=28, degree=1)
    bref_full = BoundaryRefinementSpec.from_panel_width(gb_full.dof_coords, h_panel=curve_full.length / 28.0, elements_per_panel=2.5)
    m_bg_full = partial(create_perforated_disk_2d, obstacles=(), h_scale=0.14, h_min=0.04, h_max=0.18, mesh_order=2, boundary_refinement=bref_full)
    m_o_full = partial(create_perforated_disk_2d, obstacles=(obs,), h_scale=0.11, h_min=0.03, h_max=0.15, mesh_order=2, boundary_refinement=bref_full)
    probes_full = gb_full.dof_coords[:, :2].copy()
    ex_full, _ = compute_exact_accessible_hull(ev.points, ev.domain_mask, probes_full, T=T, obstacles=(obs,))

    # Partial arc
    arc = (-2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0)
    curve_part = CircularArcCurve(center=(0.0, 0.0), radius=1.0, theta0=arc[0], theta1=arc[1], closed=False)
    gb_part = GeometricBoundaryBasis(curve_part, n_panels=24, degree=1)
    bref_part = BoundaryRefinementSpec.from_panel_width(gb_part.dof_coords, h_panel=curve_part.length / 24.0, elements_per_panel=2.5)
    m_bg_part = partial(create_perforated_disk_2d, obstacles=(), arc_angles=arc, h_scale=0.14, h_min=0.04, h_max=0.18, mesh_order=2, boundary_refinement=bref_part)
    m_o_part = partial(create_perforated_disk_2d, obstacles=(obs,), arc_angles=arc, h_scale=0.11, h_min=0.03, h_max=0.15, mesh_order=2, boundary_refinement=bref_part)
    probes_part_all = gb_part.dof_coords[:, :2].copy()
    probes_part_int = gb_part.dof_coords[1:-1, :2].copy()
    ex_part, _ = compute_exact_accessible_hull(ev.points, ev.domain_mask, probes_part_all, T=T, obstacles=(obs,))
    ex_part_h01, _ = compute_exact_accessible_hull(ev.points, ev.domain_mask, probes_part_int, T=T, obstacles=(obs,))

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.5), constrained_layout=True)
    for row, (ap_name, m_bg, m_o, gb_base, d_tags, r_tags) in enumerate(
        (
            ("full", m_bg_full, m_o_full, gb_full, (1,), (1,)),
            ("part", m_bg_part, m_o_part, gb_part, (1, 2), (1, 2)),
        )
    ):
        for col, bc_type in enumerate(("neumann", "dirichlet")):
            basis_bc = basis_d2n if bc_type == "dirichlet" else basis_n2d
            grid_bc = grid_d2n if bc_type == "dirichlet" else grid_n2d
            tc_bc = tc_d2n if bc_type == "dirichlet" else tc_n2d
            deg_sfx = "_p5" if bc_type == "dirichlet" else ""
            gb_use = gb_base.with_zero_endpoints() if (ap_name == "part" and bc_type == "dirichlet") else gb_base
            kw = dict(
                time_config=tc_bc,
                solver_config=sc,
                c=1.0,
                gamma_tags=1,
                acquisition_mode="discrete_receivers",
                geom_basis=gb_use,
                receiver_oversampling=4.0,
                receiver_quadrature="simpson",
                pde_form="divergence",
                bc_type=bc_type,
                dirichlet_tags=d_tags if bc_type == "dirichlet" else None,
                receiver_aperture_tags=r_tags if bc_type == "dirichlet" else None,
                enforce_h01=True,
            )
            ds_bg = _load_or_record(out_dir / f"obs_b2_{ap_name}_bg_{bc_type}{deg_sfx}.h5", basis_bc, grid_bc, WaveSolverWorkerFactory(mesh_factory=m_bg, **kw), n_workers, {"benchmark": f"2_{ap_name}"}, use_cache=use_cache)
            ds_o = _load_or_record(out_dir / f"obs_b2_{ap_name}_obs_{bc_type}{deg_sfx}.h5", basis_bc, grid_bc, WaveSolverWorkerFactory(mesh_factory=m_o, **kw), n_workers, {"benchmark": f"2_{ap_name}"}, use_cache=use_cache)
            est = CalibratedVolumeEstimator(
                ds_o,
                ds_bg,
                support_mode="nodal",
                sobolev_beta_t=1e-3 if bc_type == "dirichlet" else 0.0,
                sobolev_beta_x=1e-3 if bc_type == "dirichlet" else 0.0,
            )
            alpha = max(1e-3 if bc_type == "dirichlet" else 2e-4, 2.0 * est.spd_alpha_floor())
            if ap_name == "full":
                probes_u, ex_u = probes_full, ex_full
                eps = 2.5e-3 if bc_type == "dirichlet" else 5e-4
            else:
                probes_u = probes_part_int if bc_type == "dirichlet" else probes_part_all
                ex_u = ex_part_h01 if bc_type == "dirichlet" else ex_part
                eps = 3.0e-3 if bc_type == "dirichlet" else 2.5e-3
            pr = probe_obstacle_radii(est, probes_u, radii, alpha=alpha, eps=eps, rule="one_sided")
            rec = reconstruct_accessible_hull(ev.points, ev.domain_mask, probes_u, pr.estimated_radii)
            m = evaluate_hull_metrics(rec, ex_u, ev.domain_mask, ev.cell_area)
            print(f"  Benchmark 2 ({ap_name}, {bc_type}): IoU={m.iou:.3f}, Dice={m.dice:.3f}, FP={m.fp_area:.4f}, FN={m.fn_area:.4f}")
            lbl_ap = "Full ∂M" if ap_name == "full" else "Partial Arc [-2π/3, 2π/3]"
            _plot_hull_panel(
                axes[row, col],
                ev,
                rec,
                ex_u,
                (obs,),
                f"{lbl_ap} — {bc_type.upper()}\nIoU={m.iou:.3f}, Dice={m.dice:.3f}",
                probe_points=probes_u,
                domain_circle=(0.0, 0.0, 1.0),
            )

    fig.suptitle("Benchmark 2: Curved Constant-Speed Unit Disk (N-to-D vs D-to-N)", fontsize=12)
    out_png = out_dir / "obstacle_oksanen_benchmark2.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"  Saved {out_png}")


def run_benchmark3(out_dir: Path, n_workers: int, use_cache: bool) -> None:
    print("\n=== Benchmark 3: Heterogeneous Two-Lens Disk (divergence vs non-divergence) ===")
    c_fn = make_two_lens_speed()
    T = 0.9
    basis_n2d = BSplineBasis.from_dt_s(T=T, dt_s=0.025, degree=3, right_unclamped=2)
    grid_n2d = basis_n2d.recording_grid(substeps_per_spline=6)
    tc_n2d = TimeStepperConfig.suzuki4(dt=grid_n2d.dt_r, t_end=2.0 * T, n_steps=grid_n2d.n_tr - 1)
    basis_d2n = BSplineBasis.from_dt_s(T=T, dt_s=0.025, degree=5, right_unclamped=3)
    grid_d2n = basis_d2n.recording_grid(substeps_per_spline=10)
    tc_d2n = TimeStepperConfig.suzuki4(dt=grid_d2n.dt_r, t_end=2.0 * T, n_steps=grid_d2n.n_tr - 1)
    sc = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    obs = DiskObstacle(center=(-0.25, 0.1), radius=0.2)
    curve = CircularArcCurve(center=(0.0, 0.0), radius=1.0, closed=True)
    gb = GeometricBoundaryBasis(curve, n_panels=28, degree=1)
    bref = BoundaryRefinementSpec.from_panel_width(gb.dof_coords, h_panel=curve.length / 28.0, elements_per_panel=2.5)
    m_bg = partial(create_perforated_disk_2d, obstacles=(), c_func=c_fn, h_scale=0.14, h_min=0.04, h_max=0.20, mesh_order=2, boundary_refinement=bref)
    m_o = partial(create_perforated_disk_2d, obstacles=(obs,), c_func=c_fn, h_scale=0.11, h_min=0.03, h_max=0.16, mesh_order=2, boundary_refinement=bref)

    probes = gb.dof_coords[:, :2].copy()
    radii = np.linspace(0.15, 0.9, 31)
    ev = make_disk_eval_grid(nx=140, ny=140)

    eik_bundle = create_adapted_disk_2d(center=(0.0, 0.0), radius=1.0, c_func=c_fn, h_scale=0.09, h_min=0.04, h_max=0.14, mesh_order=2, comm=MPI.COMM_SELF)
    with FEniCSxEikonalOracle(
        eik_bundle.mesh,
        c=c_fn,
        facet_tags=eik_bundle.facet_tags,
        gamma_tags=1,
        eikonal_degree=2,
        betas_point=(2.0, 0.5, 0.12, 0.04),
    ) as oracle:
        ex_hull, ex_r = compute_exact_accessible_hull(ev.points, ev.domain_mask, probes, T=T, obstacles=(obs,), distance_provider=oracle)

        recs: dict[tuple[str, str], Any] = {}
        vols: dict[str, np.ndarray] = {}
        for pde_form in ("divergence", "non_divergence"):
            for bc_type in ("neumann", "dirichlet"):
                basis_bc = basis_d2n if bc_type == "dirichlet" else basis_n2d
                grid_bc = grid_d2n if bc_type == "dirichlet" else grid_n2d
                tc_bc = tc_d2n if bc_type == "dirichlet" else tc_n2d
                deg_sfx = "_p5" if bc_type == "dirichlet" else ""
                kw = dict(
                    time_config=tc_bc,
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
                ds_bg = _load_or_record(out_dir / f"obs_b3_bg_{pde_form}_{bc_type}{deg_sfx}.h5", basis_bc, grid_bc, WaveSolverWorkerFactory(mesh_factory=m_bg, **kw), n_workers, {"benchmark": "3"}, use_cache=use_cache)
                ds_o = _load_or_record(out_dir / f"obs_b3_obs_{pde_form}_{bc_type}{deg_sfx}.h5", basis_bc, grid_bc, WaveSolverWorkerFactory(mesh_factory=m_o, **kw), n_workers, {"benchmark": "3"}, use_cache=use_cache)
                est = CalibratedVolumeEstimator(
                    ds_o,
                    ds_bg,
                    support_mode="nodal",
                    sobolev_beta_t=1e-3 if bc_type == "dirichlet" else 0.0,
                    sobolev_beta_x=1e-3 if bc_type == "dirichlet" else 0.0,
                )
                alpha = max(1e-3 if bc_type == "dirichlet" else 2e-4, 2.0 * est.spd_alpha_floor())
                vol_scale = 0.5 if pde_form == "non_divergence" else 1.0
                eps = vol_scale * (2.0e-3 if bc_type == "dirichlet" else 5e-4)
                pr = probe_obstacle_radii(est, probes, radii, alpha=alpha, eps=eps, distance_provider=oracle, rule="one_sided")
                rec = reconstruct_accessible_hull(ev.points, ev.domain_mask, probes, pr.estimated_radii, distance_provider=oracle)
                m = evaluate_hull_metrics(rec, ex_hull, ev.domain_mask, ev.cell_area)
                print(f"  Benchmark 3 ({pde_form}, {bc_type}): IoU={m.iou:.3f}, Dice={m.dice:.3f}")
                recs[(pde_form, bc_type)] = (rec, m, pr)
                if bc_type == "neumann":
                    vols[pde_form] = pr.v_background[0]

        # Plot speed + geodesic contours + volume measure comparison + 2x2 hulls
        fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)

        # Panel (0,0): wave speed & sample curved geodesic balls
        dom = ev.reshape_mask(ev.domain_mask)
        pts_3xN = np.vstack([ev.points.T, np.zeros((1, ev.points.shape[0]))])
        c_vals = c_fn(pts_3xN).reshape(ev.shape)
        c_masked = np.where(dom, c_vals, np.nan)
        im = axes[0, 0].imshow(c_masked, origin="lower", extent=(-1, 1, -1, 1), cmap="viridis")
        fig.colorbar(im, ax=axes[0, 0], fraction=0.046, label="c(x)")
        d_sample = np.full(ev.points.shape[0], np.nan)
        d_sample[ev.domain_mask] = oracle.distance_from_point(probes[0], ev.points[ev.domain_mask])
        axes[0, 0].contour(ev.X, ev.Y, d_sample.reshape(ev.shape), levels=[0.3, 0.6, 0.9], colors="white", linewidths=1.0)
        bpts = obs.sample_boundary(256)
        axes[0, 0].plot(np.append(bpts[:, 0], bpts[0, 0]), np.append(bpts[:, 1], bpts[0, 1]), "r-", lw=2.0)
        axes[0, 0].set_title("Two-Lens Speed c(x) & Curved Geodesic Balls")
        axes[0, 0].set_aspect("equal")

        # Panel (0,1): Raw background volumes dx vs c^{-2} dx
        axes[0, 1].plot(radii, vols["divergence"], "b-o", ms=3, label="divergence (dV = dx)")
        axes[0, 1].plot(radii, vols["non_divergence"], "r-s", ms=3, label="non_divergence (dV = c⁻² dx)")
        axes[0, 1].set_title("Raw Background Volume at y=(1,0)")
        axes[0, 1].set_xlabel("Geodesic radius r")
        axes[0, 1].set_ylabel("Volume V_α(τ_r^y)")
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # Panel (0,2): Recovered radii across PDE forms
        ang_p = np.arctan2(probes[:, 1], probes[:, 0])
        order = np.argsort(ang_p)
        axes[0, 2].plot(ang_p[order], ex_r[order], "k--", lw=1.5, label="Exact R_T(y)")
        axes[0, 2].plot(ang_p[order], recs[("divergence", "neumann")][2].estimated_radii[order], "b-o", ms=3, label="div N-to-D")
        axes[0, 2].plot(ang_p[order], recs[("non_divergence", "neumann")][2].estimated_radii[order], "r-s", ms=3, label="non-div N-to-D")
        axes[0, 2].set_title("Recovered Geodesic Radii R̃_T(y)")
        axes[0, 2].set_xlabel("Boundary angle θ (rad)")
        axes[0, 2].set_ylabel("Radius")
        axes[0, 2].legend(fontsize=8)
        axes[0, 2].grid(True, alpha=0.3)

        # Bottom row: reconstructed hulls
        for col, (pde_f, bc_t, lbl) in enumerate(
            (
                ("divergence", "neumann", "Divergence N-to-D"),
                ("non_divergence", "neumann", "Non-Divergence N-to-D"),
                ("non_divergence", "dirichlet", "Non-Divergence D-to-N"),
            )
        ):
            rec, m, _ = recs[(pde_f, bc_t)]
            _plot_hull_panel(
                axes[1, col],
                ev,
                rec,
                ex_hull,
                (obs,),
                f"{lbl}\nIoU={m.iou:.3f}, Dice={m.dice:.3f}",
                probe_points=probes,
                domain_circle=(0.0, 0.0, 1.0),
            )

        fig.suptitle("Benchmark 3: Heterogeneous Two-Lens Disk (FEniCSx Eikonal Geodesic Probing)", fontsize=12)
        out_png = out_dir / "obstacle_oksanen_benchmark3.png"
        fig.savefig(out_png, dpi=150)
        plt.close(fig)
        print(f"  Saved {out_png}")


def run_benchmark4(out_dir: Path, n_workers: int, use_cache: bool) -> None:
    print("\n=== Benchmark 4: Multi-Obstacle Two Disjoint Disks ([0, 1]^2, single-sided vs full ∂M) ===")
    T = 1.0
    basis = BSplineBasis.from_dt_s(T=T, dt_s=0.02, degree=2, right_unclamped=1)
    grid = basis.recording_grid(substeps_per_spline=6)
    tc = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T, n_steps=grid.n_tr - 1)
    sc = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    obs_pair = (DiskObstacle((0.3, 0.55), 0.15), DiskObstacle((0.7, 0.55), 0.15))
    ev = make_rectangle_eval_grid(nx=160, ny=160)
    radii = np.linspace(0.1, 0.55, 46)

    # Single-sided bottom edge
    mesh_bg = partial(create_perforated_rectangle_2d, obstacles=(), h_scale=0.060, h_min=0.03, h_max=0.08, mesh_order=1)
    mesh_obs = partial(create_perforated_rectangle_2d, obstacles=obs_pair, h_scale=0.048, h_min=0.02, h_max=0.065, mesh_order=2)
    gb_bot = GeometricBoundaryBasis(LineSegmentCurve((0.0, 0.0), (1.0, 0.0), outward_normal_vec=(0.0, -1.0)), n_panels=20, degree=1)
    kw_bot = dict(
        time_config=tc, solver_config=sc, c=1.0, gamma_tags=1, acquisition_mode="discrete_receivers",
        geom_basis=gb_bot, receiver_oversampling=4.0, receiver_quadrature="simpson", pde_form="divergence", bc_type="neumann"
    )
    ds_bg_bot = _load_or_record(out_dir / "obs_b4_bg_bot.h5", basis, grid, WaveSolverWorkerFactory(mesh_factory=mesh_bg, **kw_bot), n_workers, {"benchmark": "4_bot"}, use_cache=use_cache)
    ds_obs_bot = _load_or_record(out_dir / "obs_b4_obs_bot.h5", basis, grid, WaveSolverWorkerFactory(mesh_factory=mesh_obs, **kw_bot), n_workers, {"benchmark": "4_bot"}, use_cache=use_cache)

    probes_bot = np.column_stack([np.linspace(0.05, 0.95, 19), np.zeros(19)])
    dense_bot = np.column_stack([np.linspace(0.0, 1.0, 101), np.zeros(101)])
    ex_bot, _ = compute_exact_accessible_hull(ev.points, ev.domain_mask, dense_bot, T=T, obstacles=obs_pair)
    est_bot = CalibratedVolumeEstimator(ds_obs_bot, ds_bg_bot, support_mode="nodal")
    pr_bot = probe_obstacle_radii(est_bot, probes_bot, radii, alpha=max(1e-4, 2.0 * est_bot.spd_alpha_floor()), eps=5e-4, rule="one_sided")
    rec_bot = reconstruct_accessible_hull(ev.points, ev.domain_mask, probes_bot, pr_bot.estimated_radii)
    m_bot = evaluate_hull_metrics(rec_bot, ex_bot, ev.domain_mask, ev.cell_area)

    # Full boundary
    mesh_bg_f = partial(create_perforated_rectangle_2d, obstacles=(), h_scale=0.065, h_min=0.03, h_max=0.08, mesh_order=2)
    mesh_obs_f = partial(create_perforated_rectangle_2d, obstacles=obs_pair, h_scale=0.065, h_min=0.03, h_max=0.08, mesh_order=2)
    kw_full = dict(time_config=tc, solver_config=sc, c=1.0, gamma_tags=(1, 2, 3, 4), acquisition_mode="exact_galerkin", control_degree=1, pde_form="divergence", bc_type="neumann")
    fac_bg_f = WaveSolverWorkerFactory(mesh_factory=mesh_bg_f, **kw_full)
    fac_obs_f = WaveSolverWorkerFactory(mesh_factory=mesh_obs_f, **kw_full)
    ds_bg_f = _load_or_record(out_dir / "obs_b4_bg_full.h5", basis, grid, fac_bg_f, n_workers, {"benchmark": "4_full"}, use_cache=use_cache)
    ds_obs_f = _load_or_record(out_dir / "obs_b4_obs_full.h5", basis, grid, fac_obs_f, n_workers, {"benchmark": "4_full"}, use_cache=use_cache)
    ad_tmp, cs_bg_f = fac_bg_f()
    ad_tmp.close()

    dists_m, perm = cKDTree(ds_obs_f.dof_coords[:, :2]).query(ds_bg_f.dof_coords[:, :2], k=1)
    assert float(np.max(dists_m)) < 1e-12
    ds_obs_f = replace(
        ds_obs_f,
        D=ds_obs_f.D[perm, :, :][:, perm, :].copy(),
        G_x=ds_obs_f.G_x[perm, :][:, perm].tocsc(),
        b_x=ds_obs_f.b_x[perm].copy(),
        dof_coords=ds_obs_f.dof_coords[perm].copy(),
    )

    probes_f = cs_bg_f.dof_coords[:, :2].copy()
    s_d = np.linspace(0.0, 1.0, 61)
    dense_f = np.vstack([
        np.column_stack([s_d, np.zeros_like(s_d)]),
        np.column_stack([np.ones_like(s_d), s_d]),
        np.column_stack([s_d, np.ones_like(s_d)]),
        np.column_stack([np.zeros_like(s_d), s_d]),
    ])
    ex_f, _ = compute_exact_accessible_hull(ev.points, ev.domain_mask, dense_f, T=T, obstacles=obs_pair)
    est_f = CalibratedVolumeEstimator(ds_obs_f, ds_bg_f, control_space=cs_bg_f, support_mode="nodal")
    pr_f = probe_obstacle_radii(est_f, probes_f, radii, alpha=max(1e-5, 2.0 * est_f.spd_alpha_floor()), eps=1e-4, rule="one_sided")
    rec_f = reconstruct_accessible_hull(ev.points, ev.domain_mask, probes_f, pr_f.estimated_radii)
    m_f = evaluate_hull_metrics(rec_f, ex_f, ev.domain_mask, ev.cell_area)

    print(
        f"  Single-sided IoU={m_bot.iou:.3f} (area={m_bot.reconstructed_hull_area:.3f}) | "
        f"Full ∂M IoU={m_f.iou:.3f} (area={m_f.reconstructed_hull_area:.3f}, exact hull={m_f.exact_hull_area:.3f})"
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    _plot_hull_panel(axes[0], ev, rec_bot, ex_bot, obs_pair, f"Single-Sided Γ=(0,1)×{{0}}\nIoU={m_bot.iou:.3f}, Dice={m_bot.dice:.3f}", probe_points=probes_bot)
    _plot_hull_panel(axes[1], ev, rec_f, ex_f, obs_pair, f"Full Boundary ∂M\nIoU={m_f.iou:.3f}, Dice={m_f.dice:.3f}", probe_points=probes_f)
    fig.suptitle("Benchmark 4: Two Disjoint Disks — Corridor Resolution & Hull vs. Obstacle", fontsize=12)
    out_png = out_dir / "obstacle_oksanen_benchmark4.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"  Saved {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inverse Obstacle Problem BCM Benchmarks (arXiv:1210.0689)")
    parser.add_argument("--benchmarks", type=str, default="1,2,3,4", help="Comma-separated benchmark IDs (1..4)")
    parser.add_argument("--n-workers", type=int, default=min(4, max(1, os.cpu_count() or 1)))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--no-cache", action="store_true", help="Re-record traces instead of loading cached HDF5")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    selected = {s.strip() for s in args.benchmarks.split(",") if s.strip()}
    use_cache = not args.no_cache

    if "1" in selected:
        run_benchmark1(args.out_dir, args.n_workers, use_cache)
    if "2" in selected:
        run_benchmark2(args.out_dir, args.n_workers, use_cache)
    if "3" in selected:
        run_benchmark3(args.out_dir, args.n_workers, use_cache)
    if "4" in selected:
        run_benchmark4(args.out_dir, args.n_workers, use_cache)


if __name__ == "__main__":
    main()
