"""Disk annular-collar exact redatuming demo: multi-bounce transmission across an invisible core.

Demonstrates both Step 1 (Moving Receivers, L) and Step 2 (Moving Sources, L_cal) of exact
redatuming (arXiv:1612.02383) on the unit disk M = B(0, 1) with full boundary access
Gamma = dB(0, 1), a long control horizon T (up to T = 10.0 at Tier-3 resolution, covering ~5
transits across the diameter 2R = 2.0 for Step 1 and ~2.5 transits over [0, T/2] for Step 2),
and an annular collar M(Gamma, r):

  - Boundary traces D on [0, 2T] are acquired with decoupled discrete receivers on the full disk M
    (optionally cached to HDF5 for instant re-rendering or alpha sweeps).
  - The local collar propagator lives on an independent curved annular mesh Omega_loc with the
    inner core physically cut out (c == 1.0 only on the collar; never queried inside the core).
  - Supports `--speed constant`, `--speed core-lens`, and `--speed two-lenses` (hidden fast + slow
    Gaussian lenses placed strictly inside the invisible inner disk, with |c - 1| < 1e-6 on the collar).
  - Uses memory-lean `assemble_collar_connecting_blocks` and
    `assemble_subhorizon_collar_connecting_blocks`, plus pre-sliced `build_moving_receivers_operator`
    and `precompute_source_L_correlations`, so long horizons (T = 10, N_total ~ 38,000) run fast
    in ~1 GB RAM instead of > 11 GB.

Saves:
  - Step 1 (`--step 1` or `--step both`):
      outputs/redatuming_disk_collar_<speed>[_<tier>]_snapshots.png
      outputs/redatuming_disk_collar_<speed>[_<tier>].gif
  - Step 2 (`--step 2` or `--step both`):
      outputs/redatuming_disk_collar_step2_<speed>[_<tier>]_snapshots.png
      outputs/redatuming_disk_collar_step2_<speed>[_<tier>].gif
"""

from __future__ import annotations

import argparse
from functools import partial
import io
import math
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpi4py import MPI
import numpy as np
from PIL import Image
import scipy.sparse as sp

from bcm.boundary_basis import CircularArcCurve, DiscreteReceiverArray, GeometricBoundaryBasis
from bcm.connecting import (
    assemble_collar_connecting_blocks,
    assemble_subhorizon_collar_connecting_blocks,
)
from bcm.control import build_spacetime_gram, compute_support_mask
from bcm.forward import (
    TraceDataset,
    WaveSolverForwardAdapter,
    WaveSolverWorkerFactory,
    record_response_tensor,
    solve_interior_source,
)
from bcm.geometries import GaussianLensSpeed
from bcm.redatuming import (
    LocalCollarPropagator,
    build_annular_collar_grid,
    build_moving_receivers_operator,
    build_point_eval_matrix,
    create_local_annulus_collar_mesh,
    factor_collar_system,
    move_receiver_snapshot,
    move_source_snapshot,
    precompute_source_L_correlations,
    synthesize_boundary_trace,
)
from bcm.spatial import assemble_geometric_source_matrix
from bcm.temporal import BSplineBasis
from bcm.validation import check_generalized_spectrum
from wave_solver.config import SolverConfig, TimeStepperConfig
from wave_solver.meshing import create_adapted_disk_2d
from wave_solver.solver import WaveSolver
from wave_solver.sources import WaveProblem


HIDDEN_TWO_LENS_SPEED = GaussianLensSpeed(
    c0=1.0,
    lenses=(
        (-0.12, +0.18, 0.09, +0.75),   # hidden fast lens (c_max ~ 1.75) inside rho < 0.56
        (+0.16, -0.16, 0.085, -0.50),  # hidden slow lens (c_min ~ 0.50) inside rho < 0.56
    ),
)

TIER_PRESETS: dict[str, dict[str, object]] = {
    "baseline": {
        "T": 6.0,
        "dt_s": 0.04,
        "r_collar": 0.40,
        "n_panels": 32,
        "control_degree": 1,
        "rec_per_panel": 4,
        "h_scale_full": 0.14,
        "h_min_full": 0.03,
        "h_max_full": 0.20,
        "h_scale_loc": 0.16,
        "fem_substeps_per_rec": 2,
        "alpha": 1e-5,
        "n_workers": 8,
        "frame_stride": 2,
    },
    "tier3": {
        "T": 10.0,
        "dt_s": 0.025,
        "r_collar": 0.28,
        "n_panels": 48,
        "control_degree": 2,
        "rec_per_panel": 6,
        "h_scale_full": 0.065,
        "h_min_full": 0.025,
        "h_max_full": 0.09,
        "h_scale_loc": 0.08,
        "fem_substeps_per_rec": 1,
        "alpha": 2e-6,
        "n_workers": 24,
        "frame_stride": 4,
    },
}


def _disk_speed(mode: str):
    if mode == "constant":
        return 1.0
    if mode == "core-lens":
        return GaussianLensSpeed(c0=1.0, lenses=((0.0, 0.08, 0.10, +0.65),))
    if mode == "two-lenses":
        return HIDDEN_TWO_LENS_SPEED
    raise ValueError(f"Unsupported speed mode {mode!r}; expected 'constant', 'core-lens', or 'two-lenses'.")


def _overlay_hidden_lenses(ax: plt.Axes, c_true: object) -> None:
    """Draw subtle dashed 1.6*sigma contour circles of any hidden Gaussian lenses on the truth panel."""
    if not isinstance(c_true, GaussianLensSpeed):
        return
    th = np.linspace(0.0, 2.0 * math.pi, 120)
    for cx, cy, sigma, amp in c_true.lenses:
        rad = 1.6 * float(sigma)
        color = "#d95f02" if amp > 0.0 else "#1f78b4"
        ax.plot(cx + rad * np.cos(th), cy + rad * np.sin(th), linestyle=":", color=color, lw=1.3, alpha=0.9)


def _overlay_source_marker(ax: plt.Axes, source_xy: tuple[float, float] | None) -> None:
    if source_xy is None:
        return
    ax.plot(
        source_xy[0],
        source_xy[1],
        marker="*",
        color="#ffdd00",
        markeredgecolor="k",
        markeredgewidth=0.8,
        markersize=8.5,
        zorder=5,
    )


def _render_disk_outputs(
    *,
    u_ref_full: np.ndarray,
    u_ref_collar: np.ndarray,
    u_rec_collar: np.ndarray,
    rel_errs: np.ndarray,
    corrs: np.ndarray,
    dt_s: float,
    T_plot: float,
    snap_times: list[float],
    XX_fw: np.ndarray,
    YY_fw: np.ndarray,
    XX_w: np.ndarray,
    YY_w: np.ndarray,
    n_rho_full: int,
    n_rho: int,
    n_theta: int,
    r_in_vis: float,
    c_true: object,
    speed_mode: str,
    title_str: str,
    summary_header: str,
    snap_path: Path,
    gif_path: Path,
    frame_stride: int,
    source_xy: tuple[float, float] | None = None,
) -> None:
    def _wrap_grid(u_flat: np.ndarray, nr: int) -> np.ndarray:
        U2 = u_flat.reshape(nr, n_theta)
        return np.hstack([U2, U2[:, :1]])

    th_circ = np.linspace(0.0, 2.0 * math.pi, 240)
    n_frames = u_ref_collar.shape[0] - 1

    # ---- Snapshot Figure ----
    valid_snaps = [t for t in snap_times if t <= T_plot + 1e-9]
    fig, axes = plt.subplots(3, len(valid_snaps), figsize=(3.0 * len(valid_snaps), 8.5), constrained_layout=True)

    print(f"\n=== {summary_header} ===")
    for col_i, t_ev in enumerate(valid_snaps):
        l_idx = round(t_ev / dt_s)
        u_f = u_ref_full[l_idx]
        u_r = u_ref_collar[l_idx]
        u_k = u_rec_collar[l_idx]
        vmax = max(float(np.percentile(np.abs(u_r), 99.5)), 1e-4)
        print(f"  t={t_ev:5.2f}: collar rel_L2_err={rel_errs[l_idx]:.4f}, corr={corrs[l_idx]:.4f}")

        ax0 = axes[0, col_i]
        ax0.pcolormesh(XX_fw, YY_fw, _wrap_grid(u_f, n_rho_full), shading="gouraud", vmin=-vmax, vmax=vmax, cmap="RdBu_r")
        _overlay_hidden_lenses(ax0, c_true)
        _overlay_source_marker(ax0, source_xy)
        ax0.plot(r_in_vis * np.cos(th_circ), r_in_vis * np.sin(th_circ), "k--", lw=1.0)
        ax0.plot(np.cos(th_circ), np.sin(th_circ), "k-", lw=1.0)
        ax0.set_aspect("equal")
        ax0.axis("off")
        ax0.set_title(f"Full Truth t={t_ev:.2f}")

        ax1 = axes[1, col_i]
        ax1.fill(r_in_vis * np.cos(th_circ), r_in_vis * np.sin(th_circ), color="#dddddd", zorder=1)
        ax1.pcolormesh(XX_w, YY_w, _wrap_grid(u_k, n_rho), shading="gouraud", vmin=-vmax, vmax=vmax, cmap="RdBu_r", zorder=2)
        _overlay_source_marker(ax1, source_xy)
        ax1.plot(r_in_vis * np.cos(th_circ), r_in_vis * np.sin(th_circ), "k--", lw=1.0, zorder=3)
        ax1.plot(np.cos(th_circ), np.sin(th_circ), "k-", lw=1.0, zorder=3)
        ax1.set_aspect("equal")
        ax1.axis("off")
        ax1.set_title(f"Redatumed (err={rel_errs[l_idx]:.2f})")

        ax2 = axes[2, col_i]
        ax2.fill(r_in_vis * np.cos(th_circ), r_in_vis * np.sin(th_circ), color="#dddddd", zorder=1)
        ax2.pcolormesh(XX_w, YY_w, _wrap_grid(u_k - u_r, n_rho), shading="gouraud", vmin=-vmax, vmax=vmax, cmap="RdBu_r", zorder=2)
        ax2.plot(r_in_vis * np.cos(th_circ), r_in_vis * np.sin(th_circ), "k--", lw=1.0, zorder=3)
        ax2.plot(np.cos(th_circ), np.sin(th_circ), "k-", lw=1.0, zorder=3)
        ax2.set_aspect("equal")
        ax2.axis("off")
        ax2.set_title(f"Diff (corr={corrs[l_idx]:.3f})")

    mask_late = np.arange(n_frames + 1) * dt_s >= 0.5
    if np.any(mask_late):
        print(
            f"  Overall t in [0.5, {T_plot:.1f}]: median rel_L2_err={np.median(rel_errs[mask_late]):.4f}, "
            f"median corr={np.median(corrs[mask_late]):.4f}, min corr={np.min(corrs[mask_late]):.4f}"
        )

    fig.suptitle(title_str, fontsize=12)
    fig.savefig(snap_path, dpi=150)
    plt.close(fig)

    # ---- Animated GIF (Full Disk Truth | Redatumed Collar | Error) ----
    gif_frames: list[Image.Image] = []
    start_idx = min(n_frames, round(0.4 / dt_s))
    vmax_global = float(np.percentile(np.abs(u_ref_collar[start_idx:]), 99.0))
    vmax_global = max(vmax_global, 1e-4)

    core_label = "Invisible Core\n(hidden fast &\nslow lenses)" if speed_mode == "two-lenses" else "Invisible\nCore"
    fig_g, (ax_t, ax_r, ax_e) = plt.subplots(1, 3, figsize=(11.8, 4.1), constrained_layout=True)
    for l_idx in range(0, n_frames + 1, max(1, frame_stride)):
        t_cur = l_idx * dt_s
        for ax in (ax_t, ax_r, ax_e):
            ax.clear()
            ax.set_aspect("equal")
            ax.axis("off")

        ax_t.pcolormesh(XX_fw, YY_fw, _wrap_grid(u_ref_full[l_idx], n_rho_full), shading="gouraud", vmin=-vmax_global, vmax=vmax_global, cmap="RdBu_r")
        _overlay_hidden_lenses(ax_t, c_true)
        _overlay_source_marker(ax_t, source_xy)
        ax_t.plot(r_in_vis * np.cos(th_circ), r_in_vis * np.sin(th_circ), "k--", lw=1.1)
        ax_t.plot(np.cos(th_circ), np.sin(th_circ), "k-", lw=1.1)
        ax_t.set_title(f"Full Disk Ground Truth\nt = {t_cur:.2f}")

        ax_r.fill(r_in_vis * np.cos(th_circ), r_in_vis * np.sin(th_circ), color="#d8d8d8", zorder=1)
        ax_r.text(0.0, 0.0, core_label, ha="center", va="center", fontsize=8.5, color="#444444", zorder=4)
        ax_r.pcolormesh(XX_w, YY_w, _wrap_grid(u_rec_collar[l_idx], n_rho), shading="gouraud", vmin=-vmax_global, vmax=vmax_global, cmap="RdBu_r", zorder=2)
        _overlay_source_marker(ax_r, source_xy)
        ax_r.plot(r_in_vis * np.cos(th_circ), r_in_vis * np.sin(th_circ), "k--", lw=1.1, zorder=3)
        ax_r.plot(np.cos(th_circ), np.sin(th_circ), "k-", lw=1.1, zorder=3)
        ax_r.set_title(f"Redatumed Annular Collar\ncorr = {corrs[l_idx]:.3f}")

        ax_e.fill(r_in_vis * np.cos(th_circ), r_in_vis * np.sin(th_circ), color="#d8d8d8", zorder=1)
        ax_e.pcolormesh(
            XX_w, YY_w, _wrap_grid(u_rec_collar[l_idx] - u_ref_collar[l_idx], n_rho),
            shading="gouraud", vmin=-vmax_global, vmax=vmax_global, cmap="RdBu_r", zorder=2,
        )
        ax_e.plot(r_in_vis * np.cos(th_circ), r_in_vis * np.sin(th_circ), "k--", lw=1.1, zorder=3)
        ax_e.plot(np.cos(th_circ), np.sin(th_circ), "k-", lw=1.1, zorder=3)
        ax_e.set_title(f"Collar Error\nrel L2 = {rel_errs[l_idx]:.3f}")

        buf = io.BytesIO()
        fig_g.savefig(buf, format="png", dpi=110)
        buf.seek(0)
        gif_frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))

    plt.close(fig_g)
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=100,
        loop=0,
    )


def run_disk_demo(
    *,
    tier: str = "baseline",
    speed_mode: str = "constant",
    step: str = "both",
    pde_form: str = "divergence",
    T: float | None = None,
    dt_s: float | None = None,
    r_collar: float | None = None,
    n_panels: int | None = None,
    control_degree: int | None = None,
    rec_per_panel: int | None = None,
    h_scale_full: float | None = None,
    h_scale_loc: float | None = None,
    alpha: float | None = None,
    alpha_step2: float | None = None,
    n_workers: int | None = None,
    frame_stride: int | None = None,
    h5_cache: Path | None = None,
    out_dir: Path = Path("outputs"),
) -> None:
    if step not in ("1", "2", "both"):
        raise ValueError(f"Unsupported step {step!r}; expected '1', '2', or 'both'.")
    run_step1 = step in ("1", "both")
    run_step2 = step in ("2", "both")

    preset = TIER_PRESETS[tier]
    T_v = float(preset["T"] if T is None else T)
    dt_s_v = float(preset["dt_s"] if dt_s is None else dt_s)
    r_v = float(preset["r_collar"] if r_collar is None else r_collar)
    n_pan_v = int(preset["n_panels"] if n_panels is None else n_panels)
    deg_v = int(preset["control_degree"] if control_degree is None else control_degree)
    rpp_v = int(preset["rec_per_panel"] if rec_per_panel is None else rec_per_panel)
    hs_full = float(preset["h_scale_full"] if h_scale_full is None else h_scale_full)
    h_min_full = float(preset["h_min_full"])
    h_max_full = float(preset["h_max_full"])
    hs_loc = float(preset["h_scale_loc"] if h_scale_loc is None else h_scale_loc)
    fem_sub = int(preset["fem_substeps_per_rec"])
    alpha_v = float(preset["alpha"] if alpha is None else alpha)
    nw_v = int(preset["n_workers"] if n_workers is None else n_workers)
    f_stride = int(preset["frame_stride"] if frame_stride is None else frame_stride)

    out_dir.mkdir(parents=True, exist_ok=True)
    t_wall0 = time.perf_counter()
    c_true = _disk_speed(speed_mode)
    c_collar = 1.0  # Collar solver only ever knows c == 1.0!

    N_T = round(T_v / dt_s_v)
    substeps_per_spline = 4
    basis_T = BSplineBasis.from_dt_s(T=T_v, dt_s=dt_s_v, degree=3, right_unclamped=0)
    grid_T = basis_T.recording_grid(substeps_per_spline=substeps_per_spline)
    dt_fem_full = grid_T.dt_r / float(fem_sub)
    steps_per_dt_s = substeps_per_spline * fem_sub

    curve = CircularArcCurve(center=(0.0, 0.0), radius=1.0, closed=True)
    geom_basis = GeometricBoundaryBasis(curve, n_panels=n_pan_v, degree=deg_v)
    n_xs = geom_basis.n_xs
    receivers = DiscreteReceiverArray.uniform(
        curve, n_receivers=rpp_v * geom_basis.n_panels, quadrature="gauss_panel"
    )

    n_rho, n_theta = 16, 160
    rho_min = 1.0 - r_v + 0.015
    rho_max = 0.992
    collar = build_annular_collar_grid(
        radius_outer=1.0,
        r=r_v,
        n_rho=n_rho,
        n_theta=n_theta,
        c=c_collar,
        pde_form=pde_form,  # type: ignore[arg-type]
        rho_min=rho_min,
        rho_max=rho_max,
        distance_fn=lambda pts: np.maximum(0.0, 1.0 - np.hypot(pts[:, 0], pts[:, 1])),
    )

    # Check lens containment on collar boundary
    r_loc_in = max(0.25, 1.0 - r_v - 0.16)
    if isinstance(c_true, GaussianLensSpeed):
        th_chk = np.linspace(0.0, 2.0 * math.pi, 360)
        pts_c = np.vstack([(1.0 - r_v) * np.cos(th_chk), (1.0 - r_v) * np.sin(th_chk), np.zeros_like(th_chk)])
        leak = float(np.max(np.abs(c_true(pts_c) - 1.0)))
    else:
        leak = 0.0

    print(
        f"[disk-redatuming] step={step}, tier={tier}, speed={speed_mode}, pde_form={pde_form}, "
        f"T={T_v:.1f} (2T={2*T_v:.1f}), dt_s={dt_s_v}, r={r_v:.2f} (core rho<{1-r_v:.2f}, max|c-1|_collar={leak:.1e})"
    )
    print(
        f"  basis: n_panels={n_pan_v}, deg={deg_v}, n_xs={n_xs}, n_ts={basis_T.n_ts}, "
        f"N_total={basis_T.n_ts * n_xs}, n_rec={receivers.n_receivers}, N_p={collar.n_points} ({n_rho}x{n_theta})"
    )

    tc_full = TimeStepperConfig.suzuki4(
        dt=dt_fem_full, t_end=2.0 * T_v, n_steps=(grid_T.n_tr - 1) * fem_sub
    )
    sc_full = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)
    factory = WaveSolverWorkerFactory(
        mesh_factory=partial(
            create_adapted_disk_2d,
            radius=1.0,
            c_func=c_true,
            h_scale=hs_full,
            h_min=h_min_full,
            h_max=h_max_full,
            mesh_order=2,
        ),
        time_config=tc_full,
        solver_config=sc_full,
        c=c_true,
        gamma_tags=1,
        acquisition_mode="discrete_receivers",
        geom_basis=geom_basis,
        receivers=receivers,
        pde_form=pde_form,
    )

    if h5_cache is not None and h5_cache.exists():
        print(f"  Loading cached traces from {h5_cache} ...")
        dataset = TraceDataset.load(h5_cache)
    else:
        dataset = record_response_tensor(
            basis_T, grid_T, worker_factory=factory, n_workers=nw_v, archive_path=h5_cache
        )
        print(f"  Recorded [0, 2T]=[0, {2*T_v:.1f}] traces in {dataset.metadata['record_wall_time']:.1f}s (n_workers={nw_v})")

    # Memory-lean active collar connecting blocks K_act (N_act x N_act) & K_act_full (N_act x N_total)
    t_k0 = time.perf_counter()
    active_idx_T = compute_support_mask(basis_T, geom_basis, r_v)
    active_t = np.unique(active_idx_T // n_xs)
    K_act, K_act_full, active_flat = assemble_collar_connecting_blocks(
        dataset.D, basis_T, grid_T, active_t, quadrature="simpson"
    )
    assert np.array_equal(active_flat, active_idx_T)
    G_T = build_spacetime_gram(basis_T.gram_matrix(), geom_basis.G_x)
    G_act = G_T[active_idx_T, :][:, active_idx_T].tocsc()
    gs = check_generalized_spectrum(K_act, G_act)
    alpha_eff = max(alpha_v, 1.5 * gs.spd_alpha_floor)
    fac_T = factor_collar_system(K_act, G_T, active_idx_T, alpha_eff, n_full=basis_T.n_ts * n_xs)
    print(
        f"  Collar connecting blocks assembled in {time.perf_counter() - t_k0:.2f}s: "
        f"K_act={K_act.shape}, K_act_full={K_act_full.shape} ({K_act_full.nbytes / 1e6:.1f} MB), "
        f"lmin={gs.lambda_min:.2e}, alpha={alpha_eff:.2e}"
    )

    # Independent truncated annular local mesh (inner core rho < r_loc_in physically excised!)
    bundle_loc = create_local_annulus_collar_mesh(
        radius_outer=1.0,
        r=r_v,
        c_func=c_collar,
        h_scale=hs_loc,
        radius_inner=r_loc_in,
        mesh_order=2,
        comm=MPI.COMM_SELF,
    )
    dt_fem_loc = dt_s_v / 3.0
    prob_loc = WaveProblem(mesh=bundle_loc.mesh, c=c_collar, pde_form=pde_form)  # type: ignore[arg-type]
    tc_loc = TimeStepperConfig.suzuki4(dt=dt_fem_loc, t_end=r_v + dt_s_v)
    sc_loc = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    t_loc0 = time.perf_counter()
    with WaveSolver(prob_loc, tc_loc, sc_loc) as s_loc:
        s_loc.assemble()
        ad_loc = WaveSolverForwardAdapter(s_loc)
        C_loc = assemble_geometric_source_matrix(
            bundle_loc.mesh, s_loc.V, geom_basis, facet_tags=bundle_loc.facet_tags, gamma_tags=1
        )
        E_loc = build_point_eval_matrix(bundle_loc.mesh, s_loc.V, collar.points)
        local_prop = LocalCollarPropagator.precompute(ad_loc, C_loc, E_loc, basis_T, r=r_v)
    print(f"  Local annular propagator precomputed in {time.perf_counter() - t_loc0:.2f}s (r_loc_in={r_loc_in:.2f})")

    # Polar meshgrids wrapped periodically for seamless pcolormesh rendering
    n_rho_full = 40
    rhos_full = np.linspace(0.0, 0.995, n_rho_full)
    thetas_full = np.arange(n_theta, dtype=np.float64) * (2.0 * math.pi / float(n_theta))
    RR_f, TT_f = np.meshgrid(rhos_full, thetas_full, indexing="ij")
    pts_full_vis = np.column_stack([(RR_f * np.cos(TT_f)).ravel(), (RR_f * np.sin(TT_f)).ravel()])

    rhos = np.linspace(rho_min, rho_max, n_rho)
    thetas_wrap = np.linspace(0.0, 2.0 * math.pi, n_theta + 1)
    RR_w, TT_w = np.meshgrid(rhos, thetas_wrap, indexing="ij")
    XX_w = RR_w * np.cos(TT_w)
    YY_w = RR_w * np.sin(TT_w)

    RR_fw, TT_fw = np.meshgrid(rhos_full, thetas_wrap, indexing="ij")
    XX_fw = RR_fw * np.cos(TT_fw)
    YY_fw = RR_fw * np.sin(TT_fw)

    r_in_vis = 1.0 - r_v
    tag = f"{speed_mode}_{tier}" if tier != "baseline" else speed_mode

    # Build full-domain ground truth solver once for all requested steps
    saved_paths: list[Path] = []
    ad_full, acq_full = factory()
    try:
        s_full = ad_full.solver
        mesh_full = s_full.problem.mesh
        E_full_collar = build_point_eval_matrix(mesh_full, s_full.V, collar.points)
        E_full_vis = build_point_eval_matrix(mesh_full, s_full.V, pts_full_vis)

        # ---- Step 1: Moving Receivers (L) on [0, T] ----
        if run_step1:
            j0 = 0
            f_coeffs = np.zeros((basis_T.n_ts, n_xs), dtype=np.float64)
            f_coeffs[0, j0] = 1.0

            u_ref_collar = np.zeros((N_T + 1, collar.n_points), dtype=np.float64)
            u_ref_full = np.zeros((N_T + 1, pts_full_vis.shape[0]), dtype=np.float64)
            g_j0 = acq_full.C_src.getrow(j0).toarray().ravel()
            nz_idx = np.flatnonzero(g_j0)
            nz_vals = g_j0[nz_idx]
            t_cut = basis_T.support_end_psi0

            def _rhs_basis(t_val: float, out_vec: object) -> bool:
                if t_val <= 0.0 or t_val >= t_cut:
                    return False
                sc_v = float(basis_T.eval_psi0(t_val))
                if sc_v == 0.0:
                    return False
                with out_vec.localForm() as loc:  # type: ignore[attr-defined]
                    loc.set(0.0)
                    loc.array[nz_idx] = sc_v * nz_vals
                return True

            def _rec_full(rec_idx: int, _t_val: float, u_owned: np.ndarray) -> None:
                u_ref_collar[rec_idx, :] = E_full_collar @ u_owned
                u_ref_full[rec_idx, :] = E_full_vis @ u_owned

            s_full.solve_with_rhs_callable(
                _rhs_basis,
                n_steps=N_T * steps_per_dt_s,
                record_every=steps_per_dt_s,
                on_record=_rec_full,
                zero_initial_conditions=True,
            )

            t_rec0 = time.perf_counter()
            u_rec_collar = np.zeros((N_T + 1, collar.n_points), dtype=np.float64)
            rel_errs = np.zeros(N_T + 1, dtype=np.float64)
            corrs = np.zeros(N_T + 1, dtype=np.float64)
            for l_idx in range(1, N_T + 1):
                if l_idx <= local_prop.n_r:
                    u_rec = local_prop.U_loc[j0, l_idx, :]
                else:
                    u_rec, _ = move_receiver_snapshot(
                        f_coeffs, l_idx, K_act_full, G_T, active_idx_T, local_prop, alpha_eff,
                        basis_T=basis_T, factor=fac_T,
                    )
                u_rec_collar[l_idx, :] = u_rec
                n_ref = collar.norm(u_ref_collar[l_idx])
                n_rec = collar.norm(u_rec)
                if n_ref > 1e-12:
                    rel_errs[l_idx] = collar.norm(u_rec - u_ref_collar[l_idx]) / n_ref
                    corrs[l_idx] = collar.inner_product(u_rec, u_ref_collar[l_idx]) / (n_ref * n_rec + 1e-30)
            print(f"  [Step 1] Reconstructed {N_T} snapshots in {time.perf_counter() - t_rec0:.2f}s")

            snap_times_1 = [0.25, 1.85, 3.60, 5.50, 7.60, 9.50] if T_v >= 9.5 else [0.32, 1.00, 1.96, 2.96, 3.92, 5.60]
            snap_path_1 = out_dir / f"redatuming_disk_collar_{tag}_snapshots.png"
            gif_path_1 = out_dir / f"redatuming_disk_collar_{tag}.gif"
            _render_disk_outputs(
                u_ref_full=u_ref_full,
                u_ref_collar=u_ref_collar,
                u_rec_collar=u_rec_collar,
                rel_errs=rel_errs,
                corrs=corrs,
                dt_s=dt_s_v,
                T_plot=T_v,
                snap_times=snap_times_1,
                XX_fw=XX_fw,
                YY_fw=YY_fw,
                XX_w=XX_w,
                YY_w=YY_w,
                n_rho_full=n_rho_full,
                n_rho=n_rho,
                n_theta=n_theta,
                r_in_vis=r_in_vis,
                c_true=c_true,
                speed_mode=speed_mode,
                title_str=(
                    f"Disk Annular-Collar Redatuming Step 1 ({tag}, T={T_v:.1f}, dt_s={dt_s_v}, "
                    f"n_xs={n_xs}, r={r_v:.2f}, invisible core rho<{r_in_vis:.2f})"
                ),
                summary_header=f"Disk Annular-Collar Step 1 Moving Receivers ({tag})",
                snap_path=snap_path_1,
                gif_path=gif_path_1,
                frame_stride=f_stride,
            )
            saved_paths.extend([snap_path_1, gif_path_1])

        # ---- Step 2: Moving Sources (L_cal) on [0, T/2] ----
        if run_step2:
            t_s2_0 = time.perf_counter()
            L_tensor = build_moving_receivers_operator(
                K_act_full,
                G_T,
                active_idx_T,
                local_prop,
                alpha_eff,
                basis_T=basis_T,
                factor=fac_T,
                use_exact_local_for_early_times=True,
            )
            print(
                f"  [Step 2] Built memory-lean L_tensor {L_tensor.shape} "
                f"({L_tensor.nbytes / 1e6:.1f} MB) in {time.perf_counter() - t_s2_0:.2f}s"
            )

            t_kh0 = time.perf_counter()
            T_half = 0.5 * T_v
            K_act_half, _, active_idx_half, basis_half, _ = assemble_subhorizon_collar_connecting_blocks(
                dataset, T_sub=T_half, r=r_v, right_unclamped=0, quadrature="simpson"
            )
            N_half = basis_half.n_intervals
            G_half = build_spacetime_gram(basis_half.gram_matrix(), geom_basis.G_x)
            G_act_half = G_half[active_idx_half, :][:, active_idx_half].tocsc()
            gs_half = check_generalized_spectrum(K_act_half, G_act_half)
            alpha2_base = alpha_v if alpha_step2 is None else float(alpha_step2)
            alpha2_eff = max(alpha2_base, 1.5 * gs_half.spd_alpha_floor)
            fac_half = factor_collar_system(
                K_act_half, G_half, active_idx_half, alpha2_eff, n_full=basis_half.n_ts * n_xs
            )
            print(
                f"  [Step 2] Sub-horizon T/2={T_half:.1f} blocks assembled in {time.perf_counter() - t_kh0:.2f}s: "
                f"K_act_half={K_act_half.shape}, lmin={gs_half.lambda_min:.2e}, alpha2={alpha2_eff:.2e}"
            )

            # Compact interior Gaussian source strictly inside the annular collar M(Gamma, r)
            rho_src = 0.5 * (rho_min + rho_max)
            x_c, y_c = rho_src, 0.0
            sigma_x = 0.20 * (rho_max - rho_min)
            t_c, sigma_t = 0.25, 0.10
            t_src_cut = t_c + 4.5 * sigma_t

            def _g_t(t_val: float) -> float:
                if t_val <= 0.0 or t_val >= t_src_cut:
                    return 0.0
                return math.exp(-((t_val - t_c) / sigma_t) ** 2)

            def _s_x(x: np.ndarray) -> np.ndarray:
                return np.exp(-((x[0] - x_c) ** 2 + (x[1] - y_c) ** 2) / (sigma_x ** 2))

            t_grid_T = np.arange(N_T + 1, dtype=np.float64) * dt_s_v
            t_grid_half = t_grid_T[: N_half + 1]
            E_both = sp.vstack([E_full_collar, E_full_vis], format="csr")
            oracle_res = solve_interior_source(
                ad_full,
                t_grid_half,
                g_t=_g_t,
                s_x=_s_x,
                C=acq_full.C_rec,
                E_collar=E_both,
                support_end=t_src_cut,
                return_final_u=False,
            )
            assert oracle_res.W_gamma is not None and oracle_res.W_collar is not None
            w_ref_collar = np.ascontiguousarray(oracle_res.W_collar[: collar.n_points, :].T, dtype=np.float64)
            w_ref_full = np.ascontiguousarray(oracle_res.W_collar[collar.n_points :, :].T, dtype=np.float64)

            # Sample F on (t_grid_T, collar.points) and synthesize boundary trace via Eq. (40)
            s_col = np.exp(-((collar.points[:, 0] - x_c) ** 2 + (collar.points[:, 1] - y_c) ** 2) / (sigma_x ** 2))
            F_vals = np.array([_g_t(float(t)) for t in t_grid_T], dtype=np.float64)[:, None] * s_col[None, :]

            t_syn0 = time.perf_counter()
            W_spatial_F, _ = synthesize_boundary_trace(F_vals, L_tensor, collar, geom_basis.G_x, basis_T)
            W_gamma_syn = geom_basis.G_x @ W_spatial_F.T
            syn_sl = W_gamma_syn[:, : N_half + 1]
            ref_sl = oracle_res.W_gamma[:, : N_half + 1]
            tr_err = float(np.linalg.norm(syn_sl - ref_sl) / np.linalg.norm(ref_sl))
            tr_corr = float(np.sum(syn_sl * ref_sl)) / (
                float(np.linalg.norm(syn_sl)) * float(np.linalg.norm(ref_sl)) + 1e-30
            )
            print(
                f"  [Step 2] Eq. (40) boundary trace synthesized in {time.perf_counter() - t_syn0:.2f}s: "
                f"rel_err={tr_err:.4f}, corr={tr_corr:.4f} on [0, {T_half:.1f}]"
            )

            # Precompute spatial inner products <L, F*dV> once and reconstruct all snapshots l = 1..N_half
            t_rec2 = time.perf_counter()
            G_LF = precompute_source_L_correlations(F_vals, L_tensor, collar, n_time=N_half)
            w_rec_collar = np.zeros((N_half + 1, collar.n_points), dtype=np.float64)
            rel_errs_2 = np.zeros(N_half + 1, dtype=np.float64)
            corrs_2 = np.zeros(N_half + 1, dtype=np.float64)
            for l_idx in range(1, N_half + 1):
                w_rec, _ = move_source_snapshot(
                    F_vals,
                    l_idx,
                    L_tensor,
                    collar,
                    K_act_half,
                    G_half,
                    geom_basis.G_x,
                    active_idx_half,
                    local_prop,
                    alpha2_eff,
                    basis_T=basis_T,
                    basis_half=basis_half,
                    factor_half=fac_half,
                    W_spatial_F=W_spatial_F,
                    G_LF=G_LF,
                )
                w_rec_collar[l_idx, :] = w_rec
                n_ref = collar.norm(w_ref_collar[l_idx])
                n_rec = collar.norm(w_rec)
                if n_ref > 1e-12:
                    rel_errs_2[l_idx] = collar.norm(w_rec - w_ref_collar[l_idx]) / n_ref
                    corrs_2[l_idx] = collar.inner_product(w_rec, w_ref_collar[l_idx]) / (n_ref * n_rec + 1e-30)
            print(
                f"  [Step 2] Reconstructed {N_half} interior-source snapshots "
                f"(src=({x_c:.2f}, {y_c:.2f}), sigma_x={sigma_x:.3f}) in {time.perf_counter() - t_rec2:.2f}s"
            )

            snap_times_2 = (
                [0.30, 0.90, 1.80, 2.75, 3.80, 4.75]
                if T_half >= 4.5
                else [0.32, 0.72, 1.24, 1.84, 2.40, 2.88]
            )
            snap_path_2 = out_dir / f"redatuming_disk_collar_step2_{tag}_snapshots.png"
            gif_path_2 = out_dir / f"redatuming_disk_collar_step2_{tag}.gif"
            step2_stride = max(1, f_stride // 2) if T_half < 4.5 else max(1, f_stride // 2)
            _render_disk_outputs(
                u_ref_full=w_ref_full,
                u_ref_collar=w_ref_collar,
                u_rec_collar=w_rec_collar,
                rel_errs=rel_errs_2,
                corrs=corrs_2,
                dt_s=dt_s_v,
                T_plot=T_half,
                snap_times=snap_times_2,
                XX_fw=XX_fw,
                YY_fw=YY_fw,
                XX_w=XX_w,
                YY_w=YY_w,
                n_rho_full=n_rho_full,
                n_rho=n_rho,
                n_theta=n_theta,
                r_in_vis=r_in_vis,
                c_true=c_true,
                speed_mode=speed_mode,
                title_str=(
                    f"Disk Annular-Collar Redatuming Step 2: Moving Sources ({tag}, T/2={T_half:.1f}, "
                    f"dt_s={dt_s_v}, n_xs={n_xs}, r={r_v:.2f}, invisible core rho<{r_in_vis:.2f})"
                ),
                summary_header=f"Disk Annular-Collar Step 2 Moving Sources ({tag})",
                snap_path=snap_path_2,
                gif_path=gif_path_2,
                frame_stride=step2_stride,
                source_xy=(x_c, y_c),
            )
            saved_paths.extend([snap_path_2, gif_path_2])
    finally:
        ad_full.close()

    paths_str = "\n  ".join(str(p) for p in saved_paths)
    print(f"\nSaved disk demo outputs in {time.perf_counter() - t_wall0:.1f}s total:\n  {paths_str}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Disk annular-collar multi-bounce redatuming demo.")
    parser.add_argument("--tier", choices=["baseline", "tier3"], default="baseline")
    parser.add_argument("--speed", choices=["constant", "core-lens", "two-lenses"], default="constant")
    parser.add_argument("--step", choices=["1", "2", "both"], default="both")
    parser.add_argument("--pde-form", choices=["divergence", "non_divergence"], default="divergence")
    parser.add_argument("--T", type=float, default=None)
    parser.add_argument("--dt-s", type=float, default=None)
    parser.add_argument("--r-collar", type=float, default=None)
    parser.add_argument("--n-panels", type=int, default=None)
    parser.add_argument("--control-degree", type=int, default=None)
    parser.add_argument("--rec-per-panel", type=int, default=None)
    parser.add_argument("--h-scale-full", type=float, default=None)
    parser.add_argument("--h-scale-loc", type=float, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--alpha-step2", type=float, default=None)
    parser.add_argument("--n-workers", type=int, default=None)
    parser.add_argument("--frame-stride", type=int, default=None)
    parser.add_argument("--h5-cache", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    run_disk_demo(
        tier=args.tier,
        speed_mode=args.speed,
        step=args.step,
        pde_form=args.pde_form,
        T=args.T,
        dt_s=args.dt_s,
        r_collar=args.r_collar,
        n_panels=args.n_panels,
        control_degree=args.control_degree,
        rec_per_panel=args.rec_per_panel,
        h_scale_full=args.h_scale_full,
        h_scale_loc=args.h_scale_loc,
        alpha=args.alpha,
        alpha_step2=args.alpha_step2,
        n_workers=args.n_workers,
        frame_stride=args.frame_stride,
        h5_cache=args.h5_cache,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
