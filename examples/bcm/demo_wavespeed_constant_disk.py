"""Stage 1 Constant-Speed Benchmark: Proposition 6 wave speed recovery on the curved unit disk (c = 1).

Uses the full unit circle ``Gamma = R = dOmega`` with ``pde_form="non_divergence"`` and constant
wave speed ``c(x) = 1.0``, where the exact semi-geodesic map is analytic:
``Phi_c(y, s) = (1 - s) * y`` for ``s in (0, 1)``.

Saves three Figs. 4-6 style plots to ``outputs/``:
  1. ``outputs/wavespeed_constant_disk_coord_grid{suffix}.png``: Reconstructed ``Phi_{c,h}`` vs exact ``Phi_c``.
  2. ``outputs/wavespeed_constant_disk_2d{suffix}.png``: 2D true ``c=1``, reconstructed ``c_hat``, and ``|c_hat - 1|``.
  3. ``outputs/wavespeed_constant_disk_rays{suffix}.png``: 1D radial profiles along 4 cardinal angles.
"""

from __future__ import annotations

import argparse
from functools import partial
import math
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

from bcm import (
    BSplineBasis,
    CircularArcCurve,
    GeometricBoundaryBasis,
    TraceDataset,
    WaveSolverWorkerFactory,
    assemble_connecting_matrix,
    build_harmonic_functionals,
    build_spacetime_gram,
    build_spacetime_sobolev_gram,
    check_discrete_reciprocity,
    check_generalized_spectrum,
    check_harmonic_functional_identity,
    estimate_operator_noise_norm,
    inject_dataset_noise,
    interpolate_to_cartesian,
    make_first_arrival_provider,
    pick_boundary_distances_from_traces,
    reconstruct_coordinate_transform,
    record_response_tensor,
    recover_wave_speed,
)
from wave_solver import SolverConfig, TimeStepperConfig
from wave_solver.meshing import create_adapted_disk_2d


def _exact_disk_geodesics(
    y_coords: np.ndarray,
    s_eff: np.ndarray,
    cut_locus_margin: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytic semi-geodesic coordinates Phi_c(y, s) = (1 - s) y for c = 1 on the unit disk."""
    n_y = y_coords.shape[0]
    n_s = s_eff.size
    before_cut = np.broadcast_to(s_eff[None, :] < (1.0 - cut_locus_margin), (n_y, n_s)).copy()
    phi_exact = (1.0 - s_eff[None, :, None]) * y_coords[:, None, :]
    phi_exact = np.where(before_cut[:, :, None], phi_exact, np.nan)
    return phi_exact, before_cut


def _plot_results(
    out_dir: Path,
    suffix: str,
    ct,
    ws,
    phi_exact: np.ndarray,
    before_cut: np.ndarray,
    title_tag: str,
) -> float:
    out_dir.mkdir(parents=True, exist_ok=True)
    y_coords = ct.y_coords
    n_y, n_s, _ = ct.coords.shape
    th_c = np.linspace(0.0, 2.0 * math.pi, 240)

    # 1. Coordinate grid overlay (reconstructed vs exact radial/concentric grid)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6))
    ax = axes[0]
    ax.plot(np.cos(th_c), np.sin(th_c), "k-", lw=1.4, label=r"$\Gamma = \partial\Omega$")
    for i in range(0, n_y, max(1, n_y // 20)):
        m_ex = before_cut[i]
        if np.any(m_ex):
            pts_e = np.vstack([y_coords[i : i + 1], phi_exact[i, m_ex]])
            ax.plot(pts_e[:, 0], pts_e[:, 1], color="#1f77b4", lw=0.9, alpha=0.75)
        m_rec = ct.valid_mask[i]
        if np.any(m_rec):
            pts_r = np.vstack([y_coords[i : i + 1], ct.coords[i, m_rec]])
            ax.plot(pts_r[:, 0], pts_r[:, 1], color="#d62728", lw=0.9, ls="--", alpha=0.8)
    for j in range(0, n_s, max(1, n_s // 6)):
        m_ex = before_cut[:, j]
        if np.sum(m_ex) >= 3:
            pts_c = phi_exact[m_ex, j]
            if np.all(m_ex):
                pts_c = np.vstack([pts_c, pts_c[:1]])
            ax.plot(pts_c[:, 0], pts_c[:, 1], color="#1f77b4", lw=0.7, alpha=0.55)
        m_rec = ct.valid_mask[:, j]
        if np.sum(m_rec) >= 3:
            pts_c = ct.coords[m_rec, j]
            if np.all(m_rec):
                pts_c = np.vstack([pts_c, pts_c[:1]])
            ax.plot(pts_c[:, 0], pts_c[:, 1], color="#d62728", lw=0.7, ls="--", alpha=0.6)
    ax.plot([], [], color="#1f77b4", lw=1.4, label=r"Exact $\Phi_c(y, s + h/2) = (1 - s_{\mathrm{eff}})y$")
    ax.plot([], [], color="#d62728", lw=1.4, ls="--", label=r"Reconstructed $\Phi_{c,h}(y, s)$")
    ax.set_aspect("equal")
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.set_title("Reconstructed vs. Exact Rays")
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.legend(loc="lower left", fontsize=8.5)

    ax2 = axes[1]
    both = ct.valid_mask & before_cut
    err_phi = np.full((n_y, n_s), np.nan, dtype=np.float64)
    err_phi[both] = np.linalg.norm(ct.coords[both] - phi_exact[both], axis=1)
    ax2.plot(np.cos(th_c), np.sin(th_c), "k-", lw=1.2)
    sc = ax2.scatter(
        phi_exact[both, 0],
        phi_exact[both, 1],
        c=err_phi[both],
        s=18,
        cmap="magma",
        vmin=0.0,
        vmax=max(0.03, float(np.nanpercentile(err_phi[both], 98))) if np.any(both) else 0.03,
    )
    plt.colorbar(sc, ax=ax2, label=r"$\|\Phi_{c,h} - \Phi_c\|_2$")
    rmse_phi = float(np.sqrt(np.mean(err_phi[both] ** 2))) if np.any(both) else float("nan")
    ax2.set_aspect("equal")
    ax2.set_xlim(-1.08, 1.08)
    ax2.set_ylim(-1.08, 1.08)
    ax2.set_title(f"Coordinate Error (RMSE = {rmse_phi:.4f})")
    ax2.set_xlabel("$x_1$")
    ax2.set_ylabel("$x_2$")
    fig.suptitle(f"Constant-Speed Disk Semi-Geodesic Grid ({title_tag})", fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(
        out_dir / f"wavespeed_constant_disk_coord_grid{suffix}.png",
        dpi=160,
        bbox_inches="tight",
        pad_inches=0.12,
    )
    plt.close(fig)

    # 2. 2D reconstructed wave speed vs true c = 1
    gx = np.linspace(-1.0, 1.0, 161)
    gy = np.linspace(-1.0, 1.0, 161)
    X1, X2 = np.meshgrid(gx, gy, indexing="xy")
    in_disk = (X1**2 + X2**2) <= 1.0
    c_true_grid = np.where(in_disk, 1.0, np.nan)
    c_rec_grid = interpolate_to_cartesian(ws, gx, gy)
    valid_pts = ws.coords[ws.valid_mask & np.isfinite(ws.c_hat)]
    if valid_pts.shape[0] >= 3:
        tree_v = cKDTree(valid_pts)
        q_dist, _ = tree_v.query(np.column_stack([X1.ravel(), X2.ravel()]), k=1)
        reached = q_dist.reshape(X1.shape) <= 0.14
    else:
        reached = np.zeros_like(in_disk)
    c_rec_grid = np.where(in_disk & reached, c_rec_grid, np.nan)
    err_grid = np.abs(c_rec_grid - c_true_grid)

    c_norm = mcolors.TwoSlopeNorm(vmin=0.80, vcenter=1.0, vmax=1.20)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    for a in axes:
        a.plot(np.cos(th_c), np.sin(th_c), "k-", lw=1.2)
        a.set_aspect("equal")
        a.set_xlim(-1.05, 1.05)
        a.set_ylim(-1.05, 1.05)
        a.set_xlabel("$x_1$")
    axes[0].set_ylabel("$x_2$")

    im0 = axes[0].pcolormesh(X1, X2, c_true_grid, shading="auto", cmap="coolwarm", norm=c_norm)
    axes[0].set_title(r"True Wave Speed $c(x) \equiv 1$")
    plt.colorbar(im0, ax=axes[0], shrink=0.85)

    im1 = axes[1].pcolormesh(X1, X2, c_rec_grid, shading="auto", cmap="coolwarm", norm=c_norm)
    axes[1].set_title(r"Reconstructed $\hat{c}(x)$")
    plt.colorbar(im1, ax=axes[1], shrink=0.85)

    im2 = axes[2].pcolormesh(X1, X2, err_grid, shading="auto", cmap="inferno", vmin=0.0, vmax=0.10)
    valid_cart = np.isfinite(err_grid)
    cart_rmse = float(np.sqrt(np.mean(err_grid[valid_cart] ** 2))) if np.any(valid_cart) else float("nan")
    axes[2].set_title(f"$|\\hat{{c}} - 1|$ (Cartesian RMSE = {cart_rmse:.4f})")
    plt.colorbar(im2, ax=axes[2], shrink=0.85)
    fig.suptitle(f"Constant-Speed Disk Wave Speed Recovery ({title_tag})", fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(
        out_dir / f"wavespeed_constant_disk_2d{suffix}.png",
        dpi=160,
        bbox_inches="tight",
        pad_inches=0.12,
    )
    plt.close(fig)

    # 3. 1D ray slices along 4 cardinal angles
    ray_angles = np.mod(np.arctan2(y_coords[:, 1], y_coords[:, 0]), 2.0 * math.pi)
    target_specs = [
        (0.0, "East Ray"),
        (0.5 * math.pi, "North Ray"),
        (math.pi, "West Ray"),
        (1.5 * math.pi, "South Ray"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), sharex=True, sharey=True)
    for ax_r, (th_tgt, label) in zip(axes.ravel(), target_specs, strict=True):
        ang_diff = np.abs(np.mod(ray_angles - th_tgt + math.pi, 2.0 * math.pi) - math.pi)
        idx = int(np.argmin(ang_diff))
        deg = math.degrees(ray_angles[idx])
        m = ws.valid_mask[idx]
        if np.any(m):
            s_v = ct.s_eff[m]
            ax_r.axhline(1.0, color="k", lw=2.0, label=r"True $c \equiv 1$")
            ax_r.plot(s_v, ws.c_hat[idx, m], "r--o", ms=3.5, lw=1.6, label=r"Recovered $\hat{c}$")
        ax_r.set_title(f"{label} ($\\theta = {deg:.1f}^\\circ$)")
        ax_r.set_xlabel("Effective travel-time depth $s + h/2$")
        ax_r.set_ylabel("Wave speed $c$")
        ax_r.set_ylim(0.85, 1.15)
        ax_r.grid(True, alpha=0.3)
        ax_r.legend(fontsize=8.5)
    fig.suptitle(f"Constant-Speed Disk Ray Profiles ({title_tag})", fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(
        out_dir / f"wavespeed_constant_disk_rays{suffix}.png",
        dpi=160,
        bbox_inches="tight",
        pad_inches=0.12,
    )
    plt.close(fig)
    return cart_rmse


def _make_time_config(stepper: str, dt: float, t_end: float, n_steps: int) -> TimeStepperConfig:
    if stepper == "suzuki4":
        return TimeStepperConfig.suzuki4(dt=dt, t_end=t_end, n_steps=n_steps)
    if stepper == "yoshida6":
        return TimeStepperConfig.yoshida6(dt=dt, t_end=t_end, n_steps=n_steps)
    if stepper == "average_acceleration":
        return TimeStepperConfig.average_acceleration(dt=dt, t_end=t_end, n_steps=n_steps)
    if stepper == "newmark_half":
        return TimeStepperConfig.newmark_half(dt=dt, t_end=t_end, n_steps=n_steps)
    raise ValueError(f"Unsupported time stepper: {stepper!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Constant-speed disk (c=1) Proposition 6 wave speed recovery.")
    parser.add_argument("--workers", type=int, default=8, help="Number of single-core worker processes.")
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Tikhonov regularization parameter (default: 5e-5 N-to-D, or 0.003*lambda_max for D-to-N).",
    )
    parser.add_argument("--lam", type=float, default=None, help="Spline smoothing lam (None = GCV).")
    parser.add_argument(
        "--h-mult",
        type=int,
        default=None,
        help="Wave-cap height in multiples of dt_s (default: 7 for D-to-N, 5 for N-to-D).",
    )
    parser.add_argument(
        "--n-intervals",
        type=int,
        default=None,
        help="Number of temporal spline intervals on [0, T] (default: 100 for D-to-N, 68 for N-to-D).",
    )
    parser.add_argument("--noise-rel", type=float, default=0.0, help="Relative Gaussian noise on D and S_*.")
    parser.add_argument("--noise-seed", type=int, default=0, help="Noise RNG seed.")
    parser.add_argument(
        "--bc-type",
        choices=("neumann", "dirichlet"),
        default="neumann",
        help="Boundary data type: 'neumann' (N-to-D, default) or 'dirichlet' (D-to-N).",
    )
    parser.add_argument(
        "--time-stepper",
        choices=("suzuki4", "yoshida6", "average_acceleration", "newmark_half"),
        default="suzuki4",
        help="Forward time integrator (default: suzuki4).",
    )
    parser.add_argument(
        "--quadrature",
        choices=("auto", "trapezoidal", "simpson"),
        default="auto",
        help="Temporal quadrature rule (default: auto).",
    )
    parser.add_argument(
        "--acquisition-mode",
        choices=("discrete_receivers", "exact_galerkin"),
        default="discrete_receivers",
    )
    parser.add_argument(
        "--distance-mode",
        choices=("first_arrival", "oracle"),
        default="first_arrival",
        help="Boundary distance source: 'first_arrival' (blind, default) or 'oracle' (analytic chord).",
    )
    parser.add_argument(
        "--reg-norm",
        choices=("l2", "h1"),
        default=None,
        help="Tikhonov penalty norm: 'l2' or space-time Sobolev 'h1' (default: 'h1' for D-to-N, 'l2' for N-to-D).",
    )
    parser.add_argument("--beta-t", type=float, default=None)
    parser.add_argument("--beta-x", type=float, default=None)
    parser.add_argument("--robust-spline", action="store_true")
    parser.add_argument(
        "--spline-degree",
        type=int,
        choices=(3, 4, 5),
        default=None,
        help="Temporal cardinal B-spline degree p (default: 5 for D-to-N, 3 for N-to-D).",
    )
    parser.add_argument(
        "--right-unclamped",
        type=int,
        default=None,
        help="Number of right-endpoint splines crossing t=T (default: (p+1)//2 for D-to-N, 0 for N-to-D).",
    )
    parser.add_argument(
        "--substeps",
        type=int,
        default=None,
        help="Recording substeps per spline interval (default: 10 for D-to-N, 6 for N-to-D).",
    )
    parser.add_argument(
        "--h-scale",
        type=float,
        default=None,
        help="Disk mesh size scale (default: 0.030 for D-to-N, 0.060 for N-to-D).",
    )
    parser.add_argument(
        "--elements-per-panel",
        type=float,
        default=0.0,
        help="Optional boundary mesh refinement ratio (FEM edges per control panel; 0 = uniform).",
    )
    parser.add_argument("--force-record", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    t_start = time.perf_counter()
    bc_type: str = args.bc_type
    if args.reg_norm is None:
        args.reg_norm = "h1" if bc_type == "dirichlet" else "l2"
    p_deg: int = (
        int(args.spline_degree)
        if args.spline_degree is not None
        else (5 if bc_type == "dirichlet" else 3)
    )
    stepper = str(args.time_stepper)
    quad_rule = str(args.quadrature)

    bc_suffix = "_dton" if bc_type == "dirichlet" else ""
    deg_suffix = f"_p{p_deg}" if p_deg != 3 else ""
    step_suffix = f"_{stepper}" if stepper != "suzuki4" else ""
    quad_suffix = f"_{quad_rule}" if quad_rule != "auto" else ""

    # Clean non-aliasing geometry: h_panel = 2*pi/36 = 0.175 (~3 FEM edges per panel at h_scale=0.06)
    T = 0.85
    n_intervals = (
        int(args.n_intervals)
        if args.n_intervals is not None
        else (100 if bc_type == "dirichlet" else 68)
    )
    h_mult = int(args.h_mult) if args.h_mult is not None else (7 if bc_type == "dirichlet" else 5)
    r_unc_eff = (
        int(args.right_unclamped)
        if args.right_unclamped is not None
        else ((p_deg + 1) // 2 if bc_type == "dirichlet" else 0)
    )
    nint_suffix = f"_n{n_intervals}" if n_intervals != 68 else ""
    n_ts = n_intervals - p_deg
    substeps = int(args.substeps) if args.substeps is not None else (10 if bc_type == "dirichlet" else 6)
    n_panels = 36
    basis = BSplineBasis(T=T, n_ts=n_ts, degree=p_deg)
    grid = basis.recording_grid(substeps_per_spline=substeps)

    from bcm import DiscreteReceiverArray
    from wave_solver import BoundaryRefinementSpec

    h_scale_eff = float(args.h_scale) if args.h_scale is not None else (0.030 if bc_type == "dirichlet" else 0.060)
    h_min_eff = round(0.73 * h_scale_eff, 4)
    h_max_eff = round(1.27 * h_scale_eff, 4)
    epp_eff = float(args.elements_per_panel)
    h_suffix = f"_h{int(round(1000 * h_scale_eff)):03d}" if abs(h_scale_eff - 0.060) > 1e-6 else ""
    epp_suffix = f"_bref{epp_eff:g}" if epp_eff > 0.0 else ""

    is_disc = args.acquisition_mode == "discrete_receivers"
    archive_name = (
        f"wavespeed_constant_disk_nondiv_discrete{bc_suffix}{deg_suffix}{nint_suffix}{h_suffix}{epp_suffix}{step_suffix}.h5"
        if is_disc
        else f"wavespeed_constant_disk_nondiv_galerkin{bc_suffix}{deg_suffix}{nint_suffix}{h_suffix}{epp_suffix}{step_suffix}.h5"
    )
    archive_path = args.output_dir / archive_name

    curve = CircularArcCurve(center=(0.0, 0.0), radius=1.0, closed=True)
    gb = GeometricBoundaryBasis(curve, n_panels=n_panels, degree=1)
    bdy_ref = None
    if epp_eff > 0.0:
        ref_rec = DiscreteReceiverArray.uniform(curve, n_receivers=8 * n_panels, quadrature="gauss_panel")
        bdy_ref = BoundaryRefinementSpec.from_panel_width(
            ref_rec.coords, gb.h_panel, elements_per_panel=epp_eff, transition_width=0.18
        )
        h_min_eff = min(h_min_eff, round(0.8 * gb.h_panel / epp_eff, 4))
    mesh_fn = partial(
        create_adapted_disk_2d,
        center=(0.0, 0.0),
        radius=1.0,
        c_func=1.0,
        h_scale=h_scale_eff,
        h_min=h_min_eff,
        h_max=h_max_eff,
        mesh_order=2,
        boundary_refinement=bdy_ref,
    )
    tc = _make_time_config(stepper, dt=grid.dt_r, t_end=2.0 * T, n_steps=grid.n_tr - 1)
    sc = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    if archive_path.exists() and not args.force_record:
        print(f"[Stage 1] Loading archived c=1 traces ({bc_type}, p={p_deg}, {stepper}) from {archive_path} ...", flush=True)
        ds = TraceDataset.load(archive_path)
        if is_disc:
            space = ds.control_basis if ds.control_basis is not None else gb
        else:
            fac = WaveSolverWorkerFactory(
                mesh_factory=mesh_fn,
                time_config=tc,
                solver_config=sc,
                c=1.0,
                gamma_tags=1,
                acquisition_mode="exact_galerkin",
                control_degree=1,
                pde_form="non_divergence",
                bc_type=bc_type,  # type: ignore[arg-type]
                record_normal_flux=(bc_type == "neumann"),
            )
            ad, space = fac()
            ad.close()
    else:
        print(
            f"[Stage 1] Recording c=1 non-divergence traces (bc={bc_type}, p={p_deg}, {stepper}, "
            f"{args.acquisition_mode}, workers={args.workers}) -> {archive_path} ...",
            flush=True,
        )
        fac = WaveSolverWorkerFactory(
            mesh_factory=mesh_fn,
            time_config=tc,
            solver_config=sc,
            c=1.0,
            gamma_tags=1,
            acquisition_mode=args.acquisition_mode,
            geom_basis=gb if is_disc else None,
            receiver_oversampling=8.0,
            receiver_quadrature="gauss_panel",
            control_degree=1,
            pde_form="non_divergence",
            bc_type=bc_type,  # type: ignore[arg-type]
            record_normal_flux=(bc_type == "neumann"),
        )
        ds = record_response_tensor(
            basis,
            grid,
            worker_factory=fac,
            n_workers=args.workers,
            store_receiver_traces=(is_disc and bc_type == "neumann"),
            archive_path=archive_path,
        )
        ad_chk, sp_chk = fac()
        try:
            funcs_chk = build_harmonic_functionals(sp_chk, ds, quadrature=quad_rule)
            rep0 = check_harmonic_functional_identity(ad_chk, sp_chk, ds, funcs_chk, rng=0, n_trials=3)
            print(
                f"[Stage 0 Check] max_rel_error={rep0.max_rel_error:.3e} "
                f"(one={rep0.rel_errors_one.max():.2e}, x1={rep0.rel_errors_x1.max():.2e}, "
                f"x2={rep0.rel_errors_x2.max():.2e})",
                flush=True,
            )
        finally:
            ad_chk.close()
        space = ds.control_basis if (is_disc and ds.control_basis is not None) else sp_chk

    if r_unc_eff != 0:
        ds = ds.with_right_unclamped(r_unc_eff)
        print(
            f"[Temporal] Re-interpreted with right_unclamped={ds.right_unclamped} "
            f"(N_ts={ds.n_ts}, min_active_tau={ds.basis.min_active_tau:.4f})",
            flush=True,
        )

    if args.noise_rel > 0.0:
        ds, noise_res = inject_dataset_noise(ds, noise_level_rel=args.noise_rel, seed=args.noise_seed)
        print(f"[Noise] Injected rel={args.noise_rel:.2e} (sigma_D={noise_res.sigma_abs:.3e})", flush=True)

    rec_rep = check_discrete_reciprocity(ds.D)
    conn = assemble_connecting_matrix(ds.D, ds.basis, ds.grid, quadrature=quad_rule)
    beta_t_eff = 0.0
    beta_x_eff = 0.0
    if args.reg_norm == "h1":
        h_x_ctrl = float(space.h_panel) if hasattr(space, "h_panel") else 2.0 * math.pi / float(space.n_xs)
        beta_t_eff = 0.0 if args.beta_t is None else float(args.beta_t)
        beta_x_eff = (2.0 * h_x_ctrl) ** 2 if args.beta_x is None else float(args.beta_x)
        G = build_spacetime_sobolev_gram(
            ds.basis.gram_matrix(),
            space.G_x,
            ds.basis.stiffness_matrix(),
            space.K_x,
            beta_t=beta_t_eff,
            beta_x=beta_x_eff,
        )
    else:
        G = build_spacetime_gram(ds.basis.gram_matrix(), space.G_x)
    gs = check_generalized_spectrum(conn.K_tilde, G)
    op_noise = estimate_operator_noise_norm(ds.basis, ds.grid, G, D=ds.D, method="from_antisymmetric")

    if args.alpha is not None:
        alpha_cfg = float(args.alpha)
    elif bc_type == "dirichlet":
        alpha_cfg = (0.005 if args.reg_norm == "h1" else 0.003) * gs.lambda_max
    else:
        alpha_cfg = 5e-5
    alpha_eff = max(alpha_cfg, 1.5 * gs.spd_alpha_floor, 1.2 * op_noise.delta_op if args.noise_rel > 0.0 else 0.0)
    reg_desc = f"H1(bt={beta_t_eff:.3g},bx={beta_x_eff:.3g})" if args.reg_norm == "h1" else "L2"
    print(
        f"[Diagnostics] N_xs={space.n_xs}, N_ts={ds.n_ts}, N={conn.size:,}, quad={conn.quadrature}, "
        f"reg={reg_desc}, lmax={gs.lambda_max:.3f}, rec={rec_rep.max_rel_error:.3e}, "
        f"asym={conn.asymmetry_rel:.3e}, spd_floor={gs.spd_alpha_floor:.3e}, delta_op={op_noise.delta_op:.3e}, "
        f"alpha_used={alpha_eff:.3e} (rel={alpha_eff / max(gs.lambda_max, 1e-15):.2e})",
        flush=True,
    )

    funcs = build_harmonic_functionals(space, ds, quadrature=quad_rule)

    if args.distance_mode == "oracle":
        def dist_provider(y_pt: np.ndarray, target_pts: np.ndarray) -> np.ndarray:
            return np.linalg.norm(target_pts - y_pt[None, :], axis=1)
        print("[Distance] Analytic unit-disk chord distance (oracle verification mode).", flush=True)
    else:
        fa = pick_boundary_distances_from_traces(
            ds.D,
            ds.grid.times,
            space.dof_coords,
            ds.basis.dt_s,
            G_x=space.G_x,
            U_rec=ds.U_rec,
            receiver_coords=ds.receiver_coords,
            bc_type=ds.bc_type,
        )
        dist_provider = make_first_arrival_provider(fa)
        print(
            f"[Distance] Data-driven first-arrival picker (t_cal={fa.t_calibration:.4f}, sigma_est={fa.sigma_est:.3e})",
            flush=True,
        )

    # Order rays cleanly around the full unit circle
    all_pts = np.asarray(space.dof_coords[:, :2], dtype=np.float64)
    angles = np.mod(np.arctan2(all_pts[:, 1], all_pts[:, 0]), 2.0 * math.pi)
    order = np.argsort(angles)
    y_coords = all_pts[order]

    dt_s = ds.basis.dt_s
    h_cap = float(h_mult) * dt_s
    s_min = max(0.075, ds.basis.min_active_tau)
    s_max = T - h_cap - 0.125
    n_s = int(round((s_max - s_min) / (2.0 * dt_s))) + 1
    s_grid = np.linspace(s_min, s_max, max(8, n_s))

    print(
        f"[Inversion] Reconstructing Phi_{{c,h}} on {y_coords.shape[0]}x{s_grid.size} grid "
        f"(s in [{s_grid[0]:.4f}, {s_grid[-1]:.4f}], h={h_cap:.4f}, alpha={alpha_eff:.3e}, workers={args.workers}) ...",
        flush=True,
    )
    ct = reconstruct_coordinate_transform(
        space=space,
        dataset=ds,
        K_tilde=conn.K_tilde,
        G=G,
        functionals=funcs,
        distance_provider=dist_provider,
        y_coords=y_coords,
        s_grid=s_grid,
        h=h_cap,
        alpha=alpha_eff,
        solver="direct",
        n_workers=args.workers,
    )
    ws = recover_wave_speed(
        ct,
        lam=args.lam,
        anchor_boundary=True,
        mask_jacobian_folds=True,
        periodic_y=True,
        weight_by_volume=bool(args.robust_spline),
        discrepancy_guard=bool(args.robust_spline),
    )

    phi_exact, before_cut = _exact_disk_geodesics(y_coords, ct.s_eff)
    both = ws.valid_mask & before_cut & np.isfinite(ws.c_hat)
    phi_rmse = float(np.sqrt(np.mean(np.sum((ws.coords[both] - phi_exact[both]) ** 2, axis=1))))
    c_rmse = float(np.sqrt(np.mean((ws.c_hat[both] - 1.0) ** 2)))
    c_max = float(np.max(np.abs(ws.c_hat[both] - 1.0)))

    unc_suffix = f"_u{ds.right_unclamped}" if ds.right_unclamped > 0 else ""
    reg_suffix = "_h1" if args.reg_norm == "h1" else ""
    spl_suffix = "_wspl" if args.robust_spline else ""
    noise_suffix = f"_noise{args.noise_rel:.0e}".replace("-", "m") if args.noise_rel > 0.0 else ""
    mode_suffix = "_oracle" if args.distance_mode == "oracle" else ""
    suffix = f"{bc_suffix}{deg_suffix}{nint_suffix}{h_suffix}{epp_suffix}{step_suffix}{quad_suffix}{reg_suffix}{spl_suffix}{unc_suffix}{mode_suffix}{noise_suffix}"

    deg_tag = f", p={ds.spline_degree}" if ds.spline_degree != 3 else ""
    unc_tag = f", r={ds.right_unclamped}" if ds.right_unclamped > 0 else ""
    reg_tag = f", {reg_desc}" if args.reg_norm == "h1" else ""
    spl_tag = ", w-spline" if args.robust_spline else ""
    title_tag = (
        f"{bc_type}{deg_tag}, {stepper}, {conn.quadrature}{unc_tag}{reg_tag}{spl_tag}, {args.distance_mode}, noise={args.noise_rel:.0e}"
        if args.noise_rel > 0.0
        else f"{bc_type}{deg_tag}, {stepper}, {conn.quadrature}{unc_tag}{reg_tag}{spl_tag}, {args.distance_mode}, clean"
    )
    cart_rmse = _plot_results(args.output_dir, suffix, ct, ws, phi_exact, before_cut, title_tag)

    print(
        f"[Stage 1 Summary] valid={int(np.sum(ws.valid_mask))}/{ws.valid_mask.size} "
        f"(folds_masked={ws.spline_params['n_folds_masked']}), Phi RMSE={phi_rmse:.4f}, "
        f"c RMSE={c_rmse:.4f} (max={c_max:.4f}, Cartesian RMSE={cart_rmse:.4f}), "
        f"total_time={time.perf_counter() - t_start:.1f}s",
        flush=True,
    )
    print(f"[Saved] Plots written to {args.output_dir}/wavespeed_constant_disk_*{suffix}.png", flush=True)


if __name__ == "__main__":
    main()
