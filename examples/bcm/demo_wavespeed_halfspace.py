"""Stage 3 Paper Reproduction: Half-space Eq. (26) wave speed recovery (de Hoop, Kepley, & Oksanen).

Implements Eq. (26) on ``x_2 <= 0`` (depth ``z = -x_2 >= 0``):
    ``c(x_1, x_2) = 1 + 0.5 * (-x_2) - 0.5 * exp(-4 * (x_1^2 + (-x_2 - 0.375)^2))``
on ``Omega = [-5.5, 5.5] x [-1.8, 0.0]`` (bottom/side reflections arrive after ``2T = 2.0``),
with active source boundary ``Gamma = [-3.0, 3.0] x {0}`` and extended receiver aperture
``R = [-4.5, 4.5] x {0}`` recording ``S_normal`` for Proposition 6.

Saves three Figs. 4-6 style plots to ``outputs/``:
  1. ``outputs/wavespeed_halfspace_coord_grid.png``
  2. ``outputs/wavespeed_halfspace_2d.png``
  3. ``outputs/wavespeed_halfspace_rays.png``
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from mpi4py import MPI
import numpy as np
from scipy.spatial import cKDTree

from bcm import (
    BSplineBasis,
    DiscreteReceiverArray,
    FEniCSxEikonalOracle,
    GeometricBoundaryBasis,
    LineSegmentCurve,
    TraceDataset,
    WaveSolverWorkerFactory,
    assemble_connecting_matrix,
    build_harmonic_functionals,
    build_spacetime_gram,
    build_spacetime_sobolev_gram,
    check_discrete_reciprocity,
    check_generalized_spectrum,
    check_harmonic_functional_identity,
    create_adapted_rectangle_with_active_top_2d,
    estimate_operator_noise_norm,
    inject_dataset_noise,
    interpolate_to_cartesian,
    make_first_arrival_provider,
    make_halfspace_paper_speed,
    oracle_boundary_distance_provider,
    pick_boundary_distances_from_traces,
    reconstruct_coordinate_transform,
    record_response_tensor,
    recover_wave_speed,
)
from wave_solver import BoundaryRefinementSpec, SolverConfig, TimeStepperConfig


def _trace_halfspace_geodesics(
    oracle: FEniCSxEikonalOracle,
    y_coords: np.ndarray,
    s_eff: np.ndarray,
    c_fn,
    cut_locus_tol: float = 5e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Trace exact normal geodesics downward (inward normal (0, -1)) from top boundary x_2 = 0."""
    n_y = y_coords.shape[0]
    n_s = s_eff.size
    phi_exact = np.full((n_y, n_s, 2), np.nan, dtype=np.float64)
    before_cut = np.zeros((n_y, n_s), dtype=bool)
    inward_n = np.array([0.0, -1.0], dtype=np.float64)

    for i in range(n_y):
        y_i = y_coords[i]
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


def _plot_halfspace_results(
    out_dir: Path,
    suffix: str,
    ct,
    ws,
    phi_exact: np.ndarray,
    before_cut: np.ndarray,
    c_fn,
    title_tag: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    y_coords = ct.y_coords
    n_y, n_s, _ = ct.coords.shape

    # Convert x_2 <= 0 to downward depth z = -x_2 >= 0 to match Figs. 4-6 of the paper
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    ax = axes[0]
    for i in range(0, n_y, max(1, n_y // 19)):
        m_ex = before_cut[i]
        if np.any(m_ex):
            pts_e = np.vstack([y_coords[i : i + 1], phi_exact[i, m_ex]])
            ax.plot(pts_e[:, 0], -pts_e[:, 1], color="#1f77b4", lw=1.0, alpha=0.8)
        m_rec = ct.valid_mask[i]
        if np.any(m_rec):
            pts_r = np.vstack([y_coords[i : i + 1], ct.coords[i, m_rec]])
            ax.plot(pts_r[:, 0], -pts_r[:, 1], color="#d62728", lw=1.0, ls="--", alpha=0.85)
    for j in range(0, n_s, max(1, n_s // 6)):
        m_ex = before_cut[:, j]
        if np.sum(m_ex) >= 2:
            ax.plot(phi_exact[m_ex, j, 0], -phi_exact[m_ex, j, 1], color="#1f77b4", lw=0.75, alpha=0.6)
        m_rec = ct.valid_mask[:, j]
        if np.sum(m_rec) >= 2:
            ax.plot(ct.coords[m_rec, j, 0], -ct.coords[m_rec, j, 1], color="#d62728", lw=0.75, ls="--", alpha=0.65)
    ax.plot([], [], color="#1f77b4", lw=1.5, label=r"Exact $\Phi_c(y, s + h/2)$")
    ax.plot([], [], color="#d62728", lw=1.5, ls="--", label=r"Reconstructed $\Phi_{c,h}(y, s)$")
    ax.invert_yaxis()
    ax.set_xlim(-1.7, 1.7)
    ax.set_ylim(0.85, -0.02)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("Depth $-x_2$")
    ax.set_title("Reconstructed vs. Exact Rays")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(True, alpha=0.25)

    ax2 = axes[1]
    both = ct.valid_mask & before_cut
    err_phi = np.full((n_y, n_s), np.nan, dtype=np.float64)
    err_phi[both] = np.linalg.norm(ct.coords[both] - phi_exact[both], axis=1)
    sc = ax2.scatter(
        phi_exact[both, 0],
        -phi_exact[both, 1],
        c=err_phi[both],
        s=18,
        cmap="magma",
        vmin=0.0,
        vmax=max(0.05, float(np.nanpercentile(err_phi[both], 98))) if np.any(both) else 0.05,
    )
    plt.colorbar(sc, ax=ax2, label=r"$\|\Phi_{c,h} - \Phi_c\|_2$")
    rmse_phi = float(np.sqrt(np.mean(err_phi[both] ** 2))) if np.any(both) else float("nan")
    ax2.invert_yaxis()
    ax2.set_xlim(-1.7, 1.7)
    ax2.set_ylim(0.85, -0.02)
    ax2.set_xlabel("$x_1$")
    ax2.set_ylabel("Depth $-x_2$")
    ax2.set_title(f"Coordinate Error (pre-cut RMSE = {rmse_phi:.4f})")
    ax2.grid(True, alpha=0.25)
    fig.suptitle(f"Half-Space Semi-Geodesic Grid ({title_tag})", fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(
        out_dir / f"wavespeed_halfspace_coord_grid{suffix}.png",
        dpi=160,
        bbox_inches="tight",
        pad_inches=0.12,
    )
    plt.close(fig)

    # 2. 2D reconstructed wave speed vs true wave speed (in x_1 vs depth -x_2)
    x1_g = np.linspace(-1.55, 1.55, 161)
    x2_g = np.linspace(-0.80, -0.02, 100)
    X1, X2 = np.meshgrid(x1_g, x2_g, indexing="xy")
    pts_3 = np.vstack([X1.ravel(), X2.ravel(), np.zeros(X1.size)])
    c_true_grid = c_fn(pts_3).reshape(X1.shape)
    c_rec_grid = interpolate_to_cartesian(ws, x1_g, x2_g)
    # Mask unreached concave arch below the slow lens where no valid ray points lie nearby
    valid_pts = ws.coords[ws.valid_mask & np.isfinite(ws.c_hat)]
    if valid_pts.shape[0] >= 3:
        tree_v = cKDTree(valid_pts)
        q_dist, _ = tree_v.query(np.column_stack([X1.ravel(), X2.ravel()]), k=1)
        reached = q_dist.reshape(X1.shape) <= 0.08
    else:
        reached = np.zeros_like(X1, dtype=bool)
    c_rec_grid = np.where(reached, c_rec_grid, np.nan)
    err_grid = np.abs(c_rec_grid - c_true_grid)

    vmin, vmax = 0.65, 1.45
    c_norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=1.0, vmax=vmax)
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.4))
    for a in axes:
        a.invert_yaxis()
        a.set_xlabel("$x_1$")
    axes[0].set_ylabel("Depth $-x_2$")

    im0 = axes[0].pcolormesh(X1, -X2, c_true_grid, shading="auto", cmap="coolwarm", norm=c_norm)
    axes[0].set_title("True Eq. (26) Wave Speed $c(x)$")
    plt.colorbar(im0, ax=axes[0], shrink=0.85)

    im1 = axes[1].pcolormesh(X1, -X2, c_rec_grid, shading="auto", cmap="coolwarm", norm=c_norm)
    axes[1].set_title(r"Reconstructed $\hat{c}(x)$")
    plt.colorbar(im1, ax=axes[1], shrink=0.85)

    im2 = axes[2].pcolormesh(X1, -X2, err_grid, shading="auto", cmap="inferno", vmin=0.0, vmax=0.20)
    valid_cart = np.isfinite(err_grid)
    cart_rmse = float(np.sqrt(np.mean(err_grid[valid_cart] ** 2))) if np.any(valid_cart) else float("nan")
    axes[2].set_title(f"$|\\hat{{c}} - c|$ (Cartesian RMSE = {cart_rmse:.4f})")
    plt.colorbar(im2, ax=axes[2], shrink=0.85)
    fig.suptitle(f"Half-Space Eq. (26) Wave Speed Recovery ({title_tag})", fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    fig.savefig(
        out_dir / f"wavespeed_halfspace_2d{suffix}.png",
        dpi=160,
        bbox_inches="tight",
        pad_inches=0.12,
    )
    plt.close(fig)

    # 3. 1D slices along 4 representative rays (center anomaly x1=0, edge x1=0.4, background x1=-1.0, +1.0)
    target_x1s = [
        (0.0, "Center Ray ($x_1 \\approx 0$, lens core)"),
        (0.4, "Lens Flank ($x_1 \\approx 0.4$)"),
        (-1.0, "Left Background ($x_1 \\approx -1.0$)"),
        (1.0, "Right Background ($x_1 \\approx +1.0$)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), sharex=True, sharey=True)
    for ax_r, (x1_tgt, label) in zip(axes.ravel(), target_x1s, strict=True):
        idx = int(np.argmin(np.abs(y_coords[:, 0] - x1_tgt)))
        m = ws.valid_mask[idx]
        if np.any(m):
            s_v = ct.s_eff[m]
            pts_r = ws.coords[idx, m, :]
            c_true_at_rec = c_fn(np.vstack([pts_r[:, 0], pts_r[:, 1], np.zeros(pts_r.shape[0])]))
            ax_r.plot(s_v, c_true_at_rec, "k-", lw=2.0, label=r"$c_{\mathrm{true}}(\Phi_{c,h})$")
            ax_r.plot(s_v, ws.c_hat[idx, m], "r--o", ms=3.5, lw=1.6, label=r"Recovered $\hat{c}$")
            if np.any(before_cut[idx]):
                m_ex = before_cut[idx]
                pts_ex = phi_exact[idx, m_ex, :]
                c_true_ex = c_fn(np.vstack([pts_ex[:, 0], pts_ex[:, 1], np.zeros(pts_ex.shape[0])]))
                ax_r.plot(ct.s_eff[m_ex], c_true_ex, ":", color="#1f77b4", lw=1.5, label=r"$c_{\mathrm{true}}(\Phi_c)$")
        ax_r.set_title(f"{label} ($y_1 = {y_coords[idx, 0]:.3f}$)")
        ax_r.set_xlabel("Effective travel-time depth $s + h/2$")
        ax_r.set_ylabel("Wave speed $c$")
        ax_r.grid(True, alpha=0.3)
        ax_r.legend(fontsize=8.5)
    fig.suptitle(f"Half-Space Eq. (26) Ray Profiles ({title_tag})", fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(
        out_dir / f"wavespeed_halfspace_rays{suffix}.png",
        dpi=160,
        bbox_inches="tight",
        pad_inches=0.12,
    )
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: Half-space Eq. (26) Proposition 6 wave speed recovery.")
    parser.add_argument("--workers", type=int, default=8, help="Number of single-core worker processes.")
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Tikhonov regularization parameter (default: 8e-5 N-to-D, or boundary-scaled 0.01*lambda_max for D-to-N).",
    )
    parser.add_argument("--lam", type=float, default=None, help="Spline smoothing lam (None = GCV).")
    parser.add_argument(
        "--h-mult",
        type=int,
        default=None,
        help="Wave-cap height in multiples of dt_s (default: 6 for D-to-N, 4 for N-to-D).",
    )
    parser.add_argument(
        "--n-intervals",
        type=int,
        default=None,
        help="Number of temporal spline intervals on [0, T] (default: 120 for D-to-N, 80 for N-to-D).",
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
        "--acquisition-mode",
        choices=("discrete_receivers", "exact_galerkin"),
        default="discrete_receivers",
    )
    parser.add_argument(
        "--distance-mode",
        choices=("first_arrival", "oracle"),
        default="first_arrival",
    )
    parser.add_argument(
        "--reg-norm",
        choices=("l2", "h1"),
        default=None,
        help="Tikhonov penalty norm: 'l2' or space-time Sobolev 'h1' (default: 'h1' for D-to-N, 'l2' for N-to-D).",
    )
    parser.add_argument(
        "--beta-t",
        type=float,
        default=None,
        help="Temporal H^1 derivative weight beta_t (default 0.0 when --reg-norm h1 to preserve sharp temporal wave caps).",
    )
    parser.add_argument(
        "--beta-x",
        type=float,
        default=None,
        help="Spatial tangential H^1 derivative weight beta_x (default (2*h_x)^2 from boundary panel spacing when --reg-norm h1).",
    )
    parser.add_argument(
        "--robust-spline",
        action="store_true",
        help="Enable cap-volume weighting and 3rd-difference Morozov discrepancy guard in recover_wave_speed.",
    )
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
        help="Recording substeps per spline interval (default: 10 for D-to-N, 4 for N-to-D).",
    )
    parser.add_argument(
        "--flux-mode",
        choices=("variational", "consistent_flux", "direct_gradient"),
        default="variational",
        help="D-to-N boundary flux acquisition mode: 'variational' (default), 'consistent_flux' (3b pointwise Gresho-Sani), or 'direct_gradient' (pointwise nu.grad u).",
    )
    parser.add_argument(
        "--h-scale",
        type=float,
        default=None,
        help="Half-space adapted mesh size scale (default: 0.085 for D-to-N, 0.11 for N-to-D).",
    )
    parser.add_argument(
        "--elements-per-panel",
        type=float,
        default=None,
        help="Boundary mesh supersampling ratio near receivers (default: 2.5 for D-to-N non-variational, 2.0 for D-to-N variational, 0 for N-to-D).",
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
    flux_mode: str = str(args.flux_mode) if bc_type == "dirichlet" else "variational"
    bc_suffix = "_dton" if bc_type == "dirichlet" else ""
    deg_suffix = f"_p{p_deg}" if p_deg != 3 else ""
    flux_suffix = (
        "_cflux"
        if flux_mode == "consistent_flux"
        else ("_dgrad" if flux_mode == "direct_gradient" else "")
    )
    alpha_arg = float(args.alpha) if args.alpha is not None else None
    c_fn = make_halfspace_paper_speed()
    T = 1.0
    n_intervals = (
        int(args.n_intervals)
        if args.n_intervals is not None
        else (120 if bc_type == "dirichlet" else 80)
    )
    h_mult = int(args.h_mult) if args.h_mult is not None else (6 if bc_type == "dirichlet" else 4)
    r_unc_eff = (
        int(args.right_unclamped)
        if args.right_unclamped is not None
        else ((p_deg + 1) // 2 if bc_type == "dirichlet" else 0)
    )
    nint_suffix = f"_n{n_intervals}" if n_intervals != 80 else ""
    n_ts = n_intervals - p_deg
    substeps = int(args.substeps) if args.substeps is not None else (10 if bc_type == "dirichlet" else 4)
    basis = BSplineBasis(T=T, n_ts=n_ts, degree=p_deg)
    grid = basis.recording_grid(substeps_per_spline=substeps)

    # Synthetic forward-simulator box sizing (not used by the blind inverse solver):
    # - Neumann: [-5.5, 5.5] x [-1.8, 0.0] gives physical bottom one-way travel time 1.284 > T=1.0
    #   (round-trip 2.57 > 2T) and side-to-R >= 3.16 > 2T.
    # - Dirichlet: the C^0 psi_0''(t) lifting term excites the P2 consistent-mass optical dispersion
    #   branch (v_g^opt ~ 1.5-1.65 c), which can reach y=-1.8 before t=T and leak into Stage 0
    #   harmonic functionals (~2.6% error on x_2). Deepening/widening the synthetic forward box to
    #   [-6.5, 6.5] x [-2.8, 0.0] (physical bottom travel time 1.75 > 1.65 T) with R=(-5.5, 5.5)
    #   prevents artificial finite-box boundary leakage on [0, T].
    if bc_type == "dirichlet":
        x_bounds = (-6.5, 6.5)
        y_bounds = (-2.8, 0.0)
        receiver_x = (-5.5, 5.5)
    else:
        x_bounds = (-5.5, 5.5)
        y_bounds = (-1.8, 0.0)
        receiver_x = (-4.5, 4.5)
    gamma_x = (-3.0, 3.0)

    h_scale_eff = float(args.h_scale) if args.h_scale is not None else (0.085 if bc_type == "dirichlet" else 0.11)
    epp_eff = (
        float(args.elements_per_panel)
        if args.elements_per_panel is not None
        else (2.5 if (bc_type == "dirichlet" and flux_mode != "variational") else (2.0 if bc_type == "dirichlet" else 0.0))
    )
    h_suffix = f"_h{int(round(1000 * h_scale_eff)):03d}" if abs(h_scale_eff - 0.11) > 1e-6 else ""
    epp_suffix = f"_b{epp_eff:g}" if (epp_eff > 0.0 and flux_mode == "variational") else ""

    is_disc = args.acquisition_mode == "discrete_receivers"
    archive_name = (
        f"wavespeed_halfspace_nondiv_discrete{bc_suffix}{deg_suffix}{nint_suffix}{h_suffix}{epp_suffix}{flux_suffix}.h5"
        if is_disc
        else f"wavespeed_halfspace_nondiv_galerkin{bc_suffix}{deg_suffix}{nint_suffix}{h_suffix}{epp_suffix}.h5"
    )
    archive_path = args.output_dir / archive_name

    gamma_curve = LineSegmentCurve(start=(gamma_x[0], 0.0), end=(gamma_x[1], 0.0), outward_normal_vec=(0.0, 1.0))
    gb = GeometricBoundaryBasis(gamma_curve, n_panels=72, degree=1)  # h_x = 6/72 = 0.0833, n_xs = 73 (71 H01)
    bdy_ref = None
    if epp_eff > 0.0:
        R_ref_curve = LineSegmentCurve(
            start=(receiver_x[0], 0.0), end=(receiver_x[1], 0.0), outward_normal_vec=(0.0, 1.0)
        )
        ref_pts = DiscreteReceiverArray.uniform(
            R_ref_curve, n_receivers=int(round(40.0 * (receiver_x[1] - receiver_x[0]))), quadrature="gauss_panel"
        ).coords
        bdy_ref = BoundaryRefinementSpec.from_panel_width(
            ref_pts, gb.h_panel, elements_per_panel=epp_eff, transition_width=0.35
        )

    h_min_eff = 0.025 if (bc_type == "dirichlet" and (h_scale_eff < 0.10 or epp_eff > 0.0)) else 0.055
    h_max_eff = 0.13 if h_scale_eff <= 0.09 else 0.16
    mesh_fn = partial(
        create_adapted_rectangle_with_active_top_2d,
        x_bounds=x_bounds,
        y_bounds=y_bounds,
        gamma_x=gamma_x,
        receiver_x=receiver_x,
        c_func=c_fn,
        h_scale=h_scale_eff,
        h_min=h_min_eff,
        h_max=h_max_eff,
        mesh_order=1,
        boundary_refinement=bdy_ref,
    )
    tc = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T)
    sc = SolverConfig(degree=2)

    if archive_path.exists() and not args.force_record:
        print(f"[Stage 3] Loading archived non-divergence traces ({bc_type}) from {archive_path} ...", flush=True)
        ds = TraceDataset.load(archive_path)
        if is_disc:
            space = ds.control_basis if ds.control_basis is not None else (gb.with_zero_endpoints() if bc_type == "dirichlet" else gb)
        else:
            fac = WaveSolverWorkerFactory(
                mesh_factory=mesh_fn,
                time_config=tc,
                solver_config=sc,
                c=c_fn,
                gamma_tags=1,
                acquisition_mode="exact_galerkin",
                control_degree=1,
                pde_form="non_divergence",
                bc_type=bc_type,  # type: ignore[arg-type]
                record_normal_flux=(bc_type == "neumann"),
                receiver_aperture_tags=(1, 3),
                normal_flux_mode="galerkin",
            )
            ad, space = fac()
            ad.close()
    else:
        print(
            f"[Stage 3] Recording non-divergence half-space traces (bc={bc_type}, {args.acquisition_mode}, "
            f"R={receiver_x}, n_workers={args.workers}) -> {archive_path} ...",
            flush=True,
        )
        rec_ov = (
            max(12.0, round(10.0 * epp_eff))
            if (bc_type == "dirichlet" and flux_mode != "variational")
            else 4.0
        )
        ext_rec_R = None
        if bc_type == "dirichlet" and flux_mode != "variational":
            R_curve = LineSegmentCurve(
                start=(receiver_x[0], 0.0),
                end=(receiver_x[1], 0.0),
                outward_normal_vec=(0.0, 1.0),
            )
            n_rec_R = int(round((rec_ov / gb.h_panel) * (receiver_x[1] - receiver_x[0])))
            if n_rec_R % 2 == 1:
                n_rec_R += 1
            ext_rec_R = DiscreteReceiverArray.uniform(
                R_curve, n_receivers=n_rec_R, quadrature="gauss_panel"
            )
        fac = WaveSolverWorkerFactory(
            mesh_factory=mesh_fn,
            time_config=tc,
            solver_config=sc,
            c=c_fn,
            gamma_tags=1,
            acquisition_mode=args.acquisition_mode,
            geom_basis=gb if is_disc else None,
            receiver_oversampling=rec_ov,
            receiver_quadrature="gauss_panel",
            control_degree=1,
            pde_form="non_divergence",
            bc_type=bc_type,  # type: ignore[arg-type]
            record_normal_flux=(bc_type == "neumann"),
            receiver_aperture_tags=(1, 3),
            extended_receivers=ext_rec_R,
            normal_flux_mode="galerkin",
            dirichlet_flux_mode=flux_mode,  # type: ignore[arg-type]
        )
        ds = record_response_tensor(
            basis,
            grid,
            worker_factory=fac,
            n_workers=args.workers,
            store_receiver_traces=(
                is_disc and (bc_type == "neumann" or flux_mode != "variational")
            ),
            archive_path=archive_path,
        )
        ad_chk, sp_chk = fac()
        try:
            funcs_chk = build_harmonic_functionals(sp_chk, ds, quadrature="auto", prefer_path="auto")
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
            f"[Temporal] Re-interpreted traces with right_unclamped={ds.right_unclamped} "
            f"(N_ts={ds.n_ts}, min_active_tau={ds.basis.min_active_tau:.4f})",
            flush=True,
        )

    if args.noise_rel > 0.0:
        ds, noise_res = inject_dataset_noise(ds, noise_level_rel=args.noise_rel, seed=args.noise_seed)
        print(f"[Noise] Injected rel={args.noise_rel:.2e} (sigma_D={noise_res.sigma_abs:.3e})", flush=True)

    rec_rep = check_discrete_reciprocity(ds.D)
    conn = assemble_connecting_matrix(ds.D, ds.basis, ds.grid, quadrature="auto")
    beta_t_eff = 0.0
    beta_x_eff = 0.0
    if args.reg_norm == "h1":
        if hasattr(space, "h_panel"):
            h_x_ctrl = float(space.h_panel)
        else:
            pts_b = np.asarray(space.dof_coords[:, :2], dtype=np.float64)
            dists_b = np.linalg.norm(pts_b[:, None, :] - pts_b[None, :, :], axis=2)
            h_x_ctrl = float(np.median(np.sort(dists_b, axis=1)[:, 1]))
        # Dimensionally consistent boundary-only H^1 rule ([beta_x] = L^2):
        # beta_t = 0 preserves sharp temporal wave caps (width 4-5 dt_s), while
        # beta_x = (2 * h_x)^2 suppresses spatial checkerboard/optical-branch modes on Gamma.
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
    # Order-0 (non-compact) D-to-N control operators require relative regularization
    # (~1% of boundary-measured lambda_max), floored by boundary reciprocity noise and SPD floor.
    if alpha_arg is not None:
        alpha_cfg = alpha_arg
    elif bc_type == "dirichlet":
        alpha_cfg = 0.01 * gs.lambda_max
    else:
        alpha_cfg = 8e-5
    alpha_eff = max(alpha_cfg, 2.5 * gs.spd_alpha_floor, 1.2 * op_noise.delta_op if args.noise_rel > 0.0 else 0.0)
    reg_desc = f"H1(bt={beta_t_eff:.3g},bx={beta_x_eff:.3g})" if args.reg_norm == "h1" else "L2"
    print(
        f"[Diagnostics] N_xs={space.n_xs}, N_ts={ds.n_ts}, N={conn.size:,}, reg={reg_desc}, "
        f"lmax={gs.lambda_max:.3f}, rec={rec_rep.max_rel_error:.3e}, asym={conn.asymmetry_rel:.3e}, "
        f"spd_floor={gs.spd_alpha_floor:.3e}, delta_op={op_noise.delta_op:.3e}, "
        f"alpha_used={alpha_eff:.3e} (rel={alpha_eff / max(gs.lambda_max, 1e-15):.2e})",
        flush=True,
    )

    funcs = build_harmonic_functionals(space, ds, quadrature="auto", prefer_path="auto")

    # Independent finer eikonal oracle on [-3.5, 3.5] x [-1.2, 0.0] for exact geodesic reference
    ref_bundle = create_adapted_rectangle_with_active_top_2d(
        x_bounds=(-3.5, 3.5),
        y_bounds=(-1.2, 0.0),
        gamma_x=(-3.0, 3.0),
        c_func=c_fn,
        h_scale=0.075,
        h_min=0.035,
        h_max=0.11,
        comm=MPI.COMM_SELF,
        mesh_order=1,
    )
    oracle_ref = FEniCSxEikonalOracle(
        ref_bundle.mesh,
        c=c_fn,
        facet_tags=ref_bundle.facet_tags,
        gamma_tags=1,
        eikonal_degree=2,
    )

    try:
        if args.distance_mode == "first_arrival":
            fa = pick_boundary_distances_from_traces(
                ds.D,
                ds.grid.times,
                ds.dof_coords,
                ds.dt_s,
                G_x=ds.G_x if ds.G_x is not None else space.G_x,
                U_rec=ds.U_rec,
                receiver_coords=ds.receiver_coords,
                bc_type=ds.bc_type,
                spline_degree=ds.spline_degree,
            )
            dist_provider = make_first_arrival_provider(fa)
            print(
                f"[Distance] Data-driven first-arrival picker (t_cal={fa.t_calibration:.4f}, "
                f"sigma_est={fa.sigma_est:.3e})",
                flush=True,
            )
        else:
            dist_provider = oracle_boundary_distance_provider(oracle_ref)
            print("[Distance] Reference eikonal oracle provider (verification mode)", flush=True)

        # Select control nodes in y_1 in [-1.5, 1.5] sorted left-to-right
        all_xy = np.asarray(space.dof_coords[:, :2], dtype=np.float64)
        in_win = (all_xy[:, 0] >= -1.5 - 1e-9) & (all_xy[:, 0] <= 1.5 + 1e-9)
        y_cand = all_xy[in_win]
        y_coords = y_cand[np.argsort(y_cand[:, 0])]

        s_min = max(0.05, ds.basis.min_active_tau)
        n_s_grid = max(16, int(round((0.65 - s_min) / 0.025)) + 1)
        s_grid = np.linspace(s_min, 0.65, n_s_grid)
        h = float(h_mult) * ds.dt_s

        print(
            f"[Inversion] Reconstructing Phi_{{c,h}} on {y_coords.shape[0]}x{s_grid.size} grid "
            f"(h={h:.4f}, alpha={alpha_eff:.3e}, workers={args.workers}) ...",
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
            h=h,
            alpha=alpha_eff,
            solver="direct",
            n_workers=args.workers,
        )
        ws = recover_wave_speed(
            ct,
            lam=args.lam,
            anchor_boundary=True,
            mask_jacobian_folds=True,
            periodic_y=False,
            weight_by_volume=bool(args.robust_spline),
            discrepancy_guard=bool(args.robust_spline),
        )

        phi_exact, before_cut = _trace_halfspace_geodesics(oracle_ref, y_coords, ct.s_eff, c_fn)

        both = ct.valid_mask & before_cut
        phi_rmse = float(np.sqrt(np.mean(np.sum((ct.coords[both] - phi_exact[both]) ** 2, axis=1))))
        ws_both = ws.valid_mask & before_cut
        pts_rec = ws.coords[ws_both]
        c_true_vals = c_fn(np.vstack([pts_rec[:, 0], pts_rec[:, 1], np.zeros(pts_rec.shape[0])]))
        c_rmse = float(np.sqrt(np.mean((ws.c_hat[ws_both] - c_true_vals) ** 2)))
        c_rel = c_rmse / float(np.sqrt(np.mean(c_true_vals**2)))
        print(
            f"[Stage 3 Summary] valid={int(np.sum(ws.valid_mask))}/{ws.valid_mask.size} "
            f"(folds_masked={ws.spline_params['n_folds_masked']}), "
            f"pre-cut Phi RMSE={phi_rmse:.4f}, c RMSE={c_rmse:.4f} (rel={100*c_rel:.2f}%), "
            f"total_time={time.perf_counter() - t_start:.1f}s",
            flush=True,
        )

        reg_sfx = "_h1" if args.reg_norm == "h1" else ""
        spl_sfx = "_wspl" if args.robust_spline else ""
        unc_sfx = f"_u{ds.right_unclamped}" if ds.right_unclamped > 0 else ""
        noise_sfx = "" if args.noise_rel == 0.0 else f"_noise{args.noise_rel:.0e}".replace("-", "m")
        suffix = f"{bc_suffix}{deg_suffix}{nint_suffix}{h_suffix}{epp_suffix}{flux_suffix}{reg_sfx}{spl_sfx}{unc_sfx}{noise_sfx}"
        deg_tag = f", p={ds.spline_degree}" if ds.spline_degree != 3 else ""
        unc_tag = f", r={ds.right_unclamped}" if ds.right_unclamped > 0 else ""
        flux_tag = f", {flux_mode}" if flux_mode != "variational" else ""
        reg_tag = f", H1(bt={beta_t_eff:.3g},bx={beta_x_eff:.3g})" if args.reg_norm == "h1" else ""
        spl_tag = ", w-spline" if args.robust_spline else ""
        title_tag = (
            f"{bc_type}{deg_tag}{unc_tag}{flux_tag}{reg_tag}{spl_tag}, {args.distance_mode}, noise={args.noise_rel:.0e}"
            if args.noise_rel > 0
            else f"{bc_type}{deg_tag}{unc_tag}{flux_tag}{reg_tag}{spl_tag}, {args.distance_mode}, clean"
        )
        _plot_halfspace_results(args.output_dir, suffix, ct, ws, phi_exact, before_cut, c_fn, title_tag)
        print(f"[Saved] Plots written to {args.output_dir}/wavespeed_halfspace_*{suffix}.png", flush=True)
    finally:
        oracle_ref.close()


if __name__ == "__main__":
    main()
