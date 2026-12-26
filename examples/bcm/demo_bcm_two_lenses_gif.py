"""Animate the BC control wave solving (K_tilde + alpha G) f = b in a two-lens inhomogeneous disk.

Domain: Curved P2 unit disk with active quarter-circle arc Gamma = {(cos t, sin t) : t in [0, pi/2]}
and two off-center Gaussian acoustic lenses of different effective diameters and opposite contrasts:
  - Wide high-velocity lens: center (-0.25, +0.35), sigma = 0.24, amplitude = +0.75 (c_max ~ 1.75)
  - Narrow low-velocity lens: center (+0.30, -0.25), sigma = 0.16, amplitude = -0.50 (c_min ~ 0.50)

Uses variable-c adaptive Gmsh meshing (h(x) ~ h_scale * c(x)) and solves the 2D eikonal equation
|grad d_c| = 1/c(x) via Fast Sweeping to overlay the exact warped geodesic domain of influence
M_c(T) = {x in Omega : d_c(x, Gamma) <= T} and live expanding wavefront d_c(x, Gamma) = t.

Saves ``outputs/bcm_control_wave_two_lenses.gif`` and ``outputs/bcm_control_wave_two_lenses_snapshots.png``
(or ``*_tier3.*`` when invoked with ``--tier tier3``).
"""

from __future__ import annotations

import argparse
from functools import partial
import math
from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")

from matplotlib.collections import LineCollection
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from mpi4py import MPI
import numpy as np
from PIL import Image

from bcm import (
    AlphaSelectionResult,
    BoundaryControlSpace,
    CircularArcCurve,
    BSplineBasis,
    GaussianLensSpeed,
    GeometricAcquisitionSpace,
    GeometricBoundaryBasis,
    TraceDataset,
    WaveSolverWorkerFactory,
    assemble_connecting_matrix,
    assemble_dirichlet_prolongation,
    assemble_geometric_source_matrix,
    build_spacetime_gram,
    build_spacetime_sobolev_gram,
    build_volume_rhs_from_dataset,
    check_discrete_reciprocity,
    check_generalized_spectrum,
    compute_support_mask,
    create_adapted_disk_with_arc_2d,
    estimate_operator_noise_norm,
    inject_dataset_noise,
    record_response_tensor,
    select_regularization_parameter,
    solve_control_problem,
)
from wave_solver import SolverConfig, TimeStepperConfig, WaveProblem, WaveSolver, compute_cfl_diagnostics
from wave_solver.visualization import _build_subtriangulation_and_eval_matrix


TWO_LENS_SPEED = GaussianLensSpeed(
    c0=1.0,
    lenses=(
        (-0.25, 0.35, 0.24, +0.75),  # wide high-velocity lens (c_max ~ 1.75)
        (0.30, -0.25, 0.16, -0.50),  # narrow low-velocity lens (c_min ~ 0.50)
    ),
)

TIER_PRESETS: dict[str, dict[str, object]] = {
    "baseline": {
        "n_ts": 102,
        "substeps": 6,
        "h_scale": 0.055,
        "h_min": 0.025,
        "h_max": 0.095,
        "control_degree": 2,
        "alpha": 1e-6,
        "solver": "direct",
        "eikonal_grid": 301,
        "h5": Path("outputs/bcm_disk_two_lenses_traces.h5"),
        "output_gif": Path("outputs/bcm_control_wave_two_lenses.gif"),
        "output_strip": Path("outputs/bcm_control_wave_two_lenses_snapshots.png"),
        "output_mesh": Path("outputs/bcm_two_lenses_mesh.png"),
    },
    "tier3": {
        "n_ts": 137,
        "substeps": 6,
        "h_scale": 0.04,
        "h_min": 0.018,
        "h_max": 0.075,
        "control_degree": 2,
        "alpha": 1e-7,
        "solver": "direct",
        "eikonal_grid": 401,
        "h5": Path("outputs/bcm_disk_two_lenses_tier3_traces.h5"),
        "output_gif": Path("outputs/bcm_control_wave_two_lenses_tier3.gif"),
        "output_strip": Path("outputs/bcm_control_wave_two_lenses_tier3_snapshots.png"),
        "output_mesh": Path("outputs/bcm_two_lenses_tier3_mesh.png"),
    },
}


def solve_eikonal_disk_quarter_arc(
    c_func: GaussianLensSpeed,
    radius: float = 1.0,
    n_grid: int = 301,
    n_sweeps: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve ``|grad d_c| = 1/c(x)`` on the unit disk with ``d_c = 0`` on the Q1 quarter-circle arc.

    Returns ``(X, Y, C_grid, U_grid, inside_mask)`` where ``U_grid`` is ``np.nan`` outside the disk.
    """
    xs = np.linspace(-radius, radius, n_grid, dtype=np.float64)
    h = float(xs[1] - xs[0])
    X, Y = np.meshgrid(xs, xs)
    R = np.hypot(X, Y)
    inside = R <= radius + 1e-9

    pts3 = np.vstack([X.ravel(), Y.ravel(), np.zeros(n_grid * n_grid, dtype=np.float64)])
    C = c_func(pts3).reshape(n_grid, n_grid)
    S = 1.0 / C

    on_arc = (X >= -h) & (Y >= -h) & (np.abs(R - radius) <= 1.2 * h)
    U = np.full((n_grid, n_grid), 1e6, dtype=np.float64)
    U[on_arc] = np.maximum(0.0, radius - R[on_arc]) / C[on_arc]

    # 2D Godunov upwind Fast Sweeping Method
    sweep_orders = (
        (range(n_grid), range(n_grid)),
        (range(n_grid - 1, -1, -1), range(n_grid)),
        (range(n_grid - 1, -1, -1), range(n_grid - 1, -1, -1)),
        (range(n_grid), range(n_grid - 1, -1, -1)),
    )
    for _ in range(n_sweeps):
        for i_rng, j_rng in sweep_orders:
            for i in i_rng:
                for j in j_rng:
                    if not inside[i, j] or on_arc[i, j]:
                        continue
                    ax = min(U[i - 1, j] if i > 0 else 1e6, U[i + 1, j] if i < n_grid - 1 else 1e6)
                    ay = min(U[i, j - 1] if j > 0 else 1e6, U[i, j + 1] if j < n_grid - 1 else 1e6)
                    a, b = (ax, ay) if ax <= ay else (ay, ax)
                    f = S[i, j] * h
                    if a + f <= b:
                        u_new = a + f
                    else:
                        disc = max(0.0, 2.0 * f * f - (a - b) ** 2)
                        u_new = 0.5 * (a + b + math.sqrt(disc))
                    if u_new < U[i, j]:
                        U[i, j] = u_new

    U_masked = np.where(inside, U, np.nan)
    C_masked = np.where(inside, C, np.nan)
    return X, Y, C_masked, U_masked, inside


def save_fixed_palette_gif(
    frames_rgb: list[Image.Image],
    out_path: Path,
    fps: int,
    n_palette_samples: int = 12,
) -> None:
    """Save RGB frames to a GIF using ONE shared global 256-color palette (zero frame flicker)."""
    if not frames_rgb:
        raise ValueError("frames_rgb must be non-empty.")
    sample_idx = np.unique(np.linspace(0, len(frames_rgb) - 1, min(n_palette_samples, len(frames_rgb))).round().astype(int))
    w, h = frames_rgb[0].size
    composite = Image.new("RGB", (w, h * len(sample_idx)))
    for row, idx in enumerate(sample_idx):
        composite.paste(frames_rgb[int(idx)], (0, row * h))
    global_pal = composite.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
    q_frames = [fr.quantize(palette=global_pal, dither=Image.Dither.NONE) for fr in frames_rgb]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(10, round(1000.0 / float(fps)))
    q_frames[0].save(
        out_path,
        save_all=True,
        append_images=q_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )


def plot_two_lens_mesh(
    bundle: object,
    V: object,
    c_func: GaussianLensSpeed,
    dt_r: float,
    out_path: Path,
    n_xs: int | None = None,
    tier_label: str | None = None,
) -> None:
    """Plot the variable-c adapted curved P2 mesh, local element size h_K, and local CFL."""
    mesh = bundle.mesh  # type: ignore[attr-defined]
    diag = compute_cfl_diagnostics(mesh, c_func, dt=dt_r, degree=2)
    tri, _, _, edge_segments = _build_subtriangulation_and_eval_matrix(mesh, V, subdivide=2)

    n_cells = mesh.topology.index_map(2).size_local
    n_dofs = V.dofmap.index_map.size_local  # type: ignore[attr-defined]
    sub_per_cell = 4  # subdivide=2 -> 4 sub-triangles per curved P2 cell
    c_cell_rep = np.repeat(diag.cell_speeds, sub_per_cell)
    h_cell_rep = np.repeat(diag.cell_sizes, sub_per_cell)
    cfl_cell_rep = np.repeat(diag.local_cfl, sub_per_cell)

    theta_c = np.linspace(0.0, 2.0 * math.pi, 240)
    theta_arc = np.linspace(0.0, 0.5 * math.pi, 80)

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.0), dpi=150)

    # Panel 1: Curved P2 mesh overlaid on wave speed c(x)
    ax = axes[0]
    tpc0 = ax.tripcolor(tri, facecolors=c_cell_rep, shading="flat", cmap="coolwarm", vmin=0.45, vmax=1.80)
    ax.add_collection(LineCollection(edge_segments, colors="k", linewidths=0.35, alpha=0.65))
    ax.plot(np.cos(theta_c), np.sin(theta_c), "k-", linewidth=1.1)
    ax.plot(np.cos(theta_arc), np.sin(theta_arc), color="#1a9850", linewidth=3.0, label=r"Active $\Gamma$ (Q1 arc)")
    ax.set_aspect("equal")
    ax.set_xlim(-1.06, 1.06)
    ax.set_ylim(-1.06, 1.06)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_title(rf"Adapted Curved P2 Mesh on $c(x)$ ({n_cells:,} cells)", fontsize=10.5)
    ax.legend(loc="lower left", fontsize=8, framealpha=0.92)
    cb0 = fig.colorbar(tpc0, ax=ax, fraction=0.046, pad=0.04)
    cb0.set_label("$c(x)$")

    # Panel 2: Local element size h_K
    ax = axes[1]
    tpc1 = ax.tripcolor(tri, facecolors=h_cell_rep, shading="flat", cmap="viridis")
    ax.add_collection(LineCollection(edge_segments, colors="k", linewidths=0.2, alpha=0.35))
    ax.plot(np.cos(theta_c), np.sin(theta_c), "k-", linewidth=1.0)
    ax.plot(np.cos(theta_arc), np.sin(theta_arc), color="#1a9850", linewidth=2.6)
    ax.set_aspect("equal")
    ax.set_xlim(-1.06, 1.06)
    ax.set_ylim(-1.06, 1.06)
    ax.set_xlabel("$x$")
    ax.set_yticks([])
    ax.set_title(rf"Element Size $h_K \propto c(x)$ ($h \in [{diag.cell_sizes.min():.3f}, {diag.cell_sizes.max():.3f}]$)", fontsize=10.5)
    cb1 = fig.colorbar(tpc1, ax=ax, fraction=0.046, pad=0.04)
    cb1.set_label("$h_K$")

    # Panel 3: Local CFL c_K * dt_r / h_K
    ax = axes[2]
    tpc2 = ax.tripcolor(tri, facecolors=cfl_cell_rep, shading="flat", cmap="magma")
    ax.plot(np.cos(theta_c), np.sin(theta_c), "k-", linewidth=1.0)
    ax.plot(np.cos(theta_arc), np.sin(theta_arc), color="#1a9850", linewidth=2.6)
    ax.set_aspect("equal")
    ax.set_xlim(-1.06, 1.06)
    ax.set_ylim(-1.06, 1.06)
    ax.set_xlabel("$x$")
    ax.set_yticks([])
    ax.set_title(rf"Local CFL $c_K \Delta t_r / h_K$ (max/min = {diag.uniformity_ratio:.2f})", fontsize=10.5)
    cb2 = fig.colorbar(tpc2, ax=ax, fraction=0.046, pad=0.04)
    cb2.set_label(r"$c_K \Delta t_r / h_K$")

    stats = (
        f"P2 curved triangles: {n_cells:,}\n"
        f"FEM DOFs: {n_dofs:,}\n"
        + (f"P2 arc DOFs (N_xs): {n_xs}\n" if n_xs is not None else "")
        + f"c range: [{diag.cell_speeds.min():.2f}, {diag.cell_speeds.max():.2f}]\n"
        f"h_K ratio: {diag.cell_sizes.max() / diag.cell_sizes.min():.2f}x\n"
        f"CFL max/min: {diag.uniformity_ratio:.2f}x"
    )
    ax.text(
        0.03,
        0.03,
        stats,
        transform=ax.transAxes,
        va="bottom",
        ha="left",
        fontsize=8,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.88, edgecolor="0.4"),
    )

    tier_suffix = f" ({tier_label})" if tier_label else ""
    fig.suptitle(
        f"Variable-Speed Two-Lens Adapted Curved P2 Mesh{tier_suffix} (Wide Fast Lens vs. Narrow Slow Lens)",
        fontsize=12,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved mesh:  {out_path}")


def plot_alpha_selection_diagnostics(
    sel: AlphaSelectionResult,
    out_path: Path,
    tier_label: str | None = None,
    acquisition_mode: str = "discrete_receivers",
    trace_noise_rel: float = 0.0,
) -> None:
    """Plot 3-panel ground-truth-free diagnostics for principled Tikhonov alpha selection."""
    valid = np.isfinite(sel.solution_norms) & np.isfinite(sel.residual_norms)
    alphas = sel.alphas[valid]
    etas = sel.solution_norms[valid]
    rhos = sel.residual_norms[valid]
    kappas = sel.curvatures[valid]
    q_scores = sel.quasi_opt_scores[valid]
    vols = sel.volume_estimates[valid]
    idx_star = int(np.argmin(np.abs(alphas - sel.alpha)))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6), dpi=150)

    # Panel 1: Log-log L-curve (rho vs. eta)
    ax = axes[0]
    ax.loglog(rhos, etas, "o-", color="#1f77b4", linewidth=1.6, markersize=4.5, label="Evaluated $\\alpha$")
    ax.loglog(
        [rhos[idx_star]],
        [etas[idx_star]],
        "*",
        color="tab:red",
        markersize=13,
        zorder=5,
        label=rf"Selected $\alpha^*={sel.alpha:.2e}$",
    )
    ax.set_xlabel(r"Normal-Eq. Residual $\rho(\alpha) = \|\tilde{K}f_\alpha - b\|_{G^{-1}}$")
    ax.set_ylabel(r"Control Norm $\eta(\alpha) = \|f_\alpha\|_G$")
    ax.set_title("L-Curve (Log-Log)")
    ax.grid(True, which="both", alpha=0.28)
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel 2: Analytical L-curve curvature & normalized quasi-optimality
    ax = axes[1]
    l1 = ax.semilogx(alphas, kappas, "o-", color="#1f77b4", linewidth=1.6, markersize=4.0, label=r"Curvature $\kappa(\alpha)$")
    ax.axvline(sel.alpha, color="tab:red", linestyle="--", linewidth=1.4)
    ax.set_xlabel(r"Regularization $\alpha$")
    ax.set_ylabel(r"L-Curve Curvature $\kappa(\alpha)$", color="#1f77b4")
    ax.tick_params(axis="y", labelcolor="#1f77b4")
    ax.grid(True, which="both", alpha=0.25)

    ax_r = ax.twinx()
    l2 = ax_r.semilogx(
        alphas,
        q_scores,
        "s--",
        color="#d95f02",
        linewidth=1.5,
        markersize=3.8,
        label=r"Quasi-Opt. $Q_{\mathrm{rel}}(\alpha)$",
    )
    ax_r.set_ylabel(r"$Q_{\mathrm{rel}}(\alpha) = \|\alpha\,\partial_\alpha f_\alpha\|_G / \|f_\alpha\|_G$", color="#d95f02")
    ax_r.tick_params(axis="y", labelcolor="#d95f02")
    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], loc="best", fontsize=8.2)
    ax.set_title(r"Analytical $\kappa(\alpha)$ & Quasi-Optimality")

    # Panel 3: Relative Morozov discrepancy & recovered volume stability
    ax = axes[2]
    rel_rho = rhos / max(sel.b_gram_inv_norm, 1e-30)
    ax.loglog(
        alphas,
        rel_rho,
        "o-",
        color="#2ca02c",
        linewidth=1.6,
        markersize=4.0,
        label=r"$\rho(\alpha) / \|b\|_{G^{-1}}$",
    )
    if sel.morozov_target is not None and sel.b_gram_inv_norm > 0.0:
        rel_tgt = sel.morozov_target / sel.b_gram_inv_norm
        ax.axhline(rel_tgt, color="k", linestyle=":", linewidth=1.3, label=rf"Morozov $\tau\delta_{{\mathrm{{rel}}}}={rel_tgt:.2e}$")
    ax.axvline(sel.alpha, color="tab:red", linestyle="--", linewidth=1.4)
    ax.set_xlabel(r"Regularization $\alpha$")
    ax.set_ylabel(r"Relative Discrepancy $\rho(\alpha) / \|b\|_{G^{-1}}$", color="#2ca02c")
    ax.tick_params(axis="y", labelcolor="#2ca02c")
    ax.grid(True, which="both", alpha=0.25)

    ax_v = ax.twinx()
    l4 = ax_v.semilogx(alphas, vols, "^:", color="#7570b3", linewidth=1.4, markersize=4.0, label=r"$\hat{m}(\alpha) = f_\alpha^T b$")
    ax_v.set_ylabel(r"Recovered Area $\hat{m}(\alpha)$", color="#7570b3")
    ax_v.tick_params(axis="y", labelcolor="#7570b3")
    lines3 = list(ax.get_lines()) + l4
    labels3 = [ln.get_label() for ln in lines3 if not str(ln.get_label()).startswith("_")]
    valid_lines3 = [ln for ln in lines3 if not str(ln.get_label()).startswith("_")]
    ax.legend(valid_lines3, labels3, loc="lower right", fontsize=8.0)
    ax.set_title(r"Morozov Discrepancy & $\hat{m}(\alpha)$")

    method_pretty = {
        "l_curve": "L-Curve",
        "quasi_optimality": "Quasi-Optimality",
        "morozov": "Morozov Discrepancy",
        "operator_floor": "Operator-Noise Floor",
        "generalized_discrepancy": "Generalized Discrepancy",
    }.get(sel.method, sel.method)
    tier_suffix = f" [{tier_label}]" if tier_label else ""
    mode_desc = "discrete receivers" if acquisition_mode == "discrete_receivers" else "exact Galerkin"
    noise_desc = "noise-free" if trace_noise_rel == 0.0 else rf"noise $\sigma_{{\mathrm{{rel}}}}={trace_noise_rel:.1e}$"
    fig.suptitle(
        rf"Principled $\alpha$-Selection{tier_suffix}: {method_pretty} ({mode_desc}, {noise_desc}, "
        rf"$\alpha^* = {sel.alpha:.3e}$, $\eta^* = {etas[idx_star]:.1f}$, $\hat{{m}}^* = {vols[idx_star]:.4f}$)",
        fontsize=11.0,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved alpha diagnostics: {out_path}")


def main() -> None:
    t_wall_start = time.perf_counter()
    parser = argparse.ArgumentParser(description="Two-lens inhomogeneous curved disk BC control wave GIF")
    parser.add_argument(
        "--tier",
        choices=("baseline", "tier3"),
        default="baseline",
        help="Resolution preset: 'baseline' (h_scale=0.055, N=6,018) or 'tier3' (h_scale=0.04, N=11,097)",
    )
    parser.add_argument("--T", type=float, default=1.05, help="Control time horizon T")
    parser.add_argument("--n-ts", type=int, default=None, help="Number of temporal B-splines")
    parser.add_argument(
        "--spline-degree",
        type=int,
        choices=(3, 4, 5),
        default=None,
        help="Temporal cardinal B-spline degree p (default: 5 for D-to-N, 3 for N-to-D).",
    )
    parser.add_argument("--substeps", type=int, default=None, help="Recording substeps per dt_s")
    parser.add_argument("--h-scale", type=float, default=None, help="Variable-c mesh h_scale")
    parser.add_argument("--h-min", type=float, default=None, help="Variable-c mesh minimum element size")
    parser.add_argument("--h-max", type=float, default=None, help="Variable-c mesh maximum element size")
    parser.add_argument("--control-degree", type=int, default=None, help="Spatial boundary control degree")
    parser.add_argument("--n-xs", type=int, default=None, help="Spatial control DOFs for geometric basis")
    parser.add_argument(
        "--bc-type",
        choices=("neumann", "dirichlet"),
        default="neumann",
        help="Boundary data type: 'neumann' (N-to-D, default) or 'dirichlet' (D-to-N)",
    )
    parser.add_argument(
        "--acquisition-mode",
        choices=("discrete_receivers", "exact_galerkin"),
        default="discrete_receivers",
        help="Boundary acquisition mode (default: discrete_receivers; exact_galerkin for verification)",
    )
    parser.add_argument("--receiver-oversampling", type=float, default=2.0, help="Discrete receiver oversampling ratio")
    parser.add_argument(
        "--trace-noise-rel",
        type=float,
        default=0.0,
        help="Relative Gaussian noise injected into D before inversion (0.0 = noise-free)",
    )
    parser.add_argument("--noise-seed", type=int, default=0, help="PRNG seed for trace noise")
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Fixed Tikhonov regularization parameter (implies --alpha-method fixed unless --alpha-method is also set)",
    )
    parser.add_argument(
        "--alpha-method",
        choices=("operator_floor", "generalized_discrepancy", "morozov", "l_curve", "quasi_optimality", "fixed"),
        default=None,
        help="Regularization selection rule (default: 'l_curve' floored by operator noise, or 'fixed' if --alpha is passed)",
    )
    parser.add_argument("--alpha-min", type=float, default=1e-9, help="Lower search bound for principled alpha selection")
    parser.add_argument("--alpha-max", type=float, default=1e-2, help="Upper search bound for principled alpha selection")
    parser.add_argument("--alpha-grid", type=int, default=13, help="Log-spaced alpha grid points for l_curve/quasi_optimality")
    parser.add_argument("--alpha-refine", type=int, default=3, help="Golden-section refinement steps for l_curve/quasi_optimality")
    parser.add_argument("--noise-level", type=float, default=None, help="Absolute discrepancy level delta for --alpha-method morozov")
    parser.add_argument(
        "--noise-level-rel",
        type=float,
        default=None,
        help="Relative discrepancy level delta / ||b||_{G^{-1}} for --alpha-method morozov (default 1e-4 if neither noise flag is set)",
    )
    parser.add_argument("--morozov-tau", type=float, default=1.05, help="Safety factor tau > 1 for Morozov discrepancy")
    parser.add_argument("--output-alpha-plot", type=Path, default=None, help="Output PNG path for alpha-selection diagnostic plot")
    parser.add_argument("--solver", choices=("direct", "cg"), default=None, help="Control linear solver")
    parser.add_argument("--eikonal-grid", type=int, default=None, help="Grid resolution for 2D eikonal reference")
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
    parser.add_argument("--beta-t", type=float, default=None, help="Temporal H^1 derivative weight (default 1e-4 for D-to-N h1, 0.0 for N-to-D).")
    parser.add_argument("--beta-x", type=float, default=None, help="Spatial H^1 derivative weight (default (2*h_x)^2 for --reg-norm h1).")
    parser.add_argument("--tau", type=float, default=None, help="Optional partial support constraint tau <= T")
    parser.add_argument("--workers", type=int, default=14, help="Single-core subprocess workers")
    parser.add_argument("--fps", type=int, default=18, help="GIF frames per second")
    parser.add_argument("--n-levels", type=int, default=33, help="Fixed number of clamped wave color contour levels")
    parser.add_argument("--n-frames", type=int, default=96, help="Frames across [0, T]")
    parser.add_argument("--hold-frames", type=int, default=20, help="Paused frames at t = T")
    parser.add_argument("--h5", type=Path, default=None)
    parser.add_argument("--output-gif", type=Path, default=None)
    parser.add_argument("--output-strip", type=Path, default=None)
    parser.add_argument("--output-mesh", type=Path, default=None)
    parser.add_argument("--mesh-only", action="store_true", help="Only plot the adapted curved mesh and exit")
    args = parser.parse_args()

    bc_type: str = args.bc_type
    if args.reg_norm is None:
        args.reg_norm = "h1" if bc_type == "dirichlet" else "l2"
    p_deg: int = (
        int(args.spline_degree)
        if args.spline_degree is not None
        else (5 if bc_type == "dirichlet" else 3)
    )
    r_unc_eff: int = (
        int(args.right_unclamped)
        if args.right_unclamped is not None
        else ((p_deg + 1) // 2 if bc_type == "dirichlet" else 0)
    )
    is_dton_refined = bc_type == "dirichlet"
    deg_suffix = f"_p{p_deg}" if p_deg != 3 else ""
    fine_suffix = "_fine" if is_dton_refined else ""
    bc_suffix = ("_dton" if bc_type == "dirichlet" else "") + deg_suffix + fine_suffix
    preset = TIER_PRESETS[args.tier]
    default_n_ts = (198 if args.tier == "tier3" else 148) if is_dton_refined else int(preset["n_ts"])  # type: ignore[arg-type]
    n_ts = int(args.n_ts) if args.n_ts is not None else default_n_ts
    substeps = (
        int(args.substeps)
        if args.substeps is not None
        else (10 if bc_type == "dirichlet" else int(preset["substeps"]))  # type: ignore[arg-type]
    )
    default_h_scale = (0.028 if args.tier == "tier3" else 0.038) if is_dton_refined else float(preset["h_scale"])  # type: ignore[arg-type]
    default_h_min = (0.013 if args.tier == "tier3" else 0.017) if is_dton_refined else float(preset["h_min"])  # type: ignore[arg-type]
    default_h_max = (0.052 if args.tier == "tier3" else 0.068) if is_dton_refined else float(preset["h_max"])  # type: ignore[arg-type]
    h_scale_cfg = float(args.h_scale) if args.h_scale is not None else default_h_scale
    h_min_cfg = float(args.h_min) if args.h_min is not None else default_h_min
    h_max_cfg = float(args.h_max) if args.h_max is not None else default_h_max
    control_degree_cfg = (
        int(args.control_degree) if args.control_degree is not None else int(preset["control_degree"])  # type: ignore[arg-type]
    )
    alpha = (
        float(args.alpha)
        if args.alpha is not None
        else (1e-3 if bc_type == "dirichlet" else float(preset["alpha"]))  # type: ignore[arg-type]
    )
    if args.alpha_method is not None:
        alpha_method = str(args.alpha_method)
    elif args.alpha is not None:
        alpha_method = "fixed"
    else:
        alpha_method = "l_curve"
    solver_name = str(args.solver) if args.solver is not None else str(preset["solver"])
    eikonal_grid = (
        int(args.eikonal_grid) if args.eikonal_grid is not None else int(preset["eikonal_grid"])  # type: ignore[arg-type]
    )
    is_disc = args.acquisition_mode == "discrete_receivers"
    if args.h5 is not None:
        h5_path = args.h5
    else:
        base_h5: Path = preset["h5"]  # type: ignore[assignment]
        stem_tag = ("_discrete" if is_disc else "") + bc_suffix + "_traces"
        h5_path = base_h5.with_name(base_h5.stem.replace("_traces", stem_tag) + base_h5.suffix)

    extra_sfx = (f"_u{r_unc_eff}" if r_unc_eff > 0 else "") + (
        "_h1" if args.reg_norm == "h1" else ""
    )

    def _with_out_suffix(p: Path) -> Path:
        sfx = bc_suffix + extra_sfx
        return p.with_name(p.stem + sfx + p.suffix) if sfx else p

    def _with_bc_suffix(p: Path) -> Path:
        return p.with_name(p.stem + bc_suffix + p.suffix) if bc_suffix else p

    output_gif: Path = (
        args.output_gif if args.output_gif is not None else _with_out_suffix(preset["output_gif"])  # type: ignore[arg-type]
    )
    output_strip: Path = (
        args.output_strip if args.output_strip is not None else _with_out_suffix(preset["output_strip"])  # type: ignore[arg-type]
    )
    output_mesh: Path = (
        args.output_mesh if args.output_mesh is not None else _with_bc_suffix(preset["output_mesh"])  # type: ignore[arg-type]
    )
    tier_label = "Tier 3" if args.tier == "tier3" else None
    default_n_xs = 81 if args.tier == "tier3" else 59
    n_xs_cfg = int(args.n_xs) if args.n_xs is not None else default_n_xs
    q1_arc = CircularArcCurve((0.0, 0.0), 1.0, 0.0, 0.5 * math.pi, closed=False)
    geom_basis_cfg = GeometricBoundaryBasis.uniform(q1_arc, n_xs=n_xs_cfg, degree=control_degree_cfg)

    c_func = TWO_LENS_SPEED

    if args.mesh_only:
        basis_tmp = BSplineBasis(T=args.T, n_ts=n_ts, degree=p_deg)
        grid_tmp = basis_tmp.recording_grid(substeps_per_spline=substeps)
        bundle_m = create_adapted_disk_with_arc_2d(
            c_func=c_func,
            h_scale=h_scale_cfg,
            h_min=h_min_cfg,
            h_max=h_max_cfg,
            mesh_order=2,
            comm=MPI.COMM_SELF,
        )
        from wave_solver.sources import create_lagrange_space

        V_m = create_lagrange_space(bundle_m.mesh, 2)
        cs_m = BoundaryControlSpace.from_domain(
            bundle_m.mesh, V_m, facet_tags=bundle_m.facet_tags, gamma_tags=1, control_degree=control_degree_cfg
        )
        plot_two_lens_mesh(
            bundle_m,
            V_m,
            c_func,
            grid_tmp.dt_r,
            output_mesh,
            n_xs=cs_m.n_xs,
            tier_label=tier_label,
        )
        return

    # 1. Load archived traces or record via single-core subprocess workers
    if h5_path.exists():
        print(f"Loading archived traces from {h5_path} ...", flush=True)
        ds = TraceDataset.load(h5_path)
        h_scale = float(ds.metadata.get("h_scale", h_scale_cfg))
        h_min = float(ds.metadata.get("h_min", h_min_cfg))
        h_max = float(ds.metadata.get("h_max", h_max_cfg))
        control_degree = int(ds.metadata.get("control_degree", control_degree_cfg))
    else:
        print(
            f"Recording variable-c two-lens disk traces (tier={args.tier}, mode={args.acquisition_mode}, "
            f"h_scale={h_scale_cfg}, h=[{h_min_cfg}, {h_max_cfg}], ctrl_deg={control_degree_cfg}, "
            f"T={args.T}, n_ts={n_ts}, substeps={substeps}, workers={args.workers}) ...",
            flush=True,
        )
        h_scale = h_scale_cfg
        h_min = h_min_cfg
        h_max = h_max_cfg
        control_degree = control_degree_cfg
        basis_rec = BSplineBasis(T=args.T, n_ts=n_ts, degree=p_deg)
        grid_rec = basis_rec.recording_grid(substeps_per_spline=substeps)
        r_tags = (1, 2) if bc_type == "dirichlet" else None
        if is_disc:
            dt_fem_rec = grid_rec.dt_r * 0.83  # non-commensurate
            factory = WaveSolverWorkerFactory(
                mesh_factory=partial(
                    create_adapted_disk_with_arc_2d,
                    c_func=c_func,
                    h_scale=h_scale,
                    h_min=h_min,
                    h_max=h_max,
                    mesh_order=2,
                ),
                time_config=TimeStepperConfig.suzuki4(dt=dt_fem_rec, t_end=2.0 * args.T + 2.0 * dt_fem_rec),
                solver_config=SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0),
                c=c_func,
                gamma_tags=1,
                acquisition_mode="discrete_receivers",
                geom_basis=geom_basis_cfg,
                receiver_oversampling=float(args.receiver_oversampling),
                bc_type=bc_type,  # type: ignore[arg-type]
                receiver_aperture_tags=r_tags,
            )
        else:
            factory = WaveSolverWorkerFactory(
                mesh_factory=partial(
                    create_adapted_disk_with_arc_2d,
                    c_func=c_func,
                    h_scale=h_scale,
                    h_min=h_min,
                    h_max=h_max,
                    mesh_order=2,
                ),
                time_config=TimeStepperConfig.suzuki4(dt=grid_rec.dt_r, t_end=2.0 * args.T, n_steps=grid_rec.n_tr - 1),
                solver_config=SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0),
                c=c_func,
                gamma_tags=1,
                acquisition_mode="exact_galerkin",
                control_degree=control_degree,
                bc_type=bc_type,  # type: ignore[arg-type]
                receiver_aperture_tags=r_tags,
            )
        ds = record_response_tensor(
            basis_rec,
            grid_rec,
            worker_factory=factory,
            n_workers=args.workers,
            store_receiver_traces=(is_disc and bc_type == "neumann"),
            archive_path=h5_path,
            metadata={
                "geometry": "unit_disk_p2_quarter_arc_two_lenses",
                "tier": args.tier,
                "method": "suzuki4",
                "h_scale": h_scale,
                "h_min": h_min,
                "h_max": h_max,
                "control_degree": control_degree,
            },
        )
        print(
            f"Recorded D of shape {ds.D.shape} ({ds.D.nbytes / 1e6:.2f} MB) "
            f"in {ds.metadata['record_wall_time']:.2f}s -> {h5_path}",
            flush=True,
        )

    if r_unc_eff != 0:
        ds = ds.with_right_unclamped(r_unc_eff)
        print(
            f"Temporal basis re-interpreted with right_unclamped={ds.right_unclamped} "
            f"(N_ts={ds.n_ts}, min_active_tau={ds.basis.min_active_tau:.4f})",
            flush=True,
        )

    ds_use, _ = inject_dataset_noise(ds, args.trace_noise_rel, seed=args.noise_seed)
    D_use = ds_use.D
    recip = check_discrete_reciprocity(D_use)
    print(
        f"Trace diagnostics (bc={ds.bc_type}, mode={ds.metadata.get('acquisition_mode', args.acquisition_mode)}, "
        f"trace_noise={args.trace_noise_rel:.1e}): reciprocity max rel err = {recip.max_rel_error:.3e}",
        flush=True,
    )

    basis = ds.basis
    grid = ds.grid
    T = basis.T

    # 2. Compute exact eikonal travel-time field d_c(x, Gamma) (evaluation only)
    print(
        f"Solving 2D eikonal equation ({eikonal_grid}x{eikonal_grid}) for exact geodesic domain of influence M_c(T) ...",
        flush=True,
    )
    GX, GY, C_grid, U_eik, inside_grid = solve_eikonal_disk_quarter_arc(c_func, radius=1.0, n_grid=eikonal_grid)
    h_grid = float(GX[0, 1] - GX[0, 0])

    # 3. Perform BC inversion purely from archived control basis (zero c(x) mesh rebuild in discrete_receivers mode!)
    inv_basis: Any
    if ds.control_basis is not None:
        inv_basis = ds.control_basis
    else:
        bundle_leg = create_adapted_disk_with_arc_2d(
            c_func=c_func, h_scale=h_scale, h_min=h_min, h_max=h_max, mesh_order=2, comm=MPI.COMM_SELF
        )
        from wave_solver.sources import create_lagrange_space

        V_leg = create_lagrange_space(bundle_leg.mesh, 2)
        inv_basis = BoundaryControlSpace.from_domain(
            bundle_leg.mesh,
            V_leg,
            facet_tags=bundle_leg.facet_tags,
            gamma_tags=1,
            control_degree=control_degree,
            zero_endpoints=(ds.bc_type == "dirichlet"),
        )
        assert inv_basis.n_xs == ds.n_xs, f"Mesh DOF mismatch ({inv_basis.n_xs} vs {ds.n_xs})."

    conn = assemble_connecting_matrix(D_use, basis, grid, quadrature="auto")
    if args.reg_norm == "h1":
        if hasattr(inv_basis, "h_panel"):
            h_x_ctrl = float(inv_basis.h_panel)
        else:
            pts_b = np.asarray(inv_basis.dof_coords[:, :2], dtype=np.float64)
            dists_b = np.linalg.norm(pts_b[:, None, :] - pts_b[None, :, :], axis=2)
            h_x_ctrl = float(np.median(np.sort(dists_b, axis=1)[:, 1]))
        beta_t_eff = (1e-4 if ds.bc_type == "dirichlet" else 0.0) if args.beta_t is None else float(args.beta_t)
        beta_x_eff = (2.0 * h_x_ctrl) ** 2 if args.beta_x is None else float(args.beta_x)
        G = build_spacetime_sobolev_gram(
            basis.gram_matrix(),
            inv_basis.G_x,
            basis.stiffness_matrix(),
            inv_basis.K_x,
            beta_t=beta_t_eff,
            beta_x=beta_x_eff,
        )
    else:
        G = build_spacetime_gram(basis.gram_matrix(), inv_basis.G_x)
    b = build_volume_rhs_from_dataset(ds_use, quadrature="auto")
    spec_g = check_generalized_spectrum(conn.K_tilde, G)
    est_op = estimate_operator_noise_norm(
        basis, grid, G, method="from_antisymmetric", D=D_use, n_draws=3, seed=5
    )
    gen_floor = max(float(args.morozov_tau) * est_op.delta_op, 1.2 * spec_g.spd_alpha_floor)
    print(
        f"Assembled K_tilde ({conn.size}x{conn.size}) in {conn.assembly_time:.2f}s, "
        f"asymmetry={conn.asymmetry_rel:.3e}, gen_lmin={spec_g.lambda_min:.3e}, "
        f"delta_op={est_op.delta_op:.3e}, alpha_floor={gen_floor:.3e}",
        flush=True,
    )

    if args.tau is None:
        active = np.arange(conn.size, dtype=np.int64)
        tau_eff = T
    else:
        active = compute_support_mask(basis, inv_basis, tau=float(args.tau))
        tau_eff = float(args.tau)

    if alpha_method == "fixed":
        ctrl_res = solve_control_problem(
            conn.K_tilde,
            G,
            b,
            active_indices=active,
            alpha=alpha,
            n_ts=basis.n_ts,
            n_xs=inv_basis.n_xs,
            solver=solver_name,
            preconditioner="gram_lu",
            rtol=1e-12,
            alpha_floor=spec_g.spd_alpha_floor,
        )
        alpha_sel: AlphaSelectionResult | None = None
    else:
        morozov_abs = args.noise_level
        morozov_rel = args.noise_level_rel
        if alpha_method == "morozov" and morozov_abs is None and morozov_rel is None:
            morozov_rel = 1e-4
            print(
                "Morozov: no --noise-level/--noise-level-rel provided; "
                "using default relative discrepancy --noise-level-rel=1e-4.",
                flush=True,
            )
        print(
            f"Selecting alpha via method={alpha_method!r} "
            f"over [{args.alpha_min:.1e}, {args.alpha_max:.1e}] (floor={gen_floor:.2e}) ...",
            flush=True,
        )
        alpha_sel = select_regularization_parameter(
            conn.K_tilde,
            G,
            b,
            active_indices=active,
            method=alpha_method,
            alpha_range=(args.alpha_min, args.alpha_max),
            n_grid=args.alpha_grid,
            refine_steps=args.alpha_refine,
            noise_level=morozov_abs,
            noise_level_rel=morozov_rel,
            operator_noise_norm=est_op.delta_op if alpha_method in ("operator_floor", "generalized_discrepancy") else None,
            alpha_floor=gen_floor if gen_floor > 0.0 else None,
            morozov_tau=args.morozov_tau,
            n_ts=basis.n_ts,
            n_xs=inv_basis.n_xs,
            solver=solver_name,
            preconditioner="gram_lu",
            rtol=1e-12,
        )
        alpha = alpha_sel.alpha
        ctrl_res = alpha_sel.control_result
        print(
            f"Selected alpha={alpha:.3e} via {alpha_method} in {alpha_sel.selection_time:.2f}s "
            f"({alpha_sel.alphas.size} probes, ||b||_Ginv={alpha_sel.b_gram_inv_norm:.4f})",
            flush=True,
        )
        if alpha_sel.alphas.size >= 3:
            default_alpha_plot = Path(
                f"outputs/bcm_two_lenses_{'tier3_' if args.tier == 'tier3' else ''}alpha_{alpha_method}{bc_suffix}.png"
            )
            alpha_plot_path = args.output_alpha_plot if args.output_alpha_plot is not None else default_alpha_plot
            plot_alpha_selection_diagnostics(
                alpha_sel,
                alpha_plot_path,
                tier_label=tier_label,
                acquisition_mode=str(ds.metadata.get("acquisition_mode", args.acquisition_mode)),
                trace_noise_rel=float(args.trace_noise_rel),
            )

    assert ctrl_res.converged, f"Control solve failed to converge (rel_res={ctrl_res.rel_residual:.2e})"
    exact_area = float(np.sum(inside_grid & (U_eik <= tau_eff)) * h_grid * h_grid)
    solver_desc = "direct Cholesky" if solver_name == "direct" else f"PCG ({ctrl_res.n_iters} iters)"
    print(
        f"Solved control ({solver_desc}, method={alpha_method}): alpha={alpha:.3e}, "
        f"active={active.size}/{conn.size}, solve={ctrl_res.solve_time:.2f}s, rel_res={ctrl_res.rel_residual:.2e}",
        flush=True,
    )
    print(
        f"Recovered Euclidean area m_hat = {ctrl_res.volume_estimate:.6f} "
        f"(exact |M_c({tau_eff:.2f})| = {exact_area:.6f}, "
        f"rel err = {100*abs(ctrl_res.volume_estimate - exact_area)/exact_area:.3f}%)",
        flush=True,
    )

    # 4. Replay recovered control wave on an INDEPENDENT finer curved P2 mesh (IC-1 replay fix!)
    h_rep = 0.75 * h_scale if ds.control_basis is not None else h_scale
    bundle = create_adapted_disk_with_arc_2d(
        c_func=c_func,
        h_scale=h_rep,
        h_min=0.75 * h_min if ds.control_basis is not None else h_min,
        h_max=0.75 * h_max if ds.control_basis is not None else h_max,
        mesh_order=2,
        comm=MPI.COMM_SELF,
    )
    problem = WaveProblem(mesh=bundle.mesh, c=c_func, bc_type=ds.bc_type)
    time_cfg = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=T, n_steps=grid.n_tr_T - 1)
    solver_cfg = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    with WaveSolver(problem, time_cfg, solver_cfg) as solver:
        solver.assemble()
        n_cells = bundle.mesh.topology.index_map(2).size_local
        n_fem = solver.V.dofmap.index_map.size_local
        if ds.control_basis is not None:
            cs: Any = ds.control_basis
            if ds.bc_type == "dirichlet":
                acq_rep = GeometricAcquisitionSpace.build(
                    bundle.mesh, solver.V, ds.control_basis, facet_tags=bundle.facet_tags, gamma_tags=1
                )
                blk_rep = solver.dirichlet_blocks
                assert blk_rep is not None
                P_replay = assemble_dirichlet_prolongation(
                    bundle.mesh, solver.V, acq_rep, blk_rep.boundary_dofs, facet_tags=bundle.facet_tags, gamma_tags=1
                )
                C_replay = None
            else:
                C_replay = assemble_geometric_source_matrix(
                    bundle.mesh, solver.V, ds.control_basis, facet_tags=bundle.facet_tags, gamma_tags=1
                )
                P_replay = None
        else:
            cs = BoundaryControlSpace.from_domain(
                bundle.mesh,
                solver.V,
                facet_tags=bundle.facet_tags,
                gamma_tags=1,
                control_degree=control_degree,
                zero_endpoints=(ds.bc_type == "dirichlet"),
            )
            if ds.bc_type == "dirichlet":
                blk_rep = solver.dirichlet_blocks
                assert blk_rep is not None
                P_replay = assemble_dirichlet_prolongation(
                    bundle.mesh, solver.V, cs, blk_rep.boundary_dofs, facet_tags=bundle.facet_tags, gamma_tags=1
                )
                C_replay = None
            else:
                C_replay = cs.C
                P_replay = None
        print(
            f"Replay mesh: cells={n_cells:,}, N_fem={n_fem:,}, N_xs={cs.n_xs}, "
            f"N_ts={basis.n_ts} (dt_s={basis.dt_s:.5f}), N={cs.n_xs * basis.n_ts:,}",
            flush=True,
        )
        plot_two_lens_mesh(
            bundle,
            solver.V,
            c_func,
            grid.dt_r,
            output_mesh,
            n_xs=cs.n_xs,
            tier_label=tier_label,
        )

        # 5. Run forward wave driven by f_alpha on [0, T]
        F_mat = ctrl_res.f_full
        n_owned = solver.V.dofmap.index_map.size_local
        n_steps_T = grid.n_tr_T - 1
        rec_every = max(1, round(n_steps_T / max(1, args.n_frames)))

        times_rec: list[float] = []
        snaps_rec: list[np.ndarray] = []

        if ds.bc_type == "dirichlet":
            blk_r = solver.dirichlet_blocks
            assert blk_r is not None and P_replay is not None
            I_dofs = blk_r.interior_dofs
            B_dofs = blk_r.boundary_dofs
            n_I = int(I_dofs.size)
            K_IB = blk_r.K_IB
            M_IB = blk_r.M_IB

            def _rhs_fn(t_val: float, out_vec: object) -> bool:
                idx0, vals0 = basis.eval_active(t_val)
                idx2, vals2 = basis.eval_active_d2(t_val)
                if idx0.size == 0 and idx2.size == 0:
                    return False
                f_I = np.zeros(n_I, dtype=np.float64)
                if idx0.size > 0:
                    f_I -= K_IB @ (P_replay @ (vals0 @ F_mat[idx0, :]))
                if idx2.size > 0 and M_IB is not None:
                    f_I -= M_IB @ (P_replay @ (vals2 @ F_mat[idx2, :]))
                with out_vec.localForm() as loc:  # type: ignore[attr-defined]
                    loc.set(0.0)
                    loc.array[I_dofs] = f_I
                return True

            def _on_record(_rec_idx: int, t_val: float, u_owned: np.ndarray) -> None:
                snap = u_owned.astype(np.float64, copy=True)
                idx0, vals0 = basis.eval_active(t_val)
                if idx0.size > 0:
                    snap[B_dofs] = P_replay @ (vals0 @ F_mat[idx0, :])
                times_rec.append(float(t_val))
                snaps_rec.append(snap)
        else:
            assert C_replay is not None
            CT = C_replay.T.tocsr()

            def _rhs_fn(t_val: float, out_vec: object) -> bool:
                idx, vals = basis.eval_active(t_val)
                if idx.size == 0:
                    return False
                spatial_w = vals @ F_mat[idx, :]
                rhs_arr = CT @ spatial_w
                with out_vec.localForm() as loc:  # type: ignore[attr-defined]
                    loc.array[:n_owned] = rhs_arr
                return True

            def _on_record(_rec_idx: int, t_val: float, u_owned: np.ndarray) -> None:
                times_rec.append(float(t_val))
                snaps_rec.append(u_owned.astype(np.float64, copy=True))

        u_final = solver.solve_with_rhs_callable(
            rhs_fn=_rhs_fn,
            n_steps=n_steps_T,
            record_every=rec_every,
            on_record=_on_record,
            return_final_u=True,
            zero_initial_conditions=True,
        )
        assert u_final is not None
        if ds.bc_type == "dirichlet":
            idx0_T, vals0_T = basis.eval_active(T)
            if idx0_T.size > 0:
                u_final = u_final.astype(np.float64, copy=True)
                u_final[B_dofs] = P_replay @ (vals0_T @ F_mat[idx0_T, :])
        if abs(times_rec[-1] - T) > 1e-12:
            times_rec.append(T)
            snaps_rec.append(u_final)

        times_arr = np.asarray(times_rec, dtype=np.float64)
        snaps_arr = np.vstack(snaps_rec)
        print(f"Final state u^f(T): min={u_final.min():.4f}, max={u_final.max():.4f}", flush=True)

        # 5. Precompute curved P2 sub-triangulation
        tri, phi_fe, dofmap_cells, _ = _build_subtriangulation_and_eval_matrix(
            bundle.mesh, solver.V, subdivide=2
        )
        sub_frames = np.empty((snaps_arr.shape[0], tri.x.shape[0]), dtype=np.float64)
        for k in range(snaps_arr.shape[0]):
            sub_frames[k] = (snaps_arr[k][dofmap_cells] @ phi_fe.T).ravel()

        # Boundary control mean waveform
        t_dense = np.linspace(0.0, T, 401)
        B_dense = basis.eval_matrix(t_dense)
        f_bar_t = ((F_mat @ cs.b_x) / cs.measure) @ B_dense

        vmax_wave = float(np.percentile(np.abs(sub_frames), 99.5))
        vmax = max(1.4, min(2.2, math.ceil(vmax_wave * 10.0) / 10.0))
        vmin = -vmax
        n_levels = int(args.n_levels)
        levels = np.linspace(vmin, vmax, n_levels + 1)
        wave_cmap = plt.get_cmap("RdBu_r")
        wave_norm = mcolors.BoundaryNorm(levels, ncolors=wave_cmap.N, clip=True)

        # Clamped discrete levels for wave-speed panel as well
        c_levels = np.linspace(0.45, 1.80, 28)
        c_cmap = plt.get_cmap("coolwarm")
        c_norm = mcolors.BoundaryNorm(c_levels, ncolors=c_cmap.N, clip=True)

        theta_c = np.linspace(0.0, 2.0 * math.pi, 240)
        theta_arc = np.linspace(0.0, 0.5 * math.pi, 80)

        # FWHM circles for both lenses: r_fwhm = sigma * sqrt(2 * ln 2)
        fwhm_scale = math.sqrt(2.0 * math.log(2.0))
        fast_cx, fast_cy, fast_sig, _ = c_func.lenses[0]
        slow_cx, slow_cy, slow_sig, _ = c_func.lenses[1]
        r_fast = fast_sig * fwhm_scale
        r_slow = slow_sig * fwhm_scale

        def _draw_lens_outlines(ax_d: plt.Axes, show_legend: bool = False) -> None:
            ax_d.plot(np.cos(theta_c), np.sin(theta_c), "k-", linewidth=1.1)
            ax_d.plot(
                np.cos(theta_arc),
                np.sin(theta_arc),
                color="#1a9850",
                linewidth=3.2,
                label=r"Active $\Gamma$ (Q1 arc)" if show_legend else None,
            )
            ax_d.plot(
                fast_cx + r_fast * np.cos(theta_c),
                fast_cy + r_fast * np.sin(theta_c),
                color="#d95f02",
                linestyle=":",
                linewidth=1.6,
                label=r"Fast lens ($c_{\max}=1.75$, wide)" if show_legend else None,
            )
            ax_d.plot(
                slow_cx + r_slow * np.cos(theta_c),
                slow_cy + r_slow * np.sin(theta_c),
                color="#1f78b4",
                linestyle=":",
                linewidth=1.6,
                label=r"Slow lens ($c_{\min}=0.50$, narrow)" if show_legend else None,
            )
            ax_d.contour(GX, GY, U_eik, levels=[tau_eff], colors="k", linestyles="--", linewidths=1.3)
            if show_legend:
                ax_d.plot([], [], "k--", linewidth=1.3, label=rf"$\partial M_c({tau_eff:.2f})$ (eikonal)")
                ax_d.legend(loc="lower left", fontsize=7.6, framealpha=0.92)

        # 6. Static 7-panel strip: wave speed c(x) + 6 wave snapshots
        strip_indices = np.linspace(0, len(times_arr) - 1, 6).round().astype(int)
        fig_s, axes_s = plt.subplots(1, 7, figsize=(18.5, 3.3))

        ax0 = axes_s[0]
        pcm_c = ax0.contourf(GX, GY, C_grid, levels=c_levels, cmap=c_cmap, norm=c_norm, extend="both")
        _draw_lens_outlines(ax0, show_legend=False)
        ax0.set_aspect("equal")
        ax0.set_xlim(-1.06, 1.06)
        ax0.set_ylim(-1.06, 1.06)
        ax0.set_xticks([])
        ax0.set_yticks([])
        ax0.set_title(r"Wave speed $c(x)$", fontsize=10)
        cb0 = fig_s.colorbar(pcm_c, ax=ax0, fraction=0.046, pad=0.03)
        cb0.ax.tick_params(labelsize=7)

        for ax_s, idx_f in zip(axes_s[1:], strip_indices, strict=True):
            tpc = ax_s.tricontourf(
                tri, sub_frames[idx_f], levels=levels, cmap=wave_cmap, norm=wave_norm, extend="both"
            )
            _draw_lens_outlines(ax_s, show_legend=False)
            ax_s.set_aspect("equal")
            ax_s.set_xlim(-1.06, 1.06)
            ax_s.set_ylim(-1.06, 1.06)
            ax_s.set_xticks([])
            ax_s.set_yticks([])
            ax_s.set_title(f"$t = {times_arr[idx_f]:.2f}$", fontsize=10)

        cbar_s = fig_s.colorbar(tpc, ax=axes_s[1:], fraction=0.016, pad=0.018)
        cbar_s.set_label(r"$u^{f_\alpha}(t, x)$")
        tier_tag = f" [{tier_label}]" if tier_label else ""
        method_tag = f"{alpha_method}, " if alpha_method != "fixed" else ""
        mode_desc = "discrete receivers" if ds.control_basis is not None else "exact Galerkin"
        noise_desc = "noise-free" if args.trace_noise_rel == 0.0 else rf"noise $\sigma_{{\mathrm{{rel}}}}={args.trace_noise_rel:.1e}$"
        fig_s.suptitle(
            rf"Two-Lens Variable-Speed BC Wave{tier_tag} ({mode_desc}, {noise_desc}) "
            rf"({method_tag}$\alpha={alpha:.2e}$, $\hat{{m}}={ctrl_res.volume_estimate:.4f}$ vs. exact $|M_c|={exact_area:.4f}$)",
            fontsize=11.0,
        )
        output_strip.parent.mkdir(parents=True, exist_ok=True)
        fig_s.savefig(output_strip, dpi=150, bbox_inches="tight")
        plt.close(fig_s)

        # 7. Animated GIF with clamped contour levels & single shared global 256-color palette
        frame_order = list(range(len(times_arr))) + [len(times_arr) - 1] * max(0, args.hold_frames)

        fig = plt.figure(figsize=(12.2, 5.8), dpi=120)
        gs = fig.add_gridspec(2, 2, width_ratios=[1.30, 1.0], height_ratios=[1.25, 0.75], wspace=0.38, hspace=0.40)
        ax_field = fig.add_subplot(gs[:, 0])
        ax_speed = fig.add_subplot(gs[0, 1])
        ax_ctrl = fig.add_subplot(gs[1, 1])

        cf_holder: list[object] = [
            ax_field.tricontourf(
                tri, sub_frames[0], levels=levels, cmap=wave_cmap, norm=wave_norm, extend="both", zorder=1
            )
        ]
        _draw_lens_outlines(ax_field, show_legend=True)
        ax_field.set_aspect("equal")
        ax_field.set_xlim(-1.06, 1.06)
        ax_field.set_ylim(-1.06, 1.06)
        ax_field.set_xlabel("$x$")
        ax_field.set_ylabel("$y$")
        title_field = ax_field.set_title(rf"$u^{{f_\alpha}}(t, x)$   |   $t = 0.00 / {T:.2f}$", fontsize=11)
        sm_u = plt.cm.ScalarMappable(cmap=wave_cmap, norm=wave_norm)
        sm_u.set_array([])
        cbar_u = fig.colorbar(sm_u, ax=ax_field, fraction=0.046, pad=0.04, extend="both")
        cbar_u.set_label(r"$u^{f_\alpha}(t, x)$")
        cbar_u.ax.axhline(1.0, color="k", linestyle="--", linewidth=1.1)

        # Top-right: Wave speed map c(x) + live geodesic front d_c(x, Gamma) = t
        pcm_sp = ax_speed.contourf(GX, GY, C_grid, levels=c_levels, cmap=c_cmap, norm=c_norm, extend="both")
        ax_speed.plot(np.cos(theta_c), np.sin(theta_c), "k-", linewidth=1.0)
        ax_speed.plot(np.cos(theta_arc), np.sin(theta_arc), color="#1a9850", linewidth=2.6)
        ax_speed.contour(GX, GY, U_eik, levels=[tau_eff], colors="k", linestyles="--", linewidths=1.1)
        ax_speed.text(fast_cx, fast_cy, "fast\n1.75", ha="center", va="center", fontsize=7.5, color="k", fontweight="bold")
        ax_speed.text(slow_cx, slow_cy, "slow\n0.50", ha="center", va="center", fontsize=7.5, color="w", fontweight="bold")
        ax_speed.set_aspect("equal")
        ax_speed.set_xlim(-1.06, 1.06)
        ax_speed.set_ylim(-1.06, 1.06)
        ax_speed.set_xticks([])
        ax_speed.set_yticks([])
        ax_speed.set_title(r"Speed $c(x)$ & Live Wavefront $d_c(x,\Gamma)=t$", fontsize=9.8)
        cbar_c = fig.colorbar(pcm_sp, ax=ax_speed, fraction=0.046, pad=0.04)
        cbar_c.set_label("$c(x)$", fontsize=8.5)

        live_front_holder: list[object] = []

        # Bottom-right: Mean boundary flux control
        ax_ctrl.plot(t_dense, f_bar_t, color="#2ca02c", linewidth=1.5, label=r"Mean flux $\bar{f}_\alpha(t)$")
        ax_ctrl.axhline(0.0, color="0.5", linewidth=0.8)
        cursor_line = ax_ctrl.axvline(0.0, color="tab:red", linewidth=1.6)
        ax_ctrl.set_xlim(0.0, T)
        f_lo = min(-0.2, float(np.min(f_bar_t)) * 1.15)
        f_hi = max(0.5, float(np.max(f_bar_t)) * 1.15)
        ax_ctrl.set_ylim(f_lo, f_hi)
        ax_ctrl.set_xlabel("Time $t$")
        ax_ctrl.set_ylabel(r"$\bar{f}_\alpha(t)$")
        ax_ctrl.set_title(
            rf"Boundary Control ({mode_desc}, {noise_desc}, $\hat{{m}}={ctrl_res.volume_estimate:.4f}$, exact ${exact_area:.4f}$)",
            fontsize=8.8,
        )
        ax_ctrl.grid(True, alpha=0.3)
        ax_ctrl.legend(loc="upper right", fontsize=8)

        rendered_unique: dict[int, Image.Image] = {}
        for k in range(len(times_arr)):
            t_cur = times_arr[k]
            while cf_holder:
                cf_holder.pop().remove()  # type: ignore[attr-defined]
            cf_holder.append(
                ax_field.tricontourf(
                    tri, sub_frames[k], levels=levels, cmap=wave_cmap, norm=wave_norm, extend="both", zorder=1
                )
            )
            cursor_line.set_xdata([t_cur, t_cur])

            while live_front_holder:
                live_front_holder.pop().remove()  # type: ignore[attr-defined]
            if 0.02 < t_cur < T - 1e-6:
                cs_live = ax_speed.contour(GX, GY, U_eik, levels=[t_cur], colors="yellow", linewidths=1.8)
                live_front_holder.append(cs_live)

            suffix = "  [target reached]" if k == len(times_arr) - 1 else ""
            title_field.set_text(rf"$u^{{f_\alpha}}(t, x)$   |   $t = {t_cur:.2f} / {T:.2f}${suffix}")
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())
            rendered_unique[k] = Image.fromarray(rgba[:, :, :3].copy())
        plt.close(fig)

        all_frames = [rendered_unique[k] for k in frame_order]
        save_fixed_palette_gif(all_frames, output_gif, fps=args.fps)

        total_wall = time.perf_counter() - t_wall_start
        print(
            f"Saved GIF:   {output_gif} ({output_gif.stat().st_size / 1e6:.2f} MB, "
            f"{len(all_frames)} frames, {n_levels} fixed levels, global palette)"
        )
        print(f"Saved strip: {output_strip}")
        print(f"Total wall time: {total_wall:.2f}s ({total_wall / 60.0:.2f} min)", flush=True)


if __name__ == "__main__":
    main()
