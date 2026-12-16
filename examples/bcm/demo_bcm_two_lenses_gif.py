"""Animate the BC control wave solving (K_tilde + alpha G) f = b in a two-lens inhomogeneous disk.

Domain: Curved P2 unit disk with active quarter-circle arc Gamma = {(cos t, sin t) : t in [0, pi/2]}
and two off-center Gaussian acoustic lenses of different effective diameters and opposite contrasts:
  - Wide high-velocity lens: center (-0.25, +0.35), sigma = 0.24, amplitude = +0.75 (c_max ~ 1.75)
  - Narrow low-velocity lens: center (+0.30, -0.25), sigma = 0.16, amplitude = -0.50 (c_min ~ 0.50)

Uses variable-c adaptive Gmsh meshing (h(x) ~ h_scale * c(x)) and solves the 2D eikonal equation
|grad d_c| = 1/c(x) via Fast Sweeping to overlay the exact warped geodesic domain of influence
M_c(T) = {x in Omega : d_c(x, Gamma) <= T} and live expanding wavefront d_c(x, Gamma) = t.

Saves ``outputs/bcm_control_wave_two_lenses.gif`` and ``outputs/bcm_control_wave_two_lenses_snapshots.png``.
"""

from __future__ import annotations

import argparse
from functools import partial
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib.collections import LineCollection
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from mpi4py import MPI
import numpy as np
from PIL import Image

from bcm import (
    BoundaryControlSpace,
    CubicBSplineBasis,
    GaussianLensSpeed,
    TraceDataset,
    WaveSolverWorkerFactory,
    assemble_connecting_matrix,
    build_spacetime_gram,
    build_volume_rhs,
    check_discrete_reciprocity,
    compute_support_mask,
    create_adapted_disk_with_arc_2d,
    record_response_tensor,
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

    fig.suptitle(
        "Variable-Speed Two-Lens Adapted Curved P2 Mesh (Wide Fast Lens vs. Narrow Slow Lens)",
        fontsize=12,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved mesh:  {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-lens inhomogeneous curved disk BC control wave GIF")
    parser.add_argument("--T", type=float, default=1.05, help="Control time horizon T")
    parser.add_argument("--n-ts", type=int, default=102, help="Number of temporal cubic B-splines")
    parser.add_argument("--substeps", type=int, default=6, help="Recording substeps per dt_s")
    parser.add_argument("--h-scale", type=float, default=0.055, help="Variable-c mesh h_scale")
    parser.add_argument("--control-degree", type=int, default=2, help="Spatial boundary control degree")
    parser.add_argument("--alpha", type=float, default=1e-6, help="Tikhonov regularization parameter")
    parser.add_argument("--tau", type=float, default=None, help="Optional partial support constraint tau <= T")
    parser.add_argument("--workers", type=int, default=14, help="Single-core subprocess workers")
    parser.add_argument("--fps", type=int, default=18, help="GIF frames per second")
    parser.add_argument("--n-levels", type=int, default=33, help="Fixed number of clamped wave color contour levels")
    parser.add_argument("--n-frames", type=int, default=96, help="Frames across [0, T]")
    parser.add_argument("--hold-frames", type=int, default=20, help="Paused frames at t = T")
    parser.add_argument("--h5", type=Path, default=Path("outputs/bcm_disk_two_lenses_traces.h5"))
    parser.add_argument("--output-gif", type=Path, default=Path("outputs/bcm_control_wave_two_lenses.gif"))
    parser.add_argument("--output-strip", type=Path, default=Path("outputs/bcm_control_wave_two_lenses_snapshots.png"))
    parser.add_argument("--output-mesh", type=Path, default=Path("outputs/bcm_two_lenses_mesh.png"))
    parser.add_argument("--mesh-only", action="store_true", help="Only plot the adapted curved mesh and exit")
    args = parser.parse_args()

    c_func = TWO_LENS_SPEED
    h_min = 0.025
    h_max = 0.095

    if args.mesh_only:
        basis_tmp = CubicBSplineBasis(T=args.T, n_ts=args.n_ts)
        grid_tmp = basis_tmp.recording_grid(substeps_per_spline=args.substeps)
        bundle_m = create_adapted_disk_with_arc_2d(
            c_func=c_func,
            h_scale=args.h_scale,
            h_min=h_min,
            h_max=h_max,
            mesh_order=2,
            comm=MPI.COMM_SELF,
        )
        from wave_solver.sources import create_lagrange_space

        V_m = create_lagrange_space(bundle_m.mesh, 2)
        cs_m = BoundaryControlSpace.from_domain(
            bundle_m.mesh, V_m, facet_tags=bundle_m.facet_tags, gamma_tags=1, control_degree=args.control_degree
        )
        plot_two_lens_mesh(bundle_m, V_m, c_func, grid_tmp.dt_r, args.output_mesh, n_xs=cs_m.n_xs)
        return

    # 1. Load archived traces or record via 14 single-core workers
    if args.h5.exists():
        print(f"Loading archived traces from {args.h5} ...", flush=True)
        ds = TraceDataset.load(args.h5)
        h_scale = float(ds.metadata.get("h_scale", args.h_scale))
        control_degree = int(ds.metadata.get("control_degree", args.control_degree))
    else:
        print(
            f"Recording variable-c two-lens disk traces (h_scale={args.h_scale}, ctrl_deg={args.control_degree}, "
            f"T={args.T}, n_ts={args.n_ts}, substeps={args.substeps}, workers={args.workers}) ...",
            flush=True,
        )
        h_scale = float(args.h_scale)
        control_degree = int(args.control_degree)
        basis_rec = CubicBSplineBasis(T=args.T, n_ts=args.n_ts)
        grid_rec = basis_rec.recording_grid(substeps_per_spline=args.substeps)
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
            control_degree=control_degree,
        )
        ds = record_response_tensor(
            basis_rec,
            grid_rec,
            worker_factory=factory,
            n_workers=args.workers,
            archive_path=args.h5,
            metadata={
                "geometry": "unit_disk_p2_quarter_arc_two_lenses",
                "method": "suzuki4",
                "h_scale": h_scale,
                "control_degree": control_degree,
            },
        )
        print(
            f"Recorded D of shape {ds.D.shape} ({ds.D.nbytes / 1e6:.2f} MB) "
            f"in {ds.metadata['record_wall_time']:.2f}s -> {args.h5}",
            flush=True,
        )

    recip = check_discrete_reciprocity(ds.D)
    print(f"Discrete reciprocity max rel err: {recip.max_rel_error:.3e}", flush=True)

    basis = ds.basis
    grid = ds.grid
    T = basis.T

    # 2. Compute exact eikonal travel-time field d_c(x, Gamma)
    print("Solving 2D eikonal equation for exact geodesic domain of influence M_c(T) ...", flush=True)
    GX, GY, C_grid, U_eik, inside_grid = solve_eikonal_disk_quarter_arc(c_func, radius=1.0, n_grid=301)
    h_grid = float(GX[0, 1] - GX[0, 0])

    # 3. Rebuild matching adapted curved P2 mesh & WaveSolver
    bundle = create_adapted_disk_with_arc_2d(
        c_func=c_func,
        h_scale=h_scale,
        h_min=h_min,
        h_max=h_max,
        mesh_order=2,
        comm=MPI.COMM_SELF,
    )
    problem = WaveProblem(mesh=bundle.mesh, c=c_func)
    time_cfg = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=T, n_steps=grid.n_tr_T - 1)
    solver_cfg = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    with WaveSolver(problem, time_cfg, solver_cfg) as solver:
        solver.assemble()
        cs = BoundaryControlSpace.from_domain(
            bundle.mesh, solver.V, facet_tags=bundle.facet_tags, gamma_tags=1, control_degree=control_degree
        )
        assert cs.n_xs == ds.n_xs, f"Mesh DOF mismatch ({cs.n_xs} vs {ds.n_xs})."
        plot_two_lens_mesh(bundle, solver.V, c_func, grid.dt_r, args.output_mesh, n_xs=cs.n_xs)

        conn = assemble_connecting_matrix(ds.D, basis, grid, quadrature="simpson")
        print(
            f"Assembled K_tilde ({conn.size}x{conn.size}) in {conn.assembly_time:.2f}s, "
            f"asymmetry={conn.asymmetry_rel:.3e}",
            flush=True,
        )
        G = build_spacetime_gram(basis.gram_matrix(), cs.G_x)
        b = build_volume_rhs(basis, cs.b_x)

        if args.tau is None:
            active = np.arange(conn.size, dtype=np.int64)
            tau_eff = T
        else:
            active = compute_support_mask(basis, cs, tau=float(args.tau))
            tau_eff = float(args.tau)

        ctrl_res = solve_control_problem(
            conn.K_tilde,
            G,
            b,
            active_indices=active,
            alpha=args.alpha,
            n_ts=basis.n_ts,
            n_xs=cs.n_xs,
            solver="direct",
        )
        exact_area = float(np.sum(inside_grid & (U_eik <= tau_eff)) * h_grid * h_grid)
        print(
            f"Solved control (direct Cholesky): alpha={args.alpha:.1e}, active={active.size}/{conn.size}, "
            f"solve={ctrl_res.solve_time:.2f}s, rel_res={ctrl_res.rel_residual:.2e}",
            flush=True,
        )
        print(
            f"Recovered Euclidean area m_hat = {ctrl_res.volume_estimate:.6f} "
            f"(exact |M_c({tau_eff:.2f})| = {exact_area:.6f}, "
            f"rel err = {100*abs(ctrl_res.volume_estimate - exact_area)/exact_area:.3f}%)",
            flush=True,
        )

        # 4. Run forward wave driven by f_alpha on [0, T]
        F_mat = ctrl_res.f_full
        CT = cs.C.T.tocsr()
        n_owned = solver.V.dofmap.index_map.size_local
        n_steps_T = grid.n_tr_T - 1
        rec_every = max(1, round(n_steps_T / max(1, args.n_frames)))

        times_rec: list[float] = []
        snaps_rec: list[np.ndarray] = []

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

        for ax_s, idx_f in zip(axes_s[1:], strip_indices):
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
        fig_s.suptitle(
            rf"Two-Lens Variable-Speed BC Wave Solving $(\tilde{{K}} + \alpha G)f_\alpha = b$ "
            rf"($\alpha={args.alpha:.0e}$, $\hat{{m}}={ctrl_res.volume_estimate:.4f}$ vs. exact $|M_c|={exact_area:.4f}$)",
            fontsize=11.5,
        )
        args.output_strip.parent.mkdir(parents=True, exist_ok=True)
        fig_s.savefig(args.output_strip, dpi=150, bbox_inches="tight")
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
        title_field = ax_field.set_title(r"$u^{f_\alpha}(t, x)$   |   $t = 0.00 / %.2f$" % T, fontsize=11)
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
            rf"Boundary Control ($\hat{{m}}={ctrl_res.volume_estimate:.4f}$, exact ${exact_area:.4f}$)",
            fontsize=9.5,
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
        save_fixed_palette_gif(all_frames, args.output_gif, fps=args.fps)

        print(
            f"Saved GIF:   {args.output_gif} ({args.output_gif.stat().st_size / 1e6:.2f} MB, "
            f"{len(all_frames)} frames, {n_levels} fixed levels, global palette)"
        )
        print(f"Saved strip: {args.output_strip}")


if __name__ == "__main__":
    main()
