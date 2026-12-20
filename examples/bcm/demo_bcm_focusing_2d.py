"""Demonstrate KKLO artificial point source wave focusing with dual-field (u and du/dt) plots.

Synthesizes a boundary Neumann control f in H_0^1((0, T); L^2(Gamma)) purely from the
Neumann-to-Dirichlet trace tensor D such that at t = T:
    (u^f(., T), d_t u^f(., T)) ~ (0, delta_{x_hat}),
and for t > T (with f = 0), u^f radiates outward from x_hat as the 2D Green's function.

Supports two velocity models (``--scenario disk | two-lenses``) and two resolution presets
(``--tier baseline | tier3``):
  - ``disk``: constant speed c(x, y) = 1.0 on the curved P2 unit disk.
  - ``two-lenses``: opposite-contrast Gaussian lenses c(x, y) in [0.50, 1.75] on a variable-c
    adapted curved P2 unit disk (wide fast lens at (-0.25, +0.35), narrow slow lens at (+0.30, -0.25)).
  - ``baseline``: P1 boundary basis (48x52 = 2,496 DOFs, h_scale = 0.14).
  - ``tier3``: P2 boundary basis (96x107 = 10,272 DOFs, h_scale = 0.055, direct Cholesky, 14 workers).

Both scenarios use full-boundary horizon T = 2.2 (> diam_c(Omega) ~ 2.0) for exact dual-field
controllability, discrete-receiver acquisition (Simpson quadrature, non-commensurate dt_fem),
and independent finer curved P2 replay meshes over t in [0, t_end].
"""

from __future__ import annotations

import argparse
from functools import partial
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

from dolfinx import fem
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from mpi4py import MPI
import numpy as np
from PIL import Image
import scipy.linalg

from bcm import (
    BoundaryControlSpace,
    CircularArcCurve,
    CubicBSplineBasis,
    GaussianLensSpeed,
    GeometricBoundaryBasis,
    TraceDataset,
    WaveSolverForwardAdapter,
    WaveSolverWorkerFactory,
    assemble_connecting_matrix,
    assemble_energy_matrix,
    assemble_focusing_gram,
    assemble_geometric_source_matrix,
    build_focusing_temporal_space,
    build_metric_free_cap_indices,
    build_spacetime_gram,
    build_volume_rhs,
    check_discrete_reciprocity,
    check_generalized_spectrum,
    inject_trace_noise,
    make_two_lens_speed,
    record_response_tensor,
    solve_focusing_source,
    synthesize_boundary_response,
)
from wave_solver import (
    SolverConfig,
    TimeStepperConfig,
    WaveProblem,
    WaveSolver,
    create_adapted_disk_2d,
    evaluate_on_points,
)
from wave_solver.visualization import _build_subtriangulation_and_eval_matrix


PRESETS: dict[tuple[str, str], dict[str, Any]] = {
    ("disk", "baseline"): {
        "T": 2.2,
        "n_ts": 52,
        "substeps": 6,
        "h_scale": 0.14,
        "h_min": 1e-3,
        "h_max": 1.0,
        "control_degree": 1,
        "n_xs": 48,
        "z_angle_deg": 0.0,
        "t_hat": 0.40,
        "h_splines": 2.0,
        "gamma_radius": 0.15,
        "alpha": 1e-3,
        "beta": 1e-4,
        "solver": "cg",
        "workers": 4,
        "subdivide": 3,
        "h5": Path("outputs/bcm_focusing_disk_discrete_traces.h5"),
        "output_strip": Path("outputs/bcm_focusing_snapshots.png"),
        "output_diag": Path("outputs/bcm_focusing_diagnostics.png"),
        "output_gif": Path("outputs/bcm_focusing_disk.gif"),
    },
    ("disk", "tier3"): {
        "T": 2.2,
        "n_ts": 107,
        "substeps": 6,
        "h_scale": 0.055,
        "h_min": 0.025,
        "h_max": 0.095,
        "control_degree": 2,
        "n_xs": 96,
        "z_angle_deg": 0.0,
        "t_hat": 0.40,
        "h_splines": 2.0,
        "gamma_radius": 0.09,
        "alpha": 1e-4,
        "beta": 2e-4,
        "solver": "direct",
        "workers": 14,
        "subdivide": 2,
        "h5": Path("outputs/bcm_focusing_disk_tier3_discrete_traces.h5"),
        "output_strip": Path("outputs/bcm_focusing_disk_tier3_snapshots.png"),
        "output_diag": Path("outputs/bcm_focusing_disk_tier3_diagnostics.png"),
        "output_gif": Path("outputs/bcm_focusing_disk_tier3.gif"),
    },
    ("two-lenses", "baseline"): {
        "T": 2.2,
        "n_ts": 52,
        "substeps": 6,
        "h_scale": 0.12,
        "h_min": 0.04,
        "h_max": 0.20,
        "control_degree": 1,
        "n_xs": 48,
        "z_angle_deg": 45.0,
        "t_hat": 0.55,
        "h_splines": 2.0,
        "gamma_radius": 0.15,
        "alpha": 1e-3,
        "beta": 1e-4,
        "solver": "cg",
        "workers": 4,
        "subdivide": 3,
        "h5": Path("outputs/bcm_focusing_two_lenses_discrete_traces.h5"),
        "output_strip": Path("outputs/bcm_focusing_two_lenses_snapshots.png"),
        "output_diag": Path("outputs/bcm_focusing_two_lenses_diagnostics.png"),
        "output_gif": Path("outputs/bcm_focusing_two_lenses.gif"),
    },
    ("two-lenses", "tier3"): {
        "T": 2.2,
        "n_ts": 107,
        "substeps": 6,
        "h_scale": 0.055,
        "h_min": 0.025,
        "h_max": 0.095,
        "control_degree": 2,
        "n_xs": 96,
        "z_angle_deg": 45.0,
        "t_hat": 0.55,
        "h_splines": 2.0,
        "gamma_radius": 0.09,
        "alpha": 1e-4,
        "beta": 2e-4,
        "solver": "direct",
        "workers": 14,
        "subdivide": 2,
        "h5": Path("outputs/bcm_focusing_two_lenses_tier3_discrete_traces.h5"),
        "output_strip": Path("outputs/bcm_focusing_two_lenses_tier3_snapshots.png"),
        "output_diag": Path("outputs/bcm_focusing_two_lenses_tier3_diagnostics.png"),
        "output_gif": Path("outputs/bcm_focusing_two_lenses_tier3.gif"),
    },
}


def trace_inward_normal_geodesic(
    c_fn: GaussianLensSpeed | float,
    z_angle: float,
    t_hat: float,
    dt: float = 1e-3,
) -> np.ndarray:
    """Trace inward normal geodesic ``gamma_{z_hat, nu_in}(t)`` on ``[0, t_hat]`` via RK4."""
    z_hat = np.array([math.cos(z_angle), math.sin(z_angle)], dtype=np.float64)
    n_steps = max(2, int(round(t_hat / dt)))
    if isinstance(c_fn, (int, float)):
        s = np.linspace(0.0, float(c_fn) * t_hat, n_steps + 1)
        return z_hat[None, :] * (1.0 - s[:, None])

    h = t_hat / float(n_steps)
    x = z_hat.copy()
    c0, _ = c_fn.c_and_grad(x)
    p = -z_hat / c0  # unit inward normal scaled so c(x)|p| = 1
    pts = np.empty((n_steps + 1, 2), dtype=np.float64)
    pts[0] = x

    def _rhs(xv: np.ndarray, pv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cv, gc = c_fn.c_and_grad(xv)
        return (cv * cv) * pv, -(gc / cv)

    for k in range(n_steps):
        k1x, k1p = _rhs(x, p)
        k2x, k2p = _rhs(x + 0.5 * h * k1x, p + 0.5 * h * k1p)
        k3x, k3p = _rhs(x + 0.5 * h * k2x, p + 0.5 * h * k2p)
        k4x, k4p = _rhs(x + h * k3x, p + h * k3p)
        x = x + (h / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        p = p + (h / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        cv, _ = c_fn.c_and_grad(x)
        p = p / (cv * float(np.linalg.norm(p)))
        pts[k + 1] = x
    return pts


def solve_eikonal_from_point(
    c_fn: GaussianLensSpeed | float,
    x_src: np.ndarray,
    radius: float = 1.0,
    n_grid: int = 241,
    n_sweeps: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve ``|grad d_c| = 1/c(x)`` from point ``x_src`` on the unit disk via Fast Sweeping.

    Returns ``(X, Y, C_masked, D_masked)`` where entries outside the disk are ``np.nan``.
    """
    xs = np.linspace(-radius, radius, n_grid, dtype=np.float64)
    h = float(xs[1] - xs[0])
    X, Y = np.meshgrid(xs, xs)
    R = np.hypot(X, Y)
    inside = R <= radius + 1e-9

    if isinstance(c_fn, (int, float)):
        C = np.full((n_grid, n_grid), float(c_fn), dtype=np.float64)
        U = np.hypot(X - x_src[0], Y - x_src[1]) / float(c_fn)
        return X, Y, np.where(inside, C, np.nan), np.where(inside, U, np.nan)

    pts3 = np.vstack([X.ravel(), Y.ravel(), np.zeros(n_grid * n_grid, dtype=np.float64)])
    C = c_fn(pts3).reshape(n_grid, n_grid)
    S = 1.0 / C

    dist0 = np.hypot(X - x_src[0], Y - x_src[1])
    seed = dist0 <= 1.5 * h
    c_src, _ = c_fn.c_and_grad(x_src)
    U = np.full((n_grid, n_grid), 1e6, dtype=np.float64)
    U[seed] = dist0[seed] / c_src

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
                    if not inside[i, j] or seed[i, j]:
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

    return X, Y, np.where(inside, C, np.nan), np.where(inside, U, np.nan)


def sample_grid_bilinear(
    xs: np.ndarray,
    ys: np.ndarray,
    Z: np.ndarray,
    pts_xy: np.ndarray,
) -> np.ndarray:
    """Bilinearly interpolate grid ``Z[iy, ix]`` at ``pts_xy`` (clamped to valid interior)."""
    x0, dx = float(xs[0]), float(xs[1] - xs[0])
    y0, dy = float(ys[0]), float(ys[1] - ys[0])
    nx, ny = xs.size, ys.size
    # Pull boundary points slightly inward by 0.5*h so all 4 stencil corners are inside disk
    r = np.hypot(pts_xy[:, 0], pts_xy[:, 1])
    scale = np.where(r > 1.0 - dx, (1.0 - dx) / np.maximum(r, 1e-12), 1.0)
    px = pts_xy[:, 0] * scale
    py = pts_xy[:, 1] * scale

    fx = np.clip((px - x0) / dx, 0.0, nx - 1.0001)
    fy = np.clip((py - y0) / dy, 0.0, ny - 1.0001)
    ix = np.floor(fx).astype(np.int64)
    iy = np.floor(fy).astype(np.int64)
    tx = fx - ix
    ty = fy - iy
    v00 = Z[iy, ix]
    v10 = Z[iy, ix + 1]
    v01 = Z[iy + 1, ix]
    v11 = Z[iy + 1, ix + 1]
    val = (1.0 - tx) * (1.0 - ty) * v00 + tx * (1.0 - ty) * v10 + (1.0 - tx) * ty * v01 + tx * ty * v11
    return np.asarray(val, dtype=np.float64)


def save_fixed_palette_gif(
    frames_rgb: list[Image.Image],
    out_path: Path,
    fps: int,
    n_palette_samples: int = 16,
) -> None:
    """Save RGB frames to a GIF using one shared global 256-color palette (zero flicker)."""
    if not frames_rgb:
        raise ValueError("frames_rgb must be non-empty.")
    sample_idx = np.unique(
        np.linspace(0, len(frames_rgb) - 1, min(n_palette_samples, len(frames_rgb)))
        .round()
        .astype(int)
    )
    w, h = frames_rgb[0].size
    composite = Image.new("RGB", (w, h * len(sample_idx)))
    for row, idx in enumerate(sample_idx):
        composite.paste(frames_rgb[int(idx)], (0, row * h))
    global_pal = composite.quantize(
        colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE
    )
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="KKLO artificial point source wave focusing demo (dual-field u and du/dt)"
    )
    parser.add_argument(
        "--scenario",
        choices=("disk", "two-lenses"),
        default="disk",
        help="Velocity model: constant unit disk (c=1) or two-lens heterogeneous disk (c in [0.5, 1.75])",
    )
    parser.add_argument(
        "--tier",
        choices=("baseline", "tier3"),
        default="baseline",
        help="Resolution preset: 'baseline' (P1, N=2,496) or 'tier3' (P2, N=10,272)",
    )
    parser.add_argument("--h5", type=Path, default=None, help="Archived trace HDF5 path")
    parser.add_argument("--T", type=float, default=None, help="Focusing horizon T")
    parser.add_argument("--n-ts", type=int, default=None, help="Temporal cubic B-splines")
    parser.add_argument("--substeps", type=int, default=None, help="Recording substeps per dt_s")
    parser.add_argument("--h-scale", type=float, default=None, help="Recording mesh h_scale")
    parser.add_argument("--control-degree", type=int, default=None, help="Boundary control degree (1 or 2)")
    parser.add_argument("--n-xs", type=int, default=None, help="Spatial control DOFs on unit circle")
    parser.add_argument(
        "--acquisition-mode",
        choices=("discrete_receivers", "exact_galerkin"),
        default="discrete_receivers",
        help="Boundary acquisition mode (default: discrete_receivers)",
    )
    parser.add_argument("--z-angle-deg", type=float, default=None, help="Boundary anchor angle (degrees)")
    parser.add_argument("--t-hat", type=float, default=None, help="Inward travel time depth t_hat")
    parser.add_argument("--h-splines", type=float, default=None, help="Cap thickness h_time / dt_s")
    parser.add_argument("--gamma-radius", type=float, default=None, help="Metric-free cap radius on Gamma")
    parser.add_argument(
        "--cap-alignment",
        choices=("kklo", "centered"),
        default="kklo",
        help="Stage 1 cap alignment relative to t_hat (default: kklo)",
    )
    parser.add_argument("--alpha", type=float, default=None, help="Stage 1 Tikhonov parameter")
    parser.add_argument("--beta", type=float, default=None, help="Stage 2 H_0^1 Tikhonov parameter")
    parser.add_argument("--noise-level-rel", type=float, default=0.0, help="Relative trace noise (0 = clean)")
    parser.add_argument("--noise-seed", type=int, default=0, help="PRNG seed for trace noise")
    parser.add_argument("--solver", choices=("cg", "direct"), default=None, help="Linear solver")
    parser.add_argument("--workers", type=int, default=None, help="Parallel workers if recording traces")
    parser.add_argument("--t-end-factor", type=float, default=1.65, help="Replay duration as multiple of T (<= 2.0)")
    parser.add_argument("--n-frames", type=int, default=110, help="Approximate GIF frame count")
    parser.add_argument("--hold-frames", type=int, default=20, help="Paused GIF frames at focus t = T")
    parser.add_argument("--fps", type=int, default=18, help="GIF frames per second")
    parser.add_argument("--skip-gif", action="store_true", help="Skip animated GIF generation")
    parser.add_argument("--output-strip", type=Path, default=None)
    parser.add_argument("--output-diag", type=Path, default=None)
    parser.add_argument("--output-gif", type=Path, default=None)
    args = parser.parse_args()

    preset = PRESETS[(args.scenario, args.tier)]
    T_cfg = float(preset["T"] if args.T is None else args.T)
    n_ts_cfg = int(preset["n_ts"] if args.n_ts is None else args.n_ts)
    substeps_cfg = int(preset["substeps"] if args.substeps is None else args.substeps)
    h_scale_cfg = float(preset["h_scale"] if args.h_scale is None else args.h_scale)
    h_min_cfg = float(preset["h_min"])
    h_max_cfg = float(preset["h_max"])
    ctrl_deg_cfg = int(preset["control_degree"] if args.control_degree is None else args.control_degree)
    n_xs_cfg = int(preset["n_xs"] if args.n_xs is None else args.n_xs)
    z_ang_deg = float(preset["z_angle_deg"] if args.z_angle_deg is None else args.z_angle_deg)
    t_hat = float(preset["t_hat"] if args.t_hat is None else args.t_hat)
    h_splines = float(preset["h_splines"] if args.h_splines is None else args.h_splines)
    gamma_radius = float(preset["gamma_radius"] if args.gamma_radius is None else args.gamma_radius)
    alpha_cfg = float(preset["alpha"] if args.alpha is None else args.alpha)
    beta_cfg = float(preset["beta"] if args.beta is None else args.beta)
    solver_cfg_name = str(preset["solver"] if args.solver is None else args.solver)
    workers_cfg = int(preset["workers"] if args.workers is None else args.workers)
    subdiv_cfg = int(preset["subdivide"])
    h5_path: Path = preset["h5"] if args.h5 is None else args.h5
    out_strip: Path = preset["output_strip"] if args.output_strip is None else args.output_strip
    out_diag: Path = preset["output_diag"] if args.output_diag is None else args.output_diag
    out_gif: Path = preset["output_gif"] if args.output_gif is None else args.output_gif

    is_two_lenses = args.scenario == "two-lenses"
    c_speed: GaussianLensSpeed | float = make_two_lens_speed() if is_two_lenses else 1.0
    scenario_title = "Two-Lens Disk (c in [0.50, 1.75])" if is_two_lenses else "Constant Unit Disk (c = 1)"
    tier_tag = "Tier 3" if args.tier == "tier3" else "Baseline"

    curve = CircularArcCurve((0.0, 0.0), 1.0, 0.0, closed=True)
    geom_basis_cfg = GeometricBoundaryBasis.uniform(curve, n_xs=n_xs_cfg, degree=ctrl_deg_cfg)

    # 1. Load or record trace dataset
    if h5_path.exists():
        print(f"[{scenario_title} | {tier_tag}] Loading archived traces from {h5_path} ...", flush=True)
        ds = TraceDataset.load(h5_path)
        h_scale = float(ds.metadata.get("h_scale", h_scale_cfg))
        h_min = float(ds.metadata.get("h_min", h_min_cfg))
        h_max = float(ds.metadata.get("h_max", h_max_cfg))
        ctrl_deg = int(ds.metadata.get("control_degree", ctrl_deg_cfg))
    else:
        print(
            f"[{scenario_title} | {tier_tag}] Recording traces (T={T_cfg}, n_ts={n_ts_cfg}, "
            f"substeps={substeps_cfg}, P{ctrl_deg_cfg} n_xs={n_xs_cfg}, h_scale={h_scale_cfg}, "
            f"mode={args.acquisition_mode}, workers={workers_cfg}) ...",
            flush=True,
        )
        h_scale, h_min, h_max, ctrl_deg = h_scale_cfg, h_min_cfg, h_max_cfg, ctrl_deg_cfg
        basis_rec = CubicBSplineBasis(T=T_cfg, n_ts=n_ts_cfg)
        grid_rec = basis_rec.recording_grid(substeps_per_spline=substeps_cfg)
        mesh_fac = partial(
            create_adapted_disk_2d,
            c_func=c_speed,
            h_scale=h_scale,
            h_min=h_min,
            h_max=h_max,
            mesh_order=2,
        )
        if args.acquisition_mode == "discrete_receivers":
            dt_fem_rec = grid_rec.dt_r * 0.83  # non-commensurate
            factory = WaveSolverWorkerFactory(
                mesh_factory=mesh_fac,
                time_config=TimeStepperConfig.suzuki4(
                    dt=dt_fem_rec, t_end=2.0 * T_cfg + 2.0 * dt_fem_rec
                ),
                solver_config=SolverConfig(
                    degree=2, mass_lumping=False, linear_solver="direct", record_every=0
                ),
                c=c_speed,
                gamma_tags=1,
                acquisition_mode="discrete_receivers",
                geom_basis=geom_basis_cfg,
                receiver_oversampling=3.0,
                receiver_quadrature="simpson",
            )
        else:
            factory = WaveSolverWorkerFactory(
                mesh_factory=mesh_fac,
                time_config=TimeStepperConfig.suzuki4(
                    dt=grid_rec.dt_r, t_end=2.0 * T_cfg, n_steps=grid_rec.n_tr - 1
                ),
                solver_config=SolverConfig(
                    degree=2, mass_lumping=False, linear_solver="direct", record_every=0
                ),
                c=c_speed,
                gamma_tags=1,
                acquisition_mode="exact_galerkin",
                control_degree=ctrl_deg,
            )
        ds = record_response_tensor(
            basis_rec,
            grid_rec,
            worker_factory=factory,
            n_workers=workers_cfg,
            archive_path=h5_path,
            metadata={
                "geometry": f"unit_disk_p2_focusing_{args.scenario}_{args.tier}",
                "scenario": args.scenario,
                "tier": args.tier,
                "method": "suzuki4",
                "h_scale": h_scale,
                "h_min": h_min,
                "h_max": h_max,
                "control_degree": ctrl_deg,
            },
        )
        print(
            f"Recorded D of shape {ds.D.shape} ({ds.D.nbytes / 1e6:.2f} MB) "
            f"in {ds.metadata['record_wall_time']:.2f}s -> {h5_path}",
            flush=True,
        )

    D_use = inject_trace_noise(ds.D, args.noise_level_rel, seed=args.noise_seed).D_noisy
    recip = check_discrete_reciprocity(D_use)
    basis = ds.basis
    grid = ds.grid
    T = basis.T
    print(
        f"Dataset: D={ds.D.shape} (N={basis.n_ts * ds.n_xs:,}), T={T:.2f}, dt_s={basis.dt_s:.4f}, "
        f"dt_r={grid.dt_r:.5f}, reciprocity max rel err={recip.max_rel_error:.3e}",
        flush=True,
    )

    # 2. Pure boundary-data inversion (no interior FEM mesh or c(x) needed!)
    inv_basis: Any
    if ds.control_basis is not None:
        inv_basis = ds.control_basis
    else:
        bundle_leg = create_adapted_disk_2d(
            c_func=c_speed, h_scale=h_scale, h_min=h_min, h_max=h_max, mesh_order=2, comm=MPI.COMM_SELF
        )
        from wave_solver.sources import create_lagrange_space

        V_leg = create_lagrange_space(bundle_leg.mesh, 2)
        inv_basis = BoundaryControlSpace.from_domain(
            bundle_leg.mesh, V_leg, facet_tags=bundle_leg.facet_tags, gamma_tags=1, control_degree=ctrl_deg
        )

    tspace = build_focusing_temporal_space(basis, grid)
    conn = assemble_connecting_matrix(D_use, basis, grid, quadrature="simpson")
    G_full = build_spacetime_gram(basis.gram_matrix(), inv_basis.G_x)
    b_one = build_volume_rhs(basis, inv_basis.b_x)
    E_tilde = assemble_energy_matrix(D_use, basis, grid, tspace=tspace, quadrature="simpson")
    G_Y = assemble_focusing_gram(tspace, inv_basis.G_x)

    z_ang = math.radians(z_ang_deg)
    z_hat = np.array([math.cos(z_ang), math.sin(z_ang)], dtype=np.float64)
    h_time = h_splines * basis.dt_s

    # Reference curved geodesic ray & target point x_hat (ONLY for plot diagnostics/seismogram!)
    ray_pts = trace_inward_normal_geodesic(c_speed, z_ang, t_hat)
    x_hat = ray_pts[-1].copy()

    active_1, active_2 = build_metric_free_cap_indices(
        basis,
        inv_basis,
        z_hat=z_hat,
        t_hat=t_hat,
        h_time=h_time,
        gamma_radius=gamma_radius,
        cap_alignment=args.cap_alignment,
    )

    # Estimate SPD floors for Stage 1 (exact dense since active_1/2 <= 3000) and Stage 2 (Lanczos for N > 2500)
    sp1 = check_generalized_spectrum(conn.K_tilde, G_full, active_1, dense_eig_threshold=3000)
    sp2 = check_generalized_spectrum(conn.K_tilde, G_full, active_2, dense_eig_threshold=3000)
    alpha_floor = max(sp1.spd_alpha_floor, sp2.spd_alpha_floor)
    alpha_use = max(alpha_cfg, 1.5 * alpha_floor)

    spec_ek = check_generalized_spectrum(
        E_tilde + conn.K_tilde, G_Y, dense_eig_threshold=2500, n_lanczos=60
    )
    beta_use = max(beta_cfg, 1.5 * spec_ek.spd_alpha_floor)
    print(
        f"Operators: K_tilde ({conn.size}x{conn.size}, {conn.assembly_time:.2f}s), "
        f"Stage1 floor={alpha_floor:.3e} -> alpha={alpha_use:.3e}, "
        f"E+K gen_lmin={spec_ek.lambda_min:.3e} -> beta={beta_use:.3e}",
        flush=True,
    )

    # Solve Stage 1 + Stage 2 (with automatic beta lift if Lanczos underestimated Stage 2 SPD floor)
    res = None
    for attempt in range(8):
        try:
            res = solve_focusing_source(
                conn.K_tilde,
                G_full,
                b_one,
                E_tilde,
                G_Y,
                tspace,
                D_use,
                basis,
                grid,
                inv_basis.b_x,
                active_1,
                active_2,
                alpha=alpha_use,
                beta=beta_use,
                solver=solver_cfg_name,  # type: ignore[arg-type]
                preconditioner="gram_lu",
            )
            if res.stage2_info["converged"]:
                break
            beta_use *= 1.6
            print(f"Stage 2 did not converge (attempt {attempt + 1}); retrying with beta={beta_use:.3e} ...", flush=True)
        except scipy.linalg.LinAlgError:
            beta_use *= 1.6
            print(f"Cholesky indefinite (attempt {attempt + 1}); retrying with beta={beta_use:.3e} ...", flush=True)
    assert res is not None and res.stage1_info["converged_1"] and res.stage1_info["converged_2"]
    assert res.stage2_info["converged"], f"Stage 2 failed: {res.stage2_info}"

    vol_rel = abs(res.vol_stage2 - res.vol_stage1) / max(abs(res.vol_stage1), 1e-15)
    print(
        f"Focusing solve ({solver_cfg_name}): Stage1={res.stage1_info['solve_time']:.2f}s "
        f"(iters={res.stage1_info['n_iters_1']},{res.stage1_info['n_iters_2']}), "
        f"Stage2={res.stage2_info['solve_time']:.2f}s (iters={res.stage2_info['n_iters']}, "
        f"rel_res={res.stage2_info['rel_residual']:.2e}), "
        f"vol1={res.vol_stage1:.5f}, vol2={res.vol_stage2:.5f} (diff={100 * vol_rel:.2f}%)",
        flush=True,
    )

    # 3. Reference Eikonal travel time from x_hat (for exact warped wavefront & seismogram overlay)
    eik_grid = 281 if args.tier == "tier3" else 201
    X_eik, Y_eik, C_eik, D_eik = solve_eikonal_from_point(c_speed, x_hat, n_grid=eik_grid)
    xs_eik = X_eik[0, :]
    ys_eik = Y_eik[:, 0]

    # Synthesize virtual boundary seismogram purely from D (no forward solve)
    u_bdy_virtual = synthesize_boundary_response(
        D_use, res.f_full, grid, G_x=inv_basis.G_x, U_rec=ds.U_rec
    )
    if ds.U_rec is not None and ds.receiver_coords is not None:
        seis_coords = ds.receiver_coords[:, :2]
    else:
        seis_coords = inv_basis.dof_coords[: inv_basis.n_xs, :2]
    seis_angles = np.arctan2(seis_coords[:, 1], seis_coords[:, 0])
    ang_order = np.argsort(seis_angles)
    seis_angles_sorted = seis_angles[ang_order]
    u_bdy_sorted = u_bdy_virtual[ang_order, :]
    if is_two_lenses:
        d_exact_sorted = sample_grid_bilinear(xs_eik, ys_eik, D_eik, seis_coords[ang_order])
    else:
        d_exact_sorted = np.linalg.norm(seis_coords[ang_order] - x_hat[None, :], axis=1)

    # 4. Independent finer replay mesh over [0, t_end] recording BOTH u and du/dt
    h_replay = 0.76 * h_scale if ds.control_basis is not None else h_scale
    bundle = create_adapted_disk_2d(
        c_func=c_speed,
        h_scale=h_replay,
        h_min=0.8 * h_min,
        h_max=0.8 * h_max,
        mesh_order=2,
        comm=MPI.COMM_SELF,
    )
    t_end_steps = min(
        grid.n_tr - 1,
        max(grid.n_tr_T - 1, round(float(args.t_end_factor) * (grid.n_tr_T - 1))),
    )
    t_end = t_end_steps * grid.dt_r

    problem = WaveProblem(mesh=bundle.mesh, c=c_speed)
    time_cfg = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=t_end, n_steps=t_end_steps)
    solver_cfg = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    with WaveSolver(problem, time_cfg, solver_cfg) as solver:
        solver.assemble()
        if ds.control_basis is not None:
            C_replay = assemble_geometric_source_matrix(
                bundle.mesh, solver.V, ds.control_basis, facet_tags=bundle.facet_tags, gamma_tags=1
            )
        else:
            cs_rep = BoundaryControlSpace.from_domain(
                bundle.mesh, solver.V, facet_tags=bundle.facet_tags, gamma_tags=1, control_degree=ctrl_deg
            )
            C_replay = cs_rep.C

        adapter = WaveSolverForwardAdapter(solver)
        n_owned = solver.V.dofmap.index_map.size_local
        dof_xy = solver.V.tabulate_dof_coordinates()[:n_owned, :2]

        # Replay Stage 1 control psi_alpha to T for 1D cross-section comparison
        u_stage1_T = adapter.run_control_to_T(
            res.psi_alpha, basis, C_replay, grid=grid, return_velocity=False
        )

        # Replay focusing control f_full over [0, t_end]
        # Stride norms slightly on Tier 3 (still exact at t = T!) to keep RAM modest
        rec_stride = 2 if args.tier == "tier3" else 1
        # Ensure idx_T lands exactly on T by choosing a divisor of (grid.n_tr_T - 1)
        n_steps_T = grid.n_tr_T - 1
        while rec_stride > 1 and (n_steps_T % rec_stride != 0):
            rec_stride -= 1
        times_all, u_all, v_all = adapter.run_control_trajectory(
            res.f_full, basis, C_replay, t_end=t_end, grid=grid, record_every=rec_stride
        )
        idx_T = int(np.argmin(np.abs(times_all - T)))
        u_T = u_all[idx_T]
        v_T = v_all[idx_T]

        # Compute time-series norms ||u(t)||_L2, ||u(t)||_H1, ||du/dt(t)||_L2
        n_t_all = times_all.size
        u_l2_t = np.empty(n_t_all, dtype=np.float64)
        u_h1_t = np.empty(n_t_all, dtype=np.float64)
        v_l2_t = np.empty(n_t_all, dtype=np.float64)
        for k in range(n_t_all):
            um = max(0.0, adapter.mass_inner_product(u_all[k], u_all[k]))
            uk = max(0.0, adapter.stiffness_inner_product(u_all[k], u_all[k]))
            vm = max(0.0, adapter.mass_inner_product(v_all[k], v_all[k]))
            u_l2_t[k] = math.sqrt(um)
            u_h1_t[k] = math.sqrt(um + uk)
            v_l2_t[k] = math.sqrt(vm)

        focus_ratio = u_h1_t[idx_T] / max(v_l2_t[idx_T], 1e-15)
        peak_xy = dof_xy[int(np.argmax(np.abs(v_T)))]
        peak_dist = float(np.linalg.norm(peak_xy - x_hat))
        print(
            f"Replay (N_fem={n_owned:,}) at t=T={times_all[idx_T]:.3f}: "
            f"||u||_H1 / ||du/dt||_L2 = {focus_ratio:.4f}, "
            f"peak |du/dt| = {np.max(np.abs(v_T)):.2f} at ({peak_xy[0]:.3f}, {peak_xy[1]:.3f}) "
            f"(exact x_hat=({x_hat[0]:.3f}, {x_hat[1]:.3f}), dist={peak_dist:.3f}), "
            f"max |u(T)| = {np.max(np.abs(u_T)):.3f}",
            flush=True,
        )

        # Subsample frames for GIF & snapshots (always keeping exact t = T frame)
        stride_gif = max(1, round(n_t_all / max(1, int(args.n_frames))))
        gif_idx = np.asarray(
            sorted(set(list(range(0, n_t_all, stride_gif)) + [idx_T, n_t_all - 1])),
            dtype=np.int64,
        )
        gif_idx_T = int(np.argmin(np.abs(gif_idx - idx_T)))

        # Precompute curved P2 sub-triangulation & evaluation matrices
        tri, phi_fe, dofmap_cells, _ = _build_subtriangulation_and_eval_matrix(
            bundle.mesh, solver.V, subdivide=subdiv_cfg
        )
        u_sub = np.empty((gif_idx.size, tri.x.shape[0]), dtype=np.float64)
        v_sub = np.empty((gif_idx.size, tri.x.shape[0]), dtype=np.float64)
        for m, k in enumerate(gif_idx):
            u_sub[m] = (u_all[k][dofmap_cells] @ phi_fe.T).ravel()
            v_sub[m] = (v_all[k][dofmap_cells] @ phi_fe.T).ravel()

        # 1D cross-section along diameter passing through x_hat
        x_dir_ang = math.atan2(x_hat[1], x_hat[0])
        s_target = float(np.linalg.norm(x_hat))
        s_line = np.linspace(-0.996, 0.996, 241)
        line_pts = np.zeros((s_line.size, 3), dtype=np.float64)
        line_pts[:, 0] = s_line * math.cos(x_dir_ang)
        line_pts[:, 1] = s_line * math.sin(x_dir_ang)

        fn_tmp = fem.Function(solver.V)
        u_line_gif = np.empty((gif_idx.size, s_line.size), dtype=np.float64)
        v_line_gif = np.empty((gif_idx.size, s_line.size), dtype=np.float64)
        for m, k in enumerate(gif_idx):
            fn_tmp.x.array[:n_owned] = u_all[k]
            u_line_gif[m] = evaluate_on_points(bundle.mesh, fn_tmp, line_pts)
            fn_tmp.x.array[:n_owned] = v_all[k]
            v_line_gif[m] = evaluate_on_points(bundle.mesh, fn_tmp, line_pts)

        fn_tmp.x.array[:n_owned] = u_stage1_T / res.vol_stage1
        stage1_line_T = evaluate_on_points(bundle.mesh, fn_tmp, line_pts)

        # Boundary control f(t, theta) on [0, T]
        t_ctrl = np.linspace(0.0, T, 361)
        B_ctrl = basis.eval_matrix(t_ctrl)
        bdy_angles = np.arctan2(inv_basis.dof_coords[:, 1], inv_basis.dof_coords[:, 0])
        bdy_order = np.argsort(bdy_angles)
        bdy_angles_sorted = bdy_angles[bdy_order]
        f_tx = res.f_full[:, bdy_order].T @ B_ctrl
        anchor_j = int(
            np.argmin(np.linalg.norm(inv_basis.dof_coords[:, :2] - z_hat[None, :], axis=1))
        )
        f_anchor_t = res.f_full[:, anchor_j] @ B_ctrl

        # Fixed symmetric color scales with clean rounded bounds & ticks centered at 0
        raw_u = max(float(np.percentile(np.abs(u_sub), 99.6)), 1e-3)
        vmax_u = math.ceil(raw_u * 10.0) / 10.0
        raw_v = max(
            float(np.percentile(np.abs(v_sub), 99.7)),
            0.55 * float(np.max(np.abs(v_sub[gif_idx_T]))),
            1e-3,
        )
        vmax_v = math.ceil(raw_v)
        levels_u = np.linspace(-vmax_u, vmax_u, 34)
        levels_v = np.linspace(-vmax_v, vmax_v, 34)
        cmap = plt.get_cmap("RdBu_r")
        norm_u = mcolors.BoundaryNorm(levels_u, ncolors=cmap.N, clip=True)
        norm_v = mcolors.BoundaryNorm(levels_v, ncolors=cmap.N, clip=True)

        theta_c = np.linspace(0.0, 2.0 * math.pi, 240)
        theta_cap = np.linspace(z_ang - gamma_radius, z_ang + gamma_radius, 40)

        def _decorate(
            ax_d: plt.Axes,
            *,
            highlight_focus: bool = False,
            wavefront_tau: float | None = None,
        ) -> list[Any]:
            extra: list[Any] = []
            ax_d.plot(np.cos(theta_c), np.sin(theta_c), "k-", linewidth=1.1, zorder=4)
            ax_d.plot(np.cos(theta_cap), np.sin(theta_cap), color="#1a9850", linewidth=3.0, zorder=5)
            if is_two_lenses:
                ax_d.contour(
                    X_eik, Y_eik, C_eik, levels=[1.25], colors=["#ff7f0e"],
                    linestyles="--", linewidths=1.0, alpha=0.85, zorder=3,
                )
                ax_d.contour(
                    X_eik, Y_eik, C_eik, levels=[0.80], colors=["#7b3294"],
                    linestyles=":", linewidths=1.2, alpha=0.90, zorder=3,
                )
                ax_d.plot(ray_pts[:, 0], ray_pts[:, 1], color="#1a9850", linewidth=1.1, alpha=0.8, zorder=4)
            ax_d.plot(
                x_hat[0], x_hat[1], marker="+", color="k", markersize=9, markeredgewidth=1.5, zorder=6
            )
            if wavefront_tau is not None and wavefront_tau > 0.03:
                cs_wf = ax_d.contour(
                    X_eik, Y_eik, D_eik, levels=[wavefront_tau], colors=["lime"],
                    linestyles="--", linewidths=1.4, zorder=5,
                )
                extra.append(cs_wf)
            ax_d.set_aspect("equal")
            ax_d.set_xlim(-1.08, 1.08)
            ax_d.set_ylim(-1.08, 1.08)
            if highlight_focus:
                for spine in ax_d.spines.values():
                    spine.set_edgecolor("#1a9850")
                    spine.set_linewidth(2.4)
            return extra

        # ------------------------------------------------------------------
        # Output 1: 2-row x 6-column dual-field snapshot strip (u top, du/dt bottom)
        # ------------------------------------------------------------------
        target_fracs = [0.45, 0.78, 0.92, 1.00, min(1.18, t_end / T), min(1.38, t_end / T)]
        snap_m = [int(np.argmin(np.abs(times_all[gif_idx] - f * T))) for f in target_fracs]
        snap_m[3] = gif_idx_T

        fig_s, axes_s = plt.subplots(2, 6, figsize=(17.4, 6.3))
        for col, m_idx in enumerate(snap_m):
            t_cur = times_all[gif_idx[m_idx]]
            is_focus = col == 3
            phase = "focus" if is_focus else ("inward" if t_cur < T else "radiate")
            wf_tau = (t_cur - T) if t_cur > T + 0.03 else None

            tpc_u = axes_s[0, col].tricontourf(
                tri, u_sub[m_idx], levels=levels_u, cmap=cmap, norm=norm_u, extend="both", zorder=1
            )
            _decorate(axes_s[0, col], highlight_focus=is_focus, wavefront_tau=wf_tau)
            axes_s[0, col].set_xticks([])
            axes_s[0, col].set_yticks([])
            title_col = (
                rf"$t = T = {t_cur:.2f}$ (focus)" if is_focus else rf"$t = {t_cur:.2f}$ ({phase})"
            )
            axes_s[0, col].set_title(
                title_col,
                fontsize=10,
                fontweight="bold" if is_focus else "normal",
                color="#1a9850" if is_focus else "black",
            )

            tpc_v = axes_s[1, col].tricontourf(
                tri, v_sub[m_idx], levels=levels_v, cmap=cmap, norm=norm_v, extend="both", zorder=1
            )
            _decorate(axes_s[1, col], highlight_focus=is_focus, wavefront_tau=wf_tau)
            axes_s[1, col].set_xticks([])
            axes_s[1, col].set_yticks([])

        axes_s[0, 0].set_ylabel(r"Displacement $u^f(t, x)$", fontsize=11, fontweight="bold")
        axes_s[1, 0].set_ylabel(r"Velocity $\partial_t u^f(t, x)$", fontsize=11, fontweight="bold")

        cbar_u = fig_s.colorbar(
            tpc_u, ax=axes_s[0, :], fraction=0.016, pad=0.015, ticks=np.linspace(-vmax_u, vmax_u, 5)
        )
        cbar_u.set_label(r"$u^f(t, x)$")
        cbar_v = fig_s.colorbar(
            tpc_v, ax=axes_s[1, :], fraction=0.016, pad=0.015, ticks=np.linspace(-vmax_v, vmax_v, 5)
        )
        cbar_v.set_label(r"$\partial_t u^f(t, x)$")

        lens_note = " (orange=fast, purple=slow, green=Eikonal front)" if is_two_lenses else " (green=wavefront)"
        fig_s.suptitle(
            rf"KKLO Wave Focusing — {scenario_title} [{tier_tag}, $N={conn.size:,}$, $T={T:.2f}$]  |  "
            rf"$\|u(T)\|_{{H^1}}/\|\partial_t u(T)\|_{{L^2}}={focus_ratio:.3f}$, "
            rf"$\hat{{V}}_1={res.vol_stage1:.4f}$, $\hat{{V}}_2={res.vol_stage2:.4f}$"
            + lens_note,
            fontsize=10.8,
        )
        out_strip.parent.mkdir(parents=True, exist_ok=True)
        fig_s.savefig(out_strip, dpi=150, bbox_inches="tight")
        plt.close(fig_s)
        print(f"Saved snapshot strip: {out_strip}", flush=True)

        # ------------------------------------------------------------------
        # Output 2: 2x2 Diagnostic Figure
        # ------------------------------------------------------------------
        fig_d, axes_d = plt.subplots(2, 2, figsize=(13.4, 9.5))

        ax00 = axes_d[0, 0]
        ax00.plot(s_line, v_line_gif[gif_idx_T], color="#d62728", linewidth=2.2, label=r"$\partial_t u^f(T)$ (focused impulse)")
        ax00.plot(s_line, stage1_line_T, color="#ff7f0e", linestyle="--", linewidth=1.6, label=r"Stage 1 $u^{\psi_\alpha}(T)/\hat{V}_1$")
        ax00.plot(s_line, u_line_gif[gif_idx_T], color="#1f77b4", linewidth=2.0, label=r"$u^f(T)$ (suppressed $\approx 0$)")
        ax00.axvline(s_target, color="k", linestyle=":", linewidth=1.3, label=rf"Target $|\hat{{x}}| = {s_target:.3f}$")
        ax00.axhline(0.0, color="0.5", linewidth=0.8)
        ax00.set_xlim(-1.0, 1.0)
        ax00.set_xlabel(r"Signed radius $s$ along diameter through $\hat{x}$")
        ax00.set_ylabel("Field amplitude")
        ax00.set_title(r"1D Cross-Section at Focus Instant $t = T$", fontsize=11)
        ax00.grid(True, alpha=0.3)
        ax00.legend(loc="upper left", fontsize=8.5)

        ax01 = axes_d[0, 1]
        ax01.plot(times_all, v_l2_t, color="#d62728", linewidth=2.0, label=r"$\|\partial_t u^f(t)\|_{L^2}$")
        ax01.plot(times_all, u_h1_t, color="#1f77b4", linewidth=2.0, label=r"$\|u^f(t)\|_{H^1}$")
        ax01.plot(times_all, u_l2_t, color="#1f77b4", linestyle="--", linewidth=1.4, label=r"$\|u^f(t)\|_{L^2}$")
        ax01.axvline(T, color="#1a9850", linestyle="--", linewidth=1.6, label=rf"Focus $t = T = {T:.2f}$")
        ax01.set_xlim(0.0, t_end)
        ax01.set_xlabel("Time $t$")
        ax01.set_ylabel("Norm")
        ax01.set_title(
            rf"Field Norms Over Time ($\|u(T)\|_{{H^1}}/\|\partial_t u(T)\|_{{L^2}} = {focus_ratio:.3f}$)",
            fontsize=11,
        )
        ax01.grid(True, alpha=0.3)
        ax01.legend(loc="upper left", fontsize=8.5)

        ax10 = axes_d[1, 0]
        t_post_mask = grid.times >= T
        t_post = grid.times[t_post_mask]
        seis_post = u_bdy_sorted[:, t_post_mask]
        vmax_seis = max(float(np.percentile(np.abs(seis_post), 99.0)), 1e-4)
        im_seis = ax10.pcolormesh(
            t_post,
            np.degrees(seis_angles_sorted),
            seis_post,
            shading="auto",
            cmap="RdBu_r",
            vmin=-vmax_seis,
            vmax=vmax_seis,
        )
        arr_lbl = r"Eikonal $T + d_c(y(\theta), \hat{x})$" if is_two_lenses else r"Exact $T + d(y(\theta), \hat{x})$"
        ax10.plot(
            T + d_exact_sorted,
            np.degrees(seis_angles_sorted),
            color="lime",
            linestyle="--",
            linewidth=2.0,
            label=arr_lbl,
        )
        ax10.set_xlim(T, 2.0 * T)
        ax10.set_ylim(-180, 180)
        ax10.set_xlabel("Time $t > T$")
        ax10.set_ylabel(r"Boundary angle $\theta$ (deg)")
        ax10.set_title(r"Virtual Seismogram $(\Lambda f)(t, y(\theta))$ Synthesized Purely from $D$", fontsize=10.5)
        ax10.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
        cbar_seis = fig_d.colorbar(im_seis, ax=ax10, pad=0.02)
        cbar_seis.set_label(r"$(\Lambda f)(t, y)$")

        ax11 = axes_d[1, 1]
        vmax_f = max(float(np.percentile(np.abs(f_tx), 99.2)), 1e-4)
        im_f = ax11.pcolormesh(
            t_ctrl,
            np.degrees(bdy_angles_sorted),
            f_tx,
            shading="auto",
            cmap="RdBu_r",
            vmin=-vmax_f,
            vmax=vmax_f,
        )
        ax11.set_xlim(0.0, T)
        ax11.set_ylim(-180, 180)
        ax11.set_xlabel("Time $t$")
        ax11.set_ylabel(r"Boundary angle $\theta$ (deg)")
        ax11.set_title(r"Focusing Boundary Control $f(t, \theta)$ ($f(0)=f(T)=0$)", fontsize=10.5)
        cbar_f = fig_d.colorbar(im_f, ax=ax11, pad=0.02)
        cbar_f.set_label(r"$f(t, \theta)$")

        fig_d.suptitle(
            rf"KKLO Focusing Diagnostics — {scenario_title} [{tier_tag}, $N={conn.size:,}$, "
            rf"$\hat{{x}}=({x_hat[0]:.2f}, {x_hat[1]:.2f})$, $\alpha={alpha_use:.1e}$, $\beta={beta_use:.1e}$]",
            fontsize=11.5,
        )
        fig_d.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
        out_diag.parent.mkdir(parents=True, exist_ok=True)
        fig_d.savefig(out_diag, dpi=150, bbox_inches="tight")
        plt.close(fig_d)
        print(f"Saved diagnostics figure: {out_diag}", flush=True)

        # ------------------------------------------------------------------
        # Output 3: Dual-field animated GIF (2D u + 2D du/dt + dual-axis 1D xsec & control)
        # ------------------------------------------------------------------
        if not args.skip_gif:
            n_g = gif_idx.size
            frame_order = (
                list(range(gif_idx_T))
                + [gif_idx_T] * max(1, int(args.hold_frames))
                + list(range(gif_idx_T + 1, n_g))
            )

            fig = plt.figure(figsize=(14.4, 5.4), dpi=115)
            gs = fig.add_gridspec(
                2, 3, width_ratios=[1.15, 1.15, 1.0], height_ratios=[1.15, 0.85], wspace=0.40, hspace=0.48
            )
            ax_u = fig.add_subplot(gs[:, 0])
            ax_v = fig.add_subplot(gs[:, 1])
            ax_xsec = fig.add_subplot(gs[0, 2])
            ax_ctrl = fig.add_subplot(gs[1, 2])

            cf_u_holder: list[Any] = [
                ax_u.tricontourf(tri, u_sub[0], levels=levels_u, cmap=cmap, norm=norm_u, extend="both", zorder=1)
            ]
            wf_u_holder: list[Any] = []
            _decorate(ax_u)
            ax_u.set_xlabel("$x$")
            ax_u.set_ylabel("$y$")
            title_u = ax_u.set_title(r"$u^f(t, x)$   |   $t = 0.00$", fontsize=10.5)
            sm_u = plt.cm.ScalarMappable(cmap=cmap, norm=norm_u)
            sm_u.set_array([])
            cbar_gu = fig.colorbar(
                sm_u, ax=ax_u, fraction=0.046, pad=0.04, extend="both", ticks=np.linspace(-vmax_u, vmax_u, 5)
            )
            cbar_gu.set_label(r"$u^f$")

            cf_v_holder: list[Any] = [
                ax_v.tricontourf(tri, v_sub[0], levels=levels_v, cmap=cmap, norm=norm_v, extend="both", zorder=1)
            ]
            wf_v_holder: list[Any] = []
            _decorate(ax_v)
            ax_v.set_xlabel("$x$")
            ax_v.set_ylabel("$y$")
            title_v = ax_v.set_title(r"$\partial_t u^f(t, x)$   |   $t = 0.00$", fontsize=10.5)
            sm_v = plt.cm.ScalarMappable(cmap=cmap, norm=norm_v)
            sm_v.set_array([])
            cbar_gv = fig.colorbar(
                sm_v, ax=ax_v, fraction=0.046, pad=0.04, extend="both", ticks=np.linspace(-vmax_v, vmax_v, 5)
            )
            cbar_gv.set_label(r"$\partial_t u^f$")

            ax_xsec.axvline(s_target, color="k", linestyle=":", linewidth=1.2)
            ax_xsec.axhline(0.0, color="0.5", linewidth=0.7)
            ax_xsec_r = ax_xsec.twinx()
            (line_u,) = ax_xsec.plot(s_line, u_line_gif[0], color="#1f77b4", linewidth=2.0, label=r"$u^f$ (left)")
            (line_v,) = ax_xsec_r.plot(s_line, v_line_gif[0], color="#d62728", linewidth=1.9, label=r"$\partial_t u^f$ (right)")
            y_lim_u = max(float(np.max(np.abs(u_line_gif))), 0.2) * 1.15
            y_lim_v = max(float(np.max(np.abs(v_line_gif))), 1.0) * 1.12
            ax_xsec.set_xlim(-1.0, 1.0)
            ax_xsec.set_ylim(-y_lim_u, y_lim_u)
            ax_xsec_r.set_ylim(-y_lim_v, y_lim_v)
            ax_xsec.set_xlabel(r"Ray coord $s$ through $\hat{x}$")
            ax_xsec.set_ylabel(r"$u^f$", color="#1f77b4")
            ax_xsec_r.set_ylabel(r"$\partial_t u^f$", color="#d62728")
            ax_xsec.tick_params(axis="y", colors="#1f77b4")
            ax_xsec_r.tick_params(axis="y", colors="#d62728")
            ax_xsec.set_title(r"1D Cross-Section ($u$ & $\partial_t u$)", fontsize=10)
            ax_xsec.grid(True, alpha=0.3)
            ax_xsec.legend(handles=[line_u, line_v], loc="upper left", fontsize=7.8)

            t_ctrl_ext = np.concatenate([t_ctrl, np.linspace(T + 1e-6, t_end, 40)])
            f_ctrl_ext = np.concatenate([f_anchor_t, np.zeros(40, dtype=np.float64)])
            ax_ctrl.plot(t_ctrl_ext, f_ctrl_ext, color="#2ca02c", linewidth=1.6, label=r"$f(t, \hat{z})$")
            ax_ctrl.axvline(T, color="0.4", linestyle="--", linewidth=1.1)
            ax_ctrl.axhline(0.0, color="0.5", linewidth=0.7)
            cursor_line = ax_ctrl.axvline(0.0, color="tab:red", linewidth=1.6)
            ax_ctrl.set_xlim(0.0, t_end)
            f_lim = max(float(np.max(np.abs(f_anchor_t))) * 1.15, 0.5)
            ax_ctrl.set_ylim(-f_lim, f_lim)
            ax_ctrl.set_xlabel("Time $t$")
            ax_ctrl.set_ylabel(r"$f(t, \hat{z})$")
            ax_ctrl.set_title(r"Boundary Control ($f = 0$ for $t > T$)", fontsize=9.8)
            ax_ctrl.grid(True, alpha=0.3)
            ax_ctrl.legend(loc="upper right", fontsize=8)

            rendered_unique: dict[int, Image.Image] = {}
            for m in range(n_g):
                t_cur = times_all[gif_idx[m]]
                while cf_u_holder:
                    cf_u_holder.pop().remove()
                while cf_v_holder:
                    cf_v_holder.pop().remove()
                while wf_u_holder:
                    wf_u_holder.pop().remove()
                while wf_v_holder:
                    wf_v_holder.pop().remove()

                cf_u_holder.append(
                    ax_u.tricontourf(tri, u_sub[m], levels=levels_u, cmap=cmap, norm=norm_u, extend="both", zorder=1)
                )
                cf_v_holder.append(
                    ax_v.tricontourf(tri, v_sub[m], levels=levels_v, cmap=cmap, norm=norm_v, extend="both", zorder=1)
                )
                if t_cur > T + 0.03:
                    wf_u_holder.append(
                        ax_u.contour(
                            X_eik, Y_eik, D_eik, levels=[t_cur - T], colors=["lime"],
                            linestyles="--", linewidths=1.3, zorder=5,
                        )
                    )
                    wf_v_holder.append(
                        ax_v.contour(
                            X_eik, Y_eik, D_eik, levels=[t_cur - T], colors=["lime"],
                            linestyles="--", linewidths=1.3, zorder=5,
                        )
                    )

                line_u.set_ydata(u_line_gif[m])
                line_v.set_ydata(v_line_gif[m])
                cursor_line.set_xdata([t_cur, t_cur])

                if m == gif_idx_T:
                    tag = "  [FOCUSED: u ~ 0, du/dt ~ delta]"
                elif t_cur < T:
                    tag = "  [focusing]"
                else:
                    tag = "  [Green's radiation]"
                title_u.set_text(rf"$u^f(t, x)$   |   $t = {t_cur:.2f} / {T:.2f}$")
                title_v.set_text(rf"$\partial_t u^f(t, x)${tag}")

                fig.canvas.draw()
                rgba = np.asarray(fig.canvas.buffer_rgba())
                rendered_unique[m] = Image.fromarray(rgba[:, :, :3].copy())
            plt.close(fig)

            all_frames = [rendered_unique[m] for m in frame_order]
            save_fixed_palette_gif(all_frames, out_gif, fps=int(args.fps))
            print(
                f"Saved GIF: {out_gif} ({out_gif.stat().st_size / 1e6:.2f} MB, {len(all_frames)} frames)",
                flush=True,
            )


if __name__ == "__main__":
    main()
