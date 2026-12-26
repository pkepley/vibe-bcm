"""Generate an animated GIF of the wave u^f(t, x) driven by f solving (K_tilde + alpha G) f = b.

Supports two active-boundary configurations on the curved P2 unit disk (c = 1):
  - ``--gamma full`` (default): full boundary Gamma = dOmega (reuses ``outputs/bcm_disk_traces.h5``)
  - ``--gamma quarter-arc``: partial boundary Gamma = first-quadrant quarter-circle arc
    ``{(cos theta, sin theta) : 0 <= theta <= pi/2}``, where u^f(T, x) steers to the partial
    domain-of-influence indicator ``1_{M(T)}`` with a sharp curved shadow boundary in Q3.

Renders:
  - Left: 2D curved P2 wave field u^f(t, x) on the unit disk (with Gamma and dM(tau) highlighted)
  - Top-right: 1D cross-section vs. exact target indicator ``1_{M(tau)}``
  - Bottom-right: Mean boundary Neumann flux control ``f_bar(t)`` with moving time cursor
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

from bcm import (
    BoundaryControlSpace,
    CircularArcCurve,
    BSplineBasis,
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
    solve_control_problem,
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


def dist_to_quarter_arc(x: np.ndarray, y: np.ndarray, radius: float = 1.0) -> np.ndarray:
    """Exact Euclidean distance from ``(x, y)`` inside the disk to the Q1 arc ``r=R, x>=0, y>=0``."""
    r = np.hypot(x, y)
    in_q1 = (x >= 0.0) & (y >= 0.0)
    d_q1 = np.abs(radius - r)
    d_p0 = np.hypot(x - radius, y)
    d_p90 = np.hypot(x, y - radius)
    return np.where(in_q1, d_q1, np.minimum(d_p0, d_p90))


def exact_quarter_arc_influence_area(tau: float, radius: float = 1.0, n_grid: int = 1200) -> float:
    """Compute high-accuracy Euclidean area of ``M(tau) = {x in disk : dist(x, Q1 arc) <= tau}``."""
    pts = np.linspace(-radius, radius, n_grid)
    dx = (2.0 * radius) / (n_grid - 1)
    X, Y = np.meshgrid(pts, pts)
    inside_disk = (X * X + Y * Y) <= radius * radius
    inside_m = inside_disk & (dist_to_quarter_arc(X, Y, radius) <= tau)
    return float(np.sum(inside_m) * (dx * dx))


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Animate the BC control wave solving (K + alpha G) f = b")
    parser.add_argument(
        "--gamma",
        choices=("full", "quarter-arc"),
        default="full",
        help="Active boundary Gamma on the curved P2 unit disk",
    )
    parser.add_argument("--h5", type=Path, default=None, help="Archived trace HDF5 path")
    parser.add_argument(
        "--bc-type",
        choices=("neumann", "dirichlet"),
        default="neumann",
        help="Boundary data type: 'neumann' (N-to-D, default) or 'dirichlet' (D-to-N)",
    )
    parser.add_argument("--alpha", type=float, default=None, help="Tikhonov regularization parameter")
    parser.add_argument(
        "--tau",
        type=float,
        default=None,
        help="Optional support constraint tau in (0, T]. Default None solves full unmasked K f = b.",
    )
    parser.add_argument("--T", type=float, default=1.2, help="Control time horizon T")
    parser.add_argument("--n-ts", type=int, default=None, help="Number of temporal B-splines (default: 50 for D-to-N, 33 for N-to-D)")
    parser.add_argument(
        "--spline-degree",
        type=int,
        choices=(3, 4, 5),
        default=None,
        help="Temporal cardinal B-spline degree p (default: 5 for D-to-N, 3 for N-to-D).",
    )
    parser.add_argument("--substeps", type=int, default=None, help="Recording substeps per temporal spline dt_s")
    parser.add_argument("--h-scale", type=float, default=None, help="Mesh h_scale (default 0.14 full / 0.12 arc)")
    parser.add_argument("--control-degree", type=int, default=1, help="Spatial boundary control degree (1 or 2)")
    parser.add_argument("--n-xs", type=int, default=None, help="Spatial control DOFs for geometric basis")
    parser.add_argument(
        "--acquisition-mode",
        choices=("discrete_receivers", "exact_galerkin"),
        default="discrete_receivers",
        help="Boundary acquisition mode (default: discrete_receivers; exact_galerkin for verification)",
    )
    parser.add_argument("--receiver-oversampling", type=float, default=2.0, help="Discrete receiver oversampling ratio")
    parser.add_argument(
        "--noise-level-rel",
        type=float,
        default=0.0,
        help="Relative Gaussian noise injected into D before inversion (0.0 = noise-free)",
    )
    parser.add_argument("--noise-seed", type=int, default=0, help="PRNG seed for trace noise")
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
    parser.add_argument("--beta-t", type=float, default=None, help="Temporal H^1 derivative weight (default 0.0 for --reg-norm h1).")
    parser.add_argument("--beta-x", type=float, default=None, help="Spatial H^1 derivative weight (default (2*h_x)^2 for --reg-norm h1).")
    parser.add_argument("--solver", choices=("cg", "direct"), default="cg", help="Control linear solver")
    parser.add_argument("--subdivide", type=int, default=None, help="Sub-triangulation level for 2D rendering")
    parser.add_argument("--workers", type=int, default=4, help="Single-core workers for trace recording")
    parser.add_argument("--fps", type=int, default=18, help="GIF frames per second")
    parser.add_argument("--n-levels", type=int, default=33, help="Fixed number of clamped wave color contour levels")
    parser.add_argument("--n-frames", type=int, default=96, help="Approximate number of animation frames on [0, T]")
    parser.add_argument("--hold-frames", type=int, default=20, help="Extra paused frames at t = T")
    parser.add_argument("--output-gif", type=Path, default=None)
    parser.add_argument("--output-strip", type=Path, default=None)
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
    n_ts_cfg: int = int(args.n_ts) if args.n_ts is not None else (50 if bc_type == "dirichlet" else 33)
    deg_suffix = f"_p{p_deg}" if p_deg != 3 else ""
    fine_suffix = "_fine" if bc_type == "dirichlet" else ""
    bc_suffix = ("_dton" if bc_type == "dirichlet" else "") + deg_suffix + fine_suffix
    alpha_cfg = float(args.alpha) if args.alpha is not None else (1e-3 if bc_type == "dirichlet" else 1e-5)
    substeps_cfg = int(args.substeps) if args.substeps is not None else (10 if bc_type == "dirichlet" else 8)

    is_arc = args.gamma == "quarter-arc"
    is_disc = args.acquisition_mode == "discrete_receivers"
    tag_mode = "_discrete" if is_disc else ""
    extra_sfx = (f"_u{r_unc_eff}" if r_unc_eff > 0 else "") + (
        "_h1" if args.reg_norm == "h1" else ""
    )
    if args.h5 is None:
        args.h5 = Path(
            f"outputs/bcm_disk_quarter_arc{tag_mode}{bc_suffix}_traces.h5"
            if is_arc
            else f"outputs/bcm_disk{tag_mode}{bc_suffix}_traces.h5"
        )
    if args.output_gif is None:
        args.output_gif = Path(
            f"outputs/bcm_control_wave_disk_quarter_arc{bc_suffix}{extra_sfx}.gif"
            if is_arc
            else f"outputs/bcm_control_wave_disk{bc_suffix}{extra_sfx}.gif"
        )
    if args.output_strip is None:
        args.output_strip = Path(
            f"outputs/bcm_control_wave_disk_quarter_arc{bc_suffix}{extra_sfx}_snapshots.png"
            if is_arc
            else f"outputs/bcm_control_wave{bc_suffix}{extra_sfx}_snapshots.png"
        )

    mesh_builder = create_adapted_disk_with_arc_2d if is_arc else create_adapted_disk_2d
    default_h = float(args.h_scale) if args.h_scale is not None else (0.12 if is_arc else 0.14)
    curve = (
        CircularArcCurve((0.0, 0.0), 1.0, 0.0, 0.5 * math.pi, closed=False)
        if is_arc
        else CircularArcCurve((0.0, 0.0), 1.0, 0.0, closed=True)
    )
    if args.n_xs is not None:
        n_xs_cfg = int(args.n_xs)
    else:
        n_panels_def = max(6, int(round(curve.length / default_h)))
        n_xs_cfg = (
            args.control_degree * n_panels_def
            if curve.closed
            else args.control_degree * n_panels_def + 1
        )
    geom_basis_cfg = GeometricBoundaryBasis.uniform(curve, n_xs=n_xs_cfg, degree=int(args.control_degree))

    # 1. Load archived traces (or record if missing)
    if args.h5.exists():
        print(f"Loading archived traces from {args.h5} ...")
        ds = TraceDataset.load(args.h5)
        h_scale = float(ds.metadata.get("h_scale", default_h))
        control_degree = int(ds.metadata.get("control_degree", args.control_degree))
    else:
        # For D-to-N discrete receivers, refine the FEM mesh to >= 2 edges per control panel
        h_scale = (0.5 * default_h) if (bc_type == "dirichlet" and is_disc and args.h_scale is None) else default_h
        print(
            f"Recording curved P2 unit disk traces (gamma={args.gamma}, bc={bc_type}, mode={args.acquisition_mode}, "
            f"h_scale={h_scale}, ctrl_deg={args.control_degree}, n_ts={n_ts_cfg}, "
            f"substeps={substeps_cfg}, workers={args.workers}) ...",
            flush=True,
        )
        control_degree = int(args.control_degree)
        basis_rec = BSplineBasis(T=args.T, n_ts=n_ts_cfg, degree=p_deg)
        grid_rec = basis_rec.recording_grid(substeps_per_spline=substeps_cfg)
        r_tags = (1, 2) if (bc_type == "dirichlet" and is_arc) else None
        if is_disc:
            dt_fem_rec = grid_rec.dt_r * 0.83  # non-commensurate
            factory = WaveSolverWorkerFactory(
                mesh_factory=partial(mesh_builder, h_scale=h_scale, mesh_order=2),
                time_config=TimeStepperConfig.suzuki4(dt=dt_fem_rec, t_end=2.0 * args.T + 2.0 * dt_fem_rec),
                solver_config=SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0),
                c=1.0,
                gamma_tags=1,
                acquisition_mode="discrete_receivers",
                geom_basis=geom_basis_cfg,
                receiver_oversampling=float(args.receiver_oversampling),
                bc_type=bc_type,  # type: ignore[arg-type]
                receiver_aperture_tags=r_tags,
            )
        else:
            factory = WaveSolverWorkerFactory(
                mesh_factory=partial(mesh_builder, h_scale=h_scale, mesh_order=2),
                time_config=TimeStepperConfig.suzuki4(dt=grid_rec.dt_r, t_end=2.0 * args.T, n_steps=grid_rec.n_tr - 1),
                solver_config=SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0),
                c=1.0,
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
            archive_path=args.h5,
            metadata={
                "geometry": f"unit_disk_p2_{args.gamma}",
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

    if r_unc_eff != 0:
        ds = ds.with_right_unclamped(r_unc_eff)
        print(
            f"Temporal basis re-interpreted with right_unclamped={ds.right_unclamped} "
            f"(N_ts={ds.n_ts}, min_active_tau={ds.basis.min_active_tau:.4f})",
            flush=True,
        )

    ds_use, _ = inject_dataset_noise(ds, args.noise_level_rel, seed=args.noise_seed)
    D_use = ds_use.D
    recip = check_discrete_reciprocity(D_use)
    print(
        f"Trace diagnostics (bc={ds.bc_type}, mode={ds.metadata.get('acquisition_mode', args.acquisition_mode)}, "
        f"noise={args.noise_level_rel:.1e}): reciprocity max rel err = {recip.max_rel_error:.3e}",
        flush=True,
    )

    basis = ds.basis
    grid = ds.grid
    T = basis.T

    # 2. Inversion purely from archived control basis (no FEM mesh needed in discrete_receivers mode!)
    inv_basis: Any
    if ds.control_basis is not None:
        inv_basis = ds.control_basis
    else:
        bundle_leg = mesh_builder(h_scale=h_scale, mesh_order=2, comm=MPI.COMM_SELF)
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
        assert inv_basis.n_xs == ds.n_xs, f"Mesh DOF mismatch ({inv_basis.n_xs} vs {ds.n_xs}); delete {args.h5}."

    conn = assemble_connecting_matrix(D_use, basis, grid, quadrature="auto")
    if args.reg_norm == "h1":
        if hasattr(inv_basis, "h_panel"):
            h_x_ctrl = float(inv_basis.h_panel)
        else:
            pts_b = np.asarray(inv_basis.dof_coords[:, :2], dtype=np.float64)
            dists_b = np.linalg.norm(pts_b[:, None, :] - pts_b[None, :, :], axis=2)
            h_x_ctrl = float(np.median(np.sort(dists_b, axis=1)[:, 1]))
        beta_t_eff = 0.0 if args.beta_t is None else float(args.beta_t)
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
    alpha_floor = max(1.2 * est_op.delta_op, 1.5 * spec_g.spd_alpha_floor)
    print(
        f"Assembled K_tilde ({conn.size}x{conn.size}) in {conn.assembly_time:.2f}s, "
        f"asymmetry={conn.asymmetry_rel:.3e}, gen_lmin={spec_g.lambda_min:.3e}, delta_op={est_op.delta_op:.3e}",
        flush=True,
    )

    if args.tau is None:
        active = np.arange(conn.size, dtype=np.int64)
        tau_eff = T
    else:
        active = compute_support_mask(basis, inv_basis, tau=float(args.tau))
        tau_eff = float(args.tau)

    alpha_use = max(alpha_cfg, alpha_floor) if (args.noise_level_rel > 0.0 or spec_g.spd_alpha_floor > 0.0) else alpha_cfg
    ctrl_res = solve_control_problem(
        conn.K_tilde,
        G,
        b,
        active_indices=active,
        alpha=alpha_use,
        n_ts=basis.n_ts,
        n_xs=inv_basis.n_xs,
        solver=args.solver,
        preconditioner="gram_lu",
        rtol=1e-12,
        alpha_floor=spec_g.spd_alpha_floor,
    )
    assert ctrl_res.converged, f"Control solve failed to converge (rel_res={ctrl_res.rel_residual:.2e})"

    if is_arc:
        exact_area = exact_quarter_arc_influence_area(tau_eff)
        target_label = rf"Target $\mathbf{{1}}_{{M(\tau)}}$ ($\tau={tau_eff:.2f}$, Q1 arc)"
    else:
        exact_area = math.pi * tau_eff * (2.0 - tau_eff) if tau_eff < 1.0 else math.pi
        target_label = (
            r"Full disk target $u(T, x) \equiv 1$"
            if tau_eff >= 1.0
            else rf"Target $\mathbf{{1}}_{{M(\tau)}}$ ($\tau={tau_eff:.2f}$)"
        )

    print(
        f"Solved control (gamma={args.gamma}, solver={args.solver}): alpha={alpha_use:.2e}, "
        f"active={active.size}/{conn.size}, iters={ctrl_res.n_iters}, "
        f"solve={ctrl_res.solve_time:.2f}s, rel_res={ctrl_res.rel_residual:.2e}",
        flush=True,
    )
    print(
        f"Recovered volume m_hat = {ctrl_res.volume_estimate:.6f} "
        f"(exact |M({tau_eff:.2f})| = {exact_area:.6f}, "
        f"rel err = {100*abs(ctrl_res.volume_estimate - exact_area)/exact_area:.3f}%)"
    )

    # 3. Independent finer reference mesh & WaveSolver for wave-steering replay (IC-1 replay fix!)
    h_replay = 0.72 * h_scale if ds.control_basis is not None else h_scale
    bundle = mesh_builder(h_scale=h_replay, mesh_order=2, comm=MPI.COMM_SELF)
    problem = WaveProblem(mesh=bundle.mesh, c=1.0, bc_type=ds.bc_type)
    time_cfg = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=T, n_steps=grid.n_tr_T - 1)
    solver_cfg = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    with WaveSolver(problem, time_cfg, solver_cfg) as solver:
        solver.assemble()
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

        # 4. Run forward solver on [0, T] driven by f_alpha and record snapshots
        F_mat = ctrl_res.f_full  # (N_ts, N_xs)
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

        print(f"Final state u^f(T): min={u_final.min():.4f}, max={u_final.max():.4f}")

        # 5. Precompute curved P2 sub-triangulation & 1D cross-section values
        subdiv = int(args.subdivide) if args.subdivide is not None else (2 if h_scale <= 0.06 else 3)
        tri, phi_fe, dofmap_cells, _ = _build_subtriangulation_and_eval_matrix(
            bundle.mesh, solver.V, subdivide=subdiv
        )
        sub_frames = np.empty((snaps_arr.shape[0], tri.x.shape[0]), dtype=np.float64)
        for k in range(snaps_arr.shape[0]):
            sub_frames[k] = (snaps_arr[k][dofmap_cells] @ phi_fe.T).ravel()

        s_line = np.linspace(-0.998, 0.998, 221)
        line_pts = np.zeros((s_line.size, 3), dtype=np.float64)
        if is_arc:
            # Sample along the symmetry diagonal y = x from Q3 shadow (-1/sqrt2, -1/sqrt2) to arc midpoint (+1/sqrt2, +1/sqrt2)
            inv_s2 = 1.0 / math.sqrt(2.0)
            line_pts[:, 0] = s_line * inv_s2
            line_pts[:, 1] = s_line * inv_s2
            d_line = dist_to_quarter_arc(line_pts[:, 0], line_pts[:, 1])
            target_line = np.where(d_line <= tau_eff, 1.0, 0.0)
            line_xlabel = r"Signed radius $s$ along diagonal $y = x$ (arc at $s = +1$)"
            line_legend_loc = "lower left"
            line_curve_label = r"$u^{f_\alpha}(t, s/\sqrt{2}, s/\sqrt{2})$"
        else:
            line_pts[:, 0] = s_line
            target_line = np.where(np.abs(s_line) >= max(0.0, 1.0 - tau_eff), 1.0, 0.0)
            line_xlabel = "$x$ (diameter $y = 0$)"
            line_legend_loc = "lower center"
            line_curve_label = r"$u^{f_\alpha}(t, x, 0)$"

        u_fn = fem.Function(solver.V)
        line_frames = np.empty((snaps_arr.shape[0], s_line.size), dtype=np.float64)
        for k in range(snaps_arr.shape[0]):
            u_fn.x.array[:n_owned] = snaps_arr[k]
            line_frames[k] = evaluate_on_points(bundle.mesh, u_fn, line_pts)

        # Spatially averaged boundary flux control f_bar(t) = (1/|Gamma|) int_Gamma f(t, x) dS_e
        t_dense = np.linspace(0.0, T, 401)
        B_dense = basis.eval_matrix(t_dense)
        f_mean_spatial = (F_mat @ cs.b_x) / cs.measure
        f_bar_t = f_mean_spatial @ B_dense

        # Fixed symmetric color scale & clamped discrete contour levels (odd count centers white at u=0)
        vmax_wave = float(np.percentile(np.abs(sub_frames), 99.5))
        vmax = max(1.35, min(2.2, math.ceil(vmax_wave * 10.0) / 10.0))
        vmin = -vmax
        n_levels = int(args.n_levels)
        levels = np.linspace(vmin, vmax, n_levels + 1)
        wave_cmap = plt.get_cmap("RdBu_r")
        wave_norm = mcolors.BoundaryNorm(levels, ncolors=wave_cmap.N, clip=True)

        theta_c = np.linspace(0.0, 2.0 * math.pi, 240)
        theta_arc = np.linspace(0.0, 0.5 * math.pi, 80)

        # Precompute domain-of-influence boundary contour on fine grid for quarter-arc
        gx = np.linspace(-1.02, 1.02, 240)
        GX, GY = np.meshgrid(gx, gx)
        dist_grid = np.where(GX * GX + GY * GY <= 1.0, dist_to_quarter_arc(GX, GY), np.nan)

        def _decorate_disk(ax_d: plt.Axes, show_legend: bool = False) -> None:
            ax_d.plot(np.cos(theta_c), np.sin(theta_c), "k-", linewidth=1.1)
            if is_arc:
                ax_d.plot(
                    np.cos(theta_arc),
                    np.sin(theta_arc),
                    color="#1a9850",
                    linewidth=3.2,
                    label=r"Active $\Gamma$ (quarter arc)",
                )
                if tau_eff < math.sqrt(2.0 + math.sqrt(2.0)):
                    ax_d.contour(
                        GX,
                        GY,
                        dist_grid,
                        levels=[tau_eff],
                        colors="k",
                        linestyles="--",
                        linewidths=1.2,
                    )
                    if show_legend:
                        ax_d.plot([], [], "k--", linewidth=1.2, label=rf"$\partial M(\tau)$ ($\tau={tau_eff:.2f}$)")
            elif tau_eff < 1.0:
                r_in_wave = 1.0 - tau_eff
                ax_d.plot(
                    r_in_wave * np.cos(theta_c),
                    r_in_wave * np.sin(theta_c),
                    "k--",
                    linewidth=1.1,
                    alpha=0.8,
                )
            if show_legend and is_arc:
                ax_d.legend(loc="lower left", fontsize=8, framealpha=0.9)

        # 6. Save static 6-frame snapshot strip
        strip_indices = np.linspace(0, len(times_arr) - 1, 6).round().astype(int)
        fig_s, axes_s = plt.subplots(1, 6, figsize=(16.5, 3.25))
        for ax_s, idx_f in zip(axes_s, strip_indices, strict=True):
            tpc = ax_s.tricontourf(
                tri, sub_frames[idx_f], levels=levels, cmap=wave_cmap, norm=wave_norm, extend="both"
            )
            _decorate_disk(ax_s, show_legend=False)
            ax_s.set_aspect("equal")
            ax_s.set_xlim(-1.06, 1.06)
            ax_s.set_ylim(-1.06, 1.06)
            ax_s.set_xticks([])
            ax_s.set_yticks([])
            ax_s.set_title(f"$t = {times_arr[idx_f]:.2f}$", fontsize=10)
        cbar_s = fig_s.colorbar(tpc, ax=axes_s, fraction=0.018, pad=0.02)
        cbar_s.set_label(r"$u^{f_\alpha}(t, x)$")
        gamma_desc = r"$\Gamma$ = quarter-circle arc" if is_arc else r"$\Gamma = \partial\Omega$"
        mode_desc = "discrete receivers" if ds.control_basis is not None else "exact Galerkin"
        noise_desc = "noise-free" if args.noise_level_rel == 0.0 else rf"noise $\sigma_{{\mathrm{{rel}}}}={args.noise_level_rel:.1e}$"
        fig_s.suptitle(
            rf"Boundary Control Wave Solving $(\tilde{{K}} + \alpha G)f_\alpha = b$ "
            rf"({gamma_desc}, {mode_desc}, {noise_desc}, $\alpha={alpha_use:.2e}$, $\hat{{m}}={ctrl_res.volume_estimate:.4f}$ vs. exact ${exact_area:.4f}$)",
            fontsize=11.0,
        )
        args.output_strip.parent.mkdir(parents=True, exist_ok=True)
        fig_s.savefig(args.output_strip, dpi=150, bbox_inches="tight")
        plt.close(fig_s)

        # 7. Render 2-column animated GIF with clamped contour levels & single shared global palette
        frame_order = list(range(len(times_arr))) + [len(times_arr) - 1] * max(0, args.hold_frames)

        fig = plt.figure(figsize=(11.8, 5.4), dpi=120)
        gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0], height_ratios=[1.1, 0.9], wspace=0.42, hspace=0.50)
        ax_field = fig.add_subplot(gs[:, 0])
        ax_line = fig.add_subplot(gs[0, 1])
        ax_ctrl = fig.add_subplot(gs[1, 1])

        cf_holder: list[object] = [
            ax_field.tricontourf(
                tri, sub_frames[0], levels=levels, cmap=wave_cmap, norm=wave_norm, extend="both", zorder=1
            )
        ]
        _decorate_disk(ax_field, show_legend=True)
        ax_field.set_aspect("equal")
        ax_field.set_xlim(-1.06, 1.06)
        ax_field.set_ylim(-1.06, 1.06)
        ax_field.set_xlabel("$x$")
        ax_field.set_ylabel("$y$")
        title_field = ax_field.set_title(rf"$u^{{f_\alpha}}(t, x)$   |   $t = 0.00 / {T:.2f}$", fontsize=11)
        sm = plt.cm.ScalarMappable(cmap=wave_cmap, norm=wave_norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax_field, fraction=0.046, pad=0.04, extend="both")
        cbar.set_label(r"$u^{f_\alpha}(t, x)$")
        cbar.ax.axhline(1.0, color="k", linestyle="--", linewidth=1.1)

        # Cross-section panel
        ax_line.plot(s_line, target_line, "k--", linewidth=1.4, label=target_label)
        (wave_line,) = ax_line.plot(s_line, line_frames[0], color="#1f77b4", linewidth=2.0, label=line_curve_label)
        y_lo = min(-0.18, float(np.min(line_frames)) - 0.12)
        y_hi = max(1.25, float(np.max(line_frames)) + 0.15)
        ax_line.set_xlim(-1.0, 1.0)
        ax_line.set_ylim(y_lo, y_hi)
        ax_line.set_xlabel(line_xlabel)
        ax_line.set_ylabel("$u$")
        ax_line.set_title("Cross-Section Convergence to Target State", fontsize=10)
        ax_line.grid(True, alpha=0.3)
        ax_line.legend(loc=line_legend_loc, fontsize=8)

        # Boundary control panel
        ctrl_lbl = (
            r"Mean Dirichlet trace $\bar{f}_\alpha(t)$"
            if ds.bc_type == "dirichlet"
            else r"Mean boundary flux $\bar{f}_\alpha(t)$"
        )
        ax_ctrl.plot(t_dense, f_bar_t, color="#2ca02c", linewidth=1.6, label=ctrl_lbl)
        ax_ctrl.axhline(0.0, color="0.5", linewidth=0.8)
        cursor_line = ax_ctrl.axvline(0.0, color="tab:red", linewidth=1.6)
        ax_ctrl.set_xlim(0.0, T)
        f_lo = min(-0.18, float(np.min(f_bar_t)) - 0.15)
        f_hi = max(0.5, float(np.max(f_bar_t)) * 1.15)
        ax_ctrl.set_ylim(f_lo, f_hi)
        ax_ctrl.set_xlabel("Time $t$")
        ax_ctrl.set_ylabel(r"$\bar{f}_\alpha(t)$")
        ax_ctrl.set_title(
            rf"Boundary Control ({mode_desc}, {noise_desc}, $\alpha={alpha_use:.2e}$, $\hat{{m}}={ctrl_res.volume_estimate:.4f}$)",
            fontsize=9.2,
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
            wave_line.set_ydata(line_frames[k])
            cursor_line.set_xdata([t_cur, t_cur])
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
