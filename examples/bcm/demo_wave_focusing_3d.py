"""3D N-to-D Boundary Control Wave Focusing & Domain-of-Influence Steering Demo (+ GIF).

Demonstrates both fundamental 3D BC focusing primitives in the heterogeneous 3D Eq. (26)
slow-lens half-space (reusing cached traces from ``demo_wavespeed_and_bdf_3d.py`` when available,
or recording on the fly):
  1. **3D Domain-of-Influence Steering**: solves ``(K_s + alpha G_s) f_slab = b_s`` so the
     propagated 3D wavefield ``u^{f_slab}(T, x)`` converges onto the warped 3D travel-time slab
     ``1_{M(Gamma, s)}``.
  2. **3D Localized Wave-Cap Focusing**: solves ``(K_A + alpha G_A) f_A = b_A`` for
     ``M(Gamma, s) U B(y_0, s + h)`` (using oracle-free 3D first-arrival distances!) and takes
     ``f_cap = f_A - f_slab`` so the 3D wavefield ``u^{f_cap}(t, x)`` converges from ``Gamma``
     and focuses sharply into the localized 3D interior wave cap ``W(y_0, s, h)`` at ``t = T``
     while canceling everywhere outside the focal pocket.

Saves to ``outputs/``:
  1. ``outputs/wave_focusing_3d_slices_<tier>.png`` (xz, yz, xy slices at t=T + 1D focusing profiles)
  2. ``outputs/wave_focusing_3d_snapshots_<tier>.png`` (multi-time evolution strip of 3D focusing)
  3. ``outputs/wave_focusing_3d_<tier>.gif`` (fixed-palette animated GIF of 3D wave-cap focusing)
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
from functools import partial
import io
from pathlib import Path
import resource
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from mpi4py import MPI
import numpy as np
from PIL import Image

from bcm import (
    BoundaryDistanceLookup,
    CubicBSplineBasis,
    DiscreteReceiverGrid2D,
    FEniCSxEikonalOracle,
    GeometricSurfaceBasis,
    PlanarRectPatch,
    TraceDataset,
    WaveSolverWorkerFactory,
    assemble_connecting_matrix,
    build_point_eval_matrix,
    build_spacetime_gram,
    build_volume_rhs,
    compute_support_mask,
    create_adapted_rectangle_with_active_top_2d,
    make_first_arrival_provider,
    make_halfspace_paper_speed,
    make_halfspace_paper_speed_3d,
    make_tau_cap,
    make_tau_slab,
    pick_boundary_distances_from_traces,
    record_response_tensor,
    solve_control_problem,
)
from wave_solver import SolverConfig, TimeStepperConfig, create_box_with_active_top_3d


TIER_SPECS = {
    "smoke": {
        "T": 0.70,
        "dt_s": 0.035,
        "box_xy": 2.2,
        "box_z_min": -1.2,
        "gamma_half": 1.1,
        "mesh_n": (18, 18, 6),
        "basis_nu": 9,
        "rec_g_nu": 32,
        "s_focus": 0.28,
        "h_mult": 3.5,
        "alpha": 2.5e-4,
    },
    "baseline": {
        "T": 0.85,
        "dt_s": 0.025,
        "box_xy": 3.2,
        "box_z_min": -1.6,
        "gamma_half": 1.6,
        "mesh_n": (32, 32, 10),
        "basis_nu": 15,
        "rec_g_nu": 48,
        "s_focus": 0.34,
        "h_mult": 4.0,
        "alpha": 2.5e-4,
    },
}


def _peak_rss_gb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)


def _save_fixed_palette_gif(
    frames_rgb: list[Image.Image],
    out_path: Path,
    fps: int = 12,
    n_palette_samples: int = 12,
) -> None:
    if not frames_rgb:
        return
    sample_idx = np.unique(
        np.linspace(0, len(frames_rgb) - 1, min(n_palette_samples, len(frames_rgb))).round().astype(int)
    )
    w, h = frames_rgb[0].size
    composite = Image.new("RGB", (w, h * len(sample_idx)))
    for row, idx in enumerate(sample_idx):
        composite.paste(frames_rgb[int(idx)], (0, row * h))
    global_pal = composite.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
    q_frames = [fr.quantize(palette=global_pal, dither=Image.Dither.NONE) for fr in frames_rgb]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(15, round(1000.0 / float(fps)))
    q_frames[0].save(
        out_path,
        save_all=True,
        append_images=q_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )


def _propagate_control_slices(
    adapter,
    acq,
    basis: CubicBSplineBasis,
    f_full: np.ndarray,
    E_xz,
    E_yz,
    E_xy,
    n_steps_T: int,
    n_frames: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Propagate a 3D boundary control ``f_full`` over ``[0, T]``, recording 3 orthogonal slices."""
    f_mat = np.asarray(f_full, dtype=np.float64).reshape(basis.n_ts, acq.n_xs)
    CT = acq.C_src.T.tocsr()
    n_owned = int(adapter.solver.V.dofmap.index_map.size_local)

    stride = max(1, n_steps_T // max(1, n_frames - 1))
    # Adjust n_steps_T multiple if needed so final step T is always captured
    rec_steps = list(range(0, n_steps_T + 1, stride))
    if rec_steps[-1] != n_steps_T:
        rec_steps.append(n_steps_T)
    rec_set = {st: idx for idx, st in enumerate(rec_steps)}
    n_rec = len(rec_steps)

    times = np.zeros(n_rec, dtype=np.float64)
    u_xz = np.zeros((n_rec, E_xz.shape[0]), dtype=np.float64)
    u_yz = np.zeros((n_rec, E_yz.shape[0]), dtype=np.float64)
    u_xy = np.zeros((n_rec, E_xy.shape[0]), dtype=np.float64)
    u_final = np.zeros(n_owned, dtype=np.float64)

    def _rhs(t_val: float, out_vec: object) -> bool:
        idx_a, vals_a = basis.eval_active(t_val)
        if idx_a.size == 0:
            return False
        with out_vec.localForm() as loc:  # type: ignore[attr-defined]
            loc.array[:n_owned] = CT @ (vals_a @ f_mat[idx_a, :])
        return True

    def _on_rec(step_idx: int, t_val: float, u_owned: np.ndarray) -> None:
        pos = rec_set.get(step_idx)
        if pos is not None:
            times[pos] = float(t_val)
            u_xz[pos, :] = E_xz @ u_owned
            u_yz[pos, :] = E_yz @ u_owned
            u_xy[pos, :] = E_xy @ u_owned
        if step_idx == n_steps_T:
            u_final[:] = u_owned

    adapter.solver.solve_with_rhs_callable(
        _rhs,
        n_steps=n_steps_T,
        record_every=1,
        on_record=_on_rec,
        return_final_u=False,
        zero_initial_conditions=True,
    )
    return times, u_xz, u_yz, u_xy, u_final


def main() -> None:
    parser = argparse.ArgumentParser(
        description="3D N-to-D Boundary Control Wave Focusing & Domain-of-Influence Steering Demo."
    )
    parser.add_argument("--tier", choices=tuple(TIER_SPECS.keys()), default="baseline")
    parser.add_argument("--target-x", type=float, default=0.0, help="Focal target surface x_1 on Gamma.")
    parser.add_argument("--target-y", type=float, default=0.0, help="Focal target surface x_2 on Gamma.")
    parser.add_argument("--s-focus", type=float, default=None, help="Base slab travel-time depth s.")
    parser.add_argument("--h-mult", type=float, default=None, help="Wave-cap height h in multiples of dt_s.")
    parser.add_argument("--alpha", type=float, default=None, help="Tikhonov regularization parameter.")
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--n-frames", type=int, default=42, help="Number of GIF animation frames.")
    parser.add_argument("--fps", type=int, default=10, help="GIF frames per second.")
    parser.add_argument("--no-gif", action="store_true", help="Skip animated GIF generation.")
    parser.add_argument("--h5-cache", type=Path, default=None, help="Path to cached 3D traces HDF5.")
    parser.add_argument("--force-record", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    t_total = time.perf_counter()
    spec = TIER_SPECS[args.tier]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    c_fn_3d = make_halfspace_paper_speed_3d()
    c_fn_2d = make_halfspace_paper_speed()

    T = float(spec["T"])
    dt_s = float(spec["dt_s"])
    box_xy = float(spec["box_xy"])
    box_z_min = float(spec["box_z_min"])
    gamma_half = float(spec["gamma_half"])
    mesh_n = tuple(spec["mesh_n"])
    basis_nu = int(spec["basis_nu"])
    rec_g_nu = int(spec["rec_g_nu"])
    s_focus = float(args.s_focus) if args.s_focus is not None else float(spec["s_focus"])
    h_mult = float(args.h_mult) if args.h_mult is not None else float(spec["h_mult"])
    alpha_eff = float(args.alpha) if args.alpha is not None else float(spec["alpha"])

    basis = CubicBSplineBasis.from_dt_s(T=T, dt_s=dt_s)
    grid = basis.recording_grid(substeps_per_spline=4)
    dt_fem = grid.dt_r / 2.0
    n_steps_2T = (grid.n_tr - 1) * 2
    n_steps_T = n_steps_2T // 2

    patch_g = PlanarRectPatch(x_bounds=(-gamma_half, gamma_half), y_bounds=(-gamma_half, gamma_half), z=0.0)
    gb = GeometricSurfaceBasis.uniform(patch_g, n_u=basis_nu, n_v=basis_nu, degree=1)
    rec_g = DiscreteReceiverGrid2D.uniform(patch_g, n_u=rec_g_nu, n_v=rec_g_nu, quadrature="gauss_panel")

    mesh_factory = partial(
        create_box_with_active_top_3d,
        x_bounds=(-box_xy, box_xy),
        y_bounds=(-box_xy, box_xy),
        z_bounds=(box_z_min, 0.0),
        gamma_x=(-gamma_half, gamma_half),
        gamma_y=(-gamma_half, gamma_half),
        cell_type="hex",
        n=mesh_n,
    )
    tc = TimeStepperConfig.central_difference(dt=dt_fem, t_end=2.0 * T, n_steps=n_steps_2T)
    sc = SolverConfig(degree=2, mass_lumping=True, record_every=0, check_cfl=True)
    factory = WaveSolverWorkerFactory(
        mesh_factory=mesh_factory,
        time_config=tc,
        solver_config=sc,
        c=c_fn_3d,
        gamma_tags=1,
        acquisition_mode="discrete_receivers",
        geom_basis=gb,
        receivers=rec_g,
        pde_form="non_divergence",
        bc_type="neumann",
    )

    # Reuse wavespeed 3D archive automatically if present
    default_cache = args.output_dir / f"wavespeed_3d_{args.tier}_halfspace_lens_cd.h5"
    archive_path = args.h5_cache if args.h5_cache is not None else default_cache

    t0 = time.perf_counter()
    if archive_path.exists() and not args.force_record:
        print(f"[Focusing 3D] Loading cached 3D traces from {archive_path} ...", flush=True)
        ds = TraceDataset.load(archive_path)
        space = ds.control_basis if ds.control_basis is not None else gb
    else:
        print(
            f"[Focusing 3D] Recording {gb.n_xs} 3D traces on {args.workers} workers -> {archive_path} ...",
            flush=True,
        )
        ds = record_response_tensor(
            basis,
            grid,
            worker_factory=factory,
            n_workers=args.workers,
            store_receiver_traces=True,
            archive_path=archive_path,
        )
        space = ds.control_basis if ds.control_basis is not None else gb
    print(f"[Traces] Ready in {time.perf_counter() - t0:.1f}s (N_xs={space.n_xs}, N_ts={ds.n_ts})", flush=True)

    # 1. Assemble symmetrized connecting matrix, Gram matrix, volume RHS, and oracle-free 3D distances
    t0 = time.perf_counter()
    D_sym = 0.5 * (ds.D + np.transpose(ds.D, (1, 0, 2)))
    conn = assemble_connecting_matrix(D_sym, ds.basis, ds.grid, quadrature="simpson")
    G = build_spacetime_gram(ds.basis.gram_matrix(), space.G_x)
    b_vol = build_volume_rhs(ds.basis, space.b_x)

    fa = pick_boundary_distances_from_traces(
        D_sym,
        ds.grid.times,
        ds.dof_coords,
        ds.dt_s,
        G_x=space.G_x,
        U_rec=ds.U_rec,
        receiver_coords=ds.receiver_coords,
        bc_type="neumann",
        spline_degree=ds.spline_degree,
        spatial_dim=3,
    )
    lookup = BoundaryDistanceLookup.from_provider(
        fa.pts_gamma, make_first_arrival_provider(fa), is_exact_metric=False
    )

    # Snap requested target (target_x, target_y) to nearest control node on Gamma
    all_xy = space.dof_coords[:, :2]
    i_tgt = int(np.argmin(np.hypot(all_xy[:, 0] - args.target_x, all_xy[:, 1] - args.target_y)))
    y0 = np.array([float(space.dof_coords[i_tgt, 0]), float(space.dof_coords[i_tgt, 1]), 0.0], dtype=np.float64)
    h_cap = h_mult * ds.dt_s

    tau_slab = make_tau_slab(s_focus, ds.T)
    tau_A = make_tau_cap(y0, s_focus, h_cap, lookup.distance_from(y0), ds.T, is_exact_cap_profile=False)

    idx_slab = compute_support_mask(ds.basis, space, tau_slab, support_mode="nodal")
    idx_A = compute_support_mask(ds.basis, space, tau_A, support_mode="nodal")

    res_slab = solve_control_problem(conn.K_tilde, G, b_vol, idx_slab, alpha_eff, solver="direct")
    res_A = solve_control_problem(conn.K_tilde, G, b_vol, idx_A, alpha_eff, solver="direct")
    f_slab = res_slab.f_full
    f_cap = res_A.f_full - res_slab.f_full
    vol_slab_bc = float(res_slab.volume_estimate)
    vol_cap_bc = float(res_A.volume_estimate - res_slab.volume_estimate)
    print(
        f"[Control] Solved slab (|I|={idx_slab.size:,}, V_slab={vol_slab_bc:.4f}) & "
        f"cap (|I_A|={idx_A.size:,}, V_cap={vol_cap_bc:.4f}, y0=({y0[0]:.2f},{y0[1]:.2f}), "
        f"s={s_focus:.2f}, h={h_cap:.3f}) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    # Evaluation-only axisymmetric 2D meridional eikonal oracle for exact warped geodesic contours
    lim_xy = min(gamma_half + 0.15, box_xy - 0.20)
    z_min_plot = max(box_z_min + 0.15, -0.95)
    rho_max_oracle = float(np.hypot(lim_xy, lim_xy)) + 0.35
    ref_bundle = create_adapted_rectangle_with_active_top_2d(
        x_bounds=(-rho_max_oracle, rho_max_oracle),
        y_bounds=(-1.2, 0.0),
        gamma_x=(-gamma_half, gamma_half),
        c_func=c_fn_2d,
        h_scale=0.08,
        h_min=0.04,
        h_max=0.12,
        comm=MPI.COMM_SELF,
        mesh_order=1,
    )
    oracle_2d = FEniCSxEikonalOracle(
        ref_bundle.mesh,
        c=c_fn_2d,
        facet_tags=ref_bundle.facet_tags,
        gamma_tags=1,
        eikonal_degree=2,
    )
    try:
        # Exact focal point depth along normal geodesic from y0
        rho0 = float(np.hypot(y0[0], y0[1]))
        pt_foc_2d = oracle_2d.normal_geodesic_point(
            np.array([rho0, 0.0]), np.array([0.0, -1.0]), s_focus + 0.5 * h_cap, c_fn_2d.c_and_grad
        )
        z_focus = float(pt_foc_2d[1])
        r_foc_xy = float(pt_foc_2d[0])
        x_focus = (y0[0] / rho0 * r_foc_xy) if rho0 > 1e-12 else 0.0
        y_focus = (y0[1] / rho0 * r_foc_xy) if rho0 > 1e-12 else 0.0
        print(
            f"[Focal Target] Exact Phi_c(y0, s+h/2) = ({x_focus:.3f}, {y_focus:.3f}, {z_focus:.3f})",
            flush=True,
        )

        # Build 3 orthogonal evaluation slice grids
        n_xy_p, n_z_p = 85, 55
        ax_xy = np.linspace(-lim_xy, lim_xy, n_xy_p)
        ax_z = np.linspace(z_min_plot, 0.0, n_z_p)

        X1_xz, X3_xz = np.meshgrid(ax_xy, ax_z, indexing="xy")
        pts_xz = np.column_stack([X1_xz.ravel(), np.full(X1_xz.size, y_focus), X3_xz.ravel()])

        X2_yz, X3_yz = np.meshgrid(ax_xy, ax_z, indexing="xy")
        pts_yz = np.column_stack([np.full(X2_yz.size, x_focus), X2_yz.ravel(), X3_yz.ravel()])

        X1_xy, X2_xy = np.meshgrid(ax_xy, ax_xy, indexing="xy")
        pts_xy = np.column_stack([X1_xy.ravel(), X2_xy.ravel(), np.full(X1_xy.size, z_focus)])

        # Exact warped geodesic distances on xz slice (exact for y0 = (0, 0))
        d_gam_xz = oracle_2d.distance_to_gamma(np.column_stack([np.abs(X1_xz.ravel()), X3_xz.ravel()])).reshape(X1_xz.shape)
        d_y0_xz = oracle_2d.distance_from_point(
            np.array([rho0, 0.0]), np.column_stack([np.hypot(X1_xz.ravel() - y0[0], 0.0) if rho0 < 1e-12 else np.abs(X1_xz.ravel()), X3_xz.ravel()])
        ).reshape(X1_xz.shape)
        d_gam_xy = oracle_2d.distance_to_gamma(
            np.column_stack([np.hypot(X1_xy.ravel(), X2_xy.ravel()), np.full(X1_xy.size, z_focus)])
        ).reshape(X1_xy.shape)
        d_y0_xy = oracle_2d.distance_from_point(
            np.array([0.0, 0.0]),
            np.column_stack([np.hypot(X1_xy.ravel() - y0[0], X2_xy.ravel() - y0[1]), np.full(X1_xy.size, z_focus)]),
        ).reshape(X1_xy.shape)

        # 2. Propagate BOTH f_slab and f_cap forward in 3D on Hex Q2 GLL mesh
        t0 = time.perf_counter()
        ad, acq = factory()
        try:
            mesh = ad.solver.problem.mesh
            V = ad.solver.V
            E_xz = build_point_eval_matrix(mesh, V, pts_xz)
            E_yz = build_point_eval_matrix(mesh, V, pts_yz)
            E_xy = build_point_eval_matrix(mesh, V, pts_xy)

            _t_s, slab_xz, slab_yz, slab_xy, u_slab_T = _propagate_control_slices(
                ad, acq, ds.basis, f_slab, E_xz, E_yz, E_xy, n_steps_T, n_frames=5
            )
            times_cap, cap_xz, cap_yz, cap_xy, u_cap_T = _propagate_control_slices(
                ad, acq, ds.basis, f_cap, E_xz, E_yz, E_xy, n_steps_T, n_frames=args.n_frames
            )

            # Verify exact 3D volume integrals against BC quadratic forms
            ones_v = np.ones_like(u_slab_T)
            vol_slab_fem = float(np.dot(ones_v, ad.solver.apply_mass_vector(u_slab_T)))
            vol_cap_fem = float(np.dot(ones_v, ad.solver.apply_mass_vector(u_cap_T)))
        finally:
            ad.close()
        print(
            f"[Propagate 3D] 2 full 3D wave solves finished in {time.perf_counter() - t0:.1f}s "
            f"(slab <1,u>_M={vol_slab_fem:.4f} vs BC={vol_slab_bc:.4f}; "
            f"cap <1,u>_M={vol_cap_fem:.4f} vs BC={vol_cap_bc:.4f})",
            flush=True,
        )

        # Focusing diagnostics at t = T
        cap_xz_T = cap_xz[-1].reshape(X1_xz.shape)
        cap_yz_T = cap_yz[-1].reshape(X2_yz.shape)
        cap_xy_T = cap_xy[-1].reshape(X1_xy.shape)
        slab_xz_T = slab_xz[-1].reshape(X1_xz.shape)
        slab_yz_T = slab_yz[-1].reshape(X2_yz.shape)
        slab_xy_T = slab_xy[-1].reshape(X1_xy.shape)

        in_cap_xz = (d_gam_xz > s_focus) & (d_y0_xz <= s_focus + h_cap)
        outside_cap_xz = np.hypot(X1_xz - x_focus, X3_xz - z_focus) > 0.35
        peak_val = float(np.max(cap_xz_T))
        peak_idx = np.unravel_index(int(np.argmax(cap_xz_T)), cap_xz_T.shape)
        peak_x, peak_z = float(X1_xz[peak_idx]), float(X3_xz[peak_idx])
        bg_rms = float(np.sqrt(np.mean(cap_xz_T[outside_cap_xz] ** 2)))
        contrast = peak_val / max(bg_rms, 1e-12)
        print(
            f"[Focus Metrics] Peak u^f_cap(T)={peak_val:.3f} at (x={peak_x:.3f}, z={peak_z:.3f}) "
            f"vs target ({x_focus:.3f}, {z_focus:.3f}); background RMS={bg_rms:.4f}, contrast={contrast:.1f}x",
            flush=True,
        )

        # ---- Plot 1: Orthogonal t = T slices for Slab Steering & Wave-Cap Focusing + 1D profiles ----
        fig, axes = plt.subplots(3, 3, figsize=(15.5, 11.8))
        for col_i, (U, V_ax, data_s, data_c, xl, yl, slabel, inv_y, cont_gam, cont_y0) in enumerate([
            (X1_xz, -X3_xz, slab_xz_T, cap_xz_T, "$x_1$", "Depth $-x_3$", "$xz$-slice ($x_2 = y_{0,2}$)", True, d_gam_xz, d_y0_xz),
            (X2_yz, -X3_yz, slab_yz_T, cap_yz_T, "$x_2$", "Depth $-x_3$", "$yz$-slice ($x_1 = y_{0,1}$)", True, d_gam_xz, d_y0_xz),
            (X1_xy, X2_xy, slab_xy_T, cap_xy_T, "$x_1$", "$x_2$", f"$xy$-slice (depth $-x_3={-z_focus:.3f}$)", False, d_gam_xy, d_y0_xy),
        ]):
            # Row 0: Slab steering u^{f_slab}(T) -> 1_{M(Gamma, s)}
            im0 = axes[0, col_i].pcolormesh(U, V_ax, data_s, shading="auto", cmap="RdBu_r", vmin=-0.35, vmax=1.35)
            axes[0, col_i].contour(U, V_ax, cont_gam, levels=[s_focus], colors="black", linewidths=1.4, linestyles="--")
            axes[0, col_i].set_title(f"Slab Steering $u^{{f_s}}(T)$ — {slabel}")
            plt.colorbar(im0, ax=axes[0, col_i], shrink=0.85)

            # Row 1: Localized 3D wave-cap focusing u^{f_cap}(T) -> 1_{W(y_0, s, h)}
            vmax_c = max(0.4, float(np.max(np.abs(cap_xz_T))))
            im1 = axes[1, col_i].pcolormesh(U, V_ax, data_c, shading="auto", cmap="RdBu_r", vmin=-vmax_c, vmax=vmax_c)
            if rho0 < 1e-6:
                axes[1, col_i].contour(U, V_ax, cont_gam, levels=[s_focus], colors="black", linewidths=1.0, linestyles=":")
                axes[1, col_i].contour(U, V_ax, cont_y0, levels=[s_focus + h_cap], colors="lime", linewidths=1.4, linestyles="--")
            axes[1, col_i].set_title(f"Wave-Cap Focusing $u^{{f_{{\\mathrm{{cap}}}}}}(T)$ — {slabel}")
            plt.colorbar(im1, ax=axes[1, col_i], shrink=0.85)

            for r_i in (0, 1):
                axes[r_i, col_i].set_xlabel(xl)
                axes[r_i, col_i].set_ylabel(yl)
                if inv_y:
                    axes[r_i, col_i].invert_yaxis()
                else:
                    axes[r_i, col_i].set_aspect("equal")

        # Row 2: 1D profiles through focal center
        iz_f = int(np.argmin(np.abs(ax_z - z_focus)))
        ix_f = int(np.argmin(np.abs(ax_xy - x_focus)))

        ax_p0 = axes[2, 0]
        ax_p0.plot(-ax_z, slab_xz_T[:, ix_f], "b-", lw=2.0, label=r"$u^{f_{\mathrm{slab}}}(T)$")
        ax_p0.plot(-ax_z, (d_gam_xz[:, ix_f] <= s_focus).astype(float), "k--", lw=1.4, label=r"Exact $1_{M(\Gamma, s)}$")
        ax_p0.set_xlabel("Depth $-x_3$")
        ax_p0.set_ylabel("Amplitude")
        ax_p0.set_title("Depth Profile: Slab Steering ($x_1=x_{\\mathrm{foc}}$)")
        ax_p0.legend(fontsize=8.5)
        ax_p0.grid(True, alpha=0.3)

        ax_p1 = axes[2, 1]
        ax_p1.plot(-ax_z, cap_xz_T[:, ix_f], "r-", lw=2.0, label=r"$u^{f_{\mathrm{cap}}}(T)$")
        ax_p1.plot(-ax_z, in_cap_xz[:, ix_f].astype(float) * peak_val, "k--", lw=1.3, label="Exact cap support")
        ax_p1.axvline(-z_focus, color="green", ls=":", lw=1.4, label=f"Target $-x_3={-z_focus:.3f}$")
        ax_p1.set_xlabel("Depth $-x_3$")
        ax_p1.set_ylabel("Amplitude")
        ax_p1.set_title(f"Depth Focus Profile (contrast = {contrast:.1f}x)")
        ax_p1.legend(fontsize=8.2)
        ax_p1.grid(True, alpha=0.3)

        ax_p2 = axes[2, 2]
        ax_p2.plot(ax_xy, cap_xz_T[iz_f, :], "r-", lw=2.0, label="$x_1$-profile")
        ax_p2.plot(ax_xy, cap_yz_T[iz_f, :], "b--", lw=1.6, label="$x_2$-profile")
        ax_p2.axvline(x_focus, color="green", ls=":", lw=1.3)
        ax_p2.set_xlabel("Lateral coordinate")
        ax_p2.set_ylabel("Amplitude")
        ax_p2.set_title(f"Lateral Focus Profile (depth $-x_3={-z_focus:.3f}$)")
        ax_p2.legend(fontsize=8.5)
        ax_p2.grid(True, alpha=0.3)

        fig.suptitle(
            f"3D Boundary Control Wave Focusing in Eq. (26) Slow Lens ({args.tier}, $s={s_focus:.2f}$, "
            f"$h={h_cap:.3f}$, $\\alpha={alpha_eff:.1e}$, contrast={contrast:.1f}x)",
            fontsize=12.5,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
        p_slices = args.output_dir / f"wave_focusing_3d_slices_{args.tier}.png"
        fig.savefig(p_slices, dpi=160, bbox_inches="tight", pad_inches=0.12)
        plt.close(fig)
        print(f"[Saved] {p_slices}", flush=True)

        # ---- Plot 2: Multi-time snapshot evolution strip over active control window ----
        t_active_start = max(0.0, T - (s_focus + h_cap) - ds.dt_s)
        snap_times = np.linspace(t_active_start + 0.15 * (T - t_active_start), T, 5)
        snap_idx = [int(np.argmin(np.abs(times_cap - t_s))) for t_s in snap_times]
        vmax_anim = max(0.35, float(np.percentile(np.abs(cap_xz), 99.7)))
        fig, axes = plt.subplots(2, len(snap_idx), figsize=(3.3 * len(snap_idx), 6.2), constrained_layout=True)
        for col_i, f_i in enumerate(snap_idx):
            t_cur = float(times_cap[f_i])
            im_a = axes[0, col_i].pcolormesh(
                X1_xz, -X3_xz, cap_xz[f_i].reshape(X1_xz.shape), shading="auto", cmap="RdBu_r",
                vmin=-vmax_anim, vmax=vmax_anim,
            )
            if rho0 < 1e-6:
                axes[0, col_i].contour(X1_xz, -X3_xz, d_gam_xz, levels=[s_focus], colors="black", linewidths=0.8, linestyles=":")
                axes[0, col_i].contour(X1_xz, -X3_xz, d_y0_xz, levels=[s_focus + h_cap], colors="lime", linewidths=1.1, linestyles="--")
            axes[0, col_i].invert_yaxis()
            axes[0, col_i].set_title(f"$t = {t_cur:.2f}$ ({100 * t_cur / T:.0f}% $T$)")
            axes[0, col_i].set_xlabel("$x_1$")

            axes[1, col_i].pcolormesh(
                X1_xy, X2_xy, cap_xy[f_i].reshape(X1_xy.shape), shading="auto", cmap="RdBu_r",
                vmin=-vmax_anim, vmax=vmax_anim,
            )
            if rho0 < 1e-6:
                axes[1, col_i].contour(X1_xy, X2_xy, d_y0_xy, levels=[s_focus + h_cap], colors="lime", linewidths=1.1, linestyles="--")
            axes[1, col_i].set_aspect("equal")
            axes[1, col_i].set_xlabel("$x_1$")
        axes[0, 0].set_ylabel("Depth $-x_3$ ($xz$-slice)")
        axes[1, 0].set_ylabel("$x_2$ ($xy$ focal plane)")
        fig.suptitle(
            f"3D Wave-Cap Focusing Time Evolution $u^{{f_{{\\mathrm{{cap}}}}}}(t, x)$ ({args.tier})",
            fontsize=12.5,
        )
        p_snaps = args.output_dir / f"wave_focusing_3d_snapshots_{args.tier}.png"
        fig.savefig(p_snaps, dpi=155, bbox_inches="tight", pad_inches=0.10)
        plt.close(fig)
        print(f"[Saved] {p_snaps}", flush=True)

        # ---- Plot 3: Animated GIF of 3D Wave-Cap Focusing ----
        if not args.no_gif:
            t0 = time.perf_counter()
            f_cap_mat = f_cap.reshape(ds.basis.n_ts, space.n_xs)
            t_ctrl = np.linspace(0.0, T, 200)
            Psi_ctrl = ds.basis.eval_matrix(t_ctrl)  # (n_ts, 200)
            f_t_vals = Psi_ctrl.T @ f_cap_mat  # (200, n_xs)
            f_norm_t = np.sqrt(np.einsum("ti,ij,tj->t", f_t_vals, space.G_x.toarray(), f_t_vals))

            frames: list[Image.Image] = []
            gif_indices = [i for i in range(times_cap.size) if times_cap[i] >= t_active_start - 1e-9]
            if not gif_indices:
                gif_indices = list(range(times_cap.size))
            for f_i in gif_indices:
                t_cur = float(times_cap[f_i])
                fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))
                axes[0].pcolormesh(
                    X1_xz, -X3_xz, cap_xz[f_i].reshape(X1_xz.shape), shading="auto", cmap="RdBu_r",
                    vmin=-vmax_anim, vmax=vmax_anim,
                )
                if rho0 < 1e-6:
                    axes[0].contour(X1_xz, -X3_xz, d_gam_xz, levels=[s_focus], colors="black", linewidths=0.9, linestyles=":")
                    axes[0].contour(X1_xz, -X3_xz, d_y0_xz, levels=[s_focus + h_cap], colors="lime", linewidths=1.3, linestyles="--")
                axes[0].invert_yaxis()
                axes[0].set_xlabel("$x_1$")
                axes[0].set_ylabel("Depth $-x_3$")
                axes[0].set_title("$xz$-slice ($x_2 = 0$)")

                axes[1].pcolormesh(
                    X1_xy, X2_xy, cap_xy[f_i].reshape(X1_xy.shape), shading="auto", cmap="RdBu_r",
                    vmin=-vmax_anim, vmax=vmax_anim,
                )
                if rho0 < 1e-6:
                    axes[1].contour(X1_xy, X2_xy, d_y0_xy, levels=[s_focus + h_cap], colors="lime", linewidths=1.3, linestyles="--")
                axes[1].set_aspect("equal")
                axes[1].set_xlabel("$x_1$")
                axes[1].set_ylabel("$x_2$")
                axes[1].set_title(f"$xy$-slice (depth $-x_3 = {-z_focus:.3f}$)")

                axes[2].plot(t_ctrl, f_norm_t, "k-", lw=1.8, label=r"$\|f_{\mathrm{cap}}(t)\|_{L^2(\Gamma)}$")
                axes[2].axvline(t_cur, color="#d62728", lw=2.0)
                axes[2].set_xlim(0.0, T)
                axes[2].set_xlabel("Time $t$")
                axes[2].set_ylabel("Boundary control norm")
                axes[2].set_title("Neumann Control on $\\Gamma$")
                axes[2].grid(True, alpha=0.3)
                axes[2].legend(fontsize=8.5, loc="upper left")

                fig.suptitle(
                    f"3D BC Wave-Cap Focusing in Slow Lens — $t = {t_cur:.3f} / {T:.2f}$",
                    fontsize=12,
                )
                fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=110)
                plt.close(fig)
                buf.seek(0)
                frames.append(Image.open(buf).convert("RGB").copy())
                buf.close()

            # Pause briefly on the final focused frame t = T
            frames.extend([frames[-1]] * max(4, args.fps // 2))
            p_gif = args.output_dir / f"wave_focusing_3d_{args.tier}.gif"
            _save_fixed_palette_gif(frames, p_gif, fps=args.fps)
            print(f"[Saved GIF] {p_gif} ({len(frames)} frames) in {time.perf_counter() - t0:.1f}s", flush=True)

        print(
            f"[Done] Total wall time={time.perf_counter() - t_total:.1f}s, "
            f"peak RSS={_peak_rss_gb():.2f} GB.",
            flush=True,
        )
    finally:
        oracle_2d.close()


if __name__ == "__main__":
    main()
