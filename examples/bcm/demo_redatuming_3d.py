"""Two-stage 3D Exact Redatuming benchmark (arXiv:1612.02383, Sec. 4.1, 4.3, 4.5).

Demonstrates anti-inverse-crime 3D Moving Receivers (Step 1, operator L) and
3D Moving Sources (Step 2, operator L_cal) on a 3D box M = [-L, L]^2 x [-1, 0]
with linear-depth wave speed c(x_1, x_2, x_3) = 1 - x_3 (and an optional deep
hidden 3D scatterer strictly below the collar truncation depth z_loc):
  - Boundary traces are recorded on M with decoupled discrete receivers
    (GeometricSurfaceBasis + DiscreteReceiverGrid2D) using Hex Q2 GLL SEM.
  - Local collar propagator U_loc is precomputed in parallel on an independent
    truncated 3D mesh Omega_loc strictly above z = -1 (zero knowledge of the
    bottom wall or any hidden deep scatterer).
  - Interior 3D collar sampling is performed at mesh-independent physical
    coordinates (3D CollarGrid).

Saves orthogonal xz (x_2 = 0) and xy (fixed depth) comparison plots to outputs/:
  1. outputs/redatuming_3d_step1_<tier><suffix>.png  (Moving Receivers L)
  2. outputs/redatuming_3d_step2_<tier><suffix>.png  (Moving Sources L_cal)
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
from dataclasses import dataclass, replace
from functools import partial
import math
from pathlib import Path
import resource
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from mpi4py import MPI
import numpy as np

from bcm import (
    AffineGaussianSpeed3D,
    BSplineBasis,
    DiscreteReceiverGrid2D,
    GeometricAcquisitionSpace,
    GeometricSurfaceBasis,
    LocalCollarPropagator,
    PlanarRectPatch,
    TraceDataset,
    WaveSolverForwardAdapter,
    WaveSolverWorkerFactory,
    assemble_connecting_matrix,
    assemble_subhorizon_connecting_matrix,
    build_collar_grid,
    build_moving_receivers_operator,
    build_point_eval_matrix,
    build_spacetime_gram,
    check_discrete_reciprocity,
    compute_support_mask,
    create_local_box_collar_mesh_3d,
    exact_linear_depth_distance_3d,
    factor_collar_system,
    move_receiver_snapshot,
    move_source_snapshot,
    project_boundary_source,
    record_response_tensor,
    solve_interior_source,
    synthesize_boundary_trace,
)
from wave_solver import (
    SolverConfig,
    TimeStepperConfig,
    WaveProblem,
    WaveSolver,
    create_box_with_active_top_3d,
)


@dataclass(frozen=True)
class RedatumingTier3D:
    name: str
    T: float
    dt_s: float
    r: float
    box_xy: float
    gamma_half: float
    z_loc: float
    mesh_full_n: tuple[int, int, int]
    mesh_loc_n: tuple[int, int, int]
    basis_nu: int
    rec_nu: int
    col_xy_half: float
    col_nxy: int
    col_nz: int
    col_z_range: tuple[float, float]
    alpha_step1: float
    alpha_step2: float
    s1_times: tuple[float, ...]
    s2_times: tuple[float, ...]


TIERS: dict[str, RedatumingTier3D] = {
    "smoke": RedatumingTier3D(
        name="smoke",
        T=1.60,
        dt_s=0.05,
        r=0.40,
        box_xy=2.0,
        gamma_half=1.6,
        z_loc=-0.75,
        mesh_full_n=(18, 18, 8),
        mesh_loc_n=(16, 16, 6),
        basis_nu=7,
        rec_nu=24,
        col_xy_half=0.80,
        col_nxy=13,
        col_nz=7,
        col_z_range=(-0.42, -0.04),
        alpha_step1=2e-4,
        alpha_step2=3e-4,
        s1_times=(0.45, 0.85, 1.15, 1.40),
        s2_times=(0.30, 0.45, 0.60, 0.75),
    ),
    "baseline": RedatumingTier3D(
        name="baseline",
        T=1.80,
        dt_s=0.05,
        r=0.40,
        box_xy=2.2,
        gamma_half=1.8,
        z_loc=-0.75,
        mesh_full_n=(24, 24, 10),
        mesh_loc_n=(22, 22, 7),
        basis_nu=11,
        rec_nu=36,
        col_xy_half=0.90,
        col_nxy=17,
        col_nz=9,
        col_z_range=(-0.44, -0.04),
        alpha_step1=1.5e-4,
        alpha_step2=2.5e-4,
        s1_times=(0.45, 0.85, 1.15, 1.35, 1.55),
        s2_times=(0.30, 0.45, 0.65, 0.85),
    ),
}


def _peak_rss_gb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)


def _local_collar_worker_3d(
    tier: RedatumingTier3D,
    c_collar: AffineGaussianSpeed3D,
    gb: GeometricSurfaceBasis,
    collar_points: np.ndarray,
    pde_form: str,
) -> tuple[WaveSolverForwardAdapter, object, object]:
    gx = (-tier.gamma_half, tier.gamma_half)
    gy = (-tier.gamma_half, tier.gamma_half)
    bundle_loc = create_local_box_collar_mesh_3d(
        x_bounds_full=(-tier.box_xy, tier.box_xy),
        y_bounds_full=(-tier.box_xy, tier.box_xy),
        z_bounds_full=(-1.0, 0.0),
        gamma_x=gx,
        gamma_y=gy,
        r=tier.r,
        c_func=c_collar,
        cell_type="hex",
        n=tier.mesh_loc_n,
        z_loc=tier.z_loc,
        slope_linear=1.0,
        comm=MPI.COMM_SELF,
    )
    tc_loc = TimeStepperConfig.central_difference(dt=tier.dt_s / 8.0, t_end=tier.r + tier.dt_s)
    sc = SolverConfig(degree=2, mass_lumping=True, record_every=0, check_cfl=True)
    prob_loc = WaveProblem(mesh=bundle_loc.mesh, c=c_collar, pde_form=pde_form)  # type: ignore[arg-type]
    s_loc = WaveSolver(prob_loc, tc_loc, sc)
    s_loc.assemble()
    ad_loc = WaveSolverForwardAdapter(s_loc)
    acq_loc = GeometricAcquisitionSpace.build(
        bundle_loc.mesh, s_loc.V, gb, facet_tags=bundle_loc.facet_tags, gamma_tags=1
    )
    E_loc = build_point_eval_matrix(bundle_loc.mesh, s_loc.V, collar_points)
    return ad_loc, acq_loc.C_src, E_loc


def _plot_redatuming_slices_3d(
    out_path: Path,
    times: tuple[float, ...],
    u_refs: list[np.ndarray],
    u_recs: list[np.ndarray],
    errs: list[float],
    corrs: list[float],
    xs_col: np.ndarray,
    ys_col: np.ndarray,
    zs_col: np.ndarray,
    title: str,
) -> None:
    """Plot 3D redatuming results on xz (x_2 = 0) and xy (mid-depth) orthogonal slices."""
    nz_c, ny_c, nx_c = zs_col.size, ys_col.size, xs_col.size
    mid_y = ny_c // 2
    mid_z = nz_c // 2
    n_t = len(times)

    fig, axes = plt.subplots(4, n_t, figsize=(3.2 * n_t, 9.6), constrained_layout=True)
    ext_xz = [float(xs_col[0]), float(xs_col[-1]), float(zs_col[0]), float(zs_col[-1])]
    ext_xy = [float(xs_col[0]), float(xs_col[-1]), float(ys_col[0]), float(ys_col[-1])]

    for col_i, (t_val, u_ref, u_rec, err, corr) in enumerate(zip(times, u_refs, u_recs, errs, corrs, strict=True)):
        ref_3d = u_ref.reshape(nz_c, ny_c, nx_c)
        rec_3d = u_rec.reshape(nz_c, ny_c, nx_c)
        vmax = max(float(np.max(np.abs(ref_3d))), 1e-6)

        # Row 0: xz reference (y = 0)
        axes[0, col_i].imshow(ref_3d[:, mid_y, :], origin="lower", extent=ext_xz, aspect="auto", vmin=-vmax, vmax=vmax, cmap="RdBu_r")
        axes[0, col_i].set_title(f"Ref $xz$ ($t={t_val:.2f}$)")
        # Row 1: xz redatumed
        axes[1, col_i].imshow(rec_3d[:, mid_y, :], origin="lower", extent=ext_xz, aspect="auto", vmin=-vmax, vmax=vmax, cmap="RdBu_r")
        axes[1, col_i].set_title(f"Redatumed $xz$ (err={err:.2f})")
        # Row 2: xy reference (mid-depth z)
        axes[2, col_i].imshow(ref_3d[mid_z, :, :], origin="lower", extent=ext_xy, aspect="equal", vmin=-vmax, vmax=vmax, cmap="RdBu_r")
        axes[2, col_i].set_title(f"Ref $xy$ ($z={zs_col[mid_z]:.2f}$)")
        # Row 3: xy redatumed
        axes[3, col_i].imshow(rec_3d[mid_z, :, :], origin="lower", extent=ext_xy, aspect="equal", vmin=-vmax, vmax=vmax, cmap="RdBu_r")
        axes[3, col_i].set_title(f"Redatumed $xy$ (corr={corr:.3f})")

        axes[0, col_i].set_xlabel("$x_1$")
        axes[1, col_i].set_xlabel("$x_1$")
        axes[2, col_i].set_xlabel("$x_1$")
        axes[3, col_i].set_xlabel("$x_1$")

    axes[0, 0].set_ylabel("$x_3$ (depth)")
    axes[1, 0].set_ylabel("$x_3$ (depth)")
    axes[2, 0].set_ylabel("$x_2$")
    axes[3, 0].set_ylabel("$x_2$")

    fig.suptitle(title, fontsize=12.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=155, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-stage 3D Exact Redatuming demo (Step 1 + Step 2).")
    parser.add_argument("--tier", choices=tuple(TIERS.keys()), default="baseline")
    parser.add_argument("--pde-form", choices=("divergence", "non_divergence"), default="divergence")
    parser.add_argument(
        "--hidden-scatterer",
        action="store_true",
        help="Add a deep 3D Gaussian scatterer at (0, 0, -0.84) strictly below z_loc (absent from Omega_loc).",
    )
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--alpha-step1", type=float, default=None)
    parser.add_argument("--alpha-step2", type=float, default=None)
    parser.add_argument("--h5-cache", type=Path, default=None)
    parser.add_argument("--force-record", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    t_total = time.perf_counter()
    tier = TIERS[args.tier]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    c_collar = AffineGaussianSpeed3D(c0=1.0, grad=(0.0, 0.0, -1.0), lenses=())
    if args.hidden_scatterer:
        # Deep anomaly centered at z = -0.84 (sigma = 0.09 -> negligible inside collar z >= -0.44)
        c_full = AffineGaussianSpeed3D(
            c0=1.0,
            grad=(0.0, 0.0, -1.0),
            lenses=((0.0, 0.0, -0.84, 0.09, -0.55),),
        )
    else:
        c_full = c_collar

    alpha_s1 = float(args.alpha_step1) if args.alpha_step1 is not None else tier.alpha_step1
    alpha_s2 = float(args.alpha_step2) if args.alpha_step2 is not None else tier.alpha_step2

    N_T = round(tier.T / tier.dt_s)
    N_half = N_T // 2
    gx = (-tier.gamma_half, tier.gamma_half)
    gy = (-tier.gamma_half, tier.gamma_half)

    basis_T = BSplineBasis.from_dt_s(T=tier.T, dt_s=tier.dt_s, right_unclamped=0)
    grid_T = basis_T.recording_grid(substeps_per_spline=4)
    dt_fem_full = grid_T.dt_r / 2.0

    patch = PlanarRectPatch(x_bounds=gx, y_bounds=gy, z=0.0)
    gb = GeometricSurfaceBasis.uniform(patch, n_u=tier.basis_nu, n_v=tier.basis_nu, degree=1)
    rec_g = DiscreteReceiverGrid2D.uniform(patch, n_u=tier.rec_nu, n_v=tier.rec_nu, quadrature="gauss_panel")

    xs_col = np.linspace(-tier.col_xy_half, tier.col_xy_half, tier.col_nxy)
    ys_col = np.linspace(-tier.col_xy_half, tier.col_xy_half, tier.col_nxy)
    zs_col = np.linspace(tier.col_z_range[0], tier.col_z_range[1], tier.col_nz)
    collar = build_collar_grid(
        r=tier.r,
        c=c_collar,
        pde_form=args.pde_form,  # type: ignore[arg-type]
        x_coords=xs_col,
        y_coords=ys_col,
        z_coords=zs_col,
        quadrature="trapezoidal",
        distance_fn=lambda p: exact_linear_depth_distance_3d(p, gx, gy, c0=1.0, slope=1.0),
    )

    mesh_full_factory = partial(
        create_box_with_active_top_3d,
        x_bounds=(-tier.box_xy, tier.box_xy),
        y_bounds=(-tier.box_xy, tier.box_xy),
        z_bounds=(-1.0, 0.0),
        gamma_x=gx,
        gamma_y=gy,
        cell_type="hex",
        n=tier.mesh_full_n,
    )
    n_steps_2T = (grid_T.n_tr - 1) * 2
    tc_full = TimeStepperConfig.central_difference(dt=dt_fem_full, t_end=2.0 * tier.T, n_steps=n_steps_2T)
    sc = SolverConfig(degree=2, mass_lumping=True, record_every=0, check_cfl=True)
    fac_full = WaveSolverWorkerFactory(
        mesh_factory=mesh_full_factory,
        time_config=tc_full,
        solver_config=sc,
        c=c_full,
        gamma_tags=1,
        acquisition_mode="discrete_receivers",
        geom_basis=gb,
        receivers=rec_g,
        pde_form=args.pde_form,  # type: ignore[arg-type]
    )

    scat_sfx = "_hidden" if args.hidden_scatterer else ""
    suffix = f"_{args.pde_form}{scat_sfx}"
    archive_path = (
        args.h5_cache
        if args.h5_cache is not None
        else args.output_dir / f"redatuming_3d_{tier.name}{suffix}.h5"
    )
    n_dofs_full = (2 * tier.mesh_full_n[0] + 1) * (2 * tier.mesh_full_n[1] + 1) * (2 * tier.mesh_full_n[2] + 1)
    print(
        f"[3D Redatuming] tier={tier.name}, pde_form={args.pde_form}, hidden_scatterer={args.hidden_scatterer}, "
        f"Hex Q2 GLL full={tier.mesh_full_n} (~{n_dofs_full:,} DOFs), loc={tier.mesh_loc_n} (z_loc={tier.z_loc}), "
        f"N_xs={gb.n_xs} ({tier.basis_nu}x{tier.basis_nu}), N_p={collar.n_points:,} ({collar.grid_shape})",
        flush=True,
    )

    # 1. Record or load full-domain boundary response traces
    t0 = time.perf_counter()
    if archive_path.exists() and not args.force_record:
        print(f"[Forward] Loading cached 3D traces from {archive_path} ...", flush=True)
        ds = TraceDataset.load(archive_path)
    else:
        print(
            f"[Forward] Recording {gb.n_xs} 3D boundary response solves on {args.workers} workers -> {archive_path} ...",
            flush=True,
        )
        ds = record_response_tensor(
            basis_T,
            grid_T,
            worker_factory=fac_full,
            n_workers=args.workers,
            store_receiver_traces=False,
            archive_path=archive_path,
            metadata={"tier": tier.name, "pde_form": args.pde_form, "hidden_scatterer": args.hidden_scatterer},
        )
    rec_rep = check_discrete_reciprocity(ds.D)
    print(
        f"[Forward] Done in {time.perf_counter() - t0:.1f}s (rec={rec_rep.max_rel_error:.3e}, "
        f"peak RSS={_peak_rss_gb():.2f} GB)",
        flush=True,
    )

    # 2. Connecting operators at T and T/2
    t0 = time.perf_counter()
    D_sym = 0.5 * (ds.D + np.transpose(ds.D, (1, 0, 2)))
    conn_T = assemble_connecting_matrix(D_sym, basis_T, grid_T, quadrature="simpson")
    G_T = build_spacetime_gram(basis_T.gram_matrix(), gb.G_x)
    active_T = compute_support_mask(basis_T, gb, tier.r)

    ds_sym = replace(ds, D=D_sym)
    conn_half, basis_half, _ = assemble_subhorizon_connecting_matrix(
        ds_sym, T_sub=0.5 * tier.T, right_unclamped=0, quadrature="simpson"
    )
    G_half = build_spacetime_gram(basis_half.gram_matrix(), gb.G_x)
    active_half = compute_support_mask(basis_half, gb, tier.r)
    print(
        f"[Connecting] N_T={conn_T.size:,} (active={active_T.size:,}), "
        f"N_half={conn_half.size:,} (active={active_half.size:,}) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    # 3. Parallel local collar propagator on independent truncated Omega_loc
    t0 = time.perf_counter()
    loc_worker = partial(_local_collar_worker_3d, tier, c_collar, gb, collar.points, args.pde_form)
    local_prop = LocalCollarPropagator.precompute_parallel(
        loc_worker, basis_T, r=tier.r, n_workers=args.workers
    )
    print(
        f"[Local Collar] Precomputed U_loc {local_prop.U_loc.shape} "
        f"({local_prop.U_loc.nbytes / 1e6:.1f} MB) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    # 4. Full-domain oracle (evaluation only!) + Step 1 & Step 2 reconstruction
    ad_full, acq_full = fac_full()
    try:
        E_full = build_point_eval_matrix(ad_full.solver.problem.mesh, ad_full.solver.V, collar.points)

        # ---- Step 1: Moving Receivers (L) ----
        t0 = time.perf_counter()
        f_coeffs = project_boundary_source(
            g_t=lambda t: math.exp(-((t - 0.25) / 0.10) ** 2),
            s_x=lambda pts: np.exp(-(pts[:, 0] ** 2 + pts[:, 1] ** 2) / (0.28 ** 2)),
            basis=basis_T,
            control_space=gb,
        )
        u_ref_all = np.zeros((N_T + 1, collar.n_points), dtype=np.float64)
        CT_full = acq_full.C_src.T.tocsr()
        n_owned = ad_full.solver.V.dofmap.index_map.size_local

        def _rhs_f(t_val: float, out_vec: object) -> bool:
            idx_a, vals_a = basis_T.eval_active(t_val)
            if idx_a.size == 0:
                return False
            with out_vec.localForm() as loc:  # type: ignore[attr-defined]
                loc.array[:n_owned] = CT_full @ (vals_a @ f_coeffs[idx_a, :])
            return True

        ad_full.solver.solve_with_rhs_callable(
            _rhs_f,
            n_steps=N_T * 8,
            record_every=8,
            on_record=lambda k, _t, u: u_ref_all.__setitem__(k, E_full @ u),
            zero_initial_conditions=True,
        )

        fac_T = factor_collar_system(conn_T.K_tilde, G_T, active_T, alpha_s1)
        s1_refs, s1_recs, s1_errs, s1_corrs = [], [], [], []
        print("\n=== 3D Step 1: Moving Receivers (L) ===", flush=True)
        for t_eval in tier.s1_times:
            l_idx = round(t_eval / tier.dt_s)
            u_rec, _ = move_receiver_snapshot(
                f_coeffs, l_idx, conn_T.K_tilde, G_T, active_T, local_prop, alpha_s1,
                basis_T=basis_T, factor=fac_T,
            )
            u_ref = u_ref_all[l_idx]
            err = collar.norm(u_rec - u_ref) / max(collar.norm(u_ref), 1e-15)
            corr = collar.inner_product(u_rec, u_ref) / max(collar.norm(u_rec) * collar.norm(u_ref), 1e-15)
            s1_refs.append(u_ref)
            s1_recs.append(u_rec)
            s1_errs.append(err)
            s1_corrs.append(corr)
            print(f"  t={t_eval:4.2f}: rel_L2_err={err:.4f}, corr={corr:.4f}", flush=True)
        p1 = args.output_dir / f"redatuming_3d_step1_{tier.name}{suffix}.png"
        _plot_redatuming_slices_3d(
            p1,
            tier.s1_times,
            s1_refs,
            s1_recs,
            s1_errs,
            s1_corrs,
            xs_col,
            ys_col,
            zs_col,
            f"3D Exact Redatuming Step 1: Moving Receivers ({tier.name}, {args.pde_form}"
            f"{', hidden deep scatterer' if args.hidden_scatterer else ''})",
        )
        print(f"[Step 1] Done in {time.perf_counter() - t0:.1f}s -> {p1}", flush=True)

        # ---- Step 2: Moving Sources (L_cal) ----
        t0 = time.perf_counter()
        L_tensor = build_moving_receivers_operator(
            conn_T.K_tilde, G_T, active_T, local_prop, alpha_s2,
            basis_T=basis_T, use_exact_local_for_early_times=True,
        )
        t_c, z_c, sigma_t, sigma_x = 0.16, -0.22, 0.08, 0.16
        def g_t(t):
            return math.exp(-((t - t_c) / sigma_t) ** 2) if t > 0.0 else 0.0
        def s_x(x):
            return np.exp(-(x[0] ** 2 + x[1] ** 2 + (x[2] - z_c) ** 2) / (sigma_x ** 2))
        t_grid_T = np.linspace(0.0, tier.T, N_T + 1)
        oracle_s2 = solve_interior_source(
            ad_full, t_grid_T, g_t=g_t, s_x=s_x, C=acq_full.C_rec, E_collar=E_full, return_final_u=False
        )
        assert oracle_s2.W_gamma is not None and oracle_s2.W_collar is not None

        s_col = np.exp(
            -(collar.points[:, 0] ** 2 + collar.points[:, 1] ** 2 + (collar.points[:, 2] - z_c) ** 2)
            / (sigma_x ** 2)
        )
        F_vals = np.array([g_t(float(t)) for t in t_grid_T], dtype=np.float64)[:, None] * s_col[None, :]
        W_spatial_F, _ = synthesize_boundary_trace(F_vals, L_tensor, collar, gb.G_x, basis_T)
        W_gamma_syn = gb.G_x @ W_spatial_F.T
        w_syn = W_gamma_syn[:, : N_half + 1]
        w_ref_g = oracle_s2.W_gamma[:, : N_half + 1]
        tr_err = float(np.linalg.norm(w_syn - w_ref_g) / max(np.linalg.norm(w_ref_g), 1e-15))
        tr_corr = float(np.sum(w_syn * w_ref_g) / max(np.linalg.norm(w_syn) * np.linalg.norm(w_ref_g), 1e-15))

        print("\n=== 3D Step 2: Moving Sources (L_cal) ===", flush=True)
        print(f"  Eq. (40) boundary trace on [0, T/2]: rel_err={tr_err:.4f}, corr={tr_corr:.4f}", flush=True)

        fac_half = factor_collar_system(conn_half.K_tilde, G_half, active_half, alpha_s2)
        s2_refs, s2_recs, s2_errs, s2_corrs = [], [], [], []
        for t_eval in tier.s2_times:
            l_idx = round(t_eval / tier.dt_s)
            w_rec, _ = move_source_snapshot(
                F_vals,
                l_idx,
                L_tensor,
                collar,
                conn_half.K_tilde,
                G_half,
                gb.G_x,
                active_half,
                local_prop,
                alpha_s2,
                basis_T=basis_T,
                basis_half=basis_half,
                factor_half=fac_half,
                W_spatial_F=W_spatial_F,
            )
            w_ref = oracle_s2.W_collar[:, l_idx]
            err = collar.norm(w_rec - w_ref) / max(collar.norm(w_ref), 1e-15)
            corr = collar.inner_product(w_rec, w_ref) / max(collar.norm(w_rec) * collar.norm(w_ref), 1e-15)
            s2_refs.append(w_ref)
            s2_recs.append(w_rec)
            s2_errs.append(err)
            s2_corrs.append(corr)
            print(f"  t={t_eval:4.2f}: rel_L2_err={err:.4f}, corr={corr:.4f}", flush=True)

        p2 = args.output_dir / f"redatuming_3d_step2_{tier.name}{suffix}.png"
        _plot_redatuming_slices_3d(
            p2,
            tier.s2_times,
            s2_refs,
            s2_recs,
            s2_errs,
            s2_corrs,
            xs_col,
            ys_col,
            zs_col,
            f"3D Exact Redatuming Step 2: Moving Sources ({tier.name}, {args.pde_form}; "
            f"Eq. (40) corr={tr_corr:.3f})",
        )
        print(f"[Step 2] Done in {time.perf_counter() - t0:.1f}s -> {p2}", flush=True)
        print(
            f"[Done] Total wall time={time.perf_counter() - t_total:.1f}s, "
            f"peak RSS={_peak_rss_gb():.2f} GB.",
            flush=True,
        )
    finally:
        ad_full.close()


if __name__ == "__main__":
    main()
