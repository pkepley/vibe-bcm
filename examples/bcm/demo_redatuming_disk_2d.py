"""Disk annular-collar exact redatuming demo: multi-bounce transmission across an invisible core.

Demonstrates Moving Receivers (Step 1 of arXiv:1612.02383) on the unit disk M = B(0, 1) with
full boundary access Gamma = dB(0, 1), a long control horizon T (default T = 5.0, covering
multiple transits across the diameter 2R = 2.0), and an annular collar M(Gamma, r) around dB(0, 1):

  - Boundary traces D on [0, 2T] are acquired with decoupled discrete receivers on the full disk M.
  - The local collar propagator lives on an independent curved annular mesh Omega_loc with the
    inner disk physically cut out (c is never queried inside the invisible core).
  - A boundary basis function phi_{0, j} launched at theta = 0 crosses the invisible inner disk
    repeatedly; Step 1 reconstructs every emerging transmission and multi-bounce wave inside the
    annular collar without knowing the medium inside the center disk.

Saves:
  - outputs/redatuming_disk_collar_<speed>_snapshots.png
  - outputs/redatuming_disk_collar_<speed>.gif
"""

from __future__ import annotations

import argparse
from functools import partial
import io
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpi4py import MPI
import numpy as np
from PIL import Image

from bcm.boundary_basis import CircularArcCurve, DiscreteReceiverArray, GeometricBoundaryBasis
from bcm.connecting import assemble_connecting_matrix
from bcm.control import build_spacetime_gram, compute_support_mask
from bcm.forward import WaveSolverForwardAdapter, WaveSolverWorkerFactory, record_response_tensor
from bcm.geometries import GaussianLensSpeed
from bcm.redatuming import (
    LocalCollarPropagator,
    build_annular_collar_grid,
    build_point_eval_matrix,
    create_local_annulus_collar_mesh,
    factor_collar_system,
    move_receiver_snapshot,
)
from bcm.spatial import assemble_geometric_source_matrix
from bcm.temporal import BSplineBasis
from wave_solver.config import SolverConfig, TimeStepperConfig
from wave_solver.meshing import create_adapted_disk_2d
from wave_solver.solver import WaveSolver
from wave_solver.sources import WaveProblem


def _disk_speed(mode: str):
    if mode == "constant":
        return 1.0
    if mode == "core-lens":
        # Hidden lens strictly inside the invisible inner disk (rho < 0.45); c == 1 on the collar!
        return GaussianLensSpeed(c0=1.0, lenses=((0.0, 0.08, 0.14, 0.65),))
    raise ValueError(f"Unsupported speed mode {mode!r}; expected 'constant' or 'core-lens'.")


def run_disk_demo(
    *,
    speed_mode: str = "constant",
    pde_form: str = "divergence",
    T: float = 6.0,
    dt_s: float = 0.04,
    r_collar: float = 0.40,
    n_xs: int = 32,
    h_scale_full: float = 0.14,
    h_scale_loc: float = 0.16,
    alpha: float = 1e-5,
    n_workers: int = 8,
    frame_stride: int = 2,
    out_dir: Path = Path("outputs"),
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    c_true = _disk_speed(speed_mode)
    c_collar = 1.0  # Collar only ever sees c = 1.0 (completely blind to the core!)

    N_T = round(T / dt_s)
    basis_T = BSplineBasis.from_dt_s(T=T, dt_s=dt_s, degree=3, right_unclamped=0)
    grid_T = basis_T.recording_grid(substeps_per_spline=4)
    dt_fem_full = grid_T.dt_r / 2.0

    curve = CircularArcCurve(center=(0.0, 0.0), radius=1.0, closed=True)
    geom_basis = GeometricBoundaryBasis.uniform(curve, n_xs=n_xs, degree=1)
    receivers = DiscreteReceiverArray.uniform(
        curve, n_receivers=4 * geom_basis.n_panels, quadrature="gauss_panel"
    )

    n_rho, n_theta = 15, 128
    rho_min = 1.0 - r_collar + 0.02
    rho_max = 0.99
    collar = build_annular_collar_grid(
        radius_outer=1.0,
        r=r_collar,
        n_rho=n_rho,
        n_theta=n_theta,
        c=c_collar,
        pde_form=pde_form,  # type: ignore[arg-type]
        rho_min=rho_min,
        rho_max=rho_max,
        distance_fn=lambda pts: np.maximum(0.0, 1.0 - np.hypot(pts[:, 0], pts[:, 1])),
    )

    print(
        f"[disk-redatuming] speed={speed_mode}, pde_form={pde_form}, T={T}, r={r_collar}, "
        f"n_xs={n_xs}, N_p={collar.n_points} ({n_rho}x{n_theta}), n_workers={n_workers}"
    )

    tc_full = TimeStepperConfig.suzuki4(dt=dt_fem_full, t_end=2.0 * T, n_steps=(grid_T.n_tr - 1) * 2)
    sc_full = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    factory = WaveSolverWorkerFactory(
        mesh_factory=partial(
            create_adapted_disk_2d, radius=1.0, c_func=c_true, h_scale=h_scale_full, mesh_order=2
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
    dataset = record_response_tensor(basis_T, grid_T, worker_factory=factory, n_workers=n_workers)
    print(f"  Recorded [0, 2T]=[0, {2*T:.1f}] traces in {dataset.metadata['record_wall_time']:.1f}s")

    conn_T = assemble_connecting_matrix(dataset.D, basis_T, grid_T, quadrature="simpson")
    G_T = build_spacetime_gram(basis_T.gram_matrix(), geom_basis.G_x)
    active_idx_T = compute_support_mask(basis_T, geom_basis, r_collar)
    fac_T = factor_collar_system(conn_T.K_tilde, G_T, active_idx_T, alpha)
    print(f"  K_tilde assembled (asym={conn_T.asymmetry_rel:.2e}, active_dofs={active_idx_T.size})")

    # Independent annular local mesh (inner core rho < R_in physically excised!)
    r_loc_in = max(0.25, 1.0 - r_collar - 0.16)
    bundle_loc = create_local_annulus_collar_mesh(
        radius_outer=1.0,
        r=r_collar,
        c_func=c_collar,
        h_scale=h_scale_loc,
        radius_inner=r_loc_in,
        mesh_order=2,
        comm=MPI.COMM_SELF,
    )
    dt_fem_loc = dt_s / 3.0
    prob_loc = WaveProblem(mesh=bundle_loc.mesh, c=c_collar, pde_form=pde_form)  # type: ignore[arg-type]
    tc_loc = TimeStepperConfig.suzuki4(dt=dt_fem_loc, t_end=r_collar + dt_s)
    sc_loc = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    with WaveSolver(prob_loc, tc_loc, sc_loc) as s_loc:
        s_loc.assemble()
        ad_loc = WaveSolverForwardAdapter(s_loc)
        C_loc = assemble_geometric_source_matrix(
            bundle_loc.mesh, s_loc.V, geom_basis, facet_tags=bundle_loc.facet_tags, gamma_tags=1
        )
        E_loc = build_point_eval_matrix(bundle_loc.mesh, s_loc.V, collar.points)
        local_prop = LocalCollarPropagator.precompute(ad_loc, C_loc, E_loc, basis_T, r=r_collar)

    # Boundary source: single boundary basis function phi_{0, j0} at theta = 0 (j0 = 0)
    j0 = 0
    f_coeffs = np.zeros((basis_T.n_ts, n_xs), dtype=np.float64)
    f_coeffs[0, j0] = 1.0

    # Full-domain ground truth on the ENTIRE disk (clean polar grid for visualization) + collar points
    n_rho_full = 32
    rhos_full = np.linspace(0.0, 0.995, n_rho_full)
    thetas_full = np.arange(n_theta, dtype=np.float64) * (2.0 * math.pi / float(n_theta))
    RR_f, TT_f = np.meshgrid(rhos_full, thetas_full, indexing="ij")
    pts_full_vis = np.column_stack([(RR_f * np.cos(TT_f)).ravel(), (RR_f * np.sin(TT_f)).ravel()])

    ad_full, acq_full = factory()
    try:
        s_full = ad_full.solver
        mesh_full = s_full.problem.mesh
        E_full_collar = build_point_eval_matrix(mesh_full, s_full.V, collar.points)
        E_full_vis = build_point_eval_matrix(mesh_full, s_full.V, pts_full_vis)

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
            n_steps=N_T * 8,
            record_every=8,
            on_record=_rec_full,
            zero_initial_conditions=True,
        )
    finally:
        ad_full.close()

    # Reconstruct ALL collar snapshots l = 0..N_T via Step 1 (Moving Receivers)
    u_rec_collar = np.zeros((N_T + 1, collar.n_points), dtype=np.float64)
    rel_errs = np.zeros(N_T + 1, dtype=np.float64)
    corrs = np.zeros(N_T + 1, dtype=np.float64)
    for l_idx in range(1, N_T + 1):
        if l_idx <= local_prop.n_r:
            u_rec = local_prop.U_loc[j0, l_idx, :]
        else:
            u_rec, _ = move_receiver_snapshot(
                f_coeffs, l_idx, conn_T.K_tilde, G_T, active_idx_T, local_prop, alpha,
                basis_T=basis_T, factor=fac_T,
            )
        u_rec_collar[l_idx, :] = u_rec
        n_ref = collar.norm(u_ref_collar[l_idx])
        n_rec = collar.norm(u_rec)
        if n_ref > 1e-12:
            rel_errs[l_idx] = collar.norm(u_rec - u_ref_collar[l_idx]) / n_ref
            corrs[l_idx] = collar.inner_product(u_rec, u_ref_collar[l_idx]) / (n_ref * n_rec + 1e-30)

    # Polar meshgrids wrapped periodically for seamless pcolormesh rendering
    rhos = np.linspace(rho_min, rho_max, n_rho)
    thetas_wrap = np.linspace(0.0, 2.0 * math.pi, n_theta + 1)
    RR_w, TT_w = np.meshgrid(rhos, thetas_wrap, indexing="ij")
    XX_w = RR_w * np.cos(TT_w)
    YY_w = RR_w * np.sin(TT_w)

    RR_fw, TT_fw = np.meshgrid(rhos_full, thetas_wrap, indexing="ij")
    XX_fw = RR_fw * np.cos(TT_fw)
    YY_fw = RR_fw * np.sin(TT_fw)

    def _wrap_grid(u_flat: np.ndarray, nr: int) -> np.ndarray:
        U2 = u_flat.reshape(nr, n_theta)
        return np.hstack([U2, U2[:, :1]])

    th_circ = np.linspace(0.0, 2.0 * math.pi, 200)
    r_in_vis = 1.0 - r_collar

    # ---- Snapshot Figure (multi-bounce transmission milestones) ----
    snap_times = [0.32, 1.00, 1.96, 2.96, 3.92, 5.60]
    snap_times = [t for t in snap_times if t <= T + 1e-9]
    fig, axes = plt.subplots(3, len(snap_times), figsize=(2.9 * len(snap_times), 8.2), constrained_layout=True)

    print("\n=== Disk Annular-Collar Multi-Bounce Summary ===")
    for col_i, t_ev in enumerate(snap_times):
        l_idx = round(t_ev / dt_s)
        u_f = u_ref_full[l_idx]
        u_r = u_ref_collar[l_idx]
        u_k = u_rec_collar[l_idx]
        vmax = max(float(np.percentile(np.abs(u_r), 99.5)), 1e-4)
        print(f"  t={t_ev:4.2f}: collar rel_L2_err={rel_errs[l_idx]:.4f}, corr={corrs[l_idx]:.4f}")

        # Row 0: Full disk truth (with dashed boundary of invisible inner core)
        ax0 = axes[0, col_i]
        ax0.pcolormesh(XX_fw, YY_fw, _wrap_grid(u_f, n_rho_full), shading="gouraud", vmin=-vmax, vmax=vmax, cmap="RdBu_r")
        ax0.plot(r_in_vis * np.cos(th_circ), r_in_vis * np.sin(th_circ), "k--", lw=1.0)
        ax0.plot(np.cos(th_circ), np.sin(th_circ), "k-", lw=1.0)
        ax0.set_aspect("equal")
        ax0.axis("off")
        ax0.set_title(f"Full Truth t={t_ev:.2f}")

        # Row 1: Redatumed annular collar (invisible core shaded gray)
        ax1 = axes[1, col_i]
        ax1.fill(r_in_vis * np.cos(th_circ), r_in_vis * np.sin(th_circ), color="#dddddd", zorder=1)
        ax1.pcolormesh(XX_w, YY_w, _wrap_grid(u_k, n_rho), shading="gouraud", vmin=-vmax, vmax=vmax, cmap="RdBu_r", zorder=2)
        ax1.plot(r_in_vis * np.cos(th_circ), r_in_vis * np.sin(th_circ), "k--", lw=1.0, zorder=3)
        ax1.plot(np.cos(th_circ), np.sin(th_circ), "k-", lw=1.0, zorder=3)
        ax1.set_aspect("equal")
        ax1.axis("off")
        ax1.set_title(f"Redatumed (err={rel_errs[l_idx]:.2f})")

        # Row 2: Collar difference
        ax2 = axes[2, col_i]
        ax2.fill(r_in_vis * np.cos(th_circ), r_in_vis * np.sin(th_circ), color="#dddddd", zorder=1)
        ax2.pcolormesh(XX_w, YY_w, _wrap_grid(u_k - u_r, n_rho), shading="gouraud", vmin=-vmax, vmax=vmax, cmap="RdBu_r", zorder=2)
        ax2.plot(r_in_vis * np.cos(th_circ), r_in_vis * np.sin(th_circ), "k--", lw=1.0, zorder=3)
        ax2.plot(np.cos(th_circ), np.sin(th_circ), "k-", lw=1.0, zorder=3)
        ax2.set_aspect("equal")
        ax2.axis("off")
        ax2.set_title(f"Diff (corr={corrs[l_idx]:.3f})")

    fig.suptitle(
        f"Disk Annular-Collar Redatuming (speed={speed_mode}, T={T:.1f}, r={r_collar:.2f}, invisible core rho<{r_in_vis:.2f})",
        fontsize=12,
    )
    snap_path = out_dir / f"redatuming_disk_collar_{speed_mode}_snapshots.png"
    fig.savefig(snap_path, dpi=150)
    plt.close(fig)

    # ---- Animated GIF (Full Disk Truth | Redatumed Collar | Error) ----
    gif_frames: list[Image.Image] = []
    vmax_global = float(np.percentile(np.abs(u_ref_collar[round(0.4 / dt_s) :]), 99.0))
    vmax_global = max(vmax_global, 1e-4)

    fig_g, (ax_t, ax_r, ax_e) = plt.subplots(1, 3, figsize=(11.5, 4.0), constrained_layout=True)
    for l_idx in range(0, N_T + 1, max(1, int(frame_stride))):
        t_cur = l_idx * dt_s
        for ax in (ax_t, ax_r, ax_e):
            ax.clear()
            ax.set_aspect("equal")
            ax.axis("off")

        ax_t.pcolormesh(XX_fw, YY_fw, _wrap_grid(u_ref_full[l_idx], n_rho_full), shading="gouraud", vmin=-vmax_global, vmax=vmax_global, cmap="RdBu_r")
        ax_t.plot(r_in_vis * np.cos(th_circ), r_in_vis * np.sin(th_circ), "k--", lw=1.1)
        ax_t.plot(np.cos(th_circ), np.sin(th_circ), "k-", lw=1.1)
        ax_t.set_title(f"Full Disk Ground Truth\nt = {t_cur:.2f}")

        ax_r.fill(r_in_vis * np.cos(th_circ), r_in_vis * np.sin(th_circ), color="#d8d8d8", zorder=1)
        ax_r.text(0.0, 0.0, "Invisible\nCore", ha="center", va="center", fontsize=9, color="#444444", zorder=4)
        ax_r.pcolormesh(XX_w, YY_w, _wrap_grid(u_rec_collar[l_idx], n_rho), shading="gouraud", vmin=-vmax_global, vmax=vmax_global, cmap="RdBu_r", zorder=2)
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
    gif_path = out_dir / f"redatuming_disk_collar_{speed_mode}.gif"
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=120,
        loop=0,
    )
    print(f"\nSaved disk demo outputs:\n  {snap_path}\n  {gif_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Disk annular-collar multi-bounce redatuming demo.")
    parser.add_argument("--speed", choices=["constant", "core-lens"], default="constant")
    parser.add_argument("--pde-form", choices=["divergence", "non_divergence"], default="divergence")
    parser.add_argument("--T", type=float, default=6.0)
    parser.add_argument("--dt-s", type=float, default=0.04)
    parser.add_argument("--r-collar", type=float, default=0.40)
    parser.add_argument("--n-xs", type=int, default=32)
    parser.add_argument("--h-scale-full", type=float, default=0.14)
    parser.add_argument("--h-scale-loc", type=float, default=0.16)
    parser.add_argument("--alpha", type=float, default=1e-5)
    parser.add_argument("--n-workers", type=int, default=8)
    parser.add_argument("--frame-stride", type=int, default=2)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    run_disk_demo(
        speed_mode=args.speed,
        pde_form=args.pde_form,
        T=args.T,
        dt_s=args.dt_s,
        r_collar=args.r_collar,
        n_xs=args.n_xs,
        h_scale_full=args.h_scale_full,
        h_scale_loc=args.h_scale_loc,
        alpha=args.alpha,
        n_workers=args.n_workers,
        frame_stride=args.frame_stride,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
