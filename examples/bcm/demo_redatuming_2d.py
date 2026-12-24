"""Two-stage exact redatuming benchmark (arXiv:1612.02383, Sec. 4.1, 4.3, 4.5).

Demonstrates anti-inverse-crime Moving Receivers (Step 1) and Moving Sources (Step 2)
on M = [-L, L] x [-1, 0] with linear-depth wave speed c(x, y) = 1 - y:
  - Boundary traces recorded with decoupled discrete receivers on M (GeometricAcquisitionSpace).
  - Local collar propagator built on an independent truncated mesh Omega_loc strictly above y = -1.
  - Interior sampling performed at mesh-independent physical coordinates (CollarGrid).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpi4py import MPI
import numpy as np

from bcm.boundary_basis import DiscreteReceiverArray, GeometricBoundaryBasis, LineSegmentCurve
from bcm.connecting import assemble_connecting_matrix, assemble_subhorizon_connecting_matrix
from bcm.control import build_spacetime_gram, compute_support_mask
from bcm.forward import WaveSolverForwardAdapter, record_response_tensor, solve_interior_source
from bcm.geometries import AffineGaussianSpeed, create_adapted_rectangle_with_active_top_2d
from bcm.redatuming import (
    LocalCollarPropagator,
    build_collar_grid,
    build_moving_receivers_operator,
    build_point_eval_matrix,
    create_local_rectangle_collar_mesh,
    exact_linear_depth_distance,
    factor_collar_system,
    move_receiver_snapshot,
    move_source_snapshot,
    project_boundary_source,
    synthesize_boundary_trace,
)
from bcm.spatial import GeometricAcquisitionSpace, assemble_geometric_source_matrix
from bcm.temporal import BSplineBasis
from wave_solver.config import SolverConfig, TimeStepperConfig
from wave_solver.solver import WaveSolver
from wave_solver.sources import WaveProblem


def run_demo(
    pde_form: str = "divergence",
    n_xs: int = 25,
    h_scale_full: float = 0.14,
    h_scale_loc: float = 0.16,
    alpha_step1: float = 5e-5,
    alpha_step2: float = 1e-4,
    out_dir: Path = Path("outputs"),
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    c_speed = AffineGaussianSpeed(c0=1.0, grad=(0.0, -1.0), lenses=())
    T = 2.0
    dt_s = 0.05
    N_T = round(T / dt_s)
    N_half = N_T // 2
    r = 0.5
    gamma_x = (-2.4, 2.4)
    x_bounds_full = (-2.8, 2.8)
    y_bounds_full = (-1.0, 0.0)

    basis_T = BSplineBasis.from_dt_s(T=T, dt_s=dt_s, degree=3, right_unclamped=0)
    grid_T = basis_T.recording_grid(substeps_per_spline=4)
    dt_fem_full = grid_T.dt_r / 2.0

    curve = LineSegmentCurve((gamma_x[0], 0.0), (gamma_x[1], 0.0))
    geom_basis = GeometricBoundaryBasis.uniform(curve, n_xs=n_xs, degree=1)
    receivers = DiscreteReceiverArray.uniform(
        curve, n_receivers=4 * geom_basis.n_panels, quadrature="gauss_panel"
    )

    xs_col = np.linspace(-1.4, 1.4, 29)
    ys_col = np.linspace(-0.56, -0.02, 15)
    collar = build_collar_grid(
        r=r,
        c=c_speed,
        pde_form=pde_form,  # type: ignore[arg-type]
        x_coords=xs_col,
        y_coords=ys_col,
        quadrature="trapezoidal",
        distance_fn=lambda p: exact_linear_depth_distance(p, gamma_x, c0=1.0, slope=1.0),
    )
    assert collar.grid_shape is not None
    ny_c, nx_c = collar.grid_shape

    print(f"[redatuming] pde_form={pde_form}, n_xs={n_xs}, N_p={collar.n_points} ({ny_c}x{nx_c})")
    bundle_full = create_adapted_rectangle_with_active_top_2d(
        x_bounds=x_bounds_full,
        y_bounds=y_bounds_full,
        gamma_x=gamma_x,
        c_func=c_speed,
        h_scale=h_scale_full,
        mesh_order=1,
        comm=MPI.COMM_SELF,
    )
    bundle_loc = create_local_rectangle_collar_mesh(
        x_bounds_full=x_bounds_full,
        y_bounds_full=y_bounds_full,
        gamma_x=gamma_x,
        r=r,
        c_func=c_speed,
        h_scale=h_scale_loc,
        y_loc=-0.82,
        slope_linear=1.0,
        mesh_order=1,
        comm=MPI.COMM_SELF,
    )

    prob_full = WaveProblem(mesh=bundle_full.mesh, c=c_speed, pde_form=pde_form)  # type: ignore[arg-type]
    prob_loc = WaveProblem(mesh=bundle_loc.mesh, c=c_speed, pde_form=pde_form)  # type: ignore[arg-type]
    tc_full = TimeStepperConfig.suzuki4(dt=dt_fem_full, t_end=2.0 * T, n_steps=(grid_T.n_tr - 1) * 2)
    tc_loc = TimeStepperConfig.suzuki4(dt=dt_s / 3.0, t_end=r + dt_s)
    sc = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    with WaveSolver(prob_full, tc_full, sc) as s_full, WaveSolver(prob_loc, tc_loc, sc) as s_loc:
        s_full.assemble()
        s_loc.assemble()
        ad_full = WaveSolverForwardAdapter(s_full)
        ad_loc = WaveSolverForwardAdapter(s_loc)

        acq_full = GeometricAcquisitionSpace.build(
            bundle_full.mesh,
            s_full.V,
            geom_basis,
            receivers=receivers,
            facet_tags=bundle_full.facet_tags,
            gamma_tags=1,
        )
        dataset = record_response_tensor(
            basis_T, grid_T, runner=ad_full, control_space=acq_full, n_workers=1
        )

        conn_T = assemble_connecting_matrix(dataset.D, basis_T, grid_T, quadrature="simpson")
        G_T = build_spacetime_gram(basis_T.gram_matrix(), geom_basis.G_x)
        active_idx_T = compute_support_mask(basis_T, geom_basis, r)

        conn_half, basis_half, _ = assemble_subhorizon_connecting_matrix(
            dataset, T_sub=0.5 * T, right_unclamped=0, quadrature="simpson"
        )
        G_half = build_spacetime_gram(basis_half.gram_matrix(), geom_basis.G_x)
        active_idx_half = compute_support_mask(basis_half, geom_basis, r)

        C_loc = assemble_geometric_source_matrix(
            bundle_loc.mesh, s_loc.V, geom_basis, facet_tags=bundle_loc.facet_tags, gamma_tags=1
        )
        E_loc = build_point_eval_matrix(bundle_loc.mesh, s_loc.V, collar.points)
        local_prop = LocalCollarPropagator.precompute(ad_loc, C_loc, E_loc, basis_T, r=r)
        E_full = build_point_eval_matrix(bundle_full.mesh, s_full.V, collar.points)

        # ---- Stage 1: Moving Receivers (L) ----
        f_coeffs = project_boundary_source(
            g_t=lambda t: math.exp(-((t - 0.25) / 0.12) ** 2),
            s_x=lambda pts: np.exp(-(pts[:, 0] / 0.15) ** 2),
            basis=basis_T,
            control_space=geom_basis,
        )
        u_ref_all = np.zeros((N_T + 1, collar.n_points), dtype=np.float64)
        CT_full = acq_full.C_src.T.tocsr()
        n_owned = s_full.V.dofmap.index_map.size_local

        def _rhs_f(t_val: float, out_vec: object) -> bool:
            idx_a, vals_a = basis_T.eval_active(t_val)
            if idx_a.size == 0:
                return False
            with out_vec.localForm() as loc:  # type: ignore[attr-defined]
                loc.array[:n_owned] = CT_full @ (vals_a @ f_coeffs[idx_a, :])
            return True

        s_full.solve_with_rhs_callable(
            _rhs_f,
            n_steps=N_T * 8,
            record_every=8,
            on_record=lambda k, _t, u: u_ref_all.__setitem__(k, E_full @ u),
            zero_initial_conditions=True,
        )

        fac_T = factor_collar_system(conn_T.K_tilde, G_T, active_idx_T, alpha_step1)
        s1_times = [0.5, 1.0, 1.25, 1.5, 1.75]
        fig1, axes1 = plt.subplots(3, len(s1_times), figsize=(3.2 * len(s1_times), 6.8), constrained_layout=True)
        print("\n=== Stage 1: Moving Receivers (L) ===")
        for col_i, t_eval in enumerate(s1_times):
            l_idx = round(t_eval / dt_s)
            u_rec, _ = move_receiver_snapshot(
                f_coeffs, l_idx, conn_T.K_tilde, G_T, active_idx_T, local_prop, alpha_step1,
                basis_T=basis_T, factor=fac_T,
            )
            u_ref = u_ref_all[l_idx]
            err = collar.norm(u_rec - u_ref) / collar.norm(u_ref)
            corr = collar.inner_product(u_rec, u_ref) / (collar.norm(u_rec) * collar.norm(u_ref))
            print(f"  t={t_eval:4.2f}: rel_L2_err={err:.4f}, corr={corr:.4f}")

            vmax = max(float(np.max(np.abs(u_ref))), 1e-6)
            ext = [xs_col[0], xs_col[-1], ys_col[0], ys_col[-1]]
            axes1[0, col_i].imshow(u_ref.reshape(ny_c, nx_c), origin="lower", extent=ext, aspect="auto", vmin=-vmax, vmax=vmax, cmap="RdBu_r")
            axes1[0, col_i].set_title(f"Ref t={t_eval:.2f}")
            axes1[1, col_i].imshow(u_rec.reshape(ny_c, nx_c), origin="lower", extent=ext, aspect="auto", vmin=-vmax, vmax=vmax, cmap="RdBu_r")
            axes1[1, col_i].set_title(f"Redatumed (err={err:.2f})")
            axes1[2, col_i].imshow((u_rec - u_ref).reshape(ny_c, nx_c), origin="lower", extent=ext, aspect="auto", vmin=-vmax, vmax=vmax, cmap="RdBu_r")
            axes1[2, col_i].set_title(f"Diff (corr={corr:.3f})")

        fig1.suptitle(f"Exact Redatuming Step 1 (Moving Receivers, {pde_form})", fontsize=13)
        p1 = out_dir / f"redatuming_step1_moving_receivers_{pde_form}.png"
        fig1.savefig(p1, dpi=150)
        plt.close(fig1)

        # ---- Stage 2: Moving Sources (L_cal) ----
        L_tensor = build_moving_receivers_operator(
            conn_T.K_tilde, G_T, active_idx_T, local_prop, alpha_step2,
            basis_T=basis_T, use_exact_local_for_early_times=True,
        )
        t_c, x_c, y_c, sigma_t, sigma_x = 0.15, 0.0, -0.25, 0.08, 0.14
        def g_t(t):
            return math.exp(-((t - t_c) / sigma_t) ** 2) if t > 0.0 else 0.0
        def s_x(x):
            return np.exp(-((x[0] - x_c) ** 2 + (x[1] - y_c) ** 2) / (sigma_x ** 2))
        t_grid_T = np.linspace(0.0, T, N_T + 1)
        oracle_res = solve_interior_source(
            ad_full, t_grid_T, g_t=g_t, s_x=s_x, C=acq_full.C_rec, E_collar=E_full, return_final_u=False
        )
        assert oracle_res.W_gamma is not None and oracle_res.W_collar is not None

        s_col = np.exp(-((collar.points[:, 0] - x_c) ** 2 + (collar.points[:, 1] - y_c) ** 2) / (sigma_x ** 2))
        F_vals = np.array([g_t(float(t)) for t in t_grid_T], dtype=np.float64)[:, None] * s_col[None, :]
        W_spatial_F, _ = synthesize_boundary_trace(F_vals, L_tensor, collar, geom_basis.G_x, basis_T)
        W_gamma_syn = geom_basis.G_x @ W_spatial_F.T
        tr_err = np.linalg.norm(W_gamma_syn[:, : N_half + 1] - oracle_res.W_gamma[:, : N_half + 1]) / np.linalg.norm(
            oracle_res.W_gamma[:, : N_half + 1]
        )

        print("\n=== Stage 2: Moving Sources (L_cal) ===")
        print(f"  Eq. (40) boundary trace rel_err on [0, T/2]: {tr_err:.4f}")

        fac_half = factor_collar_system(conn_half.K_tilde, G_half, active_idx_half, alpha_step2)
        s2_times = [0.35, 0.50, 0.75, 1.00]
        fig2, axes2 = plt.subplots(3, len(s2_times), figsize=(3.4 * len(s2_times), 6.8), constrained_layout=True)
        for col_i, t_eval in enumerate(s2_times):
            l_idx = round(t_eval / dt_s)
            w_rec, _ = move_source_snapshot(
                F_vals, l_idx, L_tensor, collar, conn_half.K_tilde, G_half, geom_basis.G_x,
                active_idx_half, local_prop, alpha_step2, basis_T=basis_T, basis_half=basis_half,
                factor_half=fac_half, W_spatial_F=W_spatial_F,
            )
            w_ref = oracle_res.W_collar[:, l_idx]
            err = collar.norm(w_rec - w_ref) / collar.norm(w_ref)
            corr = collar.inner_product(w_rec, w_ref) / (collar.norm(w_rec) * collar.norm(w_ref))
            print(f"  t={t_eval:4.2f}: rel_L2_err={err:.4f}, corr={corr:.4f}")

            vmax = max(float(np.max(np.abs(w_ref))), 1e-6)
            ext = [xs_col[0], xs_col[-1], ys_col[0], ys_col[-1]]
            axes2[0, col_i].imshow(w_ref.reshape(ny_c, nx_c), origin="lower", extent=ext, aspect="auto", vmin=-vmax, vmax=vmax, cmap="RdBu_r")
            axes2[0, col_i].set_title(f"Ref t={t_eval:.2f}")
            axes2[1, col_i].imshow(w_rec.reshape(ny_c, nx_c), origin="lower", extent=ext, aspect="auto", vmin=-vmax, vmax=vmax, cmap="RdBu_r")
            axes2[1, col_i].set_title(f"Redatumed (err={err:.2f})")
            axes2[2, col_i].imshow((w_rec - w_ref).reshape(ny_c, nx_c), origin="lower", extent=ext, aspect="auto", vmin=-vmax, vmax=vmax, cmap="RdBu_r")
            axes2[2, col_i].set_title(f"Diff (corr={corr:.3f})")

        fig2.suptitle(f"Exact Redatuming Step 2 (Moving Sources, {pde_form})", fontsize=13)
        p2 = out_dir / f"redatuming_step2_moving_sources_{pde_form}.png"
        fig2.savefig(p2, dpi=150)
        plt.close(fig2)
        print(f"\nSaved plots:\n  {p1}\n  {p2}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-stage exact redatuming 2D benchmark demo.")
    parser.add_argument("--pde-form", choices=["divergence", "non_divergence"], default="divergence")
    parser.add_argument("--n-xs", type=int, default=25)
    parser.add_argument("--h-scale-full", type=float, default=0.14)
    parser.add_argument("--h-scale-loc", type=float, default=0.16)
    parser.add_argument("--alpha-step1", type=float, default=5e-5)
    parser.add_argument("--alpha-step2", type=float, default=1e-4)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    run_demo(
        pde_form=args.pde_form,
        n_xs=args.n_xs,
        h_scale_full=args.h_scale_full,
        h_scale_loc=args.h_scale_loc,
        alpha_step1=args.alpha_step1,
        alpha_step2=args.alpha_step2,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
