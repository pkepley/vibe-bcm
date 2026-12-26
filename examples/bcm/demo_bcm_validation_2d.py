"""Boundary Control (BC) 2D curved-domain validation & volume recovery benchmark.

Runs the mandatory Section 7 validation checks on:
1. Curved P2 unit disk (c = 1, full boundary Gamma = dOmega):
   - Direct boundary submesh trace vs. independent coarser curved boundary mesh projection
   - Integrator comparison on the Blagoveshchenskii identity (Crank-Nicolson, Suzuki4, RK4)
   - HDF5 trace archiving and reload
   - Euclidean volume recovery m_hat(tau) vs. exact pi * tau * (2 - tau) across alpha
2. Curved P2 quarter-annulus (c = 1, partial curved boundary Gamma = outer arc):
   - Reciprocity, Blagoveshchenskii identity, and K_tilde symmetry & PSD spectrum

Saves headless plots to ``outputs/bcm_validation_diagnostics.png`` and
``outputs/bcm_disk_volume_recovery.png``.
"""

from __future__ import annotations

import argparse
from functools import partial
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from mpi4py import MPI
import numpy as np
import scipy.linalg

from bcm import (
    BoundaryControlSpace,
    CircularArcCurve,
    ConnectingLinearOperator,
    BSplineBasis,
    GeometricBoundaryBasis,
    TraceDataset,
    WaveSolverForwardAdapter,
    WaveSolverWorkerFactory,
    assemble_connecting_matrix,
    assemble_dirichlet_prolongation,
    assemble_dirichlet_receiver_weights,
    build_spacetime_gram,
    build_spacetime_sobolev_gram,
    build_volume_rhs_from_dataset,
    check_blagoveshchenskii_identity,
    check_connecting_matrix_spectrum,
    check_discrete_reciprocity,
    check_generalized_spectrum,
    coarsen_boundary_mesh_1d,
    create_adapted_quarter_annulus_2d,
    estimate_operator_noise_norm,
    estimate_volume_curve,
    inject_dataset_noise,
    record_response_tensor,
    relative_alpha_metrics,
)
from wave_solver import SolverConfig, TimeStepperConfig, WaveProblem, WaveSolver, create_adapted_disk_2d


def _build_disk_components(
    T: float,
    n_ts: int,
    substeps_per_spline: int,
    substeps_per_record: int,
    h_scale: float,
    method: str,
    coarse_factor: int | None = None,
    bc_type: str = "neumann",
    spline_degree: int = 3,
) -> tuple[WaveSolverForwardAdapter, BoundaryControlSpace, BSplineBasis]:
    basis = BSplineBasis(T=T, n_ts=n_ts, degree=spline_degree)
    grid = basis.recording_grid(substeps_per_spline=substeps_per_spline)
    dt_fem = grid.dt_r / float(substeps_per_record)

    bundle = create_adapted_disk_2d(h_scale=h_scale, mesh_order=2, comm=MPI.COMM_SELF)
    problem = WaveProblem(mesh=bundle.mesh, c=1.0, bc_type=bc_type)  # type: ignore[arg-type]
    factories = {
        "average_acceleration": TimeStepperConfig.average_acceleration,
        "suzuki4": TimeStepperConfig.suzuki4,
        "rk4": TimeStepperConfig.rk4,
    }
    time_cfg = factories[method](
        dt=dt_fem, t_end=2.0 * T, n_steps=(grid.n_tr - 1) * substeps_per_record
    )
    solver_cfg = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)
    solver = WaveSolver(problem, time_cfg, solver_cfg)
    solver.assemble()

    if coarse_factor is None:
        cs = BoundaryControlSpace.from_domain(
            bundle.mesh, solver.V, facet_tags=bundle.facet_tags, gamma_tags=1, control_degree=1
        )
    else:
        cs_fine = BoundaryControlSpace.from_domain(
            bundle.mesh, solver.V, facet_tags=bundle.facet_tags, gamma_tags=1, control_degree=2
        )
        coarse_mesh = coarsen_boundary_mesh_1d(cs_fine.submesh, factor=coarse_factor, mesh_order=2)
        cs = BoundaryControlSpace.from_coarse_boundary_mesh(
            bundle.mesh,
            solver.V,
            coarse_mesh,
            facet_tags=bundle.facet_tags,
            gamma_tags=1,
            control_degree=1,
        )
    adapter = WaveSolverForwardAdapter(solver)
    if bc_type == "dirichlet":
        blk = solver.dirichlet_blocks
        assert blk is not None
        adapter.P_dirichlet = assemble_dirichlet_prolongation(
            bundle.mesh, solver.V, cs, blk.boundary_dofs, facet_tags=bundle.facet_tags, gamma_tags=1
        )
        adapter.Phi_R_dirichlet = assemble_dirichlet_receiver_weights(
            bundle.mesh, solver.V, blk.boundary_dofs, facet_tags=bundle.facet_tags, receiver_tags=1, pde_form="divergence"
        )
    return adapter, cs, basis


def main() -> None:
    parser = argparse.ArgumentParser(description="2D Curved-Domain Boundary Control Validation Demo")
    parser.add_argument("--workers", type=int, default=4, help="Number of single-core spawn workers")
    parser.add_argument("--h-scale", type=float, default=0.14, help="Disk mesh size scale")
    parser.add_argument("--n-ts", type=int, default=33, help="Number of temporal cubic B-splines")
    parser.add_argument(
        "--bc-type",
        choices=("neumann", "dirichlet"),
        default="neumann",
        help="Boundary data type: 'neumann' (N-to-D, default) or 'dirichlet' (D-to-N)",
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
        help="Number of right-endpoint temporal splines crossing t=T (default: (p+1)//2 for D-to-N, 0 for N-to-D).",
    )
    parser.add_argument(
        "--reg-norm",
        choices=("l2", "h1"),
        default=None,
        help="Tikhonov penalty norm for discrete-basis volume sweep: 'l2' or space-time Sobolev 'h1' (default: 'h1' for D-to-N, 'l2' for N-to-D).",
    )
    parser.add_argument(
        "--discrete-only",
        action="store_true",
        help="Skip Sections 1-5 and run only Section 6 discrete-basis volume & noise sweep (reusing cached HDF5 if present).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Output directory")
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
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
    deg_suffix = f"_p{p_deg}" if p_deg != 3 else ""
    fine_suffix = "_fine" if bc_type == "dirichlet" else ""
    bc_suffix = ("_dton" if bc_type == "dirichlet" else "") + deg_suffix + fine_suffix
    extra_sfx = (f"_u{r_unc_eff}" if r_unc_eff > 0 else "") + (
        "_h1" if args.reg_norm == "h1" else ""
    )

    T = 1.2
    substeps_per_spline = 10 if bc_type == "dirichlet" else 8
    n_ts_eff = 50 if (bc_type == "dirichlet" and args.n_ts == 33) else args.n_ts
    basis = BSplineBasis(T=T, n_ts=n_ts_eff, degree=p_deg)
    grid = basis.recording_grid(substeps_per_spline=substeps_per_spline)
    tau_grid = np.linspace(0.25, 1.15, 19)
    exact_vols = np.array([math.pi * t * (2.0 - t) if t < 1.0 else math.pi for t in tau_grid])

    if args.discrete_only:
        disc_h5 = out_dir / f"bcm_disk_discrete{bc_suffix}_traces.h5"
        if not disc_h5.exists():
            raise FileNotFoundError(f"--discrete-only requires cached archive {disc_h5}")
        ds_disc = TraceDataset.load(disc_h5)
        if r_unc_eff != 0:
            ds_disc = ds_disc.with_right_unclamped(r_unc_eff)
        assert ds_disc.control_basis is not None
        basis_d = ds_disc.basis
        grid_d = ds_disc.grid
        if args.reg_norm == "h1":
            bx_d = (2.0 * float(ds_disc.control_basis.h_panel)) ** 2
            G_disc = build_spacetime_sobolev_gram(
                basis_d.gram_matrix(), ds_disc.control_basis.G_x, basis_d.stiffness_matrix(), ds_disc.control_basis.K_x,
                beta_t=0.0, beta_x=bx_d,
            )
        else:
            G_disc = build_spacetime_gram(basis_d.gram_matrix(), ds_disc.control_basis.G_x)
        disc_vols: dict[float, tuple[np.ndarray, float]] = {}
        base_alpha_disc = 1e-3 if bc_type == "dirichlet" else 1e-4
        print("=" * 72)
        print(
            f"6. [Inversion Validation] Discrete Basis ({bc_type}, r={basis_d.right_unclamped}, "
            f"reg={args.reg_norm}) + Noise Sweep (from {disc_h5})"
        )
        print("=" * 72)
        for noise_lvl in (0.0, 1e-3, 1e-2):
            ds_n, _ = inject_dataset_noise(ds_disc, noise_lvl, seed=0)
            D_use = ds_n.D
            b_disc = build_volume_rhs_from_dataset(ds_n, quadrature="auto")
            rec_n = check_discrete_reciprocity(D_use)
            conn_n = assemble_connecting_matrix(D_use, basis_d, grid_d, quadrature="auto")
            spec_g = check_generalized_spectrum(conn_n.K_tilde, G_disc)
            est_op = estimate_operator_noise_norm(
                basis_d, grid_d, G_disc, method="from_antisymmetric", D=D_use, n_draws=3, seed=5
            )
            alpha_use = max(base_alpha_disc, 1.2 * est_op.delta_op, 1.5 * spec_g.spd_alpha_floor)
            _, vols_d, _ = estimate_volume_curve(
                conn_n.K_tilde, G_disc, b_disc, basis_d, ds_disc.control_basis, tau_grid,
                alpha=alpha_use, solver="direct",
            )
            disc_vols[noise_lvl] = (vols_d, alpha_use)
            rel_full = abs(vols_d[-1] - math.pi) / math.pi
            max_rel_d = float(np.max(np.abs(vols_d - exact_vols) / exact_vols))
            print(
                f"  noise={noise_lvl:.0e} | recip={rec_n.max_rel_error:.2e}, asym={conn_n.asymmetry_rel:.2e}, "
                f"gen_lmin={spec_g.lambda_min:.2e}, delta_op={est_op.delta_op:.2e} | "
                f"alpha={alpha_use:.2e} -> full_err={100*rel_full:.2f}%, max_curve_err={100*max_rel_d:.2f}%"
            )
        fig_n, axes_n = plt.subplots(1, 2, figsize=(12.0, 4.7))
        axes_n[0].plot(tau_grid, exact_vols, "k-", linewidth=2.2, label=r"Exact $\pi\tau(2-\tau)$")
        for noise_lvl, (vols_d, alpha_use) in disc_vols.items():
            n_lbl = "noise-free" if noise_lvl == 0.0 else rf"$\sigma_{{\mathrm{{rel}}}}={noise_lvl:.0e}$"
            axes_n[0].plot(tau_grid, vols_d, "o-", markersize=4, label=rf"{n_lbl} ($\alpha={alpha_use:.1e}$)")
            rel_d = np.abs(vols_d - exact_vols) / exact_vols
            axes_n[1].semilogy(tau_grid, rel_d, "o-", markersize=4, label=rf"{n_lbl} ($\alpha={alpha_use:.1e}$)")
        axes_n[0].set_xlabel(r"Travel time $\tau$")
        axes_n[0].set_ylabel(r"Euclidean Area $m(\tau)$")
        axes_n[0].set_title("Volume Recovery Across Noise Levels")
        axes_n[0].grid(True, alpha=0.3)
        axes_n[0].legend(fontsize=8)
        axes_n[1].set_xlabel(r"Travel time $\tau$")
        axes_n[1].set_ylabel("Relative Volume Error")
        axes_n[1].set_title("Relative Volume Error Across Noise Levels")
        axes_n[1].grid(True, alpha=0.3)
        axes_n[1].legend(fontsize=8)
        unc_tag = f", r={basis_d.right_unclamped}" if basis_d.right_unclamped > 0 else ""
        reg_tag = f", {args.reg_norm.upper()}" if args.reg_norm == "h1" else ""
        fig_n.suptitle(
            f"Discrete-Basis Volume Recovery & Noise Sweep ({bc_type}{unc_tag}{reg_tag}, non-commensurate $\\Delta t_{{\\mathrm{{fem}}}}$)",
            fontsize=11.5,
        )
        fig_n.tight_layout()
        noise_plot_path = out_dir / f"bcm_disk_discrete{bc_suffix}{extra_sfx}_noise_sweep.png"
        fig_n.savefig(noise_plot_path, dpi=150)
        plt.close(fig_n)
        print(f"  Saved discrete-receiver noise-sweep plot: {noise_plot_path}")
        return

    print("=" * 72)
    print(f"1. [Code Verification] Curved P2 Unit Disk ({bc_type}, Exact Galerkin Submesh Trace)")
    print("=" * 72)
    factory_direct = WaveSolverWorkerFactory(
        mesh_factory=partial(create_adapted_disk_2d, h_scale=args.h_scale, mesh_order=2),
        time_config=TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T, n_steps=grid.n_tr - 1),
        solver_config=SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0),
        c=1.0,
        gamma_tags=1,
        acquisition_mode="exact_galerkin",
        control_degree=1,
        coarse_factor=None,
        bc_type=bc_type,  # type: ignore[arg-type]
    )
    h5_path = out_dir / f"bcm_disk{bc_suffix}_traces.h5"
    ds_disk = record_response_tensor(
        basis,
        grid,
        worker_factory=factory_direct,
        n_workers=args.workers,
        archive_path=h5_path,
        metadata={"geometry": "unit_disk_p2", "method": "suzuki4", "h_scale": args.h_scale},
    )
    ds_loaded = TraceDataset.load(h5_path)
    assert np.array_equal(ds_loaded.D, ds_disk.D)

    recip_disk = check_discrete_reciprocity(ds_loaded.D)
    conn_disk = assemble_connecting_matrix(ds_loaded.D, basis, grid, quadrature="auto")
    spec_disk = check_connecting_matrix_spectrum(conn_disk.M_mat, conn_disk.K_tilde)
    eigs_disk = scipy.linalg.eigvalsh(conn_disk.K_tilde)

    adapter_disk, cs_disk, _ = _build_disk_components(
        T, n_ts_eff, substeps_per_spline, 1, args.h_scale, "suzuki4", None, bc_type=bc_type, spline_degree=p_deg
    )
    try:
        blag_disk = check_blagoveshchenskii_identity(
            adapter_disk, cs_disk, basis, conn_disk.K_tilde, grid=grid, n_trials=3, seed=0
        )
    finally:
        adapter_disk.close()

    # Matrix-free FFT consistency check
    K_mf = ConnectingLinearOperator(ds_loaded.D, basis, grid, quadrature="auto")
    rng = np.random.default_rng(42)
    v_test = rng.standard_normal(conn_disk.size)
    mf_err = float(np.linalg.norm(K_mf.matvec(v_test) - conn_disk.K_tilde @ v_test)) / float(
        np.linalg.norm(conn_disk.K_tilde @ v_test)
    )

    print(
        f"  N_xs={cs_disk.n_xs}, N_ts={basis.n_ts}, N={conn_disk.size}, "
        f"N_fem={cs_disk.n_fem}, record={ds_disk.metadata['record_wall_time']:.2f}s, "
        f"assemble={conn_disk.assembly_time:.2f}s"
    )
    print(f"  HDF5 archive: {h5_path} ({h5_path.stat().st_size / 1e6:.2f} MB)")
    print(f"  [Check 1] Discrete reciprocity max rel err : {recip_disk.max_rel_error:.3e}")
    print(f"  [Check 2] Blagoveshchenskii max rel err    : {blag_disk.max_rel_error:.3e}")
    print(f"  [Check 3] ||M - M^T|| / ||M||              : {spec_disk.asymmetry_rel:.3e}")
    print(f"  [Check 3] lambda_min / lambda_max          : {spec_disk.lambda_min:.3e} / {spec_disk.lambda_max:.3e}")
    print(f"  [Bonus]   Matrix-free FFT vs dense rel err : {mf_err:.3e}")

    print("\n" + "=" * 72)
    print("2. [Code Verification] Curved P2 Unit Disk (Coarser Exact Galerkin Mesh, factor=2)")
    print("=" * 72)
    factory_coarse = WaveSolverWorkerFactory(
        mesh_factory=partial(create_adapted_disk_2d, h_scale=args.h_scale, mesh_order=2),
        time_config=TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T, n_steps=grid.n_tr - 1),
        solver_config=SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0),
        c=1.0,
        gamma_tags=1,
        acquisition_mode="exact_galerkin",
        control_degree=1,
        coarse_factor=2,
        coarse_mesh_order=2,
        bc_type=bc_type,  # type: ignore[arg-type]
    )
    ds_coarse = record_response_tensor(
        basis, grid, worker_factory=factory_coarse, n_workers=args.workers
    )
    recip_coarse = check_discrete_reciprocity(ds_coarse.D)
    conn_coarse = assemble_connecting_matrix(ds_coarse.D, basis, grid, quadrature="auto")
    spec_coarse = check_connecting_matrix_spectrum(conn_coarse.M_mat, conn_coarse.K_tilde)
    adapter_c, cs_coarse, _ = _build_disk_components(
        T, n_ts_eff, substeps_per_spline, 1, args.h_scale, "suzuki4", 2, bc_type=bc_type, spline_degree=p_deg
    )
    try:
        blag_coarse = check_blagoveshchenskii_identity(
            adapter_c, cs_coarse, basis, conn_coarse.K_tilde, grid=grid, n_trials=2, seed=1
        )
    finally:
        adapter_c.close()

    print(f"  Coarse N_xs={cs_coarse.n_xs} (vs direct {cs_disk.n_xs}), max_proj_dist={cs_coarse.max_projection_distance:.3e}")
    print(f"  [Check 1] Reciprocity max rel err       : {recip_coarse.max_rel_error:.3e}")
    print(f"  [Check 2] Blagoveshchenskii max rel err : {blag_coarse.max_rel_error:.3e}")
    print(f"  [Check 3] ||M - M^T|| / ||M||           : {spec_coarse.asymmetry_rel:.3e}, lambda_min={spec_coarse.lambda_min:.3e}")

    print("\n" + "=" * 72)
    print("3. Curved P2 Quarter-Annulus (Partial Boundary Gamma = Outer Arc)")
    print("=" * 72)
    T_qa = 0.8
    basis_qa = BSplineBasis(T=T_qa, n_ts=13, degree=p_deg)
    grid_qa = basis_qa.recording_grid(substeps_per_spline=substeps_per_spline)
    qa_bundle = create_adapted_quarter_annulus_2d(
        r_inner=0.5, r_outer=1.0, h_scale=0.14, mesh_order=2, comm=MPI.COMM_SELF
    )
    qa_time = TimeStepperConfig.suzuki4(dt=grid_qa.dt_r, t_end=2.0 * T_qa, n_steps=grid_qa.n_tr - 1)
    qa_solver_cfg = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)
    with WaveSolver(
        WaveProblem(mesh=qa_bundle.mesh, c=1.0, bc_type=bc_type), qa_time, qa_solver_cfg  # type: ignore[arg-type]
    ) as qa_solver:
        qa_solver.assemble()
        cs_qa = BoundaryControlSpace.from_domain(
            qa_bundle.mesh,
            qa_solver.V,
            facet_tags=qa_bundle.facet_tags,
            gamma_tags=[1],
            control_degree=1,
            zero_endpoints=(bc_type == "dirichlet"),
        )
        qa_adapter = WaveSolverForwardAdapter(qa_solver)
        if bc_type == "dirichlet":
            blk_qa = qa_solver.dirichlet_blocks
            assert blk_qa is not None
            qa_adapter.P_dirichlet = assemble_dirichlet_prolongation(
                qa_bundle.mesh, qa_solver.V, cs_qa, blk_qa.boundary_dofs, facet_tags=qa_bundle.facet_tags, gamma_tags=[1]
            )
            qa_adapter.Phi_R_dirichlet = assemble_dirichlet_receiver_weights(
                qa_bundle.mesh,
                qa_solver.V,
                blk_qa.boundary_dofs,
                facet_tags=qa_bundle.facet_tags,
                receiver_tags=[1, 2, 3, 4],
                pde_form="divergence",
            )
        ds_qa = record_response_tensor(basis_qa, grid_qa, runner=qa_adapter, control_space=cs_qa)
        recip_qa = check_discrete_reciprocity(ds_qa.D)
        conn_qa = assemble_connecting_matrix(ds_qa.D, basis_qa, grid_qa, quadrature="auto")
        blag_qa = check_blagoveshchenskii_identity(
            qa_adapter, cs_qa, basis_qa, conn_qa.K_tilde, grid=grid_qa, n_trials=2, seed=2
        )
        spec_qa = check_connecting_matrix_spectrum(conn_qa.M_mat, conn_qa.K_tilde)
    print(f"  Quarter-annulus N_xs={cs_qa.n_xs}, |Gamma|={cs_qa.measure:.6f} (exact {0.5*math.pi:.6f})")
    print(f"  [Check 1] Reciprocity max rel err       : {recip_qa.max_rel_error:.3e}")
    print(f"  [Check 2] Blagoveshchenskii max rel err : {blag_qa.max_rel_error:.3e}")
    print(f"  [Check 3] ||M - M^T|| / ||M||           : {spec_qa.asymmetry_rel:.3e}, lambda_min={spec_qa.lambda_min:.3e}")

    print("\n" + "=" * 72)
    print("4. Integrator Benchmark on Blagoveshchenskii Identity (Curved Disk)")
    print("=" * 72)
    T_cmp = 0.8
    basis_cmp = BSplineBasis(T=T_cmp, n_ts=9, degree=p_deg)
    sub_cmp = 10 if bc_type == "dirichlet" else 6
    grid_cmp = basis_cmp.recording_grid(substeps_per_spline=sub_cmp)
    integrator_specs = [
        ("Crank-Nicolson\n(2nd-order)", "average_acceleration", 2),
        ("Suzuki4\n(4th-order implicit)", "suzuki4", 1),
        ("RK4\n(4th-order explicit)", "rk4", 4),
    ]
    integ_labels: list[str] = []
    integ_errs: list[float] = []
    for label, method, sub in integrator_specs:
        ad_i, cs_i, _ = _build_disk_components(
            T_cmp, 9, sub_cmp, sub, 0.28, method, None, bc_type=bc_type, spline_degree=p_deg
        )
        try:
            ds_i = record_response_tensor(basis_cmp, grid_cmp, runner=ad_i, control_space=cs_i)
            conn_i = assemble_connecting_matrix(ds_i.D, basis_cmp, grid_cmp, quadrature="auto")
            blag_i = check_blagoveshchenskii_identity(
                ad_i, cs_i, basis_cmp, conn_i.K_tilde, grid=grid_cmp, n_trials=3, seed=5
            )
            integ_labels.append(label)
            integ_errs.append(blag_i.max_rel_error)
            print(f"  {method:22s} (substeps={sub}): Blagoveshchenskii max rel err = {blag_i.max_rel_error:.3e}")
        finally:
            ad_i.close()

    print("\n" + "=" * 72)
    print("5. Euclidean Volume Recovery on Curved Unit Disk (c = 1)")
    print("=" * 72)
    G_disk = build_spacetime_gram(basis.gram_matrix(), cs_disk.G_x)
    b_disk = build_volume_rhs_from_dataset(ds_loaded, quadrature="auto")
    G_coarse = build_spacetime_gram(basis.gram_matrix(), cs_coarse.G_x)
    b_coarse = build_volume_rhs_from_dataset(ds_coarse, quadrature="auto")

    tau_grid = np.linspace(0.25, 1.15, 19)
    exact_vols = np.array([math.pi * t * (2.0 - t) if t < 1.0 else math.pi for t in tau_grid])

    alphas = [1e-2, 1e-3, 1e-4] if bc_type == "dirichlet" else [1e-4, 1e-5, 1e-6]
    alpha_mid = alphas[1]
    vols_by_alpha: dict[float, np.ndarray] = {}
    for alpha in alphas:
        _, vols, res_list = estimate_volume_curve(
            conn_disk.K_tilde, G_disk, b_disk, basis, cs_disk, tau_grid, alpha=alpha, preconditioner="gram_lu"
        )
        vols_by_alpha[alpha] = vols
        mean_iters = float(np.mean([r.n_iters for r in res_list]))
        max_rel = float(np.max(np.abs(vols - exact_vols) / exact_vols))
        rel_m = relative_alpha_metrics(alpha, conn_disk.K_tilde, G_disk)
        print(
            f"  Direct  alpha={alpha:.0e} (rel={rel_m['alpha_rel_spectral']:.1e}): "
            f"max rel vol err = {100*max_rel:5.2f}%, mean PCG iters = {mean_iters:.1f}"
        )

    _, vols_coarse, res_coarse = estimate_volume_curve(
        conn_coarse.K_tilde, G_coarse, b_coarse, basis, cs_coarse, tau_grid, alpha=alpha_mid, preconditioner="gram_lu"
    )
    max_rel_c = float(np.max(np.abs(vols_coarse - exact_vols) / exact_vols))
    print(
        f"  Coarse  alpha={alpha_mid:.0e}: max rel vol err = {100*max_rel_c:5.2f}%, "
        f"mean PCG iters = {np.mean([r.n_iters for r in res_coarse]):.1f}"
    )

    # --- Plot 1: Validation Diagnostics ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    ax = axes[0]
    mask_d = recip_disk.per_step_rel_error > 0
    mask_c = recip_coarse.per_step_rel_error > 0
    mask_q = recip_qa.per_step_rel_error > 0
    ax.semilogy(grid.times[mask_d], recip_disk.per_step_rel_error[mask_d], label="Disk (direct)")
    ax.semilogy(grid.times[mask_c], recip_coarse.per_step_rel_error[mask_c], "--", label="Disk (coarse 2x)")
    ax.semilogy(grid_qa.times[mask_q], recip_qa.per_step_rel_error[mask_q], ":", label="Quarter-annulus")
    ax.axhline(1e-10, color="k", linestyle="-.", linewidth=0.9, label="Spec threshold (1e-10)")
    ax.set_xlabel("Time $t_n$")
    ax.set_ylabel(r"$\|D_n - D_n^T\|_F / \|D_n\|_F$")
    ax.set_title("Check 1: Discrete Reciprocity")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    colors = ["#4c78a8", "#54a24b", "#f58518"]
    bars = ax.bar(integ_labels, integ_errs, color=colors)
    ax.set_yscale("log")
    ax.set_ylabel("Max Relative Error")
    ax.set_title("Check 2: Blagoveshchenskii Identity")
    ax.grid(True, axis="y", alpha=0.3)
    for bar, val in zip(bars, integ_errs, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, val * 1.25, f"{val:.1e}", ha="center", va="bottom", fontsize=8)

    ax = axes[2]
    pos_eigs = np.sort(eigs_disk[eigs_disk > 0])[::-1]
    ax.semilogy(np.arange(1, len(pos_eigs) + 1), pos_eigs, label=r"$\lambda_k(\tilde{K}) > 0$")
    ax.axhline(1e-5, color="tab:red", linestyle="--", linewidth=1.0, label=r"$\alpha = 10^{-5}$")
    ax.set_xlabel("Eigenvalue index $k$")
    ax.set_ylabel("Eigenvalue")
    ax.set_title(rf"Check 3: $\tilde{{K}}$ Spectrum ($\lambda_{{\min}}={spec_disk.lambda_min:.1e}$)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle(f"Code Verification Diagnostics ({bc_type}, exact Galerkin, noise-free)", fontsize=11.5)
    fig.tight_layout()
    diag_path = out_dir / f"bcm_validation_diagnostics{bc_suffix}.png"
    fig.savefig(diag_path, dpi=150)
    plt.close(fig)

    # --- Plot 2: Euclidean Volume Recovery ---
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))

    ax = axes[0]
    ax.plot(tau_grid, exact_vols, "k-", linewidth=2.2, label=r"Exact $\pi\tau(2-\tau)$")
    for alpha in alphas:
        ax.plot(tau_grid, vols_by_alpha[alpha], "o-", markersize=4, label=rf"Direct, $\alpha={alpha:.0e}$")
    ax.plot(tau_grid, vols_coarse, "s--", markersize=4, label=rf"Coarse 2x, $\alpha={alpha_mid:.0e}$")
    ax.set_xlabel(r"Travel time $\tau$")
    ax.set_ylabel(r"Euclidean Area $m(\tau)$")
    ax.set_title(rf"Curved Unit Disk ($c \equiv 1$, {bc_type}): Volume Recovery")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    for alpha in alphas:
        rel = np.abs(vols_by_alpha[alpha] - exact_vols) / exact_vols
        ax.semilogy(tau_grid, rel, "o-", markersize=4, label=rf"Direct, $\alpha={alpha:.0e}$")
    rel_c = np.abs(vols_coarse - exact_vols) / exact_vols
    ax.semilogy(tau_grid, rel_c, "s--", markersize=4, label=rf"Coarse 2x, $\alpha={alpha_mid:.0e}$")
    ax.set_xlabel(r"Travel time $\tau$")
    ax.set_ylabel("Relative Volume Error")
    ax.set_title("Relative Volume Recovery Error")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle(f"Curved Unit Disk Volume Recovery ({bc_type}, exact Galerkin, noise-free)", fontsize=11.5)
    fig.tight_layout()
    vol_path = out_dir / f"bcm_disk_volume_recovery{bc_suffix}.png"
    fig.savefig(vol_path, dpi=150)
    plt.close(fig)

    print(f"\nSaved plots:\n  - {diag_path}\n  - {vol_path}")

    print("\n" + "=" * 72)
    print(f"6. [Inversion Validation] Discrete Basis ({bc_type}) + Non-Commensurate dt_fem + Noise Sweep")
    print("=" * 72)
    circle = CircularArcCurve(center=(0.0, 0.0), radius=1.0, closed=True)
    geom_basis = GeometricBoundaryBasis.uniform(circle, n_xs=cs_disk.n_xs, degree=1)
    dt_fem_nc = grid.dt_r * 0.83
    h_scale_disc = (0.5 * args.h_scale) if bc_type == "dirichlet" else args.h_scale
    factory_disc = WaveSolverWorkerFactory(
        mesh_factory=partial(create_adapted_disk_2d, h_scale=h_scale_disc, mesh_order=2),
        time_config=TimeStepperConfig.suzuki4(dt=dt_fem_nc, t_end=2.0 * T + 2.0 * dt_fem_nc),
        solver_config=SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0),
        c=1.0,
        gamma_tags=1,
        geom_basis=geom_basis,
        receiver_oversampling=2.0,
        bc_type=bc_type,  # type: ignore[arg-type]
    )
    ds_disc = record_response_tensor(
        basis,
        grid,
        worker_factory=factory_disc,
        n_workers=args.workers,
        archive_path=out_dir / f"bcm_disk_discrete{bc_suffix}_traces.h5",
        metadata={"geometry": "unit_disk_p2_discrete", "method": "suzuki4", "h_scale": h_scale_disc},
    )
    if r_unc_eff != 0:
        ds_disc = ds_disc.with_right_unclamped(r_unc_eff)
    assert ds_disc.control_basis is not None
    basis_d6 = ds_disc.basis
    grid_d6 = ds_disc.grid
    if args.reg_norm == "h1":
        bx_d6 = (2.0 * float(ds_disc.control_basis.h_panel)) ** 2
        G_disc = build_spacetime_sobolev_gram(
            basis_d6.gram_matrix(), ds_disc.control_basis.G_x, basis_d6.stiffness_matrix(), ds_disc.control_basis.K_x,
            beta_t=0.0, beta_x=bx_d6,
        )
    else:
        G_disc = build_spacetime_gram(basis_d6.gram_matrix(), ds_disc.control_basis.G_x)
    disc_vols: dict[float, tuple[np.ndarray, float]] = {}
    base_alpha_disc = 1e-3 if bc_type == "dirichlet" else 1e-4
    for noise_lvl in (0.0, 1e-3, 1e-2):
        ds_n, _ = inject_dataset_noise(ds_disc, noise_lvl, seed=0)
        D_use = ds_n.D
        b_disc = build_volume_rhs_from_dataset(ds_n, quadrature="auto")
        rec_n = check_discrete_reciprocity(D_use)
        conn_n = assemble_connecting_matrix(D_use, basis_d6, grid_d6, quadrature="auto")
        spec_g = check_generalized_spectrum(conn_n.K_tilde, G_disc)
        est_op = estimate_operator_noise_norm(
            basis_d6, grid_d6, G_disc, method="from_antisymmetric", D=D_use, n_draws=3, seed=5
        )
        alpha_use = max(base_alpha_disc, 1.2 * est_op.delta_op, 1.5 * spec_g.spd_alpha_floor)
        _, vols_d, _ = estimate_volume_curve(
            conn_n.K_tilde,
            G_disc,
            b_disc,
            basis_d6,
            ds_disc.control_basis,
            tau_grid,
            alpha=alpha_use,
            solver="direct",
        )
        disc_vols[noise_lvl] = (vols_d, alpha_use)
        rel_full = abs(vols_d[-1] - math.pi) / math.pi
        max_rel_d = float(np.max(np.abs(vols_d - exact_vols) / exact_vols))
        print(
            f"  noise={noise_lvl:.0e} | recip={rec_n.max_rel_error:.2e}, asym={conn_n.asymmetry_rel:.2e}, "
            f"gen_lmin={spec_g.lambda_min:.2e}, delta_op={est_op.delta_op:.2e} | "
            f"alpha={alpha_use:.2e} -> full_err={100*rel_full:.2f}%, max_curve_err={100*max_rel_d:.2f}%"
        )

    # --- Plot 3: Discrete-Receiver Noise Sweep Volume Recovery ---
    fig_n, axes_n = plt.subplots(1, 2, figsize=(12.0, 4.7))
    axes_n[0].plot(tau_grid, exact_vols, "k-", linewidth=2.2, label=r"Exact $\pi\tau(2-\tau)$")
    for noise_lvl, (vols_d, alpha_use) in disc_vols.items():
        n_lbl = "noise-free" if noise_lvl == 0.0 else rf"$\sigma_{{\mathrm{{rel}}}}={noise_lvl:.0e}$"
        axes_n[0].plot(tau_grid, vols_d, "o-", markersize=4, label=rf"{n_lbl} ($\alpha={alpha_use:.1e}$)")
        rel_d = np.abs(vols_d - exact_vols) / exact_vols
        axes_n[1].semilogy(tau_grid, rel_d, "o-", markersize=4, label=rf"{n_lbl} ($\alpha={alpha_use:.1e}$)")
    axes_n[0].set_xlabel(r"Travel time $\tau$")
    axes_n[0].set_ylabel(r"Euclidean Area $m(\tau)$")
    axes_n[0].set_title("Volume Recovery Across Noise Levels")
    axes_n[0].grid(True, alpha=0.3)
    axes_n[0].legend(fontsize=8)
    axes_n[1].set_xlabel(r"Travel time $\tau$")
    axes_n[1].set_ylabel("Relative Volume Error")
    axes_n[1].set_title("Relative Volume Error Across Noise Levels")
    axes_n[1].grid(True, alpha=0.3)
    axes_n[1].legend(fontsize=8)
    fig_n.suptitle(f"Discrete-Basis Volume Recovery & Noise Sweep ({bc_type}, non-commensurate $\\Delta t_{{\\mathrm{{fem}}}}$)", fontsize=11.5)
    fig_n.tight_layout()
    noise_plot_path = out_dir / f"bcm_disk_discrete{bc_suffix}_noise_sweep.png"
    fig_n.savefig(noise_plot_path, dpi=150)
    plt.close(fig_n)
    print(f"  Saved discrete-receiver noise-sweep plot: {noise_plot_path}")


if __name__ == "__main__":
    main()
