"""Unit and physics verification tests for right-unclamped t=T temporal B-splines (Investigation 4)."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.integrate
import scipy.linalg

from bcm import (
    BSplineBasis,
    CircularArcCurve,
    ConnectingLinearOperator,
    GeometricBoundaryBasis,
    TraceDataset,
    WaveSolverWorkerFactory,
    assemble_connecting_matrix,
    build_blagoveshchenskii_kernels,
    build_harmonic_functionals,
    build_spacetime_gram,
    build_spacetime_sobolev_gram,
    build_volume_rhs_from_dataset,
    compute_support_mask,
    record_response_tensor,
    solve_control_problem,
)
from wave_solver import SolverConfig, TimeStepperConfig
from wave_solver.meshing import create_adapted_disk_2d


@pytest.mark.parametrize("degree", [3, 4, 5])
def test_unclamped_partition_of_unity_and_exact_integrals(degree: int) -> None:
    """Verify partition of unity up to t=T and exact truncated G_t, K_t, volume_rhs, and Phi."""
    T = 1.0
    dt_s = 0.05  # 20 intervals

    for r in range(1, degree + 1):
        basis = BSplineBasis.from_dt_s(T, dt_s, degree=degree, right_unclamped=r)
        assert basis.n_intervals == 20
        assert basis.n_ts == 20 - degree + r
        assert basis.dt_s == pytest.approx(dt_s, rel=0.0, abs=1e-15)
        assert basis.min_active_tau == pytest.approx((degree + 1 - r) * dt_s, rel=0.0, abs=1e-15)

        # Partition of unity at t = T when fully unclamped (r == degree)
        idx_T, vals_T = basis.eval_active(T)
        assert idx_T.size == r
        assert np.all(vals_T > 0.0)
        if r == degree:
            assert float(np.sum(vals_T)) == pytest.approx(1.0, rel=0.0, abs=1e-14)
            # Partition of unity everywhere on [p*dt_s, T]
            t_check = np.linspace(degree * dt_s, T, 51)
            B_mat = basis.eval_matrix(t_check)
            np.testing.assert_allclose(np.sum(B_mat, axis=0), 1.0, atol=1e-14)

            # Second derivatives sum to 0 on [p*dt_s, T]
            idx2_T, vals2_T = basis.eval_active_d2(T)
            assert float(np.sum(vals2_T)) == pytest.approx(0.0, abs=1e-11)

        # Exact truncated G_t and K_t on [0, T] vs scipy.integrate.quad
        G_t = basis.gram_matrix().toarray()
        K_t = basis.stiffness_matrix().toarray()
        np.testing.assert_allclose(G_t, G_t.T, atol=1e-15)
        np.testing.assert_allclose(K_t, K_t.T, atol=1e-15)
        assert float(scipy.linalg.eigvalsh(G_t)[0]) > 0.0
        assert float(scipy.linalg.eigvalsh(K_t)[0]) > 0.0

        # Check bottom-right truncated entries and neighboring clamped entries
        i_start = basis.n_ts - r
        for i in range(max(0, i_start - 1), basis.n_ts):
            for m in range(i, min(basis.n_ts, i + degree + 1)):
                t_a = max(basis.knots[i], basis.knots[m])
                t_b = min(T, min(basis.knots[i], basis.knots[m]) + (degree + 1) * dt_s)
                if t_b <= t_a:
                    g_ref, k_ref = 0.0, 0.0
                else:
                    pts = [
                        k * dt_s
                        for k in range(int(round(t_a / dt_s)) + 1, int(round(t_b / dt_s)))
                    ]
                    g_ref, _ = scipy.integrate.quad(
                        lambda t, basis=basis, i=i, m=m: float(basis.eval_psi0(t - basis.knots[i]))
                        * float(basis.eval_psi0(t - basis.knots[m])),
                        t_a,
                        t_b,
                        points=pts,
                        epsabs=1e-14,
                        epsrel=1e-13,
                    )
                    k_ref, _ = scipy.integrate.quad(
                        lambda t, basis=basis, i=i, m=m: float(basis.eval_psi0_d1(t - basis.knots[i]))
                        * float(basis.eval_psi0_d1(t - basis.knots[m])),
                        t_a,
                        t_b,
                        points=pts,
                        epsabs=1e-14,
                        epsrel=1e-13,
                    )
                assert G_t[i, m] == pytest.approx(g_ref, rel=1e-12, abs=1e-14)
                assert K_t[i, m] == pytest.approx(k_ref, rel=1e-12, abs=1e-13)

        # Exact volume_rhs on [0, T]
        b_t = basis.volume_rhs()
        for i in range(max(0, i_start - 1), basis.n_ts):
            t_a = basis.knots[i]
            t_b = min(T, t_a + (degree + 1) * dt_s)
            pts = [k * dt_s for k in range(int(round(t_a / dt_s)) + 1, int(round(t_b / dt_s)))]
            b_ref, _ = scipy.integrate.quad(
                lambda t, basis=basis, i=i: (T - t) * float(basis.eval_psi0(t - basis.knots[i])),
                t_a,
                t_b,
                points=pts,
                epsabs=1e-14,
                epsrel=1e-13,
            )
            assert b_t[i] == pytest.approx(b_ref, rel=1e-12, abs=1e-14)

        # Exact extended-upper-limit Blagoveshchenskii kernel Phi_i(t) = 0.5 * int_t^{2T-t} psi_i(s) ds
        grid = basis.recording_grid(substeps_per_spline=4)
        _, Phi = build_blagoveshchenskii_kernels(basis, grid, quadrature="trapezoidal")
        # Recover unweighted phi_raw at interior time nodes t_n
        w_T = np.full(grid.n_tr_T, grid.dt_r, dtype=np.float64)
        w_T[0] *= 0.5
        w_T[-1] *= 0.5
        phi_raw = Phi / w_T.reshape(1, -1)
        for i in range(i_start, basis.n_ts):
            for n_idx in (grid.n_tr_T - 1, grid.n_tr_T - 3, grid.n_tr_T - 7, grid.n_tr_T // 2):
                t_val = float(grid.times_T[n_idx])
                hi = min(2.0 * T - t_val, basis.knots[i] + (degree + 1) * dt_s)
                lo = max(t_val, basis.knots[i])
                if hi <= lo:
                    phi_ref = 0.0
                else:
                    phi_ref, _ = scipy.integrate.quad(
                        lambda s, basis=basis, i=i: 0.5 * float(basis.eval_psi0(s - basis.knots[i])),
                        lo,
                        hi,
                        epsabs=1e-14,
                        epsrel=1e-13,
                    )
                assert phi_raw[i, n_idx] == pytest.approx(phi_ref, rel=1e-12, abs=1e-14)


def test_unclamped_stage0_blagoveshchenskii_and_volume_closure(tmp_path) -> None:
    """Verify Stage 0 identities (with f(T) != 0) and elimination of the ~3% D-to-N volume deficit."""
    T = 1.2
    dt_s = 0.05  # 24 intervals
    degree = 3
    substeps = 4
    dt_fem = dt_s / (substeps * 2)  # exact substeps

    basis_clamped = BSplineBasis.from_dt_s(T, dt_s, degree=degree, right_unclamped=0)
    grid = basis_clamped.recording_grid(substeps_per_spline=substeps)

    # Curved P2 unit disk (exact radius 1.0, exact area pi)
    from functools import partial
    from mpi4py import MPI

    n_panels = 16
    geom_basis = GeometricBoundaryBasis(
        curve=CircularArcCurve(center=(0.0, 0.0), radius=1.0, closed=True),
        n_panels=n_panels,
        degree=1,
    )
    mesh_factory = partial(
        create_adapted_disk_2d,
        center=(0.0, 0.0),
        radius=1.0,
        c_func=1.0,
        h_scale=0.18,
        h_min=0.14,
        h_max=0.22,
        comm=MPI.COMM_SELF,
        mesh_order=2,
    )
    factory = WaveSolverWorkerFactory(
        mesh_factory=mesh_factory,
        time_config=TimeStepperConfig.suzuki4(dt=dt_fem, t_end=2.0 * T),
        solver_config=SolverConfig(degree=2),
        c=1.0,
        gamma_tags=1,
        acquisition_mode="discrete_receivers",
        geom_basis=geom_basis,
        receiver_oversampling=4.0,
        pde_form="non_divergence",
        bc_type="dirichlet",
        dirichlet_flux_mode="variational",
    )
    adapter, acq = factory()
    solver = adapter.solver

    with adapter:
        ds_clamped = record_response_tensor(
            basis=basis_clamped,
            grid=grid,
            runner=adapter,
            control_space=acq,
            time_resampling="exact_substeps",
            n_workers=1,
        )

        # Re-interpret the exact same [0, 2T] traces with right_unclamped = degree (no re-recording!)
        ds_unc = ds_clamped.with_right_unclamped(degree)
        basis_unc = ds_unc.basis
        assert basis_unc.right_unclamped == degree
        assert basis_unc.n_ts == basis_clamped.n_ts + degree

        # Round-trip save/load for HDF5 and NPZ
        for ext in (".h5", ".npz"):
            p = tmp_path / f"unc{ext}"
            ds_unc.save(p)
            loaded = TraceDataset.load(p)
            assert loaded.right_unclamped == degree
            assert loaded.n_ts == basis_unc.n_ts
            assert loaded.basis == basis_unc

        # Assemble connecting matrix (dense + FFT) and harmonic functionals for unclamped basis
        conn_unc = assemble_connecting_matrix(ds_unc.D, basis_unc, ds_unc.grid, quadrature="simpson")
        op_unc = ConnectingLinearOperator(ds_unc.D, basis_unc, ds_unc.grid, quadrature="simpson")
        rng = np.random.default_rng(7)
        v_probe = rng.standard_normal(conn_unc.size)
        np.testing.assert_allclose(op_unc @ v_probe, conn_unc.K_tilde @ v_probe, rtol=1e-12, atol=1e-12)

        funcs_unc = build_harmonic_functionals(acq, ds_unc, quadrature="simpson")

        # Stage 0 test with controls that have STRICTLY NONZERO values at t = T!
        # f: smooth bump active right through t = T (f(x, T) == 1.0 everywhere on boundary!)
        f_mat = np.zeros((basis_unc.n_ts, n_panels), dtype=np.float64)
        f_mat[basis_unc.n_ts - 6 :, :] = 1.0
        f_vec = f_mat.reshape(-1)

        # h: spatially varying cos(theta) active through t = T
        theta = np.arctan2(geom_basis.dof_coords[:, 1], geom_basis.dof_coords[:, 0])
        h_mat = np.zeros((basis_unc.n_ts, n_panels), dtype=np.float64)
        h_mat[basis_unc.n_ts - 8 :, :] = (0.5 + np.cos(theta)).reshape(1, -1)
        h_vec = h_mat.reshape(-1)

        u_f = adapter.run_control_to_T(f_vec, basis_unc, grid=ds_unc.grid)
        u_h = adapter.run_control_to_T(h_vec, basis_unc, grid=ds_unc.grid)
        # Confirm boundary values at t=T are genuinely nonzero (u_f|_Gamma = 1.0)
        blk = solver.dirichlet_blocks
        assert blk is not None
        assert float(np.min(u_f[blk.boundary_dofs])) > 0.99

        ip_direct = adapter.mass_inner_product(u_f, u_h)
        ip_blag = float(f_vec @ (conn_unc.K_tilde @ h_vec))
        rel_blag = abs(ip_blag - ip_direct) / abs(ip_direct)
        assert rel_blag < 5e-4, f"Unclamped Stage 0 Blagoveshchenskii mismatch: {rel_blag:.3e}"

        # Harmonic functionals <u^f(T), phi> for phi = 1, x1, x2
        coords_v = solver.V.tabulate_dof_coordinates()
        ones_v = np.ones(coords_v.shape[0], dtype=np.float64)
        x1_v = coords_v[:, 0].astype(np.float64)
        x2_v = coords_v[:, 1].astype(np.float64)

        for name, q_vec, phi_v, u_vec, ctrl_vec in [
            ("1 (f)", funcs_unc.q_one, ones_v, u_f, f_vec),
            ("x1 (h)", funcs_unc.q_x1, x1_v, u_h, h_vec),
            ("x2 (h)", funcs_unc.q_x2, x2_v, u_h, h_vec),
        ]:
            val_dir = adapter.mass_inner_product(u_vec, phi_v)
            val_bnd = float(q_vec @ ctrl_vec)
            scale = max(abs(val_dir), 1.0)
            rel_err = abs(val_bnd - val_dir) / scale
            assert rel_err < 5e-4, f"Unclamped Stage 0 harmonic {name} mismatch: {rel_err:.3e}"

        # Full-disk volume recovery (tau = 1.2 > radius = 1.0, exact volume = pi)
        # Compare clamped vs right-unclamped (r = p-1 under L2 and r = p under H1 Sobolev)
        conn_clamped = assemble_connecting_matrix(
            ds_clamped.D, basis_clamped, ds_clamped.grid, quadrature="simpson"
        )
        G_clamped = build_spacetime_gram(basis_clamped.gram_matrix(), acq.G_x)
        b_clamped = build_volume_rhs_from_dataset(ds_clamped, quadrature="simpson")
        idx_clamped = compute_support_mask(basis_clamped, acq, tau=T)
        res_clamped = solve_control_problem(
            conn_clamped.K_tilde, G_clamped, b_clamped, idx_clamped, alpha=1e-4, solver="direct"
        )

        # r = degree - 1 (no sliver conditioning penalty under L2 Gram)
        ds_unc_m1 = ds_clamped.with_right_unclamped(degree - 1)
        b_unc_m1 = ds_unc_m1.basis
        conn_unc_m1 = assemble_connecting_matrix(
            ds_unc_m1.D, b_unc_m1, ds_unc_m1.grid, quadrature="simpson"
        )
        G_unc_m1 = build_spacetime_gram(b_unc_m1.gram_matrix(), acq.G_x)
        rhs_unc_m1 = build_volume_rhs_from_dataset(ds_unc_m1, quadrature="simpson")
        idx_unc_m1 = compute_support_mask(b_unc_m1, acq, tau=T)
        res_unc_m1 = solve_control_problem(
            conn_unc_m1.K_tilde, G_unc_m1, rhs_unc_m1, idx_unc_m1, alpha=1e-4, solver="direct"
        )

        # r = degree (exact partition of unity at t = T, stabilized by temporal H1 Sobolev Gram)
        G_unc_h1 = build_spacetime_sobolev_gram(
            basis_unc.gram_matrix(), acq.G_x, basis_unc.stiffness_matrix(), beta_t=basis_unc.dt_s**2
        )
        b_unc = build_volume_rhs_from_dataset(ds_unc, quadrature="simpson")
        idx_unc = compute_support_mask(basis_unc, acq, tau=T)
        evals_h1 = scipy.linalg.eigvalsh(conn_unc.K_tilde, G_unc_h1.toarray())
        alpha_h1 = max(1e-3, 2.0 * max(0.0, -float(evals_h1[0])))
        res_unc_h1 = solve_control_problem(
            conn_unc.K_tilde, G_unc_h1, b_unc, idx_unc, alpha=alpha_h1, solver="direct"
        )

        err_clamped = abs(res_clamped.volume_estimate - np.pi) / np.pi
        err_unc_m1 = abs(res_unc_m1.volume_estimate - np.pi) / np.pi
        err_unc_h1 = abs(res_unc_h1.volume_estimate - np.pi) / np.pi
        print(
            f"\n[Unclamped Stage 0] rel_blag={rel_blag:.3e} | "
            f"V_clamped={res_clamped.volume_estimate:.5f} (err={err_clamped:.3%}) | "
            f"V_unc(r={degree-1},L2)={res_unc_m1.volume_estimate:.5f} (err={err_unc_m1:.3%}) | "
            f"V_unc(r={degree},H1)={res_unc_h1.volume_estimate:.5f} (err={err_unc_h1:.3%}) | "
            f"exact={np.pi:.5f}"
        )
        # Clamped D-to-N has a systematic >2% boundary-layer standoff (since u^f(T)|_Gamma = 0);
        # unclamping at t=T allows u^f(T)|_Gamma = 1 and collapses the deficit by >5x!
        assert err_clamped > 0.02, f"Expected clamped deficit > 2%, got {err_clamped:.3%}"
        assert err_unc_m1 < 0.005, f"Expected unclamped (r=p-1) error < 0.5%, got {err_unc_m1:.3%}"
        assert err_unc_h1 < 0.005, f"Expected unclamped (r=p, H1) error < 0.5%, got {err_unc_h1:.3%}"
        assert err_unc_m1 < 0.2 * err_clamped
        assert err_unc_h1 < 0.2 * err_clamped
