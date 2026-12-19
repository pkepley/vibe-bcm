"""Tests for Phase 1: trace noise injection, generalized spectrum, and operator-noise regularization."""

from __future__ import annotations

import math
import warnings

from mpi4py import MPI
import numpy as np
import pytest
import scipy.linalg
import scipy.sparse as sp

from bcm.connecting import ConnectingLinearOperator, assemble_connecting_matrix
from bcm.control import (
    BCVolumeEstimator,
    build_spacetime_gram,
    build_volume_rhs,
    compute_support_mask,
    select_regularization_parameter,
    solve_control_problem,
)
from bcm.forward import WaveSolverForwardAdapter, record_response_tensor
from bcm.noise import (
    compute_generalized_operator_norm,
    estimate_operator_noise_norm,
    estimate_trace_noise_from_reciprocity,
    inject_trace_noise,
)
from bcm.spatial import BoundaryControlSpace
from bcm.temporal import CubicBSplineBasis
from bcm.validation import (
    check_discrete_reciprocity,
    check_generalized_spectrum,
)
from wave_solver.config import SolverConfig, TimeStepperConfig
from wave_solver.meshing import create_adapted_disk_2d
from wave_solver.solver import WaveSolver
from wave_solver.sources import WaveProblem


def test_inject_trace_noise_zero_and_nonsymmetric() -> None:
    """Zero noise returns exact copy; nonzero noise is non-symmetrized and preserves t=0."""
    rng = np.random.default_rng(7)
    raw = rng.standard_normal((12, 12, 41))
    D_sym = 0.5 * (raw + np.swapaxes(raw, 0, 1))
    D_sym[:, :, 0] = 0.0

    # Noise-free option
    res0 = inject_trace_noise(D_sym, 0.0, seed=42)
    np.testing.assert_array_equal(res0.D_noisy, D_sym)
    np.testing.assert_array_equal(res0.delta_D, np.zeros_like(D_sym))
    assert res0.sigma_abs == 0.0
    assert estimate_trace_noise_from_reciprocity(res0.D_noisy) == 0.0

    # Independent Gaussian noise breaks reciprocity & enables unbiased sigma recovery
    res = inject_trace_noise(D_sym, 1e-2, seed=42, mode="rms")
    np.testing.assert_array_equal(res.D_noisy[:, :, 0], 0.0)
    recip = check_discrete_reciprocity(res.D_noisy)
    assert recip.max_rel_error > 1e-3
    sigma_est = estimate_trace_noise_from_reciprocity(res.D_noisy)
    assert abs(sigma_est - res.sigma_abs) / res.sigma_abs < 0.08

    # Temporally correlated noise preserves marginal RMS and non-symmetry
    res_corr = inject_trace_noise(D_sym, 2e-2, seed=9, corr_time=0.05, dt_r=0.01)
    assert res_corr.corr_time == pytest.approx(0.05)
    np.testing.assert_array_equal(res_corr.D_noisy[:, :, 0], 0.0)
    sigma_corr_est = estimate_trace_noise_from_reciprocity(res_corr.D_noisy)
    assert abs(sigma_corr_est - res_corr.sigma_abs) / res_corr.sigma_abs < 0.15


def test_generalized_spectrum_dense_and_lanczos_scale_invariance() -> None:
    """Generalized eigenvalues of (K, G) match exact eigh and are invariant to Gram scaling."""
    rng = np.random.default_rng(101)
    n = 80
    G = sp.diags([0.15, 1.0, 0.15], offsets=[-1, 0, 1], shape=(n, n), format="csc", dtype=np.float64)
    # Scale G down by 1e-4 to mimic Tier 3 (dt_s * h_x) scaling
    G_scaled = (1e-4 * G).tocsc()
    L = np.linalg.cholesky(G_scaled.toarray())

    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    eigs_true = np.concatenate([[-2e-3, -5e-4], np.geomspace(1e-5, 3.5, n - 2)])
    K = L @ ((Q * eigs_true) @ Q.T) @ L.T
    K = 0.5 * (K + K.T)

    # Exact dense check
    rep_dense = check_generalized_spectrum(K, G_scaled, k_eigs=4, dense_eig_threshold=200)
    assert rep_dense.exact_dense
    assert rep_dense.lambda_min == pytest.approx(-2e-3, rel=1e-10)
    assert rep_dense.lambda_max == pytest.approx(3.5, rel=1e-10)
    assert rep_dense.spd_alpha_floor == pytest.approx(2e-3, rel=1e-10)

    # Lanczos check (forced via dense_eig_threshold=10)
    rep_lanczos = check_generalized_spectrum(K, G_scaled, k_eigs=4, dense_eig_threshold=10, n_lanczos=60)
    assert not rep_lanczos.exact_dense
    assert rep_lanczos.lambda_min == pytest.approx(-2e-3, rel=1e-3)
    assert rep_lanczos.lambda_max == pytest.approx(3.5, rel=1e-4)

    # Raw Euclidean lambda_min would be ~ -2e-7 (off by 1e4!), proving why generalized pencil matters
    raw_min = float(scipy.linalg.eigvalsh(K)[0])
    assert abs(raw_min) < 1e-6
    assert rep_dense.spd_alpha_floor > 1e3 * abs(raw_min)

    # Generalized operator norm matches max(|lmin|, |lmax|)
    op_norm = compute_generalized_operator_norm(K, G_scaled, dense_threshold=10, n_iter=50)
    assert op_norm == pytest.approx(3.5, rel=1e-4)


def test_operator_floor_generalized_discrepancy_and_warnings() -> None:
    """Verify operator_floor, generalized_discrepancy (delta_b=0 & >0), floored L-curve, and warnings."""
    rng = np.random.default_rng(2026)
    n = 64
    G = (1e-3 * sp.diags([0.2, 1.0, 0.2], offsets=[-1, 0, 1], shape=(n, n), format="csc")).tocsc()
    L = np.linalg.cholesky(G.toarray())
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))

    lams = np.geomspace(1.0, 1e-9, n)
    K_clean = L @ ((Q * lams) @ Q.T) @ L.T
    # Symmetric operator perturbation with exact G-operator norm delta_op = 2e-3
    E_raw = rng.standard_normal((n, n))
    E_sym = 0.5 * (E_raw + E_raw.T)
    E_sym /= float(np.max(np.abs(scipy.linalg.eigvalsh(E_sym))))
    delta_op = 2e-3
    dK = L @ (delta_op * E_sym) @ L.T
    K_noisy = 0.5 * ((K_clean + dK) + (K_clean + dK).T)

    f_true_hat = Q @ np.exp(-0.2 * np.arange(n))
    b = L @ (lams * (Q.T @ f_true_hat) @ Q.T if False else (Q * lams) @ (Q.T @ f_true_hat))
    active = np.arange(n, dtype=np.int64)

    # 1. operator_floor returns tau * delta_op directly
    sel_of = select_regularization_parameter(
        K_noisy,
        G,
        b,
        active,
        method="operator_floor",
        operator_noise_norm=delta_op,
        morozov_tau=1.2,
        alpha_range=(1e-8, 1.0),
        solver="direct",
    )
    assert sel_of.alpha == pytest.approx(1.2 * delta_op, rel=1e-12)
    assert sel_of.control_result.converged

    # 2. generalized_discrepancy with rhs_noise_norm=0 collapses identically to tau * delta_op
    sel_gd0 = select_regularization_parameter(
        K_noisy,
        G,
        b,
        active,
        method="generalized_discrepancy",
        operator_noise_norm=delta_op,
        rhs_noise_norm=0.0,
        morozov_tau=1.2,
        alpha_range=(1e-8, 1.0),
        solver="direct",
    )
    assert sel_gd0.alpha == pytest.approx(1.2 * delta_op, rel=1e-12)

    # 3. Noise-free option (delta_op=0, delta_b=0) runs cleanly without error
    sel_free = select_regularization_parameter(
        K_clean,
        G,
        b,
        active,
        method="generalized_discrepancy",
        operator_noise_norm=0.0,
        rhs_noise_norm=0.0,
        alpha_range=(1e-6, 1.0),
        solver="direct",
    )
    assert sel_free.alpha == pytest.approx(1e-6, rel=1e-12)
    assert sel_free.control_result.converged

    # 4. generalized_discrepancy with delta_b > 0 solves (alpha - tau*delta_op) * eta(alpha) = tau * delta_b
    delta_b = 5e-3
    sel_gdb = select_regularization_parameter(
        K_noisy,
        G,
        b,
        active,
        method="generalized_discrepancy",
        operator_noise_norm=delta_op,
        rhs_noise_norm=delta_b,
        morozov_tau=1.1,
        alpha_range=(1e-8, 1.0),
        solver="direct",
    )
    assert sel_gdb.alpha > 1.1 * delta_op
    eta = math.sqrt(float(sel_gdb.control_result.f_active @ (G @ sel_gdb.control_result.f_active)))
    lhs = (sel_gdb.alpha - 1.1 * delta_op) * eta
    assert abs(lhs - 1.1 * delta_b) / (1.1 * delta_b) < 2e-3

    # 5. Floored L-curve and quasi-optimality respect alpha_floor
    sel_lc = select_regularization_parameter(
        K_noisy,
        G,
        b,
        active,
        method="l_curve",
        operator_noise_norm=delta_op,
        morozov_tau=1.1,
        alpha_range=(1e-8, 1.0),
        solver="direct",
    )
    assert sel_lc.alpha >= 1.1 * delta_op * (1.0 - 1e-12)

    # 6. Warning when manual alpha falls below alpha_floor
    with pytest.warns(RuntimeWarning, match="below generalized noise/SPD floor"):
        solve_control_problem(K_clean, G, b, active, alpha=1e-4, alpha_floor=1e-3, solver="direct")


def test_bc_noise_sweep_and_antisymmetric_delta_op_and_nested_masks() -> None:
    """End-to-end Phase 1 check on a small curved disk: antisymmetric delta_op, monotonic alpha, nested SPD."""
    T = 0.8
    basis = CubicBSplineBasis(T=T, n_ts=9)
    grid = basis.recording_grid(substeps_per_spline=6)

    bundle = create_adapted_disk_2d(h_scale=0.30, mesh_order=2, comm=MPI.COMM_SELF)
    time_cfg = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T, n_steps=grid.n_tr - 1)
    solver_cfg = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)
    with WaveSolver(WaveProblem(mesh=bundle.mesh, c=1.0), time_cfg, solver_cfg) as solver:
        solver.assemble()
        cs = BoundaryControlSpace.from_domain(
            bundle.mesh, solver.V, facet_tags=bundle.facet_tags, gamma_tags=1, control_degree=1
        )
        adapter = WaveSolverForwardAdapter(solver)
        ds = record_response_tensor(basis, grid, runner=adapter, control_space=cs)

    G = build_spacetime_gram(basis.gram_matrix(), cs.G_x)
    b = build_volume_rhs(basis, cs.b_x)
    active_full = np.arange(basis.n_ts * cs.n_xs, dtype=np.int64)
    active_slab = compute_support_mask(basis, cs, tau=0.5)
    exact_vol_slab = math.pi * 0.5 * (2.0 - 0.5)

    # Sweep noise levels (including noise-free 0.0)
    noise_levels = [0.0, 1e-3, 1e-2, 5e-2]
    alphas_of: list[float] = []
    asym_vals: list[float] = []

    for lvl in noise_levels:
        noisy = inject_trace_noise(ds.D, lvl, seed=17, mode="rms")
        conn = assemble_connecting_matrix(noisy.D_noisy, basis, grid, quadrature="simpson")
        K_op = ConnectingLinearOperator(noisy.D_noisy, basis, grid, quadrature="simpson")
        asym_est = K_op.estimate_asymmetry_rel(n_probes=12, seed=3)
        asym_vals.append(conn.asymmetry_rel)
        if lvl > 0.0:
            assert asym_est > 0.0
            assert abs(asym_est - conn.asymmetry_rel) / max(conn.asymmetry_rel, 1e-12) < 0.45

        spec_full = check_generalized_spectrum(conn.K_tilde, G, active_full)
        est_anti = estimate_operator_noise_norm(
            basis, grid, G, active_full, method="from_antisymmetric", D=noisy.D_noisy, n_draws=3, seed=5
        )
        est_exact = estimate_operator_noise_norm(
            basis, grid, G, active_full, method="from_delta", delta_D=noisy.delta_D, seed=5
        )
        if lvl == 0.0:
            assert est_exact.delta_op == 0.0
            assert est_anti.delta_op < 1e-10
        else:
            # Ground-truth-free antisymmetric estimate tracks exact delta_op accurately
            ratio = est_anti.delta_op / est_exact.delta_op
            assert 0.5 <= ratio <= 2.0, f"At lvl={lvl}: anti={est_anti.delta_op:.3e}, exact={est_exact.delta_op:.3e}"
            # SPD floor from full mask protects nested submask via Cauchy interlacing
            spec_slab = check_generalized_spectrum(conn.K_tilde, G, active_slab)
            assert spec_full.lambda_min <= spec_slab.lambda_min + 1e-12

        sel = select_regularization_parameter(
            conn.K_tilde,
            G,
            b,
            active_slab,
            method="operator_floor",
            operator_noise_norm=est_anti.delta_op,
            alpha_floor=max(1e-6, 1.1 * spec_full.spd_alpha_floor),
            morozov_tau=1.2,
            alpha_range=(1e-6, 10.0),
            solver="direct",
        )
        alphas_of.append(sel.alpha)
        assert sel.control_result.converged
        assert sel.control_result.volume_estimate > 0.0
        # Even at 5% noise, volume stays well-behaved (no blow-up)
        assert abs(sel.control_result.volume_estimate - exact_vol_slab) / exact_vol_slab < 0.35

        # Nested larger mask solves cleanly with the full-mask-floored alpha via BCVolumeEstimator
        est = BCVolumeEstimator(
            conn.K_tilde, G, b, basis, cs, solver="direct", alpha_floor=spec_full.spd_alpha_floor
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            v_full = est.compute_domain_volume(T, sel.alpha)
            assert v_full > 0.0

    # Asymmetry and selected alpha increase strictly with noise level
    assert asym_vals[0] < asym_vals[1] < asym_vals[2] < asym_vals[3]
    assert alphas_of[0] <= alphas_of[1] < alphas_of[2] < alphas_of[3]
