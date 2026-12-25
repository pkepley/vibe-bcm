"""Unit tests for bcm.temporal: cubic B-splines, Gram matrix, kernels, and quadrature."""

from __future__ import annotations

from functools import partial
import warnings

import numpy as np
import pytest
import scipy.integrate
import scipy.linalg

from bcm.connecting import assemble_connecting_matrix
from bcm.control import contract_receiver_functional
from bcm.focusing.operators import (
    apply_cross_connecting_rhs,
    assemble_cross_connecting_matrix,
    assemble_energy_matrix,
)
from bcm.forward import WaveSolverWorkerFactory, record_response_tensor
from bcm.temporal import (
    BSplineBasis,
    TemporalResolutionRecommendation,
    build_blagoveshchenskii_kernels,
    eval_cubic_bspline,
    eval_cubic_bspline_antiderivative,
    quadrature_weights,
    recommend_forward_dt,
    resolve_receiver_quadrature,
    resolve_shifted_quadrature,
)
from wave_solver import SolverConfig, TimeStepperConfig
from wave_solver.meshing import create_adapted_disk_2d


def test_cubic_bspline_compact_support_and_partition_of_unity() -> None:
    """Verify B_3 compact support, scalar/array consistency, partition of unity, and linear reproduction."""
    assert eval_cubic_bspline(-0.1) == 0.0
    assert eval_cubic_bspline(0.0) == 0.0
    assert eval_cubic_bspline(4.0) == 0.0
    assert eval_cubic_bspline(4.5) == 0.0
    assert eval_cubic_bspline(2.0) == pytest.approx(2.0 / 3.0, abs=1e-15)

    # Scalar vs vectorized consistency
    pts = np.linspace(-0.5, 4.5, 101)
    vec_vals = eval_cubic_bspline(pts)
    scal_vals = np.array([eval_cubic_bspline(float(x)) for x in pts])
    np.testing.assert_allclose(vec_vals, scal_vals, atol=1e-15)

    # Interior partition of unity and exact reproduction of b(t) = T - t
    T = 1.2
    basis = BSplineBasis(T=T, n_ts=12)
    t_interior = np.linspace(3.0 * basis.dt_s, T - 3.0 * basis.dt_s, 200)
    B = basis.eval_matrix(t_interior)  # (n_ts, len(t))

    # sum_i psi_i(t) == 1 on [3*dt_s, T - 3*dt_s]
    np.testing.assert_allclose(np.sum(B, axis=0), 1.0, atol=1e-14)

    # sum_i (T - (t_i + 2*dt_s)) * psi_i(t) == T - t on interior
    coeffs_linear = T - (basis.knots + 2.0 * basis.dt_s)
    reproduced = coeffs_linear @ B
    np.testing.assert_allclose(reproduced, T - t_interior, atol=1e-14)


def test_eval_active_matches_eval_matrix() -> None:
    """Verify fast sparse eval_active matches full eval_matrix everywhere on [0, T]."""
    basis = BSplineBasis(T=1.5, n_ts=10)
    for t in np.linspace(-0.1, 1.6, 55):
        idx, vals = basis.eval_active(float(t))
        assert idx.size <= 4
        dense_col = basis.eval_matrix(np.array([t]))[:, 0]
        recon = np.zeros(basis.n_ts, dtype=np.float64)
        recon[idx] = vals
        np.testing.assert_allclose(recon, dense_col, atol=1e-15)


def test_antiderivative_and_gram_matrix_vs_quadrature() -> None:
    """Verify exact analytical I_3, G_t, and volume_rhs against scipy.integrate.quad."""
    for xi in [0.0, 0.3, 1.0, 1.45, 2.0, 2.7, 3.0, 3.6, 4.0, 4.5]:
        hi = max(0.0, xi)
        pts = [p for p in (1.0, 2.0, 3.0, 4.0) if 0.0 < p < hi]
        exact, _ = scipy.integrate.quad(eval_cubic_bspline, 0.0, hi, points=pts, epsabs=1e-13, epsrel=1e-13)
        assert eval_cubic_bspline_antiderivative(xi) == pytest.approx(exact, abs=1e-13)

    basis = BSplineBasis(T=1.0, n_ts=7)
    G_t = basis.gram_matrix().toarray()
    np.testing.assert_allclose(G_t, G_t.T, atol=1e-16)
    eigs = scipy.linalg.eigvalsh(G_t)
    assert float(eigs[0]) > 0.0

    for i in range(basis.n_ts):
        ti = basis.knots[i]
        for j in range(i, basis.n_ts):
            tj = basis.knots[j]
            lo = max(ti, tj)
            hi = min(ti + 4.0 * basis.dt_s, tj + 4.0 * basis.dt_s)
            if hi <= lo:
                ref = 0.0
            else:
                ref, _ = scipy.integrate.quad(
                    lambda t, ti=ti, tj=tj: eval_cubic_bspline((t - ti) / basis.dt_s)
                    * eval_cubic_bspline((t - tj) / basis.dt_s),
                    lo,
                    hi,
                    epsabs=1e-14,
                    epsrel=1e-14,
                )
            assert G_t[i, j] == pytest.approx(ref, abs=1e-13)

    b_t = basis.volume_rhs()
    for i in range(basis.n_ts):
        ti = basis.knots[i]
        ref_b, _ = scipy.integrate.quad(
            lambda t, ti=ti: (basis.T - t) * eval_cubic_bspline((t - ti) / basis.dt_s),
            ti,
            ti + 4.0 * basis.dt_s,
            epsabs=1e-14,
            epsrel=1e-14,
        )
        assert b_t[i] == pytest.approx(ref_b, abs=1e-13)


def test_blagoveshchenskii_kernels_vs_numerical_integration() -> None:
    """Verify exact analytical Psi_{i'}(s) and Phi_i(t) against direct numerical integration."""
    basis = BSplineBasis(T=1.2, n_ts=6)
    grid = basis.recording_grid(substeps_per_spline=4)
    Psi_w, Phi_w = build_blagoveshchenskii_kernels(basis, grid, quadrature="trapezoidal")
    w_2T = quadrature_weights(grid.n_tr, grid.dt_r, rule="trapezoidal")
    w_T = quadrature_weights(grid.n_tr_T, grid.dt_r, rule="trapezoidal")

    Psi = Psi_w / w_2T.reshape(1, -1)
    Phi = Phi_w / w_T.reshape(1, -1)

    for i_p in (0, 2, 5):
        ti = basis.knots[i_p]
        for idx_s in (0, 5, grid.n_tr_T - 3, grid.n_tr_T - 1, grid.n_tr_T + 4, grid.n_tr - 1):
            s = float(grid.times[idx_s])
            upper = min(s, 2.0 * basis.T - s)
            ref, _ = scipy.integrate.quad(
                lambda t, ti=ti: 0.5 * eval_cubic_bspline((t - ti) / basis.dt_s),
                0.0,
                upper,
                epsabs=1e-13,
                epsrel=1e-13,
            )
            assert Psi[i_p, idx_s] == pytest.approx(ref, abs=1e-12)

        for idx_t in (0, 4, grid.n_tr_T // 2, grid.n_tr_T - 1):
            t_val = float(grid.times_T[idx_t])
            ref_phi, _ = scipy.integrate.quad(
                lambda s_var, ti=ti: 0.5 * eval_cubic_bspline((s_var - ti) / basis.dt_s),
                t_val,
                basis.T,
                epsabs=1e-13,
                epsrel=1e-13,
            )
            assert Phi[i_p, idx_t] == pytest.approx(ref_phi, abs=1e-12)


def test_quadrature_order_simpson_vs_trapezoidal() -> None:
    """Verify composite Simpson achieves O(dt^4) vs trapezoidal O(dt^2)."""
    def f(t):
        return np.sin(2.5 * t) * np.exp(-0.3 * t)
    exact, _ = scipy.integrate.quad(f, 0.0, 2.0, epsabs=1e-13, epsrel=1e-13)

    errs_trap = []
    errs_simp = []
    for n_sub in (20, 40, 80):
        dt = 2.0 / n_sub
        ts = np.linspace(0.0, 2.0, n_sub + 1)
        vals = f(ts)
        errs_trap.append(abs(float(np.dot(quadrature_weights(n_sub + 1, dt, "trapezoidal"), vals)) - exact))
        errs_simp.append(abs(float(np.dot(quadrature_weights(n_sub + 1, dt, "simpson"), vals)) - exact))

    rate_trap = np.log2(errs_trap[-2] / errs_trap[-1])
    rate_simp = np.log2(errs_simp[-2] / errs_simp[-1])
    assert rate_trap == pytest.approx(2.0, abs=0.05)
    assert rate_simp == pytest.approx(4.0, abs=0.05)


def test_from_dt_s_validation() -> None:
    """Verify BSplineBasis.from_dt_s accepts exact divisors and rejects invalid spacings."""
    b = BSplineBasis.from_dt_s(T=1.0, dt_s=0.1)
    assert b.n_ts == 7
    assert b.dt_s == pytest.approx(0.1)

    with pytest.raises(ValueError, match="integer multiple"):
        BSplineBasis.from_dt_s(T=1.0, dt_s=0.13)
    with pytest.raises(ValueError, match=">= 4"):
        BSplineBasis.from_dt_s(T=1.0, dt_s=0.5)


def test_simpson_odd_substeps_raises() -> None:
    """Reject odd substeps_per_spline under Simpson across all shifted B-spline builders."""
    basis = BSplineBasis(T=1.2, n_ts=9, degree=3)  # n_intervals = 12 (even!)
    grid = basis.recording_grid(substeps_per_spline=5)  # odd r, even total n_sub = 60
    assert (grid.n_tr_T - 1) % 2 == 0
    assert grid.substeps_per_spline == 5

    # Direct 1D quadrature_weights stays backward-compatible when total n_sub is even
    w_1d = quadrature_weights(grid.n_tr_T, grid.dt_r, rule="simpson")
    assert w_1d.shape == (grid.n_tr_T,)

    # Shifted kernel/matrix builders MUST reject odd substeps_per_spline under Simpson
    with pytest.raises(ValueError, match="even substeps_per_spline"):
        build_blagoveshchenskii_kernels(basis, grid, quadrature="simpson")

    D_dummy = np.zeros((2, 2, grid.n_tr), dtype=np.float64)
    with pytest.raises(ValueError, match="even substeps_per_spline"):
        assemble_connecting_matrix(D_dummy, basis, grid, quadrature="simpson")
    with pytest.raises(ValueError, match="even substeps_per_spline"):
        assemble_energy_matrix(D_dummy, basis, grid, quadrature="simpson")
    with pytest.raises(ValueError, match="even substeps_per_spline"):
        assemble_cross_connecting_matrix(D_dummy, basis, grid, quadrature="simpson")
    with pytest.raises(ValueError, match="even substeps_per_spline"):
        apply_cross_connecting_rhs(
            D_dummy, np.zeros(basis.n_ts * 2), basis, grid, quadrature="simpson"
        )

    S_dummy = np.zeros((2, grid.n_tr), dtype=np.float64)
    with pytest.raises(ValueError, match="even substeps_per_spline"):
        contract_receiver_functional(
            S_dummy, grid.times, basis.knots, basis.T, quadrature="simpson"
        )


def test_auto_quadrature_clamp_aware() -> None:
    """Verify clamp-aware quadrature='auto' on K_tilde/E_tilde and O(dt^4) Simpson on receiver functionals."""
    # 1. Clamped basis -> auto selects trapezoidal (even for odd substeps_per_spline!)
    b_clamped = BSplineBasis(T=1.2, n_ts=9, degree=3, right_unclamped=0)
    g_even = b_clamped.recording_grid(substeps_per_spline=6)
    g_odd = b_clamped.recording_grid(substeps_per_spline=5)

    assert resolve_shifted_quadrature(b_clamped, g_even, "auto") == "trapezoidal"
    assert resolve_shifted_quadrature(b_clamped, g_odd, "auto") == "trapezoidal"

    D_zero = np.zeros((2, 2, g_even.n_tr), dtype=np.float64)
    conn_c = assemble_connecting_matrix(D_zero, b_clamped, g_even, quadrature="auto")
    assert conn_c.quadrature == "trapezoidal"

    # 2. Right-unclamped basis -> auto selects simpson on even r, raises on odd r
    b_unc = BSplineBasis(T=1.2, n_ts=12, degree=3, right_unclamped=3)
    g_unc_even = b_unc.recording_grid(substeps_per_spline=6)
    g_unc_odd = b_unc.recording_grid(substeps_per_spline=5)

    assert resolve_shifted_quadrature(b_unc, g_unc_even, "auto") == "simpson"
    conn_u = assemble_connecting_matrix(D_zero, b_unc, g_unc_even, quadrature="auto")
    assert conn_u.quadrature == "simpson"

    with pytest.raises(ValueError, match="even substeps_per_spline"):
        build_blagoveshchenskii_kernels(b_unc, g_unc_odd, quadrature="auto")

    # Explicit trapezoidal with right_unclamped > 0 emits UserWarning
    with pytest.warns(UserWarning, match="O\\(dt_r\\^2\\)"):
        build_blagoveshchenskii_kernels(b_unc, g_unc_even, quadrature="trapezoidal")

    # 3. Receiver functional int_0^T (T - t) S(t - t_i) dt has nonzero slope at t=T even when clamped:
    #    quadrature='auto' picks 'simpson' on even r (>50x more accurate than trapezoidal).
    assert resolve_receiver_quadrature(6, g_even.n_tr_T, "auto", right_unclamped=0) == "simpson"
    assert resolve_receiver_quadrature(6, g_unc_even.n_tr_T, "auto", right_unclamped=3) == "simpson"
    with pytest.warns(UserWarning, match="trapezoidal"):
        assert (
            resolve_receiver_quadrature(5, g_odd.n_tr_T, "auto", right_unclamped=0)
            == "trapezoidal"
        )
    with pytest.raises(ValueError, match="even substeps_per_spline"):
        resolve_receiver_quadrature(5, g_unc_odd.n_tr_T, "auto", right_unclamped=3)

    # Quantitative check on smooth causal trace: auto (simpson) beats explicit trapezoidal by >50x
    def _s_fn(tau: np.ndarray) -> np.ndarray:
        t_pos = np.maximum(0.0, tau)
        return np.sin(3.5 * t_pos + 0.3) * (t_pos**4) / (0.01 + t_pos**4)

    S_arr = _s_fn(g_even.times)[None, :]
    r_auto = contract_receiver_functional(
        S_arr, g_even.times, b_clamped.knots, b_clamped.T, quadrature="auto"
    )
    r_trap = contract_receiver_functional(
        S_arr, g_even.times, b_clamped.knots, b_clamped.T, quadrature="trapezoidal"
    )
    ti = float(b_clamped.knots[2])
    r_exact, _ = scipy.integrate.quad(
        lambda t: (b_clamped.T - t) * float(_s_fn(np.array([t - ti]))[0]),
        ti,
        b_clamped.T,
        epsabs=1e-13,
        epsrel=1e-13,
    )
    err_auto = abs(float(r_auto[2, 0]) - r_exact)
    err_trap = abs(float(r_trap[2, 0]) - r_exact)
    assert err_auto < 1e-8
    assert err_trap > 50.0 * err_auto


def test_recommend_forward_dt_ordering() -> None:
    """Verify recommend_forward_dt solve-count ordering, D-to-N degree savings, Nitsche, and CFL clamp."""
    T = 1.0
    dt_s = 1.0 / 40.0  # N_int = 40
    b_p3 = BSplineBasis.from_dt_s(T, dt_s, degree=3, right_unclamped=0)
    b_p5 = BSplineBasis.from_dt_s(T, dt_s, degree=5, right_unclamped=0)
    b_p5_unc = BSplineBasis.from_dt_s(T, dt_s, degree=5, right_unclamped=5)

    stages = {"newmark": 1, "yoshida4": 3, "rk4": 4, "suzuki4": 5, "yoshida6": 7}

    # 1. N-to-D ordering at phase_tol_rad=0.01, N_int=40: suzuki4 beats newmark(0.25) and yoshida4
    r_nm25 = recommend_forward_dt(b_p3, bc_type="neumann", method="newmark", beta=0.25)
    r_nm50 = recommend_forward_dt(b_p3, bc_type="neumann", method="newmark", beta=0.5)
    r_y4 = recommend_forward_dt(b_p3, bc_type="neumann", method="yoshida4")
    r_s4 = recommend_forward_dt(b_p3, bc_type="neumann", method="suzuki4")
    assert isinstance(r_s4, TemporalResolutionRecommendation)
    assert r_s4.substeps_per_spline_rec == 10
    assert r_s4.quadrature == "trapezoidal"
    assert r_s4.estimated_phase_error_rad <= 0.01 + 1e-12
    assert r_s4.substeps_per_knot * stages["suzuki4"] < r_y4.substeps_per_knot * stages["yoshida4"]
    assert r_s4.substeps_per_knot * stages["suzuki4"] < r_nm25.substeps_per_knot * stages["newmark"]
    assert r_nm25.substeps_per_knot < r_nm50.substeps_per_knot

    # 2. Consistent-mass D-to-N lifting: degree=5 needs far fewer steps than degree=3 (~5x fewer)
    d2n_p3 = recommend_forward_dt(b_p3, bc_type="dirichlet", method="suzuki4", mass_lumping=False)
    d2n_p5 = recommend_forward_dt(b_p5, bc_type="dirichlet", method="suzuki4", mass_lumping=False)
    d2n_p5_nm = recommend_forward_dt(
        b_p5, bc_type="dirichlet", method="newmark", beta=0.25, mass_lumping=False
    )
    d2n_p5_y4 = recommend_forward_dt(
        b_p5, bc_type="dirichlet", method="yoshida4", mass_lumping=False
    )
    assert d2n_p5.substeps_per_knot < 0.3 * d2n_p3.substeps_per_knot
    assert (
        d2n_p5.substeps_per_knot * stages["suzuki4"]
        < d2n_p5_y4.substeps_per_knot * stages["yoshida4"]
    )
    assert (
        d2n_p5.substeps_per_knot * stages["suzuki4"]
        < d2n_p5_nm.substeps_per_knot * stages["newmark"]
    )
    assert any("degree=3" in note for note in d2n_p3.notes)

    # 3. Right-unclamped recommends simpson
    d2n_unc = recommend_forward_dt(b_p5_unc, bc_type="dirichlet", method="suzuki4")
    assert d2n_unc.quadrature == "simpson"

    # 4. Nitsche uses smooth B_p cutoffs (same as Neumann) and rejects explicit methods
    d2n_nit = recommend_forward_dt(
        b_p3, bc_type="dirichlet", method="suzuki4", dirichlet_method="nitsche"
    )
    assert d2n_nit.f_cut_norm == pytest.approx(r_s4.f_cut_norm)
    assert d2n_nit.substeps_per_knot == r_s4.substeps_per_knot
    with pytest.raises(ValueError, match="incompatible with explicit"):
        recommend_forward_dt(b_p3, bc_type="dirichlet", method="rk4", dirichlet_method="nitsche")

    # 5. Explicit CFL clamp
    r_rk4 = recommend_forward_dt(b_p3, bc_type="neumann", method="rk4", dt_crit=1e-4, cfl_safety=0.85)
    assert r_rk4.dt_fem == pytest.approx(8.5e-5)
    assert any("CFL" in note for note in r_rk4.notes)


def test_dton_guardrail_warnings() -> None:
    """Verify non-fatal UserWarnings for under-resolved consistent-mass lifting D-to-N configs."""
    T = 0.4
    mesh_fn = partial(
        create_adapted_disk_2d,
        radius=1.0,
        c_func=1.0,
        h_scale=0.55,
        h_min=0.30,
        h_max=0.65,
        mesh_order=2,
    )
    sc_lift = SolverConfig(degree=2, mass_lumping=False, dirichlet_method="lifting")
    sc_nit = SolverConfig(degree=2, mass_lumping=False, dirichlet_method="nitsche")

    # 1. Consistent-mass lifting with degree=3 + coarse CN (dt_s / dt = 10 < 20) -> warns on BOTH
    b3 = BSplineBasis(T=T, n_ts=5, degree=3)  # dt_s = 0.05
    g3 = b3.recording_grid(substeps_per_spline=10)
    fac_p3_cn = WaveSolverWorkerFactory(
        mesh_factory=mesh_fn,
        time_config=TimeStepperConfig.average_acceleration(dt=g3.dt_r, t_end=2.0 * T),
        solver_config=sc_lift,
        gamma_tags=1,
        acquisition_mode="exact_galerkin",
        bc_type="dirichlet",
    )
    with warnings.catch_warnings(record=True) as rec_w:
        warnings.simplefilter("always")
        record_response_tensor(b3, g3, worker_factory=fac_p3_cn, n_workers=1)
    msgs = [str(w.message) for w in rec_w if issubclass(w.category, UserWarning)]
    assert any("degree=3" in m and "optical-branch" in m for m in msgs)
    assert any("2nd-order Newmark" in m for m in msgs)

    # 2. Non-commensurate degree=3 consistent-mass lifting -> emits non-commensurate warning
    dt_nc = b3.dt_s / 13.7
    fac_p3_nc = WaveSolverWorkerFactory(
        mesh_factory=mesh_fn,
        time_config=TimeStepperConfig.suzuki4(dt=dt_nc, t_end=2.0 * T + 2.0 * dt_nc),
        solver_config=sc_lift,
        gamma_tags=1,
        acquisition_mode="exact_galerkin",
        bc_type="dirichlet",
    )
    with warnings.catch_warnings(record=True) as rec_nc:
        warnings.simplefilter("always")
        record_response_tensor(b3, g3, worker_factory=fac_p3_nc, n_workers=1)
    msgs_nc = [str(w.message) for w in rec_nc if issubclass(w.category, UserWarning)]
    assert any("Non-commensurate" in m and "degree=3" in m for m in msgs_nc)

    # 3. Clean recommended config (degree=5, suzuki4, s=10) -> ZERO temporal guardrail warnings
    b5 = BSplineBasis(T=T, n_ts=3, degree=5)  # n_intervals = 8, dt_s = 0.05
    g5 = b5.recording_grid(substeps_per_spline=10)
    fac_p5_ok = WaveSolverWorkerFactory(
        mesh_factory=mesh_fn,
        time_config=TimeStepperConfig.suzuki4(dt=g5.dt_r, t_end=2.0 * T),
        solver_config=sc_lift,
        gamma_tags=1,
        acquisition_mode="exact_galerkin",
        bc_type="dirichlet",
    )
    with warnings.catch_warnings(record=True) as rec_ok:
        warnings.simplefilter("always")
        record_response_tensor(b5, g5, worker_factory=fac_p5_ok, n_workers=1)
    msgs_ok = [str(w.message) for w in rec_ok if issubclass(w.category, UserWarning)]
    assert not msgs_ok, f"Unexpected warnings for recommended degree=5 suzuki4 config: {msgs_ok}"

    # 4. Nitsche with degree=3 + CN -> ZERO psi_0'' warnings
    fac_nit_cn = WaveSolverWorkerFactory(
        mesh_factory=mesh_fn,
        time_config=TimeStepperConfig.average_acceleration(dt=g3.dt_r, t_end=2.0 * T),
        solver_config=sc_nit,
        gamma_tags=1,
        acquisition_mode="exact_galerkin",
        bc_type="dirichlet",
    )
    with warnings.catch_warnings(record=True) as rec_nit:
        warnings.simplefilter("always")
        record_response_tensor(b3, g3, worker_factory=fac_nit_cn, n_workers=1)
    msgs_nit = [str(w.message) for w in rec_nit if issubclass(w.category, UserWarning)]
    assert not msgs_nit, f"Unexpected psi_0'' warnings under Nitsche CN: {msgs_nit}"
