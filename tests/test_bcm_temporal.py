"""Unit tests for bcm.temporal: cubic B-splines, Gram matrix, kernels, and quadrature."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.integrate
import scipy.linalg

from bcm.temporal import (
    BSplineBasis,
    build_blagoveshchenskii_kernels,
    eval_cubic_bspline,
    eval_cubic_bspline_antiderivative,
    quadrature_weights,
)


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
