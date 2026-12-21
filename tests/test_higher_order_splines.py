"""Tests for higher-order cardinal temporal B-splines (p = 3, 4, 5) and D-to-N optical-branch suppression."""

from __future__ import annotations

from functools import partial
from pathlib import Path

from mpi4py import MPI
import numpy as np
import pytest
import scipy.integrate
import scipy.linalg

from bcm import (
    BSplineBasis,
    CircularArcCurve,
    CubicBSplineBasis,
    GeometricBoundaryBasis,
    TraceDataset,
    WaveSolverWorkerFactory,
    assemble_connecting_matrix,
    bspline_d1,
    bspline_d2,
    build_blagoveshchenskii_kernels,
    build_harmonic_functionals,
    cardinal_bspline_gram_diags,
    cardinal_bspline_stiffness_diags,
    check_blagoveshchenskii_identity,
    check_discrete_reciprocity,
    check_harmonic_functional_identity,
    eval_cardinal_bspline,
    eval_cardinal_bspline_antiderivative,
    eval_cardinal_bspline_d1,
    eval_cardinal_bspline_d2,
    record_response_tensor,
)
from wave_solver import SolverConfig, TimeStepperConfig
from wave_solver.meshing import create_adapted_disk_2d


@pytest.mark.parametrize("degree", [3, 4, 5])
def test_cardinal_bspline_properties_and_derivatives(degree: int) -> None:
    """Verify support, symmetry, partition of unity, exact d1/d2, and antiderivative for p=3,4,5."""
    sup = float(degree + 1)
    assert eval_cardinal_bspline(-0.1, degree=degree) == 0.0
    assert eval_cardinal_bspline(0.0, degree=degree) == 0.0
    assert eval_cardinal_bspline(sup, degree=degree) == 0.0
    assert eval_cardinal_bspline(sup + 0.2, degree=degree) == 0.0

    # Scalar vs vectorized consistency + symmetry B_p(p+1-xi) == B_p(xi)
    pts = np.linspace(-0.3, sup + 0.3, 137)
    vec = np.asarray(eval_cardinal_bspline(pts, degree=degree), dtype=np.float64)
    scal = np.array([eval_cardinal_bspline(float(x), degree=degree) for x in pts])
    np.testing.assert_allclose(vec, scal, atol=1e-15)

    inner = np.linspace(0.05, sup - 0.05, 51)
    np.testing.assert_allclose(
        eval_cardinal_bspline(inner, degree=degree),
        eval_cardinal_bspline(sup - inner, degree=degree),
        atol=1e-14,
    )

    # Interior partition of unity and exact linear reproduction
    T = 1.2
    basis = BSplineBasis(T=T, n_ts=12, degree=degree)
    assert CubicBSplineBasis is BSplineBasis
    assert basis.dt_s == pytest.approx(T / (12 + degree), rel=1e-15)
    assert basis.support_end_psi0 == pytest.approx((degree + 1) * basis.dt_s, rel=1e-15)
    assert basis.pulse_center == pytest.approx(0.5 * (degree + 1) * basis.dt_s, rel=1e-15)

    t_int = np.linspace(float(degree) * basis.dt_s, T - float(degree) * basis.dt_s, 180)
    B = basis.eval_matrix(t_int)
    np.testing.assert_allclose(np.sum(B, axis=0), 1.0, atol=1e-14)

    coeffs_lin = T - (basis.knots + basis.pulse_center)
    np.testing.assert_allclose(coeffs_lin @ B, T - t_int, atol=1e-14)

    # Finite-difference checks on d1 and d2 (including smooth d2 at knots for p >= 4)
    eps = 1e-6
    check_pts = [0.23, 1.37, 2.5, sup - 0.41]
    if degree >= 4:
        check_pts.extend([1.0, 2.0])  # knots: d2 is C^1 for p=4 and C^2 for p=5
    for xi in check_pts:
        d1_ex = float(eval_cardinal_bspline_d1(xi, degree=degree))
        d1_fd = (
            float(eval_cardinal_bspline(xi + eps, degree=degree))
            - float(eval_cardinal_bspline(xi - eps, degree=degree))
        ) / (2.0 * eps)
        assert d1_ex == pytest.approx(d1_fd, abs=1e-8)

        d2_ex = float(eval_cardinal_bspline_d2(xi, degree=degree))
        d2_fd = (
            float(eval_cardinal_bspline_d1(xi + eps, degree=degree))
            - float(eval_cardinal_bspline_d1(xi - eps, degree=degree))
        ) / (2.0 * eps)
        assert d2_ex == pytest.approx(d2_fd, abs=1e-8)

    # Scaled wrappers and eval_active / eval_active_d2 consistency
    ts = np.linspace(0.01, basis.support_end_psi0 - 0.01, 25)
    np.testing.assert_allclose(bspline_d1(ts, basis.dt_s, degree=degree), basis.eval_psi0_d1(ts), atol=1e-15)
    np.testing.assert_allclose(bspline_d2(ts, basis.dt_s, degree=degree), basis.eval_psi0_d2(ts), atol=1e-15)

    for t in np.linspace(-0.05, T + 0.05, 61):
        idx, vals = basis.eval_active(float(t))
        assert idx.size <= degree + 1
        dense_col = basis.eval_matrix(np.array([t]))[:, 0]
        recon = np.zeros(basis.n_ts, dtype=np.float64)
        recon[idx] = vals
        np.testing.assert_allclose(recon, dense_col, atol=1e-14)

        idx2, vals2 = basis.eval_active_d2(float(t))
        assert idx2.size <= degree + 1
        dense_d2 = np.array(
            [basis.eval_psi0_d2(float(t) - float(tk)) for tk in basis.knots], dtype=np.float64
        )
        recon2 = np.zeros(basis.n_ts, dtype=np.float64)
        recon2[idx2] = vals2
        np.testing.assert_allclose(recon2, dense_d2, rtol=1e-12, atol=1e-12)

    # Exact antiderivative vs scipy.integrate.quad
    xi_test = np.linspace(-0.2, sup + 0.2, 29)
    I_vec = np.asarray(eval_cardinal_bspline_antiderivative(xi_test, degree=degree), dtype=np.float64)
    I_scal = np.array([eval_cardinal_bspline_antiderivative(float(x), degree=degree) for x in xi_test])
    np.testing.assert_allclose(I_vec, I_scal, atol=1e-15)
    assert I_vec[0] == 0.0
    assert I_vec[-1] == 1.0
    assert np.all(np.diff(I_vec) >= -1e-15)
    for x in (0.35, 1.25, 2.5, sup - 0.6):
        q_val, _ = scipy.integrate.quad(
            lambda u: float(eval_cardinal_bspline(u, degree=degree)),
            0.0,
            x,
            points=list(range(1, degree + 1)),
            epsabs=1e-13,
            epsrel=1e-13,
        )
        assert eval_cardinal_bspline_antiderivative(x, degree=degree) == pytest.approx(q_val, abs=1e-12)


@pytest.mark.parametrize("degree", [3, 4, 5])
def test_gram_stiffness_volume_rhs_and_kernels(degree: int) -> None:
    """Verify exact Gram matrix, H^1 stiffness matrix, volume_rhs, and Blagoveshchenskii kernels."""
    T = 1.0
    n_ts = 10
    basis = BSplineBasis(T=T, n_ts=n_ts, degree=degree)
    G_t = basis.gram_matrix().toarray()
    K_t = basis.stiffness_matrix().toarray()

    # Exact symmetry & SPD
    np.testing.assert_allclose(G_t, G_t.T, atol=1e-15)
    np.testing.assert_allclose(K_t, K_t.T, atol=1e-15)
    assert float(np.min(scipy.linalg.eigvalsh(G_t))) > 0.0
    assert float(np.min(scipy.linalg.eigvalsh(K_t))) > 0.0

    # Stiffness row sum of infinite Toeplitz symbol is zero (constant has zero derivative)
    stiff_d = cardinal_bspline_stiffness_diags(degree)
    assert stiff_d[0] + 2.0 * sum(stiff_d[1:]) == pytest.approx(0.0, abs=1e-14)
    # Gram row sum of infinite Toeplitz symbol is 1 (partition of unity)
    gram_d = cardinal_bspline_gram_diags(degree)
    assert gram_d[0] + 2.0 * sum(gram_d[1:]) == pytest.approx(1.0, abs=1e-14)

    # Check entries against adaptive quadrature with knot breakpoints
    dt_s = basis.dt_s
    for i in range(min(4, n_ts)):
        ti = float(basis.knots[i])
        for j in range(i, min(i + degree + 2, n_ts)):
            tj = float(basis.knots[j])
            lo = max(ti, tj)
            hi = min(ti + (degree + 1) * dt_s, tj + (degree + 1) * dt_s)
            if hi <= lo:
                assert G_t[i, j] == 0.0
                assert K_t[i, j] == 0.0
            else:
                pts = sorted(
                    {
                        p
                        for k in range(1, degree + 1)
                        for p in (ti + k * dt_s, tj + k * dt_s)
                        if lo < p < hi
                    }
                )
                g_num, _ = scipy.integrate.quad(
                    lambda t: float(basis.eval_psi0(t - ti)) * float(basis.eval_psi0(t - tj)),
                    lo,
                    hi,
                    points=pts,
                    epsabs=1e-12,
                    epsrel=1e-12,
                )
                k_num, _ = scipy.integrate.quad(
                    lambda t: float(basis.eval_psi0_d1(t - ti)) * float(basis.eval_psi0_d1(t - tj)),
                    lo,
                    hi,
                    points=pts,
                    epsabs=1e-12,
                    epsrel=1e-12,
                )
                assert G_t[i, j] == pytest.approx(g_num, rel=1e-10, abs=1e-12)
                assert K_t[i, j] == pytest.approx(k_num, rel=1e-10, abs=1e-12)

    # volume_rhs exact vs quadrature
    b_t = basis.volume_rhs()
    for i in (0, n_ts // 2, n_ts - 1):
        ti = float(basis.knots[i])
        pts = [ti + k * dt_s for k in range(1, degree + 1)]
        val, _ = scipy.integrate.quad(
            lambda t: (T - t) * float(basis.eval_psi0(t - ti)),
            ti,
            ti + (degree + 1) * dt_s,
            points=pts,
            epsabs=1e-13,
            epsrel=1e-13,
        )
        assert b_t[i] == pytest.approx(val, rel=1e-12, abs=1e-14)

    # from_dt_s round-trip and Blagoveshchenskii kernel shapes/positivity
    basis2 = BSplineBasis.from_dt_s(T, basis.dt_s, degree=degree)
    assert basis2 == basis
    grid = basis.recording_grid(substeps_per_spline=4)
    Psi, Phi = build_blagoveshchenskii_kernels(basis, grid, quadrature="simpson")
    assert Psi.shape == (n_ts, grid.n_tr)
    assert Phi.shape == (n_ts, grid.n_tr_T)
    assert np.all(Psi >= -1e-15)
    assert np.all(Phi >= -1e-15)


def test_trace_dataset_serialization_preserves_spline_degree(tmp_path: Path) -> None:
    """Verify HDF5 and NPZ round-trip preserve spline_degree for p = 4 and p = 5."""
    import scipy.sparse as sp

    for degree in (4, 5):
        basis = BSplineBasis(T=1.0, n_ts=10, degree=degree)
        grid = basis.recording_grid(substeps_per_spline=4)
        ds = TraceDataset(
            D=np.zeros((3, 3, grid.n_tr), dtype=np.float64),
            T=basis.T,
            n_ts=basis.n_ts,
            dt_s=basis.dt_s,
            dt_r=grid.dt_r,
            substeps_per_spline=grid.substeps_per_spline,
            G_x=sp.eye(3, format="csc", dtype=np.float64),
            b_x=np.ones(3, dtype=np.float64),
            dof_coords=np.zeros((3, 3), dtype=np.float64),
            bc_type="dirichlet",
            spline_degree=degree,
        )
        for ext in (".h5", ".npz"):
            p = tmp_path / f"ds_p{degree}{ext}"
            ds.save(p)
            loaded = TraceDataset.load(p)
            assert loaded.spline_degree == degree
            assert loaded.basis.degree == degree
            assert loaded.basis.dt_s == pytest.approx(basis.dt_s, rel=1e-15)
            assert loaded.grid.n_tr == grid.n_tr


def test_higher_order_splines_improve_dton_identities_and_suppress_optical_precursor() -> None:
    """Stage 0 physics test: quartic/quintic splines improve Blagoveshchenskii & harmonic identities
    (smoother D(t) across knots) and suppress the super-luminal P2 optical-branch precursor vs cubic.
    """
    # Part 1: Full Stage 0 identities (reciprocity, Blagoveshchenskii, harmonic functionals)
    T = 0.80
    dt_s = 0.04  # n_intervals = 20
    substeps = 4
    curve = CircularArcCurve(center=(0.0, 0.0), radius=1.0, closed=True)
    gb = GeometricBoundaryBasis(curve, n_panels=12, degree=1)
    mesh_fn = partial(
        create_adapted_disk_2d,
        center=(0.0, 0.0),
        radius=1.0,
        c_func=lambda x: np.ones(x.shape[1], dtype=np.float64),
        h_scale=0.16,
        h_min=0.14,
        h_max=0.18,
        mesh_order=2,
    )
    sc = SolverConfig(degree=2, mass_lumping=False)

    rec_errs: dict[int, float] = {}
    blag_errs: dict[int, float] = {}
    harm_errs: dict[int, float] = {}

    for degree in (3, 4, 5):
        basis = BSplineBasis.from_dt_s(T, dt_s, degree=degree)
        grid = basis.recording_grid(substeps_per_spline=substeps)
        tc = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T)
        fac = WaveSolverWorkerFactory(
            mesh_factory=mesh_fn,
            time_config=tc,
            solver_config=sc,
            c=1.0,
            gamma_tags=1,
            acquisition_mode="discrete_receivers",
            geom_basis=gb,
            receiver_oversampling=2.0,
            receiver_quadrature="gauss_panel",
            pde_form="non_divergence",
            bc_type="dirichlet",
        )
        ds = record_response_tensor(basis, grid, worker_factory=fac, n_workers=1)
        rec_errs[degree] = check_discrete_reciprocity(ds.D).max_rel_error

        conn = assemble_connecting_matrix(ds.D, ds.basis, ds.grid, quadrature="simpson")
        ad, sp_chk = fac()
        try:
            blag_errs[degree] = check_blagoveshchenskii_identity(
                ad, sp_chk, ds.basis, conn.K_tilde, grid=ds.grid, n_trials=2, seed=0
            ).max_rel_error
            funcs = build_harmonic_functionals(sp_chk, ds, quadrature="simpson")
            harm_errs[degree] = check_harmonic_functional_identity(
                ad, sp_chk, ds, funcs, rng=0, n_trials=2
            ).max_rel_error
        finally:
            ad.close()

    assert all(err < 5e-5 for err in rec_errs.values())
    assert blag_errs[4] < blag_errs[3]
    assert blag_errs[5] < blag_errs[4]
    assert blag_errs[5] < 5e-5
    assert harm_errs[4] < harm_errs[3]
    assert harm_errs[5] < harm_errs[4]
    assert harm_errs[5] < 3e-5

    # Part 2: P2 consistent-mass super-luminal optical precursor suppression on a resolved mesh
    # 16 panels on unit circle -> panel width 22.5 deg; node 6 is 135 deg from node 0, so edge-to-edge
    # support separation is 90 deg -> min chord = sqrt(2) = 1.4142 (zero physical signal on t <= 1.38).
    T2 = 1.0
    dt_s2 = 0.025
    gb16 = GeometricBoundaryBasis(curve, n_panels=16, degree=1)
    mesh_fn_fine = partial(
        create_adapted_disk_2d,
        center=(0.0, 0.0),
        radius=1.0,
        c_func=lambda x: np.ones(x.shape[1], dtype=np.float64),
        h_scale=0.06,
        h_min=0.05,
        h_max=0.07,
        mesh_order=2,
    )
    pre_D: dict[int, float] = {}
    pre_I1: dict[int, float] = {}
    for degree in (3, 4, 5):
        basis = BSplineBasis.from_dt_s(T2, dt_s2, degree=degree)
        grid = basis.recording_grid(substeps_per_spline=4)
        tc = TimeStepperConfig.suzuki4(dt=grid.dt_r, t_end=2.0 * T2)
        fac = WaveSolverWorkerFactory(
            mesh_factory=mesh_fn_fine,
            time_config=tc,
            solver_config=sc,
            c=1.0,
            gamma_tags=1,
            acquisition_mode="discrete_receivers",
            geom_basis=gb16,
            receiver_oversampling=2.0,
            receiver_quadrature="gauss_panel",
            pde_form="non_divergence",
            bc_type="dirichlet",
        )
        ad, _ = fac()
        try:
            assert ad.P_dirichlet is not None
            tr = ad.record_dirichlet_source(
                p_j=ad.P_dirichlet.tocsc().getcol(0),
                psi_0=basis.eval_psi0,
                psi_0_d2=basis.eval_psi0_d2,
                grid=grid,
                P_rec=ad.P_dirichlet,
                Phi_R=None,
                support_end=basis.support_end_psi0,
            )
            assert isinstance(tr, np.ndarray)
        finally:
            ad.close()
        t = grid.times
        y = tr[6, :]
        I1 = np.zeros_like(y)
        I1[1:] = np.cumsum(0.5 * (y[:-1] + y[1:])) * grid.dt_r
        pre_mask = (t >= 0.70) & (t <= 1.38)
        main_mask = t >= 1.42
        pre_D[degree] = float(np.max(np.abs(y[pre_mask]))) / max(float(np.max(np.abs(y[main_mask]))), 1e-15)
        pre_I1[degree] = float(np.max(np.abs(I1[pre_mask]))) / max(float(np.max(np.abs(I1[main_mask]))), 1e-15)

    assert pre_D[4] < pre_D[3]
    assert pre_D[5] < pre_D[4]
    assert pre_D[5] < 0.65 * pre_D[3]
    assert pre_I1[4] < pre_I1[3]
    assert pre_I1[5] < pre_I1[4]
    assert pre_I1[5] < 0.65 * pre_I1[3]
