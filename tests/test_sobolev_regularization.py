"""Unit tests for space-time Sobolev H^1 regularization (K_t, K_x, and build_spacetime_sobolev_gram)."""

from __future__ import annotations

import math

from mpi4py import MPI
import numpy as np
import pytest
import scipy.integrate
import scipy.linalg

from bcm import (
    BoundaryControlSpace,
    CircularArcCurve,
    CubicBSplineBasis,
    GeometricBoundaryBasis,
    LineSegmentCurve,
    bspline_d1,
    build_spacetime_gram,
    build_spacetime_sobolev_gram,
    coarsen_boundary_mesh_1d,
    create_adapted_disk_with_arc_2d,
    eval_cubic_bspline,
    eval_cubic_bspline_d1,
    eval_cubic_bspline_d2,
    solve_control_problem,
)
from wave_solver import create_lagrange_space
from wave_solver.meshing import create_adapted_disk_2d


def test_bspline_d1_and_temporal_stiffness_matrix_vs_quadrature() -> None:
    """Verify exact analytical B_3', bspline_d1, and K_t against finite differences and quad."""
    eps = 1e-6
    for xi in (0.25, 0.75, 1.0, 1.35, 2.0, 2.65, 3.0, 3.45):
        fd = (eval_cubic_bspline(xi + eps) - eval_cubic_bspline(xi - eps)) / (2.0 * eps)
        assert eval_cubic_bspline_d1(xi) == pytest.approx(fd, abs=1e-8)

    # Check vector evaluation and second derivative consistency
    basis = CubicBSplineBasis(T=1.2, n_ts=9)
    ts = np.linspace(0.05, 4.0 * basis.dt_s - 0.05, 17)
    d1_vec = bspline_d1(ts, basis.dt_s)
    assert np.allclose(d1_vec, basis.eval_psi0_d1(ts), atol=1e-15)
    for t_val in (0.3 * basis.dt_s, 1.4 * basis.dt_s, 2.7 * basis.dt_s):
        fd2 = (bspline_d1(t_val + 1e-7, basis.dt_s) - bspline_d1(t_val - 1e-7, basis.dt_s)) / 2e-7
        assert eval_cubic_bspline_d2(t_val / basis.dt_s) / (basis.dt_s**2) == pytest.approx(fd2, rel=1e-6)

    K_t = basis.stiffness_matrix().toarray()
    np.testing.assert_allclose(K_t, K_t.T, atol=1e-15)
    eigs = scipy.linalg.eigvalsh(K_t)
    assert float(eigs[0]) > 0.0, "K_t must be strictly SPD on H_0^2(0, T)"

    # Interior rows (indices 3..n_ts-4) must sum to zero since sum_m B_3' == 0
    for i in range(3, basis.n_ts - 3):
        assert float(np.sum(K_t[i])) == pytest.approx(0.0, abs=1e-13)

    # Exact entry-by-entry comparison vs scipy.integrate.quad
    for i in range(basis.n_ts):
        ti = basis.knots[i]
        for j in range(i, basis.n_ts):
            tj = basis.knots[j]
            lo = max(ti, tj)
            hi = min(ti + 4.0 * basis.dt_s, tj + 4.0 * basis.dt_s)
            if hi <= lo:
                ref = 0.0
            else:
                pts = [p for p in (ti + basis.dt_s, ti + 2 * basis.dt_s, ti + 3 * basis.dt_s, tj + basis.dt_s, tj + 2 * basis.dt_s, tj + 3 * basis.dt_s) if lo < p < hi]
                ref, _ = scipy.integrate.quad(
                    lambda t: bspline_d1(t - ti, basis.dt_s) * bspline_d1(t - tj, basis.dt_s),
                    lo,
                    hi,
                    points=pts,
                    epsabs=1e-13,
                    epsrel=1e-13,
                )
            assert K_t[i, j] == pytest.approx(ref, abs=1e-11)


@pytest.mark.parametrize("degree", (1, 2))
def test_geometric_boundary_basis_stiffness_closed_and_open(degree: int) -> None:
    """Verify exact tangential H^1 stiffness K_x on GeometricBoundaryBasis (closed, open, H01)."""
    # 1. Closed unit circle: f(theta) = cos(2 theta) -> int_0^{2pi} |f'|^2 dtheta = 4 * pi
    circle = CircularArcCurve(center=(0.0, 0.0), radius=1.0, closed=True)
    gb_c = GeometricBoundaryBasis(circle, n_panels=64, degree=degree)
    K_c = gb_c.K_x.toarray()
    np.testing.assert_allclose(K_c, K_c.T, atol=1e-14)
    np.testing.assert_allclose(K_c @ np.ones(gb_c.n_xs), 0.0, atol=1e-12)
    eigs_c = scipy.linalg.eigvalsh(K_c)
    assert abs(float(eigs_c[0])) < 1e-11 and float(eigs_c[1]) > 0.0

    theta = 2.0 * math.pi * gb_c.u_nodes
    f_c = np.cos(2.0 * theta)
    val_c = float(f_c @ (K_c @ f_c))
    tol_c = 5e-3 if degree == 1 else 5e-6
    assert val_c == pytest.approx(4.0 * math.pi, rel=tol_c)

    # 2. Open line segment [-1, 1] of length 2: f(x) = x -> int |f'|^2 dx = 2 (exact for P1 and P2!)
    seg = LineSegmentCurve(start=(-1.0, 0.0), end=(1.0, 0.0), outward_normal_vec=(0.0, 1.0))
    gb_o = GeometricBoundaryBasis(seg, n_panels=20, degree=degree, zero_endpoints=False)
    K_o = gb_o.K_x.toarray()
    np.testing.assert_allclose(K_o, K_o.T, atol=1e-14)
    np.testing.assert_allclose(K_o @ np.ones(gb_o.n_xs), 0.0, atol=1e-12)
    f_lin = gb_o.dof_coords[:, 0]
    assert float(f_lin @ (K_o @ f_lin)) == pytest.approx(2.0, abs=1e-12)

    # 3. Open segment with zero_endpoints=True (H_0^1): strictly SPD, f(x) = 1 - x^2 -> int |2x|^2 dx = 8/3
    gb_h0 = gb_o.with_zero_endpoints()
    K_h0 = gb_h0.K_x.toarray()
    np.testing.assert_allclose(K_h0, K_h0.T, atol=1e-14)
    assert float(scipy.linalg.eigvalsh(K_h0)[0]) > 0.0
    f_quad = 1.0 - gb_h0.dof_coords[:, 0] ** 2
    tol_q = 5e-3 if degree == 1 else 1e-12
    assert float(f_quad @ (K_h0 @ f_quad)) == pytest.approx(8.0 / 3.0, rel=tol_q)


def test_boundary_control_space_stiffness_native_and_coarse() -> None:
    """Verify BoundaryControlSpace.K_x on curved disk (native & coarse) and open arc (H01)."""
    bundle = create_adapted_disk_2d(h_scale=0.22, mesh_order=2, comm=MPI.COMM_SELF)
    V = create_lagrange_space(bundle.mesh, 2)
    cs = BoundaryControlSpace.from_domain(bundle.mesh, V, facet_tags=bundle.facet_tags, gamma_tags=1, control_degree=1)
    assert cs.K_x is not None
    K_nat = cs.K_x.toarray()
    np.testing.assert_allclose(K_nat, K_nat.T, atol=1e-13)
    np.testing.assert_allclose(K_nat @ np.ones(cs.n_xs), 0.0, atol=1e-11)
    theta = np.arctan2(cs.dof_coords[:, 1], cs.dof_coords[:, 0])
    f_sin = np.sin(theta)
    # int_0^{2pi} cos^2(theta) dtheta = pi
    assert float(f_sin @ (K_nat @ f_sin)) == pytest.approx(math.pi, rel=2e-2)

    # Coarse boundary mesh projection
    coarse_m = coarsen_boundary_mesh_1d(cs.submesh, factor=2, mesh_order=2)
    cs_c = BoundaryControlSpace.from_coarse_boundary_mesh(
        bundle.mesh, V, coarse_m, facet_tags=bundle.facet_tags, gamma_tags=1, control_degree=1
    )
    assert cs_c.K_x is not None
    K_c = cs_c.K_x.toarray()
    np.testing.assert_allclose(K_c, K_c.T, atol=1e-13)
    np.testing.assert_allclose(K_c @ np.ones(cs_c.n_xs), 0.0, atol=1e-11)

    # Open quarter-arc with zero_endpoints=True -> K_x strictly SPD
    arc_bundle = create_adapted_disk_with_arc_2d(h_scale=0.22, mesh_order=2, comm=MPI.COMM_SELF)
    V_arc = create_lagrange_space(arc_bundle.mesh, 2)
    cs_arc = BoundaryControlSpace.from_domain(
        arc_bundle.mesh,
        V_arc,
        facet_tags=arc_bundle.facet_tags,
        gamma_tags=1,
        control_degree=1,
        zero_endpoints=True,
    )
    assert cs_arc.K_x is not None
    assert float(scipy.linalg.eigvalsh(cs_arc.K_x.toarray())[0]) > 0.0


def test_build_spacetime_sobolev_gram_identities_and_frequency_damping() -> None:
    """Verify Sobolev Gram bilinear form, sparsity preservation, guards, and high-frequency damping."""
    basis = CubicBSplineBasis(T=1.0, n_ts=8)
    circle = CircularArcCurve(center=(0.0, 0.0), radius=1.0, closed=True)
    gb = GeometricBoundaryBasis(circle, n_panels=12, degree=1)

    G_t = basis.gram_matrix()
    K_t = basis.stiffness_matrix()
    G_x = gb.G_x
    K_x = gb.K_x

    G_l2 = build_spacetime_gram(G_t, G_x)
    G_zero = build_spacetime_sobolev_gram(G_t, G_x, K_t, K_x, beta_t=0.0, beta_x=0.0)
    np.testing.assert_allclose(G_zero.toarray(), G_l2.toarray(), atol=1e-15)

    bt, bx = 0.05, 0.02
    G_h1 = build_spacetime_sobolev_gram(G_t, G_x, K_t, K_x, beta_t=bt, beta_x=bx)
    assert G_h1.shape == G_l2.shape
    assert G_h1.nnz <= G_l2.nnz
    np.testing.assert_allclose(G_h1.toarray(), G_h1.T.toarray(), atol=1e-15)
    assert float(scipy.linalg.eigvalsh(G_h1.toarray())[0]) > 0.0

    # Separable vector f = kron(a, b): f^T G_h1 f = (a^T G_t a)(b^T G_x b) + bt(a^T K_t a)(b^T G_x b) + bx(a^T G_t a)(b^T K_x b)
    rng = np.random.default_rng(7)
    a = rng.standard_normal(basis.n_ts)
    b = rng.standard_normal(gb.n_xs)
    f = np.kron(a, b)
    lhs = float(f @ (G_h1 @ f))
    rhs = (
        float(a @ (G_t @ a)) * float(b @ (G_x @ b))
        + bt * float(a @ (K_t @ a)) * float(b @ (G_x @ b))
        + bx * float(a @ (G_t @ a)) * float(b @ (K_x @ b))
    )
    assert lhs == pytest.approx(rhs, rel=1e-14)

    # Frequency-selective damping check on a synthetic order-0 operator K = G_l2:
    # A high-frequency mode should be damped significantly more strongly under H^1 than a smooth mode.
    a_smooth = np.sin(math.pi * (np.arange(basis.n_ts) + 1) / (basis.n_ts + 1))
    a_osc = (-1.0) ** np.arange(basis.n_ts)
    b_smooth = np.ones(gb.n_xs)
    b_osc = (-1.0) ** np.arange(gb.n_xs)
    rhs_smooth = G_l2 @ np.kron(a_smooth, b_smooth)
    rhs_osc = G_l2 @ np.kron(a_osc, b_osc)

    K_syn = G_l2.toarray()
    active_all = np.arange(K_syn.shape[0], dtype=np.int64)
    G_h1_strong = build_spacetime_sobolev_gram(G_t, G_x, K_t, K_x, beta_t=0.1, beta_x=0.1)
    res_sm_h1 = solve_control_problem(K_syn, G_h1_strong, rhs_smooth, active_all, alpha=0.1, solver="direct")
    res_osc_h1 = solve_control_problem(K_syn, G_h1_strong, rhs_osc, active_all, alpha=0.1, solver="direct")
    res_sm_l2 = solve_control_problem(K_syn, G_l2, rhs_smooth, active_all, alpha=0.1, solver="direct")
    res_osc_l2 = solve_control_problem(K_syn, G_l2, rhs_osc, active_all, alpha=0.1, solver="direct")

    ratio_l2 = float(np.linalg.norm(res_osc_l2.f_full) / np.linalg.norm(res_sm_l2.f_full))
    ratio_h1 = float(np.linalg.norm(res_osc_h1.f_full) / np.linalg.norm(res_sm_h1.f_full))
    assert ratio_h1 < 0.35 * ratio_l2, f"Expected H^1 to suppress high-frequency mode (ratio_h1={ratio_h1:.3f} vs ratio_l2={ratio_l2:.3f})"

    # Validation guards
    with pytest.raises(ValueError, match="beta_t"):
        build_spacetime_sobolev_gram(G_t, G_x, K_t, K_x, beta_t=-1e-3)
    with pytest.raises(ValueError, match="beta_x"):
        build_spacetime_sobolev_gram(G_t, G_x, K_t, K_x, beta_x=-1e-3)
    with pytest.raises(ValueError, match="K_t"):
        build_spacetime_sobolev_gram(G_t, G_x, K_t=None, beta_t=1e-2)
    with pytest.raises(ValueError, match="K_x"):
        build_spacetime_sobolev_gram(G_t, G_x, K_x=None, beta_x=1e-2)
