"""Staged verification tests for two-stage exact redatuming (arXiv:1612.02383)."""

from __future__ import annotations

import math

from dolfinx import fem
from mpi4py import MPI
import numpy as np
import pytest

from bcm.boundary_basis import DiscreteReceiverArray, GeometricBoundaryBasis, LineSegmentCurve
from bcm.connecting import (
    assemble_collar_connecting_blocks,
    assemble_connecting_matrix,
    assemble_subhorizon_collar_connecting_blocks,
    assemble_subhorizon_connecting_matrix,
)
from bcm.control import build_spacetime_gram, compute_support_mask
from bcm.forward import (
    WaveSolverForwardAdapter,
    record_response_tensor,
    solve_interior_source,
)
from bcm.geometries import AffineGaussianSpeed, create_adapted_rectangle_with_active_top_2d
from bcm.redatuming import (
    LocalCollarPropagator,
    assemble_mixed_blagoveshchenskii_rhs,
    build_collar_grid,
    build_moving_receivers_operator,
    build_point_eval_matrix,
    create_local_rectangle_collar_mesh,
    exact_linear_depth_distance,
    factor_collar_system,
    move_receiver_snapshot,
    move_source_snapshot,
    precompute_source_L_correlations,
    project_boundary_source,
    shift_control_coefficients,
    shift_source_snapshots,
    solve_collar_control,
    synthesize_boundary_trace,
)
from bcm.spatial import (
    BoundaryControlSpace,
    GeometricAcquisitionSpace,
    assemble_geometric_source_matrix,
)
from bcm.temporal import BSplineBasis, quadrature_weights
from bcm.validation import check_blagoveshchenskii_identity
from wave_solver.config import SolverConfig, TimeStepperConfig
from wave_solver.solver import WaveSolver
from wave_solver.sources import WaveProblem


def _linear_depth_speed() -> AffineGaussianSpeed:
    """Paper benchmark speed c(x, y) = 1 - y on y <= 0."""
    return AffineGaussianSpeed(c0=1.0, grad=(0.0, -1.0), lenses=())


# ---------------------------------------------------------------------------
# Stage 0: Operator, Quadrature, Local Propagator, Sub-Horizon & Reciprocity
# ---------------------------------------------------------------------------


def test_point_eval_matrix_exactness() -> None:
    """build_point_eval_matrix evaluates P2 Lagrange functions exactly at interior & boundary points."""
    bundle = create_adapted_rectangle_with_active_top_2d(
        x_bounds=(-1.0, 1.0),
        y_bounds=(-1.0, 0.0),
        gamma_x=(-0.8, 0.8),
        h_scale=0.25,
        mesh_order=1,
        comm=MPI.COMM_SELF,
    )
    V = fem.functionspace(bundle.mesh, ("Lagrange", 2))
    u = fem.Function(V)
    u.interpolate(lambda x: 1.5 - 0.7 * x[0] + 2.3 * x[1] + 0.9 * x[0] ** 2 - 1.2 * x[0] * x[1] + 0.4 * x[1] ** 2)

    pts = np.array(
        [
            [0.0, -0.5],
            [-0.75, -0.25],
            [0.6, -0.85],
            [0.0, 0.0],       # on top boundary
            [-1.0, -0.5],     # on left boundary
            [1.0, -1.0],      # corner
        ],
        dtype=np.float64,
    )
    E = build_point_eval_matrix(bundle.mesh, V, pts)
    assert E.shape == (pts.shape[0], V.dofmap.index_map.size_local)

    vals = E @ u.x.array[: V.dofmap.index_map.size_local]
    expected = (
        1.5
        - 0.7 * pts[:, 0]
        + 2.3 * pts[:, 1]
        + 0.9 * pts[:, 0] ** 2
        - 1.2 * pts[:, 0] * pts[:, 1]
        + 0.4 * pts[:, 1] ** 2
    )
    assert np.max(np.abs(vals - expected)) < 1e-12

    with pytest.raises(ValueError, match="outside mesh domain"):
        build_point_eval_matrix(bundle.mesh, V, np.array([[0.0, 0.25]], dtype=np.float64))


def test_collar_grid_and_linear_depth_distance() -> None:
    """Verify exact Poincare distance, quadrature area/dV integration, and distance validation."""
    c_speed = _linear_depth_speed()
    gamma_x = (-1.5, 1.5)
    r = 0.5
    y_min = 1.0 - math.exp(r)  # exact travel-time depth r = 0.5

    # Vertical points inside gamma_x
    pts_vert = np.array([[0.0, 0.0], [0.5, -0.5], [-1.5, y_min]], dtype=np.float64)
    d_vert = exact_linear_depth_distance(pts_vert, gamma_x, c0=1.0, slope=1.0)
    assert np.allclose(d_vert, [0.0, math.log(1.5), r], atol=1e-13)

    # Constant speed limit
    d_const = exact_linear_depth_distance(np.array([[2.5, -0.5]]), gamma_x, c0=2.0, slope=0.0)
    assert abs(float(d_const[0]) - math.hypot(1.0, 0.5) / 2.0) < 1e-13

    # Structured Simpson grid integrates dV = c^{-2} dx = (1 - y)^{-2} dx dy exactly in x and ~1e-6 in y
    xs = np.linspace(-1.0, 1.0, 11)
    ys = np.linspace(-0.5, 0.0, 11)
    cg_div = build_collar_grid(
        r=r,
        c=c_speed,
        pde_form="divergence",
        x_coords=xs,
        y_coords=ys,
        quadrature="simpson",
        distance_fn=lambda p: exact_linear_depth_distance(p, gamma_x, c0=1.0, slope=1.0),
    )
    cg_ndiv = build_collar_grid(
        r=r,
        c=c_speed,
        pde_form="non_divergence",
        x_coords=xs,
        y_coords=ys,
        quadrature="simpson",
        distance_fn=lambda p: exact_linear_depth_distance(p, gamma_x, c0=1.0, slope=1.0),
    )
    assert cg_div.grid_shape == (11, 11)
    assert abs(float(np.sum(cg_div.dV_weights)) - 2.0 * 0.5) < 1e-12
    # Exact int_{-1}^{1} int_{-0.5}^{0} (1 - y)^{-2} dy dx = 2 * [1/(1-y)]_{-0.5}^{0} = 2 * (1 - 2/3) = 2/3
    assert abs(float(np.sum(cg_ndiv.dV_weights)) - (2.0 / 3.0)) < 1e-5

    # Rejects points outside M(Gamma, r) when mask_by_distance=False
    with pytest.raises(ValueError, match="outside M"):
        build_collar_grid(
            r=0.2,
            c=c_speed,
            x_coords=xs,
            y_coords=ys,
            distance_fn=lambda p: exact_linear_depth_distance(p, gamma_x, c0=1.0, slope=1.0),
            mask_by_distance=False,
        )

    # Filters cleanly when mask_by_distance=True
    cg_masked = build_collar_grid(
        r=0.2,
        c=c_speed,
        x_coords=xs,
        y_coords=ys,
        distance_fn=lambda p: exact_linear_depth_distance(p, gamma_x, c0=1.0, slope=1.0),
        mask_by_distance=True,
    )
    assert cg_masked.n_points < 121
    assert cg_masked.distances is not None
    assert float(np.max(cg_masked.distances)) <= 0.2 + 1e-6


@pytest.mark.parametrize("pde_form", ["divergence", "non_divergence"])
@pytest.mark.parametrize("right_unclamped", [0, 3])
def test_local_collar_propagator_exactness_and_causality(
    pde_form: str, right_unclamped: int
) -> None:
    """Stage 0.1: LocalCollarPropagator matches local solve to <1e-12 and independent full solve causally."""
    c_speed = _linear_depth_speed()
    T = 1.0
    dt_s = 0.05
    r = 0.35
    basis = BSplineBasis.from_dt_s(T=T, dt_s=dt_s, degree=3, right_unclamped=right_unclamped)
    gamma_x = (-1.2, 1.2)
    curve = LineSegmentCurve((gamma_x[0], 0.0), (gamma_x[1], 0.0))
    geom_basis = GeometricBoundaryBasis.uniform(curve, n_xs=13, degree=1)

    y_collar_min = 1.0 - math.exp(r) + 0.02  # strictly inside M(Gamma, r)
    collar = build_collar_grid(
        r=r,
        c=c_speed,
        pde_form=pde_form,  # type: ignore[arg-type]
        x_coords=np.linspace(-1.0, 1.0, 9),
        y_coords=np.linspace(y_collar_min, -0.02, 6),
        distance_fn=lambda p: exact_linear_depth_distance(p, gamma_x, c0=1.0, slope=1.0),
    )

    # Independent truncated local collar mesh (different h_scale & dt_fem from full domain)
    bundle_loc = create_local_rectangle_collar_mesh(
        x_bounds_full=(-1.5, 1.5),
        y_bounds_full=(-1.0, 0.0),
        gamma_x=gamma_x,
        r=r,
        c_func=c_speed,
        h_scale=0.08,
        y_loc=-0.75,
        slope_linear=1.0,
        mesh_order=1,
        comm=MPI.COMM_SELF,
    )
    dt_loc = dt_s / 4.0
    prob_loc = WaveProblem(mesh=bundle_loc.mesh, c=c_speed, pde_form=pde_form)  # type: ignore[arg-type]
    tc_loc = TimeStepperConfig.suzuki4(dt=dt_loc, t_end=T)
    sc_loc = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    bundle_full = create_adapted_rectangle_with_active_top_2d(
        x_bounds=(-1.5, 1.5),
        y_bounds=(-1.0, 0.0),
        gamma_x=gamma_x,
        c_func=c_speed,
        h_scale=0.065,
        mesh_order=1,
        comm=MPI.COMM_SELF,
    )
    dt_full = dt_s / 5.0
    prob_full = WaveProblem(mesh=bundle_full.mesh, c=c_speed, pde_form=pde_form)  # type: ignore[arg-type]
    tc_full = TimeStepperConfig.suzuki4(dt=dt_full, t_end=T)
    sc_full = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    with WaveSolver(prob_loc, tc_loc, sc_loc) as s_loc, WaveSolver(prob_full, tc_full, sc_full) as s_full:
        s_loc.assemble()
        s_full.assemble()
        ad_loc = WaveSolverForwardAdapter(s_loc)
        ad_full = WaveSolverForwardAdapter(s_full)

        C_loc = assemble_geometric_source_matrix(
            bundle_loc.mesh, s_loc.V, geom_basis, facet_tags=bundle_loc.facet_tags, gamma_tags=1
        )
        C_full = assemble_geometric_source_matrix(
            bundle_full.mesh, s_full.V, geom_basis, facet_tags=bundle_full.facet_tags, gamma_tags=1
        )
        E_loc = build_point_eval_matrix(bundle_loc.mesh, s_loc.V, collar.points)
        E_full = build_point_eval_matrix(bundle_full.mesh, s_full.V, collar.points)

        prop = LocalCollarPropagator.precompute(ad_loc, C_loc, E_loc, basis, r=r)

        active_idx = compute_support_mask(basis, geom_basis, r)
        assert active_idx.size > 0
        rng = np.random.default_rng(123 + right_unclamped)
        h_rand = np.zeros((basis.n_ts * geom_basis.n_xs, 2), dtype=np.float64)
        h_rand[active_idx, :] = rng.standard_normal((active_idx.size, 2))

        # (1a) Superposition & shift exactness on Omega_loc with white-noise h (< 1e-12)
        u_prop_batch = prop.evaluate(h_rand, tau=T, basis=basis)
        assert u_prop_batch.shape == (2, collar.n_points)
        u_prop_0 = prop.evaluate(h_rand[:, 0], tau=T, basis=basis)
        assert np.max(np.abs(u_prop_batch[0] - u_prop_0)) < 1e-14

        u_loc_direct = E_loc @ ad_loc.run_control_to_T(h_rand[:, 0], basis, C_loc)
        rel_err_loc = np.linalg.norm(u_prop_0 - u_loc_direct) / np.linalg.norm(u_loc_direct)
        assert rel_err_loc < 1e-12, f"Local superposition error {rel_err_loc:.3e}"

        # (1b) Causal local-vs-full equivalence on independent meshes + zero arrival at artificial bottom
        t_k = basis.knots[:, None]
        x_k = geom_basis.dof_coords[None, :, 0]
        smooth_2d = (np.cos(0.5 * math.pi * x_k / 1.2) ** 2) * np.exp(-((t_k - (T - 0.5 * r)) / 0.12) ** 2)
        h_smooth = np.zeros(basis.n_ts * geom_basis.n_xs, dtype=np.float64)
        h_smooth[active_idx] = smooth_2d.reshape(-1)[active_idx]
        u_prop_s = prop.evaluate(h_smooth, tau=T, basis=basis)
        u_full_vec = ad_full.run_control_to_T(h_smooth, basis, C_full)
        u_full_s = E_full @ u_full_vec
        rel_err_full = np.linalg.norm(u_prop_s - u_full_s) / np.linalg.norm(u_full_s)
        assert rel_err_full < 1e-2, f"Causal local-vs-full error {rel_err_full:.3e}"

        pts_art = np.column_stack([np.linspace(-1.0, 1.0, 11), np.full(11, -0.75)])
        u_art = build_point_eval_matrix(bundle_full.mesh, s_full.V, pts_art) @ u_full_vec
        assert np.max(np.abs(u_art)) / np.max(np.abs(u_full_s)) < 1e-3


@pytest.mark.parametrize("pde_form", ["divergence", "non_divergence"])
def test_subhorizon_connecting_matrix(pde_form: str) -> None:
    """Stage 0.2: Sub-horizon K_tilde^{T/2} sliced from [0, 2T] TraceDataset satisfies Blagoveshchenskii."""
    c_speed = _linear_depth_speed()
    T = 1.0
    dt_s = 0.05
    basis_T = BSplineBasis.from_dt_s(T=T, dt_s=dt_s, degree=3, right_unclamped=0)
    grid_T = basis_T.recording_grid(substeps_per_spline=6)
    dt_fem = grid_T.dt_r / 2.0

    bundle = create_adapted_rectangle_with_active_top_2d(
        x_bounds=(-1.2, 1.2),
        y_bounds=(-0.8, 0.0),
        gamma_x=(-1.0, 1.0),
        c_func=c_speed,
        h_scale=0.22,
        mesh_order=1,
        comm=MPI.COMM_SELF,
    )
    prob = WaveProblem(mesh=bundle.mesh, c=c_speed, pde_form=pde_form)  # type: ignore[arg-type]
    tc = TimeStepperConfig.suzuki4(dt=dt_fem, t_end=2.0 * T, n_steps=(grid_T.n_tr - 1) * 2)
    sc = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    with WaveSolver(prob, tc, sc) as solver:
        solver.assemble()
        cs = BoundaryControlSpace.from_domain(
            bundle.mesh, solver.V, facet_tags=bundle.facet_tags, gamma_tags=1, control_degree=1
        )
        adapter = WaveSolverForwardAdapter(solver)
        dataset = record_response_tensor(basis_T, grid_T, runner=adapter, control_space=cs, n_workers=1)

        conn_half, basis_half, grid_half = assemble_subhorizon_connecting_matrix(
            dataset, T_sub=0.5 * T, right_unclamped=3, quadrature="simpson"
        )
        assert abs(basis_half.T - 0.5 * T) < 1e-14
        blag = check_blagoveshchenskii_identity(
            adapter, cs, basis_half, conn_half.K_tilde, grid=grid_half, n_trials=2, seed=5
        )
        assert blag.max_rel_error < 1e-3, f"Sub-horizon Blagoveshchenskii error {blag.max_rel_error:.3e}"

        # Also verify assemble_collar_connecting_blocks matches full dense K_tilde[I_act, :] to < 1e-14
        act_t = np.arange(basis_half.n_ts - 4, basis_half.n_ts, dtype=np.int64)
        K_act, K_act_full, act_flat = assemble_collar_connecting_blocks(
            dataset.D[:, :, : grid_half.n_tr], basis_half, grid_half, act_t, quadrature="simpson"
        )
        assert np.max(np.abs(K_act_full - conn_half.K_tilde[act_flat, :])) < 1e-14
        assert np.max(np.abs(K_act - conn_half.K_tilde[np.ix_(act_flat, act_flat)])) < 1e-14


@pytest.mark.parametrize("pde_form", ["divergence", "non_divergence"])
def test_interior_source_reciprocity_eq40(pde_form: str) -> None:
    """Stage 0.3: Interior-source solver satisfies Eq. (40) reciprocity <phi_{i,j}, R w^F>_Gamma = <L_true phi_{i,j}, R F>_{dV}."""
    c_speed = _linear_depth_speed()
    T = 1.0
    dt_s = 0.05
    N_T = round(T / dt_s)
    r = 0.45
    basis_T = BSplineBasis.from_dt_s(T=T, dt_s=dt_s, degree=3, right_unclamped=0)
    t_grid = np.linspace(0.0, T, N_T + 1)
    dt_fem = dt_s / 4.0

    bundle = create_adapted_rectangle_with_active_top_2d(
        x_bounds=(-1.2, 1.2),
        y_bounds=(-0.8, 0.0),
        gamma_x=(-1.0, 1.0),
        c_func=c_speed,
        h_scale=0.14,
        mesh_order=1,
        comm=MPI.COMM_SELF,
    )
    prob = WaveProblem(mesh=bundle.mesh, c=c_speed, pde_form=pde_form)  # type: ignore[arg-type]
    tc = TimeStepperConfig.suzuki4(dt=dt_fem, t_end=T)
    sc = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    # Separable Gaussian interior source strictly supported inside collar M(Gamma, r)
    t_c, x_c, y_c, sigma_t, sigma_x = 0.25, 0.05, -0.25, 0.08, 0.12

    def g_t(t: float) -> float:
        return math.exp(-((t - t_c) / sigma_t) ** 2) if t > 0.0 else 0.0

    def s_x(x: np.ndarray) -> np.ndarray:
        return np.exp(-((x[0] - x_c) ** 2 + (x[1] - y_c) ** 2) / (sigma_x ** 2))

    # Dense collar quadrature grid covering the Gaussian support inside M(Gamma, r)
    collar = build_collar_grid(
        r=r,
        c=c_speed,
        pde_form=pde_form,  # type: ignore[arg-type]
        x_coords=np.linspace(-0.7, 0.7, 29),
        y_coords=np.linspace(-0.55, 0.0, 23),
        quadrature="simpson",
        distance_fn=lambda p: exact_linear_depth_distance(p, (-1.0, 1.0), c0=1.0, slope=1.0),
    )

    with WaveSolver(prob, tc, sc) as solver:
        solver.assemble()
        adapter = WaveSolverForwardAdapter(solver)
        cs = BoundaryControlSpace.from_domain(
            bundle.mesh, solver.V, facet_tags=bundle.facet_tags, gamma_tags=1, control_degree=1
        )
        E_collar = build_point_eval_matrix(bundle.mesh, solver.V, collar.points)

        # Solve interior source (separable fast path)
        res_sep = solve_interior_source(
            adapter, t_grid, g_t=g_t, s_x=s_x, C=cs.C, E_collar=E_collar, return_final_u=True
        )
        assert res_sep.W_gamma is not None and res_sep.W_collar is not None

        # Verify non-separable F_fn path matches separable path to machine precision
        res_gen = solve_interior_source(
            adapter,
            t_grid,
            F_fn=lambda t, x: g_t(t) * s_x(x),
            C=cs.C,
            E_collar=E_collar,
            return_final_u=False,
        )
        assert res_gen.W_gamma is not None and res_gen.W_collar is not None
        assert np.max(np.abs(res_sep.W_gamma - res_gen.W_gamma)) < 1e-12
        assert np.max(np.abs(res_sep.W_collar - res_gen.W_collar)) < 1e-12

        # Compute ground-truth L_true for 3 spatial basis functions via full-domain forward solves
        test_js = [1, cs.n_xs // 2, cs.n_xs - 2]
        w_t = quadrature_weights(N_T + 1, dt_s, rule="trapezoidal")
        Psi_T = basis_T.eval_matrix(t_grid)  # (n_ts, N_T + 1)

        # LHS: <phi_{i, j}, R w^F>_Gamma = int_0^T psi_i(t) (C w^F(T - t))_j dt
        Rw_gamma = res_sep.W_gamma[:, ::-1]  # (n_xs, N_T + 1)
        lhs_all = (Psi_T * w_t[None, :]) @ Rw_gamma.T  # (n_ts, n_xs)

        # RF(t_l, p_k) = F(T - t_l, p_k)
        s_collar = np.exp(-((collar.points[:, 0] - x_c) ** 2 + (collar.points[:, 1] - y_c) ** 2) / (sigma_x ** 2))
        F_vals = np.array([g_t(float(t)) for t in t_grid], dtype=np.float64)[:, None] * s_collar[None, :]
        RF_w = (w_t[:, None] * collar.dV_weights[None, :]) * F_vals[::-1, :]  # (N_T + 1, N_p)

        # Precompute L_true for the selected j indices using LocalCollarPropagator on full domain up to T
        prop_true = LocalCollarPropagator.precompute(adapter, cs.C[test_js, :], E_collar, basis_T, r=T)
        L_true = prop_true.U_loc  # (len(test_js), N_T + 1, N_p)

        rhs_sel = np.zeros((basis_T.n_ts, len(test_js)), dtype=np.float64)
        for i in range(basis_T.n_ts):
            rhs_sel[i, :] = L_true[:, : N_T + 1 - i, :].reshape(len(test_js), -1) @ RF_w[i:, :].reshape(-1)

        lhs_sel = lhs_all[:, test_js]
        rel_err = np.linalg.norm(lhs_sel - rhs_sel) / np.linalg.norm(lhs_sel)
        assert rel_err < 5e-3, f"Eq. (40) reciprocity error ({pde_form}): {rel_err:.3e}"


# ---------------------------------------------------------------------------
# Stage 1: Moving Receivers (L) — Unit Primitives & Anti-Inverse-Crime Benchmark
# ---------------------------------------------------------------------------


def test_moving_receivers_unit_primitives() -> None:
    """Verify shift_control_coefficients, factor/solve_collar_control, and project_boundary_source."""
    # 1. Shifting and right-edge truncation warning
    F = np.arange(1, 13, dtype=np.float64).reshape(6, 2)
    shifted = shift_control_coefficients(F, shift_steps=2, n_ts_tau=6, n_intervals_tau=6)
    assert np.array_equal(shifted[:2], np.zeros((2, 2)))
    assert np.array_equal(shifted[2:], F[:4])

    with pytest.warns(RuntimeWarning, match="truncated"):
        shift_control_coefficients(F, shift_steps=2, n_ts_tau=6, n_intervals_tau=9)

    # 2. Batched Cholesky collar solve matches dense direct solve to < 1e-13
    rng = np.random.default_rng(7)
    n_full = 20
    A_tmp = rng.standard_normal((n_full, n_full))
    K = A_tmp.T @ A_tmp
    B_tmp = rng.standard_normal((n_full, n_full))
    G = B_tmp.T @ B_tmp + np.eye(n_full)
    idx = np.array([2, 5, 7, 11, 14, 15, 19], dtype=np.int64)
    alpha = 1e-3
    rhs_batch = rng.standard_normal((n_full, 4))

    fac = factor_collar_system(K, G, idx, alpha)
    h_batch = solve_collar_control(K, G, idx, rhs_batch, alpha, factor=fac)
    h_single = solve_collar_control(K, G, idx, rhs_batch[:, 1], alpha, factor=fac)
    assert np.max(np.abs(h_batch[:, 1] - h_single)) < 1e-14

    A_ref = K[np.ix_(idx, idx)] + alpha * G[np.ix_(idx, idx)]
    h_ref = np.linalg.solve(A_ref, rhs_batch[idx, :])
    assert np.max(np.abs(h_batch[idx, :] - h_ref)) < 1e-13
    inactive = np.setdiff1d(np.arange(n_full), idx)
    assert np.max(np.abs(h_batch[inactive, :])) == 0.0

    # 3. Separable vs general project_boundary_source agree to < 1e-13
    basis = BSplineBasis.from_dt_s(T=1.0, dt_s=0.05, degree=3, right_unclamped=3)
    geom_basis = GeometricBoundaryBasis.uniform(LineSegmentCurve((-1.0, 0.0), (1.0, 0.0)), n_xs=11, degree=1)
    def g_t(t):
        return math.exp(-((t - 0.3) / 0.12) ** 2)
    def s_x(pts):
        return np.exp(-(pts[:, 0] / 0.25) ** 2)
    c_sep = project_boundary_source(g_t=g_t, s_x=s_x, basis=basis, control_space=geom_basis)
    c_gen = project_boundary_source(
        f_fn=lambda t, pts: g_t(t) * s_x(pts), basis=basis, control_space=geom_basis
    )
    assert np.max(np.abs(c_sep - c_gen)) < 1e-13


@pytest.mark.parametrize("pde_form", ["divergence", "non_divergence"])
def test_stage1_moving_receivers_bottom_reflection(pde_form: str) -> None:
    """Stage 1 benchmark (Paper Sec. 4.1 & 4.3): anti-inverse-crime moving receivers with bottom reflection."""
    c_speed = _linear_depth_speed()
    T = 2.0
    dt_s = 0.05
    N_T = round(T / dt_s)  # 40
    r = 0.5
    gamma_x = (-2.0, 2.0)
    x_bounds_full = (-2.4, 2.4)
    y_bounds_full = (-1.0, 0.0)

    # Full-domain discrete-receiver acquisition (zero FEM-boundary inverse crime)
    basis_rec = BSplineBasis.from_dt_s(T=T, dt_s=dt_s, degree=3, right_unclamped=0)
    grid_rec = basis_rec.recording_grid(substeps_per_spline=4)
    dt_fem_full = grid_rec.dt_r / 2.0

    curve = LineSegmentCurve((gamma_x[0], 0.0), (gamma_x[1], 0.0))
    geom_basis = GeometricBoundaryBasis.uniform(curve, n_xs=21, degree=1)
    receivers = DiscreteReceiverArray.uniform(
        curve, n_receivers=4 * geom_basis.n_panels, quadrature="gauss_panel"
    )

    collar = build_collar_grid(
        r=r,
        c=c_speed,
        pde_form=pde_form,  # type: ignore[arg-type]
        x_coords=np.linspace(-1.2, 1.2, 13),
        y_coords=np.linspace(-0.50, -0.06, 9),
        distance_fn=lambda p: exact_linear_depth_distance(p, gamma_x, c0=1.0, slope=1.0),
    )

    bundle_full = create_adapted_rectangle_with_active_top_2d(
        x_bounds=x_bounds_full,
        y_bounds=y_bounds_full,
        gamma_x=gamma_x,
        c_func=c_speed,
        h_scale=0.15,
        mesh_order=1,
        comm=MPI.COMM_SELF,
    )
    prob_full = WaveProblem(mesh=bundle_full.mesh, c=c_speed, pde_form=pde_form)  # type: ignore[arg-type]
    tc_full = TimeStepperConfig.suzuki4(dt=dt_fem_full, t_end=2.0 * T, n_steps=(grid_rec.n_tr - 1) * 2)
    sc_full = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    # Independent truncated local collar mesh strictly above bottom reflector y = -1.0
    bundle_loc = create_local_rectangle_collar_mesh(
        x_bounds_full=x_bounds_full,
        y_bounds_full=y_bounds_full,
        gamma_x=gamma_x,
        r=r,
        c_func=c_speed,
        h_scale=0.17,
        y_loc=-0.82,
        slope_linear=1.0,
        mesh_order=1,
        comm=MPI.COMM_SELF,
    )
    dt_fem_loc = dt_s / 3.0
    prob_loc = WaveProblem(mesh=bundle_loc.mesh, c=c_speed, pde_form=pde_form)  # type: ignore[arg-type]
    tc_loc = TimeStepperConfig.suzuki4(dt=dt_fem_loc, t_end=r + dt_s)
    sc_loc = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    with WaveSolver(prob_full, tc_full, sc_full) as s_full, WaveSolver(prob_loc, tc_loc, sc_loc) as s_loc:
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
            basis_rec, grid_rec, runner=ad_full, control_space=acq_full, n_workers=1
        )

        # Clamped [0, T] basis keeps discrete-receiver K_tilde strictly SPD (spd_alpha_floor == 0)
        basis_T = dataset.basis
        grid_T = dataset.grid
        conn_T = assemble_connecting_matrix(dataset.D, basis_T, grid_T, quadrature="simpson")
        G_T = build_spacetime_gram(basis_T.gram_matrix(), geom_basis.G_x)
        active_idx_T = compute_support_mask(basis_T, geom_basis, r)

        # Local propagator on independent truncated Omega_loc (never sees y < -0.82)
        C_loc = assemble_geometric_source_matrix(
            bundle_loc.mesh, s_loc.V, geom_basis, facet_tags=bundle_loc.facet_tags, gamma_tags=1
        )
        E_loc = build_point_eval_matrix(bundle_loc.mesh, s_loc.V, collar.points)
        local_prop = LocalCollarPropagator.precompute(ad_loc, C_loc, E_loc, basis_T, r=r)

        # Smooth Gaussian boundary source f(t, x) = exp(-((t - 0.25)^2 + x^2) / 0.12^2)
        f_coeffs = project_boundary_source(
            g_t=lambda t: math.exp(-((t - 0.25) / 0.12) ** 2),
            s_x=lambda pts: np.exp(-(pts[:, 0] / 0.15) ** 2),
            basis=basis_T,
            control_space=geom_basis,
        )

        # Ground-truth full-domain wavefield snapshots on collar points at t_l = l * dt_s
        E_full = build_point_eval_matrix(bundle_full.mesh, s_full.V, collar.points)
        n_steps_T = N_T * 8  # substeps_per_spline=4, 2 fem steps per record -> 8 fem steps per dt_s
        u_ref_all = np.zeros((N_T + 1, collar.n_points), dtype=np.float64)
        CT_full = acq_full.C_src.T.tocsr()
        n_owned_full = s_full.V.dofmap.index_map.size_local

        def _rhs_f(t_val: float, out_vec: object) -> bool:
            idx_a, vals_a = basis_T.eval_active(t_val)
            if idx_a.size == 0:
                return False
            sw = vals_a @ f_coeffs[idx_a, :]
            with out_vec.localForm() as loc:  # type: ignore[attr-defined]
                loc.array[:n_owned_full] = CT_full @ sw
            return True

        def _rec_ref(rec_idx: int, _t_val: float, u_owned: np.ndarray) -> None:
            u_ref_all[rec_idx, :] = E_full @ u_owned

        s_full.solve_with_rhs_callable(
            rhs_fn=_rhs_f,
            n_steps=n_steps_T,
            record_every=8,
            on_record=_rec_ref,
            return_final_u=False,
            zero_initial_conditions=True,
        )

        alpha = 5e-5
        fac_T = factor_collar_system(conn_T.K_tilde, G_T, active_idx_T, alpha)

        # Reconstruct snapshots at t in {0.5, 1.0, 1.25, 1.5, 1.75} (bottom reflection arrives >= 1.25)
        eval_times = [0.5, 1.0, 1.25, 1.5, 1.75]
        rel_errors: dict[float, float] = {}
        corrs: dict[float, float] = {}
        for t_eval in eval_times:
            l_idx = round(t_eval / dt_s)
            u_rec, _ = move_receiver_snapshot(
                f_coeffs, l_idx, conn_T.K_tilde, G_T, active_idx_T, local_prop, alpha,
                basis_T=basis_T, factor=fac_T,
            )
            u_ref = u_ref_all[l_idx]
            rel_errors[t_eval] = collar.norm(u_rec - u_ref) / collar.norm(u_ref)
            corrs[t_eval] = collar.inner_product(u_rec, u_ref) / (
                collar.norm(u_rec) * collar.norm(u_ref)
            )

        # Verify direct wave and bottom-reflected wave (t=1.5, 1.75) are accurately reconstructed
        for t_eval in eval_times:
            assert rel_errors[t_eval] < 0.25, (
                f"Stage 1 moving receivers rel_err too large at t={t_eval} ({pde_form}): "
                f"{rel_errors[t_eval]:.3e} (all={rel_errors})"
            )
            assert corrs[t_eval] > 0.96, (
                f"Stage 1 moving receivers correlation too low at t={t_eval} ({pde_form}): "
                f"{corrs[t_eval]:.4f} (all={corrs})"
            )
        assert rel_errors[1.75] < 0.15, (
            f"Bottom-boundary reflection error at t=1.75 ({pde_form}): {rel_errors[1.75]:.3e}"
        )

        # Verify build_moving_receivers_operator matches move_receiver_snapshot by linearity (< 1e-11)
        # Note: for clamped basis_T, f_coeffs[i] for i >= l_check - 3 are truncated on shift;
        # here f(t) is negligible for t >= 1.35 so both paths agree to < 1e-6.
        L_tensor = build_moving_receivers_operator(
            conn_T.K_tilde, G_T, active_idx_T, local_prop, alpha,
            basis_T=basis_T, factor=fac_T, use_exact_local_for_early_times=False,
        )
        assert L_tensor.shape == (geom_basis.n_xs, N_T + 1, collar.n_points)
        l_check = round(1.5 / dt_s)
        u_from_L = np.zeros(collar.n_points, dtype=np.float64)
        for i in range(min(basis_T.n_ts, l_check - basis_T.degree)):
            u_from_L += f_coeffs[i, :] @ L_tensor[:, l_check - i, :]
        u_snap, _ = move_receiver_snapshot(
            f_coeffs, l_check, conn_T.K_tilde, G_T, active_idx_T, local_prop, alpha,
            basis_T=basis_T, factor=fac_T,
        )
        assert np.linalg.norm(u_from_L - u_snap) / np.linalg.norm(u_snap) < 1e-11


# ---------------------------------------------------------------------------
# Stage 0.4 & Stage 2: Mixed Blagoveshchenskii Identity & Moving Sources (L_cal)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pde_form", ["divergence", "non_divergence"])
@pytest.mark.parametrize("right_unclamped", [0, 3])
def test_mixed_blagoveshchenskii_identity(pde_form: str, right_unclamped: int) -> None:
    """Stage 0.4: Mixed Blagoveshchenskii RHS b_t @ h == w^{F_t}(T/2)^T M u^h(T/2) for both pde_forms."""
    c_speed = _linear_depth_speed()
    T = 1.0
    dt_s = 0.025
    N_T = round(T / dt_s)
    N_half = N_T // 2
    r = 0.45
    basis_T = BSplineBasis.from_dt_s(T=T, dt_s=dt_s, degree=3, right_unclamped=0)
    basis_half = BSplineBasis.from_dt_s(T=0.5 * T, dt_s=dt_s, degree=3, right_unclamped=right_unclamped)
    t_grid_half = np.linspace(0.0, 0.5 * T, N_half + 1)
    dt_fem = dt_s / 2.0

    bundle = create_adapted_rectangle_with_active_top_2d(
        x_bounds=(-1.2, 1.2),
        y_bounds=(-0.8, 0.0),
        gamma_x=(-1.0, 1.0),
        c_func=c_speed,
        h_scale=0.10,
        mesh_order=1,
        comm=MPI.COMM_SELF,
    )
    prob = WaveProblem(mesh=bundle.mesh, c=c_speed, pde_form=pde_form)  # type: ignore[arg-type]
    tc = TimeStepperConfig.suzuki4(dt=dt_fem, t_end=T)
    sc = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    t_c, x_c, y_c, sigma_t, sigma_x = 0.25, 0.05, -0.25, 0.08, 0.12

    def g_t(t: float) -> float:
        return math.exp(-((t - t_c) / sigma_t) ** 2) if t > 0.0 else 0.0

    def s_x(x: np.ndarray) -> np.ndarray:
        return np.exp(-((x[0] - x_c) ** 2 + (x[1] - y_c) ** 2) / (sigma_x ** 2))

    collar = build_collar_grid(
        r=r,
        c=c_speed,
        pde_form=pde_form,  # type: ignore[arg-type]
        x_coords=np.linspace(-0.7, 0.7, 29),
        y_coords=np.linspace(-0.55, 0.0, 23),
        quadrature="simpson",
        distance_fn=lambda p: exact_linear_depth_distance(p, (-1.0, 1.0), c0=1.0, slope=1.0),
    )

    with WaveSolver(prob, tc, sc) as solver:
        solver.assemble()
        adapter = WaveSolverForwardAdapter(solver)
        cs = BoundaryControlSpace.from_domain(
            bundle.mesh, solver.V, facet_tags=bundle.facet_tags, gamma_tags=1, control_degree=1
        )
        E_collar = build_point_eval_matrix(bundle.mesh, solver.V, collar.points)

        res_int = solve_interior_source(
            adapter, t_grid_half, g_t=g_t, s_x=s_x, C=cs.C, E_collar=E_collar, return_final_u=True
        )
        assert res_int.W_gamma is not None and res_int.u_final is not None

        # Ground-truth L_true on [0, T] for all spatial basis functions
        prop_true = LocalCollarPropagator.precompute(adapter, cs.C, E_collar, basis_T, r=T)
        L_true = prop_true.U_loc  # (n_xs, N_T + 1, N_p)

        s_collar = np.exp(-((collar.points[:, 0] - x_c) ** 2 + (collar.points[:, 1] - y_c) ** 2) / (sigma_x ** 2))
        F_half_vals = np.array([g_t(float(t)) for t in t_grid_half], dtype=np.float64)[:, None] * s_collar[None, :]

        b_t = assemble_mixed_blagoveshchenskii_rhs(
            F_half_vals,
            None,
            L_true,
            collar,
            cs.G_x,
            basis_half,
            T,
            quadrature="trapezoidal",
            W_gamma_weak_t=res_int.W_gamma,
        )

        rng = np.random.default_rng(19 + right_unclamped)
        tau_norm = np.linspace(0.0, 1.0, basis_half.n_ts)
        t_modes = np.column_stack([np.ones_like(tau_norm), np.cos(math.pi * tau_norm), np.sin(math.pi * tau_norm)])
        x_norm = cs.dof_coords[:, 0]
        x_modes = np.column_stack([np.ones_like(x_norm), np.cos(0.5 * math.pi * x_norm), np.sin(0.5 * math.pi * x_norm)])
        for trial in range(2):
            W = rng.standard_normal((t_modes.shape[1], x_modes.shape[1]))
            W[0, 0] += 1.5 * (1.0 if trial == 0 else -1.0)
            h_vec = (t_modes @ W @ x_modes.T).reshape(-1).astype(np.float64)
            u_h_half = adapter.run_control_to_T(h_vec, basis_half, cs.C)
            direct_ip = adapter.mass_inner_product(res_int.u_final, u_h_half)
            mixed_ip = float(np.dot(b_t, h_vec))
            rel_err = abs(direct_ip - mixed_ip) / abs(direct_ip)
            assert rel_err < 5e-3, (
                f"Mixed Blagoveshchenskii error ({pde_form}, ru={right_unclamped}): "
                f"{rel_err:.3e} (direct={direct_ip:.6e}, mixed={mixed_ip:.6e})"
            )


@pytest.mark.parametrize("pde_form", ["divergence", "non_divergence"])
def test_stage2_moving_sources_benchmark(pde_form: str) -> None:
    """Stage 2 benchmark (Paper Sec. 4.5): anti-inverse-crime Eq. (40) trace synthesis & Eq. (42) redatuming."""
    c_speed = _linear_depth_speed()
    T = 2.0
    dt_s = 0.05
    N_T = round(T / dt_s)  # 40
    N_half = N_T // 2      # 20
    r = 0.5
    gamma_x = (-2.0, 2.0)
    x_bounds_full = (-2.4, 2.4)
    y_bounds_full = (-1.0, 0.0)

    basis_rec = BSplineBasis.from_dt_s(T=T, dt_s=dt_s, degree=3, right_unclamped=0)
    grid_rec = basis_rec.recording_grid(substeps_per_spline=4)
    dt_fem_full = grid_rec.dt_r / 2.0

    curve = LineSegmentCurve((gamma_x[0], 0.0), (gamma_x[1], 0.0))
    geom_basis = GeometricBoundaryBasis.uniform(curve, n_xs=21, degree=1)
    receivers = DiscreteReceiverArray.uniform(
        curve, n_receivers=4 * geom_basis.n_panels, quadrature="gauss_panel"
    )

    # Mesh-independent collar quadrature grid covering source support and interior region of M(Gamma, r)
    collar = build_collar_grid(
        r=r,
        c=c_speed,
        pde_form=pde_form,  # type: ignore[arg-type]
        x_coords=np.linspace(-1.2, 1.2, 17),
        y_coords=np.linspace(-0.56, -0.02, 13),
        quadrature="trapezoidal",
        distance_fn=lambda p: exact_linear_depth_distance(p, gamma_x, c0=1.0, slope=1.0),
    )

    bundle_full = create_adapted_rectangle_with_active_top_2d(
        x_bounds=x_bounds_full,
        y_bounds=y_bounds_full,
        gamma_x=gamma_x,
        c_func=c_speed,
        h_scale=0.15,
        mesh_order=1,
        comm=MPI.COMM_SELF,
    )
    prob_full = WaveProblem(mesh=bundle_full.mesh, c=c_speed, pde_form=pde_form)  # type: ignore[arg-type]
    tc_full = TimeStepperConfig.suzuki4(dt=dt_fem_full, t_end=2.0 * T, n_steps=(grid_rec.n_tr - 1) * 2)
    sc_full = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    # Independent truncated local collar mesh strictly above bottom reflector y = -1.0
    bundle_loc = create_local_rectangle_collar_mesh(
        x_bounds_full=x_bounds_full,
        y_bounds_full=y_bounds_full,
        gamma_x=gamma_x,
        r=r,
        c_func=c_speed,
        h_scale=0.17,
        y_loc=-0.82,
        slope_linear=1.0,
        mesh_order=1,
        comm=MPI.COMM_SELF,
    )
    dt_fem_loc = dt_s / 3.0
    prob_loc = WaveProblem(mesh=bundle_loc.mesh, c=c_speed, pde_form=pde_form)  # type: ignore[arg-type]
    tc_loc = TimeStepperConfig.suzuki4(dt=dt_fem_loc, t_end=r + dt_s)
    sc_loc = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    # Separable Gaussian interior source inside M(Gamma, r) centered at (0, -0.25)
    t_c, x_c, y_c, sigma_t, sigma_x = 0.15, 0.0, -0.25, 0.08, 0.14

    def g_t(t: float) -> float:
        return math.exp(-((t - t_c) / sigma_t) ** 2) if t > 0.0 else 0.0

    def s_x(x: np.ndarray) -> np.ndarray:
        return np.exp(-((x[0] - x_c) ** 2 + (x[1] - y_c) ** 2) / (sigma_x ** 2))

    with WaveSolver(prob_full, tc_full, sc_full) as s_full, WaveSolver(prob_loc, tc_loc, sc_loc) as s_loc:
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
            basis_rec, grid_rec, runner=ad_full, control_space=acq_full, n_workers=1
        )

        # Full-horizon K_tilde^T and sub-horizon K_tilde^{T/2} from the SAME [0, 2T] TraceDataset
        basis_T = dataset.basis
        grid_T = dataset.grid
        conn_T = assemble_connecting_matrix(dataset.D, basis_T, grid_T, quadrature="simpson")
        G_T = build_spacetime_gram(basis_T.gram_matrix(), geom_basis.G_x)
        active_idx_T = compute_support_mask(basis_T, geom_basis, r)

        conn_half, basis_half, _ = assemble_subhorizon_connecting_matrix(
            dataset, T_sub=0.5 * T, right_unclamped=0, quadrature="simpson"
        )
        G_half = build_spacetime_gram(basis_half.gram_matrix(), geom_basis.G_x)
        active_idx_half = compute_support_mask(basis_half, geom_basis, r)

        # Local propagator on independent truncated Omega_loc
        C_loc = assemble_geometric_source_matrix(
            bundle_loc.mesh, s_loc.V, geom_basis, facet_tags=bundle_loc.facet_tags, gamma_tags=1
        )
        E_loc = build_point_eval_matrix(bundle_loc.mesh, s_loc.V, collar.points)
        local_prop = LocalCollarPropagator.precompute(ad_loc, C_loc, E_loc, basis_T, r=r)

        # Step 1: Build moving receivers operator L_tensor
        alpha_L = 1e-4
        L_tensor = build_moving_receivers_operator(
            conn_T.K_tilde,
            G_T,
            active_idx_T,
            local_prop,
            alpha_L,
            basis_T=basis_T,
            use_exact_local_for_early_times=True,
        )

        # Validation oracle: full-domain interior-source forward solve on [0, T]
        t_grid_T = np.linspace(0.0, T, N_T + 1)
        E_full = build_point_eval_matrix(bundle_full.mesh, s_full.V, collar.points)
        oracle_res = solve_interior_source(
            ad_full,
            t_grid_T,
            g_t=g_t,
            s_x=s_x,
            C=acq_full.C_rec,
            E_collar=E_full,
            return_final_u=False,
        )
        assert oracle_res.W_gamma is not None and oracle_res.W_collar is not None

        # Sample F on (t_grid_T, collar.points)
        s_collar = np.exp(-((collar.points[:, 0] - x_c) ** 2 + (collar.points[:, 1] - y_c) ** 2) / (sigma_x ** 2))
        F_vals = np.array([g_t(float(t)) for t in t_grid_T], dtype=np.float64)[:, None] * s_collar[None, :]

        # Step 2a: Synthesize boundary trace w^F|_{[0, T] x Gamma} via Eq. (40)
        W_spatial_F, _ = synthesize_boundary_trace(
            F_vals, L_tensor, collar, geom_basis.G_x, basis_T, quadrature="trapezoidal"
        )
        W_gamma_syn = geom_basis.G_x @ W_spatial_F.T  # (n_xs, N_T + 1)

        # Compare synthesized vs oracle boundary trace on [0, T/2] and [0, T - 4*dt_s]
        for end_idx, max_err, label in [
            (N_half + 1, 0.12, "[0, T/2]"),
            (N_T - 4, 0.20, "[0, T-4*dt_s]"),
        ]:
            syn_sl = W_gamma_syn[:, :end_idx]
            ref_sl = oracle_res.W_gamma[:, :end_idx]
            tr_err = np.linalg.norm(syn_sl - ref_sl) / np.linalg.norm(ref_sl)
            tr_corr = float(np.sum(syn_sl * ref_sl)) / (
                float(np.linalg.norm(syn_sl)) * float(np.linalg.norm(ref_sl))
            )
            assert tr_err < max_err, f"Eq. (40) trace error on {label} ({pde_form}): {tr_err:.3e}"
            assert tr_corr > 0.96, f"Eq. (40) trace corr on {label} ({pde_form}): {tr_corr:.4f}"

        # Step 2b & 2c: Reconstruct redatumed interior wavefield w^F(t, p_k) for t in [0, T/2]
        alpha_src = 1e-4
        fac_half = factor_collar_system(conn_half.K_tilde, G_half, active_idx_half, alpha_src)

        eval_times = [0.35, 0.50, 0.75, 1.00]
        rel_errs: dict[float, float] = {}
        corrs: dict[float, float] = {}
        for t_eval in eval_times:
            l_idx = round(t_eval / dt_s)
            w_rec, _ = move_source_snapshot(
                F_vals,
                l_idx,
                L_tensor,
                collar,
                conn_half.K_tilde,
                G_half,
                geom_basis.G_x,
                active_idx_half,
                local_prop,
                alpha_src,
                basis_T=basis_T,
                basis_half=basis_half,
                factor_half=fac_half,
                W_spatial_F=W_spatial_F,
            )
            w_ref = oracle_res.W_collar[:, l_idx]
            rel_errs[t_eval] = collar.norm(w_rec - w_ref) / collar.norm(w_ref)
            corrs[t_eval] = collar.inner_product(w_rec, w_ref) / (
                collar.norm(w_rec) * collar.norm(w_ref)
            )

        for t_eval in eval_times:
            assert rel_errs[t_eval] < 0.30, (
                f"Stage 2 moving sources rel_err too large at t={t_eval} ({pde_form}): "
                f"{rel_errs[t_eval]:.3e} (all={rel_errs})"
            )
            assert corrs[t_eval] > 0.94, (
                f"Stage 2 moving sources corr too low at t={t_eval} ({pde_form}): "
                f"{corrs[t_eval]:.4f} (all={corrs})"
            )

        # Verify direct Eq. (40) synthesis on F_t agrees with shifted W_spatial_F
        l_chk = round(0.75 / dt_s)
        w_cached, _ = move_source_snapshot(
            F_vals, l_chk, L_tensor, collar, conn_half.K_tilde, G_half, geom_basis.G_x,
            active_idx_half, local_prop, alpha_src, basis_T=basis_T, basis_half=basis_half,
            factor_half=fac_half, W_spatial_F=W_spatial_F,
        )
        w_direct, _ = move_source_snapshot(
            F_vals, l_chk, L_tensor, collar, conn_half.K_tilde, G_half, geom_basis.G_x,
            active_idx_half, local_prop, alpha_src, basis_T=basis_T, basis_half=basis_half,
            factor_half=fac_half, W_spatial_F=None,
        )
        diff_rel = collar.norm(w_cached - w_direct) / collar.norm(w_direct)
        assert diff_rel < 0.05, f"Cached vs direct Eq. (40) shift mismatch ({pde_form}): {diff_rel:.3e}"


def test_memory_lean_step2_primitives() -> None:
    """Verify pre-sliced K_act_full L_tensor, sub-horizon collar blocks, and G_LF fast path match dense paths to machine precision."""
    import scipy.sparse as sp
    from bcm.forward import TraceDataset

    rng = np.random.default_rng(12345)
    T = 2.0
    dt_s = 0.1
    r = 0.4
    n_xs = 6
    n_p = 15

    basis_T = BSplineBasis.from_dt_s(T=T, dt_s=dt_s, degree=3, right_unclamped=0)
    grid_T = basis_T.recording_grid(substeps_per_spline=2)
    n_T = basis_T.n_intervals
    n_ts = basis_T.n_ts

    # Synthetic symmetric causal response tensor D(t)
    raw = rng.standard_normal((n_xs, n_xs, grid_T.n_tr))
    D = 0.5 * (raw + raw.transpose(1, 0, 2))
    D[:, :, 0] = 0.0
    dataset = TraceDataset(
        D=D,
        T=T,
        n_ts=n_ts,
        dt_s=dt_s,
        dt_r=grid_T.dt_r,
        substeps_per_spline=2,
        G_x=sp.eye(n_xs, format="csc"),
        b_x=np.ones(n_xs, dtype=np.float64),
        dof_coords=np.zeros((n_xs, 3), dtype=np.float64),
        spline_degree=3,
        right_unclamped=0,
    )

    # Full dense vs memory-lean active collar blocks at T and T/2
    conn_T = assemble_connecting_matrix(D, basis_T, grid_T, quadrature="simpson")
    # Make strictly SPD for clean factorization tests
    n_full = n_ts * n_xs
    K_full = conn_T.K_tilde + 5.0 * np.eye(n_full)

    active_t_T = np.flatnonzero(basis_T.knots >= (T - r) - 1e-12 * dt_s)
    K_act_T, K_act_full_T, active_idx_T = assemble_collar_connecting_blocks(
        D, basis_T, grid_T, active_t_T, quadrature="simpson"
    )
    assert np.allclose(K_act_full_T, conn_T.K_tilde[active_idx_T, :], atol=1e-13, rtol=1e-13)
    assert np.allclose(K_act_T, conn_T.K_tilde[np.ix_(active_idx_T, active_idx_T)], atol=1e-13, rtol=1e-13)

    # Sub-horizon T/2 collar blocks vs full sub-horizon connecting matrix
    conn_half, basis_half_ref, _ = assemble_subhorizon_connecting_matrix(
        dataset, T_sub=0.5 * T, right_unclamped=0, quadrature="simpson"
    )
    K_act_h, K_act_full_h, active_idx_h, basis_half, _ = assemble_subhorizon_collar_connecting_blocks(
        dataset, T_sub=0.5 * T, r=r, right_unclamped=0, quadrature="simpson"
    )
    assert basis_half.n_ts == basis_half_ref.n_ts
    assert np.allclose(K_act_full_h, conn_half.K_tilde[active_idx_h, :], atol=1e-13, rtol=1e-13)
    assert np.allclose(K_act_h, conn_half.K_tilde[np.ix_(active_idx_h, active_idx_h)], atol=1e-13, rtol=1e-13)

    # Shift both K_full and K_act_full_T by the same +5*I so both are SPD
    K_act_full_spd = K_act_full_T.copy()
    K_act_full_spd[np.arange(active_idx_T.size), active_idx_T] += 5.0
    K_act_spd = K_act_T + 5.0 * np.eye(active_idx_T.size)

    G_x = np.eye(n_xs)
    G_T = build_spacetime_gram(basis_T.gram_matrix(), G_x)
    G_half = build_spacetime_gram(basis_half.gram_matrix(), G_x)

    n_r = round(r / dt_s)
    U_loc = rng.standard_normal((n_xs, n_r + 1, n_p))
    U_loc[:, 0, :] = 0.0
    local_prop = LocalCollarPropagator(
        U_loc=U_loc,
        dt_s=dt_s,
        r=r,
        basis_degree=3,
        times=np.arange(n_r + 1, dtype=np.float64) * dt_s,
    )

    alpha = 1e-2
    L_dense = build_moving_receivers_operator(
        K_full, G_T, active_idx_T, local_prop, alpha,
        basis_T=basis_T, use_exact_local_for_early_times=True, chunk_size=7,
    )
    L_lean_nofac = build_moving_receivers_operator(
        K_act_full_spd, G_T, active_idx_T, local_prop, alpha,
        basis_T=basis_T, use_exact_local_for_early_times=True, chunk_size=3,
    )
    fac_lean = factor_collar_system(K_act_spd, G_T, active_idx_T, alpha, n_full=n_full)
    L_lean_fac = build_moving_receivers_operator(
        K_act_full_spd, G_T, active_idx_T, local_prop, alpha,
        basis_T=basis_T, factor=fac_lean, use_exact_local_for_early_times=True, chunk_size=5,
    )
    assert np.allclose(L_lean_nofac, L_dense, atol=1e-13, rtol=1e-13)
    assert np.allclose(L_lean_fac, L_dense, atol=1e-13, rtol=1e-13)

    # Verify G_LF fast path matches direct path in assemble_mixed_blagoveshchenskii_rhs & move_source_snapshot
    xs_c = np.linspace(0.0, 1.0, 5)
    ys_c = np.linspace(-0.3, -0.1, 3)
    collar = build_collar_grid(r=r, c=1.0, x_coords=xs_c, y_coords=ys_c, quadrature="trapezoidal")
    assert collar.n_points == n_p

    F_vals = np.zeros((n_T + 1, n_p), dtype=np.float64)
    F_vals[1:6, :] = rng.standard_normal((5, n_p))
    W_spatial_F, _ = synthesize_boundary_trace(F_vals, L_dense, collar, G_x, basis_T)

    N_half = basis_half.n_intervals
    G_LF = precompute_source_L_correlations(F_vals, L_dense, collar, n_time=N_half)

    K_act_h_spd = K_act_h + 5.0 * np.eye(active_idx_h.size)
    K_half_spd = conn_half.K_tilde + 5.0 * np.eye(basis_half.n_ts * n_xs)
    fac_half_lean = factor_collar_system(K_act_h_spd, G_half, active_idx_h, alpha, n_full=basis_half.n_ts * n_xs)

    for l_idx in (1, 3, 6, N_half):
        shift = N_half - l_idx
        F_t = shift_source_snapshots(F_vals, shift)
        W_t = shift_source_snapshots(W_spatial_F, shift)
        b_direct = assemble_mixed_blagoveshchenskii_rhs(
            F_t, W_t, L_dense, collar, G_x, basis_half, T, quadrature="trapezoidal"
        )
        b_fast = assemble_mixed_blagoveshchenskii_rhs(
            F_t, W_t, L_dense, collar, G_x, basis_half, T, quadrature="trapezoidal",
            G_LF=G_LF, G_LF_shift=shift,
        )
        assert np.allclose(b_fast, b_direct, atol=1e-13, rtol=1e-13)

        w_direct, h_direct = move_source_snapshot(
            F_vals, l_idx, L_dense, collar, K_half_spd, G_half, G_x, active_idx_h,
            local_prop, alpha, basis_T=basis_T, basis_half=basis_half,
            W_spatial_F=W_spatial_F,
        )
        w_fast, h_fast = move_source_snapshot(
            F_vals, l_idx, L_dense, collar, K_act_h_spd, G_half, G_x, active_idx_h,
            local_prop, alpha, basis_T=basis_T, basis_half=basis_half,
            factor_half=fac_half_lean, W_spatial_F=W_spatial_F, G_LF=G_LF,
        )
        assert np.allclose(w_fast, w_direct, atol=1e-13, rtol=1e-13)
        assert np.allclose(h_fast, h_direct, atol=1e-13, rtol=1e-13)
