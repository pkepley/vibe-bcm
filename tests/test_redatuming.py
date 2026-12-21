"""Staged verification tests for two-stage exact redatuming (arXiv:1612.02383)."""

from __future__ import annotations

import math

from dolfinx import fem
from mpi4py import MPI
import numpy as np
import pytest

from bcm.boundary_basis import GeometricBoundaryBasis, LineSegmentCurve
from bcm.connecting import assemble_subhorizon_connecting_matrix
from bcm.control import compute_support_mask
from bcm.forward import (
    WaveSolverForwardAdapter,
    record_response_tensor,
    solve_interior_source,
)
from bcm.geometries import AffineGaussianSpeed, create_adapted_rectangle_with_active_top_2d
from bcm.redatuming import (
    LocalCollarPropagator,
    build_collar_grid,
    build_point_eval_matrix,
    create_local_rectangle_collar_mesh,
    exact_linear_depth_distance,
)
from bcm.spatial import BoundaryControlSpace, assemble_geometric_source_matrix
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
