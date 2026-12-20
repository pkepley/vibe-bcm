"""Staged verification tests for KKLO artificial point source focusing (src/bcm/focusing/)."""

from __future__ import annotations

import math

from mpi4py import MPI
import numpy as np
import pytest
import scipy.linalg

from bcm.connecting import assemble_connecting_matrix
from bcm.control import build_spacetime_gram, build_volume_rhs
from bcm.focusing import (
    apply_cross_connecting_rhs,
    assemble_cross_connecting_matrix,
    assemble_energy_matrix,
    assemble_focusing_gram,
    build_focusing_temporal_space,
    build_metric_free_cap_indices,
    solve_focusing_source,
    synthesize_boundary_response,
)
from bcm.forward import WaveSolverForwardAdapter, record_response_tensor
from bcm.noise import inject_trace_noise
from bcm.spatial import BoundaryControlSpace
from bcm.temporal import CubicBSplineBasis
from bcm.validation import check_generalized_spectrum
from wave_solver.config import SolverConfig, TimeStepperConfig
from wave_solver.meshing import create_adapted_disk_2d
from wave_solver.solver import WaveSolver
from wave_solver.sources import WaveProblem


def _smooth_random_control(
    rng: np.random.Generator,
    basis: CubicBSplineBasis,
    cs: BoundaryControlSpace,
) -> np.ndarray:
    """Construct a smooth random space-time control vector in V_h (for tight quadrature checks)."""
    n_ts = basis.n_ts
    n_xs = cs.n_xs
    tau_norm = np.linspace(0.0, 1.0, n_ts, dtype=np.float64)
    t_modes = np.column_stack(
        [
            np.sin(np.pi * tau_norm),
            np.sin(2.0 * np.pi * tau_norm),
            np.sin(3.0 * np.pi * tau_norm),
            np.ones(n_ts, dtype=np.float64),
        ]
    )
    coords = cs.dof_coords[:n_xs, :2]
    ang = np.arctan2(coords[:, 1], coords[:, 0])
    x_modes = np.column_stack(
        [
            np.ones(n_xs, dtype=np.float64),
            np.cos(ang),
            np.sin(ang),
            np.cos(2.0 * ang),
            np.sin(2.0 * ang),
        ]
    )
    W = rng.standard_normal((t_modes.shape[1], x_modes.shape[1]))
    return (t_modes @ W @ x_modes.T).reshape(-1).astype(np.float64)


def _make_disk_fixture(
    *,
    T: float,
    n_ts: int,
    substeps: int,
    h_scale: float,
    pde_form: str = "divergence",
    c: object = 1.0,
    substeps_per_record: int = 2,
):
    basis = CubicBSplineBasis(T=T, n_ts=n_ts)
    grid = basis.recording_grid(substeps_per_spline=substeps)
    dt_fem = grid.dt_r / float(substeps_per_record)

    bundle = create_adapted_disk_2d(h_scale=h_scale, mesh_order=2, comm=MPI.COMM_SELF)
    problem = WaveProblem(mesh=bundle.mesh, c=c, pde_form=pde_form)
    time_cfg = TimeStepperConfig.suzuki4(
        dt=dt_fem, t_end=2.0 * T, n_steps=(grid.n_tr - 1) * substeps_per_record
    )
    solver_cfg = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)
    solver = WaveSolver(problem, time_cfg, solver_cfg)
    solver.assemble()
    cs = BoundaryControlSpace.from_domain(
        bundle.mesh,
        solver.V,
        facet_tags=bundle.facet_tags,
        gamma_tags=1,
        control_degree=1,
    )
    adapter = WaveSolverForwardAdapter(solver)
    dataset = record_response_tensor(basis, grid, runner=adapter, control_space=cs, n_workers=1)
    return adapter, cs, basis, grid, dataset


@pytest.fixture(scope="module")
def operator_disk_fixtures():
    """Small curved P2 disk fixtures for both PDE modes (used by Tests 2 & 3)."""
    c_var = lambda x: 1.0 + 0.18 * x[0] - 0.10 * x[1]
    div_fx = _make_disk_fixture(
        T=1.0, n_ts=10, substeps=8, h_scale=0.28, pde_form="divergence", c=1.0
    )
    nondiv_fx = _make_disk_fixture(
        T=1.0, n_ts=10, substeps=8, h_scale=0.28, pde_form="non_divergence", c=c_var
    )
    yield {"divergence": div_fx, "non_divergence": nondiv_fx}
    div_fx[0].close()
    nondiv_fx[0].close()


@pytest.fixture(scope="module")
def focusing_disk_fixture():
    """Unit-disk c=1, T=2.1 (> 2R exact controllability horizon) fixture shared by Tests 4 & 5."""
    fx = _make_disk_fixture(
        T=2.1,
        n_ts=39,
        substeps=6,
        h_scale=0.18,
        pde_form="divergence",
        c=1.0,
        substeps_per_record=1,
    )
    yield fx
    fx[0].close()


# ---------------------------------------------------------------------------
# Test 1: Temporal H_0^1 space boundary values & exact stiffness matrix
# ---------------------------------------------------------------------------
def test_focusing_temporal_space_boundary_values_and_stiffness() -> None:
    T = 1.2
    basis = CubicBSplineBasis(T=T, n_ts=33)
    grid = basis.recording_grid(substeps_per_spline=8)
    tspace = build_focusing_temporal_space(basis, grid)

    # All shifted cubic B-splines vanish at t=0 and t=T
    assert tspace.is_full_space
    assert tspace.n_t_y == basis.n_ts
    bdy = basis.eval_matrix(np.array([0.0, T], dtype=np.float64))
    assert float(np.max(np.abs(bdy[tspace.interior_t_indices]))) <= 1e-12

    # Exact closed-form S_t_y matches high-order Gauss-Legendre on knot spans to machine precision
    S_dense = tspace.S_t_y.toarray()
    assert np.allclose(S_dense, S_dense.T, atol=1e-14)
    eigs = scipy.linalg.eigvalsh(S_dense)
    assert float(eigs[0]) > 0.0

    gp, gw = np.polynomial.legendre.leggauss(4)
    S_quad = np.zeros((basis.n_ts, basis.n_ts), dtype=np.float64)
    for k in range(basis.n_intervals):
        t_q = (k + 0.5 * (gp + 1.0)) * basis.dt_s
        w_q = 0.5 * gw * basis.dt_s
        dpsi = basis.eval_derivative_matrix(t_q)  # (n_ts, 4)
        S_quad += (dpsi * w_q[None, :]) @ dpsi.T
    assert np.allclose(S_dense, S_quad, rtol=1e-13, atol=1e-13)

    # Project g(t) = sin^3(pi * t / T) (vanishes to C^2 at 0, T like CubicBSplineBasis)
    # onto Y_h and verify c^T S_t_y c matches int_0^T (g'(t))^2 dt = 9 pi^2 / (16 T)
    gp6, gw6 = np.polynomial.legendre.leggauss(6)
    rhs = np.zeros(basis.n_ts, dtype=np.float64)
    for k in range(basis.n_intervals):
        t_q = (k + 0.5 * (gp6 + 1.0)) * basis.dt_s
        w_q = 0.5 * gw6 * basis.dt_s
        g_q = np.sin(math.pi * t_q / T) ** 3
        rhs += basis.eval_matrix(t_q) @ (w_q * g_q)
    c = np.linalg.solve(tspace.G_t_y.toarray(), rhs)
    h1_semi_num = float(c @ (tspace.S_t_y @ c))
    h1_semi_exact = 9.0 * (math.pi ** 2) / (16.0 * T)
    assert abs(h1_semi_num - h1_semi_exact) / h1_semi_exact < 1e-4


# ---------------------------------------------------------------------------
# Test 2: Energy identity against forward solver (both PDE modes)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("pde_form", ["divergence", "non_divergence"])
def test_energy_identity_against_forward_solver(operator_disk_fixtures, pde_form: str) -> None:
    adapter, cs, basis, grid, dataset = operator_disk_fixtures[pde_form]
    tspace = build_focusing_temporal_space(basis, grid)
    E_tilde = assemble_energy_matrix(dataset.D, basis, grid, tspace=tspace, quadrature="simpson")

    # Symmetry & numerical PSD check
    norm_E = float(np.linalg.norm(E_tilde, ord="fro"))
    assert float(np.linalg.norm(E_tilde - E_tilde.T, ord="fro")) / norm_E < 1e-14
    eigs = scipy.linalg.eigvalsh(E_tilde)
    assert float(eigs[-1]) > 0.0
    assert float(eigs[0]) > -1e-5 * float(eigs[-1])

    # Compare a^T E_tilde a vs exact discrete FEM energy v^T M v + u^T K u
    rng = np.random.default_rng(42)
    a_vec = _smooth_random_control(rng, basis, cs)
    u_T, v_T = adapter.run_control_to_T(a_vec, basis, cs.C, grid=grid, return_velocity=True)
    e_fem = adapter.energy_inner_product(u_T, v_T)
    e_bc = float(a_vec @ (E_tilde @ a_vec))

    # Also verify energy_inner_product == 2 * WaveSolver.compute_energy()
    assert abs(e_fem - 2.0 * adapter.solver.compute_energy()) / e_fem < 1e-13

    rel_err = abs(e_bc - e_fem) / e_fem
    assert rel_err < 1e-3, f"pde_form={pde_form}: E_bc={e_bc:.6e}, E_fem={e_fem:.6e}, rel_err={rel_err:.3e}"


# ---------------------------------------------------------------------------
# Test 3: Cross-Blagoveshchenskii identity & matrix-free RHS equivalence
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("pde_form", ["divergence", "non_divergence"])
def test_cross_blagoveshchenskii_identity_and_matrix_free_equivalence(
    operator_disk_fixtures, pde_form: str
) -> None:
    adapter, cs, basis, grid, dataset = operator_disk_fixtures[pde_form]
    tspace = build_focusing_temporal_space(basis, grid)

    K_dt = assemble_cross_connecting_matrix(
        dataset.D, basis, grid, tspace=tspace, quadrature="simpson"
    )

    rng = np.random.default_rng(123)
    a_vec = _smooth_random_control(rng, basis, cs)
    h_vec = _smooth_random_control(rng, basis, cs)

    # Matrix-free equivalence to machine precision
    r_dense = K_dt @ h_vec
    r_free = apply_cross_connecting_rhs(
        dataset.D, h_vec, basis, grid, tspace=tspace, quadrature="simpson"
    )
    assert np.allclose(r_dense, r_free, rtol=1e-12, atol=1e-12)

    # Compare a^T K_dt h against forward <d_t u^a(T), u^h(T)>_{M_h}
    _, v_a = adapter.run_control_to_T(a_vec, basis, cs.C, grid=grid, return_velocity=True)
    u_h = adapter.run_control_to_T(h_vec, basis, cs.C, grid=grid, return_velocity=False)
    ip_fem = adapter.mass_inner_product(v_a, u_h)
    ip_bc = float(a_vec @ r_dense)

    norm_va = math.sqrt(max(0.0, adapter.mass_inner_product(v_a, v_a)))
    norm_uh = math.sqrt(max(0.0, adapter.mass_inner_product(u_h, u_h)))
    rel_err = abs(ip_bc - ip_fem) / (norm_va * norm_uh)
    assert rel_err < 1e-3, f"pde_form={pde_form}: ip_bc={ip_bc:.6e}, ip_fem={ip_fem:.6e}, rel_err={rel_err:.3e}"


# ---------------------------------------------------------------------------
# Test 4: Constant-disk focusing & Green's function virtual arrivals
# ---------------------------------------------------------------------------
def test_constant_disk_focusing_and_greens_function_arrivals(focusing_disk_fixture) -> None:
    adapter, cs, basis, grid, dataset = focusing_disk_fixture
    T = basis.T
    z_hat = np.array([1.0, 0.0], dtype=np.float64)
    t_hat = 0.4
    x_hat = np.array([1.0 - t_hat, 0.0], dtype=np.float64)

    tspace = build_focusing_temporal_space(basis, grid)
    conn = assemble_connecting_matrix(dataset.D, basis, grid, quadrature="simpson")
    G_full = build_spacetime_gram(basis.gram_matrix(), cs.G_x)
    b_one = build_volume_rhs(basis, cs.b_x)
    E_tilde = assemble_energy_matrix(dataset.D, basis, grid, tspace=tspace, quadrature="simpson")
    G_Y = assemble_focusing_gram(tspace, cs.G_x)

    active_1, active_2 = build_metric_free_cap_indices(
        basis,
        cs,
        z_hat=z_hat,
        t_hat=t_hat,
        h_time=2.0 * basis.dt_s,
        gamma_radius=0.18,
        cap_alignment="kklo",
    )
    res = solve_focusing_source(
        conn.K_tilde,
        G_full,
        b_one,
        E_tilde,
        G_Y,
        tspace,
        dataset.D,
        basis,
        grid,
        cs.b_x,
        active_1,
        active_2,
        alpha=1e-3,
        beta=1e-4,
        solver="cg",
        preconditioner="gram_lu",
    )

    assert res.stage1_info["converged_1"] and res.stage1_info["converged_2"]
    assert res.stage2_info["converged"]

    # 1. Volume consistency between Stage 1 and Stage 2
    assert res.vol_stage1 > 0.0
    assert abs(res.vol_stage2 - res.vol_stage1) / res.vol_stage1 < 0.15

    # 2. Replay forward to t = T and check focusing quality
    u_T, v_T = adapter.run_control_to_T(res.f_full, basis, cs.C, grid=grid, return_velocity=True)
    u_h1 = math.sqrt(
        adapter.mass_inner_product(u_T, u_T) + adapter.stiffness_inner_product(u_T, u_T)
    )
    v_l2 = math.sqrt(adapter.mass_inner_product(v_T, v_T))
    assert u_h1 / v_l2 < 0.25, f"Focusing ratio ||u||_H1 / ||v||_L2 = {u_h1 / v_l2:.3f} >= 0.25"

    # Spatial maximum of |d_t u^f(T, x)| lies near x_hat = (0.6, 0)
    n_owned = adapter.solver.V.dofmap.index_map.size_local
    dof_xy = adapter.solver.V.tabulate_dof_coordinates()[:n_owned, :2]
    peak_xy = dof_xy[int(np.argmax(np.abs(v_T)))]
    peak_dist = float(np.linalg.norm(peak_xy - x_hat))
    assert peak_dist < 0.12, f"Peak of |du/dt(T)| at {peak_xy} is {peak_dist:.3f} from x_hat={x_hat}"

    # 3. Virtual seismogram for t > T synthesized purely from D (no forward solve)
    # For a positive velocity impulse d_t u(T) ~ +delta_{x_hat}, the 2D Green's function
    # G(y, t) * 1_{Omega_k} > 0 ramps from T + d - r_cap to a peak at T + d + r_cap;
    # the rising half-maximum of the first positive pulse lands directly on T + d(y, x_c).
    u_bdy = synthesize_boundary_response(dataset.D, res.f_full, grid, G_x=cs.G_x)
    t_post_mask = grid.times > T + 0.05
    t_post = grid.times[t_post_mask]
    u_post = u_bdy[:, t_post_mask]

    bdy_xy = cs.dof_coords[: cs.n_xs, :2]
    d_exact_hat = np.linalg.norm(bdy_xy - x_hat[None, :], axis=1)
    d_exact_peak = np.linalg.norm(bdy_xy - peak_xy[None, :], axis=1)

    t_direct_arr = np.empty(cs.n_xs, dtype=np.float64)
    for k in range(cs.n_xs):
        sig = u_post[k]
        thr = 0.25 * float(np.max(sig))
        is_loc_max = np.zeros(sig.size, dtype=bool)
        is_loc_max[1:-1] = (sig[1:-1] >= sig[:-2]) & (sig[1:-1] >= sig[2:]) & (sig[1:-1] >= thr)
        peaks_k = np.flatnonzero(is_loc_max)
        idx_pk = int(peaks_k[0]) if peaks_k.size > 0 else int(np.argmax(sig))
        half_pk = 0.5 * float(sig[idx_pk])
        idx_half = idx_pk
        while idx_half > 0 and sig[idx_half] > half_pk:
            idx_half -= 1
        t_direct_arr[k] = t_post[idx_half]

    med_err_hat = float(np.median(np.abs(t_direct_arr - (T + d_exact_hat))))
    p90_err_hat = float(np.percentile(np.abs(t_direct_arr - (T + d_exact_hat)), 90))
    med_err_peak = float(np.median(np.abs(t_direct_arr - (T + d_exact_peak))))
    assert med_err_hat < 0.08, f"Median virtual arrival error vs x_hat: {med_err_hat:.3f} >= 0.08"
    assert p90_err_hat < 0.18, f"90th-pct virtual arrival error vs x_hat: {p90_err_hat:.3f} >= 0.18"
    assert med_err_peak < 0.08, f"Median virtual arrival error vs peak_xy: {med_err_peak:.3f} >= 0.08"


# ---------------------------------------------------------------------------
# Test 5: Noise robustness smoke test
# ---------------------------------------------------------------------------
def test_noise_robustness_smoke(focusing_disk_fixture) -> None:
    adapter, cs, basis, grid, dataset = focusing_disk_fixture
    z_hat = np.array([1.0, 0.0], dtype=np.float64)
    t_hat = 0.4
    x_hat = np.array([1.0 - t_hat, 0.0], dtype=np.float64)

    D_noisy = inject_trace_noise(dataset.D, noise_level_rel=1e-3, seed=7).D_noisy
    tspace = build_focusing_temporal_space(basis, grid)
    conn = assemble_connecting_matrix(D_noisy, basis, grid, quadrature="simpson")
    G_full = build_spacetime_gram(basis.gram_matrix(), cs.G_x)
    b_one = build_volume_rhs(basis, cs.b_x)
    E_tilde = assemble_energy_matrix(D_noisy, basis, grid, tspace=tspace, quadrature="simpson")
    G_Y = assemble_focusing_gram(tspace, cs.G_x)

    spec_noisy = check_generalized_spectrum(
        E_tilde + conn.K_tilde, G_Y, dense_eig_threshold=2000
    )
    beta_use = max(1e-4, 1.5 * spec_noisy.spd_alpha_floor)

    active_1, active_2 = build_metric_free_cap_indices(
        basis,
        cs,
        z_hat=z_hat,
        t_hat=t_hat,
        h_time=2.0 * basis.dt_s,
        gamma_radius=0.18,
        cap_alignment="kklo",
    )
    res = solve_focusing_source(
        conn.K_tilde,
        G_full,
        b_one,
        E_tilde,
        G_Y,
        tspace,
        D_noisy,
        basis,
        grid,
        cs.b_x,
        active_1,
        active_2,
        alpha=1e-3,
        beta=beta_use,
        solver="cg",
        preconditioner="gram_lu",
    )

    assert res.stage1_info["converged_1"] and res.stage1_info["converged_2"]
    assert res.stage2_info["converged"]
    assert res.vol_stage1 > 0.0

    _, v_T = adapter.run_control_to_T(res.f_full, basis, cs.C, grid=grid, return_velocity=True)
    n_owned = adapter.solver.V.dofmap.index_map.size_local
    dof_xy = adapter.solver.V.tabulate_dof_coordinates()[:n_owned, :2]
    peak_xy = dof_xy[int(np.argmax(np.abs(v_T)))]
    peak_dist = float(np.linalg.norm(peak_xy - x_hat))
    assert peak_dist < 0.15, f"Noisy peak at {peak_xy} is {peak_dist:.3f} from x_hat={x_hat}"
