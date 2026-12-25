"""Forward Dirichlet wave-solve accuracy assessment and Stage-0 temporal resolution suite.

Part A — Exact Forward Dirichlet Wave-Solve Accuracy:
  1. Exact causal Gaussian plane wave (F = 0, u0 = v0 = 0) on a curved P2 unit disk,
     measuring interior L2/H1 errors and consistent boundary normal-flux (d_nu u) errors
     across integrators (newmark_half, CN, yoshida4, suzuki4, yoshida6, rk4) and comparing
     strong block lifting vs. Symmetric Nitsche.
  2. Separable heterogeneous variable-speed Dirichlet MMS (make_two_lens_speed(), both
     non_divergence and divergence forms) verifying optimal P2 spatial convergence and
     comparing lifting vs. Nitsche interior and boundary-flux accuracy.

Part B — BCM Forward Operator & Temporal Resolution Fidelity (Spec §5.2):
  3. Integrator & B-spline degree convergence matrix (N-to-D and D-to-N on curved P2
     two-lens disk, non_divergence): reciprocity, Blagoveshchenskii, harmonic functionals,
     and K_tilde negative-eigenvalue floor.
  4. D-to-N consistent-mass reciprocity convergence order (O(dt^2) CN vs. O(dt^4) suzuki4).
  5. Clamped vs. right-unclamped quadrature fidelity (auto trapezoidal vs. even-r Simpson).
  6. Non-commensurate IC-1 stepping (dt_s / dt_fem = 13.7, degree=5, suzuki4, CubicSpline).
  7. Lumped-mass explicit RK4 D-to-N sanity (machine-precision reciprocity).
"""

from __future__ import annotations

from functools import partial
import math
import warnings

from dolfinx import fem
from dolfinx.fem import petsc as fem_petsc
from mpi4py import MPI
import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import ufl
from ufl.algorithms import expand_derivatives

from bcm import (
    BSplineBasis,
    WaveSolverWorkerFactory,
    assemble_connecting_matrix,
    build_harmonic_functionals,
    check_blagoveshchenskii_identity,
    check_connecting_matrix_spectrum,
    check_discrete_reciprocity,
    check_harmonic_functional_identity,
    make_two_lens_speed,
    record_response_tensor,
)
from wave_solver import SolverConfig, TimeStepperConfig, WaveProblem, WaveSolver
from wave_solver.meshing import create_adapted_disk_2d
from wave_solver.mms import compute_errors
from wave_solver.solver import _petsc_mat_to_csr


# ---------------------------------------------------------------------------
# Helpers for Part A exact forward Dirichlet accuracy benchmarks
# ---------------------------------------------------------------------------


def _assemble_boundary_mass_csr(V: fem.FunctionSpace, b_dofs: np.ndarray) -> sp.csc_matrix:
    """Assemble boundary mass matrix M_B[p, q] = int_{dOmega} phi_p phi_q dS on Dirichlet DOFs."""
    u_tr = ufl.TrialFunction(V)
    w_te = ufl.TestFunction(V)
    m_form = fem.form(u_tr * w_te * ufl.ds)
    m_petsc = fem_petsc.assemble_matrix(m_form)
    m_petsc.assemble()
    try:
        m_full = _petsc_mat_to_csr(m_petsc)
    finally:
        m_petsc.destroy()
    m_b = m_full[b_dofs, :][:, b_dofs].tocsc()
    return (0.5 * (m_b + m_b.T)).tocsc()


def _run_dirichlet_plane_wave(
    bundle,
    tc: TimeStepperConfig,
    sc: SolverConfig,
    *,
    T: float = 2.4,
    xi_c: float = 2.4,
    sigma: float = 0.18,
    theta_k: float = 0.37,
    sample_stride: int = 1,
) -> dict[str, float]:
    """Solve homogeneous wave eq (c=1, F=0, u0=v0=0) driven by exact Gaussian plane wave on dOmega."""
    kx, ky = math.cos(theta_k), math.sin(theta_k)
    inv_s2 = 1.0 / (sigma * sigma)

    prob = WaveProblem(
        mesh=bundle.mesh,
        c=1.0,
        facet_tags=bundle.facet_tags,
        pde_form="non_divergence",
        bc_type="dirichlet",
        dirichlet_tags=1,
    )
    with WaveSolver(prob, tc, sc) as solver:
        solver.assemble()
        V = solver.V
        b_dofs = solver.dirichlet_boundary_dofs
        assert b_dofs is not None
        b_coords = np.asarray(V.tabulate_dof_coordinates()[b_dofs, :2], dtype=np.float64)
        k_dot_xb = kx * b_coords[:, 0] + ky * b_coords[:, 1]
        # Unit outward normal on unit circle is x_b / |x_b|; normal projection of -k is -(k . nu)
        r_b = np.hypot(b_coords[:, 0], b_coords[:, 1])
        k_dot_nu = (kx * b_coords[:, 0] + ky * b_coords[:, 1]) / r_b

        M_B = _assemble_boundary_mass_csr(V, b_dofs)
        M_B_lu = spla.splu(M_B)

        def _u_b(t_val: float) -> np.ndarray:
            d = (t_val - k_dot_xb) - xi_c
            return np.exp(-0.5 * (d * d) * inv_s2)

        def _a_b(t_val: float) -> np.ndarray:
            d = (t_val - k_dot_xb) - xi_c
            return ((d * d) * (inv_s2 * inv_s2) - inv_s2) * np.exp(-0.5 * (d * d) * inv_s2)

        def _dnu_exact(t_val: float) -> np.ndarray:
            d = (t_val - k_dot_xb) - xi_c
            # d/dnu [exp(-0.5*(t - k.x - xi_c)^2/s^2)] = +(k.nu)*(d/s^2)*exp(...)
            return k_dot_nu * (d * inv_s2) * np.exp(-0.5 * (d * d) * inv_s2)

        is_nitsche = sc.dirichlet_method == "nitsche"
        n_owned = int(V.dofmap.index_map.size_local * V.dofmap.index_map_bs)

        if is_nitsche:
            ops = solver.nitsche_ops
            assert ops is not None
            L_B = ops.L_B
            F_nit = ops.F_nitsche
            G_nit = ops.G_nitsche

            def _rhs_fn(t_val: float, out_vec) -> bool:
                ub = _u_b(t_val)
                with out_vec.localForm() as loc:
                    loc.array[:n_owned] = L_B @ ub
                return True
        else:
            blk = solver.dirichlet_blocks
            assert blk is not None
            I_dofs = blk.interior_dofs
            K_IB, K_BI, K_BB = blk.K_IB, blk.K_BI, blk.K_BB
            M_IB, M_BI, M_BB = blk.M_IB, blk.M_BI, blk.M_BB

            def _rhs_fn(t_val: float, out_vec) -> bool:
                ub = _u_b(t_val)
                f_I = -(K_IB @ ub)
                if M_IB is not None:
                    f_I = f_I - (M_IB @ _a_b(t_val))
                with out_vec.localForm() as loc:
                    loc.set(0.0)
                    loc.array[I_dofs] = f_I
                return True

        flux_err_sq = 0.0
        flux_ref_sq = 0.0

        def _accum_flux(
            rec_idx: int, t_val: float, u_owned: np.ndarray, a_owned: np.ndarray | None
        ) -> None:
            nonlocal flux_err_sq, flux_ref_sq
            if rec_idx == 0:
                return
            ub = _u_b(t_val)
            if is_nitsche:
                r_B = F_nit @ u_owned + G_nit @ ub
            else:
                r_B = K_BI @ u_owned[I_dofs] + K_BB @ ub + M_BB @ _a_b(t_val)
                if M_BI is not None and a_owned is not None:
                    r_B = r_B + M_BI @ a_owned[I_dofs]
            g_num = M_B_lu.solve(r_B)
            g_ex = _dnu_exact(t_val)
            diff = g_num - g_ex
            flux_err_sq += float(diff @ (M_B @ diff))
            flux_ref_sq += float(g_ex @ (M_B @ g_ex))

        n_steps = tc.num_steps
        if is_nitsche:
            u_final = solver.solve_with_rhs_callable(
                rhs_fn=_rhs_fn,
                n_steps=n_steps,
                record_every=sample_stride,
                on_record=lambda idx, t_v, u_o: _accum_flux(idx, t_v, u_o, None),
                return_final_u=True,
                zero_initial_conditions=True,
            )
        else:
            u_final = solver.solve_with_rhs_callable(
                rhs_fn=_rhs_fn,
                n_steps=n_steps,
                record_every=sample_stride,
                on_record_with_accel=_accum_flux,
                return_final_u=True,
                zero_initial_conditions=True,
            )
        assert u_final is not None
        u_phys = u_final.copy()
        if not is_nitsche:
            u_phys[b_dofs] = _u_b(T)

        u_fn = fem.Function(V, name="u_dirichlet_pw")
        u_fn.x.array[:n_owned] = u_phys
        u_fn.x.scatter_forward()

        x = ufl.SpatialCoordinate(bundle.mesh)
        xi_ufl = T - (kx * x[0] + ky * x[1]) - xi_c
        u_exact_ufl = ufl.exp(-0.5 * (xi_ufl * xi_ufl) * inv_s2)
        err = compute_errors(u_fn, u_exact_ufl, degree_raise=3)
        h1_norm_ex = math.sqrt(
            float(
                fem.assemble_scalar(
                    fem.form(
                        (u_exact_ufl**2 + ufl.inner(ufl.grad(u_exact_ufl), ufl.grad(u_exact_ufl)))
                        * ufl.Measure("dx", domain=bundle.mesh, metadata={"quadrature_degree": 10})
                    )
                )
            )
        )
        flux_rel_l2 = math.sqrt(flux_err_sq / max(flux_ref_sq, 1e-30))
        return {
            "l2_rel": err.l2_rel_error,
            "h1_rel": err.h1_error / max(h1_norm_ex, 1e-30),
            "flux_rel_l2": flux_rel_l2,
        }


# ---------------------------------------------------------------------------
# Part A — Exact Forward Dirichlet Wave-Solve Accuracy Assessment
# ---------------------------------------------------------------------------


def test_forward_dirichlet_plane_wave_accuracy_and_temporal_order() -> None:
    """Assess forward Dirichlet wave accuracy (interior L2/H1 & boundary normal flux) across integrators and lifting vs. Nitsche."""
    T = 2.4
    bundle = create_adapted_disk_2d(
        center=(0.0, 0.0),
        radius=1.0,
        c_func=1.0,
        h_scale=0.11,
        h_min=0.09,
        h_max=0.13,
        comm=MPI.COMM_SELF,
        mesh_order=2,
    )

    sc_lift = SolverConfig(degree=2, mass_lumping=False, dirichlet_method="lifting")
    sc_nit4 = SolverConfig(
        degree=2, mass_lumping=False, dirichlet_method="nitsche", nitsche_gamma_factor=4.0
    )
    sc_nit16 = SolverConfig(
        degree=2, mass_lumping=False, dirichlet_method="nitsche", nitsche_gamma_factor=16.0
    )

    configs: list[tuple[str, TimeStepperConfig, SolverConfig, int]] = [
        ("lifting_nm50_dt04", TimeStepperConfig.newmark_half(dt=0.04, t_end=T, n_steps=60), sc_lift, 1),
        ("lifting_cn_dt04", TimeStepperConfig.average_acceleration(dt=0.04, t_end=T, n_steps=60), sc_lift, 1),
        ("lifting_cn_dt02", TimeStepperConfig.average_acceleration(dt=0.02, t_end=T, n_steps=120), sc_lift, 2),
        ("lifting_y4_dt04", TimeStepperConfig.yoshida4(dt=0.04, t_end=T, n_steps=60), sc_lift, 1),
        ("lifting_suz4_dt04", TimeStepperConfig.suzuki4(dt=0.04, t_end=T, n_steps=60), sc_lift, 1),
        ("lifting_suz4_dt02", TimeStepperConfig.suzuki4(dt=0.02, t_end=T, n_steps=120), sc_lift, 2),
        ("lifting_y6_dt04", TimeStepperConfig.yoshida6(dt=0.04, t_end=T, n_steps=60), sc_lift, 1),
        ("nitsche4_cn_dt02", TimeStepperConfig.average_acceleration(dt=0.02, t_end=T, n_steps=120), sc_nit4, 2),
        ("nitsche4_suz4_dt02", TimeStepperConfig.suzuki4(dt=0.02, t_end=T, n_steps=120), sc_nit4, 2),
        ("nitsche16_suz4_dt02", TimeStepperConfig.suzuki4(dt=0.02, t_end=T, n_steps=120), sc_nit16, 2),
    ]

    results: dict[str, dict[str, float]] = {}
    print("\n[Forward Dirichlet Plane-Wave Accuracy (Curved P2 Disk, c=1, F=0, u0=v0=0)]")
    print(f"{'config':22s} | {'L2_rel':>10s} | {'H1_rel':>10s} | {'dnu_flux_L2':>11s}")
    print("-" * 64)
    for label, tc, sc, stride in configs:
        m = _run_dirichlet_plane_wave(bundle, tc, sc, T=T, sample_stride=stride)
        results[label] = m
        print(
            f"{label:22s} | {m['l2_rel']:10.3e} | {m['h1_rel']:10.3e} | {m['flux_rel_l2']:11.3e}"
        )

    # 1. Second-order Newmark temporal convergence: halving dt drops CN L2 and temporal flux error by ~4x
    cn_ratio_l2 = results["lifting_cn_dt04"]["l2_rel"] / results["lifting_cn_dt02"]["l2_rel"]
    fl_floor = results["lifting_suz4_dt02"]["flux_rel_l2"]
    fl_temp_04 = math.sqrt(max(results["lifting_cn_dt04"]["flux_rel_l2"] ** 2 - fl_floor**2, 0.0))
    fl_temp_02 = math.sqrt(max(results["lifting_cn_dt02"]["flux_rel_l2"] ** 2 - fl_floor**2, 1e-30))
    cn_ratio_fl_temp = fl_temp_04 / fl_temp_02
    assert cn_ratio_l2 > 3.5, f"Expected ~4x O(dt^2) CN L2 reduction, got {cn_ratio_l2:.2f}x"
    assert cn_ratio_fl_temp > 3.2, (
        f"Expected ~4x O(dt^2) CN temporal flux error reduction, got {cn_ratio_fl_temp:.2f}x"
    )

    # 2. Newmark beta=0.5 has ~2.5x larger phase error than CN beta=0.25 at same dt
    assert results["lifting_nm50_dt04"]["l2_rel"] > 2.0 * results["lifting_cn_dt04"]["l2_rel"]

    # 3. 4th/6th-order suzuki4 & yoshida6 hit spatial P2 floor at dt=0.04, beating CN & yoshida4
    assert results["lifting_suz4_dt04"]["l2_rel"] < 0.10 * results["lifting_cn_dt04"]["l2_rel"]
    assert results["lifting_suz4_dt04"]["flux_rel_l2"] < results["lifting_cn_dt04"]["flux_rel_l2"]
    assert results["lifting_suz4_dt04"]["l2_rel"] < results["lifting_y4_dt04"]["l2_rel"]
    assert results["lifting_suz4_dt02"]["l2_rel"] < 2e-3
    assert results["lifting_suz4_dt02"]["flux_rel_l2"] < 2.5e-2
    assert results["lifting_y6_dt04"]["l2_rel"] < 2e-3

    # 4. Symmetric Nitsche (gamma=4) matches lifting's P2 interior L2 accuracy and achieves lower boundary flux error,
    #    while increasing gamma (4 -> 16) monotonically approaches strong lifting.
    assert results["nitsche4_suz4_dt02"]["l2_rel"] < 2e-3
    assert results["nitsche4_suz4_dt02"]["flux_rel_l2"] < results["lifting_suz4_dt02"]["flux_rel_l2"]
    assert results["nitsche16_suz4_dt02"]["l2_rel"] < 2e-3
    assert (
        results["nitsche4_suz4_dt02"]["flux_rel_l2"]
        < results["nitsche16_suz4_dt02"]["flux_rel_l2"]
        < results["lifting_suz4_dt02"]["flux_rel_l2"]
    )


@pytest.mark.parametrize("pde_form", ["non_divergence", "divergence"])
def test_forward_dirichlet_heterogeneous_mms_spatial_convergence(pde_form: str) -> None:
    """Separable variable-speed (make_two_lens_speed) Dirichlet MMS: verify P2 spatial convergence for lifting & Nitsche."""
    c_fn = make_two_lens_speed()
    dt_s = 0.12
    basis_ref = BSplineBasis(T=6.0 * dt_s, n_ts=1, degree=5)  # single quintic pulse on [0, 6*dt_s]
    T = 3.0 * dt_s  # exact peak of B_5(3.0) = 0.55

    def _run_mms(h_scale: float, dirichlet_method: str, gamma_factor: float = 4.0) -> dict[str, float]:
        bundle = create_adapted_disk_2d(
            center=(0.0, 0.0),
            radius=1.0,
            c_func=c_fn,
            h_scale=h_scale,
            h_min=0.5 * h_scale,
            h_max=1.3 * h_scale,
            comm=MPI.COMM_SELF,
            mesh_order=2,
        )
        tc = TimeStepperConfig.suzuki4(dt=T / 36.0, t_end=T, n_steps=36)
        sc = SolverConfig(
            degree=2,
            mass_lumping=False,
            dirichlet_method=dirichlet_method,
            nitsche_gamma_factor=gamma_factor,
        )
        prob = WaveProblem(
            mesh=bundle.mesh,
            c=c_fn,
            facet_tags=bundle.facet_tags,
            pde_form=pde_form,
            bc_type="dirichlet",
            dirichlet_tags=1,
        )
        with WaveSolver(prob, tc, sc) as solver:
            solver.assemble()
            V = solver.V
            b_dofs = solver.dirichlet_boundary_dofs
            assert b_dofs is not None
            n_owned = int(V.dofmap.index_map.size_local * V.dofmap.index_map_bs)
            x = ufl.SpatialCoordinate(bundle.mesh)
            w_test = ufl.TestFunction(V)
            dx = ufl.Measure("dx", domain=bundle.mesh, metadata={"quadrature_degree": 8})

            phi_ufl = ufl.cos(1.2 * x[0] + 0.25) * ufl.sin(1.1 * x[1] - 0.15) + 0.4
            c_expr = solver._c_expr
            assert c_expr is not None
            if pde_form == "divergence":
                mass_w: object = 1.0
                stiff_w: object = c_expr * c_expr
            else:
                mass_w = 1.0 / (c_expr * c_expr)
                stiff_w = 1.0

            # Separable interior load: f_int(t) = psi0''(t) * f1 - psi0(t) * f2
            f1_form = fem.form(mass_w * phi_ufl * w_test * dx)
            f2_form = fem.form(
                expand_derivatives(ufl.div(stiff_w * ufl.grad(phi_ufl))) * w_test * dx
            )
            f1_vec = fem.assemble_vector(f1_form).array[:n_owned].copy()
            f2_vec = fem.assemble_vector(f2_form).array[:n_owned].copy()

            # Nodal values of phi on boundary DOFs
            phi_fn = fem.Function(V)
            phi_fn.interpolate(
                lambda pts: np.cos(1.2 * pts[0] + 0.25) * np.sin(1.1 * pts[1] - 0.15) + 0.4
            )
            phi_b = np.asarray(phi_fn.x.array[b_dofs], dtype=np.float64).copy()

            is_nitsche = dirichlet_method == "nitsche"
            if is_nitsche:
                ops = solver.nitsche_ops
                assert ops is not None
                l_phi = np.asarray(ops.L_B @ phi_b, dtype=np.float64)
                f_psi0 = l_phi - f2_vec
                f_psi2 = f1_vec

                def _rhs_fn(t_val: float, out_vec) -> bool:
                    p0 = float(basis_ref.eval_psi0(t_val))
                    p2 = float(basis_ref.eval_psi0_d2(t_val))
                    if p0 == 0.0 and p2 == 0.0:
                        return False
                    with out_vec.localForm() as loc:
                        loc.array[:n_owned] = p0 * f_psi0 + p2 * f_psi2
                    return True
            else:
                blk = solver.dirichlet_blocks
                assert blk is not None
                I_dofs = blk.interior_dofs
                assert blk.M_IB is not None
                f_psi0_I = -f2_vec[I_dofs] - (blk.K_IB @ phi_b)
                f_psi2_I = f1_vec[I_dofs] - (blk.M_IB @ phi_b)

                def _rhs_fn(t_val: float, out_vec) -> bool:
                    p0 = float(basis_ref.eval_psi0(t_val))
                    p2 = float(basis_ref.eval_psi0_d2(t_val))
                    if p0 == 0.0 and p2 == 0.0:
                        return False
                    with out_vec.localForm() as loc:
                        loc.set(0.0)
                        loc.array[I_dofs] = p0 * f_psi0_I + p2 * f_psi2_I
                    return True

            u_final = solver.solve_with_rhs_callable(
                rhs_fn=_rhs_fn,
                n_steps=tc.num_steps,
                record_every=0,
                on_record=None,
                return_final_u=True,
                zero_initial_conditions=True,
            )
            assert u_final is not None
            p0_T = float(basis_ref.eval_psi0(T))
            u_phys = u_final.copy()
            if not is_nitsche:
                u_phys[b_dofs] = p0_T * phi_b

            u_fn = fem.Function(V, name="u_mms_het")
            u_fn.x.array[:n_owned] = u_phys
            u_fn.x.scatter_forward()

            u_exact_ufl = p0_T * phi_ufl
            err = compute_errors(u_fn, u_exact_ufl, degree_raise=3)
            h1_ex = math.sqrt(
                float(
                    fem.assemble_scalar(
                        fem.form(
                            (u_exact_ufl**2 + ufl.inner(ufl.grad(u_exact_ufl), ufl.grad(u_exact_ufl)))
                            * dx
                        )
                    )
                )
            )
            return {
                "l2_rel": err.l2_rel_error,
                "h1_rel": err.h1_error / max(h1_ex, 1e-30),
            }

    lift_c = _run_mms(0.26, "lifting")
    lift_f = _run_mms(0.13, "lifting")
    nit_c = _run_mms(0.26, "nitsche", gamma_factor=4.0)
    nit_f = _run_mms(0.13, "nitsche", gamma_factor=4.0)
    nit16_f = _run_mms(0.13, "nitsche", gamma_factor=16.0)

    print(
        f"\n[Heterogeneous Two-Lens Dirichlet MMS ({pde_form}, curved P2)] "
        f"lifting L2: {lift_c['l2_rel']:.3e} -> {lift_f['l2_rel']:.3e} "
        f"(ratio={lift_c['l2_rel'] / lift_f['l2_rel']:.2f}x) | "
        f"nitsche(g=4) L2: {nit_c['l2_rel']:.3e} -> {nit_f['l2_rel']:.3e} "
        f"(ratio={nit_c['l2_rel'] / nit_f['l2_rel']:.2f}x) | "
        f"nitsche(g=16) L2: {nit16_f['l2_rel']:.3e}"
    )

    # Optimal P2 convergence (~8x L2, ~4x H1 upon halving h) for both lifting and Symmetric Nitsche
    assert lift_c["l2_rel"] / lift_f["l2_rel"] > 5.5
    assert lift_c["h1_rel"] / lift_f["h1_rel"] > 3.2
    assert lift_f["l2_rel"] < 5e-4

    assert nit_c["l2_rel"] / nit_f["l2_rel"] > 5.5
    assert nit_c["h1_rel"] / nit_f["h1_rel"] > 3.2
    assert nit_f["l2_rel"] < 1e-4
    assert nit16_f["l2_rel"] < 1e-4
    assert abs(nit_f["l2_rel"] - lift_f["l2_rel"]) / lift_f["l2_rel"] < 0.05


# ---------------------------------------------------------------------------
# Part B — BCM Forward Solver Temporal Resolution Suite (Spec §5.2)
# ---------------------------------------------------------------------------


def _make_two_lens_disk_factory(h_scale: float = 0.24, mesh_order: int = 2):
    c_fn = make_two_lens_speed()
    return c_fn, partial(
        create_adapted_disk_2d,
        center=(0.0, 0.0),
        radius=1.0,
        c_func=c_fn,
        h_scale=h_scale,
        h_min=0.5 * h_scale,
        h_max=1.25 * h_scale,
        mesh_order=mesh_order,
    )


def _run_stage0_metrics(
    bc_type: str,
    degree: int,
    method: str,
    substeps_per_knot: float,
    *,
    T: float = 0.60,
    n_intervals: int = 12,
    substeps_per_spline: int = 10,
    right_unclamped: int = 0,
    quadrature: str = "auto",
    h_scale: float = 0.24,
    dirichlet_method: str = "lifting",
) -> dict[str, float]:
    c_fn, mesh_fn = _make_two_lens_disk_factory(h_scale=h_scale, mesh_order=2)
    dt_s = T / float(n_intervals)
    basis = BSplineBasis.from_dt_s(T, dt_s, degree=degree, right_unclamped=right_unclamped)
    grid = basis.recording_grid(substeps_per_spline=substeps_per_spline)
    dt_fem = dt_s / float(substeps_per_knot)

    tc_builders = {
        "newmark_cn": TimeStepperConfig.average_acceleration,
        "newmark_half": TimeStepperConfig.newmark_half,
        "suzuki4": TimeStepperConfig.suzuki4,
        "yoshida6": TimeStepperConfig.yoshida6,
    }
    tc = tc_builders[method](dt=dt_fem, t_end=2.0 * T + 2.0 * dt_fem)
    sc = SolverConfig(
        degree=2,
        mass_lumping=False,
        dirichlet_method=dirichlet_method,
        linear_solver="direct",
        record_every=0,
    )
    fac = WaveSolverWorkerFactory(
        mesh_factory=mesh_fn,
        time_config=tc,
        solver_config=sc,
        c=c_fn,
        gamma_tags=1,
        acquisition_mode="exact_galerkin",
        control_degree=1,
        pde_form="non_divergence",
        bc_type=bc_type,  # type: ignore[arg-type]
        record_normal_flux=(bc_type == "neumann"),
    )
    adapter, cs = fac()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            ds = record_response_tensor(basis, grid, runner=adapter, control_space=cs, n_workers=1)
        rec = check_discrete_reciprocity(ds.D)
        conn = assemble_connecting_matrix(ds.D, basis, grid, quadrature=quadrature)
        spec = check_connecting_matrix_spectrum(conn.M_mat, conn.K_tilde)
        blag = check_blagoveshchenskii_identity(
            adapter, cs, basis, conn.K_tilde, grid=grid, n_trials=3, seed=7
        )
        funcs = build_harmonic_functionals(cs, ds, quadrature=quadrature)
        harm = check_harmonic_functional_identity(adapter, cs, ds, funcs, rng=13, n_trials=3)
        neg_floor = min(0.0, spec.lambda_min) / max(spec.lambda_max, 1e-30)
        return {
            "reciprocity": rec.max_rel_error,
            "asymmetry": conn.asymmetry_rel,
            "blag_err": blag.max_rel_error,
            "harm_err": harm.max_rel_error,
            "neg_eig_floor": neg_floor,
        }
    finally:
        adapter.close()


def test_forward_integrator_and_degree_matrix() -> None:
    """Spec §5.2.1: Integrator & B-spline degree convergence matrix on curved P2 two-lens disk."""
    cases = [
        ("n2d_p3_cn_s10", "neumann", 3, "newmark_cn", 10),
        ("n2d_p3_suz4_s10", "neumann", 3, "suzuki4", 10),
        ("d2n_p3_cn_s10", "dirichlet", 3, "newmark_cn", 10),
        ("d2n_p5_suz4_s10", "dirichlet", 5, "suzuki4", 10),
        ("d2n_p5_y6_s8", "dirichlet", 5, "yoshida6", 8),
    ]
    out: dict[str, dict[str, float]] = {}
    print("\n[BCM Forward Operator & Degree Matrix (Curved P2 Two-Lens Disk, non_divergence)]")
    print(
        f"{'config':18s} | {'reciprocity':>11s} | {'blag_err':>10s} | "
        f"{'harm_err':>10s} | {'neg_eig_floor':>13s}"
    )
    print("-" * 74)
    for label, bc, deg, meth, s_k in cases:
        m = _run_stage0_metrics(bc, deg, meth, s_k)
        out[label] = m
        print(
            f"{label:18s} | {m['reciprocity']:11.3e} | {m['blag_err']:10.3e} | "
            f"{m['harm_err']:10.3e} | {m['neg_eig_floor']:13.3e}"
        )

    # N-to-D assertions
    for lbl in ("n2d_p3_cn_s10", "n2d_p3_suz4_s10"):
        assert out[lbl]["reciprocity"] < 1e-10
        assert out[lbl]["blag_err"] < 1e-3
        assert out[lbl]["harm_err"] < 1e-3
    assert out["n2d_p3_suz4_s10"]["blag_err"] < out["n2d_p3_cn_s10"]["blag_err"]

    # D-to-N assertions: hardened degree=5 suzuki4/yoshida6 strictly outperform degree=3 CN baseline
    for lbl in ("d2n_p5_suz4_s10", "d2n_p5_y6_s8"):
        assert out[lbl]["reciprocity"] < 1e-5
        assert out[lbl]["blag_err"] < 1e-5
        assert out[lbl]["harm_err"] < 1e-4
        assert out[lbl]["neg_eig_floor"] > -1e-5
        assert out[lbl]["blag_err"] < 0.05 * out["d2n_p3_cn_s10"]["blag_err"]
        assert out[lbl]["harm_err"] < out["d2n_p3_cn_s10"]["harm_err"]
        assert abs(out[lbl]["neg_eig_floor"]) <= abs(out["d2n_p3_cn_s10"]["neg_eig_floor"]) + 1e-12


def test_dton_reciprocity_order() -> None:
    """Spec §5.2.2: Halving dt_fem on consistent-mass P2 D-to-N (degree=5) drops reciprocity ~4x (CN) vs ~16x (suzuki4)."""
    c_fn, mesh_fn = _make_two_lens_disk_factory(h_scale=0.30, mesh_order=2)
    T = 0.50
    basis = BSplineBasis.from_dt_s(T, 0.05, degree=5)  # 10 intervals
    grid = basis.recording_grid(substeps_per_spline=6)
    sc = SolverConfig(degree=2, mass_lumping=False, linear_solver="direct", record_every=0)

    def _rec_for(tc_factory, s_per_knot: int) -> float:
        dt_fem = basis.dt_s / float(s_per_knot)
        sub_rec = s_per_knot // grid.substeps_per_spline
        tc = tc_factory(dt=dt_fem, t_end=2.0 * T, n_steps=(grid.n_tr - 1) * sub_rec)
        fac = WaveSolverWorkerFactory(
            mesh_factory=mesh_fn,
            time_config=tc,
            solver_config=sc,
            c=c_fn,
            gamma_tags=1,
            acquisition_mode="exact_galerkin",
            control_degree=1,
            pde_form="non_divergence",
            bc_type="dirichlet",
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            ds = record_response_tensor(basis, grid, worker_factory=fac, n_workers=1)
        return check_discrete_reciprocity(ds.D).max_rel_error

    r_cn_6 = _rec_for(TimeStepperConfig.average_acceleration, 6)
    r_cn_12 = _rec_for(TimeStepperConfig.average_acceleration, 12)
    r_suz_6 = _rec_for(TimeStepperConfig.suzuki4, 6)
    r_suz_12 = _rec_for(TimeStepperConfig.suzuki4, 12)

    ratio_cn = r_cn_6 / r_cn_12
    ratio_suz = r_suz_6 / r_suz_12
    print(
        f"\n[D-to-N Reciprocity Order (p=5)] "
        f"CN: {r_cn_6:.3e} -> {r_cn_12:.3e} ({ratio_cn:.2f}x, expect ~4x) | "
        f"suzuki4: {r_suz_6:.3e} -> {r_suz_12:.3e} ({ratio_suz:.2f}x, expect ~16x)"
    )
    assert 3.2 <= ratio_cn <= 5.0, f"Expected ~4x O(dt^2) CN ratio, got {ratio_cn:.2f}x"
    assert 12.0 <= ratio_suz <= 22.0, f"Expected ~16x O(dt^4) suzuki4 ratio, got {ratio_suz:.2f}x"


def test_clamped_vs_unclamped_quadrature() -> None:
    """Spec §5.2.3: Compare clamped (auto->trapezoidal) vs right-unclamped (auto->even-r Simpson) on N-to-D & D-to-N."""
    for bc_type, deg in (("neumann", 3), ("dirichlet", 5)):
        m_clamped = _run_stage0_metrics(
            bc_type, deg, "suzuki4", 10, right_unclamped=0, quadrature="auto", h_scale=0.28
        )
        m_unclamped = _run_stage0_metrics(
            bc_type, deg, "suzuki4", 10, right_unclamped=deg, quadrature="auto", h_scale=0.28
        )
        assert m_clamped["blag_err"] < 1e-4, f"{bc_type} clamped blag_err={m_clamped['blag_err']:.3e}"
        assert m_clamped["asymmetry"] < 1e-5, f"{bc_type} clamped asym={m_clamped['asymmetry']:.3e}"
        assert m_unclamped["blag_err"] < 1e-4, f"{bc_type} unclamped blag_err={m_unclamped['blag_err']:.3e}"
        assert m_unclamped["asymmetry"] < 1e-5, f"{bc_type} unclamped asym={m_unclamped['asymmetry']:.3e}"

        # Also verify clamped auto (trapezoidal) outperforms explicit simpson on K_tilde Blagoveshchenskii
        m_clamped_simp = _run_stage0_metrics(
            bc_type, deg, "suzuki4", 10, right_unclamped=0, quadrature="simpson", h_scale=0.28
        )
        assert m_clamped["blag_err"] <= m_clamped_simp["blag_err"] * 1.1 + 1e-7


def test_non_commensurate_ic1_dton() -> None:
    """Spec §5.2.4: Non-commensurate IC-1 consistent-mass P2 D-to-N (dt_s/dt_fem=13.7, p=5, suzuki4, CubicSpline)."""
    # Use n_intervals=18 so T / dt_fem = 18 * 13.7 = 246.6 (genuinely non-integer!),
    # exercising CubicSpline resampling in both record_dirichlet_source AND run_control_to_T.
    m = _run_stage0_metrics(
        "dirichlet",
        degree=5,
        method="suzuki4",
        substeps_per_knot=13.7,
        T=0.60,
        n_intervals=18,
        substeps_per_spline=10,
        right_unclamped=0,
        quadrature="auto",
        h_scale=0.26,
    )
    print(
        f"\n[Non-Commensurate IC-1 D-to-N (ratio=13.7, p=5, suzuki4)] "
        f"rec={m['reciprocity']:.3e}, blag={m['blag_err']:.3e}, "
        f"harm={m['harm_err']:.3e}, neg_eig_floor={m['neg_eig_floor']:.3e}"
    )
    assert m["reciprocity"] < 1e-5
    assert m["blag_err"] < 1e-5
    assert m["harm_err"] < 1e-4
    assert m["neg_eig_floor"] > -1e-6


def test_lumped_rk4_dton_reciprocity() -> None:
    """Spec §5.2.5: Lumped-mass P1 explicit RK4 D-to-N respecting 0.85 * dt_crit -> machine-precision reciprocity."""
    c_fn, mesh_fn = _make_two_lens_disk_factory(h_scale=0.28, mesh_order=1)
    T = 0.50
    basis = BSplineBasis.from_dt_s(T, 0.05, degree=3)
    grid = basis.recording_grid(substeps_per_spline=10)

    # Probe exact dt_crit via WaveSolver on the lumped P1 mesh
    mb_probe = mesh_fn(comm=MPI.COMM_SELF)
    sc = SolverConfig(degree=1, mass_lumping=True, linear_solver="direct", record_every=0)
    prob_probe = WaveProblem(
        mesh=mb_probe.mesh,
        c=c_fn,
        facet_tags=mb_probe.facet_tags,
        pde_form="non_divergence",
        bc_type="dirichlet",
        dirichlet_tags=1,
    )
    with WaveSolver(
        prob_probe, TimeStepperConfig.rk4(dt=1e-4, t_end=2e-4, n_steps=2), sc
    ) as sol_probe:
        sol_probe.assemble()
        assert sol_probe.dt_crit is not None
        dt_cfl_max = 0.85 * float(sol_probe.dt_crit)

    sub_rec = max(1, int(math.ceil(grid.dt_r / dt_cfl_max)))
    dt_fem = grid.dt_r / float(sub_rec)
    assert dt_fem <= dt_cfl_max + 1e-15

    tc = TimeStepperConfig.rk4(dt=dt_fem, t_end=2.0 * T, n_steps=(grid.n_tr - 1) * sub_rec)
    fac = WaveSolverWorkerFactory(
        mesh_factory=mesh_fn,
        time_config=tc,
        solver_config=sc,
        c=c_fn,
        gamma_tags=1,
        acquisition_mode="exact_galerkin",
        control_degree=1,
        pde_form="non_divergence",
        bc_type="dirichlet",
    )
    adapter, cs = fac()
    try:
        ds = record_response_tensor(basis, grid, runner=adapter, control_space=cs, n_workers=1)
        rec = check_discrete_reciprocity(ds.D)
        conn = assemble_connecting_matrix(ds.D, basis, grid, quadrature="auto")
        blag = check_blagoveshchenskii_identity(
            adapter, cs, basis, conn.K_tilde, grid=grid, n_trials=3, seed=5
        )
        print(
            f"\n[Lumped P1 RK4 D-to-N (dt_fem={dt_fem:.4e} <= 0.85*dt_crit={dt_cfl_max:.4e})] "
            f"rec={rec.max_rel_error:.3e}, blag={blag.max_rel_error:.3e}"
        )
        assert rec.max_rel_error < 1e-12
        assert blag.max_rel_error < 1e-4
    finally:
        adapter.close()
