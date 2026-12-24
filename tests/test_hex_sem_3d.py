"""Tests for 3D Hexahedral Q2/Q3 GLL Spectral Elements (SEM), hex/quad diagnostics, and 3D active-top box meshing."""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.sparse as sp
import ufl
from dolfinx import fem
from dolfinx.fem import petsc as fem_petsc
from mpi4py import MPI

from wave_solver import (
    ManufacturedSolution,
    SolverConfig,
    TimeStepperConfig,
    WaveProblem,
    WaveSolver,
    compute_cell_midpoints,
    compute_cell_sizes,
    compute_convergence_rates,
    compute_errors,
    create_box_with_active_top_3d,
    create_uniform_mesh,
)


@pytest.mark.parametrize("degree", [2, 3])
@pytest.mark.parametrize("pde_form", ["divergence", "non_divergence"])
def test_hex_gll_mass_strictly_diagonal(degree: int, pde_form: str) -> None:
    """Verify Q2/Q3 GLL hexahedral mass matrix has zero off-diagonal entries for variable c(x)."""
    mesh = create_uniform_mesh(3, 4, comm=MPI.COMM_SELF, cell_type="hex")
    def c_fn(x):
        return 1.0 + 0.3 * x[0] - 0.2 * x[1] + 0.25 * x[2]
    prob = WaveProblem(mesh=mesh, c=c_fn, pde_form=pde_form)  # type: ignore[arg-type]
    tc = TimeStepperConfig.central_difference(dt=0.005, t_end=0.01, n_steps=2)
    sc = SolverConfig(degree=degree, mass_lumping=True, record_every=0, check_cfl=False)

    with WaveSolver(prob, tc, sc) as solver:
        solver.assemble()
        V = solver.V
        n_dofs = int(V.dofmap.index_map.size_local)
        dx_gll = ufl.Measure(
            "dx",
            domain=mesh,
            metadata={"quadrature_rule": "GLL", "quadrature_degree": 2 * degree - 1},
        )
        u_tr = ufl.TrialFunction(V)
        v_te = ufl.TestFunction(V)
        w = 1.0 if pde_form == "divergence" else 1.0 / (solver._c_expr * solver._c_expr)
        M_mat = fem_petsc.assemble_matrix(fem.form(w * u_tr * v_te * dx_gll))
        M_mat.assemble()
        try:
            indptr, indices, data = M_mat.getValuesCSR()
            M_csr = sp.csr_matrix((data, indices, indptr), shape=(n_dofs, n_dofs), dtype=np.float64)
        finally:
            M_mat.destroy()

        diag = M_csr.diagonal()
        assert np.all(diag > 0.0)
        off = M_csr - sp.diags(diag)
        off.eliminate_zeros()
        max_off = float(np.max(np.abs(off.data))) if off.nnz > 0 else 0.0
        assert max_off < 1e-14, f"Expected exact diagonal GLL mass, got max off-diagonal {max_off:.3e}"

        assert solver._m_lumped is not None
        with solver._m_lumped.localForm() as loc:
            m_lump = np.asarray(loc.array[:n_dofs], dtype=np.float64)
        np.testing.assert_allclose(m_lump, diag, rtol=1e-13, atol=1e-15)


def test_mms_3d_hex_q2_gll_convergence_and_energy() -> None:
    """Verify O(h^3) L2 convergence for 3D Hex Q2 GLL SEM with RK4 and variable c(x)."""
    mms = ManufacturedSolution(
        u_fn=lambda t, x: (
            ufl.cos(1.6 * t + 0.15)
            * ufl.sin(1.7 * x[0] + 0.3)
            * ufl.cos(1.3 * x[1] - 0.2)
            * ufl.sin(1.5 * x[2] + 0.4)
        ),
        c_fn=lambda x: 1.0 + 0.25 * x[0] * x[1] + 0.2 * x[2],
    )

    ns = [3, 6]
    hs = [1.0 / n for n in ns]
    t_end = 0.15
    l2_errors: list[float] = []

    for n in ns:
        mesh = create_uniform_mesh(3, n, comm=MPI.COMM_SELF, cell_type="hex")
        prob = mms.build_problem(mesh)
        n_steps = 8 * n
        dt = t_end / n_steps
        tc = TimeStepperConfig.rk4(dt=dt, t_end=t_end, n_steps=n_steps)
        sc = SolverConfig(degree=2, mass_lumping=True, record_every=0, check_cfl=True)
        with WaveSolver(prob, tc, sc) as solver:
            hist = solver.solve()
            err = compute_errors(solver.u, mms.exact_ufl(mesh, hist.final_time))
            l2_errors.append(err.l2_error)

    rates = compute_convergence_rates(hs, l2_errors)
    assert rates[-1] >= 2.7, f"Expected ~O(h^3) Q2 GLL convergence rate >= 2.7, got {rates}"
    assert l2_errors[-1] < 2e-4, f"Expected small Q2 L2 error on n=6, got {l2_errors[-1]:.3e}"

    # Verify discrete energy conservation on a free standing wave (lumped Q2 GLL + CD)
    mesh_e = create_uniform_mesh(3, 5, comm=MPI.COMM_SELF, cell_type="hex")
    prob_e = WaveProblem(
        mesh=mesh_e,
        c=1.0,
        u0=lambda x: np.cos(math.pi * x[0]) * np.cos(math.pi * x[1]) * np.cos(math.pi * x[2]),
    )
    tc_e = TimeStepperConfig.central_difference(dt=0.01, t_end=0.20, n_steps=20)
    sc_e = SolverConfig(degree=2, mass_lumping=True, compute_energy=True, record_every=2)
    with WaveSolver(prob_e, tc_e, sc_e) as solver_e:
        hist_e = solver_e.solve()
    assert hist_e.energies is not None
    drift = float(np.max(np.abs(hist_e.energies - hist_e.energies[0])) / hist_e.energies[0])
    assert drift < 5e-3, f"Expected bounded leapfrog energy drift < 5e-3, got {drift:.3e}"


@pytest.mark.parametrize("cell_type", ["hex", "tet"])
def test_create_box_with_active_top_3d(cell_type: str) -> None:
    """Verify exact Gamma and extended R areas, facet tags, and cell sizes on 3D hex and tet boxes."""
    bundle = create_box_with_active_top_3d(
        x_bounds=(-2.0, 2.0),
        y_bounds=(-1.5, 1.5),
        z_bounds=(-1.0, 0.0),
        gamma_x=(-1.0, 1.0),
        gamma_y=(-0.5, 0.5),
        receiver_x=(-1.5, 1.5),
        receiver_y=(-1.0, 1.0),
        cell_type=cell_type,
        n=(12, 10, 4),
        h_scale=0.45,
        comm=MPI.COMM_SELF,
    )
    mesh = bundle.mesh
    assert mesh.topology.dim == 3
    assert bundle.facet_tags is not None
    uniq = set(np.unique(bundle.facet_tags.values).tolist())
    assert uniq == {1, 2, 3}

    ds = ufl.Measure("ds", domain=mesh, subdomain_data=bundle.facet_tags)
    area_gamma = float(fem.assemble_scalar(fem.form(fem.Constant(mesh, 1.0) * ds(1))))
    area_ext = float(fem.assemble_scalar(fem.form(fem.Constant(mesh, 1.0) * ds(3))))
    assert area_gamma == pytest.approx(2.0 * 1.0, rel=1e-10)
    assert area_gamma + area_ext == pytest.approx(3.0 * 2.0, rel=1e-10)

    sizes = compute_cell_sizes(mesh)
    mids = compute_cell_midpoints(mesh)
    assert np.all(sizes > 0.0)
    assert mids.shape == (3, sizes.size)
    assert np.all((mids[0] >= -2.0) & (mids[0] <= 2.0))
    assert np.all((mids[2] >= -1.0) & (mids[2] <= 0.0))
