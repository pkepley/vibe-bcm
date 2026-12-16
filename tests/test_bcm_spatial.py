"""Unit tests for bcm.spatial and bcm.geometries: curved submesh, coarse projection, and support masks."""

from __future__ import annotations

import math

from mpi4py import MPI
import numpy as np
import pytest
import scipy.linalg

from bcm.control import compute_support_mask
from bcm.geometries import create_adapted_quarter_annulus_2d
from bcm.spatial import BoundaryControlSpace, coarsen_boundary_mesh_1d
from bcm.temporal import CubicBSplineBasis
from wave_solver.meshing import create_adapted_disk_2d, create_adapted_rectangle_2d
from wave_solver.sources import create_lagrange_space


@pytest.mark.parametrize("fem_degree,mesh_order,ctrl_degree", [(2, 2, 1), (2, 2, 2), (3, 3, 1)])
def test_direct_curved_disk_submesh_coupling_and_gram(
    fem_degree: int, mesh_order: int, ctrl_degree: int
) -> None:
    """Verify exact curved boundary coupling C, symmetric SPD G_x, and circumference on 2D disk."""
    bundle = create_adapted_disk_2d(h_scale=0.25, mesh_order=mesh_order, comm=MPI.COMM_SELF)
    V_fem = create_lagrange_space(bundle.mesh, fem_degree)

    cs = BoundaryControlSpace.from_domain(
        bundle.mesh,
        V_fem,
        facet_tags=bundle.facet_tags,
        gamma_tags=1,
        control_degree=ctrl_degree,
    )

    assert cs.n_xs > 10
    assert cs.n_fem == V_fem.dofmap.index_map.size_local
    assert cs.prolongation is None

    # Exact partition-of-unity consistency: C @ 1_fem == G_x @ 1_ctrl == b_x
    c1 = cs.C @ np.ones(cs.n_fem, dtype=np.float64)
    g1 = cs.G_x @ np.ones(cs.n_xs, dtype=np.float64)
    np.testing.assert_allclose(c1, g1, atol=1e-13)
    np.testing.assert_allclose(g1, cs.b_x, atol=1e-14)

    # Curved disk circumference accuracy
    assert abs(cs.measure - 2.0 * math.pi) < 5e-4

    # G_x is symmetric positive definite
    Gx_dense = cs.G_x.toarray()
    np.testing.assert_allclose(Gx_dense, Gx_dense.T, atol=1e-15)
    assert float(scipy.linalg.eigvalsh(Gx_dense)[0]) > 0.0


def test_quarter_annulus_partial_curved_boundary() -> None:
    """Verify partial curved boundary Gamma = outer arc (tag=1) on quarter-annulus."""
    r_in, r_out = 0.5, 1.0
    bundle = create_adapted_quarter_annulus_2d(
        r_inner=r_in, r_outer=r_out, h_scale=0.15, mesh_order=2, comm=MPI.COMM_SELF
    )
    V_fem = create_lagrange_space(bundle.mesh, 2)

    cs = BoundaryControlSpace.from_domain(
        bundle.mesh,
        V_fem,
        facet_tags=bundle.facet_tags,
        gamma_tags=[1],
        control_degree=1,
    )

    # Outer quarter-circle arc length = (pi / 2) * r_out
    assert abs(cs.measure - 0.5 * math.pi * r_out) < 5e-4

    # All control DOFs must lie on r = r_out
    radii = np.hypot(cs.dof_coords[:, 0], cs.dof_coords[:, 1])
    np.testing.assert_allclose(radii, r_out, atol=1e-3)

    # Exact coupling consistency
    c1 = cs.C @ np.ones(cs.n_fem, dtype=np.float64)
    np.testing.assert_allclose(c1, cs.b_x, atol=1e-13)


def test_coarse_curved_boundary_mesh_projection_disk_and_arc() -> None:
    """Verify independent coarser curved boundary mesh projection on closed disk and open arc."""
    # 1. Closed curved disk: coarsen submesh by factor 2
    bundle_fine = create_adapted_disk_2d(h_scale=0.18, mesh_order=2, comm=MPI.COMM_SELF)
    V_fem = create_lagrange_space(bundle_fine.mesh, 2)
    cs_direct = BoundaryControlSpace.from_domain(
        bundle_fine.mesh, V_fem, facet_tags=bundle_fine.facet_tags, gamma_tags=1, control_degree=2
    )
    coarse_loop = coarsen_boundary_mesh_1d(cs_direct.submesh, factor=2, mesh_order=2)
    cs_coarse = BoundaryControlSpace.from_coarse_boundary_mesh(
        bundle_fine.mesh,
        V_fem,
        coarse_loop,
        facet_tags=bundle_fine.facet_tags,
        gamma_tags=1,
        control_degree=1,
    )

    assert cs_coarse.n_xs < cs_direct.n_xs
    assert cs_coarse.prolongation is not None
    assert cs_coarse.max_projection_distance < 2e-3

    # Partition of unity of prolongation P @ 1 == 1
    row_sums = np.asarray(cs_coarse.prolongation @ np.ones(cs_coarse.n_xs)).reshape(-1)
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-13)

    # Exact consistency: C @ 1 == G_x @ 1 and exact preservation of fine curved boundary measure
    c1 = cs_coarse.C @ np.ones(cs_coarse.n_fem, dtype=np.float64)
    np.testing.assert_allclose(c1, cs_coarse.b_x, atol=1e-13)
    assert cs_coarse.measure == pytest.approx(cs_direct.measure, rel=1e-13)

    # SPD spatial Gram matrix
    Gx_dense = cs_coarse.G_x.toarray()
    np.testing.assert_allclose(Gx_dense, Gx_dense.T, atol=1e-15)
    assert float(scipy.linalg.eigvalsh(Gx_dense)[0]) > 0.0

    # 2. Open curved arc on quarter-annulus: coarsen by factor 2
    qa = create_adapted_quarter_annulus_2d(h_scale=0.12, mesh_order=2, comm=MPI.COMM_SELF)
    V_qa = create_lagrange_space(qa.mesh, 2)
    cs_qa_direct = BoundaryControlSpace.from_domain(
        qa.mesh, V_qa, facet_tags=qa.facet_tags, gamma_tags=1, control_degree=2
    )
    coarse_arc = coarsen_boundary_mesh_1d(cs_qa_direct.submesh, factor=2, mesh_order=2)
    cs_qa_coarse = BoundaryControlSpace.from_coarse_boundary_mesh(
        qa.mesh, V_qa, coarse_arc, facet_tags=qa.facet_tags, gamma_tags=1, control_degree=1
    )
    assert cs_qa_coarse.n_xs < cs_qa_direct.n_xs
    assert cs_qa_coarse.measure == pytest.approx(cs_qa_direct.measure, rel=1e-13)
    np.testing.assert_allclose(cs_qa_coarse.C @ np.ones(cs_qa_coarse.n_fem), cs_qa_coarse.b_x, atol=1e-13)


def test_strict_support_mask_constant_and_spatially_varying_tau() -> None:
    """Verify strict support masking P_tau for constant and spatially varying tau(x)."""
    rect = create_adapted_rectangle_2d(h_scale=0.2, comm=MPI.COMM_SELF)
    V_fem = create_lagrange_space(rect.mesh, 2)
    cs = BoundaryControlSpace.from_domain(
        rect.mesh, V_fem, facet_tags=rect.facet_tags, gamma_tags=4, control_degree=1
    )
    basis = CubicBSplineBasis(T=1.0, n_ts=7)  # dt_s = 0.1, knots = 0.0, 0.1, ..., 0.6

    # Constant tau = 0.6 -> T - tau = 0.4 -> knots >= 0.4 are i in {4, 5, 6} (3 time indices)
    active_const = compute_support_mask(basis, cs, tau=0.6)
    expected_i = np.array([4, 5, 6])
    assert active_const.size == expected_i.size * cs.n_xs

    # Zero tau -> empty active set
    active_zero = compute_support_mask(basis, cs, tau=0.0)
    assert active_zero.size == 0

    # Spatially varying tau(x): nonzero only on y >= 0.5 (tau = 0.8 on y >= 0.5, 0 on y < 0.5)
    # Any basis function whose support crosses y < 0.5 MUST be excluded (strict support!)
    def tau_half(x: np.ndarray) -> np.ndarray:
        return np.where(x[1] >= 0.5 - 1e-12, 0.8, 0.0)

    active_var = compute_support_mask(basis, cs, tau=tau_half)
    assert active_var.size > 0
    active_j = np.unique(active_var % cs.n_xs)
    # Every active DOF must be strictly inside y > 0.5 (boundary vertex at y=0.5 has support below 0.5!)
    assert np.all(cs.dof_coords[active_j, 1] > 0.5 + 1e-9)
