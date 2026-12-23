"""Two-stage exact redatuming (arXiv:1612.02383) for Boundary Control in ``vibe-bcm``."""

from __future__ import annotations

from bcm.redatuming.collar import (
    CollarGrid,
    build_annular_collar_grid,
    build_collar_grid,
    build_point_eval_matrix,
    exact_linear_depth_distance,
    exact_linear_depth_distance_3d,
)
from bcm.redatuming.local_solver import (
    LocalCollarPropagator,
    create_local_annulus_collar_mesh,
    create_local_box_collar_mesh_3d,
    create_local_rectangle_collar_mesh,
)
from bcm.redatuming.moving_receivers import (
    CollarControlFactor,
    build_moving_receivers_operator,
    factor_collar_system,
    move_receiver_snapshot,
    project_boundary_source,
    shift_control_coefficients,
    solve_collar_control,
)
from bcm.redatuming.moving_sources import (
    assemble_mixed_blagoveshchenskii_rhs,
    move_source_snapshot,
    precompute_source_L_correlations,
    shift_source_snapshots,
    synthesize_boundary_trace,
)

__all__ = [
    "CollarGrid",
    "build_collar_grid",
    "build_annular_collar_grid",
    "build_point_eval_matrix",
    "exact_linear_depth_distance",
    "exact_linear_depth_distance_3d",
    "LocalCollarPropagator",
    "create_local_rectangle_collar_mesh",
    "create_local_annulus_collar_mesh",
    "create_local_box_collar_mesh_3d",
    "CollarControlFactor",
    "factor_collar_system",
    "solve_collar_control",
    "shift_control_coefficients",
    "project_boundary_source",
    "move_receiver_snapshot",
    "build_moving_receivers_operator",
    "precompute_source_L_correlations",
    "shift_source_snapshots",
    "synthesize_boundary_trace",
    "assemble_mixed_blagoveshchenskii_rhs",
    "move_source_snapshot",
]
