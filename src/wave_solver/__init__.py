"""General-purpose FEniCSx wave equation solver."""

from __future__ import annotations

from wave_solver.config import SolutionHistory, SolverConfig, TimeStepperConfig
from wave_solver.meshing import (
    BoundaryRefinementSpec,
    CFLDiagnostics,
    DiskObstacle,
    EllipseObstacle,
    MeshBundle,
    OBSTACLE_TAG,
    Obstacle2D,
    PolygonObstacle,
    compute_cell_midpoints,
    compute_cell_sizes,
    compute_cfl_diagnostics,
    create_adapted_ball_3d,
    create_adapted_box_3d,
    create_adapted_disk_2d,
    create_adapted_gmsh_mesh,
    create_adapted_mesh_1d,
    create_adapted_rectangle_2d,
    create_box_with_active_top_3d,
    create_perforated_disk_2d,
    create_perforated_rectangle_2d,
    create_uniform_mesh,
    estimate_critical_dt,
)
from wave_solver.mms import (
    ErrorMetrics,
    ManufacturedSolution,
    compute_convergence_rates,
    compute_errors,
)
from wave_solver.solver import WaveSolver
from wave_solver.sources import (
    BoundarySourceLike,
    CompiledTimeSource,
    SpatialSourceLike,
    TimeSourceLike,
    UFLSpatialExpression,
    UFLTimeExpression,
    WaveProblem,
    build_speed_ufl,
    compile_time_source,
    create_lagrange_space,
    eval_speed_at_points,
    get_interpolation_points,
    interpolate_spatial_into,
    resolve_lagrange_variant,
)
from wave_solver.visualization import (
    animate_2d,
    evaluate_on_points,
    plot_adaptive_mesh_diagnostics,
    plot_pyvista_3d,
    plot_slice_3d,
    plot_snapshot_1d,
    plot_snapshot_2d,
    plot_snapshots_grid_2d,
    plot_spacetime_1d,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # config
    "TimeStepperConfig",
    "SolverConfig",
    "SolutionHistory",
    # sources
    "UFLSpatialExpression",
    "UFLTimeExpression",
    "SpatialSourceLike",
    "TimeSourceLike",
    "BoundarySourceLike",
    "WaveProblem",
    "CompiledTimeSource",
    "get_interpolation_points",
    "resolve_lagrange_variant",
    "create_lagrange_space",
    "build_speed_ufl",
    "interpolate_spatial_into",
    "compile_time_source",
    "eval_speed_at_points",
    # meshing
    "BoundaryRefinementSpec",
    "MeshBundle",
    "CFLDiagnostics",
    "OBSTACLE_TAG",
    "DiskObstacle",
    "EllipseObstacle",
    "PolygonObstacle",
    "Obstacle2D",
    "create_uniform_mesh",
    "create_adapted_mesh_1d",
    "create_adapted_gmsh_mesh",
    "create_adapted_rectangle_2d",
    "create_adapted_disk_2d",
    "create_perforated_rectangle_2d",
    "create_perforated_disk_2d",
    "create_adapted_box_3d",
    "create_adapted_ball_3d",
    "create_box_with_active_top_3d",
    "compute_cell_sizes",
    "compute_cell_midpoints",
    "compute_cfl_diagnostics",
    "estimate_critical_dt",
    # solver
    "WaveSolver",
    # mms
    "ErrorMetrics",
    "ManufacturedSolution",
    "compute_errors",
    "compute_convergence_rates",
    # visualization
    "plot_snapshot_2d",
    "plot_snapshots_grid_2d",
    "animate_2d",
    "plot_adaptive_mesh_diagnostics",
    "plot_snapshot_1d",
    "plot_spacetime_1d",
    "evaluate_on_points",
    "plot_slice_3d",
    "plot_pyvista_3d",
]
