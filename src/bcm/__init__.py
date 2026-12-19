"""Geometry- and time-integrator-agnostic Boundary Control (BC) solver."""

from __future__ import annotations

from bcm.connecting import (
    ConnectingLinearOperator,
    ConnectingMatrixResult,
    assemble_connecting_matrix,
)
from bcm.control import (
    AlphaSelectionResult,
    ControlSolveResult,
    build_spacetime_gram,
    build_volume_rhs,
    compute_support_mask,
    estimate_volume_curve,
    select_regularization_parameter,
    solve_control_problem,
)
from bcm.forward import (
    ForwardRunnerProtocol,
    TraceDataset,
    WaveSolverForwardAdapter,
    WaveSolverWorkerFactory,
    record_response_tensor,
)
from bcm.geometries import (
    GaussianLensSpeed,
    create_adapted_disk_with_arc_2d,
    create_adapted_quarter_annulus_2d,
)
from bcm.spatial import (
    BoundaryControlSpace,
    build_coarse_to_fine_prolongation,
    coarsen_boundary_mesh_1d,
)
from bcm.temporal import (
    CubicBSplineBasis,
    RecordingGrid,
    build_blagoveshchenskii_kernels,
    eval_cubic_bspline,
    eval_cubic_bspline_antiderivative,
    quadrature_weights,
)
from bcm.validation import (
    BlagoveshchenskiiReport,
    ReciprocityReport,
    SpectrumReport,
    check_blagoveshchenskii_identity,
    check_connecting_matrix_spectrum,
    check_discrete_reciprocity,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # temporal
    "CubicBSplineBasis",
    "RecordingGrid",
    "eval_cubic_bspline",
    "eval_cubic_bspline_antiderivative",
    "quadrature_weights",
    "build_blagoveshchenskii_kernels",
    # spatial
    "BoundaryControlSpace",
    "build_coarse_to_fine_prolongation",
    "coarsen_boundary_mesh_1d",
    # geometries
    "create_adapted_quarter_annulus_2d",
    "create_adapted_disk_with_arc_2d",
    "GaussianLensSpeed",
    # forward
    "ForwardRunnerProtocol",
    "WaveSolverForwardAdapter",
    "WaveSolverWorkerFactory",
    "TraceDataset",
    "record_response_tensor",
    # connecting
    "ConnectingMatrixResult",
    "assemble_connecting_matrix",
    "ConnectingLinearOperator",
    # control
    "AlphaSelectionResult",
    "ControlSolveResult",
    "build_spacetime_gram",
    "build_volume_rhs",
    "compute_support_mask",
    "select_regularization_parameter",
    "solve_control_problem",
    "estimate_volume_curve",
    # validation
    "ReciprocityReport",
    "BlagoveshchenskiiReport",
    "SpectrumReport",
    "check_discrete_reciprocity",
    "check_blagoveshchenskii_identity",
    "check_connecting_matrix_spectrum",
]
