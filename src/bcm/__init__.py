"""Geometry- and time-integrator-agnostic Boundary Control (BC) solver."""

from __future__ import annotations

from bcm.bdf import (
    BDFCurveResult,
    BoundaryDistanceLookup,
    FirstArrivalResult,
    OverlapCurveDiagnostics,
    SingleDistanceResult,
    TauProfile,
    VolumeCache,
    WaveCapIntersectionResult,
    compute_boundary_distance_curve,
    compute_cap_volume,
    compute_intersection_volume,
    compute_overlap_curve,
    estimate_single_distance,
    make_first_arrival_provider,
    make_tau_cap,
    make_tau_cone,
    make_tau_local_cap,
    make_tau_slab,
    make_tau_union_caps,
    pick_boundary_distances_from_traces,
)
from bcm.boundary_basis import (
    BoundaryCurve,
    CircularArcCurve,
    DiscreteReceiverArray,
    GeometricBoundaryBasis,
    LineSegmentCurve,
    SpatialBasisProtocol,
    boundary_curve_from_dict,
)
from bcm.connecting import (
    ConnectingLinearOperator,
    ConnectingMatrixResult,
    assemble_connecting_matrix,
)
from bcm.control import (
    AlphaSelectionResult,
    BCVolumeEstimator,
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
    AffineGaussianSpeed,
    GaussianLensSpeed,
    create_adapted_disk_with_arc_2d,
    create_adapted_quarter_annulus_2d,
    create_adapted_rectangle_with_active_top_2d,
    make_test3_speed,
)
from bcm.noise import (
    NoisyTraceResult,
    OperatorNoiseEstimate,
    compute_generalized_operator_norm,
    estimate_operator_noise_norm,
    estimate_trace_noise_from_reciprocity,
    inject_trace_noise,
)
from bcm.spatial import (
    BoundaryControlSpace,
    GeometricAcquisitionSpace,
    assemble_geometric_source_matrix,
    assemble_receiver_eval_matrix,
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
from bcm.travel_time import (
    AnalyticalOracle,
    BoundaryDistanceProvider,
    EikonalSolveDiagnostics,
    FEniCSxEikonalOracle,
    TravelTimeOracle,
    build_travel_time_oracle,
    oracle_boundary_distance_provider,
)
from bcm.validation import (
    BlagoveshchenskiiReport,
    GeneralizedSpectrumReport,
    ReciprocityReport,
    SpectrumReport,
    check_blagoveshchenskii_identity,
    check_connecting_matrix_spectrum,
    check_discrete_reciprocity,
    check_generalized_spectrum,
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
    # boundary_basis
    "SpatialBasisProtocol",
    "BoundaryCurve",
    "LineSegmentCurve",
    "CircularArcCurve",
    "boundary_curve_from_dict",
    "GeometricBoundaryBasis",
    "DiscreteReceiverArray",
    # spatial
    "BoundaryControlSpace",
    "GeometricAcquisitionSpace",
    "assemble_geometric_source_matrix",
    "assemble_receiver_eval_matrix",
    "build_coarse_to_fine_prolongation",
    "coarsen_boundary_mesh_1d",
    # geometries
    "create_adapted_quarter_annulus_2d",
    "create_adapted_disk_with_arc_2d",
    "create_adapted_rectangle_with_active_top_2d",
    "GaussianLensSpeed",
    "AffineGaussianSpeed",
    "make_test3_speed",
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
    "BCVolumeEstimator",
    "ControlSolveResult",
    "build_spacetime_gram",
    "build_volume_rhs",
    "compute_support_mask",
    "select_regularization_parameter",
    "solve_control_problem",
    "estimate_volume_curve",
    # travel_time
    "BoundaryDistanceProvider",
    "TravelTimeOracle",
    "AnalyticalOracle",
    "FEniCSxEikonalOracle",
    "EikonalSolveDiagnostics",
    "build_travel_time_oracle",
    "oracle_boundary_distance_provider",
    # bdf
    "BoundaryDistanceLookup",
    "FirstArrivalResult",
    "TauProfile",
    "make_tau_cone",
    "make_tau_slab",
    "make_tau_cap",
    "make_tau_local_cap",
    "make_tau_union_caps",
    "pick_boundary_distances_from_traces",
    "make_first_arrival_provider",
    "WaveCapIntersectionResult",
    "VolumeCache",
    "compute_cap_volume",
    "compute_intersection_volume",
    "OverlapCurveDiagnostics",
    "SingleDistanceResult",
    "BDFCurveResult",
    "compute_overlap_curve",
    "estimate_single_distance",
    "compute_boundary_distance_curve",
    # noise
    "NoisyTraceResult",
    "OperatorNoiseEstimate",
    "inject_trace_noise",
    "estimate_trace_noise_from_reciprocity",
    "compute_generalized_operator_norm",
    "estimate_operator_noise_norm",
    # validation
    "ReciprocityReport",
    "BlagoveshchenskiiReport",
    "SpectrumReport",
    "GeneralizedSpectrumReport",
    "check_discrete_reciprocity",
    "check_blagoveshchenskii_identity",
    "check_connecting_matrix_spectrum",
    "check_generalized_spectrum",
]
