"""Inverse sound-hard obstacle detection and accessible-hull reconstruction via Boundary Control (arXiv:1210.0689)."""

from __future__ import annotations

from bcm.obstacle.calibration import (
    CalibratedVolumeEstimator,
    CalibratedVolumePoint,
    SlabCalibrationResult,
)
from bcm.obstacle.hull import (
    EvalGrid2D,
    HullMetrics,
    compute_exact_accessible_hull,
    evaluate_hull_metrics,
    make_disk_eval_grid,
    make_rectangle_eval_grid,
    reconstruct_accessible_hull,
)
from bcm.obstacle.probing import (
    CrossingMode,
    ObstacleProbeResult,
    PointDistanceProvider,
    ThresholdRule,
    eval_point_distances,
    extract_obstacle_free_radius,
    probe_obstacle_radii,
)

__all__ = [
    "CalibratedVolumePoint",
    "SlabCalibrationResult",
    "CalibratedVolumeEstimator",
    "PointDistanceProvider",
    "ThresholdRule",
    "CrossingMode",
    "ObstacleProbeResult",
    "eval_point_distances",
    "extract_obstacle_free_radius",
    "probe_obstacle_radii",
    "EvalGrid2D",
    "HullMetrics",
    "make_rectangle_eval_grid",
    "make_disk_eval_grid",
    "reconstruct_accessible_hull",
    "compute_exact_accessible_hull",
    "evaluate_hull_metrics",
]
