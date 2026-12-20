"""Boundary Distance Function (BDF) profile builders, wave-cap volumes, and half-volume root-finding."""

from __future__ import annotations

from bcm.bdf.distance_estimator import (
    BDFCurveResult,
    OverlapCurveDiagnostics,
    SingleDistanceResult,
    compute_boundary_distance_curve,
    compute_overlap_curve,
    estimate_single_distance,
)
from bcm.bdf.first_arrival import (
    FirstArrivalResult,
    make_first_arrival_provider,
    pick_boundary_distances_from_traces,
)
from bcm.bdf.tau_profiles import (
    BoundaryDistanceLookup,
    PointDistanceFn,
    TauProfile,
    make_tau_cap,
    make_tau_cone,
    make_tau_local_cap,
    make_tau_slab,
    make_tau_union_caps,
)
from bcm.bdf.wave_cap_volume import (
    VolumeCache,
    VolumeEvaluator,
    WaveCapIntersectionResult,
    compute_cap_volume,
    compute_intersection_volume,
)

__all__ = [
    # tau_profiles
    "PointDistanceFn",
    "BoundaryDistanceLookup",
    "TauProfile",
    "make_tau_cone",
    "make_tau_slab",
    "make_tau_cap",
    "make_tau_local_cap",
    "make_tau_union_caps",
    # first_arrival
    "FirstArrivalResult",
    "pick_boundary_distances_from_traces",
    "make_first_arrival_provider",
    # wave_cap_volume
    "VolumeEvaluator",
    "WaveCapIntersectionResult",
    "VolumeCache",
    "compute_cap_volume",
    "compute_intersection_volume",
    # distance_estimator
    "OverlapCurveDiagnostics",
    "SingleDistanceResult",
    "BDFCurveResult",
    "compute_overlap_curve",
    "estimate_single_distance",
    "compute_boundary_distance_curve",
]
