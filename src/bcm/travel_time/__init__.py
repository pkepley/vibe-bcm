"""Swappable Travel-Time Oracle backends for Boundary Distance Function (BDF) reconstruction."""

from __future__ import annotations

from bcm.travel_time.analytical import AnalyticalOracle
from bcm.travel_time.base import (
    BoundaryDistanceProvider,
    TravelTimeOracle,
    build_travel_time_oracle,
    oracle_boundary_distance_provider,
)
from bcm.travel_time.fenicsx_eikonal import EikonalSolveDiagnostics, FEniCSxEikonalOracle

__all__ = [
    "BoundaryDistanceProvider",
    "TravelTimeOracle",
    "AnalyticalOracle",
    "FEniCSxEikonalOracle",
    "EikonalSolveDiagnostics",
    "build_travel_time_oracle",
    "oracle_boundary_distance_provider",
]
