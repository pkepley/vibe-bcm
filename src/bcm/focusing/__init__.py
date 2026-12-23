"""KKLO artificial point source wave focusing subpackage."""

from __future__ import annotations

from bcm.focusing.operators import (
    apply_cross_connecting_rhs,
    assemble_cross_connecting_matrix,
    assemble_energy_matrix,
    synthesize_boundary_response,
    synthesize_galerkin_trace,
)
from bcm.focusing.solver import (
    FocusingResult,
    build_metric_free_cap_indices,
    build_wave_cap_indices,
    solve_focusing_source,
)
from bcm.focusing.spaces import (
    FocusingTemporalSpace,
    assemble_focusing_gram,
    build_focusing_temporal_space,
)

__all__ = [
    "FocusingTemporalSpace",
    "build_focusing_temporal_space",
    "assemble_focusing_gram",
    "assemble_energy_matrix",
    "assemble_cross_connecting_matrix",
    "synthesize_galerkin_trace",
    "apply_cross_connecting_rhs",
    "synthesize_boundary_response",
    "FocusingResult",
    "build_metric_free_cap_indices",
    "build_wave_cap_indices",
    "solve_focusing_source",
]
