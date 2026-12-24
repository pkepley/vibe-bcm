"""Configuration dataclasses and result containers for the wave solver."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np


VALID_TIME_METHODS = frozenset({"newmark", "yoshida4", "suzuki4", "yoshida6", "rk4"})
VALID_MASS_SOLVERS = frozenset({"auto", "same", "direct", "cg_jacobi", "cg_icc"})
VALID_DIRICHLET_METHODS = frozenset({"lifting", "nitsche"})
VALID_LAGRANGE_VARIANTS = frozenset(
    {
        "auto",
        "equispaced",
        "gll_warped",
        "gll_isaac",
        "gll_centroid",
        "gl_warped",
        "gl_isaac",
        "gl_centroid",
        "chebyshev_warped",
        "chebyshev_isaac",
        "chebyshev_centroid",
        "bernstein",
        "legendre",
    }
)


@dataclass(frozen=True)
class TimeStepperConfig:
    """Configuration for wave-equation time integration.

    Supported ``method`` values:
    - ``"newmark"`` (default): Newmark-(beta, gamma) in acceleration form.
      For ``gamma = 0.5`` the scheme is second-order accurate and non-dissipative:
      - ``beta = 0.5``: implicit Newmark-beta (unconditionally stable, 2nd-order)
      - ``beta = 0.25``: average acceleration / Crank-Nicolson (unconditionally stable, 2nd-order, exact energy)
      - ``beta = 0.0``: explicit central difference / leapfrog (conditionally stable via CFL)
    - ``"yoshida4"``: 4th-order 3-stage symmetric Yoshida composition of Crank-Nicolson
      (unconditionally stable, real SPD solves, exact discrete energy conservation).
    - ``"suzuki4"``: 4th-order 5-stage symmetric Suzuki fractal composition of Crank-Nicolson
      (unconditionally stable, real SPD solves, exact energy, all substeps inside ``[t_n, t_{n+1}]``).
    - ``"yoshida6"``: 6th-order 7-stage symmetric Yoshida composition of Crank-Nicolson
      (unconditionally stable, real SPD solves, exact discrete energy conservation).
    - ``"rk4"``: classical 4th-order explicit Runge-Kutta on the first-order system
      (conditionally stable with ``dt_crit = 2*sqrt(2) / sqrt(lambda_max)``).
    """

    dt: float
    t_end: float
    beta: float = 0.25
    gamma: float = 0.5
    n_steps: int | None = None
    method: str = "newmark"

    def __post_init__(self) -> None:
        if self.dt <= 0.0:
            raise ValueError(f"dt must be positive, got {self.dt}")
        if self.t_end < 0.0:
            raise ValueError(f"t_end must be non-negative, got {self.t_end}")
        if self.beta < 0.0:
            raise ValueError(f"beta must be non-negative, got {self.beta}")
        if self.gamma < 0.0:
            raise ValueError(f"gamma must be non-negative, got {self.gamma}")
        if self.n_steps is not None and self.n_steps < 0:
            raise ValueError(f"n_steps must be non-negative, got {self.n_steps}")
        if self.method not in VALID_TIME_METHODS:
            raise ValueError(
                f"method must be one of {sorted(VALID_TIME_METHODS)}, got {self.method!r}"
            )

    @property
    def num_steps(self) -> int:
        if self.n_steps is not None:
            return self.n_steps
        if self.t_end == 0.0:
            return 0
        exact = self.t_end / self.dt
        rounded = round(exact)
        if abs(rounded * self.dt - self.t_end) <= 1e-10 * max(1.0, self.t_end):
            return max(1, int(rounded))
        return max(1, int(math.ceil(exact - 1e-12)))

    @property
    def is_explicit(self) -> bool:
        return self.method == "rk4" or (self.method == "newmark" and self.beta == 0.0)

    @property
    def is_composition(self) -> bool:
        return self.method in {"yoshida4", "suzuki4", "yoshida6"}

    @property
    def is_unconditionally_stable(self) -> bool:
        if self.is_composition:
            return True
        if self.method == "rk4":
            return False
        return self.gamma >= 0.5 - 1e-14 and self.beta >= 0.25 * (self.gamma + 0.5) ** 2 - 1e-14

    @property
    def order(self) -> int:
        """Nominal temporal accuracy order of the configured time integrator."""
        if self.method == "yoshida6":
            return 6
        if self.method in {"yoshida4", "suzuki4", "rk4"}:
            return 4
        return 2 if abs(self.gamma - 0.5) <= 1e-14 else 1

    @classmethod
    def newmark_half(cls, dt: float, t_end: float, n_steps: int | None = None) -> TimeStepperConfig:
        """Implicit Newmark with beta=1/2, gamma=1/2 (unconditionally stable, 2nd-order)."""
        return cls(dt=dt, t_end=t_end, beta=0.5, gamma=0.5, n_steps=n_steps, method="newmark")

    @classmethod
    def average_acceleration(
        cls, dt: float, t_end: float, n_steps: int | None = None
    ) -> TimeStepperConfig:
        """Implicit Newmark with beta=1/4, gamma=1/2 (trapezoidal / Crank-Nicolson)."""
        return cls(dt=dt, t_end=t_end, beta=0.25, gamma=0.5, n_steps=n_steps, method="newmark")

    @classmethod
    def central_difference(
        cls, dt: float, t_end: float, n_steps: int | None = None
    ) -> TimeStepperConfig:
        """Explicit central difference / leapfrog (beta=0, gamma=1/2; CFL-limited)."""
        return cls(dt=dt, t_end=t_end, beta=0.0, gamma=0.5, n_steps=n_steps, method="newmark")

    @classmethod
    def yoshida4(cls, dt: float, t_end: float, n_steps: int | None = None) -> TimeStepperConfig:
        """4th-order 3-stage symmetric Yoshida composition of Crank-Nicolson (unconditionally stable)."""
        return cls(dt=dt, t_end=t_end, beta=0.25, gamma=0.5, n_steps=n_steps, method="yoshida4")

    @classmethod
    def suzuki4(cls, dt: float, t_end: float, n_steps: int | None = None) -> TimeStepperConfig:
        """4th-order 5-stage symmetric Suzuki composition of Crank-Nicolson (substeps in [t_n, t_{n+1}])."""
        return cls(dt=dt, t_end=t_end, beta=0.25, gamma=0.5, n_steps=n_steps, method="suzuki4")

    @classmethod
    def yoshida6(cls, dt: float, t_end: float, n_steps: int | None = None) -> TimeStepperConfig:
        """6th-order 7-stage symmetric Yoshida composition of Crank-Nicolson (unconditionally stable)."""
        return cls(dt=dt, t_end=t_end, beta=0.25, gamma=0.5, n_steps=n_steps, method="yoshida6")

    @classmethod
    def rk4(cls, dt: float, t_end: float, n_steps: int | None = None) -> TimeStepperConfig:
        """4th-order explicit classical Runge-Kutta (conditionally stable via CFL)."""
        return cls(dt=dt, t_end=t_end, beta=0.0, gamma=0.5, n_steps=n_steps, method="rk4")


@dataclass(frozen=True)
class SolverConfig:
    """Spatial discretization, linear solver, and recording configuration."""

    degree: int = 1
    mass_lumping: bool = False
    linear_solver: str = "direct"
    petsc_options: dict[str, Any] | None = None
    record_every: int = 1
    record_velocity: bool = False
    compute_energy: bool = False
    check_cfl: bool = True
    cfl_power_iters: int = 60
    source_space_degree: int | None = None
    lagrange_variant: str = "auto"
    quadrature_degree: int | None = None
    quadrature_rule: str | None = None
    mass_solver: str = "auto"
    dirichlet_method: str = "lifting"
    nitsche_gamma_factor: float = 4.0

    def __post_init__(self) -> None:
        if self.degree < 1:
            raise ValueError(f"FEM degree must be >= 1, got {self.degree}")
        if self.linear_solver not in {"direct", "cg", "custom"}:
            raise ValueError(
                f"linear_solver must be 'direct', 'cg', or 'custom', got {self.linear_solver!r}"
            )
        if self.record_every < 0:
            raise ValueError(f"record_every must be >= 0, got {self.record_every}")
        if self.lagrange_variant not in VALID_LAGRANGE_VARIANTS:
            raise ValueError(
                f"lagrange_variant must be one of {sorted(VALID_LAGRANGE_VARIANTS)}, "
                f"got {self.lagrange_variant!r}"
            )
        if self.quadrature_degree is not None and self.quadrature_degree < 1:
            raise ValueError(
                f"quadrature_degree must be >= 1 when specified, got {self.quadrature_degree}"
            )
        if self.mass_solver not in VALID_MASS_SOLVERS:
            raise ValueError(
                f"mass_solver must be one of {sorted(VALID_MASS_SOLVERS)}, "
                f"got {self.mass_solver!r}"
            )
        if self.dirichlet_method not in VALID_DIRICHLET_METHODS:
            raise ValueError(
                f"dirichlet_method must be one of {sorted(VALID_DIRICHLET_METHODS)}, "
                f"got {self.dirichlet_method!r}"
            )
        if not (math.isfinite(self.nitsche_gamma_factor) and self.nitsche_gamma_factor > 0.0):
            raise ValueError(
                f"nitsche_gamma_factor must be finite and > 0.0, got {self.nitsche_gamma_factor}"
            )


@dataclass
class SolutionHistory:
    """Recorded solution snapshots, diagnostics, and runtime metrics."""

    times: np.ndarray
    u_snapshots: np.ndarray
    v_snapshots: np.ndarray | None = None
    energies: np.ndarray | None = None
    setup_time: float = 0.0
    solve_time: float = 0.0
    n_steps: int = 0
    dt: float = 0.0
    dt_crit: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def final_time(self) -> float:
        return float(self.times[-1])

    @property
    def final_u(self) -> np.ndarray:
        return self.u_snapshots[-1]
