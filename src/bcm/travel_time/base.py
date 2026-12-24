"""Solver-agnostic Travel-Time Oracle interface, normal-geodesic ODE tracer, and backend factory."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
import math
from typing import Any, Literal

import numpy as np
from scipy.integrate import solve_ivp


BoundaryDistanceProvider = Callable[[np.ndarray], np.ndarray]
"""Callable mapping boundary coordinates ``pts_gamma`` of shape ``(N, d)`` to symmetric ``(N, N)`` distances."""


class _GeodesicSpeedError(RuntimeError):
    """Internal exception raised when a geodesic ray enters a region with non-positive speed."""


class TravelTimeOracle(ABC):
    """Solver-agnostic interface for Riemannian travel times ``d_g(x, y)`` under ``g = c^{-2} e``."""

    @abstractmethod
    def distance_from_point(self, x0: np.ndarray, eval_pts: np.ndarray) -> np.ndarray:
        """Return ``d_g(x0, p)`` for each point ``p`` in ``eval_pts`` of shape ``(M, d)``."""

    @abstractmethod
    def distance_to_gamma(self, eval_pts: np.ndarray) -> np.ndarray:
        """Return ``d_g(p, Gamma)`` for each point ``p`` in ``eval_pts`` of shape ``(M, d)``."""

    @abstractmethod
    def boundary_distance_matrix(self, pts_gamma: np.ndarray) -> np.ndarray:
        """Return symmetric ``(N, N)`` matrix ``D[i, j] = d_g(pts_gamma[i], pts_gamma[j])``."""

    @abstractmethod
    def exact_domain_volume(
        self,
        tau_fn: Callable[[np.ndarray], np.ndarray],
        *,
        volume_weight: Literal["euclidean", "riemannian"] = "euclidean",
    ) -> float:
        """Return Euclidean ``Vol_e(M(tau))`` or Riemannian ``Vol_g(M(tau)) = int_{M(tau)} c^{-2} dx``."""

    @abstractmethod
    def contains_point(self, x: np.ndarray) -> bool:
        """Return ``True`` if point ``x`` lies inside (or on the boundary of) ``Omega``."""

    def normal_geodesic_point(
        self,
        y: np.ndarray,
        inward_normal: np.ndarray,
        s: float,
        c_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    ) -> np.ndarray:
        """Integrate the Hamiltonian normal geodesic ODE from ``t = 0`` to ``t = s``.

        Solves:
            ``dx/dt = c(x)^2 * p``,   ``dp/dt = -grad_c(x) / c(x)``,
            ``x(0) = y``,             ``p(0) = inward_normal / c(y)``.

        Uses ``scipy.integrate.solve_ivp(..., method="DOP853", rtol=1e-10, atol=1e-12)``.
        Raises ``RuntimeError`` if the ray exits ``Omega`` before ``t = s``.
        """
        s_val = float(s)
        if s_val < 0.0:
            raise ValueError(f"Geodesic depth s must be non-negative, got {s_val}.")

        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        d = int(y_arr.size)
        if d not in (2, 3):
            raise ValueError(f"Expected 2D or 3D boundary point y, got shape {y_arr.shape}.")

        nu = np.asarray(inward_normal, dtype=np.float64).reshape(-1)
        if nu.size != d:
            raise ValueError(f"inward_normal dimension {nu.size} does not match y dimension {d}.")
        nu_norm = float(np.linalg.norm(nu))
        if nu_norm <= 0.0:
            raise ValueError("inward_normal must be non-zero.")
        nu = nu / nu_norm

        if s_val == 0.0:
            return y_arr.copy()

        c0, _ = c_and_grad(y_arr)
        c0 = float(c0)
        if not (math.isfinite(c0) and c0 > 0.0):
            raise ValueError(f"Wave speed c(y) must be positive, got {c0}.")

        state0 = np.concatenate([y_arr, nu / c0])

        def _rhs(_t: float, state: np.ndarray) -> np.ndarray:
            x = state[:d]
            p = state[d:]
            c_val, grad_c = c_and_grad(x)
            c_f = float(c_val)
            if not (math.isfinite(c_f) and c_f > 0.0):
                raise _GeodesicSpeedError(f"Non-positive wave speed c={c_f} along geodesic at x={x}.")
            g_arr = np.asarray(grad_c, dtype=np.float64).reshape(d)
            dx_dt = (c_f * c_f) * p
            dp_dt = -g_arr / c_f
            return np.concatenate([dx_dt, dp_dt])

        try:
            sol = solve_ivp(
                _rhs,
                (0.0, s_val),
                state0,
                method="DOP853",
                rtol=1e-10,
                atol=1e-12,
                dense_output=True,
            )
        except _GeodesicSpeedError as exc:
            raise RuntimeError(f"Normal geodesic ray exited valid wave-speed region: {exc}") from exc

        if not sol.success:
            raise RuntimeError(f"Normal geodesic ODE integration failed: {sol.message}")

        # Verify the ray remains inside Omega along (0, s] (skip tiny t ~ 0 curved-boundary sagitta)
        n_check = max(32, int(math.ceil(s_val / 0.01)))
        t_check = np.linspace(1e-2 * s_val, s_val, n_check)
        pts_dense = sol.sol(t_check)[:d, :].T  # (n_check, d)
        for t_i, pt in zip(t_check, pts_dense, strict=True):
            if not self.contains_point(pt):
                raise RuntimeError(
                    f"Normal geodesic from y={y_arr.tolist()} exited Omega at t={t_i:.6f} (x={pt.tolist()})."
                )

        x_end = np.asarray(sol.y[:d, -1], dtype=np.float64)
        if not self.contains_point(x_end):
            raise RuntimeError(
                f"Normal geodesic endpoint x(y, {s_val})={x_end.tolist()} lies outside Omega."
            )
        return x_end

    def true_bdf(
        self,
        y: np.ndarray,
        inward_normal: np.ndarray,
        s: float,
        z_pts: np.ndarray,
        c_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
        cut_locus_tol: float = 5e-3,
    ) -> np.ndarray:
        """Trace ``x(y, s)``, assert ``|d_g(x(y, s), Gamma) - s| < cut_locus_tol``, return ``d_g(x(y, s), z_pts)``."""
        x_ys = self.normal_geodesic_point(y, inward_normal, s, c_and_grad)
        d_gamma = float(self.distance_to_gamma(x_ys.reshape(1, -1))[0])
        err = abs(d_gamma - float(s))
        if err >= float(cut_locus_tol):
            raise ValueError(
                f"Cut-locus / oracle consistency check failed at x(y, s={s}): "
                f"d_g(x(y,s), Gamma)={d_gamma:.6f}, |d_g - s|={err:.6e} >= tol={cut_locus_tol:.6e}."
            )
        return self.distance_from_point(x_ys, z_pts)


def oracle_boundary_distance_provider(oracle: TravelTimeOracle) -> BoundaryDistanceProvider:
    """Wrap a ``TravelTimeOracle`` as a ``BoundaryDistanceProvider`` callable ``(pts_gamma) -> D_gamma``."""
    return oracle.boundary_distance_matrix


def build_travel_time_oracle(backend: str = "fenicsx", **kwargs: Any) -> TravelTimeOracle:
    """Factory constructing a ``TravelTimeOracle`` backend (``"fenicsx"`` or ``"analytical"``)."""
    key = str(backend).strip().lower()
    if key == "fenicsx":
        from bcm.travel_time.fenicsx_eikonal import FEniCSxEikonalOracle

        return FEniCSxEikonalOracle(**kwargs)
    if key == "analytical":
        from bcm.travel_time.analytical import AnalyticalOracle

        return AnalyticalOracle(**kwargs)
    raise ValueError(f"Unsupported travel-time oracle backend {backend!r}; expected 'fenicsx' or 'analytical'.")
