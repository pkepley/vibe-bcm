"""Background-calibrated Tikhonov volume estimation for inverse obstacle detection (arXiv:1210.0689)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp

from bcm.bdf.tau_profiles import make_tau_slab
from bcm.connecting import ConnectingLinearOperator, assemble_connecting_matrix
from bcm.control import (
    BCVolumeEstimator,
    build_spacetime_gram,
    build_spacetime_sobolev_gram,
    compute_support_mask,
)
from bcm.forward import TraceDataset
from bcm.validation import check_generalized_spectrum


@dataclass(frozen=True)
class CalibratedVolumePoint:
    """Calibrated volume evaluation for a single boundary support profile ``tau``."""

    v_obstacle: float
    v_background: float
    delta_v: float
    alpha: float
    n_active: int


@dataclass(frozen=True)
class SlabCalibrationResult:
    """Calibrated slab volume curve across constant profiles ``tau_r == r``."""

    radii: np.ndarray
    v_obstacle: np.ndarray
    v_background: np.ndarray
    delta_v: np.ndarray
    alpha: float


def _validate_compatible_datasets(
    ds_obs: TraceDataset,
    ds_bg: TraceDataset,
) -> None:
    """Verify that obstacle and background datasets share PDE/BC type and control discretization."""
    if ds_obs.bc_type != ds_bg.bc_type:
        raise ValueError(
            f"Dataset bc_type mismatch: obstacle={ds_obs.bc_type!r} vs background={ds_bg.bc_type!r}."
        )
    if ds_obs.pde_form != ds_bg.pde_form:
        raise ValueError(
            f"Dataset pde_form mismatch: obstacle={ds_obs.pde_form!r} vs background={ds_bg.pde_form!r}."
        )
    if not np.isclose(ds_obs.T, ds_bg.T, rtol=1e-12, atol=1e-14):
        raise ValueError(f"Dataset T mismatch: obstacle={ds_obs.T} vs background={ds_bg.T}.")
    if ds_obs.n_ts != ds_bg.n_ts or not np.isclose(ds_obs.dt_s, ds_bg.dt_s, rtol=1e-12, atol=1e-14):
        raise ValueError(
            f"Temporal spline basis mismatch: obstacle=(n_ts={ds_obs.n_ts}, dt_s={ds_obs.dt_s}) "
            f"vs background=(n_ts={ds_bg.n_ts}, dt_s={ds_bg.dt_s})."
        )
    if ds_obs.spline_degree != ds_bg.spline_degree or ds_obs.right_unclamped != ds_bg.right_unclamped:
        raise ValueError(
            f"Spline configuration mismatch: obstacle=(deg={ds_obs.spline_degree}, "
            f"ru={ds_obs.right_unclamped}) vs background=(deg={ds_bg.spline_degree}, "
            f"ru={ds_bg.right_unclamped})."
        )
    if ds_obs.n_xs != ds_bg.n_xs:
        raise ValueError(
            f"Spatial control dimension mismatch: obstacle n_xs={ds_obs.n_xs} vs background n_xs={ds_bg.n_xs}."
        )
    if not np.allclose(ds_obs.b_x, ds_bg.b_x, rtol=1e-8, atol=1e-10):
        raise ValueError(
            "Obstacle and background datasets have incompatible spatial RHS vectors b_x; "
            "both datasets must share the same boundary control basis on Gamma."
        )
    gx_diff = np.max(np.abs((ds_obs.G_x - ds_bg.G_x).toarray())) if ds_obs.n_xs > 0 else 0.0
    gx_scale = max(float(np.max(np.abs(ds_bg.G_x.toarray()))), 1.0) if ds_obs.n_xs > 0 else 1.0
    if gx_diff > 1e-8 * gx_scale:
        raise ValueError(
            f"Obstacle and background datasets have incompatible spatial Gram matrices G_x "
            f"(max abs diff={gx_diff:.3e})."
        )


class CalibratedVolumeEstimator:
    """Background-calibrated Tikhonov volume estimator ``Delta V_alpha(tau) = V_alpha^Sigma(tau) - V_alpha^0(tau)``.

    Wraps an obstacle dataset ``Lambda_Sigma`` and a simulated obstacle-free background dataset
    ``Lambda_0`` sharing the same ``bc_type``, ``pde_form``, and spatial control basis on ``Gamma``
    (while allowing independent, non-nested FEM meshes to prevent inverse crime).

    Works identically for both N-to-D (``bc_type='neumann'``) and D-to-N (``bc_type='dirichlet'``)
    and for both ``pde_form='divergence'`` (``dV = dx``) and ``pde_form='non_divergence'``
    (``dV = c^{-2} dx``).
    """

    def __init__(
        self,
        dataset_obstacle: TraceDataset,
        dataset_background: TraceDataset,
        *,
        control_space: Any | None = None,
        K_obstacle: np.ndarray | ConnectingLinearOperator | None = None,
        K_background: np.ndarray | ConnectingLinearOperator | None = None,
        G: sp.spmatrix | None = None,
        quadrature: str = "simpson",
        solver: str = "direct",
        preconditioner: str = "gram_lu",
        support_mode: str = "strict",
        tol: float = 1e-12,
        sobolev_beta_t: float = 0.0,
        sobolev_beta_x: float = 0.0,
        cache_by_mask: bool = True,
    ) -> None:
        _validate_compatible_datasets(dataset_obstacle, dataset_background)

        space = (
            control_space
            if control_space is not None
            else (
                dataset_obstacle.control_basis
                if dataset_obstacle.control_basis is not None
                else dataset_background.control_basis
            )
        )
        if space is None:
            raise ValueError(
                "control_space must be provided when datasets do not carry a GeometricBoundaryBasis "
                "(e.g. exact_galerkin mode)."
            )

        self.dataset_obstacle = dataset_obstacle
        self.dataset_background = dataset_background
        self.basis = dataset_obstacle.basis
        self.control_space = space
        self.bc_type = str(dataset_obstacle.bc_type)
        self.pde_form = str(dataset_obstacle.pde_form)
        self.T = float(dataset_obstacle.T)
        self.support_mode = str(support_mode)
        self.tol = float(tol)

        if K_obstacle is None:
            K_obstacle = assemble_connecting_matrix(
                dataset_obstacle.D,
                self.basis,
                dataset_obstacle.grid,
                quadrature=quadrature,
            ).K_tilde
        if K_background is None:
            K_background = assemble_connecting_matrix(
                dataset_background.D,
                self.basis,
                dataset_background.grid,
                quadrature=quadrature,
            ).K_tilde
        self.K_obstacle = K_obstacle
        self.K_background = K_background

        if G is None:
            G_t = self.basis.gram_matrix()
            G_x = dataset_background.G_x
            if float(sobolev_beta_t) > 0.0 or float(sobolev_beta_x) > 0.0:
                K_t = self.basis.stiffness_matrix() if float(sobolev_beta_t) > 0.0 else None
                K_x = getattr(space, "K_x", None) if float(sobolev_beta_x) > 0.0 else None
                G_mat = build_spacetime_sobolev_gram(
                    G_t,
                    G_x,
                    K_t=K_t,
                    K_x=K_x,
                    beta_t=float(sobolev_beta_t),
                    beta_x=float(sobolev_beta_x),
                )
            else:
                G_mat = build_spacetime_gram(G_t, G_x)
        else:
            G_mat = G.tocsc()
        self.G = G_mat

        est_kwargs: dict[str, Any] = {
            "quadrature": quadrature,
            "solver": solver,
            "preconditioner": preconditioner,
            "support_mode": support_mode,
            "tol": tol,
            "cache_by_mask": cache_by_mask,
        }
        self.obstacle_estimator = BCVolumeEstimator.from_dataset(
            dataset_obstacle,
            K_obstacle,
            self.G,
            control_space=space,
            **est_kwargs,
        )
        self.background_estimator = BCVolumeEstimator.from_dataset(
            dataset_background,
            K_background,
            self.G,
            control_space=space,
            **est_kwargs,
        )

    def clear_cache(self) -> None:
        """Clear cached control solves on both obstacle and background estimators."""
        self.obstacle_estimator.clear_cache()
        self.background_estimator.clear_cache()

    def obstacle_spd_floor(
        self,
        tau_fn: float | int | Callable[[np.ndarray], np.ndarray] | Any | None = None,
    ) -> float:
        """Return the minimum ``alpha`` needed for ``K_tilde_tau^Sigma + alpha G_tau`` to be PSD."""
        if tau_fn is None:
            active = None
        else:
            active = compute_support_mask(
                self.basis,
                self.control_space,
                tau_fn,
                tol=self.tol,
                support_mode=self.support_mode,
            )
        rep = check_generalized_spectrum(self.K_obstacle, self.G, active_indices=active)
        return float(rep.spd_alpha_floor)

    def background_spd_floor(
        self,
        tau_fn: float | int | Callable[[np.ndarray], np.ndarray] | Any | None = None,
    ) -> float:
        """Return the minimum ``alpha`` needed for ``K_tilde_tau^0 + alpha G_tau`` to be PSD."""
        if tau_fn is None:
            active = None
        else:
            active = compute_support_mask(
                self.basis,
                self.control_space,
                tau_fn,
                tol=self.tol,
                support_mode=self.support_mode,
            )
        rep = check_generalized_spectrum(self.K_background, self.G, active_indices=active)
        return float(rep.spd_alpha_floor)

    def spd_alpha_floor(
        self,
        tau_fn: float | int | Callable[[np.ndarray], np.ndarray] | Any | None = None,
    ) -> float:
        """Return ``max(obstacle_spd_floor, background_spd_floor)`` so both systems are guaranteed PSD."""
        return max(self.obstacle_spd_floor(tau_fn), self.background_spd_floor(tau_fn))

    def estimate(
        self,
        tau_fn: float | int | Callable[[np.ndarray], np.ndarray] | Any,
        alpha: float,
    ) -> CalibratedVolumePoint:
        """Evaluate ``(V_alpha^Sigma(tau), V_alpha^0(tau), Delta V_alpha(tau))`` for profile ``tau``."""
        res_obs = self.obstacle_estimator.solve_for_tau(tau_fn, alpha, compute_residual=False)
        res_bg = self.background_estimator.solve_for_tau(tau_fn, alpha, compute_residual=False)
        v_obs = float(res_obs.volume_estimate)
        v_bg = float(res_bg.volume_estimate)
        return CalibratedVolumePoint(
            v_obstacle=v_obs,
            v_background=v_bg,
            delta_v=v_obs - v_bg,
            alpha=float(alpha),
            n_active=int(res_obs.active_indices.size),
        )

    def volume_difference(
        self,
        tau_fn: float | int | Callable[[np.ndarray], np.ndarray] | Any,
        alpha: float,
    ) -> float:
        """Return calibrated volume difference ``Delta V_alpha(tau) = V_alpha^Sigma(tau) - V_alpha^0(tau)``."""
        return float(self.estimate(tau_fn, alpha).delta_v)

    def evaluate_slab_curve(
        self,
        radii: Sequence[float] | np.ndarray,
        alpha: float,
    ) -> SlabCalibrationResult:
        """Evaluate calibrated volume differences across constant slab profiles ``tau_r == r``."""
        r_arr = np.asarray(radii, dtype=np.float64).reshape(-1)
        v_obs = np.empty(r_arr.size, dtype=np.float64)
        v_bg = np.empty(r_arr.size, dtype=np.float64)
        dv = np.empty(r_arr.size, dtype=np.float64)
        for idx, r_val in enumerate(r_arr):
            tau_slab = make_tau_slab(float(r_val), self.T)
            pt = self.estimate(tau_slab, alpha)
            v_obs[idx] = pt.v_obstacle
            v_bg[idx] = pt.v_background
            dv[idx] = pt.delta_v
        return SlabCalibrationResult(
            radii=r_arr.copy(),
            v_obstacle=v_obs,
            v_background=v_bg,
            delta_v=dv,
            alpha=float(alpha),
        )
