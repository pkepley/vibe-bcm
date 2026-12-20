"""Per-ray 1D cubic smoothing spline differentiation and wave speed recovery."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline, LinearNDInterpolator, make_smoothing_spline

from bcm.inversion.coord_transform import CoordinateTransformResult


@dataclass
class WaveSpeedResult:
    """Recovered wave speed ``c_hat(Phi_{c,h}(y_i, s_j)) = ||d/ds Phi_hat(y_i, s_j)||_e``."""

    coords: np.ndarray  # shape (N_y, N_s, 2), evaluation points (raw or smoothed)
    coords_smoothed: np.ndarray  # shape (N_y, N_s, 2), spline-evaluated Phi_hat(y_i, s_j)
    dphi_ds: np.ndarray  # shape (N_y, N_s, 2), spline derivatives d/ds Phi_hat
    c_hat: np.ndarray  # shape (N_y, N_s), |dphi_ds|_e
    valid_mask: np.ndarray  # shape (N_y, N_s), bool
    spline_params: dict[str, Any]  # smoothing lam / fit diagnostics per ray


def _compute_jacobian_determinant(
    coords_sm: np.ndarray,
    dphi_ds: np.ndarray,
    valid_mask: np.ndarray,
    *,
    periodic_y: bool = False,
) -> np.ndarray:
    """Compute 2D finite-difference Jacobian ``det[d_y Phi_hat, d_s Phi_hat]`` across rays."""
    n_y, n_s, _ = coords_sm.shape
    det_j = np.full((n_y, n_s), np.nan, dtype=np.float64)
    if n_y < 2:
        return det_j

    for j in range(n_s):
        for i in range(n_y):
            if not valid_mask[i, j]:
                continue
            i_prev = (i - 1) % n_y if periodic_y else (i - 1)
            i_next = (i + 1) % n_y if periodic_y else (i + 1)
            has_prev = (0 <= i_prev < n_y) and bool(valid_mask[i_prev, j])
            has_next = (0 <= i_next < n_y) and bool(valid_mask[i_next, j])

            if has_prev and has_next:
                dphi_dy = 0.5 * (coords_sm[i_next, j] - coords_sm[i_prev, j])
            elif has_next:
                dphi_dy = coords_sm[i_next, j] - coords_sm[i, j]
            elif has_prev:
                dphi_dy = coords_sm[i, j] - coords_sm[i_prev, j]
            else:
                continue

            ds = dphi_ds[i, j]
            det_j[i, j] = float(dphi_dy[0] * ds[1] - dphi_dy[1] * ds[0])
    return det_j


def recover_wave_speed(
    coord_result: CoordinateTransformResult,
    *,
    lam: float | None = None,
    anchor_boundary: bool = True,
    use_smoothed_coords: bool = True,
    mask_jacobian_folds: bool = False,
    periodic_y: bool = False,
) -> WaveSpeedResult:
    """Differentiate ``Phi_{c,h}(y_i, s_j)`` along each normal ray ``y_i`` via 1D cubic smoothing splines.

    Parameters
    ----------
    coord_result:
        Output of ``reconstruct_coordinate_transform``.
    lam:
        Smoothing penalty passed to ``scipy.interpolate.make_smoothing_spline``. ``None``
        selects the smoothing parameter automatically via Generalized Cross-Validation (GCV).
    anchor_boundary:
        If True (default), prepends the exact known surface point ``(s_eff = 0.0, y_i)`` to
        stabilize the spline derivative near ``s -> 0`` without using any information about ``c``.
    use_smoothed_coords:
        If True (default), ``WaveSpeedResult.coords`` stores the spline-smoothed coordinates
        ``coords_smoothed``; otherwise stores raw ``coord_result.coords``.
    mask_jacobian_folds:
        If True, computes ``det[d_y Phi_hat, d_s Phi_hat]`` and masks sign-flipped cut-locus
        fold points out of ``valid_mask``.
    periodic_y:
        Set True for closed boundaries (e.g., full circle) so finite differences in ``y`` wrap
        cyclically when ``mask_jacobian_folds=True``.
    """
    if lam is not None and float(lam) < 0.0:
        raise ValueError(f"Spline smoothing parameter lam must be >= 0 or None, got {lam}.")

    n_y, n_s, _ = coord_result.coords.shape
    s_eff = np.asarray(coord_result.s_eff, dtype=np.float64).reshape(n_s)
    y_coords = np.asarray(coord_result.y_coords, dtype=np.float64).reshape(n_y, 2)

    coords_sm = np.full((n_y, n_s, 2), np.nan, dtype=np.float64)
    dphi_ds = np.full((n_y, n_s, 2), np.nan, dtype=np.float64)
    valid_mask = np.zeros((n_y, n_s), dtype=bool)

    per_ray_n_pts = np.zeros(n_y, dtype=np.int32)
    per_ray_method: list[str] = []
    per_ray_rms = np.full((n_y, 2), np.nan, dtype=np.float64)

    for i in range(n_y):
        mask_i = np.asarray(coord_result.valid_mask[i], dtype=bool) & np.all(
            np.isfinite(coord_result.coords[i]), axis=1
        )
        idx_v = np.flatnonzero(mask_i)
        if idx_v.size < 4:
            per_ray_method.append("skipped")
            continue

        # Sort by strictly increasing s_eff in case s_grid was unsorted
        order = np.argsort(s_eff[idx_v])
        idx_v = idx_v[order]
        s_v = s_eff[idx_v]
        x_v = coord_result.coords[i, idx_v, :]  # (m, 2)

        if anchor_boundary and float(s_v[0]) > 0.0:
            s_fit = np.concatenate([np.array([0.0], dtype=np.float64), s_v])
            x_fit = np.vstack([y_coords[i : i + 1, :], x_v])
        else:
            s_fit = s_v
            x_fit = x_v

        per_ray_n_pts[i] = int(s_fit.size)
        use_smoothing = s_fit.size >= 5
        per_ray_method.append("make_smoothing_spline" if use_smoothing else "cubic_spline_fallback")

        for k in range(2):
            if use_smoothing:
                spl = make_smoothing_spline(s_fit, x_fit[:, k], lam=lam)
            else:
                spl = CubicSpline(s_fit, x_fit[:, k], bc_type="not-a-knot")
            x_eval = np.asarray(spl(s_v), dtype=np.float64)
            dx_eval = np.asarray(spl.derivative(1)(s_v), dtype=np.float64)
            coords_sm[i, idx_v, k] = x_eval
            dphi_ds[i, idx_v, k] = dx_eval
            per_ray_rms[i, k] = float(np.sqrt(np.mean((x_eval - x_v[:, k]) ** 2)))

        valid_mask[i, idx_v] = True

    c_hat = np.full((n_y, n_s), np.nan, dtype=np.float64)
    c_hat[valid_mask] = np.hypot(dphi_ds[valid_mask, 0], dphi_ds[valid_mask, 1])

    n_folds_masked = 0
    det_j: np.ndarray | None = None
    if mask_jacobian_folds and n_y >= 2:
        det_j = _compute_jacobian_determinant(coords_sm, dphi_ds, valid_mask, periodic_y=periodic_y)
        # Infer expected orientation sign from shallowest valid depth slice(s)
        expected_sign = 0.0
        for j in range(n_s):
            vals_j = det_j[:, j]
            fin_j = vals_j[np.isfinite(vals_j) & (np.abs(vals_j) > 1e-14)]
            if fin_j.size > 0:
                med = float(np.median(fin_j))
                if abs(med) > 1e-14:
                    expected_sign = 1.0 if med > 0.0 else -1.0
                    break
        if expected_sign != 0.0:
            fold = valid_mask & np.isfinite(det_j) & ((det_j * expected_sign) <= 0.0)
            n_folds_masked = int(np.sum(fold))
            valid_mask = valid_mask & (~fold)
            c_hat[~valid_mask] = np.nan

    out_coords = coords_sm.copy() if use_smoothed_coords else coord_result.coords.copy()
    out_coords[~valid_mask, :] = np.nan

    spline_params: dict[str, Any] = {
        "lam": lam,
        "anchor_boundary": bool(anchor_boundary),
        "use_smoothed_coords": bool(use_smoothed_coords),
        "mask_jacobian_folds": bool(mask_jacobian_folds),
        "periodic_y": bool(periodic_y),
        "per_ray_n_points": per_ray_n_pts,
        "per_ray_method": per_ray_method,
        "per_ray_fit_rms": per_ray_rms,
        "n_folds_masked": n_folds_masked,
    }
    if det_j is not None:
        spline_params["jacobian_det"] = det_j

    return WaveSpeedResult(
        coords=out_coords,
        coords_smoothed=coords_sm,
        dphi_ds=dphi_ds,
        c_hat=c_hat,
        valid_mask=valid_mask,
        spline_params=spline_params,
    )


def interpolate_to_cartesian(
    ws_result: WaveSpeedResult,
    x1_grid: np.ndarray,
    x2_grid: np.ndarray,
) -> np.ndarray:
    """Interpolate valid recovered wave speeds ``c_hat`` onto a Cartesian grid using ``LinearNDInterpolator``.

    Accepts either two 1D coordinate axes ``(x1_grid, x2_grid)`` (evaluated on
    ``np.meshgrid(x1_grid, x2_grid, indexing='xy')``, returning shape ``(len(x2), len(x1))``)
    or two 2D meshgrid arrays of identical shape. Points outside the convex hull of valid
    reconstructed coordinates receive ``NaN``.
    """
    x1 = np.asarray(x1_grid, dtype=np.float64)
    x2 = np.asarray(x2_grid, dtype=np.float64)
    if x1.ndim == 1 and x2.ndim == 1:
        X1, X2 = np.meshgrid(x1, x2, indexing="xy")
    elif x1.ndim == 2 and x2.ndim == 2 and x1.shape == x2.shape:
        X1, X2 = x1, x2
    else:
        raise ValueError(
            f"x1_grid and x2_grid must both be 1D axes or matching 2D grids, got {x1.shape} and {x2.shape}."
        )

    mask = (
        np.asarray(ws_result.valid_mask, dtype=bool)
        & np.isfinite(ws_result.c_hat)
        & np.all(np.isfinite(ws_result.coords), axis=2)
    )
    pts = ws_result.coords[mask]
    vals = ws_result.c_hat[mask]
    if pts.shape[0] < 3:
        return np.full(X1.shape, np.nan, dtype=np.float64)

    interp = LinearNDInterpolator(pts, vals, fill_value=np.nan)
    return np.asarray(interp(X1, X2), dtype=np.float64)
