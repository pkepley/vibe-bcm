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
    y_grid_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Compute 2D or 3D finite-difference Jacobian ``det[d_y Phi_hat, d_s Phi_hat]`` across rays."""
    n_y, n_s, gdim = coords_sm.shape
    det_j = np.full((n_y, n_s), np.nan, dtype=np.float64)
    if n_y < 2:
        return det_j

    if gdim == 3:
        if y_grid_shape is None or int(y_grid_shape[0]) * int(y_grid_shape[1]) != n_y:
            return det_j
        nu, nv = int(y_grid_shape[0]), int(y_grid_shape[1])
        c3 = coords_sm.reshape(nu, nv, n_s, 3)
        ds3 = dphi_ds.reshape(nu, nv, n_s, 3)
        v3 = valid_mask.reshape(nu, nv, n_s)
        det3 = np.full((nu, nv, n_s), np.nan, dtype=np.float64)
        for j in range(n_s):
            for iu in range(nu):
                for iv in range(nv):
                    if not v3[iu, iv, j]:
                        continue
                    has_um = iu > 0 and bool(v3[iu - 1, iv, j])
                    has_up = iu + 1 < nu and bool(v3[iu + 1, iv, j])
                    if has_um and has_up:
                        du = 0.5 * (c3[iu + 1, iv, j] - c3[iu - 1, iv, j])
                    elif has_up:
                        du = c3[iu + 1, iv, j] - c3[iu, iv, j]
                    elif has_um:
                        du = c3[iu, iv, j] - c3[iu - 1, iv, j]
                    else:
                        continue
                    has_vm = iv > 0 and bool(v3[iu, iv - 1, j])
                    has_vp = iv + 1 < nv and bool(v3[iu, iv + 1, j])
                    if has_vm and has_vp:
                        dv = 0.5 * (c3[iu, iv + 1, j] - c3[iu, iv - 1, j])
                    elif has_vp:
                        dv = c3[iu, iv + 1, j] - c3[iu, iv, j]
                    elif has_vm:
                        dv = c3[iu, iv, j] - c3[iu, iv - 1, j]
                    else:
                        continue
                    det3[iu, iv, j] = float(np.dot(np.cross(du, dv), ds3[iu, iv, j]))
        return det3.reshape(n_y, n_s)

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


def _estimate_ray_noise_std(s_v: np.ndarray, x_v: np.ndarray) -> np.ndarray:
    """Estimate per-coordinate noise std ``(sigma_0, ..., sigma_{gdim-1})`` via normalized 3rd divided differences."""
    m = int(s_v.size)
    gdim = int(x_v.shape[1])
    if m < 5:
        return np.zeros(gdim, dtype=np.float64)

    # Exact 3rd divided-difference weights on every consecutive 4-point window
    n_win = m - 3
    w = np.empty((n_win, 4), dtype=np.float64)
    for j in range(n_win):
        sj = s_v[j : j + 4]
        for r in range(4):
            denom = 1.0
            for q in range(4):
                if q != r:
                    denom *= float(sj[r] - sj[q])
            w[j, r] = 1.0 / denom
        w[j] /= float(np.linalg.norm(w[j]))

    out = np.zeros(gdim, dtype=np.float64)
    for k in range(gdim):
        # Stack 4-point sliding windows of x_v[:, k]
        xw = np.column_stack([x_v[r : r + n_win, k] for r in range(4)])
        d3 = np.sum(w * xw, axis=1)
        out[k] = 1.4826 * float(np.median(np.abs(d3)))
    return out


def _build_ray_weights(
    volumes_v: np.ndarray,
    *,
    has_anchor: bool,
    volume_weight_power: float = 2.0,
    volume_clip_bounds: tuple[float, float] = (0.2, 2.5),
    anchor_weight: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build normalized inverse-variance spline weights ``(w_fit, w_v)`` from cap volumes ``V_v``.

    Since ``Phi_{c,h} = B(psi, x) / V`` amplifies numerator errors by ``1 / V`` (variance ``~ 1 / V^2``),
    weighting by clipped ``(V / median(V))^power`` down-weights noisy small-volume caps near cut
    loci while keeping ``mean(w_v) == 1.0`` so ``lam`` retains its standard scale.
    """
    pos = volumes_v[np.isfinite(volumes_v) & (volumes_v > 0.0)]
    if pos.size == 0:
        w_v = np.ones(volumes_v.size, dtype=np.float64)
    else:
        v_med = float(np.median(pos))
        v_rel = np.where(np.isfinite(volumes_v) & (volumes_v > 0.0), volumes_v / max(v_med, 1e-30), volume_clip_bounds[0])
        w_raw = np.clip(v_rel, volume_clip_bounds[0], volume_clip_bounds[1]) ** float(volume_weight_power)
        w_v = w_raw / float(np.mean(w_raw))

    if has_anchor:
        w_anc = max(1.0, float(anchor_weight) * float(np.max(w_v)))
        w_fit = np.concatenate([np.array([w_anc], dtype=np.float64), w_v])
    else:
        w_fit = w_v
    return w_fit, w_v


def _fit_discrepancy_guarded_spline(
    s_fit: np.ndarray,
    y_fit: np.ndarray,
    w_fit: np.ndarray | None,
    s_v: np.ndarray,
    y_v: np.ndarray,
    w_v: np.ndarray,
    *,
    sigma_target: float,
    lam_min_bracket: float = 1e-9,
    lam_max_bracket: float = 1e2,
    n_bisect: int = 18,
) -> tuple[Any, float | None, bool]:
    """Fit weighted GCV spline and enforce a Morozov discrepancy floor ``wRMS >= sigma_target``.

    Prevents catastrophic GCV under-smoothing (``lam -> 0``) on short noisy rays (``n_s ~ 25``)
    purely from the data-estimated coordinate noise floor ``sigma_target`` (zero oracle).
    """
    spl_gcv = make_smoothing_spline(s_fit, y_fit, w=w_fit, lam=None)
    if sigma_target <= 0.0:
        return spl_gcv, None, False

    w_sum = float(np.sum(w_v))

    def _wrms(spl_obj: Any) -> float:
        res = np.asarray(spl_obj(s_v), dtype=np.float64) - y_v
        return float(np.sqrt(np.sum(w_v * res * res) / w_sum))

    if _wrms(spl_gcv) >= sigma_target:
        return spl_gcv, None, False

    # Bracket target residual on a log grid [lam_min_bracket, lam_max_bracket]
    lam_lo = float(lam_min_bracket)
    lam_hi = float(lam_min_bracket)
    spl_hi = make_smoothing_spline(s_fit, y_fit, w=w_fit, lam=lam_hi)
    r_hi = _wrms(spl_hi)
    if r_hi >= sigma_target:
        return spl_hi, lam_hi, True

    while lam_hi < lam_max_bracket:
        lam_lo = lam_hi
        lam_hi = min(lam_max_bracket, lam_hi * 10.0)
        spl_hi = make_smoothing_spline(s_fit, y_fit, w=w_fit, lam=lam_hi)
        r_hi = _wrms(spl_hi)
        if r_hi >= sigma_target:
            break
    else:
        return spl_hi, lam_hi, True

    # Bisect in log(lam) to hit wRMS == sigma_target
    log_lo = float(np.log10(lam_lo))
    log_hi = float(np.log10(lam_hi))
    best_spl = spl_hi
    best_lam = lam_hi
    for _ in range(n_bisect):
        log_mid = 0.5 * (log_lo + log_hi)
        lam_mid = 10.0**log_mid
        spl_mid = make_smoothing_spline(s_fit, y_fit, w=w_fit, lam=lam_mid)
        if _wrms(spl_mid) < sigma_target:
            log_lo = log_mid
        else:
            log_hi = log_mid
            best_spl = spl_mid
            best_lam = lam_mid

    return best_spl, best_lam, True


def recover_wave_speed(
    coord_result: CoordinateTransformResult,
    *,
    lam: float | None = None,
    anchor_boundary: bool = True,
    use_smoothed_coords: bool = True,
    mask_jacobian_folds: bool = False,
    periodic_y: bool = False,
    weight_by_volume: bool = False,
    volume_weight_power: float = 2.0,
    anchor_weight: float = 5.0,
    discrepancy_guard: bool = False,
    discrepancy_tau: float = 1.0,
    y_grid_shape: tuple[int, int] | None = None,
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
    weight_by_volume:
        If True, weights interior ray points by clipped inverse-variance cap-volume weights
        ``(V_{ij} / median(V_i))^volume_weight_power`` (normalized to mean 1) and assigns
        ``anchor_weight * max(w)`` to the exact surface anchor ``s = 0``.
    volume_weight_power:
        Exponent applied to relative cap volumes when ``weight_by_volume=True`` (default ``2.0``).
    anchor_weight:
        Multiplier on ``max(w_v)`` for the exact surface anchor ``(0, y_i)`` when
        ``weight_by_volume=True`` (default ``5.0``).
    discrepancy_guard:
        If True (and ``lam is None``), estimates per-ray coordinate noise ``sigma_Phi`` from
        normalized 2nd differences (pooled with a cross-ray median floor when ``N_y >= 5``) and
        increases ``lam`` via Morozov's discrepancy principle whenever GCV under-smooths below
        ``discrepancy_tau * sigma_Phi``.
    discrepancy_tau:
        Safety multiplier ``>= 0`` on the estimated coordinate noise floor (default ``1.0``).
    """
    if lam is not None and float(lam) < 0.0:
        raise ValueError(f"Spline smoothing parameter lam must be >= 0 or None, got {lam}.")
    if float(volume_weight_power) < 0.0:
        raise ValueError(f"volume_weight_power must be >= 0, got {volume_weight_power}.")
    if float(anchor_weight) <= 0.0:
        raise ValueError(f"anchor_weight must be > 0, got {anchor_weight}.")
    if float(discrepancy_tau) < 0.0:
        raise ValueError(f"discrepancy_tau must be >= 0, got {discrepancy_tau}.")

    n_y, n_s, gdim = coord_result.coords.shape
    s_eff = np.asarray(coord_result.s_eff, dtype=np.float64).reshape(n_s)
    y_coords = np.asarray(coord_result.y_coords, dtype=np.float64).reshape(n_y, gdim)
    volumes = np.asarray(coord_result.volumes, dtype=np.float64).reshape(n_y, n_s)

    coords_sm = np.full((n_y, n_s, gdim), np.nan, dtype=np.float64)
    dphi_ds = np.full((n_y, n_s, gdim), np.nan, dtype=np.float64)
    valid_mask = np.zeros((n_y, n_s), dtype=bool)

    per_ray_n_pts = np.zeros(n_y, dtype=np.int32)
    per_ray_method: list[str] = []
    per_ray_rms = np.full((n_y, gdim), np.nan, dtype=np.float64)
    per_ray_sigma = np.full((n_y, gdim), np.nan, dtype=np.float64)
    per_ray_lam_used = np.full((n_y, gdim), np.nan, dtype=np.float64)
    n_discrepancy_triggered = 0

    # Pre-scan valid indices and per-ray 2nd-difference noise estimates so discrepancy_guard
    # can apply a mild cross-ray median floor (preventing single-ray noise underestimation).
    ray_valid_idx: list[np.ndarray] = []
    for i in range(n_y):
        mask_i = np.asarray(coord_result.valid_mask[i], dtype=bool) & np.all(
            np.isfinite(coord_result.coords[i]), axis=1
        )
        idx_v = np.flatnonzero(mask_i)
        if idx_v.size >= 4:
            idx_v = idx_v[np.argsort(s_eff[idx_v])]
            per_ray_sigma[i] = _estimate_ray_noise_std(s_eff[idx_v], coord_result.coords[i, idx_v, :])
        ray_valid_idx.append(idx_v)

    global_sigma_floor = np.zeros(gdim, dtype=np.float64)
    if discrepancy_guard and n_y >= 5:
        for k in range(gdim):
            fin_s = per_ray_sigma[:, k][np.isfinite(per_ray_sigma[:, k])]
            if fin_s.size >= 5:
                global_sigma_floor[k] = 0.5 * float(np.median(fin_s))

    for i in range(n_y):
        idx_v = ray_valid_idx[i]
        if idx_v.size < 4:
            per_ray_method.append("skipped")
            continue

        s_v = s_eff[idx_v]
        x_v = coord_result.coords[i, idx_v, :]  # (m, gdim)
        has_anchor = bool(anchor_boundary and float(s_v[0]) > 0.0)

        if has_anchor:
            s_fit = np.concatenate([np.array([0.0], dtype=np.float64), s_v])
            x_fit = np.vstack([y_coords[i : i + 1, :], x_v])
        else:
            s_fit = s_v
            x_fit = x_v

        if weight_by_volume:
            w_fit, w_v = _build_ray_weights(
                volumes[i, idx_v],
                has_anchor=has_anchor,
                volume_weight_power=volume_weight_power,
                anchor_weight=anchor_weight,
            )
        else:
            w_fit = None
            w_v = np.ones(s_v.size, dtype=np.float64)

        per_ray_n_pts[i] = int(s_fit.size)
        use_smoothing = s_fit.size >= 5
        per_ray_method.append("make_smoothing_spline" if use_smoothing else "cubic_spline_fallback")

        for k in range(gdim):
            if use_smoothing:
                if lam is None and discrepancy_guard:
                    sig_k = max(float(per_ray_sigma[i, k]), float(global_sigma_floor[k]))
                    spl, lam_sel, triggered = _fit_discrepancy_guarded_spline(
                        s_fit,
                        x_fit[:, k],
                        w_fit,
                        s_v,
                        x_v[:, k],
                        w_v,
                        sigma_target=float(discrepancy_tau) * sig_k,
                    )
                    if triggered:
                        n_discrepancy_triggered += 1
                    if lam_sel is not None:
                        per_ray_lam_used[i, k] = lam_sel
                else:
                    spl = make_smoothing_spline(s_fit, x_fit[:, k], w=w_fit, lam=lam)
                    if lam is not None:
                        per_ray_lam_used[i, k] = float(lam)
            else:
                spl = CubicSpline(s_fit, x_fit[:, k], bc_type="not-a-knot")
            x_eval = np.asarray(spl(s_v), dtype=np.float64)
            dx_eval = np.asarray(spl.derivative(1)(s_v), dtype=np.float64)
            coords_sm[i, idx_v, k] = x_eval
            dphi_ds[i, idx_v, k] = dx_eval
            per_ray_rms[i, k] = float(np.sqrt(np.mean((x_eval - x_v[:, k]) ** 2)))

        valid_mask[i, idx_v] = True

    c_hat = np.full((n_y, n_s), np.nan, dtype=np.float64)
    c_hat[valid_mask] = np.linalg.norm(dphi_ds[valid_mask], axis=1)

    n_folds_masked = 0
    det_j: np.ndarray | None = None
    if mask_jacobian_folds and n_y >= 2:
        det_j = _compute_jacobian_determinant(
            coords_sm, dphi_ds, valid_mask, periodic_y=periodic_y, y_grid_shape=y_grid_shape
        )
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
        "weight_by_volume": bool(weight_by_volume),
        "volume_weight_power": float(volume_weight_power),
        "anchor_weight": float(anchor_weight),
        "discrepancy_guard": bool(discrepancy_guard),
        "discrepancy_tau": float(discrepancy_tau),
        "per_ray_n_points": per_ray_n_pts,
        "per_ray_method": per_ray_method,
        "per_ray_fit_rms": per_ray_rms,
        "per_ray_noise_std": per_ray_sigma,
        "per_ray_lam_used": per_ray_lam_used,
        "n_discrepancy_triggered": n_discrepancy_triggered,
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
    x3_grid: np.ndarray | None = None,
) -> np.ndarray:
    """Interpolate valid recovered wave speeds ``c_hat`` onto a 2D or 3D Cartesian grid using ``LinearNDInterpolator``.

    - **2D** (``x3_grid is None``): accepts two 1D axes (evaluated on ``meshgrid(x1, x2, indexing='xy')``)
      or matching 2D arrays.
    - **3D** (``x3_grid is not None``): accepts three 1D axes (evaluated on ``meshgrid(x1, x2, x3, indexing='ij')``)
      or matching 3D (or 2D slice) arrays.
    """
    x1 = np.asarray(x1_grid, dtype=np.float64)
    x2 = np.asarray(x2_grid, dtype=np.float64)
    mask = (
        np.asarray(ws_result.valid_mask, dtype=bool)
        & np.isfinite(ws_result.c_hat)
        & np.all(np.isfinite(ws_result.coords), axis=2)
    )
    pts = ws_result.coords[mask]
    vals = ws_result.c_hat[mask]

    if x3_grid is not None:
        x3 = np.asarray(x3_grid, dtype=np.float64)
        if x1.ndim == 1 and x2.ndim == 1 and x3.ndim == 1:
            X1, X2, X3 = np.meshgrid(x1, x2, x3, indexing="ij")
        elif x1.shape == x2.shape == x3.shape:
            X1, X2, X3 = x1, x2, x3
        else:
            raise ValueError(
                f"x1_grid, x2_grid, x3_grid must all be 1D axes or matching arrays, "
                f"got {x1.shape}, {x2.shape}, {x3.shape}."
            )
        if pts.shape[0] < 4 or pts.shape[1] != 3:
            return np.full(X1.shape, np.nan, dtype=np.float64)
        interp3 = LinearNDInterpolator(pts, vals, fill_value=np.nan)
        return np.asarray(interp3(X1, X2, X3), dtype=np.float64)

    if x1.ndim == 1 and x2.ndim == 1:
        X1, X2 = np.meshgrid(x1, x2, indexing="xy")
    elif x1.ndim == 2 and x2.ndim == 2 and x1.shape == x2.shape:
        X1, X2 = x1, x2
    else:
        raise ValueError(
            f"x1_grid and x2_grid must both be 1D axes or matching 2D grids, got {x1.shape} and {x2.shape}."
        )

    if pts.shape[0] < 3:
        return np.full(X1.shape, np.nan, dtype=np.float64)

    interp = LinearNDInterpolator(pts[:, :2], vals, fill_value=np.nan)
    return np.asarray(interp(X1, X2), dtype=np.float64)
