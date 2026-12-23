"""Data-driven first-arrival boundary distance picking for oracle-free BDF estimation (IC-3)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from scipy.ndimage import gaussian_filter1d
import scipy.sparse as sp

from bcm.noise import estimate_trace_noise_from_reciprocity
from bcm.travel_time.base import BoundaryDistanceProvider


@dataclass(frozen=True)
class FirstArrivalResult:
    """Data-driven boundary-to-boundary travel-time matrix ``D_gamma`` picked from recorded traces."""

    D_gamma: np.ndarray
    pts_gamma: np.ndarray
    t_self_peak: float
    t_calibration: float
    sigma_est: float
    n_interpolated_pairs: int


def _pick_first_positive_peak_time(
    tr: np.ndarray,
    times: np.ndarray,
    dt_s: float,
    dt_r: float,
    sigma_est: float,
    *,
    peak_rel_thresh: float = 0.45,
    snr_mult: float = 5.0,
) -> float:
    """Pick the time of the first significant positive direct-arrival peak in a Neumann-to-Dirichlet trace.

    For positive cubic B-spline Neumann loading ``psi_0(t) >= 0``, the 2D direct-arrival Green's
    function produces a dominant positive first-arrival lobe whose peak is robust to noise and
    avoids the early ``O(t^3)`` edge-support precursor.
    """
    n_tr = tr.size
    smooth_sigma = max(0.5, 0.5 * dt_s / dt_r)
    y = gaussian_filter1d(tr, sigma=smooth_sigma) if sigma_est > 0.0 else tr

    ymax = float(np.max(y))
    noise_floor = max(snr_mult * sigma_est, 1e-15)
    if ymax <= noise_floor:
        return float(times[-1])

    thr = max(noise_floor, peak_rel_thresh * ymax)
    ahead_steps = max(2, int(round(3.0 * dt_s / dt_r)))

    i_pk = int(np.argmax(y))
    for k in range(1, n_tr - 1):
        if y[k] >= thr and y[k] >= y[k - 1] and y[k] >= y[k + 1]:
            k_end = min(n_tr, k + ahead_steps)
            k_best = k + int(np.argmax(y[k:k_end]))
            if float(np.min(y[k : k_best + 1])) > 0.5 * float(y[k]):
                i_pk = k_best
            else:
                i_pk = k
            break

    # Parabolic sub-sample peak refinement
    if 0 < i_pk < n_tr - 1:
        y_m, y_0, y_p = float(y[i_pk - 1]), float(y[i_pk]), float(y[i_pk + 1])
        denom = y_m - 2.0 * y_0 + y_p
        if denom < -1e-18:
            delta = float(np.clip(0.5 * (y_m - y_p) / denom, -0.5, 0.5))
            return float(times[i_pk] + delta * dt_r)
    return float(times[i_pk])


def _detect_surface_manifold(pts: np.ndarray) -> bool:
    """Return True if boundary sample points ``pts`` locally span a 2D surface (3D domain) vs. a 1D curve."""
    arr = np.asarray(pts, dtype=np.float64)
    n = int(arr.shape[0])
    if n < 8:
        return False
    from scipy.spatial import cKDTree

    k = min(7, n)
    tree = cKDTree(arr)
    center = np.mean(arr, axis=0)
    _, probes = tree.query(center, k=min(5, n))
    ratios: list[float] = []
    for idx_p in np.atleast_1d(probes):
        _, nbrs = tree.query(arr[int(idx_p)], k=k)
        local = arr[nbrs] - np.mean(arr[nbrs], axis=0, keepdims=True)
        svals = np.linalg.svd(local, compute_uv=False)
        if svals.size >= 2 and svals[0] > 1e-14:
            ratios.append(float(svals[1] / svals[0]))
    return bool(ratios) and float(np.median(ratios)) > 0.30


def pick_boundary_distances_from_traces(
    D: np.ndarray,
    times: np.ndarray,
    dof_coords: np.ndarray,
    dt_s: float,
    *,
    G_x: sp.spmatrix | None = None,
    U_rec: np.ndarray | None = None,
    receiver_coords: np.ndarray | None = None,
    peak_rel_thresh: float = 0.45,
    snr_mult: float = 5.0,
    self_peak_offset_dt_s: float | None = None,
    conservative_shift: float = 0.0,
    enforce_metric_closure: bool = True,
    bc_type: Literal["neumann", "dirichlet"] = "neumann",
    spline_degree: int = 3,
    spatial_dim: int | None = None,
) -> FirstArrivalResult:
    """Estimate symmetric boundary-to-boundary travel times ``D_gamma[k, j]`` purely from recorded traces.

    Algorithm (zero ground truth, boundary data only):
    1. Estimates trace noise ``sigma_est`` from ``D - D^T`` (or zero for noise-free symmetric traces).
    2. For ``bc_type == "dirichlet"`` (order +1 D-to-N data), applies two boundary-only preprocessing
       steps to eliminate the super-luminal P2 consistent-mass FEM optical dispersion branch
       (``v_g^opt ~ 1.5-1.65 c``, zero-mean oscillation at period ``~6-8 dt_s``) excited by the
       ``psi_0''(t)`` Dirichlet lifting term:
       - causal cumulative trapezoidal integration ``I_1[D](t) = int_0^t D(tau) dtau`` (attenuates
         high-frequency dispersion by ``1/omega`` while preserving exact causality);
       - zero-padded Gaussian low-pass smoothing along time (``sigma = 2.5 * dt_s``, ``mode='constant'``)
         to cancel the residual zero-mean optical wavepacket while retaining the physical arrival lobe.
       Noise ``sig_pick`` is then re-estimated on the preprocessed traces via reciprocity.
    3. Calibrates the pulse delay from the median self-response peak ``t_self`` on diagonal entries
       ``(j, j)`` (for Neumann, subtracting ``self_peak_offset_dt_s * dt_s`` to account for the sharper
       2D far-field Green's function singularity ``1/sqrt(t-d)`` vs ``ln(1/t)`` at ``d=0``; for
       Dirichlet, using the exact cubic B-spline center ``2.0 * dt_s`` by default since the
       zero-phase Gaussian filter preserves symmetric peak centers while ``I_1[D_{jj}]`` peaks early
       at the ``psi_0'`` inflection point ``~1.1 dt_s``).
    4. Picks the first dominant positive arrival lobe on non-overlapping spatial pairs. When raw
       point-sampled receiver traces ``U_rec`` are available, uses the nearest receiver trace to each
       target node ``dof_coords[k]`` to minimize receiver-side support-width smearing. For projected
       D-to-N traces without raw point receivers (``n_xs >= 20``), also masks 2-panel touching basis
       supports (``euclid <= 2.35 * h_est``) whose supports meet at a single vertex with zero gap,
       preventing early touching-edge picks from creating Floyd-Warshall shortcuts.
    5. Fills spatially overlapping or out-of-horizon pairs using local midpoint slowness estimated
       from the nearest clean non-overlapping neighbors.
    6. Enforces exact symmetry, zero diagonal, and (optionally) Floyd-Warshall triangle-inequality
       metric closure.
    """
    D_arr = np.asarray(D, dtype=np.float64)
    if D_arr.ndim != 3 or D_arr.shape[0] != D_arr.shape[1]:
        raise ValueError(f"Expected square 3D trace tensor D (N_xs, N_xs, N_tr), got {D_arr.shape}.")
    t_arr = np.asarray(times, dtype=np.float64).reshape(-1)
    if t_arr.size != D_arr.shape[2] or t_arr.size < 3:
        raise ValueError(f"times length {t_arr.size} does not match D.shape[2]={D_arr.shape[2]}.")

    n_xs = int(D_arr.shape[0])
    dt_r = float(t_arr[1] - t_arr[0])
    raw_coords = np.asarray(dof_coords, dtype=np.float64)
    if raw_coords.shape[0] != n_xs:
        raise ValueError(f"dof_coords count {raw_coords.shape[0]} != N_xs={n_xs}.")
    if spatial_dim is not None:
        is_3d = int(spatial_dim) == 3
    else:
        has_z_var = raw_coords.shape[1] >= 3 and float(np.ptp(raw_coords[:, 2])) > 1e-12
        is_3d = has_z_var or (raw_coords.shape[1] >= 3 and _detect_surface_manifold(raw_coords[:, :3]))
    gdim = 3 if is_3d else 2
    if raw_coords.shape[1] >= gdim:
        pts = np.ascontiguousarray(raw_coords[:, :gdim], dtype=np.float64)
    else:
        pts = np.zeros((n_xs, gdim), dtype=np.float64)
        pts[:, : raw_coords.shape[1]] = raw_coords

    sigma_est = estimate_trace_noise_from_reciprocity(D_arr)
    euclid = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    nn_dists = np.sort(euclid, axis=1)[:, 1] if n_xs > 1 else np.array([0.0])
    h_est = float(np.median(nn_dists))

    # Identify spatially overlapping basis pairs whose traces rise immediately at t = 0
    if G_x is not None:
        G_dense = np.abs(G_x.toarray())
        overlap = G_dense > (1e-12 * float(np.max(G_dense)))
    else:
        overlap = euclid <= (1.35 * h_est)
    np.fill_diagonal(overlap, True)

    # Choose trace source: raw point-sampled receivers (if provided and matched) or projected D
    use_raw = U_rec is not None and receiver_coords is not None
    if use_raw:
        assert U_rec is not None and receiver_coords is not None
        U_arr = np.asarray(U_rec, dtype=np.float64)
        rc_raw = np.asarray(receiver_coords, dtype=np.float64)
        if rc_raw.shape[1] >= gdim:
            rc = np.ascontiguousarray(rc_raw[:, :gdim], dtype=np.float64)
        else:
            rc = np.zeros((rc_raw.shape[0], gdim), dtype=np.float64)
            rc[:, : rc_raw.shape[1]] = rc_raw
        # Map each control node k to its nearest discrete receiver index m(k)
        rec_dists = np.linalg.norm(pts[:, None, :] - rc[None, :, :], axis=2)
        nearest_rec = np.argmin(rec_dists, axis=1)
        traces_kj = U_arr[nearest_rec, :, :]  # (N_xs, N_xs, N_tr)
        # Estimate sigma on U_rec scaled relative to D if noisy
        if sigma_est > 0.0:
            rms_d = float(np.sqrt(np.mean(D_arr * D_arr)))
            rms_u = float(np.sqrt(np.mean(traces_kj * traces_kj)))
            sig_pick = sigma_est * (rms_u / max(rms_d, 1e-15))
        else:
            sig_pick = 0.0
    else:
        traces_kj = D_arr
        sig_pick = sigma_est

    if bc_type not in ("neumann", "dirichlet"):
        raise ValueError(f"Unsupported bc_type {bc_type!r}; expected 'neumann' or 'dirichlet'.")

    # For projected D-to-N traces (no point-sampled receivers), 2-panel-separated hat basis
    # functions still touch at a shared vertex (zero edge-to-edge gap), causing early picks that
    # Floyd-Warshall would otherwise chain into global distance underestimates.
    if bc_type == "dirichlet" and not use_raw and n_xs >= 20:
        overlap = overlap | (euclid <= (2.35 * h_est))
        np.fill_diagonal(overlap, True)

    # For D-to-N (order +1), causal time integration I_1[D](t) = int_0^t D(tau) dtau followed by
    # zero-padded Gaussian low-pass smoothing (sigma = 2.5 * dt_s) suppresses the super-luminal
    # zero-mean P2 FEM optical dispersion precursor while retaining the physical arrival lobe.
    if bc_type == "dirichlet":
        I1 = np.empty_like(traces_kj, dtype=np.float64)
        I1[:, :, 0] = 0.0
        I1[:, :, 1:] = np.cumsum(0.5 * (traces_kj[:, :, :-1] + traces_kj[:, :, 1:]), axis=2) * dt_r
        I1_diag = I1
        sig_pts = max(0.5, 2.5 * float(dt_s) / dt_r)
        traces_kj = gaussian_filter1d(I1, sigma=sig_pts, axis=2, mode="constant", cval=0.0)
        if sigma_est > 0.0:
            if use_raw:
                # Avoid artificial asymmetry from nearest_rec spatial shift: estimate noise on
                # symmetric filtered D_arr and scale by the filtered U_rec / D RMS ratio.
                I1_D = np.empty_like(D_arr, dtype=np.float64)
                I1_D[:, :, 0] = 0.0
                I1_D[:, :, 1:] = (
                    np.cumsum(0.5 * (D_arr[:, :, :-1] + D_arr[:, :, 1:]), axis=2) * dt_r
                )
                D_filt = gaussian_filter1d(I1_D, sigma=sig_pts, axis=2, mode="constant", cval=0.0)
                rms_df = float(np.sqrt(np.mean(D_filt * D_filt)))
                rms_uf = float(np.sqrt(np.mean(traces_kj * traces_kj)))
                sig_pick = estimate_trace_noise_from_reciprocity(D_filt) * (
                    rms_uf / max(rms_df, 1e-15)
                )
                rms_di = float(np.sqrt(np.mean(I1_D * I1_D)))
                rms_ui = float(np.sqrt(np.mean(I1_diag * I1_diag)))
                sig_diag = estimate_trace_noise_from_reciprocity(I1_D) * (
                    rms_ui / max(rms_di, 1e-15)
                )
            else:
                sig_pick = estimate_trace_noise_from_reciprocity(traces_kj)
                sig_diag = estimate_trace_noise_from_reciprocity(I1_diag)
        else:
            sig_pick = 0.0
            sig_diag = 0.0
    else:
        I1_diag = traces_kj
        sig_diag = sig_pick

    self_sign = -1.0 if bc_type == "dirichlet" else 1.0
    t_self_all = np.array(
        [
            _pick_first_positive_peak_time(
                self_sign * I1_diag[j, j, :],
                t_arr,
                float(dt_s),
                dt_r,
                sig_diag,
                peak_rel_thresh=peak_rel_thresh,
                snr_mult=snr_mult,
            )
            for j in range(n_xs)
        ],
        dtype=np.float64,
    )
    t_self_peak = float(np.median(t_self_all))
    p_deg = int(spline_degree)
    if p_deg < 2:
        raise ValueError(f"spline_degree must be >= 2, got {spline_degree}")
    if self_peak_offset_dt_s is not None:
        t_cal = max(0.0, t_self_peak - float(self_peak_offset_dt_s) * float(dt_s))
    elif bc_type == "dirichlet":
        # Exact cardinal B-spline center 0.5 * (p + 1) * dt_s preserved by zero-phase Gaussian smoothing
        t_cal = 0.5 * float(p_deg + 1) * float(dt_s)
    elif gdim == 3:
        # 3D Huygens sharp direct arrival: far-field delta(t - d)/r peaks cleanly at the
        # cardinal B-spline center 0.5 * (p + 1) * dt_s (whereas the self-response peak is
        # delayed by convolution over the 2D panel support).
        t_cal = 0.5 * float(p_deg + 1) * float(dt_s)
    else:
        t_cal = max(0.0, t_self_peak - 0.5 * float(p_deg) * float(dt_s))

    D_hat = np.full((n_xs, n_xs), np.nan, dtype=np.float64)
    np.fill_diagonal(D_hat, 0.0)
    t_horizon = float(t_arr[-1]) - float(p_deg) * float(dt_s)
    rec_to_src = (
        np.linalg.norm(rc[nearest_rec][:, None, :] - pts[None, :, :], axis=2)
        if (use_raw and gdim == 3)
        else None
    )

    for k in range(n_xs):
        for j in range(n_xs):
            if overlap[k, j]:
                continue
            t_pk = _pick_first_positive_peak_time(
                traces_kj[k, j, :],
                t_arr,
                float(dt_s),
                dt_r,
                sig_pick,
                peak_rel_thresh=peak_rel_thresh,
                snr_mult=snr_mult,
            )
            if t_pk < t_horizon:
                d_est = max(0.0, t_pk - t_cal + float(conservative_shift))
                if rec_to_src is not None:
                    d_rec = float(rec_to_src[k, j])
                    d_node = float(euclid[k, j])
                    if d_rec > 0.5 * d_node and d_rec > 1e-12:
                        d_est *= d_node / d_rec
                D_hat[k, j] = d_est

    # Symmetrize picked entries (handling one-sided valid picks cleanly)
    D_sym = np.full((n_xs, n_xs), np.nan, dtype=np.float64)
    np.fill_diagonal(D_sym, 0.0)
    for k in range(n_xs):
        for j in range(k + 1, n_xs):
            v1, v2 = D_hat[k, j], D_hat[j, k]
            if math.isfinite(v1) and math.isfinite(v2):
                v = 0.5 * (v1 + v2)
            elif math.isfinite(v1):
                v = v1
            elif math.isfinite(v2):
                v = v2
            else:
                v = math.nan
            D_sym[k, j] = D_sym[j, k] = v

    # Estimate local slowness at each node from its nearest valid non-overlapping pairs
    slow_node = np.full(n_xs, np.nan, dtype=np.float64)
    for k in range(n_xs):
        valid = (~overlap[k]) & np.isfinite(D_sym[k]) & (euclid[k] > 1e-12)
        idx_v = np.flatnonzero(valid)
        if idx_v.size > 0:
            order = idx_v[np.argsort(euclid[k, idx_v])[: min(4, idx_v.size)]]
            slow_node[k] = float(np.median(D_sym[k, order] / euclid[k, order]))

    finite_slow = slow_node[np.isfinite(slow_node)]
    global_slow = float(np.median(finite_slow)) if finite_slow.size > 0 else 1.0
    slow_node = np.where(np.isfinite(slow_node), slow_node, global_slow)

    # Fill overlapping or out-of-recording-horizon pairs via local midpoint slowness
    n_interp = 0
    for k in range(n_xs):
        for j in range(k + 1, n_xs):
            if not math.isfinite(D_sym[k, j]):
                val = 0.5 * (slow_node[k] + slow_node[j]) * float(euclid[k, j])
                D_sym[k, j] = D_sym[j, k] = max(0.0, val)
                n_interp += 1

    # Optional Floyd-Warshall shortest-path closure to guarantee triangle inequality
    if enforce_metric_closure:
        for m in range(n_xs):
            D_sym = np.minimum(D_sym, D_sym[:, m : m + 1] + D_sym[m : m + 1, :])
        D_sym = 0.5 * (D_sym + D_sym.T)
        np.fill_diagonal(D_sym, 0.0)

    return FirstArrivalResult(
        D_gamma=D_sym,
        pts_gamma=pts.copy(),
        t_self_peak=t_self_peak,
        t_calibration=t_cal,
        sigma_est=sigma_est,
        n_interpolated_pairs=n_interp,
    )


def make_first_arrival_provider(result: FirstArrivalResult) -> BoundaryDistanceProvider:
    """Wrap a ``FirstArrivalResult`` as a ``BoundaryDistanceProvider`` for ``BoundaryDistanceLookup``."""
    pts_ref = result.pts_gamma
    gdim = int(pts_ref.shape[1])
    D_ref = result.D_gamma

    def _provider(pts_gamma: np.ndarray) -> np.ndarray:
        raw = np.asarray(pts_gamma, dtype=np.float64)
        if raw.shape[1] >= gdim:
            pts = raw[:, :gdim]
        else:
            pts = np.zeros((raw.shape[0], gdim), dtype=np.float64)
            pts[:, : raw.shape[1]] = raw
        if pts.shape == pts_ref.shape and np.allclose(pts, pts_ref, atol=1e-10):
            return D_ref.copy()
        # Map requested points to nearest nodes in pts_ref
        idx = np.argmin(np.linalg.norm(pts[:, None, :] - pts_ref[None, :, :], axis=2), axis=1)
        return D_ref[np.ix_(idx, idx)].copy()

    return _provider
