"""Trace noise injection and generalized operator-noise estimation for Boundary Control."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import scipy.linalg
import scipy.ndimage
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from bcm.connecting import ConnectingLinearOperator
from bcm.temporal import CubicBSplineBasis, RecordingGrid


def snr_db_to_noise_level_rel(snr_db: float) -> float:
    """Convert amplitude/RMS signal-to-noise ratio in decibels to ``noise_level_rel``.

    Uses ``SNR_dB = 20 * log10(RMS_signal / RMS_noise) = -20 * log10(noise_level_rel)``,
    so 14 dB corresponds to ``~0.1995`` and 7 dB corresponds to ``~0.4467``.
    """
    return float(10.0 ** (-float(snr_db) / 20.0))


def noise_level_rel_to_snr_db(noise_level_rel: float) -> float:
    """Convert relative RMS noise level to decibels ``-20 * log10(noise_level_rel)``."""
    rel = float(noise_level_rel)
    if rel <= 0.0:
        return float("inf")
    return float(-20.0 * math.log10(rel))


@dataclass
class NoisyTraceResult:
    """Result of injecting synthetic measurement noise into a boundary trace tensor."""

    D_noisy: np.ndarray
    delta_D: np.ndarray
    sigma_abs: float
    noise_level_rel: float
    seed: int
    corr_time: float | None = None
    mode: str = "rms"


@dataclass
class OperatorNoiseEstimate:
    """Estimated G_tau-normalized operator noise norm ``||G^{-1/2} delta_K G^{-1/2}||_2``."""

    delta_op: float
    method: str
    sigma_est: float
    n_draws: int
    per_draw_norms: np.ndarray


def inject_trace_noise(
    D: np.ndarray,
    noise_level_rel: float,
    *,
    seed: int = 0,
    corr_time: float | None = None,
    dt_r: float | None = None,
    mode: str = "rms",
) -> NoisyTraceResult:
    """Inject independent (non-symmetrized) Gaussian noise into a 3D trace tensor ``D``.

    Noise is applied independently to ``D[k, j, n]`` and ``D[j, k, n]`` (never symmetrized)
    so discrete reciprocity and pre-symmetrization asymmetry genuinely reflect measurement
    error. The initial slice ``n = 0`` (``t = 0``) is kept strictly zero.
    """
    D_arr = np.asarray(D, dtype=np.float64)
    if D_arr.ndim != 3:
        raise ValueError(f"Expected 3D trace tensor D, got shape {D_arr.shape}.")
    rel = float(noise_level_rel)
    if rel < 0.0:
        raise ValueError(f"noise_level_rel must be >= 0, got {noise_level_rel}.")
    if mode not in ("rms", "max"):
        raise ValueError(f"Unsupported noise scaling mode {mode!r}; expected 'rms' or 'max'.")

    if rel == 0.0:
        return NoisyTraceResult(
            D_noisy=D_arr.copy(),
            delta_D=np.zeros_like(D_arr, dtype=np.float64),
            sigma_abs=0.0,
            noise_level_rel=0.0,
            seed=int(seed),
            corr_time=corr_time,
            mode=mode,
        )

    if mode == "rms":
        ref_scale = float(np.sqrt(np.mean(D_arr * D_arr)))
    else:
        ref_scale = float(np.max(np.abs(D_arr)))

    sigma_abs = rel * ref_scale
    rng = np.random.default_rng(int(seed))
    z = rng.standard_normal(D_arr.shape).astype(np.float64)

    if corr_time is not None and float(corr_time) > 0.0:
        if dt_r is None or float(dt_r) <= 0.0:
            raise ValueError("dt_r > 0 must be provided when corr_time > 0.")
        sigma_samples = float(corr_time) / float(dt_r)
        if sigma_samples > 1e-6:
            z = scipy.ndimage.gaussian_filter1d(z, sigma=sigma_samples, axis=2, mode="reflect")
            z_std = float(np.std(z[:, :, 1:])) if z.shape[2] > 1 else float(np.std(z))
            if z_std > 0.0:
                z = z / z_std

    delta_D = sigma_abs * z
    delta_D[:, :, 0] = 0.0
    D_noisy = D_arr + delta_D

    return NoisyTraceResult(
        D_noisy=D_noisy,
        delta_D=delta_D,
        sigma_abs=float(sigma_abs),
        noise_level_rel=rel,
        seed=int(seed),
        corr_time=float(corr_time) if corr_time is not None else None,
        mode=mode,
    )


def inject_normal_trace_noise(
    S_normal: np.ndarray,
    noise_level_rel: float,
    *,
    seed: int = 1,
    corr_time: float | None = None,
    dt_r: float | None = None,
    mode: str = "rms",
) -> tuple[np.ndarray, np.ndarray, float]:
    """Inject seeded Gaussian noise into normal-flux trace array ``S_normal`` of shape ``(gdim, N_xs, N_tr)``.

    Returns ``(S_noisy, delta_S, sigma_abs)`` with ``delta_S[:, :, 0] = 0``.
    """
    S_arr = np.asarray(S_normal, dtype=np.float64)
    if S_arr.ndim != 3 or S_arr.shape[0] not in (2, 3):
        raise ValueError(f"Expected S_normal of shape (2 or 3, N_xs, N_tr), got {S_arr.shape}.")
    res = inject_trace_noise(
        S_arr,
        noise_level_rel,
        seed=seed,
        corr_time=corr_time,
        dt_r=dt_r,
        mode=mode,
    )
    return res.D_noisy, res.delta_D, res.sigma_abs


def inject_scalar_trace_noise(
    S: np.ndarray,
    noise_level_rel: float,
    *,
    seed: int = 1,
    corr_time: float | None = None,
    dt_r: float | None = None,
    mode: str = "rms",
) -> tuple[np.ndarray, np.ndarray, float]:
    """Inject seeded Gaussian noise into a 2D scalar trace array ``S`` of shape ``(N_xs, N_tr)``.

    Returns ``(S_noisy, delta_S, sigma_abs)`` with ``delta_S[:, 0] = 0``.
    """
    S_arr = np.asarray(S, dtype=np.float64)
    if S_arr.ndim != 2:
        raise ValueError(f"Expected 2D scalar trace S of shape (N_xs, N_tr), got {S_arr.shape}.")
    res = inject_trace_noise(
        S_arr[None, :, :],
        noise_level_rel,
        seed=seed,
        corr_time=corr_time,
        dt_r=dt_r,
        mode=mode,
    )
    return res.D_noisy[0], res.delta_D[0], res.sigma_abs


def inject_dataset_noise(
    dataset: Any,
    noise_level_rel: float,
    *,
    seed: int = 0,
    corr_time: float | None = None,
    mode: str = "rms",
) -> tuple[Any, NoisyTraceResult]:
    """Return a copy of ``TraceDataset`` with independent noise injected into ``D`` and all recorded ``S_*``/``U_rec``."""
    from dataclasses import replace

    dt_r = float(dataset.dt_r)
    res_D = inject_trace_noise(
        dataset.D,
        noise_level_rel,
        seed=int(seed),
        corr_time=corr_time,
        dt_r=dt_r,
        mode=mode,
    )
    S_noisy = None
    if dataset.S_normal is not None:
        S_noisy, _, _ = inject_normal_trace_noise(
            dataset.S_normal,
            noise_level_rel,
            seed=int(seed) + 10007,
            corr_time=corr_time,
            dt_r=dt_r,
            mode=mode,
        )
    U_noisy = None
    if dataset.U_rec is not None:
        res_U = inject_trace_noise(
            dataset.U_rec,
            noise_level_rel,
            seed=int(seed) + 20011,
            corr_time=corr_time,
            dt_r=dt_r,
            mode=mode,
        )
        U_noisy = res_U.D_noisy

    S_one_noisy = None
    if getattr(dataset, "S_one", None) is not None:
        S_one_noisy, _, _ = inject_scalar_trace_noise(
            dataset.S_one,
            noise_level_rel,
            seed=int(seed) + 30013,
            corr_time=corr_time,
            dt_r=dt_r,
            mode=mode,
        )
    S_x1_noisy = None
    if getattr(dataset, "S_x1", None) is not None:
        S_x1_noisy, _, _ = inject_scalar_trace_noise(
            dataset.S_x1,
            noise_level_rel,
            seed=int(seed) + 40009,
            corr_time=corr_time,
            dt_r=dt_r,
            mode=mode,
        )
    S_x2_noisy = None
    if getattr(dataset, "S_x2", None) is not None:
        S_x2_noisy, _, _ = inject_scalar_trace_noise(
            dataset.S_x2,
            noise_level_rel,
            seed=int(seed) + 50021,
            corr_time=corr_time,
            dt_r=dt_r,
            mode=mode,
        )

    meta = dict(dataset.metadata)
    meta["injected_noise_rel"] = float(noise_level_rel)
    meta["injected_noise_seed"] = int(seed)
    noisy_ds = replace(
        dataset,
        D=res_D.D_noisy,
        S_normal=S_noisy,
        S_one=S_one_noisy,
        S_x1=S_x1_noisy,
        S_x2=S_x2_noisy,
        U_rec=U_noisy,
        metadata=meta,
    )
    return noisy_ds, res_D


def estimate_trace_noise_from_reciprocity(D: np.ndarray) -> float:
    """Estimate independent entrywise noise std ``sigma`` from ``D - D^T`` without ground truth.

    For symmetric physical response ``D_true`` plus independent noise ``E``,
    ``D[k, j, n] - D[j, k, n] = E[k, j, n] - E[j, k, n]`` has variance ``2 * sigma^2`` on
    off-diagonal pairs ``k < j`` and ``n >= 1``.
    """
    D_arr = np.asarray(D, dtype=np.float64)
    if D_arr.ndim != 3 or D_arr.shape[0] != D_arr.shape[1]:
        raise ValueError(f"Expected square 3D trace tensor (N_xs, N_xs, N_tr), got {D_arr.shape}.")
    n_xs, _, n_tr = D_arr.shape
    if n_xs < 2 or n_tr < 2:
        return 0.0
    iu, ju = np.triu_indices(n_xs, k=1)
    diff = D_arr[iu, ju, 1:] - D_arr[ju, iu, 1:]
    var_est = 0.5 * float(np.mean(diff * diff))
    return math.sqrt(max(0.0, var_est))


def _g_lanczos_extremal_eigs(
    A_matvec: Any,
    G_tau: sp.spmatrix,
    n: int,
    *,
    n_iter: int = 35,
    tol: float = 1e-5,
    seed: int = 0,
    G_tau_lu: Any | None = None,
) -> tuple[np.ndarray, float, float]:
    """Symmetric Lanczos in the ``G_tau``-inner product for generalized pencil ``(A, G_tau)``.

    Algebraically equivalent to standard Lanczos on ``L^{-1} A L^{-T}`` where ``G_tau = L L^T``,
    using only ``G_tau`` matvecs and ``splu(G_tau).solve`` with full reorthogonalization.
    Returns ``(ritz_vals, lambda_min, lambda_max)``.
    """
    if n == 0:
        return np.empty(0, dtype=np.float64), 0.0, 0.0

    G_csc = G_tau.tocsc()
    lu = G_tau_lu if G_tau_lu is not None else spla.splu(G_csc)

    m_max = min(int(n_iter), n)
    rng = np.random.default_rng(int(seed))
    v = rng.standard_normal(n).astype(np.float64)
    Gv = G_csc @ v
    nrm = math.sqrt(max(0.0, float(np.dot(v, Gv))))
    if nrm == 0.0:
        return np.zeros(1, dtype=np.float64), 0.0, 0.0

    Q = np.empty((m_max, n), dtype=np.float64)
    GQ = np.empty((m_max, n), dtype=np.float64)
    alphas = np.empty(m_max, dtype=np.float64)
    betas = np.empty(max(0, m_max - 1), dtype=np.float64)

    q = v / nrm
    Gq = Gv / nrm
    prev_min = math.inf
    prev_max = -math.inf
    k_used = 0

    for k in range(m_max):
        Q[k] = q
        GQ[k] = Gq
        Aq = np.asarray(A_matvec(q), dtype=np.float64).reshape(-1)
        w = lu.solve(Aq)
        alpha_k = float(np.dot(q, Aq))
        alphas[k] = alpha_k
        k_used = k + 1

        # Full G-reorthogonalization (two-pass Classical Gram-Schmidt)
        for _ in range(2):
            proj = GQ[:k_used] @ w
            w = w - proj @ Q[:k_used]

        Gw = G_csc @ w
        beta_k = math.sqrt(max(0.0, float(np.dot(w, Gw))))

        if k_used >= 4 and (k_used % 5 == 0 or beta_k <= 1e-14 or k_used == m_max):
            eigs = scipy.linalg.eigh_tridiagonal(
                alphas[:k_used], betas[: k_used - 1], eigvals_only=True
            )
            cur_min = float(eigs[0])
            cur_max = float(eigs[-1])
            scale = max(abs(cur_min), abs(cur_max), 1e-15)
            if abs(cur_min - prev_min) <= tol * scale and abs(cur_max - prev_max) <= tol * scale:
                return eigs, cur_min, cur_max
            prev_min, prev_max = cur_min, cur_max

        if beta_k <= 1e-14 or k + 1 == m_max:
            break

        betas[k] = beta_k
        q = w / beta_k
        Gq = Gw / beta_k

    if k_used == 1:
        eigs = np.array([alphas[0]], dtype=np.float64)
    else:
        eigs = scipy.linalg.eigh_tridiagonal(
            alphas[:k_used], betas[: k_used - 1], eigvals_only=True
        )
    return eigs, float(eigs[0]), float(eigs[-1])


def compute_generalized_operator_norm(
    A: np.ndarray | spla.LinearOperator,
    G_tau: sp.spmatrix,
    *,
    n_iter: int = 35,
    tol: float = 1e-4,
    seed: int = 0,
    dense_threshold: int = 1000,
    G_tau_lu: Any | None = None,
) -> float:
    """Compute ``||G_tau^{-1/2} A G_tau^{-1/2}||_2 = max |lambda(A, G_tau)|`` for symmetric ``A``."""
    n = int(G_tau.shape[0])
    if n == 0:
        return 0.0

    if isinstance(A, np.ndarray) and n <= dense_threshold:
        A_sym = 0.5 * (A + A.T)
        eigs = scipy.linalg.eigh(A_sym, G_tau.toarray(), eigvals_only=True)
        return float(max(abs(float(eigs[0])), abs(float(eigs[-1]))))

    mv = (lambda v: A @ v) if isinstance(A, np.ndarray) else A.matvec
    _, lmin, lmax = _g_lanczos_extremal_eigs(
        mv, G_tau, n, n_iter=n_iter, tol=tol, seed=seed, G_tau_lu=G_tau_lu
    )
    return float(max(abs(lmin), abs(lmax)))


def estimate_operator_noise_norm(
    basis: CubicBSplineBasis,
    grid: RecordingGrid,
    G: sp.spmatrix,
    active_indices: np.ndarray | None = None,
    *,
    method: str = "from_antisymmetric",
    D: np.ndarray | None = None,
    delta_D: np.ndarray | None = None,
    sigma_abs: float | None = None,
    corr_time: float | None = None,
    quadrature: str = "simpson",
    n_draws: int = 3,
    n_lanczos: int = 30,
    seed: int = 0,
) -> OperatorNoiseEstimate:
    """Estimate ``delta_op = ||G_tau^{-1/2} delta_K_tau G_tau^{-1/2}||_2``.

    Methods
    -------
    - ``"from_antisymmetric"`` (default, ground-truth-free): uses the antisymmetric residual
      ``A = 0.5 * (D - D^T)`` to build Rademacher-signed symmetric surrogate noise tensors that
      preserve both variance and arbitrary temporal correlation of independent trace noise.
    - ``"from_sigma"``: propagates known entrywise noise std ``sigma_abs`` (with optional
      ``corr_time``) via ``n_draws`` synthetic noise realizations through ``ConnectingLinearOperator``.
    - ``"from_delta"``: computes the exact generalized spectral norm from a known ``delta_D``.
    """
    valid = ("from_antisymmetric", "from_sigma", "from_delta")
    if method not in valid:
        raise ValueError(f"Unsupported method {method!r}; expected one of {valid}.")

    G_csc = G.tocsc()
    n_full = int(G_csc.shape[0])
    if active_indices is None:
        idx = np.arange(n_full, dtype=np.int64)
    else:
        idx = np.asarray(active_indices, dtype=np.int64).reshape(-1)
    n_act = int(idx.size)
    if n_act == 0:
        return OperatorNoiseEstimate(
            delta_op=0.0, method=method, sigma_est=0.0, n_draws=0, per_draw_norms=np.empty(0, dtype=np.float64)
        )

    G_tau = G_csc[idx, :][:, idx].tocsc()
    G_tau_lu = spla.splu(G_tau)
    is_full = n_act == n_full and np.array_equal(idx, np.arange(n_full, dtype=np.int64))

    def _op_norm_for_delta(dD: np.ndarray, draw_seed: int) -> float:
        K_op = ConnectingLinearOperator(dD, basis, grid, quadrature=quadrature)
        op = K_op if is_full else K_op.restricted(idx)
        return compute_generalized_operator_norm(
            op, G_tau, n_iter=n_lanczos, tol=1e-3, seed=draw_seed, G_tau_lu=G_tau_lu
        )

    if method == "from_delta":
        if delta_D is None:
            raise ValueError("method='from_delta' requires delta_D.")
        dD = np.asarray(delta_D, dtype=np.float64)
        sigma_est = float(np.sqrt(np.mean(dD[:, :, 1:] ** 2))) if dD.shape[2] > 1 else 0.0
        if sigma_est == 0.0:
            return OperatorNoiseEstimate(
                delta_op=0.0,
                method=method,
                sigma_est=0.0,
                n_draws=1,
                per_draw_norms=np.zeros(1, dtype=np.float64),
            )
        val = _op_norm_for_delta(dD, int(seed))
        return OperatorNoiseEstimate(
            delta_op=val,
            method=method,
            sigma_est=sigma_est,
            n_draws=1,
            per_draw_norms=np.array([val], dtype=np.float64),
        )

    draws = max(1, int(n_draws))
    rng = np.random.default_rng(int(seed))
    norms = np.empty(draws, dtype=np.float64)

    if method == "from_sigma":
        if sigma_abs is None or float(sigma_abs) < 0.0:
            raise ValueError("method='from_sigma' requires sigma_abs >= 0.")
        sig = float(sigma_abs)
        if sig == 0.0:
            return OperatorNoiseEstimate(
                delta_op=0.0,
                method=method,
                sigma_est=0.0,
                n_draws=draws,
                per_draw_norms=np.zeros(draws, dtype=np.float64),
            )
        n_xs = n_full // basis.n_ts
        shape = (n_xs, n_xs, grid.n_tr)
        for r in range(draws):
            z = rng.standard_normal(shape).astype(np.float64)
            if corr_time is not None and float(corr_time) > 0.0:
                s_samp = float(corr_time) / float(grid.dt_r)
                if s_samp > 1e-6:
                    z = scipy.ndimage.gaussian_filter1d(z, sigma=s_samp, axis=2, mode="reflect")
                    z_std = float(np.std(z[:, :, 1:])) if z.shape[2] > 1 else float(np.std(z))
                    if z_std > 0.0:
                        z = z / z_std
            dD = sig * z
            dD[:, :, 0] = 0.0
            norms[r] = _op_norm_for_delta(dD, int(seed) + 1009 * (r + 1))
        return OperatorNoiseEstimate(
            delta_op=float(np.mean(norms)),
            method=method,
            sigma_est=sig,
            n_draws=draws,
            per_draw_norms=norms,
        )

    # method == "from_antisymmetric"
    if D is None:
        raise ValueError("method='from_antisymmetric' requires D.")
    D_arr = np.asarray(D, dtype=np.float64)
    if D_arr.ndim != 3 or D_arr.shape[0] != D_arr.shape[1] or D_arr.shape[2] != grid.n_tr:
        raise ValueError(f"Expected D of shape (N_xs, N_xs, {grid.n_tr}), got {D_arr.shape}.")

    sigma_est = estimate_trace_noise_from_reciprocity(D_arr)
    if sigma_est == 0.0:
        return OperatorNoiseEstimate(
            delta_op=0.0,
            method=method,
            sigma_est=0.0,
            n_draws=draws,
            per_draw_norms=np.zeros(draws, dtype=np.float64),
        )

    # Surrogate symmetric noise preserving exact variance & temporal correlation of independent noise:
    # A[k, j] = 0.5 * (D[k, j] - D[j, k]) has the exact same distribution as S_noise = 0.5 * (E[k, j] + E[j, k])
    # for k < j, and diagonal E[j, j] has variance 2 * Var(A[k, j]).
    n_xs = D_arr.shape[0]
    A = 0.5 * (D_arr - np.swapaxes(D_arr, 0, 1))
    A[:, :, 0] = 0.0
    iu, ju = np.triu_indices(n_xs, k=1)
    n_pairs = iu.size
    diag_idx = np.arange(n_xs)
    nbr_idx = (diag_idx + 1) % n_xs

    for r in range(draws):
        signs_off = rng.choice(np.array([-1.0, 1.0]), size=n_pairs)
        signs_diag = rng.choice(np.array([-1.0, 1.0]), size=n_xs)
        S_sur = np.zeros_like(D_arr, dtype=np.float64)
        vals_off = A[iu, ju, :] * signs_off[:, None]
        S_sur[iu, ju, :] = vals_off
        S_sur[ju, iu, :] = vals_off
        S_sur[diag_idx, diag_idx, :] = math.sqrt(2.0) * A[diag_idx, nbr_idx, :] * signs_diag[:, None]
        norms[r] = _op_norm_for_delta(S_sur, int(seed) + 1009 * (r + 1))

    return OperatorNoiseEstimate(
        delta_op=float(np.mean(norms)),
        method=method,
        sigma_est=sigma_est,
        n_draws=draws,
        per_draw_norms=norms,
    )
