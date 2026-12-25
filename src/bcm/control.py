"""Support-masked regularized Boundary Control solver and Euclidean volume estimator."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time
from typing import Any
import warnings

import numpy as np
import scipy.linalg
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from bcm.connecting import ConnectingLinearOperator
from bcm.spatial import BoundaryControlSpace
from bcm.temporal import (
    BSplineBasis,
    quadrature_weights,
    resolve_receiver_quadrature,
)


def build_spacetime_gram(G_t: sp.spmatrix, G_x: sp.spmatrix) -> sp.csc_matrix:
    """Assemble the sparse space-time Gram matrix ``G = G_t kron G_x`` in ``(i, j)`` row-major order."""
    return sp.kron(G_t, G_x, format="csc").astype(np.float64)


def build_spacetime_sobolev_gram(
    G_t: sp.spmatrix,
    G_x: sp.spmatrix,
    K_t: sp.spmatrix | None = None,
    K_x: sp.spmatrix | None = None,
    *,
    beta_t: float = 0.0,
    beta_x: float = 0.0,
) -> sp.csc_matrix:
    """Assemble the sparse SPD space-time Sobolev ``H^1`` Gram matrix in ``(i, j)`` row-major order.

    Computes
    ``G_reg = (G_t kron G_x) + beta_t * (K_t kron G_x) + beta_x * (G_t kron K_x)``
    so that ``f^T G_reg f = ||f||_{L^2}^2 + beta_t ||d_t f||_{L^2}^2 + beta_x ||grad_Gamma f||_{L^2}^2``.

    Because the D-to-N control operator ``W_D2N: L^2 -> L^2`` is order 0 (non-compact),
    regularizing with ``beta_t > 0`` and/or ``beta_x > 0`` makes ``W_D2N: H^1 -> L^2`` compact
    (order -1), selectively damping high-frequency optical-branch and boundary-layer oscillations
    while preserving smooth interior wave-cap modes and retaining the exact sparsity pattern of ``G``.
    """
    bt = float(beta_t)
    bx = float(beta_x)
    if bt < 0.0:
        raise ValueError(f"beta_t must be >= 0, got {beta_t}")
    if bx < 0.0:
        raise ValueError(f"beta_x must be >= 0, got {beta_x}")

    G_reg = sp.kron(G_t, G_x, format="csc").astype(np.float64)
    if bt > 0.0:
        if K_t is None:
            raise ValueError("K_t must be provided when beta_t > 0.")
        if K_t.shape != G_t.shape:
            raise ValueError(f"K_t shape {K_t.shape} does not match G_t shape {G_t.shape}.")
        G_reg = (G_reg + bt * sp.kron(K_t, G_x, format="csc")).tocsc()
    if bx > 0.0:
        if K_x is None:
            raise ValueError("K_x must be provided when beta_x > 0.")
        if K_x.shape != G_x.shape:
            raise ValueError(f"K_x shape {K_x.shape} does not match G_x shape {G_x.shape}.")
        G_reg = (G_reg + bx * sp.kron(G_t, K_x, format="csc")).tocsc()

    G_reg = (0.5 * (G_reg + G_reg.T)).tocsc()
    return G_reg.astype(np.float64, copy=False)


def build_volume_rhs(basis: BSplineBasis, b_x: np.ndarray) -> np.ndarray:
    """Assemble the exact volume control RHS ``b[i, j] = (int (T-t) psi_i dt) * (int phi_j dS_e)``."""
    b_t = basis.volume_rhs()
    return np.kron(b_t, np.asarray(b_x, dtype=np.float64)).astype(np.float64, copy=False)


def contract_receiver_functional(
    S_phi: np.ndarray,
    t_r: np.ndarray,
    t_s: np.ndarray,
    T: float,
    *,
    quadrature: str = "auto",
    substeps_per_spline: int | None = None,
    right_unclamped: int = 0,
) -> np.ndarray:
    """Return ``r_phi`` of shape ``(N_t_s, N_x)`` with ``r_phi[i, j] = int_0^T (T - t) S_phi[j](t - t_i) dt``.

    Rejects odd ``substeps_per_spline`` under ``quadrature="simpson"`` (which flips Simpson parity
    across spline-knot kinks), while ``quadrature="auto"`` selects composite Simpson whenever the
    uniform knot shift stride is even (preserving ``O(dt_r^4)`` accuracy against the nonzero
    endpoint slope of ``(T - t)`` at ``t = T``). Flatten with ``.reshape(-1)`` to match
    ``BoundaryControlSpace`` row-major ``(i, j)`` ordering.
    """
    S_arr = np.asarray(S_phi, dtype=np.float64)
    if S_arr.ndim != 2:
        raise ValueError(f"Expected S_phi of shape (N_x, N_t_r), got {S_arr.shape}.")
    t_r_arr = np.asarray(t_r, dtype=np.float64).reshape(-1)
    t_s_arr = np.asarray(t_s, dtype=np.float64).reshape(-1)
    T_val = float(T)
    if S_arr.shape[1] != t_r_arr.size:
        raise ValueError(
            f"S_phi time length {S_arr.shape[1]} does not match len(t_r)={t_r_arr.size}."
        )

    mask_T = t_r_arr <= T_val + 1e-12
    t_T = t_r_arr[mask_T]
    if t_T.size < 2:
        raise ValueError(f"Need at least 2 recording instants on [0, T], got {t_T.size}.")

    diffs_T = np.diff(t_T)
    dt_r = float(diffs_T[0])
    is_uniform = bool(np.allclose(diffs_T, dt_r, rtol=1e-9, atol=1e-12))
    if is_uniform:
        r_eff: int | None = int(substeps_per_spline) if substeps_per_spline is not None else None
        if r_eff is None and t_s_arr.size >= 2 and dt_r > 0.0:
            diffs_s = np.diff(t_s_arr)
            dt_s_est = float(diffs_s[0])
            if dt_s_est > 0.0 and bool(np.allclose(diffs_s, dt_s_est, rtol=1e-9, atol=1e-12)):
                cand_r = round(dt_s_est / dt_r)
                if cand_r >= 1 and abs(cand_r * dt_r - dt_s_est) <= 1e-9 * dt_s_est:
                    r_eff = int(cand_r)
        rule = resolve_receiver_quadrature(
            r_eff, t_T.size, quadrature, right_unclamped=int(right_unclamped)
        )
        w_T = quadrature_weights(t_T.size, dt_r, rule=rule)
    else:
        if quadrature == "simpson":
            raise ValueError("quadrature='simpson' requires a uniform recording grid t_r.")
        w_T = np.empty_like(t_T)
        w_T[0] = 0.5 * (t_T[1] - t_T[0])
        w_T[-1] = 0.5 * (t_T[-1] - t_T[-2])
        w_T[1:-1] = 0.5 * (t_T[2:] - t_T[:-2])

    wb = w_T * (T_val - t_T)
    n_ts = int(t_s_arr.size)
    n_x = int(S_arr.shape[0])
    n_T = int(t_T.size)
    r_phi = np.zeros((n_ts, n_x), dtype=np.float64)

    interp_fn: Any = None
    for i, ti in enumerate(t_s_arr):
        ti_f = float(ti)
        if is_uniform and dt_r > 0.0:
            shift = round(ti_f / dt_r)
            if shift >= 0 and abs(shift * dt_r - ti_f) <= 1e-10 * max(1.0, T_val):
                if shift < n_T:
                    r_phi[i] = S_arr[:, : n_T - shift] @ wb[shift:]
                continue

        tau = t_T - ti_f
        valid = tau >= -1e-12
        if not np.any(valid):
            continue
        tau_v = np.clip(tau[valid], 0.0, t_r_arr[-1])
        if is_uniform and dt_r > 0.0:
            idx = np.rint(tau_v / dt_r).astype(np.int64)
            idx = np.clip(idx, 0, t_r_arr.size - 1)
            if np.allclose(tau_v, t_r_arr[idx], atol=1e-11):
                r_phi[i] = S_arr[:, idx] @ wb[valid]
                continue
        if interp_fn is None:
            from scipy.interpolate import interp1d

            interp_fn = interp1d(
                t_r_arr, S_arr, axis=1, kind="cubic", bounds_error=False, fill_value=0.0
            )
        r_phi[i] = interp_fn(tau_v) @ wb[valid]

    return r_phi


def build_volume_rhs_from_dataset(
    dataset: Any,
    *,
    quadrature: str = "auto",
) -> np.ndarray:
    """Build the full-space volume RHS ``q_one`` matching ``dataset.bc_type``.

    - ``bc_type == 'neumann'``: geometric ``q_one = +b_one = b_t kron b_x``.
    - ``bc_type == 'dirichlet'``: data-dependent ``q_one = -r_one`` contracted from ``dataset.S_one``.
    """
    bc_type = dataset.bc_type
    if bc_type == "neumann":
        return build_volume_rhs(dataset.basis, dataset.b_x)
    if bc_type == "dirichlet":
        if dataset.S_one is None:
            raise ValueError(
                "bc_type='dirichlet' requires dataset.S_one to construct the volume RHS q_one = -r_one."
            )
        r_one = contract_receiver_functional(
            dataset.S_one,
            dataset.grid.times,
            dataset.basis.knots,
            dataset.T,
            quadrature=quadrature,
            substeps_per_spline=int(dataset.substeps_per_spline),
            right_unclamped=int(dataset.right_unclamped),
        )
        return (-r_one).reshape(-1).astype(np.float64, copy=False)
    raise ValueError(f"Unsupported dataset.bc_type {bc_type!r}; expected 'neumann' or 'dirichlet'.")


def relative_alpha_metrics(
    alpha: float,
    K_tilde: np.ndarray | ConnectingLinearOperator,
    G: sp.spmatrix | None = None,
) -> dict[str, float]:
    """Compute raw and scale-normalized regularization ratios for N-to-D vs. D-to-N comparisons.

    Returns a dict with ``alpha``, ``k_spectral_norm`` (``||K_tilde||_2``), ``alpha_rel_spectral``
    (``alpha / ||K_tilde||_2``), and (when dense ``K_tilde`` and ``G`` are provided) ``alpha_rel_trace``
    (``alpha / (tr(K_tilde) / tr(G))``).
    """
    alpha_f = float(alpha)
    if isinstance(K_tilde, np.ndarray):
        n = K_tilde.shape[0]
        if n <= 1200:
            eigs = scipy.linalg.eigvalsh(0.5 * (K_tilde + K_tilde.T))
            k_norm = float(max(abs(float(eigs[0])), abs(float(eigs[-1]))))
        else:
            ev = spla.eigsh(K_tilde, k=1, which="LM", return_eigenvectors=False)
            k_norm = float(abs(ev[0]))
        tr_k = float(np.trace(K_tilde))
    else:
        ev = spla.eigsh(K_tilde, k=1, which="LM", return_eigenvectors=False)
        k_norm = float(abs(ev[0]))
        tr_k = float("nan")

    out: dict[str, float] = {
        "alpha": alpha_f,
        "k_spectral_norm": k_norm,
        "alpha_rel_spectral": alpha_f / k_norm if k_norm > 0.0 else float("nan"),
    }
    if G is not None and math.isfinite(tr_k):
        tr_g = float(np.sum(G.diagonal()))
        ratio = tr_k / tr_g if tr_g > 0.0 else float("nan")
        out["trace_scale"] = ratio
        out["alpha_rel_trace"] = alpha_f / ratio if (math.isfinite(ratio) and ratio > 0.0) else float("nan")
    return out


def compute_support_mask(
    basis: BSplineBasis,
    control_space: BoundaryControlSpace,
    tau: float | int | Callable[[np.ndarray], np.ndarray] | Any,
    tol: float = 1e-12,
    support_mode: str = "strict",
) -> np.ndarray:
    """Return sorted flat active indices ``I_tau`` for support profile ``tau``.

    Modes
    -----
    - ``"strict"`` (default): strict inclusion ``supp(phi_j) x supp(psi_i) subset S_tau``,
      i.e. ``t_i >= T - min_{x in supp(phi_j)} tau(x) - tol * dt_s``.
    - ``"nodal"``: evaluates ``tau(x_j)`` at each control DOF coordinate ``x_j``,
      i.e. ``t_i >= T - tau(x_j) - tol * dt_s``.
    - ``"centered"``: FWHM core midpoint ``0.5 * (min_{supp(phi_j)} tau + tau(x_j))``,
      eliminating the ``+-h_x`` cone shift of strict/nodal masking while matching strict
      masking identically on constant slabs.
    """
    if support_mode == "strict":
        tau_eff = control_space.min_tau_on_supports(tau)  # (N_xs,)
    elif support_mode == "nodal":
        tau_eff = control_space.nodal_tau_values(tau)  # (N_xs,)
    elif support_mode == "centered":
        tau_eff = 0.5 * (
            control_space.min_tau_on_supports(tau) + control_space.nodal_tau_values(tau)
        )
    else:
        raise ValueError(
            f"Unsupported support_mode {support_mode!r}; expected 'strict', 'nodal', or 'centered'."
        )
    t_i = basis.knots.reshape(-1, 1)  # (N_ts, 1)
    threshold = (basis.T - tau_eff.reshape(1, -1)) - float(tol) * basis.dt_s
    # Also require tau_eff > 0 so zero-tau regions never activate boundary knots
    mask_2d = (t_i >= threshold) & (tau_eff.reshape(1, -1) > 0.0)
    return np.flatnonzero(mask_2d.reshape(-1)).astype(np.int64)


@dataclass
class ControlSolveResult:
    """Result of solving ``(K_tilde_tau + alpha * G_tau) f_alpha = b_tau``."""

    f_active: np.ndarray
    f_full: np.ndarray
    active_indices: np.ndarray
    volume_estimate: float
    alpha: float
    converged: bool
    n_iters: int
    rel_residual: float
    solve_time: float


def solve_control_problem(
    K_tilde: np.ndarray | ConnectingLinearOperator,
    G: sp.spmatrix,
    b: np.ndarray,
    active_indices: np.ndarray,
    alpha: float,
    *,
    n_ts: int | None = None,
    n_xs: int | None = None,
    solver: str = "cg",
    preconditioner: str = "gram_lu",
    rtol: float = 1e-10,
    atol: float = 0.0,
    maxiter: int = 2000,
    compute_residual: bool = True,
    alpha_floor: float | None = None,
) -> ControlSolveResult:
    """Solve the support-masked SPD regularized control system ``(K_tau + alpha G_tau) f = b_tau``.

    Supports both dense ``K_tilde`` arrays and matrix-free ``ConnectingLinearOperator`` objects.
    """
    if alpha <= 0.0:
        raise ValueError(f"Regularization parameter alpha must be > 0, got {alpha}")
    if alpha_floor is not None and float(alpha) < float(alpha_floor):
        warnings.warn(
            f"Chosen alpha={alpha:.3e} falls below generalized noise/SPD floor "
            f"alpha_floor={float(alpha_floor):.3e}.",
            RuntimeWarning,
            stacklevel=2,
        )

    t0 = time.perf_counter()
    b_arr = np.asarray(b, dtype=np.float64).reshape(-1)
    n_full = int(b_arr.size)
    idx = np.asarray(active_indices, dtype=np.int64).reshape(-1)
    n_act = int(idx.size)

    def _reshape_full(vec: np.ndarray) -> np.ndarray:
        if n_ts is not None and n_xs is not None:
            return vec.reshape(n_ts, n_xs)
        if isinstance(K_tilde, ConnectingLinearOperator):
            return vec.reshape(K_tilde.n_ts, K_tilde.n_xs)
        return vec

    if n_act == 0:
        return ControlSolveResult(
            f_active=np.empty(0, dtype=np.float64),
            f_full=_reshape_full(np.zeros(n_full, dtype=np.float64)),
            active_indices=idx,
            volume_estimate=0.0,
            alpha=float(alpha),
            converged=True,
            n_iters=0,
            rel_residual=0.0,
            solve_time=time.perf_counter() - t0,
        )

    G_csc = G.tocsc()
    G_tau = G_csc[idx, :][:, idx].tocsc()
    b_tau = b_arr[idx]
    b_norm = float(np.linalg.norm(b_tau))

    is_dense = isinstance(K_tilde, np.ndarray)

    if solver == "direct":
        if not is_dense:
            raise ValueError("solver='direct' requires a dense K_tilde ndarray.")
        A_tau = np.array(K_tilde[np.ix_(idx, idx)], dtype=np.float64, copy=True)
        G_coo = G_tau.tocoo()
        A_tau[G_coo.row, G_coo.col] += float(alpha) * G_coo.data
        cho = scipy.linalg.cho_factor(A_tau, lower=True, overwrite_a=True, check_finite=False)
        f_act = scipy.linalg.cho_solve(cho, b_tau, check_finite=False)
        if compute_residual:
            # Recompute exact residual using K_tilde submatrix + sparse G_tau without keeping an extra dense copy
            K_f = K_tilde[np.ix_(idx, idx)] @ f_act
            res = K_f + float(alpha) * (G_tau @ f_act) - b_tau
            rel_res = float(np.linalg.norm(res)) / b_norm if b_norm > 0.0 else 0.0
        else:
            rel_res = 0.0
        n_iters = 1
        converged = True
    elif solver == "cg":
        if is_dense:
            K_tau = np.ascontiguousarray(K_tilde[np.ix_(idx, idx)], dtype=np.float64)

            def _matvec(v: np.ndarray) -> np.ndarray:
                return K_tau @ v + float(alpha) * (G_tau @ v)

            A_op = spla.LinearOperator((n_act, n_act), matvec=_matvec, rmatvec=_matvec, dtype=np.float64)
        else:
            K_tau_op = K_tilde.restricted(idx)

            def _matvec(v: np.ndarray) -> np.ndarray:
                return K_tau_op.matvec(v) + float(alpha) * (G_tau @ v)

            A_op = spla.LinearOperator((n_act, n_act), matvec=_matvec, rmatvec=_matvec, dtype=np.float64)

        M_op: spla.LinearOperator | None
        if preconditioner == "gram_lu":
            lu = spla.splu((float(alpha) * G_tau).tocsc())
            M_op = spla.LinearOperator((n_act, n_act), matvec=lu.solve, rmatvec=lu.solve, dtype=np.float64)
        elif preconditioner == "jacobi":
            diag = float(alpha) * G_tau.diagonal()
            if is_dense:
                diag = diag + np.diag(K_tau)
            inv_diag = 1.0 / np.maximum(diag, 1e-15)
            M_op = spla.LinearOperator(
                (n_act, n_act), matvec=lambda v: inv_diag * v, rmatvec=lambda v: inv_diag * v, dtype=np.float64
            )
        elif preconditioner == "none":
            M_op = None
        else:
            raise ValueError(
                f"Unsupported preconditioner {preconditioner!r}; expected 'gram_lu', 'jacobi', or 'none'."
            )

        iter_count = 0

        def _cb(_xk: np.ndarray) -> None:
            nonlocal iter_count
            iter_count += 1

        f_act, info = spla.cg(
            A_op,
            b_tau,
            rtol=rtol,
            atol=atol,
            maxiter=maxiter,
            M=M_op,
            callback=_cb,
        )
        Af = A_op.matvec(f_act)
        res = Af - b_tau
        rel_res = float(np.linalg.norm(res)) / b_norm if b_norm > 0.0 else 0.0
        n_iters = iter_count
        finite_ok = bool(np.all(np.isfinite(f_act)))
        spd_ok = True if b_norm == 0.0 else (finite_ok and float(np.dot(f_act, Af)) > 0.0)
        converged = (info == 0) and finite_ok and spd_ok and (rel_res <= max(1e-3, 100.0 * rtol))
    else:
        raise ValueError(f"Unsupported solver {solver!r}; expected 'cg' or 'direct'.")

    f_full_flat = np.zeros(n_full, dtype=np.float64)
    f_full_flat[idx] = f_act
    vol_est = float(np.dot(f_act, b_tau))

    return ControlSolveResult(
        f_active=f_act,
        f_full=_reshape_full(f_full_flat),
        active_indices=idx,
        volume_estimate=vol_est,
        alpha=float(alpha),
        converged=converged,
        n_iters=n_iters,
        rel_residual=rel_res,
        solve_time=time.perf_counter() - t0,
    )


def estimate_volume_curve(
    K_tilde: np.ndarray | ConnectingLinearOperator,
    G: sp.spmatrix,
    b: np.ndarray,
    basis: BSplineBasis,
    control_space: BoundaryControlSpace,
    tau_values: Sequence[float],
    alpha: float,
    *,
    solver: str = "cg",
    preconditioner: str = "gram_lu",
    rtol: float = 1e-10,
    maxiter: int = 2000,
) -> tuple[np.ndarray, np.ndarray, list[ControlSolveResult]]:
    """Evaluate Euclidean volume estimates ``m_hat(tau)`` across a sequence of constant ``tau`` values."""
    taus = np.asarray(tau_values, dtype=np.float64)
    volumes = np.empty_like(taus, dtype=np.float64)
    results: list[ControlSolveResult] = []

    for idx_t, tau_val in enumerate(taus):
        active = compute_support_mask(basis, control_space, float(tau_val))
        res = solve_control_problem(
            K_tilde=K_tilde,
            G=G,
            b=b,
            active_indices=active,
            alpha=alpha,
            n_ts=basis.n_ts,
            n_xs=control_space.n_xs,
            solver=solver,
            preconditioner=preconditioner,
            rtol=rtol,
            maxiter=maxiter,
        )
        volumes[idx_t] = res.volume_estimate
        results.append(res)

    return taus, volumes, results


class BCVolumeEstimator:
    """Reusable Boundary Control volume primitive exposing ``compute_domain_volume(tau_fn, alpha)``.

    Wraps ``(K_tilde, G, b, basis, control_space)``, pre-converts ``G`` to CSC once, and
    optionally caches solves keyed by ``(active_indices_bytes, alpha)`` so identical discrete
    support masks during 1D BDF root-finding incur zero redundant linear solves.
    """

    def __init__(
        self,
        K_tilde: np.ndarray | ConnectingLinearOperator,
        G: sp.spmatrix,
        b: np.ndarray,
        basis: BSplineBasis,
        control_space: BoundaryControlSpace,
        *,
        solver: str = "direct",
        preconditioner: str = "gram_lu",
        support_mode: str = "strict",
        tol: float = 1e-12,
        rtol: float = 1e-10,
        atol: float = 0.0,
        maxiter: int = 2000,
        cache_by_mask: bool = True,
        alpha_floor: float | None = None,
    ) -> None:
        self.K_tilde = K_tilde
        self.G = G.tocsc()
        self.b = np.asarray(b, dtype=np.float64).reshape(-1)
        self.basis = basis
        self.control_space = control_space
        self.solver = solver
        self.preconditioner = preconditioner
        self.support_mode = support_mode
        self.tol = float(tol)
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.maxiter = int(maxiter)
        self.cache_by_mask = bool(cache_by_mask)
        self.alpha_floor = float(alpha_floor) if alpha_floor is not None else None
        self._mask_cache: dict[tuple[bytes, float], ControlSolveResult] = {}
        self._slab_factors: dict[tuple[bytes, float], tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
        self.n_solves: int = 0
        self.n_cache_hits: int = 0
        self.n_slab_schur_solves: int = 0

    def clear_cache(self) -> None:
        """Clear cached control solve results and cached slab Cholesky factors."""
        self._mask_cache.clear()
        self._slab_factors.clear()

    def prepare_slab(self, s: float, alpha: float) -> float:
        """Pre-factorize the constant depth-slab system ``(K_{I_1} + alpha G_{I_1})`` for Schur-accelerated cap solves.

        Any subsequent ``compute_domain_volume(tau_fn, alpha)`` whose active index set ``I_2`` is a
        superset of ``I_1`` (such as every Lemma 7 cap ``tau_A``, ``tau_B``, ``tau_{A u B}`` at depth ``s``)
        solves only the bordered Schur complement of size ``|I_2 \\ I_1|`` instead of refactoring ``I_2``
        from scratch—yielding exact machine-precision agreement with a 5x-50x speedup in 3D BDF curves.
        """
        alpha_f = float(alpha)
        active_1 = compute_support_mask(
            self.basis,
            self.control_space,
            float(s),
            tol=self.tol,
            support_mode=self.support_mode,
        )
        res_1 = self.solve_for_tau(float(s), alpha_f, compute_residual=False)
        if self.solver == "direct" and isinstance(self.K_tilde, np.ndarray) and active_1.size > 0:
            key = (active_1.tobytes(), alpha_f)
            if key not in self._slab_factors:
                A11 = np.array(self.K_tilde[np.ix_(active_1, active_1)], dtype=np.float64, copy=True)
                G11 = self.G[active_1, :][:, active_1].tocoo()
                A11[G11.row, G11.col] += alpha_f * G11.data
                L11, _low = scipy.linalg.cho_factor(
                    A11, lower=True, overwrite_a=True, check_finite=False
                )
                f1 = scipy.linalg.cho_solve((L11, True), self.b[active_1], check_finite=False)
                self._slab_factors[key] = (active_1.copy(), L11, f1, float(np.dot(f1, self.b[active_1])))
        return float(res_1.volume_estimate)

    def _try_slab_schur_volume(self, active: np.ndarray, alpha_f: float) -> float | None:
        """Compute exact ``b_2^T A_2^{-1} b_2`` via a cached largest-subset slab Cholesky factor."""
        if (
            self.solver != "direct"
            or not isinstance(self.K_tilde, np.ndarray)
            or not self._slab_factors
            or active.size == 0
        ):
            return None
        best_entry: tuple[np.ndarray, np.ndarray, np.ndarray, float] | None = None
        best_m = 0
        for (_kbytes, kalpha), entry in self._slab_factors.items():
            if kalpha != alpha_f:
                continue
            idx1 = entry[0]
            if idx1.size > best_m and idx1.size <= active.size:
                # Both idx1 and active are strictly sorted int64 arrays
                pos = np.searchsorted(active, idx1)
                if np.all(pos < active.size) and np.array_equal(active[pos], idx1):
                    best_m = int(idx1.size)
                    best_entry = entry
        if best_entry is None:
            return None

        idx1, L11, f1, vol1 = best_entry
        if idx1.size == active.size:
            return vol1
        delta = np.setdiff1d(active, idx1, assume_unique=True)
        if delta.size >= idx1.size:
            return None

        A1d = np.array(self.K_tilde[np.ix_(idx1, delta)], dtype=np.float64, copy=True)
        G1d = self.G[idx1, :][:, delta].tocoo()
        A1d[G1d.row, G1d.col] += alpha_f * G1d.data

        Add = np.array(self.K_tilde[np.ix_(delta, delta)], dtype=np.float64, copy=True)
        Gdd = self.G[delta, :][:, delta].tocoo()
        Add[Gdd.row, Gdd.col] += alpha_f * Gdd.data

        Z = scipy.linalg.solve_triangular(L11, A1d, lower=True, check_finite=False)
        S = Add - Z.T @ Z
        S = 0.5 * (S + S.T)
        b_tilde = self.b[delta] - A1d.T @ f1
        try:
            Ls = scipy.linalg.cho_factor(S, lower=True, overwrite_a=True, check_finite=False)
        except scipy.linalg.LinAlgError:
            return None
        f_d = scipy.linalg.cho_solve(Ls, b_tilde, check_finite=False)
        self.n_slab_schur_solves += 1
        return float(vol1 + np.dot(b_tilde, f_d))

    @classmethod
    def from_dataset(
        cls,
        dataset: Any,
        K_tilde: np.ndarray | ConnectingLinearOperator,
        G: sp.spmatrix,
        control_space: Any | None = None,
        *,
        quadrature: str = "auto",
        **kwargs: Any,
    ) -> BCVolumeEstimator:
        """Construct a ``BCVolumeEstimator`` with ``q_one`` automatically matched to ``dataset.bc_type``."""
        space = control_space if control_space is not None else dataset.control_basis
        if space is None:
            raise ValueError(
                "control_space must be provided when dataset.control_basis is None."
            )
        q_one = build_volume_rhs_from_dataset(dataset, quadrature=quadrature)
        return cls(
            K_tilde=K_tilde,
            G=G,
            b=q_one,
            basis=dataset.basis,
            control_space=space,
            **kwargs,
        )

    def solve_for_tau(
        self,
        tau_fn: float | int | Callable[[np.ndarray], np.ndarray] | Any,
        alpha: float,
        *,
        compute_residual: bool = True,
    ) -> ControlSolveResult:
        """Solve the regularized BC linear system on ``S_tau`` and return the full ``ControlSolveResult``."""
        active = compute_support_mask(
            self.basis,
            self.control_space,
            tau_fn,
            tol=self.tol,
            support_mode=self.support_mode,
        )
        alpha_f = float(alpha)
        if self.cache_by_mask:
            key = (active.tobytes(), alpha_f)
            cached = self._mask_cache.get(key)
            if cached is not None:
                self.n_cache_hits += 1
                return cached

        res = solve_control_problem(
            K_tilde=self.K_tilde,
            G=self.G,
            b=self.b,
            active_indices=active,
            alpha=alpha_f,
            n_ts=self.basis.n_ts,
            n_xs=self.control_space.n_xs,
            solver=self.solver,
            preconditioner=self.preconditioner,
            rtol=self.rtol,
            atol=self.atol,
            maxiter=self.maxiter,
            compute_residual=compute_residual,
            alpha_floor=self.alpha_floor,
        )
        self.n_solves += 1
        if self.cache_by_mask:
            self._mask_cache[(active.tobytes(), alpha_f)] = res
        return res

    def compute_domain_volume(
        self,
        tau_fn: float | int | Callable[[np.ndarray], np.ndarray] | Any,
        alpha: float,
    ) -> float:
        """Solve the regularized BC system on ``S_tau`` and return estimated Euclidean volume ``m(tau)``."""
        alpha_f = float(alpha)
        if self._slab_factors and self.solver == "direct" and isinstance(self.K_tilde, np.ndarray):
            active = compute_support_mask(
                self.basis,
                self.control_space,
                tau_fn,
                tol=self.tol,
                support_mode=self.support_mode,
            )
            key = (active.tobytes(), alpha_f)
            if self.cache_by_mask and key in self._mask_cache:
                self.n_cache_hits += 1
                return float(self._mask_cache[key].volume_estimate)
            vol_schur = self._try_slab_schur_volume(active, alpha_f)
            if vol_schur is not None:
                self.n_solves += 1
                if self.cache_by_mask:
                    self._mask_cache[key] = ControlSolveResult(
                        f_active=np.empty(0, dtype=np.float64),
                        f_full=np.empty(0, dtype=np.float64),
                        active_indices=active,
                        volume_estimate=vol_schur,
                        alpha=alpha_f,
                        converged=True,
                        n_iters=1,
                        rel_residual=0.0,
                        solve_time=0.0,
                    )
                return vol_schur
        return float(self.solve_for_tau(tau_fn, alpha_f, compute_residual=False).volume_estimate)

    def __call__(
        self,
        tau_fn: float | int | Callable[[np.ndarray], np.ndarray] | Any,
        alpha: float,
    ) -> float:
        return self.compute_domain_volume(tau_fn, alpha)


@dataclass
class AlphaSelectionResult:
    """Result of principled Tikhonov regularization parameter selection.

    All diagnostics are computed purely from ``(K_tilde_tau, G_tau, b_tau)`` (plus an explicit
    noise/discrepancy level for Morozov's principle), without using any ground-truth solution
    or target volume.
    """

    method: str
    alpha: float
    control_result: ControlSolveResult
    alphas: np.ndarray
    solution_norms: np.ndarray
    residual_norms: np.ndarray
    volume_estimates: np.ndarray
    curvatures: np.ndarray
    quasi_opt_scores: np.ndarray
    b_gram_inv_norm: float
    noise_level: float | None = None
    morozov_target: float | None = None
    operator_noise_norm: float | None = None
    rhs_noise_norm: float | None = None
    alpha_floor: float | None = None
    selection_time: float = 0.0


def select_regularization_parameter(
    K_tilde: np.ndarray | ConnectingLinearOperator,
    G: sp.spmatrix,
    b: np.ndarray,
    active_indices: np.ndarray,
    *,
    method: str = "morozov",
    alpha_range: tuple[float, float] = (1e-9, 1e-2),
    n_grid: int = 15,
    refine_steps: int = 4,
    noise_level: float | None = None,
    noise_level_rel: float | None = None,
    operator_noise_norm: float | None = None,
    rhs_noise_norm: float | None = None,
    alpha_floor: float | None = None,
    morozov_tau: float = 1.05,
    n_ts: int | None = None,
    n_xs: int | None = None,
    solver: str = "cg",
    preconditioner: str = "gram_lu",
    rtol: float = 1e-10,
    atol: float = 0.0,
    maxiter: int = 2000,
) -> AlphaSelectionResult:
    """Select the Tikhonov regularization parameter ``alpha`` for ``(K_tau + alpha G_tau) f = b_tau``.

    Implements parameter selection rules in the natural Hilbert-space norms
    (control norm ``eta(alpha) = ||f_alpha||_{G_tau}``, normal-equation residual norm
    ``rho(alpha) = ||K_tau f_alpha - b_tau||_{G_tau^{-1}} = alpha * eta(alpha)``):

    - ``"l_curve"``: Maximizes the exact analytical curvature ``kappa(alpha)`` of the log-log
      L-curve ``(log rho(alpha), log eta(alpha))``, constrained to ``alpha >= effective_floor``.
    - ``"quasi_optimality"``: Minimizes the normalized quasi-optimality functional
      ``Q_rel(alpha) = ||alpha * df_alpha/dalpha||_{G_tau} / ||f_alpha||_{G_tau}``,
      constrained to ``alpha >= effective_floor``.
    - ``"operator_floor"``: Closed-form spectral-shift floor ``alpha = morozov_tau * delta_op``
      for pure operator noise ``delta_op = ||G_tau^{-1/2} delta_K_tau G_tau^{-1/2}||_2``
      (where normal-equation discrepancy ``alpha * eta = tau * delta_op * eta`` cancels ``eta``).
    - ``"generalized_discrepancy"``: Solves ``(alpha - morozov_tau * delta_op) * eta(alpha) = morozov_tau * delta_b``
      for ``alpha > morozov_tau * delta_op`` when RHS/quadrature error ``delta_b > 0``; collapses
      cleanly to ``alpha = morozov_tau * delta_op`` when ``delta_b == 0`` (and ``alpha_min`` when
      both noise levels are zero).
    - ``"morozov"``: RHS-only Morozov discrepancy ``rho(alpha) = morozov_tau * delta``.
    """
    valid_methods = (
        "l_curve",
        "quasi_optimality",
        "morozov",
        "operator_floor",
        "generalized_discrepancy",
    )
    if method not in valid_methods:
        raise ValueError(f"Unsupported alpha selection method {method!r}; expected one of {valid_methods}.")

    alpha_min, alpha_max = float(alpha_range[0]), float(alpha_range[1])
    if not (0.0 < alpha_min < alpha_max):
        raise ValueError(f"Require 0 < alpha_range[0] < alpha_range[1], got {alpha_range}.")
    if n_grid < 3:
        raise ValueError(f"n_grid must be >= 3, got {n_grid}.")
    if refine_steps < 0:
        raise ValueError(f"refine_steps must be >= 0, got {refine_steps}.")
    if morozov_tau <= 0.0:
        raise ValueError(f"morozov_tau must be > 0, got {morozov_tau}.")
    if operator_noise_norm is not None and float(operator_noise_norm) < 0.0:
        raise ValueError(f"operator_noise_norm must be >= 0, got {operator_noise_norm}.")
    if rhs_noise_norm is not None and float(rhs_noise_norm) < 0.0:
        raise ValueError(f"rhs_noise_norm must be >= 0, got {rhs_noise_norm}.")
    if alpha_floor is not None and float(alpha_floor) < 0.0:
        raise ValueError(f"alpha_floor must be >= 0, got {alpha_floor}.")
    if solver not in ("cg", "direct"):
        raise ValueError(f"Unsupported solver {solver!r}; expected 'cg' or 'direct'.")
    is_dense = isinstance(K_tilde, np.ndarray)
    if solver == "direct" and not is_dense:
        raise ValueError("solver='direct' requires a dense K_tilde ndarray.")

    op_floor = (
        float(morozov_tau) * float(operator_noise_norm)
        if operator_noise_norm is not None and float(operator_noise_norm) > 0.0
        else 0.0
    )
    explicit_floor = float(alpha_floor) if alpha_floor is not None else 0.0
    effective_floor = max(op_floor, explicit_floor)
    search_min = max(alpha_min, effective_floor) if effective_floor > 0.0 else alpha_min
    search_max = max(alpha_max, search_min * 10.0) if search_min >= alpha_max else alpha_max

    t0 = time.perf_counter()
    b_arr = np.asarray(b, dtype=np.float64).reshape(-1)
    n_full = int(b_arr.size)
    idx = np.asarray(active_indices, dtype=np.int64).reshape(-1)
    n_act = int(idx.size)

    def _reshape_full(vec: np.ndarray) -> np.ndarray:
        if n_ts is not None and n_xs is not None:
            return vec.reshape(n_ts, n_xs)
        if isinstance(K_tilde, ConnectingLinearOperator):
            return vec.reshape(K_tilde.n_ts, K_tilde.n_xs)
        return vec

    if n_act == 0:
        alpha_mid = math.sqrt(alpha_min * alpha_max)
        empty_res = ControlSolveResult(
            f_active=np.empty(0, dtype=np.float64),
            f_full=_reshape_full(np.zeros(n_full, dtype=np.float64)),
            active_indices=idx,
            volume_estimate=0.0,
            alpha=alpha_mid,
            converged=True,
            n_iters=0,
            rel_residual=0.0,
            solve_time=0.0,
        )
        return AlphaSelectionResult(
            method=method,
            alpha=alpha_mid,
            control_result=empty_res,
            alphas=np.array([alpha_mid], dtype=np.float64),
            solution_norms=np.array([0.0], dtype=np.float64),
            residual_norms=np.array([0.0], dtype=np.float64),
            volume_estimates=np.array([0.0], dtype=np.float64),
            curvatures=np.array([0.0], dtype=np.float64),
            quasi_opt_scores=np.array([0.0], dtype=np.float64),
            b_gram_inv_norm=0.0,
            noise_level=None,
            morozov_target=None,
            selection_time=time.perf_counter() - t0,
        )

    G_csc = G.tocsc()
    G_tau = G_csc[idx, :][:, idx].tocsc()
    b_tau = b_arr[idx]
    b_norm = float(np.linalg.norm(b_tau))

    G_tau_lu = spla.splu(G_tau)
    b_ginv_sq = float(np.dot(b_tau, G_tau_lu.solve(b_tau)))
    b_gram_inv_norm = math.sqrt(max(0.0, b_ginv_sq))

    morozov_delta_abs: float | None = None
    morozov_target: float | None = None
    if method == "morozov":
        if (noise_level is None) == (noise_level_rel is None):
            raise ValueError(
                "method='morozov' requires exactly one of noise_level (absolute) or "
                "noise_level_rel (relative to ||b_tau||_{G_tau^{-1}})."
            )
        if morozov_tau <= 0.0:
            raise ValueError(f"morozov_tau must be > 0, got {morozov_tau}.")
        if noise_level is not None:
            if noise_level <= 0.0:
                raise ValueError(f"noise_level must be > 0, got {noise_level}.")
            morozov_delta_abs = float(noise_level)
        else:
            assert noise_level_rel is not None
            if noise_level_rel <= 0.0:
                raise ValueError(f"noise_level_rel must be > 0, got {noise_level_rel}.")
            morozov_delta_abs = float(noise_level_rel) * b_gram_inv_norm
        morozov_target = float(morozov_tau) * morozov_delta_abs

    # Shared workspace / operators for fast repeated alpha evaluations
    if is_dense:
        K_tau_dense = np.ascontiguousarray(K_tilde[np.ix_(idx, idx)], dtype=np.float64)
        K_tau_op: Any = None
    else:
        K_tau_dense = None
        K_tau_op = K_tilde.restricted(idx)

    if solver == "direct":
        assert K_tau_dense is not None
        G_coo = G_tau.tocoo()
        g_rows = G_coo.row
        g_cols = G_coo.col
        g_data = G_coo.data
        A_buf = np.empty_like(K_tau_dense)
    else:
        g_rows = g_cols = g_data = A_buf = None
        g_diag = G_tau.diagonal()
        k_diag = np.diag(K_tau_dense) if K_tau_dense is not None else None

    if solver == "cg" and preconditioner not in ("gram_lu", "jacobi", "none"):
        raise ValueError(
            f"Unsupported preconditioner {preconditioner!r}; expected 'gram_lu', 'jacobi', or 'none'."
        )

    need_derivative = solver == "direct" or method in ("l_curve", "quasi_optimality")

    # Cache probe results by alpha value
    probes: dict[float, dict[str, Any]] = {}

    def _eval_alpha(alpha_val: float) -> dict[str, Any]:
        key = float(alpha_val)
        if key in probes:
            return probes[key]

        t_solve = time.perf_counter()
        if solver == "direct":
            assert K_tau_dense is not None and A_buf is not None
            np.copyto(A_buf, K_tau_dense)
            A_buf[g_rows, g_cols] += key * g_data
            try:
                cho = scipy.linalg.cho_factor(A_buf, lower=True, overwrite_a=True, check_finite=False)
            except scipy.linalg.LinAlgError:
                rec = {
                    "alpha": key,
                    "valid": False,
                    "eta": math.nan,
                    "rho": math.nan,
                    "m_hat": math.nan,
                    "kappa": math.nan,
                    "q_rel": math.nan,
                    "gp": math.nan,
                    "ctrl_res": None,
                }
                probes[key] = rec
                return rec
            f_act = scipy.linalg.cho_solve(cho, b_tau, check_finite=False)
            Gf = G_tau @ f_act
            res = (K_tau_dense @ f_act) + key * Gf - b_tau
            rel_res = float(np.linalg.norm(res)) / b_norm if b_norm > 0.0 else 0.0
            n_iters = 1
            converged = True
            d1_vec = scipy.linalg.cho_solve(cho, -key * Gf, check_finite=False) if need_derivative else None
        else:
            if K_tau_dense is not None:

                def _matvec(v: np.ndarray) -> np.ndarray:
                    return K_tau_dense @ v + key * (G_tau @ v)

            else:

                def _matvec(v: np.ndarray) -> np.ndarray:
                    return K_tau_op.matvec(v) + key * (G_tau @ v)

            A_op = spla.LinearOperator((n_act, n_act), matvec=_matvec, rmatvec=_matvec, dtype=np.float64)

            M_op: spla.LinearOperator | None
            if preconditioner == "gram_lu":
                inv_alpha = 1.0 / key
                M_op = spla.LinearOperator(
                    (n_act, n_act),
                    matvec=lambda v, ia=inv_alpha: ia * G_tau_lu.solve(v),
                    rmatvec=lambda v, ia=inv_alpha: ia * G_tau_lu.solve(v),
                    dtype=np.float64,
                )
            elif preconditioner == "jacobi":
                diag = key * g_diag
                if k_diag is not None:
                    diag = diag + k_diag
                inv_diag = 1.0 / np.maximum(diag, 1e-15)
                M_op = spla.LinearOperator(
                    (n_act, n_act),
                    matvec=lambda v, idg=inv_diag: idg * v,
                    rmatvec=lambda v, idg=inv_diag: idg * v,
                    dtype=np.float64,
                )
            else:
                M_op = None

            iter_count = 0

            def _cb(_xk: np.ndarray) -> None:
                nonlocal iter_count
                iter_count += 1

            f_act, info = spla.cg(
                A_op, b_tau, rtol=rtol, atol=atol, maxiter=maxiter, M=M_op, callback=_cb
            )
            res = A_op.matvec(f_act) - b_tau
            rel_res = float(np.linalg.norm(res)) / b_norm if b_norm > 0.0 else 0.0
            n_iters = iter_count
            converged = info == 0
            Gf = G_tau @ f_act
            if not (converged and np.all(np.isfinite(f_act))):
                rec = {
                    "alpha": key,
                    "valid": False,
                    "eta": math.nan,
                    "rho": math.nan,
                    "m_hat": math.nan,
                    "kappa": math.nan,
                    "q_rel": math.nan,
                    "gp": math.nan,
                    "ctrl_res": None,
                }
                probes[key] = rec
                return rec
            if need_derivative:
                d1_vec, info_d = spla.cg(
                    A_op, -key * Gf, rtol=rtol, atol=atol, maxiter=maxiter, M=M_op
                )
                if info_d != 0 or not np.all(np.isfinite(d1_vec)):
                    d1_vec = None
            else:
                d1_vec = None

        solve_dt = time.perf_counter() - t_solve
        s0 = float(np.dot(f_act, Gf))
        if not (math.isfinite(s0) and s0 > 0.0):
            rec = {
                "alpha": key,
                "valid": False,
                "eta": math.nan,
                "rho": math.nan,
                "m_hat": math.nan,
                "kappa": math.nan,
                "q_rel": math.nan,
                "gp": math.nan,
                "ctrl_res": None,
            }
            probes[key] = rec
            return rec

        eta = math.sqrt(s0)
        rho = key * eta
        m_hat = float(np.dot(f_act, b_tau))

        if d1_vec is not None:
            Gd1 = G_tau @ d1_vec
            fGd1 = float(np.dot(f_act, Gd1))
            d1Gd1 = max(0.0, float(np.dot(d1_vec, Gd1)))
            gp = fGd1 / s0
            gpp = gp + 3.0 * (d1Gd1 / s0) - 2.0 * gp * gp
            denom = ((1.0 + gp) ** 2 + gp * gp) ** 1.5
            kappa = gpp / denom if denom > 0.0 else math.nan
            q_rel = math.sqrt(d1Gd1 / s0)
        else:
            gp = math.nan
            kappa = math.nan
            q_rel = math.nan

        f_full_flat = np.zeros(n_full, dtype=np.float64)
        f_full_flat[idx] = f_act
        ctrl_res = ControlSolveResult(
            f_active=f_act,
            f_full=_reshape_full(f_full_flat),
            active_indices=idx,
            volume_estimate=m_hat,
            alpha=key,
            converged=converged,
            n_iters=n_iters,
            rel_residual=rel_res,
            solve_time=solve_dt,
        )
        rec = {
            "alpha": key,
            "valid": True,
            "eta": eta,
            "rho": rho,
            "m_hat": m_hat,
            "kappa": kappa,
            "q_rel": q_rel,
            "gp": gp,
            "ctrl_res": ctrl_res,
        }
        probes[key] = rec
        return rec

    selected_rec: dict[str, Any]

    if method in ("operator_floor", "generalized_discrepancy"):
        if operator_noise_norm is None:
            raise ValueError(
                f"method={method!r} requires operator_noise_norm (>= 0.0)."
            )

    if method == "l_curve" or method == "quasi_optimality":
        grid_alphas = np.geomspace(search_min, search_max, n_grid)
        grid_recs = [_eval_alpha(float(a)) for a in grid_alphas]
        score_key = "kappa" if method == "l_curve" else "q_rel"
        maximize = method == "l_curve"

        valid_recs = [r for r in grid_recs if r["valid"] and math.isfinite(r[score_key])]
        if not valid_recs:
            raise RuntimeError(
                f"No valid SPD solutions found in [{search_min:.3e}, {search_max:.3e}] for method={method!r}."
            )

        best_idx = int(
            np.argmax([r[score_key] for r in valid_recs])
            if maximize
            else np.argmin([r[score_key] for r in valid_recs])
        )
        selected_rec = valid_recs[best_idx]

        # Golden-section refinement in log(alpha) around an interior grid extremum
        if refine_steps > 0 and 0 < best_idx < len(valid_recs) - 1:
            t_lo = math.log(valid_recs[best_idx - 1]["alpha"])
            t_hi = math.log(valid_recs[best_idx + 1]["alpha"])
            inv_phi = 0.5 * (math.sqrt(5.0) - 1.0)  # ~0.618034
            inv_phi2 = 1.0 - inv_phi  # ~0.381966

            t_c = t_lo + inv_phi2 * (t_hi - t_lo)
            t_d = t_lo + inv_phi * (t_hi - t_lo)
            rc = _eval_alpha(math.exp(t_c))
            rd = _eval_alpha(math.exp(t_d))

            def _better(r1: dict[str, Any], r2: dict[str, Any]) -> bool:
                v1 = r1[score_key] if r1["valid"] else (-math.inf if maximize else math.inf)
                v2 = r2[score_key] if r2["valid"] else (-math.inf if maximize else math.inf)
                return v1 > v2 if maximize else v1 < v2

            for _ in range(refine_steps):
                if _better(rc, rd):
                    t_hi = t_d
                    t_d, rd = t_c, rc
                    t_c = t_lo + inv_phi2 * (t_hi - t_lo)
                    rc = _eval_alpha(math.exp(t_c))
                else:
                    t_lo = t_c
                    t_c, rc = t_d, rd
                    t_d = t_lo + inv_phi * (t_hi - t_lo)
                    rd = _eval_alpha(math.exp(t_d))

            all_valid = [
                r for r in probes.values()
                if r["valid"] and math.isfinite(r[score_key]) and r["alpha"] >= search_min * (1.0 - 1e-12)
            ]
            selected_rec = (
                max(all_valid, key=lambda r: r[score_key])
                if maximize
                else min(all_valid, key=lambda r: r[score_key])
            )
    elif method == "operator_floor" or (
        method == "generalized_discrepancy"
        and (rhs_noise_norm is None or float(rhs_noise_norm) == 0.0)
    ):
        # Pure operator noise in normal-equation space:
        # ||K_tau^delta f_alpha - b_tau||_{G^{-1}} = alpha * ||f_alpha||_G = tau * delta_op * ||f_alpha||_G
        # cancels ||f_alpha||_G identically -> closed-form alpha = max(effective_floor, alpha_min).
        alpha_target = min(search_max, search_min)
        rec = _eval_alpha(alpha_target)
        if not rec["valid"]:
            # Escalate above alpha_target until SPD
            rec_hi = _eval_alpha(search_max)
            if not rec_hi["valid"]:
                raise RuntimeError(
                    f"Upper bound {search_max:.3e} failed SPD/convergence check for method={method!r}."
                )
            lo_bad = math.log(alpha_target)
            hi_good = math.log(search_max)
            best_good = rec_hi
            for _ in range(16):
                mid = 0.5 * (lo_bad + hi_good)
                rm = _eval_alpha(math.exp(mid))
                if rm["valid"]:
                    hi_good = mid
                    best_good = rm
                else:
                    lo_bad = mid
            rec = best_good
        selected_rec = rec
    elif method == "generalized_discrepancy":
        # Non-degenerate shifted discrepancy with RHS/quadrature error delta_b > 0:
        # Solve h(alpha) = (alpha - alpha_0) * eta(alpha) = tau * delta_b for alpha > alpha_0.
        assert rhs_noise_norm is not None and float(rhs_noise_norm) > 0.0
        alpha_0 = effective_floor
        rhs_target = float(morozov_tau) * float(rhs_noise_norm)
        morozov_delta_abs = float(rhs_noise_norm)
        morozov_target = rhs_target

        hi_bound = max(search_max, alpha_0 * 10.0) if alpha_0 >= search_max else search_max
        rec_hi = _eval_alpha(hi_bound)
        if not rec_hi["valid"]:
            raise RuntimeError(
                f"Upper bound {hi_bound:.3e} failed SPD/convergence check for generalized_discrepancy."
            )

        def _h_val(r: dict[str, Any]) -> float:
            return (float(r["alpha"]) - alpha_0) * float(r["eta"])

        lo_shift = max(1e-12 * max(1.0, alpha_0), 1e-6 * (hi_bound - alpha_0))
        lo_alpha = max(alpha_min, alpha_0 + lo_shift)
        rec_lo = _eval_alpha(lo_alpha)
        if not rec_lo["valid"]:
            u_bad = math.log(lo_alpha - alpha_0)
            u_good = math.log(hi_bound - alpha_0)
            best_good = rec_hi
            for _ in range(12):
                u_mid = 0.5 * (u_bad + u_good)
                rm = _eval_alpha(alpha_0 + math.exp(u_mid))
                if rm["valid"]:
                    u_good = u_mid
                    best_good = rm
                else:
                    u_bad = u_mid
            rec_lo = best_good

        if _h_val(rec_lo) >= rhs_target:
            selected_rec = rec_lo
        elif _h_val(rec_hi) <= rhs_target:
            selected_rec = rec_hi
        else:
            u_lo = math.log(max(rec_lo["alpha"] - alpha_0, 1e-300))
            u_hi = math.log(max(rec_hi["alpha"] - alpha_0, 1e-300))
            log_target = math.log(rhs_target)
            selected_rec = rec_hi
            for _ in range(36):
                u_mid = 0.5 * (u_lo + u_hi)
                rc = _eval_alpha(alpha_0 + math.exp(u_mid))
                if not rc["valid"]:
                    u_lo = u_mid
                    continue
                selected_rec = rc
                hv = _h_val(rc)
                if hv <= 0.0:
                    u_lo = u_mid
                    continue
                err = math.log(hv) - log_target
                if abs(err) <= 5e-4 or abs(u_hi - u_lo) <= 1e-4:
                    break
                if err < 0.0:
                    u_lo = u_mid
                else:
                    u_hi = u_mid
    else:
        # Morozov's discrepancy principle: solve log(rho(alpha)) = log(morozov_target)
        assert morozov_target is not None
        log_target = math.log(morozov_target)

        rec_hi = _eval_alpha(alpha_max)
        if not rec_hi["valid"]:
            raise RuntimeError(
                f"Upper bound alpha_max={alpha_max:.3e} failed SPD/convergence check for Morozov."
            )

        rec_lo = _eval_alpha(alpha_min)
        if not rec_lo["valid"]:
            # Find lowest valid SPD bound in [alpha_min, alpha_max] via log-space binary search
            lo_bad = math.log(alpha_min)
            hi_good = math.log(alpha_max)
            best_good = rec_hi
            for _ in range(10):
                mid = 0.5 * (lo_bad + hi_good)
                rm = _eval_alpha(math.exp(mid))
                if rm["valid"]:
                    hi_good = mid
                    best_good = rm
                else:
                    lo_bad = mid
            rec_lo = best_good

        if rec_lo["rho"] >= morozov_target:
            selected_rec = rec_lo
        elif rec_hi["rho"] <= morozov_target:
            selected_rec = rec_hi
        else:
            t_lo = math.log(rec_lo["alpha"])
            t_hi = math.log(rec_hi["alpha"])
            f_lo = math.log(rec_lo["rho"]) - log_target
            f_hi = math.log(rec_hi["rho"]) - log_target
            # Start with bracket midpoint in log-space (robust across strongly convex curves)
            t_cur = 0.5 * (t_lo + t_hi)
            selected_rec = rec_hi
            last_side = 0
            stagnant_count = 0
            for _ in range(32):
                rc = _eval_alpha(math.exp(t_cur))
                if not rc["valid"]:
                    t_lo = t_cur
                    t_cur = 0.5 * (t_lo + t_hi)
                    continue
                selected_rec = rc
                f_cur = math.log(rc["rho"]) - log_target
                if abs(f_cur) <= 5e-4 or abs(t_hi - t_lo) <= 1e-4:
                    break
                if f_cur < 0.0:
                    t_lo, f_lo = t_cur, f_cur
                    side = -1
                else:
                    t_hi, f_hi = t_cur, f_cur
                    side = 1

                if side == last_side:
                    stagnant_count += 1
                else:
                    stagnant_count = 0
                last_side = side

                # Safeguarded Newton step (exact slope 1 + g'(t)), falling back to secant/bisection
                slope = 1.0 + rc["gp"] if math.isfinite(rc["gp"]) else math.nan
                if stagnant_count >= 2:
                    t_next = 0.5 * (t_lo + t_hi)
                    stagnant_count = 0
                elif math.isfinite(slope) and slope > 1e-4:
                    t_next = t_cur - f_cur / slope
                elif f_hi > f_lo:
                    t_next = t_lo + (-f_lo / (f_hi - f_lo)) * (t_hi - t_lo)
                else:
                    t_next = 0.5 * (t_lo + t_hi)

                margin = 0.1 * (t_hi - t_lo)
                if not (t_lo + margin < t_next < t_hi - margin):
                    t_next = 0.5 * (t_lo + t_hi)
                t_cur = t_next

        if effective_floor > 0.0 and float(selected_rec["alpha"]) < effective_floor:
            warnings.warn(
                f"RHS-only Morozov selected alpha={float(selected_rec['alpha']):.3e} below "
                f"generalized noise/SPD floor {effective_floor:.3e}.",
                RuntimeWarning,
                stacklevel=2,
            )

    ordered = sorted(probes.values(), key=lambda r: r["alpha"])
    return AlphaSelectionResult(
        method=method,
        alpha=float(selected_rec["alpha"]),
        control_result=selected_rec["ctrl_res"],
        alphas=np.array([r["alpha"] for r in ordered], dtype=np.float64),
        solution_norms=np.array([r["eta"] for r in ordered], dtype=np.float64),
        residual_norms=np.array([r["rho"] for r in ordered], dtype=np.float64),
        volume_estimates=np.array([r["m_hat"] for r in ordered], dtype=np.float64),
        curvatures=np.array([r["kappa"] for r in ordered], dtype=np.float64),
        quasi_opt_scores=np.array([r["q_rel"] for r in ordered], dtype=np.float64),
        b_gram_inv_norm=b_gram_inv_norm,
        noise_level=morozov_delta_abs,
        morozov_target=morozov_target,
        operator_noise_norm=float(operator_noise_norm) if operator_noise_norm is not None else None,
        rhs_noise_norm=float(rhs_noise_norm) if rhs_noise_norm is not None else None,
        alpha_floor=effective_floor if effective_floor > 0.0 else None,
        selection_time=time.perf_counter() - t0,
    )
