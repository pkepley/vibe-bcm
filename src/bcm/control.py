"""Support-masked regularized Boundary Control solver and Euclidean volume estimator."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import time
from typing import Any

import numpy as np
import scipy.linalg
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from bcm.connecting import ConnectingLinearOperator
from bcm.spatial import BoundaryControlSpace
from bcm.temporal import CubicBSplineBasis


def build_spacetime_gram(G_t: sp.spmatrix, G_x: sp.spmatrix) -> sp.csc_matrix:
    """Assemble the sparse space-time Gram matrix ``G = G_t kron G_x`` in ``(i, j)`` row-major order."""
    return sp.kron(G_t, G_x, format="csc").astype(np.float64)


def build_volume_rhs(basis: CubicBSplineBasis, b_x: np.ndarray) -> np.ndarray:
    """Assemble the exact volume control RHS ``b[i, j] = (int (T-t) psi_i dt) * (int phi_j dS_e)``."""
    b_t = basis.volume_rhs()
    return np.kron(b_t, np.asarray(b_x, dtype=np.float64)).astype(np.float64, copy=False)


def compute_support_mask(
    basis: CubicBSplineBasis,
    control_space: BoundaryControlSpace,
    tau: float | int | Callable[[np.ndarray], np.ndarray] | Any,
    tol: float = 1e-12,
) -> np.ndarray:
    """Return sorted flat active indices ``I_tau`` satisfying strict space-time support ``supp(phi) subset S_tau``.

    Includes ``(i, j)`` iff ``t_i >= T - min_{x in supp(phi_j)} tau(x) - tol * dt_s``.
    """
    tau_min = control_space.min_tau_on_supports(tau)  # (N_xs,)
    t_i = basis.knots.reshape(-1, 1)  # (N_ts, 1)
    threshold = (basis.T - tau_min.reshape(1, -1)) - float(tol) * basis.dt_s
    # Also require tau_min > 0 so zero-tau regions never activate boundary knots
    mask_2d = (t_i >= threshold) & (tau_min.reshape(1, -1) > 0.0)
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
) -> ControlSolveResult:
    """Solve the support-masked SPD regularized control system ``(K_tau + alpha G_tau) f = b_tau``.

    Supports both dense ``K_tilde`` arrays and matrix-free ``ConnectingLinearOperator`` objects.
    """
    if alpha <= 0.0:
        raise ValueError(f"Regularization parameter alpha must be > 0, got {alpha}")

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
        A_tau += float(alpha) * G_tau.toarray()
        cho = scipy.linalg.cho_factor(A_tau, lower=True, check_finite=False)
        f_act = scipy.linalg.cho_solve(cho, b_tau, check_finite=False)
        res = A_tau @ f_act - b_tau
        rel_res = float(np.linalg.norm(res)) / b_norm if b_norm > 0.0 else 0.0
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
        res = A_op.matvec(f_act) - b_tau
        rel_res = float(np.linalg.norm(res)) / b_norm if b_norm > 0.0 else 0.0
        n_iters = iter_count
        converged = info == 0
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
    basis: CubicBSplineBasis,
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
