"""Mandatory Boundary Control validation diagnostics (Section 7 of specification)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from bcm.connecting import ConnectingLinearOperator
from bcm.forward import WaveSolverForwardAdapter
from bcm.noise import _g_lanczos_extremal_eigs
from bcm.spatial import BoundaryControlSpace
from bcm.temporal import CubicBSplineBasis, RecordingGrid


@dataclass(frozen=True)
class ReciprocityReport:
    """Result of the discrete reciprocity check on ``D[:, :, n]``."""

    max_rel_error: float
    per_step_rel_error: np.ndarray
    max_step_index: int
    n_nonzero_steps: int


@dataclass(frozen=True)
class BlagoveshchenskiiReport:
    """Result of the direct Blagoveshchenskii identity check."""

    max_rel_error: float
    trial_rel_errors: np.ndarray
    direct_inner_products: np.ndarray
    bc_inner_products: np.ndarray


@dataclass(frozen=True)
class SpectrumReport:
    """Result of the connecting matrix symmetry and PSD spectrum check."""

    asymmetry_rel: float
    lambda_min: float
    lambda_max: float
    smallest_eigenvalues: np.ndarray
    largest_eigenvalues: np.ndarray


@dataclass(frozen=True)
class GeneralizedSpectrumReport:
    """Result of the generalized pencil ``(K_tilde_tau, G_tau)`` spectrum check.

    Eigenvalues satisfy ``K_tilde_tau v = lambda G_tau v`` and share the exact physical units
    of the Tikhonov regularization parameter ``alpha`` in ``(K_tilde_tau + alpha G_tau) f = b_tau``.
    """

    lambda_min: float
    lambda_max: float
    spd_alpha_floor: float
    smallest_eigenvalues: np.ndarray
    largest_eigenvalues: np.ndarray
    n_active: int
    exact_dense: bool


def check_discrete_reciprocity(D: np.ndarray, norm_floor: float = 1e-15) -> ReciprocityReport:
    """Verify discrete reciprocity ``||D[:, :, n] - D[:, :, n]^T||_F / ||D[:, :, n]||_F`` across time."""
    D_arr = np.asarray(D, dtype=np.float64)
    if D_arr.ndim != 3 or D_arr.shape[0] != D_arr.shape[1]:
        raise ValueError(f"Expected D of shape (N_xs, N_xs, N_tr), got {D_arr.shape}.")

    n_tr = D_arr.shape[2]
    norms = np.linalg.norm(D_arr, axis=(0, 1))
    diff_norms = np.linalg.norm(D_arr - np.swapaxes(D_arr, 0, 1), axis=(0, 1))

    rel = np.zeros(n_tr, dtype=np.float64)
    active = norms > float(norm_floor) * max(1.0, float(np.max(norms)))
    rel[active] = diff_norms[active] / norms[active]

    if np.any(active):
        max_idx = int(np.argmax(rel))
        max_err = float(rel[max_idx])
    else:
        max_idx = 0
        max_err = 0.0

    return ReciprocityReport(
        max_rel_error=max_err,
        per_step_rel_error=rel,
        max_step_index=max_idx,
        n_nonzero_steps=int(np.sum(active)),
    )


def check_blagoveshchenskii_identity(
    adapter: WaveSolverForwardAdapter,
    control_space: BoundaryControlSpace,
    basis: CubicBSplineBasis,
    K_tilde: np.ndarray | ConnectingLinearOperator,
    *,
    grid: RecordingGrid | None = None,
    n_trials: int = 3,
    seed: int = 0,
) -> BlagoveshchenskiiReport:
    """Check ``|u^f(T)^T M_Omega u^h(T) - f^T K_tilde h| / |u^f(T)^T M_Omega u^h(T)|`` on random controls."""
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")

    rng = np.random.default_rng(seed)
    n_total = basis.n_ts * control_space.n_xs
    C_csr = control_space.C.tocsr()

    direct_vals = np.empty(n_trials, dtype=np.float64)
    bc_vals = np.empty(n_trials, dtype=np.float64)
    rel_errs = np.empty(n_trials, dtype=np.float64)

    for trial in range(n_trials):
        f_vec = rng.standard_normal(n_total).astype(np.float64)
        h_vec = rng.standard_normal(n_total).astype(np.float64)

        u_f = adapter.run_control_to_T(f_vec, basis, C_csr, grid=grid)
        u_h = adapter.run_control_to_T(h_vec, basis, C_csr, grid=grid)

        direct_ip = adapter.mass_inner_product(u_f, u_h)
        Kh = K_tilde @ h_vec if isinstance(K_tilde, np.ndarray) else K_tilde.matvec(h_vec)
        bc_ip = float(np.dot(f_vec, Kh))

        direct_vals[trial] = direct_ip
        bc_vals[trial] = bc_ip
        denom = abs(direct_ip)
        rel_errs[trial] = abs(direct_ip - bc_ip) / denom if denom > 0.0 else abs(direct_ip - bc_ip)

    return BlagoveshchenskiiReport(
        max_rel_error=float(np.max(rel_errs)),
        trial_rel_errors=rel_errs,
        direct_inner_products=direct_vals,
        bc_inner_products=bc_vals,
    )


def check_connecting_matrix_spectrum(
    M_mat: np.ndarray,
    K_tilde: np.ndarray,
    k_eigs: int = 6,
    dense_eig_threshold: int = 3000,
) -> SpectrumReport:
    """Compute asymmetry ``||M - M^T||_F / ||M||_F`` and extreme eigenvalues of ``K_tilde``."""
    M_arr = np.asarray(M_mat, dtype=np.float64)
    K_arr = np.asarray(K_tilde, dtype=np.float64)
    n = K_arr.shape[0]

    norm_M = float(np.linalg.norm(M_arr, ord="fro"))
    asymmetry_rel = (
        float(np.linalg.norm(M_arr - M_arr.T, ord="fro")) / norm_M if norm_M > 0.0 else 0.0
    )

    k = min(int(k_eigs), max(1, n - 1))
    if n <= dense_eig_threshold:
        eigs = scipy.linalg.eigvalsh(K_arr)
        smallest = eigs[:k].copy()
        largest = eigs[-k:][::-1].copy()
    else:
        smallest = np.sort(spla.eigsh(K_arr, k=k, which="SA", return_eigenvectors=False))
        largest = np.sort(spla.eigsh(K_arr, k=k, which="LA", return_eigenvectors=False))[::-1]

    return SpectrumReport(
        asymmetry_rel=asymmetry_rel,
        lambda_min=float(smallest[0]),
        lambda_max=float(largest[0]),
        smallest_eigenvalues=smallest,
        largest_eigenvalues=largest,
    )


def check_generalized_spectrum(
    K_tilde: np.ndarray | ConnectingLinearOperator,
    G: sp.spmatrix,
    active_indices: np.ndarray | None = None,
    *,
    k_eigs: int = 6,
    dense_eig_threshold: int = 1200,
    n_lanczos: int = 50,
    seed: int = 0,
) -> GeneralizedSpectrumReport:
    """Compute extremal generalized eigenvalues of ``K_tilde_tau v = lambda G_tau v``.

    Uses exact dense ``scipy.linalg.eigh(K_tau, G_tau)`` when ``K_tilde`` is dense and
    ``n_act <= dense_eig_threshold``, and ``G_tau``-orthogonalized symmetric Lanczos otherwise.
    ``spd_alpha_floor = max(0.0, -lambda_min)`` is the exact minimum ``alpha`` needed for
    ``K_tilde_tau + alpha G_tau`` to be positive semi-definite.
    """
    G_csc = G.tocsc()
    n_full = int(G_csc.shape[0])
    if active_indices is None:
        idx = np.arange(n_full, dtype=np.int64)
    else:
        idx = np.asarray(active_indices, dtype=np.int64).reshape(-1)
    n_act = int(idx.size)
    if n_act == 0:
        empty = np.empty(0, dtype=np.float64)
        return GeneralizedSpectrumReport(
            lambda_min=0.0,
            lambda_max=0.0,
            spd_alpha_floor=0.0,
            smallest_eigenvalues=empty,
            largest_eigenvalues=empty,
            n_active=0,
            exact_dense=True,
        )

    G_tau = G_csc[idx, :][:, idx].tocsc()
    k = min(int(k_eigs), n_act)
    is_dense = isinstance(K_tilde, np.ndarray)

    if is_dense and n_act <= dense_eig_threshold:
        K_tau = np.ascontiguousarray(K_tilde[np.ix_(idx, idx)], dtype=np.float64)
        K_tau = 0.5 * (K_tau + K_tau.T)
        eigs = scipy.linalg.eigh(K_tau, G_tau.toarray(), eigvals_only=True)
        smallest = eigs[:k].copy()
        largest = eigs[-k:][::-1].copy()
        exact_dense = True
    else:
        if is_dense:
            K_tau = np.ascontiguousarray(K_tilde[np.ix_(idx, idx)], dtype=np.float64)
            mv = lambda v: K_tau @ v
        else:
            is_full = n_act == n_full and np.array_equal(idx, np.arange(n_full, dtype=np.int64))
            op = K_tilde if is_full else K_tilde.restricted(idx)
            mv = op.matvec
        ritz, _, _ = _g_lanczos_extremal_eigs(
            mv, G_tau, n_act, n_iter=max(int(n_lanczos), 2 * k + 10), tol=1e-6, seed=seed
        )
        k_eff = min(k, ritz.size)
        smallest = ritz[:k_eff].copy()
        largest = ritz[-k_eff:][::-1].copy()
        exact_dense = False

    lmin = float(smallest[0])
    lmax = float(largest[0])
    return GeneralizedSpectrumReport(
        lambda_min=lmin,
        lambda_max=lmax,
        spd_alpha_floor=max(0.0, -lmin),
        smallest_eigenvalues=smallest,
        largest_eigenvalues=largest,
        n_active=n_act,
        exact_dense=exact_dense,
    )
