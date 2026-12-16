"""Mandatory Boundary Control validation diagnostics (Section 7 of specification)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg
import scipy.sparse.linalg as spla

from bcm.connecting import ConnectingLinearOperator
from bcm.forward import WaveSolverForwardAdapter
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
