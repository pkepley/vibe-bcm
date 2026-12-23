"""Interior H_0^1(0, T) temporal B-spline subspace and space-time Gram matrix for wave focusing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from bcm.temporal import CubicBSplineBasis, RecordingGrid


@dataclass(frozen=True)
class FocusingTemporalSpace:
    """Interior ``H_0^1(0, T)`` temporal B-spline subspace of ``CubicBSplineBasis``.

    For ``vibe-bcm``'s shifted ``CubicBSplineBasis``, every basis spline has compact
    support ``[i * dt_s, (i + 4) * dt_s] subset [0, T]`` and already vanishes to ``C^2``
    order at ``t = 0`` and ``t = T`` (``is_full_space == True``). Keeping ``interior_t_indices``
    explicitly preserves safety for any future temporal basis with nonzero endpoint splines.
    """

    interior_t_indices: np.ndarray
    is_full_space: bool
    G_t_y: sp.csc_matrix
    S_t_y: sp.csc_matrix
    int_psi_y: np.ndarray
    psi_on_tr: np.ndarray
    dpsi_y_on_tr: np.ndarray
    psi_y_folded_on_2T: np.ndarray

    @property
    def n_ts(self) -> int:
        """Number of basis functions in the full temporal space."""
        return int(self.psi_on_tr.shape[0])

    @property
    def n_t_y(self) -> int:
        """Number of interior ``H_0^1(0, T)`` temporal basis functions."""
        return int(self.interior_t_indices.size)

    def interior_flat_indices(self, n_xs: int) -> np.ndarray:
        """Return sorted flat indices into row-major ``(i, j)`` space-time vectors of length ``n_ts * n_xs``."""
        nx = int(n_xs)
        if self.is_full_space:
            return np.arange(self.n_ts * nx, dtype=np.int64)
        idx_2d = self.interior_t_indices[:, None] * nx + np.arange(nx, dtype=np.int64)[None, :]
        return idx_2d.reshape(-1)


def build_focusing_temporal_space(
    basis: CubicBSplineBasis,
    grid: RecordingGrid,
    boundary_tol: float = 1e-12,
) -> FocusingTemporalSpace:
    """Build the ``H_0^1(0, T)`` temporal space and pre-evaluated recording-grid tables.

    Parameters
    ----------
    basis:
        Uniformly shifted cubic B-spline control basis on ``[0, T]``.
    grid:
        Uniform Dirichlet trace recording grid on ``[0, 2T]``.
    boundary_tol:
        Tolerance on ``|psi_i(0)|`` and ``|psi_i(T)|`` for selecting interior ``H_0^1`` splines.
    """
    if abs(grid.T - basis.T) > 1e-12 * max(1.0, basis.T):
        raise ValueError(f"grid.T={grid.T} does not match basis.T={basis.T}.")
    if grid.shifts.size != basis.n_ts:
        raise ValueError(
            f"grid.shifts length {grid.shifts.size} does not match basis.n_ts={basis.n_ts}."
        )

    tol = float(boundary_tol)
    bdy_vals = basis.eval_matrix(np.array([0.0, basis.T], dtype=np.float64))
    interior_mask = (np.abs(bdy_vals[:, 0]) <= tol) & (np.abs(bdy_vals[:, 1]) <= tol)
    interior_t_indices = np.flatnonzero(interior_mask).astype(np.int64)
    if interior_t_indices.size == 0:
        raise ValueError(
            f"No temporal basis functions satisfy |psi_i(0)| <= {tol} and |psi_i(T)| <= {tol}."
        )
    is_full_space = bool(interior_t_indices.size == basis.n_ts)

    G_t_full = basis.gram_matrix()
    S_t_full = basis.stiffness_matrix()
    int_psi_full = basis.integral_vector()

    if is_full_space:
        G_t_y = G_t_full
        S_t_y = S_t_full
        int_psi_y = int_psi_full
    else:
        G_t_y = G_t_full[interior_t_indices, :][:, interior_t_indices].tocsc()
        S_t_y = S_t_full[interior_t_indices, :][:, interior_t_indices].tocsc()
        int_psi_y = np.ascontiguousarray(int_psi_full[interior_t_indices], dtype=np.float64)

    psi_on_tr = np.ascontiguousarray(basis.eval_matrix(grid.times_T), dtype=np.float64)
    dpsi_full = basis.eval_derivative_matrix(grid.times_T)
    dpsi_y_on_tr = np.ascontiguousarray(
        dpsi_full if is_full_space else dpsi_full[interior_t_indices],
        dtype=np.float64,
    )

    s_folded = np.minimum(grid.times, 2.0 * basis.T - grid.times)
    psi_folded_full = basis.eval_matrix(s_folded)
    psi_y_folded_on_2T = np.ascontiguousarray(
        psi_folded_full if is_full_space else psi_folded_full[interior_t_indices],
        dtype=np.float64,
    )

    return FocusingTemporalSpace(
        interior_t_indices=interior_t_indices,
        is_full_space=is_full_space,
        G_t_y=G_t_y,
        S_t_y=S_t_y,
        int_psi_y=int_psi_y,
        psi_on_tr=psi_on_tr,
        dpsi_y_on_tr=dpsi_y_on_tr,
        psi_y_folded_on_2T=psi_y_folded_on_2T,
    )


def assemble_focusing_gram(
    tspace: FocusingTemporalSpace,
    G_x: sp.spmatrix | np.ndarray,
) -> sp.csc_matrix:
    """Return sparse SPD ``H_0^1((0, T); L^2(Gamma))`` Gram matrix ``G_Y = (G_t_y + S_t_y) kron G_x``."""
    G_x_csc = (
        G_x.tocsc().astype(np.float64)
        if sp.issparse(G_x)
        else sp.csc_matrix(np.asarray(G_x, dtype=np.float64))
    )
    G_t_h1 = (tspace.G_t_y + tspace.S_t_y).tocsc()
    G_Y = sp.kron(G_t_h1, G_x_csc, format="csc").astype(np.float64)
    return (0.5 * (G_Y + G_Y.T)).tocsc()
