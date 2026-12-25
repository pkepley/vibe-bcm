"""Precomputed Proposition 6 harmonic boundary functionals B(f, phi) = q_phi @ f."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import scipy.sparse.linalg as spla

from bcm.boundary_basis import (
    GeometricBoundaryBasis,
    GeometricSurfaceBasis,
    SpatialBasisProtocol,
)
from bcm.control import contract_receiver_functional
from bcm.forward import TraceDataset
from bcm.spatial import BoundaryControlSpace, GeometricAcquisitionSpace
from bcm.temporal import quadrature_weights, resolve_receiver_quadrature


@dataclass(frozen=True)
class HarmonicFunctionalVectors:
    """Precomputed dual vectors ``q_phi`` such that ``B(f, phi) = q_phi @ f`` (2D or 3D)."""

    q_one: np.ndarray  # shape (N_t * N_x,); +b_one (N-to-D) or -r_one (D-to-N)
    q_x1: np.ndarray  # shape (N_t * N_x,)
    q_x2: np.ndarray  # shape (N_t * N_x,)
    b_x1: np.ndarray  # source term: <f, b * x1> (N-to-D) or -<f, b * nu_1> (D-to-N)
    r_x1: np.ndarray  # receiver contraction r_{d_nu x1} (N-to-D) or r_{x1} (D-to-N)
    b_x2: np.ndarray
    r_x2: np.ndarray
    path_used: str = ""
    bc_type: str = "neumann"
    q_x3: np.ndarray | None = None
    b_x3: np.ndarray | None = None
    r_x3: np.ndarray | None = None

    @property
    def gdim(self) -> int:
        return 3 if self.q_x3 is not None else 2

    @property
    def q_coords(self) -> np.ndarray:
        """Stacked coordinate functional vectors of shape ``(gdim, N_t * N_x)``."""
        if self.q_x3 is not None:
            return np.vstack([self.q_x1, self.q_x2, self.q_x3])
        return np.vstack([self.q_x1, self.q_x2])


def _infer_harmonic_gdim(
    space: Any,
    dataset: TraceDataset,
    outward_normals_gamma: np.ndarray | Callable[[np.ndarray], np.ndarray] | None = None,
) -> int:
    if isinstance(space, GeometricSurfaceBasis):
        return 3
    if isinstance(space, GeometricAcquisitionSpace) and isinstance(space.geom_basis, GeometricSurfaceBasis):
        return 3
    if isinstance(dataset.control_basis, GeometricSurfaceBasis):
        return 3
    if dataset.S_normal is not None and np.asarray(dataset.S_normal).shape[0] == 3:
        return 3
    b_xc = getattr(space, "b_x_coords", None)
    if b_xc is not None and np.asarray(b_xc).shape[0] == 3:
        return 3
    if dataset.b_x_coords is not None and np.asarray(dataset.b_x_coords).shape[0] == 3:
        return 3
    if outward_normals_gamma is not None and not callable(outward_normals_gamma):
        arr = np.asarray(outward_normals_gamma)
        if arr.ndim == 2 and (arr.shape[1] == 3 or arr.shape[0] == 3 and arr.shape[1] == space.n_xs):
            return 3
    return 2


def _resolve_coordinate_rhs(
    space: SpatialBasisProtocol | BoundaryControlSpace | GeometricAcquisitionSpace | GeometricBoundaryBasis | GeometricSurfaceBasis,
    dataset: TraceDataset,
    gdim: int = 2,
) -> tuple[np.ndarray, ...]:
    """Return ``(b_x1, ..., b_{x_gdim})`` where ``b_xm[j] = int_Gamma x^m * phi_j(x) dS_e``."""
    n_xs = space.n_xs
    if hasattr(space, "coordinate_rhs"):
        tup = space.coordinate_rhs()  # type: ignore[union-attr]
        if len(tup) >= gdim:
            return tuple(np.asarray(tup[m], dtype=np.float64) for m in range(gdim))
    b_x_coords = getattr(space, "b_x_coords", None)
    if b_x_coords is not None:
        arr = np.asarray(b_x_coords, dtype=np.float64)
        if arr.shape[0] >= gdim:
            return tuple(arr[m].copy() for m in range(gdim))
    if dataset.b_x_coords is not None:
        arr = np.asarray(dataset.b_x_coords, dtype=np.float64)
        if arr.shape[0] >= gdim:
            return tuple(arr[m].copy() for m in range(gdim))
    # Fallback via G_x @ nodal_coords (exact for P1/Q1 flat boundaries)
    coords = np.asarray(space.dof_coords[:n_xs], dtype=np.float64)
    return tuple(np.asarray(space.G_x @ coords[:, m], dtype=np.float64) for m in range(gdim))


def _resolve_receiver_normals(
    space: Any,
    dataset: TraceDataset,
    rec_coords: np.ndarray,
    outward_normals_gamma: np.ndarray | Callable[[np.ndarray], np.ndarray] | None,
    gdim: int = 2,
) -> np.ndarray:
    """Resolve unit outward normals of shape ``(N_xr, gdim)`` at discrete receiver locations."""
    n_xr = int(rec_coords.shape[0])
    if outward_normals_gamma is not None:
        if callable(outward_normals_gamma):
            return np.asarray(outward_normals_gamma(rec_coords), dtype=np.float64).reshape(n_xr, gdim)
        arr = np.asarray(outward_normals_gamma, dtype=np.float64)
        if arr.shape == (n_xr, gdim):
            return arr.copy()
        raise ValueError(
            f"outward_normals_gamma has shape {arr.shape}, expected ({n_xr}, {gdim}) for discrete receivers "
            f"(or pass a callable pts -> (M, {gdim}))."
        )
    if isinstance(space, GeometricAcquisitionSpace):
        return np.asarray(space.receivers.outward_normals, dtype=np.float64).reshape(n_xr, gdim)
    gb = space if isinstance(space, (GeometricBoundaryBasis, GeometricSurfaceBasis)) else dataset.control_basis
    if isinstance(gb, GeometricSurfaceBasis):
        u_r, v_r, _ = gb.surface.project_points(rec_coords)
        return gb.surface.eval_outward_normals(u_r, v_r)[:, :gdim]
    if isinstance(gb, GeometricBoundaryBasis):
        u_r, _ = gb.curve.project_points(rec_coords)
        return gb.curve.eval_outward_normals(u_r)[:, :gdim]
    raise ValueError(
        "Cannot determine outward unit normals at discrete receivers; pass outward_normals_gamma."
    )


def _resolve_projected_normal_coeffs(
    space: Any,
    dataset: TraceDataset,
    outward_normals_gamma: np.ndarray | Callable[[np.ndarray], np.ndarray] | None,
    gdim: int = 2,
) -> tuple[np.ndarray, ...]:
    """Resolve L2-projected outward-normal coefficients ``(gamma_0, ..., gamma_{gdim-1})`` in ``V_Gamma``."""
    n_xs = space.n_xs
    G_x_csc = space.G_x.tocsc()

    if outward_normals_gamma is not None and not callable(outward_normals_gamma):
        arr = np.asarray(outward_normals_gamma, dtype=np.float64)
        if arr.shape != (n_xs, gdim):
            raise ValueError(
                f"Expected outward_normals_gamma of shape ({n_xs}, {gdim}), got {arr.shape}."
            )
        return tuple(arr[:, m].copy() for m in range(gdim))

    d_normal: np.ndarray | None = None
    if callable(outward_normals_gamma):
        if hasattr(space, "outward_normal_rhs"):
            d_normal = np.asarray(
                space.outward_normal_rhs(normals_fn=outward_normals_gamma), dtype=np.float64
            )
        else:
            nu_nodes = np.asarray(
                outward_normals_gamma(space.dof_coords[:n_xs]), dtype=np.float64
            ).reshape(n_xs, gdim)
            return tuple(nu_nodes[:, m].copy() for m in range(gdim))
    else:
        if getattr(space, "d_normal", None) is not None:
            d_normal = np.asarray(space.d_normal, dtype=np.float64)
        elif hasattr(space, "outward_normal_rhs"):
            d_normal = np.asarray(space.outward_normal_rhs(), dtype=np.float64)
        elif dataset.d_normal is not None:
            d_normal = np.asarray(dataset.d_normal, dtype=np.float64)

    if d_normal is None:
        raise ValueError(
            "Cannot determine outward unit normals on Gamma for Path 2; "
            "pass outward_normals_gamma or provide a space/dataset with outward normals."
        )
    if d_normal.shape != (gdim, n_xs):
        raise ValueError(f"Expected d_normal of shape ({gdim}, {n_xs}), got {d_normal.shape}.")

    return tuple(np.asarray(spla.spsolve(G_x_csc, d_normal[m]), dtype=np.float64) for m in range(gdim))


def _resolve_outward_normal_rhs(
    space: Any,
    dataset: TraceDataset,
    outward_normals_gamma: np.ndarray | Callable[[np.ndarray], np.ndarray] | None,
) -> np.ndarray:
    """Return shape ``(2, N_xs)`` array ``d_normal[m, j] = int_Gamma nu_out_m(x) * phi_j(x) dS_e``."""
    n_xs = int(space.n_xs)
    if outward_normals_gamma is not None:
        if callable(outward_normals_gamma):
            if hasattr(space, "outward_normal_rhs"):
                d_norm = np.asarray(
                    space.outward_normal_rhs(normals_fn=outward_normals_gamma), dtype=np.float64
                )
            else:
                nu_nodes = np.asarray(
                    outward_normals_gamma(space.dof_coords[:n_xs]), dtype=np.float64
                ).reshape(n_xs, 2)
                d_norm = np.vstack([space.G_x @ nu_nodes[:, 0], space.G_x @ nu_nodes[:, 1]])
        else:
            arr = np.asarray(outward_normals_gamma, dtype=np.float64)
            if arr.shape == (2, n_xs):
                d_norm = arr.copy()
            elif arr.shape == (n_xs, 2):
                d_norm = np.vstack([space.G_x @ arr[:, 0], space.G_x @ arr[:, 1]])
            else:
                raise ValueError(
                    f"Expected outward_normals_gamma of shape ({n_xs}, 2) or (2, {n_xs}), got {arr.shape}."
                )
    else:
        d_norm = None
        if getattr(space, "d_normal", None) is not None:
            d_norm = np.asarray(space.d_normal, dtype=np.float64)
        elif hasattr(space, "outward_normal_rhs"):
            d_norm = np.asarray(space.outward_normal_rhs(), dtype=np.float64)
        elif dataset.d_normal is not None:
            d_norm = np.asarray(dataset.d_normal, dtype=np.float64)

    if d_norm is None:
        raise ValueError(
            "Cannot determine outward-normal boundary load d_normal on Gamma for D-to-N harmonic functionals; "
            "pass outward_normals_gamma or provide a space/dataset with outward normals."
        )
    if d_norm.shape != (2, n_xs):
        raise ValueError(f"Expected d_normal of shape (2, {n_xs}), got {d_norm.shape}.")
    return d_norm


def build_harmonic_functionals(
    space: BoundaryControlSpace | GeometricAcquisitionSpace | GeometricBoundaryBasis | GeometricSurfaceBasis,
    dataset: TraceDataset,
    outward_normals_gamma: np.ndarray | Callable[[np.ndarray], np.ndarray] | None = None,
    *,
    quadrature: str = "auto",
    prefer_path: Literal["auto", "S_normal", "S_dirichlet", "discrete_receivers", "projected_D"] = "auto",
) -> HarmonicFunctionalVectors:
    """Build ``q_1, q_x1, q_x2[, q_x3]`` for Proposition 6 (2D or 3D). Raises if ``dataset.pde_form != 'non_divergence'``."""
    if dataset.pde_form != "non_divergence":
        raise ValueError(
            f"Proposition 6 harmonic functionals require dataset.pde_form == 'non_divergence', "
            f"got {dataset.pde_form!r}."
        )
    if prefer_path not in ("auto", "S_normal", "S_dirichlet", "discrete_receivers", "projected_D"):
        raise ValueError(
            f"Unsupported prefer_path {prefer_path!r}; expected 'auto', 'S_normal', "
            f"'S_dirichlet', 'discrete_receivers', or 'projected_D'."
        )
    if space.n_xs != dataset.n_xs:
        raise ValueError(
            f"Spatial DOF count mismatch: space.n_xs={space.n_xs} != dataset.n_xs={dataset.n_xs}."
        )

    gdim = _infer_harmonic_gdim(space, dataset, outward_normals_gamma)
    basis = dataset.basis
    grid = dataset.grid
    n_ts = basis.n_ts
    n_xs = space.n_xs
    n_tr_T = grid.n_tr_T
    b_t = basis.volume_rhs()

    if dataset.bc_type == "dirichlet":
        if gdim != 2:
            raise NotImplementedError("D-to-N harmonic functionals currently support 2D; use bc_type='neumann' for 3D.")
        if dataset.S_one is None or dataset.S_x1 is None or dataset.S_x2 is None:
            raise ValueError(
                "bc_type='dirichlet' harmonic functionals require dataset.S_one, S_x1, and S_x2."
            )
        r_one = contract_receiver_functional(
            dataset.S_one,
            grid.times,
            basis.knots,
            dataset.T,
            quadrature=quadrature,
            substeps_per_spline=int(grid.substeps_per_spline),
            right_unclamped=int(basis.right_unclamped),
        ).reshape(-1)
        r_x1 = contract_receiver_functional(
            dataset.S_x1,
            grid.times,
            basis.knots,
            dataset.T,
            quadrature=quadrature,
            substeps_per_spline=int(grid.substeps_per_spline),
            right_unclamped=int(basis.right_unclamped),
        ).reshape(-1)
        r_x2 = contract_receiver_functional(
            dataset.S_x2,
            grid.times,
            basis.knots,
            dataset.T,
            quadrature=quadrature,
            substeps_per_spline=int(grid.substeps_per_spline),
            right_unclamped=int(basis.right_unclamped),
        ).reshape(-1)

        d_normal = _resolve_outward_normal_rhs(space, dataset, outward_normals_gamma)
        b_nu1 = np.kron(b_t, d_normal[0]).astype(np.float64, copy=False)
        b_nu2 = np.kron(b_t, d_normal[1]).astype(np.float64, copy=False)

        return HarmonicFunctionalVectors(
            q_one=-r_one,
            q_x1=-r_x1 - b_nu1,
            q_x2=-r_x2 - b_nu2,
            b_x1=-b_nu1,
            r_x1=r_x1,
            b_x2=-b_nu2,
            r_x2=r_x2,
            path_used="S_dirichlet",
            bc_type="dirichlet",
        )

    # 1. Source-side vectors b_phi = b_t kron b_x^(phi) (N-to-D)
    b_x_one = np.asarray(space.b_x, dtype=np.float64).reshape(n_xs)
    b_x_coords_s = _resolve_coordinate_rhs(space, dataset, gdim=gdim)

    b_one = np.kron(b_t, b_x_one).astype(np.float64, copy=False)
    b_coords = [np.kron(b_t, b_x_coords_s[m]).astype(np.float64, copy=False) for m in range(gdim)]

    # 2. Select receiver path and form g_j^(x^m)(t_n) on [0, T], shape (N_xs, n_tr_T)
    has_s = dataset.S_normal is not None
    has_disc = dataset.U_rec is not None and (
        dataset.receiver_weights is not None or isinstance(space, GeometricAcquisitionSpace)
    )

    if prefer_path == "auto":
        if has_s:
            chosen_path = "S_normal"
        elif has_disc:
            chosen_path = "discrete_receivers"
        else:
            chosen_path = "projected_D"
    else:
        chosen_path = prefer_path

    if chosen_path == "S_dirichlet":
        raise ValueError("prefer_path='S_dirichlet' is only valid for dataset.bc_type == 'dirichlet'.")

    if chosen_path == "S_normal":
        if dataset.S_normal is None:
            raise ValueError("prefer_path='S_normal' requested, but dataset.S_normal is None.")
        S_arr = np.asarray(dataset.S_normal, dtype=np.float64)
        if S_arr.shape != (gdim, n_xs, dataset.n_tr):
            raise ValueError(
                f"Expected dataset.S_normal of shape ({gdim}, {n_xs}, {dataset.n_tr}), got {S_arr.shape}."
            )
        g_coords = [S_arr[m, :, :n_tr_T] for m in range(gdim)]
    elif chosen_path == "discrete_receivers":
        if not has_disc:
            raise ValueError(
                "prefer_path='discrete_receivers' requires dataset.U_rec and receiver weights."
            )
        assert dataset.U_rec is not None
        U_T = np.asarray(dataset.U_rec[:, :, :n_tr_T], dtype=np.float64)
        if isinstance(space, GeometricAcquisitionSpace):
            w_rec = space.receivers.weights
            rec_coords = space.receivers.coords
        else:
            assert dataset.receiver_weights is not None
            w_rec = np.asarray(dataset.receiver_weights, dtype=np.float64).reshape(-1)
            if dataset.receiver_coords is None:
                raise ValueError("dataset.receiver_coords is required for Path 3 without GeometricAcquisitionSpace.")
            rec_coords = np.asarray(dataset.receiver_coords, dtype=np.float64)
        nu_rec = _resolve_receiver_normals(space, dataset, rec_coords, outward_normals_gamma, gdim=gdim)
        g_coords = [np.tensordot(w_rec * nu_rec[:, m], U_T, axes=([0], [0])) for m in range(gdim)]
    else:  # "projected_D"
        gammas = _resolve_projected_normal_coeffs(space, dataset, outward_normals_gamma, gdim=gdim)
        D_T = np.asarray(dataset.D[:, :, :n_tr_T], dtype=np.float64)
        g_coords = [np.tensordot(gammas[m], D_T, axes=([0], [0])) for m in range(gdim)]

    # 3. Temporal contraction: [r_phi]_{i, j} = int_0^T (T - t) g_j^(phi)(t - t_i) dt
    rule_rec = resolve_receiver_quadrature(
        int(grid.substeps_per_spline),
        n_tr_T,
        quadrature,
        right_unclamped=int(basis.right_unclamped),
    )
    w_T = quadrature_weights(n_tr_T, grid.dt_r, rule=rule_rec)
    b_T = (basis.T - grid.times_T) * w_T  # (n_tr_T,)

    r_coords: list[np.ndarray] = []
    for m in range(gdim):
        r_mat = np.zeros((n_ts, n_xs), dtype=np.float64)
        g_m = g_coords[m]
        for i in range(n_ts):
            s = int(grid.shifts[i])
            if s < n_tr_T:
                w_slice = b_T[s:n_tr_T]
                r_mat[i, :] = g_m[:, : n_tr_T - s] @ w_slice
        r_coords.append(r_mat.reshape(-1))

    return HarmonicFunctionalVectors(
        q_one=b_one,
        q_x1=b_coords[0] - r_coords[0],
        q_x2=b_coords[1] - r_coords[1],
        b_x1=b_coords[0],
        r_x1=r_coords[0],
        b_x2=b_coords[1],
        r_x2=r_coords[1],
        path_used=chosen_path,
        bc_type="neumann",
        q_x3=(b_coords[2] - r_coords[2]) if gdim == 3 else None,
        b_x3=b_coords[2] if gdim == 3 else None,
        r_x3=r_coords[2] if gdim == 3 else None,
    )
