"""Support constraint profiles (tau functions) and injectable boundary-distance adapters for BDF estimation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from bcm.travel_time.base import BoundaryDistanceProvider, TravelTimeOracle


PointDistanceFn = Callable[[np.ndarray], np.ndarray]
"""Callable mapping FEniCSx coordinates of shape ``(3, M)`` to distances of shape ``(M,)``."""


def _coords_3xM_to_Mx2(x: np.ndarray, gdim: int = 2) -> np.ndarray:
    """Convert FEniCSx ``(3, M)`` point array into ``(M, gdim)`` row array."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[0] == 3:
        return np.ascontiguousarray(arr[:gdim, :].T, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] in (2, 3):
        if arr.shape[1] >= gdim:
            return np.ascontiguousarray(arr[:, :gdim], dtype=np.float64)
        out = np.zeros((arr.shape[0], gdim), dtype=np.float64)
        out[:, : arr.shape[1]] = arr
        return out
    if arr.ndim == 1 and arr.size >= 2:
        if arr.size >= gdim:
            return arr[:gdim].reshape(1, gdim)
        out = np.zeros((1, gdim), dtype=np.float64)
        out[0, : arr.size] = arr
        return out
    raise ValueError(f"Expected coordinate array of shape (3, M) or (M, d), got {arr.shape}.")


def _infer_manifold_dim(pts: np.ndarray) -> int:
    """Return 2 if ``pts`` locally span a 2D boundary surface, else 1 (1D boundary curve)."""
    n = int(pts.shape[0])
    if n < 8:
        return 1
    k = min(7, n)
    tree = cKDTree(pts)
    center = np.mean(pts, axis=0)
    _, probes = tree.query(center, k=min(5, n))
    ratios: list[float] = []
    for idx_p in np.atleast_1d(probes):
        _, nbrs = tree.query(pts[int(idx_p)], k=k)
        local = pts[nbrs] - np.mean(pts[nbrs], axis=0, keepdims=True)
        svals = np.linalg.svd(local, compute_uv=False)
        if svals.size >= 2 and svals[0] > 1e-14:
            ratios.append(float(svals[1] / svals[0]))
    return 2 if (bool(ratios) and float(np.median(ratios)) > 0.30) else 1


class BoundaryDistanceLookup:
    """Unified adapter providing boundary-to-boundary distances from an oracle or ``BoundaryDistanceProvider``.

    Allows seamless injection of either:
    - a ``TravelTimeOracle`` (continuous exact/eikonal ``d_g(p, z')``), or
    - a ``BoundaryDistanceProvider`` callable ``(pts_gamma) -> D_gamma`` (e.g., data-driven
      first-arrival matrix or synthetic arc-length matrix for regression tests), interpolated
      piecewise-linearly along ``pts_gamma``.
    """

    def __init__(
        self,
        *,
        oracle: TravelTimeOracle | None = None,
        pts_gamma: np.ndarray | None = None,
        D_gamma: np.ndarray | None = None,
        is_exact_metric: bool = True,
        manifold_dim: int | None = None,
    ) -> None:
        if oracle is None and (pts_gamma is None or D_gamma is None):
            raise ValueError("Provide either oracle or both (pts_gamma, D_gamma).")
        self._oracle = oracle
        self.is_exact_metric = bool(is_exact_metric)

        if pts_gamma is not None and D_gamma is not None:
            pts = np.asarray(pts_gamma, dtype=np.float64)
            if pts.ndim != 2 or pts.shape[1] not in (2, 3):
                raise ValueError(f"Expected pts_gamma of shape (N, 2) or (N, 3), got {pts.shape}.")
            self._gdim = int(pts.shape[1])
            self._pts = np.ascontiguousarray(pts, dtype=np.float64)
            self._manifold_dim = (
                int(manifold_dim) if manifold_dim is not None else _infer_manifold_dim(self._pts)
            )
            D_arr = np.asarray(D_gamma, dtype=np.float64)
            if D_arr.shape != (self._pts.shape[0], self._pts.shape[0]):
                raise ValueError(
                    f"D_gamma shape {D_arr.shape} does not match pts_gamma count {self._pts.shape[0]}."
                )
            self._D = 0.5 * (D_arr + D_arr.T)
            self._tree = cKDTree(self._pts)
        else:
            self._gdim = int(getattr(oracle, "gdim", 2))
            self._manifold_dim = self._gdim - 1
            self._pts = None
            self._D = None
            self._tree = None

    @property
    def uses_oracle(self) -> bool:
        """True if this lookup is backed by a ground-truth ``TravelTimeOracle``."""
        return self._oracle is not None

    @property
    def gdim(self) -> int:
        return self._gdim

    @classmethod
    def from_oracle(cls, oracle: TravelTimeOracle) -> BoundaryDistanceLookup:
        """Create a continuous lookup backed directly by a ``TravelTimeOracle``."""
        return cls(oracle=oracle, is_exact_metric=True)

    @classmethod
    def from_provider(
        cls,
        pts_gamma: np.ndarray,
        provider: BoundaryDistanceProvider,
        *,
        is_exact_metric: bool = False,
        manifold_dim: int | None = None,
    ) -> BoundaryDistanceLookup:
        """Create a discrete boundary-distance lookup from ``provider(pts_gamma) -> D_gamma``."""
        pts = np.asarray(pts_gamma, dtype=np.float64)
        D_gamma = np.asarray(provider(pts), dtype=np.float64)
        return cls(
            pts_gamma=pts,
            D_gamma=D_gamma,
            is_exact_metric=is_exact_metric,
            manifold_dim=manifold_dim,
        )

    def _interp_1d_curve(self, query_pts: np.ndarray, nodal_vals: np.ndarray) -> np.ndarray:
        """Piecewise-linear interpolation of ``nodal_vals`` along the sampled 1D boundary ``self._pts``."""
        assert self._pts is not None and self._tree is not None
        n_nodes = self._pts.shape[0]
        if n_nodes == 1:
            return np.full(query_pts.shape[0], float(nodal_vals[0]), dtype=np.float64)

        dists, idx = self._tree.query(query_pts, k=2)
        i0 = idx[:, 0]
        i1 = idx[:, 1]
        d0 = dists[:, 0]

        p0 = self._pts[i0]
        p1 = self._pts[i1]
        seg = p1 - p0
        seg_len2 = np.sum(seg * seg, axis=1)
        t = np.where(
            seg_len2 > 1e-24,
            np.clip(np.sum((query_pts - p0) * seg, axis=1) / np.maximum(seg_len2, 1e-24), 0.0, 1.0),
            0.0,
        )
        t = np.where(d0 <= 1e-12, 0.0, t)
        return (1.0 - t) * nodal_vals[i0] + t * nodal_vals[i1]

    def _interp_2d_surface(self, query_pts: np.ndarray, nodal_vals: np.ndarray) -> np.ndarray:
        """Local inverse-distance interpolation of ``nodal_vals`` on a 2D boundary surface ``self._pts``."""
        assert self._pts is not None and self._tree is not None
        n_nodes = self._pts.shape[0]
        if n_nodes == 1:
            return np.full(query_pts.shape[0], float(nodal_vals[0]), dtype=np.float64)
        k = min(4, n_nodes)
        dists, idx = self._tree.query(query_pts, k=k)
        if k == 1:
            return nodal_vals[idx].astype(np.float64, copy=True)
        exact_hit = dists[:, 0] <= 1e-12
        inv_d2 = 1.0 / np.maximum(dists * dists, 1e-24)
        weights = inv_d2 / np.sum(inv_d2, axis=1, keepdims=True)
        out = np.sum(weights * nodal_vals[idx], axis=1)
        out = np.where(exact_hit, nodal_vals[idx[:, 0]], out)
        return out

    def _interp_boundary(self, query_pts: np.ndarray, nodal_vals: np.ndarray) -> np.ndarray:
        if self._manifold_dim >= 2:
            return self._interp_2d_surface(query_pts, nodal_vals)
        return self._interp_1d_curve(query_pts, nodal_vals)

    def _row_for_point(self, p: np.ndarray) -> np.ndarray:
        """Return interpolated distance vector ``D(p, pts_gamma)`` from discrete matrix ``self._D``."""
        assert self._pts is not None and self._D is not None and self._tree is not None
        pt_raw = np.asarray(p, dtype=np.float64).reshape(-1)
        if pt_raw.size >= self._gdim:
            pt = pt_raw[: self._gdim]
        else:
            pt = np.zeros(self._gdim, dtype=np.float64)
            pt[: pt_raw.size] = pt_raw
        if self._pts.shape[0] == 1:
            return self._D[0].copy()
        if self._manifold_dim >= 2:
            k = min(4, self._pts.shape[0])
            dists, idx = self._tree.query(pt, k=k)
            if float(dists[0]) <= 1e-12:
                return self._D[int(idx[0])].copy()
            inv_d2 = 1.0 / np.maximum(dists * dists, 1e-24)
            w = inv_d2 / float(np.sum(inv_d2))
            return np.asarray(w @ self._D[idx], dtype=np.float64)
        dists, idx = self._tree.query(pt, k=2)
        if float(dists[0]) <= 1e-12:
            return self._D[int(idx[0])].copy()
        p0, p1 = self._pts[int(idx[0])], self._pts[int(idx[1])]
        seg = p1 - p0
        seg_len2 = float(np.dot(seg, seg))
        t = float(np.clip(np.dot(pt - p0, seg) / seg_len2, 0.0, 1.0)) if seg_len2 > 1e-24 else 0.0
        return (1.0 - t) * self._D[int(idx[0])] + t * self._D[int(idx[1])]

    def distance_from(self, anchor: np.ndarray) -> PointDistanceFn:
        """Return a callable mapping FEniCSx ``(3, M)`` boundary coords ``z'`` to ``d(z', anchor)``."""
        raw_a = np.asarray(anchor, dtype=np.float64).reshape(-1)
        if raw_a.size >= self._gdim:
            anchor_arr = raw_a[: self._gdim].copy()
        else:
            anchor_arr = np.zeros(self._gdim, dtype=np.float64)
            anchor_arr[: raw_a.size] = raw_a
        if self._oracle is not None:
            oracle = self._oracle

            def _eval_oracle(x: np.ndarray) -> np.ndarray:
                pts = _coords_3xM_to_Mx2(x, gdim=self._gdim)
                return np.asarray(oracle.distance_from_point(anchor_arr, pts), dtype=np.float64).reshape(-1)

            return _eval_oracle

        d_row = self._row_for_point(anchor_arr)

        def _eval_discrete(x: np.ndarray) -> np.ndarray:
            pts = _coords_3xM_to_Mx2(x, gdim=self._gdim)
            return np.maximum(0.0, self._interp_boundary(pts, d_row))

        return _eval_discrete

    def pair_distance(self, y: np.ndarray, z: np.ndarray) -> float:
        """Return scalar boundary distance ``d(y, z)``."""
        raw_y = np.asarray(y, dtype=np.float64).reshape(-1)
        raw_z = np.asarray(z, dtype=np.float64).reshape(-1)
        y_arr = np.zeros(self._gdim, dtype=np.float64)
        z_arr = np.zeros(self._gdim, dtype=np.float64)
        y_arr[: min(raw_y.size, self._gdim)] = raw_y[: min(raw_y.size, self._gdim)]
        z_arr[: min(raw_z.size, self._gdim)] = raw_z[: min(raw_z.size, self._gdim)]
        if float(np.linalg.norm(y_arr - z_arr)) <= 1e-14:
            return 0.0
        if self._oracle is not None:
            return float(self._oracle.distance_from_point(y_arr, z_arr.reshape(1, -1))[0])
        d_row = self._row_for_point(y_arr)
        return float(max(0.0, self._interp_boundary(z_arr.reshape(1, -1), d_row)[0]))


@dataclass(frozen=True)
class TauProfile:
    """Clamped support constraint profile ``tau: Gamma -> [0, T]`` with structured Lemma 7 metadata.

    Callable with FEniCSx ``(3, M)`` arrays (compatible with ``BoundaryControlSpace.min_tau_on_supports``
    and ``nodal_tau_values``). When ``is_exact_cap_profile=True``, ``slab_depth`` and ``peaks``
    allow exact-volume oracles to evaluate ``Vol_e(M(tau))`` with zero boundary-sampling tip clipping.
    """

    T: float
    slab_depth: float
    peaks: tuple[tuple[np.ndarray, float], ...]
    eval_fn: Callable[[np.ndarray], np.ndarray]
    is_exact_cap_profile: bool = True

    def __call__(self, x: np.ndarray) -> np.ndarray:
        vals = np.asarray(self.eval_fn(x), dtype=np.float64).reshape(-1)
        return np.clip(vals, 0.0, float(self.T))


def make_tau_cone(
    y: np.ndarray,
    R: float,
    dist_from_y: PointDistanceFn,
    T: float,
    *,
    is_exact_cap_profile: bool = True,
) -> TauProfile:
    """Build continuous cone profile ``tau_y^R(z') = clip(max(R - d_g(z', y), 0), 0, T)``."""
    T_val = float(T)
    R_clamped = float(np.clip(R, 0.0, T_val))
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1).copy()

    def _eval(x: np.ndarray) -> np.ndarray:
        return np.maximum(R_clamped - dist_from_y(x), 0.0)

    peaks = ((y_arr, R_clamped),) if R_clamped > 0.0 else ()
    return TauProfile(
        T=T_val,
        slab_depth=0.0,
        peaks=peaks,
        eval_fn=_eval,
        is_exact_cap_profile=is_exact_cap_profile,
    )


def make_tau_slab(s: float, T: float) -> TauProfile:
    """Build constant slab profile ``tau_slab(z') = clip(s, 0, T)``."""
    T_val = float(T)
    s_clamped = float(np.clip(s, 0.0, T_val))

    def _eval(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        n_pts = arr.shape[1] if (arr.ndim == 2 and arr.shape[0] == 3) else (arr.shape[0] if arr.ndim == 2 else 1)
        return np.full(n_pts, s_clamped, dtype=np.float64)

    return TauProfile(
        T=T_val,
        slab_depth=s_clamped,
        peaks=(),
        eval_fn=_eval,
        is_exact_cap_profile=True,
    )


def make_tau_cap(
    y: np.ndarray,
    s: float,
    h: float,
    dist_from_y: PointDistanceFn,
    T: float,
    *,
    is_exact_cap_profile: bool = True,
) -> TauProfile:
    """Build wave-cap profile ``tau_cap(z') = clip(max(tau_y^{s+h}(z'), s), 0, T)``."""
    T_val = float(T)
    s_clamped = float(np.clip(s, 0.0, T_val))
    R_clamped = float(np.clip(s + h, 0.0, T_val))
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1).copy()

    def _eval(x: np.ndarray) -> np.ndarray:
        cone = np.maximum(R_clamped - dist_from_y(x), 0.0)
        return np.maximum(cone, s_clamped)

    peaks = ((y_arr, R_clamped),) if R_clamped > s_clamped else ()
    return TauProfile(
        T=T_val,
        slab_depth=s_clamped,
        peaks=peaks,
        eval_fn=_eval,
        is_exact_cap_profile=is_exact_cap_profile,
    )


def make_tau_local_cap(
    y: np.ndarray,
    s: float,
    h: float,
    eps_radius: float,
    T: float,
) -> TauProfile:
    """Build metric-free local target cap ``tau(z') = clip(s + h * 1_{|z' - y| <= eps_radius}, 0, T)``.

    Useful as an optional metric-free profile for the small target cap ``cap_Gamma(y, s, h)``;
    the large sweeping cap ``cap_Gamma(z, s, r)`` still requires data-driven ``d_hat|_{Gamma x Gamma}``.
    """
    T_val = float(T)
    s_clamped = float(np.clip(s, 0.0, T_val))
    R_clamped = float(np.clip(s + h, 0.0, T_val))
    rad = max(0.0, float(eps_radius))
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1).copy()
    gdim = int(y_arr.size)

    def _eval(x: np.ndarray) -> np.ndarray:
        pts = _coords_3xM_to_Mx2(x, gdim=gdim)
        d = np.linalg.norm(pts - y_arr[None, :], axis=1)
        return np.where(d <= rad, R_clamped, s_clamped)

    peaks = ((y_arr, R_clamped),) if R_clamped > s_clamped else ()
    return TauProfile(
        T=T_val,
        slab_depth=s_clamped,
        peaks=peaks,
        eval_fn=_eval,
        is_exact_cap_profile=False,
    )


def make_tau_union_caps(
    y: np.ndarray,
    s: float,
    h: float,
    z: np.ndarray,
    r: float,
    dist_from_y: PointDistanceFn,
    dist_from_z: PointDistanceFn,
    T: float,
    *,
    is_exact_cap_profile: bool = True,
) -> TauProfile:
    """Build union-of-caps profile ``tau_{A u B}(z'; r) = clip(max(tau_y^{s+h}(z'), tau_z^{s+r}(z'), s), 0, T)``."""
    T_val = float(T)
    s_clamped = float(np.clip(s, 0.0, T_val))
    R_y = float(np.clip(s + h, 0.0, T_val))
    R_z = float(np.clip(s + r, 0.0, T_val))
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1).copy()
    z_arr = np.asarray(z, dtype=np.float64).reshape(-1).copy()

    def _eval(x: np.ndarray) -> np.ndarray:
        cone_y = np.maximum(R_y - dist_from_y(x), 0.0)
        cone_z = np.maximum(R_z - dist_from_z(x), 0.0)
        return np.maximum(np.maximum(cone_y, cone_z), s_clamped)

    peaks_list: list[tuple[np.ndarray, float]] = []
    if R_y > s_clamped:
        peaks_list.append((y_arr, R_y))
    if R_z > s_clamped:
        peaks_list.append((z_arr, R_z))

    return TauProfile(
        T=T_val,
        slab_depth=s_clamped,
        peaks=tuple(peaks_list),
        eval_fn=_eval,
        is_exact_cap_profile=is_exact_cap_profile,
    )
