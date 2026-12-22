"""Pure geometric, c-independent 1D boundary control bases and discrete receiver arrays."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import Any, Protocol, runtime_checkable

import numpy as np
import scipy.sparse as sp


@runtime_checkable
class SpatialBasisProtocol(Protocol):
    """Minimal inversion-side spatial basis contract (mesh- and c-independent)."""

    @property
    def n_xs(self) -> int: ...

    @property
    def G_x(self) -> sp.csc_matrix: ...

    @property
    def b_x(self) -> np.ndarray: ...

    @property
    def dof_coords(self) -> np.ndarray: ...

    @property
    def measure(self) -> float: ...

    def min_tau_on_supports(self, tau: float | int | Callable[[np.ndarray], np.ndarray] | Any) -> np.ndarray: ...

    def nodal_tau_values(self, tau: float | int | Callable[[np.ndarray], np.ndarray] | Any) -> np.ndarray: ...


@dataclass(frozen=True)
class LineSegmentCurve:
    """Exact straight line segment ``gamma(u) = (1 - u) * start + u * end`` for ``u in [0, 1]``."""

    start: tuple[float, float]
    end: tuple[float, float]
    outward_normal_vec: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if self.length <= 0.0:
            raise ValueError(f"LineSegmentCurve must have positive length, got {self.start} -> {self.end}.")
        if self.outward_normal_vec is not None:
            nx, ny = float(self.outward_normal_vec[0]), float(self.outward_normal_vec[1])
            nrm = math.hypot(nx, ny)
            if nrm <= 0.0:
                raise ValueError("outward_normal_vec must be non-zero.")
            object.__setattr__(self, "outward_normal_vec", (nx / nrm, ny / nrm))

    @property
    def closed(self) -> bool:
        return False

    @property
    def length(self) -> float:
        return math.hypot(self.end[0] - self.start[0], self.end[1] - self.start[1])

    def eval_points(self, u: np.ndarray) -> np.ndarray:
        """Evaluate physical 3D coordinates of shape ``(M, 3)`` at parameters ``u in [0, 1]``."""
        u_arr = np.asarray(u, dtype=np.float64).reshape(-1)
        out = np.zeros((u_arr.size, 3), dtype=np.float64)
        out[:, 0] = (1.0 - u_arr) * self.start[0] + u_arr * self.end[0]
        out[:, 1] = (1.0 - u_arr) * self.start[1] + u_arr * self.end[1]
        return out

    def eval_outward_normals(self, u: np.ndarray) -> np.ndarray:
        """Evaluate unit outward normals of shape ``(M, 2)`` at parameters ``u in [0, 1]``.

        Uses ``outward_normal_vec`` when specified, otherwise defaults to the left-hand unit
        normal ``(-dy, dx) / L`` (which points along ``+y`` for a horizontal segment running
        left-to-right on the top edge of ``y <= 0``).
        """
        u_arr = np.asarray(u, dtype=np.float64).reshape(-1)
        if self.outward_normal_vec is not None:
            nx, ny = self.outward_normal_vec
        else:
            L = self.length
            nx = -(self.end[1] - self.start[1]) / L
            ny = (self.end[0] - self.start[0]) / L
        out = np.empty((u_arr.size, 2), dtype=np.float64)
        out[:, 0] = nx
        out[:, 1] = ny
        return out

    def project_points(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project points of shape ``(M, 2)`` or ``(M, 3)`` onto the segment; return ``(u, dist)``."""
        p = np.asarray(pts, dtype=np.float64)
        if p.ndim == 1:
            p = p.reshape(1, -1)
        dx = self.end[0] - self.start[0]
        dy = self.end[1] - self.start[1]
        len2 = dx * dx + dy * dy
        u = np.clip(((p[:, 0] - self.start[0]) * dx + (p[:, 1] - self.start[1]) * dy) / len2, 0.0, 1.0)
        px = self.start[0] + u * dx
        py = self.start[1] + u * dy
        dist = np.hypot(p[:, 0] - px, p[:, 1] - py)
        return u, dist

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "kind": "line_segment",
            "start": [float(self.start[0]), float(self.start[1])],
            "end": [float(self.end[0]), float(self.end[1])],
        }
        if self.outward_normal_vec is not None:
            payload["outward_normal_vec"] = [
                float(self.outward_normal_vec[0]),
                float(self.outward_normal_vec[1]),
            ]
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LineSegmentCurve:
        s = data["start"]
        e = data["end"]
        onv = data.get("outward_normal_vec")
        return cls(
            start=(float(s[0]), float(s[1])),
            end=(float(e[0]), float(e[1])),
            outward_normal_vec=(float(onv[0]), float(onv[1])) if onv is not None else None,
        )


@dataclass(frozen=True)
class CircularArcCurve:
    """Exact circular arc or closed circle parameterized uniformly in angle for ``u in [0, 1]``."""

    center: tuple[float, float] = (0.0, 0.0)
    radius: float = 1.0
    theta0: float = 0.0
    theta1: float = 2.0 * math.pi
    closed: bool = False
    outward_normal_sign: float = 1.0

    def __post_init__(self) -> None:
        if self.radius <= 0.0:
            raise ValueError(f"CircularArcCurve radius must be > 0, got {self.radius}.")
        if float(self.outward_normal_sign) not in (-1.0, 1.0):
            raise ValueError(
                f"outward_normal_sign must be +1.0 or -1.0, got {self.outward_normal_sign}."
            )
        if self.closed:
            object.__setattr__(self, "theta1", float(self.theta0) + 2.0 * math.pi)
        elif float(self.theta1) <= float(self.theta0):
            raise ValueError(f"Require theta1 > theta0, got [{self.theta0}, {self.theta1}].")

    @property
    def span(self) -> float:
        return 2.0 * math.pi if self.closed else float(self.theta1) - float(self.theta0)

    @property
    def length(self) -> float:
        return float(self.radius) * self.span

    def eval_points(self, u: np.ndarray) -> np.ndarray:
        """Evaluate physical 3D coordinates of shape ``(M, 3)`` at parameters ``u in [0, 1]``."""
        u_arr = np.asarray(u, dtype=np.float64).reshape(-1)
        th = float(self.theta0) + u_arr * self.span
        out = np.zeros((u_arr.size, 3), dtype=np.float64)
        out[:, 0] = float(self.center[0]) + float(self.radius) * np.cos(th)
        out[:, 1] = float(self.center[1]) + float(self.radius) * np.sin(th)
        return out

    def eval_outward_normals(self, u: np.ndarray) -> np.ndarray:
        """Evaluate unit outward normals of shape ``(M, 2)`` at parameters ``u in [0, 1]``."""
        u_arr = np.asarray(u, dtype=np.float64).reshape(-1)
        th = float(self.theta0) + u_arr * self.span
        sgn = float(self.outward_normal_sign)
        out = np.empty((u_arr.size, 2), dtype=np.float64)
        out[:, 0] = sgn * np.cos(th)
        out[:, 1] = sgn * np.sin(th)
        return out

    def project_points(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project points of shape ``(M, 2)`` or ``(M, 3)`` onto the arc/circle; return ``(u, dist)``."""
        p = np.asarray(pts, dtype=np.float64)
        if p.ndim == 1:
            p = p.reshape(1, -1)
        dx = p[:, 0] - float(self.center[0])
        dy = p[:, 1] - float(self.center[1])
        ang = np.arctan2(dy, dx)
        rel = np.mod(ang - float(self.theta0), 2.0 * math.pi)

        if self.closed:
            u = rel / (2.0 * math.pi)
        else:
            span = self.span
            in_arc = rel <= span + 1e-12
            u_arc = np.clip(rel / span, 0.0, 1.0)
            p0 = self.eval_points(np.array([0.0]))[0]
            p1 = self.eval_points(np.array([1.0]))[0]
            d0 = np.hypot(p[:, 0] - p0[0], p[:, 1] - p0[1])
            d1 = np.hypot(p[:, 0] - p1[0], p[:, 1] - p1[1])
            u_end = np.where(d0 <= d1, 0.0, 1.0)
            u = np.where(in_arc, u_arc, u_end)

        proj = self.eval_points(u)
        dist = np.hypot(p[:, 0] - proj[:, 0], p[:, 1] - proj[:, 1])
        return u, dist

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "circular_arc",
            "center": [float(self.center[0]), float(self.center[1])],
            "radius": float(self.radius),
            "theta0": float(self.theta0),
            "theta1": float(self.theta1),
            "closed": bool(self.closed),
            "outward_normal_sign": float(self.outward_normal_sign),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CircularArcCurve:
        c = data["center"]
        return cls(
            center=(float(c[0]), float(c[1])),
            radius=float(data["radius"]),
            theta0=float(data["theta0"]),
            theta1=float(data["theta1"]),
            closed=bool(data.get("closed", False)),
            outward_normal_sign=float(data.get("outward_normal_sign", 1.0)),
        )


BoundaryCurve = LineSegmentCurve | CircularArcCurve


def boundary_curve_from_dict(data: dict[str, Any]) -> BoundaryCurve:
    """Deserialize a ``LineSegmentCurve`` or ``CircularArcCurve`` from a JSON-compatible dict."""
    kind = data.get("kind")
    if kind == "line_segment":
        return LineSegmentCurve.from_dict(data)
    if kind == "circular_arc":
        return CircularArcCurve.from_dict(data)
    raise ValueError(f"Unsupported boundary curve kind {kind!r}.")


def _eval_ref_lagrange_1d(xi: np.ndarray, degree: int) -> np.ndarray:
    """Evaluate 1D reference Lagrange basis on ``[0, 1]``, returning shape ``(len(xi), degree + 1)``."""
    x = np.asarray(xi, dtype=np.float64).reshape(-1)
    if degree == 1:
        return np.column_stack([1.0 - x, x])
    if degree == 2:
        return np.column_stack([(1.0 - x) * (1.0 - 2.0 * x), 4.0 * x * (1.0 - x), x * (2.0 * x - 1.0)])
    raise ValueError(f"Unsupported 1D Lagrange degree {degree}; expected 1 or 2.")


def _eval_ref_lagrange_1d_d1(xi: np.ndarray, degree: int) -> np.ndarray:
    """Evaluate 1D reference Lagrange basis derivatives ``d phi_hat / d xi`` on ``[0, 1]``."""
    x = np.asarray(xi, dtype=np.float64).reshape(-1)
    if degree == 1:
        return np.column_stack([-np.ones_like(x), np.ones_like(x)])
    if degree == 2:
        return np.column_stack([4.0 * x - 3.0, 4.0 - 8.0 * x, 4.0 * x - 1.0])
    raise ValueError(f"Unsupported 1D Lagrange degree {degree}; expected 1 or 2.")


class GeometricBoundaryBasis:
    """Fixed, c-independent 1D Lagrange control basis on an exact analytical boundary curve ``Gamma``.

    Completely decoupled from any interior FEM mesh or wave speed ``c(x)``. Implements
    ``SpatialBasisProtocol`` so it plugs directly into ``compute_support_mask``,
    ``build_spacetime_gram``, ``build_volume_rhs``, ``BCVolumeEstimator``, and ``TraceDataset``.
    """

    def __init__(
        self,
        curve: BoundaryCurve,
        n_panels: int,
        degree: int = 1,
        *,
        n_support_samples_per_panel: int = 7,
        zero_endpoints: bool = False,
    ) -> None:
        if degree not in (1, 2):
            raise ValueError(f"GeometricBoundaryBasis supports degree 1 or 2, got {degree}.")
        min_panels = 3 if curve.closed else 1
        if int(n_panels) < min_panels:
            raise ValueError(f"n_panels must be >= {min_panels} for closed={curve.closed}, got {n_panels}.")

        self.curve: BoundaryCurve = curve
        self.n_panels: int = int(n_panels)
        self.degree: int = int(degree)
        self._n_samp = max(3, int(n_support_samples_per_panel))
        self.zero_endpoints: bool = bool(zero_endpoints) and (not self.curve.closed)

        if self.curve.closed:
            n_full = self.degree * self.n_panels
            u_nodes_full = np.arange(n_full, dtype=np.float64) / float(n_full)
        else:
            n_full = self.degree * self.n_panels + 1
            u_nodes_full = np.linspace(0.0, 1.0, n_full, dtype=np.float64)

        if self.zero_endpoints and n_full < 3:
            raise ValueError(
                f"zero_endpoints=True on an open curve requires at least 3 full DOFs "
                f"(got n_full={n_full} from n_panels={self.n_panels}, degree={self.degree})."
            )

        self._n_full: int = n_full
        self._n_xs: int = n_full - 2 if self.zero_endpoints else n_full
        self._u_nodes = u_nodes_full[1:-1].copy() if self.zero_endpoints else u_nodes_full
        self._dof_coords = self.curve.eval_points(self._u_nodes)
        self._h_panel = self.curve.length / float(self.n_panels)

        # Panel-to-DOF connectivity on the full basis (0..n_full-1) and incident panel map per active DOF
        self._panel_dofs = np.empty((self.n_panels, self.degree + 1), dtype=np.int64)
        dof_panels_full: list[list[int]] = [[] for _ in range(n_full)]
        for e in range(self.n_panels):
            for a in range(self.degree + 1):
                d = (self.degree * e + a) % n_full if self.curve.closed else (self.degree * e + a)
                self._panel_dofs[e, a] = d
                dof_panels_full[d].append(e)
        active_dof_panels = dof_panels_full[1:-1] if self.zero_endpoints else dof_panels_full
        self._dof_panels: list[np.ndarray] = [np.asarray(ps, dtype=np.int32) for ps in active_dof_panels]

        # Exact spatial Gram matrix G_x and tangential H^1 stiffness matrix K_x via Gauss-Legendre
        # quadrature on uniform arc-length panels.
        gp_ref, gw_ref = np.polynomial.legendre.leggauss(self.degree + 2)
        xi_q = 0.5 * (gp_ref + 1.0)
        w_q = 0.5 * gw_ref * self._h_panel
        phi_q = _eval_ref_lagrange_1d(xi_q, self.degree)  # (nq, d+1)
        dphi_q = _eval_ref_lagrange_1d_d1(xi_q, self.degree) / self._h_panel  # d phi / d s_arc
        M_loc = (phi_q.T * w_q[None, :]) @ phi_q  # (d+1, d+1)
        K_loc = (dphi_q.T * w_q[None, :]) @ dphi_q  # (d+1, d+1)

        rows: list[int] = []
        cols: list[int] = []
        vals_m: list[float] = []
        vals_k: list[float] = []
        for e in range(self.n_panels):
            dofs = self._panel_dofs[e]
            for a in range(self.degree + 1):
                for b in range(self.degree + 1):
                    rows.append(int(dofs[a]))
                    cols.append(int(dofs[b]))
                    vals_m.append(float(M_loc[a, b]))
                    vals_k.append(float(K_loc[a, b]))

        row_arr = np.asarray(rows, dtype=np.int32)
        col_arr = np.asarray(cols, dtype=np.int32)
        G_full_raw = sp.coo_matrix(
            (np.asarray(vals_m, dtype=np.float64), (row_arr, col_arr)),
            shape=(n_full, n_full),
            dtype=np.float64,
        ).tocsr()
        G_full = (0.5 * (G_full_raw + G_full_raw.T)).tocsc()
        K_full_raw = sp.coo_matrix(
            (np.asarray(vals_k, dtype=np.float64), (row_arr, col_arr)),
            shape=(n_full, n_full),
            dtype=np.float64,
        ).tocsr()
        K_full = (0.5 * (K_full_raw + K_full_raw.T)).tocsc()
        # Compute exact b_x = int_Gamma phi_j dS BEFORE dropping endpoint DOFs (since H01 basis does not sum to 1 on end panels)
        b_x_full = np.asarray(G_full @ np.ones(n_full, dtype=np.float64), dtype=np.float64)
        if self.zero_endpoints:
            self._G_x = G_full[1:-1, 1:-1].tocsc()
            self._K_x = K_full[1:-1, 1:-1].tocsc()
            self._b_x = b_x_full[1:-1].copy()
        else:
            self._G_x = G_full
            self._K_x = K_full
            self._b_x = b_x_full

        # Precompute panel sample points (n_panels, n_samp, 3) for strict support masking
        xi_s = np.linspace(0.0, 1.0, self._n_samp, dtype=np.float64)
        u_grid = (np.arange(self.n_panels, dtype=np.float64)[:, None] + xi_s[None, :]) / float(self.n_panels)
        self._panel_samples = self.curve.eval_points(u_grid.reshape(-1)).reshape(self.n_panels, self._n_samp, 3)

    def with_zero_endpoints(self) -> GeometricBoundaryBasis:
        """Return an ``H_0^1(Gamma)`` copy dropping endpoint DOFs on open curves (no-op if closed)."""
        if self.curve.closed or self.zero_endpoints:
            return self
        return GeometricBoundaryBasis(
            curve=self.curve,
            n_panels=self.n_panels,
            degree=self.degree,
            n_support_samples_per_panel=self._n_samp,
            zero_endpoints=True,
        )

    @classmethod
    def uniform(
        cls,
        curve: BoundaryCurve,
        n_xs: int,
        degree: int = 1,
        *,
        zero_endpoints: bool = False,
    ) -> GeometricBoundaryBasis:
        """Construct from desired active control DOF count ``n_xs`` and polynomial degree ``1`` or ``2``."""
        n = int(n_xs)
        use_zero = bool(zero_endpoints) and (not curve.closed)
        n_full = n + 2 if use_zero else n
        if degree == 1:
            n_panels = n_full if curve.closed else n_full - 1
        elif degree == 2:
            if curve.closed:
                if n_full % 2 != 0:
                    raise ValueError(f"Closed degree-2 basis requires even n_xs, got {n}.")
                n_panels = n_full // 2
            else:
                if (n_full - 1) % 2 != 0:
                    raise ValueError(f"Open degree-2 basis requires odd full DOF count, got n_xs={n}.")
                n_panels = (n_full - 1) // 2
        else:
            raise ValueError(f"Unsupported degree {degree}; expected 1 or 2.")
        return cls(curve=curve, n_panels=n_panels, degree=degree, zero_endpoints=use_zero)

    @property
    def n_xs(self) -> int:
        return self._n_xs

    @property
    def G_x(self) -> sp.csc_matrix:
        return self._G_x

    @property
    def K_x(self) -> sp.csc_matrix:
        """Exact tangential ``H^1(Gamma)`` stiffness matrix ``int_Gamma (d phi_j / ds)(d phi_k / ds) dS``."""
        return self._K_x

    @property
    def b_x(self) -> np.ndarray:
        return self._b_x

    @property
    def dof_coords(self) -> np.ndarray:
        return self._dof_coords

    @property
    def u_nodes(self) -> np.ndarray:
        return self._u_nodes

    @property
    def h_panel(self) -> float:
        return self._h_panel

    @property
    def support_half_width(self) -> float:
        """Representative spatial basis support half-width in arc-length units."""
        return self._h_panel if self.degree == 1 else 0.75 * self._h_panel

    @property
    def measure(self) -> float:
        return float(np.sum(self._b_x))

    @property
    def panel_knots_u(self) -> np.ndarray:
        """Uniform panel boundary parameters ``0, 1/n_panels, ..., 1``."""
        return np.linspace(0.0, 1.0, self.n_panels + 1, dtype=np.float64)

    def integrate_scalar_fn(
        self,
        fn: Callable[[np.ndarray], np.ndarray],
        *,
        quad_order: int | None = None,
    ) -> np.ndarray:
        """Integrate ``b_j = int_Gamma fn(x) * phi_j(x) dS_e`` via panel Gauss-Legendre quadrature.

        ``fn`` accepts physical coordinates of shape ``(M, 3)`` (or ``(M, 2)``) and returns shape ``(M,)``.
        """
        q_ord = int(self.degree + 3) if quad_order is None else max(2, int(quad_order))
        gp_ref, gw_ref = np.polynomial.legendre.leggauss(q_ord)
        xi_q = 0.5 * (gp_ref + 1.0)
        w_q = 0.5 * gw_ref * self._h_panel
        phi_q = _eval_ref_lagrange_1d(xi_q, self.degree)  # (nq, d+1)

        u_all = (
            np.arange(self.n_panels, dtype=np.float64)[:, None] + xi_q[None, :]
        ) / float(self.n_panels)
        pts_all = self.curve.eval_points(u_all.reshape(-1))  # (n_panels * nq, 3)
        f_vals = np.asarray(fn(pts_all), dtype=np.float64).reshape(self.n_panels, q_ord)

        out_full = np.zeros(self._n_full, dtype=np.float64)
        loc_contrib = (f_vals * w_q[None, :]) @ phi_q  # (n_panels, d+1)
        for e in range(self.n_panels):
            out_full[self._panel_dofs[e]] += loc_contrib[e]
        return out_full[1:-1].copy() if self.zero_endpoints else out_full

    def coordinate_rhs(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(b_x1, b_x2)`` with ``b_xm[j] = int_Gamma x^m * phi_j(x) dS_e``."""
        b_x1 = self.integrate_scalar_fn(lambda pts: pts[:, 0])
        b_x2 = self.integrate_scalar_fn(lambda pts: pts[:, 1])
        return b_x1, b_x2

    def outward_normal_rhs(
        self,
        normals_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        *,
        quad_order: int | None = None,
    ) -> np.ndarray:
        """Return shape ``(2, N_xs)`` array ``d[m, k] = int_Gamma nu_out_m(x) * phi_k(x) dS_e``."""
        q_ord = int(self.degree + 3) if quad_order is None else max(2, int(quad_order))
        gp_ref, gw_ref = np.polynomial.legendre.leggauss(q_ord)
        xi_q = 0.5 * (gp_ref + 1.0)
        w_q = 0.5 * gw_ref * self._h_panel
        phi_q = _eval_ref_lagrange_1d(xi_q, self.degree)  # (nq, d+1)

        u_all = (
            np.arange(self.n_panels, dtype=np.float64)[:, None] + xi_q[None, :]
        ) / float(self.n_panels)
        u_flat = u_all.reshape(-1)
        if normals_fn is None:
            nu_all = self.curve.eval_outward_normals(u_flat)  # (n_panels * nq, 2)
        else:
            pts_all = self.curve.eval_points(u_flat)
            nu_all = np.asarray(normals_fn(pts_all), dtype=np.float64).reshape(u_flat.size, 2)

        d_out_full = np.zeros((2, self._n_full), dtype=np.float64)
        for m in range(2):
            nu_m = nu_all[:, m].reshape(self.n_panels, q_ord)
            loc_contrib = (nu_m * w_q[None, :]) @ phi_q
            for e in range(self.n_panels):
                d_out_full[m, self._panel_dofs[e]] += loc_contrib[e]
        return d_out_full[:, 1:-1].copy() if self.zero_endpoints else d_out_full

    def eval_basis(self, u: np.ndarray) -> sp.csr_matrix:
        """Evaluate all basis functions ``phi_j(u)`` at curve parameters ``u in [0, 1]`` -> ``(M, n_xs)``."""
        u_arr = np.asarray(u, dtype=np.float64).reshape(-1)
        m = u_arr.size
        if m == 0:
            return sp.csr_matrix((0, self._n_xs), dtype=np.float64)

        u_mod = np.mod(u_arr, 1.0) if self.curve.closed else np.clip(u_arr, 0.0, 1.0)
        scaled = u_mod * float(self.n_panels)
        e_idx = np.minimum(np.floor(scaled).astype(np.int64), self.n_panels - 1)
        xi = scaled - e_idx
        vals = _eval_ref_lagrange_1d(xi, self.degree)  # (m, d+1)

        d_plus_1 = self.degree + 1
        rows = np.repeat(np.arange(m, dtype=np.int32), d_plus_1)
        cols = self._panel_dofs[e_idx].reshape(-1).astype(np.int32)
        data = vals.reshape(-1)
        if self.zero_endpoints:
            keep = (cols > 0) & (cols < self._n_full - 1)
            rows = rows[keep]
            cols = cols[keep] - 1
            data = data[keep]
        return sp.csr_matrix((data, (rows, cols)), shape=(m, self._n_xs), dtype=np.float64)

    def min_tau_on_supports(
        self,
        tau: float | int | Callable[[np.ndarray], np.ndarray] | Any,
    ) -> np.ndarray:
        """Compute ``min_{x in supp(phi_j)} tau(x)`` purely on the analytical curve ``Gamma``."""
        if isinstance(tau, (int, float, np.floating, np.integer)):
            return np.full(self._n_xs, float(tau), dtype=np.float64)
        if not callable(tau):
            raise TypeError(f"Unsupported tau specification of type {type(tau).__name__}")

        pts_flat = np.ascontiguousarray(self._panel_samples.reshape(-1, 3).T, dtype=np.float64)
        vals = np.asarray(tau(pts_flat), dtype=np.float64).reshape(self.n_panels, self._n_samp)
        panel_mins = np.min(vals, axis=1)

        tau_min = np.empty(self._n_xs, dtype=np.float64)
        for j in range(self._n_xs):
            ps = self._dof_panels[j]
            tau_min[j] = float(np.min(panel_mins[ps])) if ps.size > 0 else 0.0
        return tau_min

    def nodal_tau_values(
        self,
        tau: float | int | Callable[[np.ndarray], np.ndarray] | Any,
    ) -> np.ndarray:
        """Evaluate ``tau(x_j)`` directly at each geometric basis node ``x_j``."""
        if isinstance(tau, (int, float, np.floating, np.integer)):
            return np.full(self._n_xs, float(tau), dtype=np.float64)
        if not callable(tau):
            raise TypeError(f"Unsupported tau specification of type {type(tau).__name__}")
        pts_3xN = np.ascontiguousarray(self._dof_coords.T, dtype=np.float64)
        vals = np.asarray(tau(pts_3xN), dtype=np.float64).reshape(-1)
        if vals.size != self._n_xs:
            raise ValueError(f"Expected {self._n_xs} nodal tau values, got shape {vals.shape}.")
        return vals

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "kind": "geometric_lagrange_1d",
            "curve": self.curve.to_dict(),
            "n_panels": int(self.n_panels),
            "degree": int(self.degree),
            "n_support_samples_per_panel": int(self._n_samp),
        }
        if self.zero_endpoints:
            payload["zero_endpoints"] = True
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GeometricBoundaryBasis:
        if data.get("kind") != "geometric_lagrange_1d":
            raise ValueError(f"Unsupported control basis kind {data.get('kind')!r}.")
        return cls(
            curve=boundary_curve_from_dict(data["curve"]),
            n_panels=int(data["n_panels"]),
            degree=int(data["degree"]),
            n_support_samples_per_panel=int(data.get("n_support_samples_per_panel", 7)),
            zero_endpoints=bool(data.get("zero_endpoints", False)),
        )


@dataclass(frozen=True)
class DiscreteReceiverArray:
    """Mesh-independent discrete receiver array ``{x_{r,m}} subset Gamma`` with quadrature weights."""

    curve: BoundaryCurve
    u_rec: np.ndarray
    weights: np.ndarray
    quadrature: str = "trapezoidal"

    def __post_init__(self) -> None:
        u = np.asarray(self.u_rec, dtype=np.float64).reshape(-1)
        w = np.asarray(self.weights, dtype=np.float64).reshape(-1)
        if u.size == 0 or u.size != w.size:
            raise ValueError(f"u_rec and weights must be non-empty 1D arrays of equal length, got {u.shape}, {w.shape}.")
        object.__setattr__(self, "u_rec", u)
        object.__setattr__(self, "weights", w)

    @classmethod
    def uniform(
        cls,
        curve: BoundaryCurve,
        n_receivers: int,
        quadrature: str = "trapezoidal",
    ) -> DiscreteReceiverArray:
        """Create a uniform discrete receiver array on ``curve`` with arc-length quadrature weights."""
        n = int(n_receivers)
        if n < 2:
            raise ValueError(f"n_receivers must be >= 2, got {n}.")
        L = curve.length

        if quadrature == "trapezoidal":
            if curve.closed:
                u = np.arange(n, dtype=np.float64) / float(n)
                w = np.full(n, L / float(n), dtype=np.float64)
            else:
                u = np.linspace(0.0, 1.0, n, dtype=np.float64)
                w = np.full(n, L / float(n - 1), dtype=np.float64)
                w[0] *= 0.5
                w[-1] *= 0.5
        elif quadrature == "simpson":
            if curve.closed:
                if n % 2 != 0:
                    raise ValueError(f"Closed quadrature='simpson' requires even n_receivers, got {n}.")
                u = np.arange(n, dtype=np.float64) / float(n)
                w = np.empty(n, dtype=np.float64)
                w[0::2] = 2.0
                w[1::2] = 4.0
                w *= L / (3.0 * float(n))
            else:
                if n < 3 or (n - 1) % 2 != 0:
                    raise ValueError(
                        f"Open quadrature='simpson' requires odd n_receivers >= 3, got {n}."
                    )
                u = np.linspace(0.0, 1.0, n, dtype=np.float64)
                w = np.empty(n, dtype=np.float64)
                w[0] = 1.0
                w[-1] = 1.0
                w[1:-1:2] = 4.0
                w[2:-2:2] = 2.0
                w *= L / (3.0 * float(n - 1))
        elif quadrature == "midpoint":
            u = (np.arange(n, dtype=np.float64) + 0.5) / float(n)
            w = np.full(n, L / float(n), dtype=np.float64)
        elif quadrature == "gauss_panel":
            if n % 2 != 0:
                raise ValueError(f"quadrature='gauss_panel' requires even n_receivers, got {n}.")
            n_p = n // 2
            gp = np.array([0.5 - 0.5 / math.sqrt(3.0), 0.5 + 0.5 / math.sqrt(3.0)], dtype=np.float64)
            u = ((np.arange(n_p, dtype=np.float64)[:, None] + gp[None, :]) / float(n_p)).reshape(-1)
            w = np.full(n, L / float(n), dtype=np.float64)
        else:
            raise ValueError(
                f"Unsupported receiver quadrature {quadrature!r}; "
                f"expected 'simpson', 'trapezoidal', 'midpoint', or 'gauss_panel'."
            )
        return cls(curve=curve, u_rec=u, weights=w, quadrature=quadrature)

    @property
    def n_receivers(self) -> int:
        return int(self.u_rec.size)

    @property
    def coords(self) -> np.ndarray:
        """Physical 3D receiver coordinates of shape ``(N_xr, 3)``."""
        return self.curve.eval_points(self.u_rec)

    @property
    def outward_normals(self) -> np.ndarray:
        """Unit outward normals of shape ``(N_xr, 2)`` at receiver locations."""
        return self.curve.eval_outward_normals(self.u_rec)

    def projection_matrix(self, basis: GeometricBoundaryBasis) -> sp.csr_matrix:
        """Build mesh-free quadrature projection ``Q[k, m] = w_m * phi_k(u_m)`` of shape ``(N_xs, N_xr)``."""
        Phi = basis.eval_basis(self.u_rec)  # (N_xr, N_xs)
        return (Phi.T @ sp.diags(self.weights, format="csc")).tocsr()

    def to_dict(self) -> dict[str, Any]:
        return {
            "curve": self.curve.to_dict(),
            "u_rec": self.u_rec.tolist(),
            "weights": self.weights.tolist(),
            "quadrature": self.quadrature,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DiscreteReceiverArray:
        return cls(
            curve=boundary_curve_from_dict(data["curve"]),
            u_rec=np.asarray(data["u_rec"], dtype=np.float64),
            weights=np.asarray(data["weights"], dtype=np.float64),
            quadrature=str(data.get("quadrature", "trapezoidal")),
        )


@dataclass(frozen=True)
class PlanarRectPatch:
    """Exact 2D rectangular surface patch ``[x0, x1] x [y0, y1] x {z}`` embedded in ``R^3``.

    Parameterized uniformly by ``(u, v) in [0, 1]^2``:
        ``gamma(u, v) = (x0 + u * (x1 - x0), y0 + v * (y1 - y0), z)``.
    """

    x_bounds: tuple[float, float]
    y_bounds: tuple[float, float]
    z: float = 0.0
    outward_normal_vec: tuple[float, float, float] = (0.0, 0.0, 1.0)

    def __post_init__(self) -> None:
        x0, x1 = float(self.x_bounds[0]), float(self.x_bounds[1])
        y0, y1 = float(self.y_bounds[0]), float(self.y_bounds[1])
        if x1 <= x0 or y1 <= y0:
            raise ValueError(
                f"PlanarRectPatch requires x1 > x0 and y1 > y0, got x={self.x_bounds}, y={self.y_bounds}."
            )
        nx, ny, nz = (
            float(self.outward_normal_vec[0]),
            float(self.outward_normal_vec[1]),
            float(self.outward_normal_vec[2]),
        )
        nrm = math.sqrt(nx * nx + ny * ny + nz * nz)
        if nrm <= 0.0:
            raise ValueError("outward_normal_vec must be non-zero.")
        object.__setattr__(self, "x_bounds", (x0, x1))
        object.__setattr__(self, "y_bounds", (y0, y1))
        object.__setattr__(self, "z", float(self.z))
        object.__setattr__(self, "outward_normal_vec", (nx / nrm, ny / nrm, nz / nrm))

    @property
    def closed(self) -> bool:
        return False

    @property
    def lx(self) -> float:
        return self.x_bounds[1] - self.x_bounds[0]

    @property
    def ly(self) -> float:
        return self.y_bounds[1] - self.y_bounds[0]

    @property
    def area(self) -> float:
        return self.lx * self.ly

    def eval_points(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Evaluate physical 3D coordinates of shape ``(M, 3)`` at parameters ``(u, v) in [0, 1]^2``."""
        u_arr = np.asarray(u, dtype=np.float64).reshape(-1)
        v_arr = np.asarray(v, dtype=np.float64).reshape(-1)
        if u_arr.size != v_arr.size:
            raise ValueError(f"u and v must have equal length, got {u_arr.size} vs {v_arr.size}.")
        out = np.empty((u_arr.size, 3), dtype=np.float64)
        out[:, 0] = self.x_bounds[0] + u_arr * self.lx
        out[:, 1] = self.y_bounds[0] + v_arr * self.ly
        out[:, 2] = self.z
        return out

    def eval_outward_normals(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Evaluate unit outward normals of shape ``(M, 3)`` at parameters ``(u, v)``."""
        m = int(np.asarray(u).size)
        out = np.empty((m, 3), dtype=np.float64)
        out[:, 0] = self.outward_normal_vec[0]
        out[:, 1] = self.outward_normal_vec[1]
        out[:, 2] = self.outward_normal_vec[2]
        return out

    def project_points(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project 3D points of shape ``(M, 3)`` onto the rectangular patch; return ``(u, v, dist)``."""
        p = np.asarray(pts, dtype=np.float64)
        if p.ndim == 1:
            p = p.reshape(1, -1)
        if p.shape[1] != 3:
            raise ValueError(f"PlanarRectPatch.project_points expects shape (M, 3), got {p.shape}.")
        u = np.clip((p[:, 0] - self.x_bounds[0]) / self.lx, 0.0, 1.0)
        v = np.clip((p[:, 1] - self.y_bounds[0]) / self.ly, 0.0, 1.0)
        px = self.x_bounds[0] + u * self.lx
        py = self.y_bounds[0] + v * self.ly
        dist = np.sqrt((p[:, 0] - px) ** 2 + (p[:, 1] - py) ** 2 + (p[:, 2] - self.z) ** 2)
        return u, v, dist

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "planar_rect_patch",
            "x_bounds": [float(self.x_bounds[0]), float(self.x_bounds[1])],
            "y_bounds": [float(self.y_bounds[0]), float(self.y_bounds[1])],
            "z": float(self.z),
            "outward_normal_vec": [
                float(self.outward_normal_vec[0]),
                float(self.outward_normal_vec[1]),
                float(self.outward_normal_vec[2]),
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlanarRectPatch:
        xb = data["x_bounds"]
        yb = data["y_bounds"]
        onv = data.get("outward_normal_vec", [0.0, 0.0, 1.0])
        return cls(
            x_bounds=(float(xb[0]), float(xb[1])),
            y_bounds=(float(yb[0]), float(yb[1])),
            z=float(data.get("z", 0.0)),
            outward_normal_vec=(float(onv[0]), float(onv[1]), float(onv[2])),
        )


def _assemble_1d_axis_lagrange(
    length: float,
    n_panels: int,
    degree: int,
    zero_endpoints: bool,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], sp.csc_matrix, sp.csc_matrix, np.ndarray]:
    """Assemble 1D Lagrange nodes, panel connectivity, Gram ``G``, stiffness ``K``, and ``b`` on ``[0, length]``."""
    n_full = degree * n_panels + 1
    u_full = np.linspace(0.0, 1.0, n_full, dtype=np.float64)
    if zero_endpoints and n_full < 3:
        raise ValueError(f"zero_endpoints=True requires at least 3 full 1D DOFs, got {n_full}.")

    h = float(length) / float(n_panels)
    panel_dofs = np.empty((n_panels, degree + 1), dtype=np.int64)
    dof_panels_full: list[list[int]] = [[] for _ in range(n_full)]
    for e in range(n_panels):
        for a in range(degree + 1):
            d = degree * e + a
            panel_dofs[e, a] = d
            dof_panels_full[d].append(e)

    gp_ref, gw_ref = np.polynomial.legendre.leggauss(degree + 2)
    xi_q = 0.5 * (gp_ref + 1.0)
    w_q = 0.5 * gw_ref * h
    phi_q = _eval_ref_lagrange_1d(xi_q, degree)
    dphi_q = _eval_ref_lagrange_1d_d1(xi_q, degree) / h
    M_loc = (phi_q.T * w_q[None, :]) @ phi_q
    K_loc = (dphi_q.T * w_q[None, :]) @ dphi_q

    rows: list[int] = []
    cols: list[int] = []
    vals_m: list[float] = []
    vals_k: list[float] = []
    for e in range(n_panels):
        dofs = panel_dofs[e]
        for a in range(degree + 1):
            for b in range(degree + 1):
                rows.append(int(dofs[a]))
                cols.append(int(dofs[b]))
                vals_m.append(float(M_loc[a, b]))
                vals_k.append(float(K_loc[a, b]))

    row_arr = np.asarray(rows, dtype=np.int32)
    col_arr = np.asarray(cols, dtype=np.int32)
    G_full = sp.coo_matrix((vals_m, (row_arr, col_arr)), shape=(n_full, n_full), dtype=np.float64).tocsr()
    G_full = (0.5 * (G_full + G_full.T)).tocsc()
    K_full = sp.coo_matrix((vals_k, (row_arr, col_arr)), shape=(n_full, n_full), dtype=np.float64).tocsr()
    K_full = (0.5 * (K_full + K_full.T)).tocsc()
    b_full = np.asarray(G_full @ np.ones(n_full, dtype=np.float64), dtype=np.float64)

    if zero_endpoints:
        return (
            u_full[1:-1].copy(),
            panel_dofs,
            [np.asarray(ps, dtype=np.int32) for ps in dof_panels_full[1:-1]],
            G_full[1:-1, 1:-1].tocsc(),
            K_full[1:-1, 1:-1].tocsc(),
            b_full[1:-1].copy(),
        )
    return (
        u_full,
        panel_dofs,
        [np.asarray(ps, dtype=np.int32) for ps in dof_panels_full],
        G_full,
        K_full,
        b_full,
    )


class GeometricSurfaceBasis:
    """Fixed, c-independent 2D tensor-product Lagrange control basis on a 3D ``PlanarRectPatch``.

    Completely decoupled from any 3D interior FEM mesh or wave speed ``c(x)``. Implements
    ``SpatialBasisProtocol`` so it plugs directly into ``compute_support_mask``,
    ``build_spacetime_gram``, ``build_volume_rhs``, ``BCVolumeEstimator``,
    ``reconstruct_coordinate_transform``, and ``TraceDataset``.
    """

    def __init__(
        self,
        surface: PlanarRectPatch,
        n_panels_u: int,
        n_panels_v: int,
        degree: int = 1,
        *,
        n_support_samples_per_panel: int = 5,
        zero_endpoints: bool = False,
    ) -> None:
        if degree not in (1, 2):
            raise ValueError(f"GeometricSurfaceBasis supports degree 1 or 2, got {degree}.")
        if int(n_panels_u) < 1 or int(n_panels_v) < 1:
            raise ValueError(
                f"n_panels_u and n_panels_v must be >= 1, got ({n_panels_u}, {n_panels_v})."
            )

        self.surface: PlanarRectPatch = surface
        self.curve: PlanarRectPatch = surface  # Duck-typing alias for closed/endpoint checks
        self.n_panels_u: int = int(n_panels_u)
        self.n_panels_v: int = int(n_panels_v)
        self.degree: int = int(degree)
        self._n_samp = max(3, int(n_support_samples_per_panel))
        self.zero_endpoints: bool = bool(zero_endpoints)

        u_nodes, self._panel_dofs_u, self._dof_panels_u, G_u, K_u, b_u = _assemble_1d_axis_lagrange(
            surface.lx, self.n_panels_u, self.degree, self.zero_endpoints
        )
        v_nodes, self._panel_dofs_v, self._dof_panels_v, G_v, K_v, b_v = _assemble_1d_axis_lagrange(
            surface.ly, self.n_panels_v, self.degree, self.zero_endpoints
        )

        self._u_nodes = u_nodes
        self._v_nodes = v_nodes
        self._n_full_u = self.degree * self.n_panels_u + 1
        self._n_full_v = self.degree * self.n_panels_v + 1
        self._n_u = int(u_nodes.size)
        self._n_v = int(v_nodes.size)
        self._n_xs = self._n_u * self._n_v
        self._h_u = surface.lx / float(self.n_panels_u)
        self._h_v = surface.ly / float(self.n_panels_v)

        UU, VV = np.meshgrid(u_nodes, v_nodes, indexing="ij")
        self._dof_coords = surface.eval_points(UU.ravel(), VV.ravel())

        self._G_u = G_u
        self._G_v = G_v
        self._G_x = sp.kron(G_u, G_v, format="csc").astype(np.float64)
        self._K_x = (sp.kron(K_u, G_v, format="csc") + sp.kron(G_u, K_v, format="csc")).tocsc()
        self._b_x = np.kron(b_u, b_v).astype(np.float64)

        # Precompute 2D panel sample points (n_panels_u, n_panels_v, n_samp*n_samp, 3)
        xi_s = np.linspace(0.0, 1.0, self._n_samp, dtype=np.float64)
        u_grid = (np.arange(self.n_panels_u, dtype=np.float64)[:, None] + xi_s[None, :]) / float(self.n_panels_u)
        v_grid = (np.arange(self.n_panels_v, dtype=np.float64)[:, None] + xi_s[None, :]) / float(self.n_panels_v)
        # Shape (n_pu, n_s, n_pv, n_s) -> (n_pu, n_pv, n_s * n_s)
        U4 = np.broadcast_to(u_grid[:, None, :, None], (self.n_panels_u, self.n_panels_v, self._n_samp, self._n_samp))
        V4 = np.broadcast_to(v_grid[None, :, None, :], (self.n_panels_u, self.n_panels_v, self._n_samp, self._n_samp))
        self._panel_samples = surface.eval_points(U4.ravel(), V4.ravel()).reshape(
            self.n_panels_u, self.n_panels_v, self._n_samp * self._n_samp, 3
        )

    def with_zero_endpoints(self) -> GeometricSurfaceBasis:
        """Return an ``H_0^1(Gamma)`` copy dropping perimeter DOFs on the patch boundary."""
        if self.zero_endpoints:
            return self
        return GeometricSurfaceBasis(
            surface=self.surface,
            n_panels_u=self.n_panels_u,
            n_panels_v=self.n_panels_v,
            degree=self.degree,
            n_support_samples_per_panel=self._n_samp,
            zero_endpoints=True,
        )

    @classmethod
    def uniform(
        cls,
        surface: PlanarRectPatch,
        n_u: int,
        n_v: int,
        degree: int = 1,
        *,
        zero_endpoints: bool = False,
    ) -> GeometricSurfaceBasis:
        """Construct from desired active DOF counts ``(n_u, n_v)`` along ``(u, v)`` and degree ``1`` or ``2``."""
        nu = int(n_u)
        nv = int(n_v)
        nu_full = nu + 2 if zero_endpoints else nu
        nv_full = nv + 2 if zero_endpoints else nv
        if degree == 1:
            npu = nu_full - 1
            npv = nv_full - 1
        elif degree == 2:
            if (nu_full - 1) % 2 != 0 or (nv_full - 1) % 2 != 0:
                raise ValueError(
                    f"Open degree-2 surface basis requires odd full DOF counts, got ({nu_full}, {nv_full})."
                )
            npu = (nu_full - 1) // 2
            npv = (nv_full - 1) // 2
        else:
            raise ValueError(f"Unsupported degree {degree}; expected 1 or 2.")
        return cls(surface=surface, n_panels_u=npu, n_panels_v=npv, degree=degree, zero_endpoints=zero_endpoints)

    @property
    def n_xs(self) -> int:
        return self._n_xs

    @property
    def shape_2d(self) -> tuple[int, int]:
        return (self._n_u, self._n_v)

    @property
    def G_x(self) -> sp.csc_matrix:
        return self._G_x

    @property
    def K_x(self) -> sp.csc_matrix:
        return self._K_x

    @property
    def b_x(self) -> np.ndarray:
        return self._b_x

    @property
    def dof_coords(self) -> np.ndarray:
        return self._dof_coords

    @property
    def u_nodes(self) -> np.ndarray:
        return self._u_nodes

    @property
    def v_nodes(self) -> np.ndarray:
        return self._v_nodes

    @property
    def h_panel(self) -> float:
        return max(self._h_u, self._h_v)

    @property
    def measure(self) -> float:
        return float(np.sum(self._b_x))

    def _eval_1d_basis(self, t: np.ndarray, n_panels: int, panel_dofs: np.ndarray, n_full: int) -> sp.csr_matrix:
        t_arr = np.clip(np.asarray(t, dtype=np.float64).reshape(-1), 0.0, 1.0)
        m = t_arr.size
        n_act = n_full - 2 if self.zero_endpoints else n_full
        if m == 0:
            return sp.csr_matrix((0, n_act), dtype=np.float64)
        scaled = t_arr * float(n_panels)
        e_idx = np.minimum(np.floor(scaled).astype(np.int64), n_panels - 1)
        xi = scaled - e_idx
        vals = _eval_ref_lagrange_1d(xi, self.degree)
        d1 = self.degree + 1
        rows = np.repeat(np.arange(m, dtype=np.int32), d1)
        cols = panel_dofs[e_idx].reshape(-1).astype(np.int32)
        data = vals.reshape(-1)
        if self.zero_endpoints:
            keep = (cols > 0) & (cols < n_full - 1)
            rows = rows[keep]
            cols = cols[keep] - 1
            data = data[keep]
        return sp.csr_matrix((data, (rows, cols)), shape=(m, n_act), dtype=np.float64)

    def eval_basis(self, u: np.ndarray, v: np.ndarray) -> sp.csr_matrix:
        """Evaluate all 2D tensor-product basis functions ``phi_{a,b}(u, v)`` -> ``(M, n_xs)``."""
        u_arr = np.clip(np.asarray(u, dtype=np.float64).reshape(-1), 0.0, 1.0)
        v_arr = np.clip(np.asarray(v, dtype=np.float64).reshape(-1), 0.0, 1.0)
        m = u_arr.size
        if m != v_arr.size:
            raise ValueError(f"u and v must have equal length, got {m} vs {v_arr.size}.")
        if m == 0:
            return sp.csr_matrix((0, self._n_xs), dtype=np.float64)

        su = u_arr * float(self.n_panels_u)
        eu = np.minimum(np.floor(su).astype(np.int64), self.n_panels_u - 1)
        x_u = su - eu
        val_u = _eval_ref_lagrange_1d(x_u, self.degree)  # (m, d+1)
        col_u = self._panel_dofs_u[eu]  # (m, d+1)

        sv = v_arr * float(self.n_panels_v)
        ev = np.minimum(np.floor(sv).astype(np.int64), self.n_panels_v - 1)
        x_v = sv - ev
        val_v = _eval_ref_lagrange_1d(x_v, self.degree)  # (m, d+1)
        col_v = self._panel_dofs_v[ev]  # (m, d+1)

        d1 = self.degree + 1
        vals = (val_u[:, :, None] * val_v[:, None, :]).reshape(-1)
        cu = np.broadcast_to(col_u[:, :, None], (m, d1, d1)).reshape(-1)
        cv = np.broadcast_to(col_v[:, None, :], (m, d1, d1)).reshape(-1)
        rows = np.repeat(np.arange(m, dtype=np.int32), d1 * d1)

        if self.zero_endpoints:
            keep = (cu > 0) & (cu < self._n_full_u - 1) & (cv > 0) & (cv < self._n_full_v - 1)
            rows = rows[keep]
            cu = cu[keep] - 1
            cv = cv[keep] - 1
            vals = vals[keep]

        cols = (cu * self._n_v + cv).astype(np.int32)
        return sp.csr_matrix((vals, (rows, cols)), shape=(m, self._n_xs), dtype=np.float64)

    def integrate_scalar_fn(
        self,
        fn: Callable[[np.ndarray], np.ndarray],
        *,
        quad_order: int | None = None,
    ) -> np.ndarray:
        """Integrate ``b_k = int_Gamma fn(x) * phi_k(x) dS_e`` via 2D tensor-product Gauss-Legendre."""
        q_ord = int(self.degree + 2) if quad_order is None else max(2, int(quad_order))
        gp_ref, gw_ref = np.polynomial.legendre.leggauss(q_ord)
        xi_q = 0.5 * (gp_ref + 1.0)
        wu_q = 0.5 * gw_ref * self._h_u
        wv_q = 0.5 * gw_ref * self._h_v
        phi_q = _eval_ref_lagrange_1d(xi_q, self.degree)  # (q, d+1)

        u_all = (np.arange(self.n_panels_u, dtype=np.float64)[:, None] + xi_q[None, :]) / float(self.n_panels_u)
        v_all = (np.arange(self.n_panels_v, dtype=np.float64)[:, None] + xi_q[None, :]) / float(self.n_panels_v)
        U4 = np.broadcast_to(u_all[:, None, :, None], (self.n_panels_u, self.n_panels_v, q_ord, q_ord))
        V4 = np.broadcast_to(v_all[None, :, None, :], (self.n_panels_u, self.n_panels_v, q_ord, q_ord))
        pts = self.surface.eval_points(U4.ravel(), V4.ravel())
        f_vals = np.asarray(fn(pts), dtype=np.float64).reshape(
            self.n_panels_u, self.n_panels_v, q_ord, q_ord
        )

        # Contract along u-quad and v-quad: (n_pu, n_pv, d+1, d+1)
        W_u = phi_q.T * wu_q[None, :]  # (d+1, q)
        W_v = phi_q.T * wv_q[None, :]  # (d+1, q)
        loc = np.einsum("ai,bj,uvij->uvab", W_u, W_v, f_vals, optimize=True)

        out_full = np.zeros((self._n_full_u, self._n_full_v), dtype=np.float64)
        for eu in range(self.n_panels_u):
            du = self._panel_dofs_u[eu]
            for ev in range(self.n_panels_v):
                dv = self._panel_dofs_v[ev]
                out_full[np.ix_(du, dv)] += loc[eu, ev]
        if self.zero_endpoints:
            return out_full[1:-1, 1:-1].reshape(-1).copy()
        return out_full.reshape(-1)

    def coordinate_rhs(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(b_x1, b_x2, b_x3)`` with ``b_xm[k] = int_Gamma x^m * phi_k(x) dS_e``."""
        return (
            self.integrate_scalar_fn(lambda pts: pts[:, 0]),
            self.integrate_scalar_fn(lambda pts: pts[:, 1]),
            self.integrate_scalar_fn(lambda pts: pts[:, 2]),
        )

    def outward_normal_rhs(
        self,
        normals_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        *,
        quad_order: int | None = None,
    ) -> np.ndarray:
        """Return shape ``(3, N_xs)`` array ``d[m, k] = int_Gamma nu_out_m(x) * phi_k(x) dS_e``."""
        if normals_fn is None:
            nx, ny, nz = self.surface.outward_normal_vec
            return np.vstack([nx * self._b_x, ny * self._b_x, nz * self._b_x]).astype(np.float64)
        return np.vstack(
            [
                self.integrate_scalar_fn(lambda pts, _m=m: np.asarray(normals_fn(pts))[:, _m], quad_order=quad_order)
                for m in range(3)
            ]
        ).astype(np.float64)

    def min_tau_on_supports(
        self,
        tau: float | int | Callable[[np.ndarray], np.ndarray] | Any,
    ) -> np.ndarray:
        """Compute ``min_{x in supp(phi_k)} tau(x)`` purely on the analytical patch ``Gamma``."""
        if isinstance(tau, (int, float, np.floating, np.integer)):
            return np.full(self._n_xs, float(tau), dtype=np.float64)
        if not callable(tau):
            raise TypeError(f"Unsupported tau specification of type {type(tau).__name__}")

        pts_flat = np.ascontiguousarray(self._panel_samples.reshape(-1, 3).T, dtype=np.float64)
        vals = np.asarray(tau(pts_flat), dtype=np.float64).reshape(
            self.n_panels_u, self.n_panels_v, self._n_samp * self._n_samp
        )
        panel_mins = np.min(vals, axis=2)  # (n_pu, n_pv)

        tau_min = np.empty((self._n_u, self._n_v), dtype=np.float64)
        for iu in range(self._n_u):
            pu = self._dof_panels_u[iu]
            for iv in range(self._n_v):
                pv = self._dof_panels_v[iv]
                sub = panel_mins[np.ix_(pu, pv)]
                tau_min[iu, iv] = float(np.min(sub)) if sub.size > 0 else 0.0
        return tau_min.reshape(-1)

    def nodal_tau_values(
        self,
        tau: float | int | Callable[[np.ndarray], np.ndarray] | Any,
    ) -> np.ndarray:
        """Evaluate ``tau(x_k)`` directly at each 3D surface basis node ``x_k``."""
        if isinstance(tau, (int, float, np.floating, np.integer)):
            return np.full(self._n_xs, float(tau), dtype=np.float64)
        if not callable(tau):
            raise TypeError(f"Unsupported tau specification of type {type(tau).__name__}")
        pts_3xN = np.ascontiguousarray(self._dof_coords.T, dtype=np.float64)
        vals = np.asarray(tau(pts_3xN), dtype=np.float64).reshape(-1)
        if vals.size != self._n_xs:
            raise ValueError(f"Expected {self._n_xs} nodal tau values, got shape {vals.shape}.")
        return vals

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "kind": "geometric_lagrange_2d",
            "surface": self.surface.to_dict(),
            "n_panels_u": int(self.n_panels_u),
            "n_panels_v": int(self.n_panels_v),
            "degree": int(self.degree),
            "n_support_samples_per_panel": int(self._n_samp),
        }
        if self.zero_endpoints:
            payload["zero_endpoints"] = True
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GeometricSurfaceBasis:
        if data.get("kind") != "geometric_lagrange_2d":
            raise ValueError(f"Unsupported surface control basis kind {data.get('kind')!r}.")
        return cls(
            surface=PlanarRectPatch.from_dict(data["surface"]),
            n_panels_u=int(data["n_panels_u"]),
            n_panels_v=int(data["n_panels_v"]),
            degree=int(data["degree"]),
            n_support_samples_per_panel=int(data.get("n_support_samples_per_panel", 5)),
            zero_endpoints=bool(data.get("zero_endpoints", False)),
        )


def control_basis_from_dict(data: dict[str, Any]) -> GeometricBoundaryBasis | GeometricSurfaceBasis:
    """Deserialize either a 1D ``GeometricBoundaryBasis`` or 2D ``GeometricSurfaceBasis``."""
    kind = data.get("kind")
    if kind == "geometric_lagrange_1d":
        return GeometricBoundaryBasis.from_dict(data)
    if kind == "geometric_lagrange_2d":
        return GeometricSurfaceBasis.from_dict(data)
    raise ValueError(f"Unsupported control basis kind {kind!r}.")


def _1d_receiver_nodes_weights(n: int, length: float, quadrature: str) -> tuple[np.ndarray, np.ndarray]:
    if n < 2:
        raise ValueError(f"n_receivers per axis must be >= 2, got {n}.")
    L = float(length)
    if quadrature == "trapezoidal":
        u = np.linspace(0.0, 1.0, n, dtype=np.float64)
        w = np.full(n, L / float(n - 1), dtype=np.float64)
        w[0] *= 0.5
        w[-1] *= 0.5
    elif quadrature == "simpson":
        if n < 3 or (n - 1) % 2 != 0:
            raise ValueError(f"Open quadrature='simpson' requires odd n >= 3, got {n}.")
        u = np.linspace(0.0, 1.0, n, dtype=np.float64)
        w = np.empty(n, dtype=np.float64)
        w[0] = 1.0
        w[-1] = 1.0
        w[1:-1:2] = 4.0
        w[2:-2:2] = 2.0
        w *= L / (3.0 * float(n - 1))
    elif quadrature == "midpoint":
        u = (np.arange(n, dtype=np.float64) + 0.5) / float(n)
        w = np.full(n, L / float(n), dtype=np.float64)
    elif quadrature == "gauss_panel":
        if n % 2 != 0:
            raise ValueError(f"quadrature='gauss_panel' requires even n, got {n}.")
        n_p = n // 2
        gp = np.array([0.5 - 0.5 / math.sqrt(3.0), 0.5 + 0.5 / math.sqrt(3.0)], dtype=np.float64)
        u = ((np.arange(n_p, dtype=np.float64)[:, None] + gp[None, :]) / float(n_p)).reshape(-1)
        w = np.full(n, L / float(n), dtype=np.float64)
    else:
        raise ValueError(
            f"Unsupported receiver quadrature {quadrature!r}; "
            f"expected 'simpson', 'trapezoidal', 'midpoint', or 'gauss_panel'."
        )
    return u, w


@dataclass(frozen=True)
class DiscreteReceiverGrid2D:
    """Mesh-independent 2D tensor-product discrete receiver grid on a 3D ``PlanarRectPatch``."""

    surface: PlanarRectPatch
    u_rec: np.ndarray
    v_rec: np.ndarray
    w_u: np.ndarray
    w_v: np.ndarray
    quadrature: str = "trapezoidal"

    def __post_init__(self) -> None:
        u = np.asarray(self.u_rec, dtype=np.float64).reshape(-1)
        v = np.asarray(self.v_rec, dtype=np.float64).reshape(-1)
        wu = np.asarray(self.w_u, dtype=np.float64).reshape(-1)
        wv = np.asarray(self.w_v, dtype=np.float64).reshape(-1)
        if u.size == 0 or u.size != wu.size or v.size == 0 or v.size != wv.size:
            raise ValueError("u_rec/w_u and v_rec/w_v must be non-empty 1D arrays of matching lengths.")
        object.__setattr__(self, "u_rec", u)
        object.__setattr__(self, "v_rec", v)
        object.__setattr__(self, "w_u", wu)
        object.__setattr__(self, "w_v", wv)

    @classmethod
    def uniform(
        cls,
        surface: PlanarRectPatch,
        n_u: int,
        n_v: int,
        quadrature: str = "trapezoidal",
    ) -> DiscreteReceiverGrid2D:
        """Create a uniform 2D tensor-product receiver grid on ``surface``."""
        u, wu = _1d_receiver_nodes_weights(int(n_u), surface.lx, quadrature)
        v, wv = _1d_receiver_nodes_weights(int(n_v), surface.ly, quadrature)
        return cls(surface=surface, u_rec=u, v_rec=v, w_u=wu, w_v=wv, quadrature=quadrature)

    @property
    def n_receivers(self) -> int:
        return int(self.u_rec.size * self.v_rec.size)

    @property
    def shape_2d(self) -> tuple[int, int]:
        return (int(self.u_rec.size), int(self.v_rec.size))

    @property
    def weights(self) -> np.ndarray:
        return np.kron(self.w_u, self.w_v).astype(np.float64)

    @property
    def coords(self) -> np.ndarray:
        """Physical 3D receiver coordinates of shape ``(N_xr, 3)``."""
        UU, VV = np.meshgrid(self.u_rec, self.v_rec, indexing="ij")
        return self.surface.eval_points(UU.ravel(), VV.ravel())

    @property
    def outward_normals(self) -> np.ndarray:
        """Unit outward normals of shape ``(N_xr, 3)`` at receiver locations."""
        UU, VV = np.meshgrid(self.u_rec, self.v_rec, indexing="ij")
        return self.surface.eval_outward_normals(UU.ravel(), VV.ravel())

    def projection_matrix(self, basis: GeometricSurfaceBasis) -> sp.csr_matrix:
        """Build mesh-free quadrature projection ``Q[k, m] = w_m * phi_k(u_m, v_m)`` of shape ``(N_xs, N_xr)``."""
        Phi_u = basis._eval_1d_basis(self.u_rec, basis.n_panels_u, basis._panel_dofs_u, basis._n_full_u)
        Phi_v = basis._eval_1d_basis(self.v_rec, basis.n_panels_v, basis._panel_dofs_v, basis._n_full_v)
        Q_u = (Phi_u.T @ sp.diags(self.w_u, format="csc")).tocsr()
        Q_v = (Phi_v.T @ sp.diags(self.w_v, format="csc")).tocsr()
        return sp.kron(Q_u, Q_v, format="csr").astype(np.float64)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "discrete_receiver_grid_2d",
            "surface": self.surface.to_dict(),
            "u_rec": self.u_rec.tolist(),
            "v_rec": self.v_rec.tolist(),
            "w_u": self.w_u.tolist(),
            "w_v": self.w_v.tolist(),
            "quadrature": self.quadrature,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DiscreteReceiverGrid2D:
        return cls(
            surface=PlanarRectPatch.from_dict(data["surface"]),
            u_rec=np.asarray(data["u_rec"], dtype=np.float64),
            v_rec=np.asarray(data["v_rec"], dtype=np.float64),
            w_u=np.asarray(data["w_u"], dtype=np.float64),
            w_v=np.asarray(data["w_v"], dtype=np.float64),
            quadrature=str(data.get("quadrature", "trapezoidal")),
        )
