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
