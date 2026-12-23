"""Local collar propagator on a truncated mesh Omega_loc covering M(Gamma, r + delta)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import multiprocessing as mp
import os
from typing import Any

from mpi4py import MPI
import numpy as np
from scipy.interpolate import CubicSpline
import scipy.sparse as sp

from bcm.forward import WaveSolverForwardAdapter
from bcm.geometries import create_adapted_rectangle_with_active_top_2d
from bcm.temporal import BSplineBasis
from wave_solver.meshing import (
    BoundaryRefinementSpec,
    MeshBundle,
    create_adapted_gmsh_mesh,
    create_box_with_active_top_3d,
)
from wave_solver.sources import SpatialSourceLike


def create_local_rectangle_collar_mesh(
    *,
    x_bounds_full: tuple[float, float],
    y_bounds_full: tuple[float, float],
    gamma_x: tuple[float, float],
    r: float,
    c_func: SpatialSourceLike = 1.0,
    h_scale: float = 0.10,
    y_loc: float | None = None,
    x_loc: tuple[float, float] | None = None,
    buffer_delta: float | None = None,
    c0_linear: float = 1.0,
    slope_linear: float | None = None,
    c_max_collar: float | None = None,
    h_min: float = 1e-3,
    h_max: float = 1.0,
    comm: MPI.Comm = MPI.COMM_SELF,
    mesh_order: int = 1,
    high_order_optimize: int = 2,
    h_gamma: float | None = None,
    transition_width: float = 0.35,
    boundary_refinement: BoundaryRefinementSpec | None = None,
    require_truncated: bool = True,
) -> MeshBundle:
    """Create an independent truncated local collar mesh ``Omega_loc`` covering ``M(Gamma, r + delta)``.

    Never queries ``c_func`` outside ``Omega_loc``. When ``y_loc`` is omitted, computes a safe
    bottom truncation strictly below ``M(Gamma, r + delta)`` using either the exact linear-depth
    travel-time formula (when ``slope_linear`` is provided) or ``c_max_collar * (r + delta)``.
    Side walls preserve the physical domain walls ``x_bounds_full`` whenever they lie within
    causal reach of ``Gamma`` over duration ``r + delta``, and may be truncated otherwise.
    """
    x0_f, x1_f = float(x_bounds_full[0]), float(x_bounds_full[1])
    y0_f, y1_f = float(y_bounds_full[0]), float(y_bounds_full[1])
    gx0, gx1 = float(gamma_x[0]), float(gamma_x[1])
    r_val = float(r)
    if r_val <= 0.0:
        raise ValueError(f"r must be positive, got {r}.")

    delta = max(0.15, 4.0 * float(h_scale)) if buffer_delta is None else float(buffer_delta)
    if delta < 0.0:
        raise ValueError(f"buffer_delta must be non-negative, got {buffer_delta}.")
    r_eff = r_val + delta

    if y_loc is None:
        if slope_linear is not None:
            a = float(slope_linear)
            c0_f = float(c0_linear)
            depth_eff = (c0_f / a) * (math.exp(a * r_eff) - 1.0) if a > 0.0 else c0_f * r_eff
        elif c_max_collar is not None:
            depth_eff = float(c_max_collar) * r_eff
        elif isinstance(c_func, (int, float, np.floating, np.integer)):
            depth_eff = float(c_func) * r_eff
        else:
            raise ValueError(
                "Provide y_loc, slope_linear, or c_max_collar when c_func is a general callable."
            )
        y_loc_val = max(y0_f, y1_f - depth_eff)
    else:
        y_loc_val = float(y_loc)

    if y_loc_val >= y1_f:
        raise ValueError(f"Local bottom y_loc={y_loc_val} must be strictly below y_top={y1_f}.")
    if require_truncated and y_loc_val <= y0_f + 1e-12:
        raise ValueError(
            f"Computed y_loc={y_loc_val:.4f} reached full-domain bottom y0={y0_f:.4f}; "
            f"reduce buffer_delta or pass y_loc explicitly (or set require_truncated=False)."
        )

    if x_loc is None:
        if slope_linear is not None:
            a = float(slope_linear)
            c0_f = float(c0_linear)
            lat_reach = (c0_f / a) * math.sinh(a * r_eff) if a > 0.0 else c0_f * r_eff
        elif c_max_collar is not None:
            lat_reach = float(c_max_collar) * r_eff
        elif isinstance(c_func, (int, float, np.floating, np.integer)):
            lat_reach = float(c_func) * r_eff
        else:
            lat_reach = float("inf")
        xl0 = max(x0_f, gx0 - lat_reach)
        xl1 = min(x1_f, gx1 + lat_reach)
    else:
        xl0, xl1 = float(x_loc[0]), float(x_loc[1])

    return create_adapted_rectangle_with_active_top_2d(
        x_bounds=(xl0, xl1),
        y_bounds=(y_loc_val, y1_f),
        gamma_x=(gx0, gx1),
        c_func=c_func,
        h_scale=h_scale,
        h_min=h_min,
        h_max=h_max,
        comm=comm,
        mesh_order=mesh_order,
        high_order_optimize=high_order_optimize,
        h_gamma=h_gamma,
        transition_width=transition_width,
        boundary_refinement=boundary_refinement,
    )


def create_local_annulus_collar_mesh(
    *,
    radius_outer: float = 1.0,
    r: float = 0.35,
    center: tuple[float, float] = (0.0, 0.0),
    c_func: SpatialSourceLike = 1.0,
    h_scale: float = 0.12,
    radius_inner: float | None = None,
    buffer_delta: float | None = None,
    c_max_collar: float | None = None,
    h_min: float = 1e-3,
    h_max: float = 1.0,
    comm: MPI.Comm = MPI.COMM_SELF,
    mesh_order: int = 2,
    high_order_optimize: int = 2,
    boundary_refinement: BoundaryRefinementSpec | None = None,
) -> MeshBundle:
    """Create an independent curved 2D annular collar mesh ``{R_in <= rho <= R_out}`` with an invisible core hole.

    Never queries ``c_func`` inside the excluded inner core ``rho < R_in``.
    Boundary facet tags:
        1: outer active circle ``rho = radius_outer``
        2: inner artificial boundary ``rho = radius_inner`` (homogeneous Neumann BCs)
    """
    R_out = float(radius_outer)
    r_val = float(r)
    if R_out <= 0.0 or r_val <= 0.0:
        raise ValueError(f"radius_outer and r must be positive, got {radius_outer}, {r}.")

    delta = max(0.12, 3.0 * float(h_scale)) if buffer_delta is None else float(buffer_delta)
    if delta < 0.0:
        raise ValueError(f"buffer_delta must be non-negative, got {buffer_delta}.")

    if radius_inner is None:
        if c_max_collar is not None:
            c_hi = float(c_max_collar)
        elif isinstance(c_func, (int, float, np.floating, np.integer)):
            c_hi = float(c_func)
        else:
            raise ValueError(
                "Provide radius_inner or c_max_collar when c_func is a general callable."
            )
        R_in = R_out - c_hi * (r_val + delta)
    else:
        R_in = float(radius_inner)

    if not (0.0 < R_in < R_out):
        raise ValueError(
            f"Require 0 < radius_inner < radius_outer ({R_out}), got radius_inner={R_in:.4f}."
        )

    cx, cy = float(center[0]), float(center[1])

    def _geom(gmsh: Any) -> None:
        occ = gmsh.model.occ
        d_out = occ.addDisk(cx, cy, 0.0, R_out, R_out)
        d_in = occ.addDisk(cx, cy, 0.0, R_in, R_in)
        out_dimtags, _ = occ.cut([(2, d_out)], [(2, d_in)])
        occ.synchronize()

        surfs = [tag for dim, tag in out_dimtags if dim == 2]
        gmsh.model.addPhysicalGroup(2, surfs, tag=1, name="annular_collar")

        boundaries = gmsh.model.getBoundary(out_dimtags, oriented=False)
        outer_curves: list[int] = []
        inner_curves: list[int] = []
        for dim, tag in boundaries:
            if dim != 1:
                continue
            xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(dim, tag)
            r_est = 0.25 * ((xmax - xmin) + (ymax - ymin))
            if abs(r_est - R_out) <= abs(r_est - R_in):
                outer_curves.append(tag)
            else:
                inner_curves.append(tag)
        gmsh.model.addPhysicalGroup(1, outer_curves, tag=1, name="active_outer_circle")
        gmsh.model.addPhysicalGroup(1, inner_curves, tag=2, name="artificial_inner_circle")

    return create_adapted_gmsh_mesh(
        geometry_fn=_geom,
        c_func=c_func,
        gdim=2,
        h_scale=h_scale,
        h_min=h_min,
        h_max=h_max,
        comm=comm,
        model_name="local_annulus_collar_2d",
        mesh_order=mesh_order,
        high_order_optimize=high_order_optimize,
        boundary_refinement=boundary_refinement,
    )


def create_local_box_collar_mesh_3d(
    *,
    x_bounds_full: tuple[float, float],
    y_bounds_full: tuple[float, float],
    z_bounds_full: tuple[float, float],
    gamma_x: tuple[float, float],
    gamma_y: tuple[float, float],
    r: float,
    c_func: SpatialSourceLike = 1.0,
    cell_type: str = "hex",
    n: tuple[int, int, int] = (20, 20, 8),
    h_scale: float = 0.22,
    z_loc: float | None = None,
    x_loc: tuple[float, float] | None = None,
    y_loc: tuple[float, float] | None = None,
    buffer_delta: float | None = None,
    c0_linear: float = 1.0,
    slope_linear: float | None = None,
    c_max_collar: float | None = None,
    h_min: float = 5e-3,
    h_max: float = 1.0,
    comm: MPI.Comm = MPI.COMM_SELF,
    mesh_order: int = 1,
    boundary_refinement: BoundaryRefinementSpec | None = None,
    require_truncated: bool = True,
) -> MeshBundle:
    """Create an independent truncated 3D local collar box ``Omega_loc`` covering ``M(Gamma, r + delta)``."""
    x0_f, x1_f = float(x_bounds_full[0]), float(x_bounds_full[1])
    y0_f, y1_f = float(y_bounds_full[0]), float(y_bounds_full[1])
    z0_f, z1_f = float(z_bounds_full[0]), float(z_bounds_full[1])
    gx0, gx1 = float(gamma_x[0]), float(gamma_x[1])
    gy0, gy1 = float(gamma_y[0]), float(gamma_y[1])
    r_val = float(r)
    if r_val <= 0.0:
        raise ValueError(f"r must be positive, got {r}.")

    if buffer_delta is None:
        delta = 0.15 if cell_type.strip().lower() == "hex" else max(0.15, 1.5 * float(h_scale))
    else:
        delta = float(buffer_delta)
    r_eff = r_val + delta

    if z_loc is None:
        if slope_linear is not None:
            a = float(slope_linear)
            c0_f = float(c0_linear)
            depth_eff = (c0_f / a) * (math.exp(a * r_eff) - 1.0) if a > 0.0 else c0_f * r_eff
        elif c_max_collar is not None:
            depth_eff = float(c_max_collar) * r_eff
        elif isinstance(c_func, (int, float, np.floating, np.integer)):
            depth_eff = float(c_func) * r_eff
        else:
            raise ValueError("Provide z_loc, slope_linear, or c_max_collar for general callable c_func.")
        z_loc_val = max(z0_f, z1_f - depth_eff)
    else:
        z_loc_val = float(z_loc)

    if z_loc_val >= z1_f:
        raise ValueError(f"Local bottom z_loc={z_loc_val} must be strictly below z_top={z1_f}.")
    if require_truncated and z_loc_val <= z0_f + 1e-12:
        raise ValueError(
            f"Computed z_loc={z_loc_val:.4f} reached full-domain bottom z0={z0_f:.4f}; "
            f"reduce buffer_delta or pass z_loc explicitly (or set require_truncated=False)."
        )

    def _lat_bounds(
        full_b: tuple[float, float], gam_b: tuple[float, float], override: tuple[float, float] | None
    ) -> tuple[float, float]:
        if override is not None:
            return (float(override[0]), float(override[1]))
        if slope_linear is not None:
            a = float(slope_linear)
            c0_f = float(c0_linear)
            reach = (c0_f / a) * math.sinh(a * r_eff) if a > 0.0 else c0_f * r_eff
        elif c_max_collar is not None:
            reach = float(c_max_collar) * r_eff
        elif isinstance(c_func, (int, float, np.floating, np.integer)):
            reach = float(c_func) * r_eff
        else:
            reach = float("inf")
        return (max(full_b[0], gam_b[0] - reach), min(full_b[1], gam_b[1] + reach))

    xl = _lat_bounds((x0_f, x1_f), (gx0, gx1), x_loc)
    yl = _lat_bounds((y0_f, y1_f), (gy0, gy1), y_loc)

    return create_box_with_active_top_3d(
        x_bounds=xl,
        y_bounds=yl,
        z_bounds=(z_loc_val, z1_f),
        gamma_x=(gx0, gx1),
        gamma_y=(gy0, gy1),
        cell_type=cell_type,
        n=n,
        c_func=c_func,
        h_scale=h_scale,
        h_min=h_min,
        h_max=h_max,
        comm=comm,
        mesh_order=mesh_order,
        boundary_refinement=boundary_refinement,
    )


@dataclass
class LocalCollarPropagator:
    """Precomputed local collar wave responses ``U_loc[j, m, k] = u^{phi_{0, j}}(m * dt_s, p_k)``.

    Evaluates ``u^h(tau, p_k)`` for any collar control ``h`` supported in ``[tau - r, tau]`` via
    a single linear contraction with zero additional FEM solves.
    """

    U_loc: np.ndarray
    dt_s: float
    r: float
    basis_degree: int
    times: np.ndarray

    @property
    def n_xs(self) -> int:
        return int(self.U_loc.shape[0])

    @property
    def n_r(self) -> int:
        return int(self.U_loc.shape[1]) - 1

    @property
    def n_points(self) -> int:
        return int(self.U_loc.shape[2])

    @classmethod
    def precompute(
        cls,
        adapter_loc: WaveSolverForwardAdapter,
        C_loc: sp.spmatrix,
        E_collar_loc: sp.spmatrix,
        basis: BSplineBasis,
        r: float,
        *,
        time_resampling: str = "auto",
        source_indices: Sequence[int] | np.ndarray | None = None,
    ) -> LocalCollarPropagator:
        """Precompute ``U_loc[j, m, k]`` for ``j = 0..N_xs-1`` (or ``source_indices``) and ``m = 0..N_r`` on ``Omega_loc``.

        Uses ``adapter_loc``'s assembled solver and time stepper for short duration ``N_r * dt_s``
        (with ``N_r = ceil(r / dt_s)``), where ``C_loc`` has shape ``(N_xs, N_fem_loc)`` and
        ``E_collar_loc`` has shape ``(N_p, N_fem_loc)``.
        """
        from petsc4py import PETSc

        if adapter_loc.bc_type != "neumann":
            raise RuntimeError(
                f"LocalCollarPropagator requires bc_type='neumann', got {adapter_loc.bc_type!r}."
            )
        if time_resampling not in ("auto", "exact_substeps", "cubic_spline"):
            raise ValueError(
                f"Unsupported time_resampling {time_resampling!r}; "
                f"expected 'auto', 'exact_substeps', or 'cubic_spline'."
            )

        r_val = float(r)
        if r_val <= 0.0:
            raise ValueError(f"Collar radius r must be positive, got {r}.")

        dt_s = float(basis.dt_s)
        n_r = max(1, int(math.ceil(r_val / dt_s - 1e-12)))
        times = np.arange(n_r + 1, dtype=np.float64) * dt_s

        C_csr = C_loc.tocsr()
        E_csr = E_collar_loc.tocsr()
        n_xs = int(C_csr.shape[0])
        n_p = int(E_csr.shape[0])
        if C_csr.shape[1] != E_csr.shape[1]:
            raise ValueError(
                f"C_loc column count ({C_csr.shape[1]}) must match E_collar_loc ({E_csr.shape[1]})."
            )

        if source_indices is None:
            j_list = list(range(n_xs))
        else:
            j_list = [int(j) for j in source_indices]

        dt_fem = float(adapter_loc.solver.time_config.dt)
        ratio = dt_s / dt_fem
        cand = round(ratio)
        exact_sub = int(cand) if (cand >= 1 and abs(cand * dt_fem - dt_s) <= 1e-9 * dt_s) else None
        if time_resampling == "exact_substeps" and exact_sub is None:
            raise ValueError(
                f"time_resampling='exact_substeps' requires dt_s={dt_s:.6g} to be an integer "
                f"multiple of dt_fem={dt_fem:.6g} (ratio={ratio:.6f})."
            )
        use_exact = (time_resampling == "exact_substeps") or (
            time_resampling == "auto" and exact_sub is not None
        )

        psi_0 = basis.eval_psi0
        t_cut = float(basis.support_end_psi0)
        is_mpi = adapter_loc._is_parallel_comm
        U_loc = np.zeros((len(j_list), n_r + 1, n_p), dtype=np.float64)

        for out_idx, j in enumerate(j_list):
            row = C_csr.getrow(j)
            nz_idx = row.indices.astype(np.int64, copy=False)
            nz_vals = row.data.astype(np.float64, copy=False)

            def _rhs_fn(
                t_val: float,
                out_vec: Any,
                _nz_idx: np.ndarray = nz_idx,
                _nz_vals: np.ndarray = nz_vals,
            ) -> bool:
                if t_val <= 0.0 or t_val >= t_cut:
                    return False
                scale = float(psi_0(t_val))
                if scale == 0.0 or _nz_idx.size == 0:
                    return False
                with out_vec.localForm() as loc:
                    loc.set(0.0)
                    loc.array[_nz_idx] = scale * _nz_vals
                if is_mpi:
                    out_vec.ghostUpdate(
                        addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD
                    )
                return True

            if use_exact:
                assert exact_sub is not None
                n_steps = n_r * exact_sub
                snap_j = np.zeros((n_r + 1, n_p), dtype=np.float64)
                recorded = 0

                def _on_rec_exact(
                    rec_idx: int,
                    _t_val: float,
                    u_owned: np.ndarray,
                    _buf: np.ndarray = snap_j,
                ) -> None:
                    nonlocal recorded
                    _buf[rec_idx, :] = E_csr @ u_owned
                    recorded += 1

                adapter_loc.solver.solve_with_rhs_callable(
                    rhs_fn=_rhs_fn,
                    n_steps=n_steps,
                    record_every=exact_sub,
                    on_record=_on_rec_exact,
                    return_final_u=False,
                    zero_initial_conditions=True,
                )
                if recorded != n_r + 1:
                    raise RuntimeError(f"Expected {n_r + 1} local snapshots, got {recorded}.")
                snap_j[0, :] = 0.0
                U_loc[out_idx, :, :] = snap_j
            else:
                t_end_req = float(times[-1])
                n_steps_sim = max(2, int(math.ceil(t_end_req / dt_fem - 1e-12)))
                if n_steps_sim * dt_fem < t_end_req - 1e-12:
                    n_steps_sim += 1
                sim_stride = max(1, int(math.floor(dt_s / (2.0 * dt_fem))))
                rem = n_steps_sim % sim_stride
                if rem != 0:
                    n_steps_sim += sim_stride - rem
                n_sim_rec = (n_steps_sim // sim_stride) + 1
                t_sim = np.empty(n_sim_rec, dtype=np.float64)
                y_sim = np.empty((n_sim_rec, n_p), dtype=np.float64)
                recorded = 0

                def _on_rec_spline(
                    rec_idx: int,
                    t_val: float,
                    u_owned: np.ndarray,
                    _t_buf: np.ndarray = t_sim,
                    _y_buf: np.ndarray = y_sim,
                ) -> None:
                    nonlocal recorded
                    _t_buf[rec_idx] = float(t_val)
                    _y_buf[rec_idx, :] = E_csr @ u_owned
                    recorded += 1

                adapter_loc.solver.solve_with_rhs_callable(
                    rhs_fn=_rhs_fn,
                    n_steps=n_steps_sim,
                    record_every=sim_stride,
                    on_record=_on_rec_spline,
                    return_final_u=False,
                    zero_initial_conditions=True,
                )
                t_sim = t_sim[:recorded]
                y_sim = y_sim[:recorded]
                y_sim[0, :] = 0.0
                cs = CubicSpline(t_sim, y_sim, axis=0, bc_type=("clamped", "not-a-knot"))
                snap_j = np.asarray(cs(times), dtype=np.float64)
                snap_j[0, :] = 0.0
                U_loc[out_idx, :, :] = snap_j

        return cls(
            U_loc=U_loc,
            dt_s=dt_s,
            r=r_val,
            basis_degree=int(basis.degree),
            times=times,
        )

    @classmethod
    def precompute_parallel(
        cls,
        worker_factory: Callable[[], tuple[WaveSolverForwardAdapter, sp.spmatrix, sp.spmatrix]],
        basis: BSplineBasis,
        r: float,
        *,
        n_workers: int = 1,
        time_resampling: str = "auto",
    ) -> LocalCollarPropagator:
        """Precompute ``LocalCollarPropagator`` across ``n_workers`` single-core ``spawn`` processes.

        Parameters
        ----------
        worker_factory:
            Picklable zero-argument callable returning ``(adapter_loc, C_loc, E_collar_loc)``
            constructed on ``MPI.COMM_SELF`` (one instance per worker process).
        basis:
            Temporal B-spline basis (defines ``dt_s``, ``degree``, and ``eval_psi0``).
        r:
            Collar radius.
        n_workers:
            Number of parallel worker processes (``<= 1`` runs in-process).
        time_resampling:
            Forwarded to ``precompute``.
        """
        n_w = max(1, int(n_workers))
        if n_w == 1:
            ad, C_loc, E_loc = worker_factory()
            try:
                return cls.precompute(ad, C_loc, E_loc, basis, r, time_resampling=time_resampling)
            finally:
                ad.close()

        # Probe n_xs and n_p once on parent or directly via first worker? Lightweight probe:
        ad0, C0, E0 = worker_factory()
        try:
            n_xs = int(C0.shape[0])
            n_p = int(E0.shape[0])
        finally:
            ad0.close()

        n_w = min(n_w, n_xs)
        chunks = [chunk.tolist() for chunk in np.array_split(np.arange(n_xs, dtype=np.int64), n_w) if chunk.size > 0]
        dt_s = float(basis.dt_s)
        r_val = float(r)
        n_r = max(1, int(math.ceil(r_val / dt_s - 1e-12)))
        times = np.arange(n_r + 1, dtype=np.float64) * dt_s

        ctx = mp.get_context("spawn")
        tasks = [(worker_factory, basis, r_val, ch, time_resampling) for ch in chunks]
        U_loc = np.zeros((n_xs, n_r + 1, n_p), dtype=np.float64)
        pool = ctx.Pool(processes=len(chunks), initializer=_local_worker_init)
        try:
            for ch, U_part in pool.map(_local_precompute_chunk, tasks):
                U_loc[ch, :, :] = U_part
        finally:
            pool.close()
            pool.join()

        return cls(
            U_loc=U_loc,
            dt_s=dt_s,
            r=r_val,
            basis_degree=int(basis.degree),
            times=times,
        )

    def evaluate(
        self,
        h_coeffs: np.ndarray,
        tau: float,
        *,
        basis: BSplineBasis | None = None,
        zero_tol: float = 0.0,
    ) -> np.ndarray:
        """Evaluate ``u^h(tau, p_k)`` for collar control(s) ``h`` supported in ``[tau - r, tau]``.

        Parameters
        ----------
        h_coeffs:
            Control coefficients of shape ``(n_ts_tau, N_xs)``, flat ``(n_ts_tau * N_xs,)``,
            or batched ``(n_ts_tau, N_xs, n_batch)`` / ``(n_ts_tau * N_xs, n_batch)``.
        tau:
            Evaluation horizon (must be an integer multiple of ``self.dt_s``).
        basis:
            Optional ``BSplineBasis`` at horizon ``tau`` (used to infer ``n_ts_tau`` for flat inputs).
        zero_tol:
            Threshold below which control coefficients outside ``[tau - r, tau]`` are ignored.

        Returns
        -------
        np.ndarray
            Shape ``(N_p,)`` for a single control or ``(n_batch, N_p)`` for batched controls.
        """
        tau_val = float(tau)
        n_tau = round(tau_val / self.dt_s)
        if abs(n_tau * self.dt_s - tau_val) > 1e-9 * max(1.0, tau_val):
            raise ValueError(
                f"tau={tau} must be an integer multiple of dt_s={self.dt_s}."
            )

        arr = np.asarray(h_coeffs, dtype=np.float64)
        n_xs = self.n_xs
        is_batched = False

        if arr.ndim == 1:
            if arr.size % n_xs != 0:
                raise ValueError(
                    f"Flat h_coeffs length {arr.size} is not divisible by n_xs={n_xs}."
                )
            n_ts = arr.size // n_xs
            if basis is not None and basis.n_ts != n_ts:
                raise ValueError(f"h_coeffs implies n_ts={n_ts}, but basis.n_ts={basis.n_ts}.")
            H = arr.reshape(n_ts, n_xs)
        elif arr.ndim == 2:
            if basis is not None and arr.shape[0] == basis.n_ts * n_xs:
                is_batched = True
                H = arr.reshape(basis.n_ts, n_xs, arr.shape[1])
            elif arr.shape[1] == n_xs:
                H = arr
            elif arr.shape[0] % n_xs == 0:
                is_batched = True
                H = arr.reshape(arr.shape[0] // n_xs, n_xs, arr.shape[1])
            else:
                raise ValueError(
                    f"Cannot interpret 2D h_coeffs of shape {arr.shape} with n_xs={n_xs}."
                )
        elif arr.ndim == 3:
            if arr.shape[1] != n_xs:
                raise ValueError(
                    f"Expected 3D h_coeffs of shape (n_ts, {n_xs}, n_batch), got {arr.shape}."
                )
            is_batched = True
            H = arr
        else:
            raise ValueError(f"Expected 1D, 2D, or 3D h_coeffs, got ndim={arr.ndim}.")

        n_ts = int(H.shape[0])
        lags = n_tau - np.arange(n_ts, dtype=np.int64)
        valid_mask = (lags >= 0) & (lags <= self.n_r)

        if np.any(~valid_mask):
            bad_rows = H[~valid_mask]
            max_bad = float(np.max(np.abs(bad_rows))) if bad_rows.size > 0 else 0.0
            if max_bad > float(zero_tol):
                raise ValueError(
                    f"h_coeffs has nonzero entries (max={max_bad:.3e}) outside the local collar "
                    f"window [tau - N_r*dt_s, tau] (lags must be in [0, {self.n_r}])."
                )

        active_i = np.flatnonzero(valid_mask)
        if active_i.size == 0:
            if is_batched:
                return np.zeros((H.shape[2], self.n_points), dtype=np.float64)
            return np.zeros(self.n_points, dtype=np.float64)

        active_lags = lags[active_i]
        # U_aligned[i_loc, j, k] = U_loc[j, lag(i_loc), k]
        U_aligned = np.swapaxes(self.U_loc[:, active_lags, :], 0, 1)  # (n_act_t, n_xs, n_p)

        if is_batched:
            return np.einsum("ijb,ijk->bk", H[active_i, :, :], U_aligned, optimize=True)
        return np.einsum("ij,ijk->k", H[active_i, :], U_aligned, optimize=True)


def _local_worker_init() -> None:
    """Keep local collar precomputation workers single-threaded to avoid OpenBLAS/OMP contention."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"


def _local_precompute_chunk(
    task: tuple[
        Callable[[], tuple[WaveSolverForwardAdapter, sp.spmatrix, sp.spmatrix]],
        BSplineBasis,
        float,
        list[int],
        str,
    ],
) -> tuple[list[int], np.ndarray]:
    worker_factory, basis, r_val, chunk, time_resampling = task
    ad, C_loc, E_loc = worker_factory()
    try:
        part = LocalCollarPropagator.precompute(
            ad,
            C_loc,
            E_loc,
            basis,
            r_val,
            time_resampling=time_resampling,
            source_indices=chunk,
        )
        return chunk, part.U_loc
    finally:
        ad.close()
