"""Solver-agnostic forward recording interface, discrete receiver acquisition, and HDF5/NPZ archiving."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import concurrent.futures
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import time
from typing import Any, Literal, Protocol
import warnings

import numpy as np
from scipy.interpolate import CubicSpline
import scipy.sparse as sp

from bcm.boundary_basis import (
    DiscreteReceiverArray,
    DiscreteReceiverGrid2D,
    GeometricBoundaryBasis,
    GeometricSurfaceBasis,
    control_basis_from_dict,
)
from bcm.spatial import (
    BoundaryControlSpace,
    ConsistentBoundaryFluxOperator,
    GeometricAcquisitionSpace,
    assemble_dirichlet_consistent_flux_operator,
    assemble_dirichlet_direct_flux_matrix,
    assemble_dirichlet_discrete_receiver_weights,
    assemble_dirichlet_prolongation,
    assemble_dirichlet_receiver_weights,
    assemble_normal_flux_operator,
)
from bcm.temporal import BSplineBasis, RecordingGrid


def _warn_dton_temporal_guardrails(
    basis: BSplineBasis | None,
    time_config: Any,
    solver_config: Any,
    bc_type: str,
    *,
    dt_s_fallback: float | None = None,
    stacklevel: int = 3,
) -> None:
    """Emit non-fatal UserWarnings for under-resolved consistent-mass D-to-N temporal configs."""
    if bc_type != "dirichlet" or bool(getattr(solver_config, "mass_lumping", False)):
        return

    dt_fem = float(time_config.dt)
    dt_s = float(basis.dt_s) if basis is not None else float(dt_s_fallback or 0.0)
    if dt_fem <= 0.0 or dt_s <= 0.0:
        return

    sub_per_knot = dt_s / dt_fem
    is_non_commensurate = abs(round(sub_per_knot) * dt_fem - dt_s) > 1e-9 * dt_s
    dir_method = str(getattr(solver_config, "dirichlet_method", "lifting"))
    method = str(getattr(time_config, "method", "newmark"))
    beta = float(getattr(time_config, "beta", 0.25))

    if dir_method == "lifting":
        if basis is not None and int(basis.degree) < 4:
            warnings.warn(
                f"Consistent-mass D-to-N lifting with B-spline degree={basis.degree} (< 4) "
                "excites P2/P3 optical-branch flux ringing from piecewise-linear/discontinuous "
                "psi_0''; recommend BSplineBasis(..., degree=4) or degree=5.",
                UserWarning,
                stacklevel=stacklevel,
            )
        if basis is not None and int(basis.degree) == 3 and is_non_commensurate:
            warnings.warn(
                f"Non-commensurate consistent-mass D-to-N lifting (dt_s/dt_fem={sub_per_knot:.4f}) "
                "with cubic B-splines (degree=3) causes an indefinite K_tilde floor (~1e-4) from "
                "psi_0'' slope discontinuities across spline knots; recommend degree=4 or 5.",
                UserWarning,
                stacklevel=stacklevel,
            )
        if method == "newmark" and (beta == 0.5 or sub_per_knot < 20.0):
            warnings.warn(
                f"2nd-order Newmark (beta={beta}, dt_s/dt_fem={sub_per_knot:.2f}) under-resolves "
                "consistent-mass D-to-N lifting; recommend TimeStepperConfig.suzuki4 "
                "(dt <= dt_s / 10 for degree=5, dt_s / 12 for degree=4) or "
                "TimeStepperConfig.yoshida6.",
                UserWarning,
                stacklevel=stacklevel,
            )
    elif method == "newmark" and beta == 0.5:
        warnings.warn(
            f"Newmark beta=0.5 (dt_s/dt_fem={sub_per_knot:.2f}) introduces elevated phase "
            "dispersion over [0, 2T] for D-to-N Nitsche; recommend "
            "TimeStepperConfig.average_acceleration (beta=0.25) or TimeStepperConfig.suzuki4.",
            UserWarning,
            stacklevel=stacklevel,
        )


class ForwardRunnerProtocol(Protocol):
    """Solver-agnostic contract for recording boundary Dirichlet traces on ``[0, 2T]``."""

    def record_source(
        self,
        g_j: np.ndarray | sp.csr_matrix,
        psi_0: Callable[[float], float],
        grid: RecordingGrid,
        C: sp.csr_matrix,
        support_end: float | None = None,
    ) -> np.ndarray:
        """Solve with Neumann load ``psi_0(t) * g_j`` and return ``D[:, j, :]`` of shape ``(N_xs, N_tr)``."""
        ...


class WaveSolverForwardAdapter:
    """Adapter connecting ``wave_solver.WaveSolver`` to the BC forward contract.

    Reuses the pre-assembled and pre-factorized ``WaveSolver`` across all spatial basis
    functions ``j = 0, ..., N_xs - 1``, supports both non-commensurate ``dt_fem`` via causal
    cubic spline resampling and exact integer substeps, enforces ``float64`` throughout, and
    evaluates receiver operators only at recorded time steps.
    """

    def __init__(self, solver: Any) -> None:
        from petsc4py import PETSc

        if np.dtype(PETSc.ScalarType) != np.dtype(np.float64):
            raise RuntimeError(
                f"BC solver requires float64 PETSc scalars, got {PETSc.ScalarType!r}."
            )
        self.solver = solver
        if not self.solver._assembled:
            self.solver.assemble()
        self._is_parallel_comm = self.solver.problem.mesh.comm.size > 1
        self.W_dnu: sp.csr_matrix | None = None
        self.P_dirichlet: sp.csr_matrix | None = None
        self.Phi_R_dirichlet: np.ndarray | None = None
        self.dirichlet_flux_mode: str = "variational"
        self.E_dnu_gamma: sp.csr_matrix | None = None
        self.E_dnu_R: sp.csr_matrix | None = None
        self.consistent_flux_gamma: ConsistentBoundaryFluxOperator | None = None
        self.consistent_flux_R: ConsistentBoundaryFluxOperator | None = None
        self.W_R_dirichlet_discrete: np.ndarray | None = None

    @property
    def bc_type(self) -> str:
        """Boundary condition mode of the wrapped ``WaveSolver`` (``'neumann'`` or ``'dirichlet'``)."""
        return str(self.solver.problem.bc_type)

    @property
    def dirichlet_method(self) -> str:
        """Dirichlet enforcement method of the wrapped ``WaveSolver`` (``'lifting'`` or ``'nitsche'``)."""
        return str(self.solver.solver_config.dirichlet_method)

    def _make_dirichlet_control_rhs(
        self,
        F_mat: np.ndarray,
        P_csr: sp.csr_matrix,
        basis: BSplineBasis,
    ) -> Callable[[float, Any], bool]:
        """Build the per-step RHS callable for a Dirichlet control ``f = sum F_{i,j} psi_i phi_j``."""
        if self.dirichlet_method == "nitsche":
            ops = self.solver.nitsche_ops
            if ops is None:
                raise RuntimeError("WaveSolver has no assembled nitsche_ops.")
            L_B = ops.L_B
            n_owned = int(
                self.solver.V.dofmap.index_map.size_local * self.solver.V.dofmap.index_map_bs
            )

            def _rhs_fn_nitsche(t_val: float, out_vec: Any) -> bool:
                idx0, vals0 = basis.eval_active(t_val)
                if idx0.size == 0:
                    return False
                u_B_t = P_csr @ (vals0 @ F_mat[idx0, :])
                rhs_arr = L_B @ u_B_t
                with out_vec.localForm() as loc:
                    loc.array[:n_owned] = rhs_arr
                return True

            return _rhs_fn_nitsche

        blk = self.solver.dirichlet_blocks
        if blk is None:
            raise RuntimeError("WaveSolver has no assembled dirichlet_blocks.")
        I_dofs = blk.interior_dofs
        n_I = int(I_dofs.size)
        K_IB = blk.K_IB
        M_IB = blk.M_IB

        def _rhs_fn_lifting(t_val: float, out_vec: Any) -> bool:
            idx0, vals0 = basis.eval_active(t_val)
            idx2, vals2 = basis.eval_active_d2(t_val)
            if idx0.size == 0 and idx2.size == 0:
                return False
            f_I = np.zeros(n_I, dtype=np.float64)
            if idx0.size > 0:
                u_B_t = P_csr @ (vals0 @ F_mat[idx0, :])
                f_I -= K_IB @ u_B_t
            if idx2.size > 0 and M_IB is not None:
                a_B_t = P_csr @ (vals2 @ F_mat[idx2, :])
                f_I -= M_IB @ a_B_t
            with out_vec.localForm() as loc:
                loc.set(0.0)
                loc.array[I_dofs] = f_I
            return True

        return _rhs_fn_lifting

    def close(self) -> None:
        """Destroy underlying PETSc resources held by the wrapped ``WaveSolver``."""
        self.solver.destroy()

    def __enter__(self) -> WaveSolverForwardAdapter:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _exact_substeps_if_commensurate(self, grid: RecordingGrid) -> int | None:
        dt_fem = float(self.solver.time_config.dt)
        ratio = grid.dt_r / dt_fem
        substeps = round(ratio)
        if substeps >= 1 and abs(substeps * dt_fem - grid.dt_r) <= 1e-9 * grid.dt_r:
            return int(substeps)
        return None

    def _substeps_per_record(self, grid: RecordingGrid) -> int:
        sub = self._exact_substeps_if_commensurate(grid)
        if sub is None:
            dt_fem = float(self.solver.time_config.dt)
            ratio = grid.dt_r / dt_fem
            raise ValueError(
                f"Recording interval dt_r={grid.dt_r:.6g} must be an integer multiple of "
                f"solver dt_fem={dt_fem:.6g} (got ratio {ratio:.6f}). "
                f"Use time_resampling='cubic_spline' or 'auto' for non-commensurate dt_fem."
            )
        return sub

    def record_source(
        self,
        g_j: np.ndarray | sp.csr_matrix,
        psi_0: Callable[[float], float],
        grid: RecordingGrid,
        C: sp.csr_matrix,
        support_end: float | None = None,
        *,
        time_resampling: str = "auto",
        E_rec: sp.csr_matrix | None = None,
        Q_rec: sp.csr_matrix | None = None,
        return_raw_receivers: bool = False,
        W_dnu: np.ndarray | sp.csr_matrix | None = None,
        return_normal_trace: bool = False,
    ) -> np.ndarray | tuple[Any, ...]:
        """Run one forward solve for spatial source load ``g_j``.

        Returns ``D[:, j, :]`` of shape ``(N_xs, N_tr)``, optionally paired with raw receiver
        traces ``U_rec[:, j, :]`` (when ``return_raw_receivers=True``) and/or scalar normal-flux
        traces ``S_normal[:, j, :]`` of shape ``(2, N_tr)`` (when ``return_normal_trace=True``).
        """
        from petsc4py import PETSc

        if time_resampling not in ("auto", "exact_substeps", "cubic_spline"):
            raise ValueError(
                f"Unsupported time_resampling {time_resampling!r}; "
                f"expected 'auto', 'exact_substeps', or 'cubic_spline'."
            )
        if return_raw_receivers and (E_rec is None or Q_rec is None):
            raise ValueError("return_raw_receivers=True requires both E_rec and Q_rec.")
        w_dnu_eff = W_dnu if W_dnu is not None else (self.W_dnu if return_normal_trace else None)
        if return_normal_trace and w_dnu_eff is None:
            raise ValueError("return_normal_trace=True requires W_dnu on call or adapter.W_dnu.")
        w_dnu_op: Any = None
        n_s_comp = 0
        if w_dnu_eff is not None:
            w_dnu_op = w_dnu_eff.tocsr() if sp.issparse(w_dnu_eff) else np.asarray(w_dnu_eff, dtype=np.float64)
            if w_dnu_op.shape[0] not in (2, 3):
                raise ValueError(f"Expected W_dnu of shape (2 or 3, N_fem), got {w_dnu_op.shape}.")
            n_s_comp = int(w_dnu_op.shape[0])

        if sp.issparse(g_j):
            row = g_j.tocsr()
            if row.shape[0] != 1 and row.shape[1] == 1:
                row = row.T.tocsr()
            nz_idx = row.indices.astype(np.int64, copy=False)
            nz_vals = row.data.astype(np.float64, copy=False)
        else:
            arr = np.asarray(g_j, dtype=np.float64).reshape(-1)
            nz_idx = np.flatnonzero(arr)
            nz_vals = arr[nz_idx]

        is_mpi = self._is_parallel_comm
        t_cut = float(support_end) if support_end is not None else None

        def _rhs_fn(t_val: float, out_vec: Any) -> bool:
            if t_val <= 0.0 or (t_cut is not None and t_val >= t_cut):
                return False
            scale = float(psi_0(t_val))
            if scale == 0.0:
                return False
            with out_vec.localForm() as loc:
                loc.set(0.0)
                loc.array[nz_idx] = scale * nz_vals
            if is_mpi:
                out_vec.ghostUpdate(
                    addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD
                )
            return True

        obs_op = E_rec.tocsr() if return_raw_receivers else C.tocsr()
        n_obs = int(obs_op.shape[0])

        exact_sub = self._exact_substeps_if_commensurate(grid)
        use_exact = (time_resampling == "exact_substeps") or (
            time_resampling == "auto" and exact_sub is not None
        )
        s_trace: np.ndarray | None = None

        if use_exact:
            substeps = self._substeps_per_record(grid)
            n_steps_2T = (grid.n_tr - 1) * substeps
            obs_trace = np.zeros((n_obs, grid.n_tr), dtype=np.float64)
            if w_dnu_op is not None:
                s_trace = np.zeros((n_s_comp, grid.n_tr), dtype=np.float64)
            recorded = 0

            def _on_record_exact(rec_idx: int, _t_val: float, u_owned: np.ndarray) -> None:
                nonlocal recorded
                obs_trace[:, rec_idx] = obs_op @ u_owned
                if s_trace is not None:
                    s_trace[:, rec_idx] = w_dnu_op @ u_owned
                recorded += 1

            self.solver.solve_with_rhs_callable(
                rhs_fn=_rhs_fn,
                n_steps=n_steps_2T,
                record_every=substeps,
                on_record=_on_record_exact,
                return_final_u=False,
                zero_initial_conditions=True,
            )
            if recorded != grid.n_tr:
                raise RuntimeError(
                    f"Expected {grid.n_tr} recorded trace samples, got {recorded}."
                )
        else:
            dt_fem = float(self.solver.time_config.dt)
            t_end_req = float(grid.times[-1])
            n_steps_sim = max(2, int(math.ceil(t_end_req / dt_fem - 1e-12)))
            if n_steps_sim * dt_fem < t_end_req - 1e-12:
                n_steps_sim += 1
            # Stride so spline knots stay at least 2x denser than dt_r (or every FEM step)
            sim_stride = max(1, int(math.floor(grid.dt_r / (2.0 * dt_fem))))
            # Ensure final step >= t_end_req is recorded by adjusting n_steps_sim to multiple of sim_stride
            rem = n_steps_sim % sim_stride
            if rem != 0:
                n_steps_sim += sim_stride - rem
            n_sim_rec = (n_steps_sim // sim_stride) + 1
            t_sim = np.empty(n_sim_rec, dtype=np.float64)
            y_sim = np.empty((n_obs, n_sim_rec), dtype=np.float64)
            s_sim = np.empty((n_s_comp, n_sim_rec), dtype=np.float64) if w_dnu_op is not None else None
            recorded = 0

            def _on_record_spline(rec_idx: int, t_val: float, u_owned: np.ndarray) -> None:
                nonlocal recorded
                t_sim[rec_idx] = float(t_val)
                y_sim[:, rec_idx] = obs_op @ u_owned
                if s_sim is not None:
                    s_sim[:, rec_idx] = w_dnu_op @ u_owned
                recorded += 1

            self.solver.solve_with_rhs_callable(
                rhs_fn=_rhs_fn,
                n_steps=n_steps_sim,
                record_every=sim_stride,
                on_record=_on_record_spline,
                return_final_u=False,
                zero_initial_conditions=True,
            )
            if recorded != n_sim_rec:
                t_sim = t_sim[:recorded]
                y_sim = y_sim[:, :recorded]
                if s_sim is not None:
                    s_sim = s_sim[:, :recorded]
            y_sim[:, 0] = 0.0
            # Causal cubic spline: zero initial value & zero initial slope (psi_0 ~ t^3/6)
            cs_interp = CubicSpline(t_sim, y_sim, axis=1, bc_type=("clamped", "not-a-knot"))
            obs_trace = np.asarray(cs_interp(grid.times), dtype=np.float64)
            obs_trace[:, 0] = 0.0
            if s_sim is not None:
                s_sim[:, 0] = 0.0
                cs_s = CubicSpline(t_sim, s_sim, axis=1, bc_type=("clamped", "not-a-knot"))
                s_trace = np.asarray(cs_s(grid.times), dtype=np.float64)
                s_trace[:, 0] = 0.0

        if return_raw_receivers:
            assert Q_rec is not None
            proj_trace = np.asarray(Q_rec.tocsr() @ obs_trace, dtype=np.float64)
            proj_trace[:, 0] = 0.0
            if return_normal_trace:
                assert s_trace is not None
                return proj_trace, obs_trace, s_trace
            return proj_trace, obs_trace
        if return_normal_trace:
            assert s_trace is not None
            return obs_trace, s_trace
        return obs_trace

    def record_dirichlet_source(
        self,
        p_j: np.ndarray | sp.csr_matrix,
        psi_0: Callable[[float], float],
        psi_0_d2: Callable[[float], float] | None,
        grid: RecordingGrid,
        P_rec: sp.csr_matrix,
        Phi_R: np.ndarray | None = None,
        support_end: float | None = None,
        *,
        time_resampling: str = "auto",
        Q_rec: sp.csr_matrix | None = None,
        E_dnu_gamma: sp.csr_matrix | None = None,
        E_dnu_R: sp.csr_matrix | None = None,
        consistent_flux_gamma: ConsistentBoundaryFluxOperator | None = None,
        consistent_flux_R: ConsistentBoundaryFluxOperator | None = None,
        W_R_discrete: np.ndarray | None = None,
        return_raw_receivers: bool = False,
        _emit_guardrails: bool = True,
    ) -> np.ndarray | tuple[Any, ...]:
        """Run one Dirichlet solve (lifting or Symmetric Nitsche) for boundary profile ``p_j = P[:, j]``.

        Supports three boundary-flux extraction modes:
        - **Variational (default):** extracts ``r_B`` (lifting: ``M_BI u_I'' + M_BB u_B'' + K_BI u_I
          + K_BB u_B``; Nitsche: ``F_nitsche u + psi_0(t) G_nitsche p_j``) and contracts directly
          into ``D[:, j, :] = -P_rec^T r_B`` and ``S_phi = -Phi_R @ r_B``.
        - **Consistent pointwise flux (``consistent_flux_gamma`` + ``Q_rec``):** solves the 1D
          boundary mass system ``M_B g_B = -r_B``, evaluates pointwise sensor readings
          ``U_rec[:, j, n] = E_rec_B @ g_B``, and integrates ``D = Q_rec @ U_rec`` and
          ``S_phi = W_R_discrete @ U_rec_R`` strictly from pointwise sensor readings.
        - **Direct pointwise gradient trace (``E_dnu_gamma`` + ``Q_rec``):** evaluates
          ``U_rec[:, j, n] = -alpha * (nu . grad u_h(x_m, t_n))`` directly from the adjacent
          interior FEM element without touching ``r_B``, and integrates ``D = Q_rec @ U_rec`` and
          ``S_phi = W_R_discrete @ U_rec_R`` strictly from those pointwise gradient readings.
        """
        if self.bc_type != "dirichlet":
            raise RuntimeError(
                f"record_dirichlet_source requires solver with bc_type='dirichlet', got {self.bc_type!r}."
            )
        if _emit_guardrails:
            _warn_dton_temporal_guardrails(
                basis=None,
                time_config=self.solver.time_config,
                solver_config=self.solver.solver_config,
                bc_type=self.bc_type,
                dt_s_fallback=grid.dt_r * float(grid.substeps_per_spline),
                stacklevel=3,
            )
        if time_resampling not in ("auto", "exact_substeps", "cubic_spline"):
            raise ValueError(
                f"Unsupported time_resampling {time_resampling!r}; "
                f"expected 'auto', 'exact_substeps', or 'cubic_spline'."
            )
        if E_dnu_gamma is not None and consistent_flux_gamma is not None:
            raise ValueError("Specify at most one of E_dnu_gamma or consistent_flux_gamma.")
        use_direct = E_dnu_gamma is not None
        use_consistent = consistent_flux_gamma is not None
        use_discrete_flux = use_direct or use_consistent
        if use_discrete_flux and Q_rec is None:
            raise ValueError("Pointwise D-to-N flux extraction requires Q_rec.")
        if return_raw_receivers and not use_discrete_flux:
            raise ValueError(
                "return_raw_receivers=True for D-to-N requires E_dnu_gamma or consistent_flux_gamma."
            )

        is_nitsche = self.dirichlet_method == "nitsche"
        if sp.issparse(p_j):
            p_vec = np.asarray(p_j.toarray(), dtype=np.float64).reshape(-1)
        else:
            p_vec = np.asarray(p_j, dtype=np.float64).reshape(-1)

        P_T = P_rec.T.tocsr()
        t_cut = float(support_end) if support_end is not None else None

        phi_r_arr = np.asarray(Phi_R, dtype=np.float64) if (Phi_R is not None and not use_discrete_flux) else None
        w_r_arr = np.asarray(W_R_discrete, dtype=np.float64) if (W_R_discrete is not None and use_discrete_flux) else None
        same_R_direct = False
        same_R_consistent = False
        E_g_I: sp.csr_matrix | None = None
        e_g_B: np.ndarray | None = None
        W_R_I_dir: np.ndarray | None = None
        w_r_B_dir: np.ndarray | None = None
        W_R_full_dir: sp.csr_matrix | None = None

        if is_nitsche:
            ops = self.solver.nitsche_ops
            if ops is None:
                raise RuntimeError("WaveSolver has no assembled nitsche_ops.")
            l_j = np.asarray(ops.L_B @ p_vec, dtype=np.float64).reshape(-1)
            nz_l = np.flatnonzero(l_j).astype(np.int32)
            nz_l_vals = l_j[nz_l]
            g_j = np.asarray(ops.G_nitsche @ p_vec, dtype=np.float64).reshape(-1)
            F_nitsche = ops.F_nitsche

            if use_direct:
                assert E_dnu_gamma is not None
                n_obs = int(E_dnu_gamma.shape[0])
                if w_r_arr is not None:
                    if E_dnu_R is None or E_dnu_R is E_dnu_gamma:
                        same_R_direct = True
                    else:
                        W_R_full_dir = (sp.csr_matrix(w_r_arr) @ E_dnu_R).tocsr()
                n_phi = int(w_r_arr.shape[0]) if (w_r_arr is not None and not same_R_direct) else 0
            elif use_consistent:
                assert consistent_flux_gamma is not None
                n_obs = int(consistent_flux_gamma.n_receivers)
                if w_r_arr is not None:
                    same_R_consistent = consistent_flux_R is None or consistent_flux_R is consistent_flux_gamma
                n_phi = int(w_r_arr.shape[0]) if (w_r_arr is not None and not same_R_consistent) else 0
            else:
                n_obs = int(P_T.shape[0])
                n_phi = int(phi_r_arr.shape[0]) if phi_r_arr is not None else 0

            def _rhs_fn(t_val: float, out_vec: Any) -> bool:
                if t_val <= 0.0 or (t_cut is not None and t_val >= t_cut):
                    return False
                p0 = float(psi_0(t_val))
                if p0 == 0.0 or nz_l.size == 0:
                    return False
                with out_vec.localForm() as loc:
                    loc.set(0.0)
                    loc.array[nz_l] = p0 * nz_l_vals
                return True

            def _extract_rB(t_val: float, u_owned: np.ndarray, _a_owned: np.ndarray | None) -> np.ndarray:
                r_B = F_nitsche @ u_owned
                if t_val > 0.0 and (t_cut is None or t_val < t_cut):
                    p0 = float(psi_0(t_val))
                    if p0 != 0.0:
                        r_B = r_B + p0 * g_j
                return r_B
        else:
            if psi_0_d2 is None:
                raise ValueError(
                    "record_dirichlet_source with dirichlet_method='lifting' requires psi_0_d2."
                )
            blk = self.solver.dirichlet_blocks
            if blk is None:
                raise RuntimeError("WaveSolver has no assembled dirichlet_blocks.")

            I_dofs = blk.interior_dofs
            B_dofs = blk.boundary_dofs
            K_BI = blk.K_BI
            M_BI = blk.M_BI
            k_j = np.asarray(blk.K_IB @ p_vec, dtype=np.float64).reshape(-1)
            nz_k = np.flatnonzero(k_j)
            nz_k_glob = I_dofs[nz_k]
            nz_k_vals = k_j[nz_k]

            if blk.M_IB is not None:
                m_j = np.asarray(blk.M_IB @ p_vec, dtype=np.float64).reshape(-1)
                nz_m = np.flatnonzero(m_j)
                nz_m_glob = I_dofs[nz_m]
                nz_m_vals = m_j[nz_m]
            else:
                nz_m_glob = np.empty(0, dtype=np.int32)
                nz_m_vals = np.empty(0, dtype=np.float64)

            k_bb_pj = np.asarray(blk.K_BB @ p_vec, dtype=np.float64).reshape(-1)
            m_bb_pj = np.asarray(blk.M_BB @ p_vec, dtype=np.float64).reshape(-1)

            if use_direct:
                assert E_dnu_gamma is not None
                n_obs = int(E_dnu_gamma.shape[0])
                E_g_I = E_dnu_gamma[:, I_dofs].tocsr()
                e_g_B = np.asarray(E_dnu_gamma[:, B_dofs] @ p_vec, dtype=np.float64).reshape(-1)
                if w_r_arr is not None:
                    if E_dnu_R is None or E_dnu_R is E_dnu_gamma:
                        same_R_direct = True
                    else:
                        W_R_I_dir = np.asarray((sp.csr_matrix(w_r_arr) @ E_dnu_R[:, I_dofs]).toarray(), dtype=np.float64)
                        w_r_B_dir = np.asarray(w_r_arr @ (E_dnu_R[:, B_dofs] @ p_vec), dtype=np.float64).reshape(-1)
                n_phi = int(w_r_arr.shape[0]) if (w_r_arr is not None and not same_R_direct) else 0
            elif use_consistent:
                assert consistent_flux_gamma is not None
                n_obs = int(consistent_flux_gamma.n_receivers)
                if w_r_arr is not None:
                    same_R_consistent = consistent_flux_R is None or consistent_flux_R is consistent_flux_gamma
                n_phi = int(w_r_arr.shape[0]) if (w_r_arr is not None and not same_R_consistent) else 0
            else:
                n_obs = int(P_T.shape[0])
                n_phi = int(phi_r_arr.shape[0]) if phi_r_arr is not None else 0

            def _rhs_fn(t_val: float, out_vec: Any) -> bool:
                if t_val <= 0.0 or (t_cut is not None and t_val >= t_cut):
                    return False
                p0 = float(psi_0(t_val))
                p2 = float(psi_0_d2(t_val))
                if p0 == 0.0 and p2 == 0.0:
                    return False
                with out_vec.localForm() as loc:
                    loc.set(0.0)
                    if p0 != 0.0 and nz_k_glob.size > 0:
                        loc.array[nz_k_glob] -= p0 * nz_k_vals
                    if p2 != 0.0 and nz_m_glob.size > 0:
                        loc.array[nz_m_glob] -= p2 * nz_m_vals
                return True

            def _extract_rB(t_val: float, u_owned: np.ndarray, a_owned: np.ndarray | None) -> np.ndarray:
                r_B = K_BI @ u_owned[I_dofs]
                if M_BI is not None and a_owned is not None:
                    r_B = r_B + M_BI @ a_owned[I_dofs]
                if t_val > 0.0 and (t_cut is None or t_val < t_cut):
                    p0 = float(psi_0(t_val))
                    p2 = float(psi_0_d2(t_val))
                    if p0 != 0.0:
                        r_B = r_B + p0 * k_bb_pj
                    if p2 != 0.0:
                        r_B = r_B + p2 * m_bb_pj
                return r_B

        def _record_sample(
            t_val: float, u_owned: np.ndarray, a_owned: np.ndarray | None
        ) -> tuple[np.ndarray, np.ndarray | None]:
            if use_direct:
                if is_nitsche:
                    assert E_dnu_gamma is not None
                    obs = np.asarray(E_dnu_gamma @ u_owned, dtype=np.float64)
                    s_val = (
                        np.asarray(W_R_full_dir @ u_owned, dtype=np.float64)
                        if W_R_full_dir is not None
                        else None
                    )
                    return obs, s_val
                assert E_g_I is not None and e_g_B is not None
                u_I = u_owned[I_dofs]
                p0 = float(psi_0(t_val)) if (t_val > 0.0 and (t_cut is None or t_val < t_cut)) else 0.0
                obs = E_g_I @ u_I
                if p0 != 0.0:
                    obs = obs + p0 * e_g_B
                s_val = None
                if W_R_I_dir is not None and w_r_B_dir is not None:
                    s_val = W_R_I_dir @ u_I
                    if p0 != 0.0:
                        s_val = s_val + p0 * w_r_B_dir
                return obs, s_val

            r_B = _extract_rB(t_val, u_owned, a_owned)
            if use_consistent:
                assert consistent_flux_gamma is not None
                g_B = consistent_flux_gamma.M_B_lu.solve(-r_B)
                obs = np.asarray(consistent_flux_gamma.E_rec_B @ g_B, dtype=np.float64)
                s_val = None
                if w_r_arr is not None and not same_R_consistent:
                    assert consistent_flux_R is not None
                    u_R = np.asarray(consistent_flux_R.E_rec_B @ g_B, dtype=np.float64)
                    s_val = np.asarray(w_r_arr @ u_R, dtype=np.float64)
                return obs, s_val

            obs = -(P_T @ r_B)
            s_val = -(phi_r_arr @ r_B) if phi_r_arr is not None else None
            return obs, s_val

        needs_accel = (not use_direct) and (not is_nitsche)
        exact_sub = self._exact_substeps_if_commensurate(grid)
        use_exact = (time_resampling == "exact_substeps") or (
            time_resampling == "auto" and exact_sub is not None
        )
        s_trace: np.ndarray | None = None

        if use_exact:
            substeps = self._substeps_per_record(grid)
            n_steps_2T = (grid.n_tr - 1) * substeps
            obs_trace = np.zeros((n_obs, grid.n_tr), dtype=np.float64)
            if n_phi > 0:
                s_trace = np.zeros((n_phi, grid.n_tr), dtype=np.float64)
            recorded = 0

            def _on_record_exact_accel(
                rec_idx: int, t_val: float, u_owned: np.ndarray, a_owned: np.ndarray | None
            ) -> None:
                nonlocal recorded
                if rec_idx > 0:
                    obs_v, s_v = _record_sample(t_val, u_owned, a_owned)
                    obs_trace[:, rec_idx] = obs_v
                    if s_trace is not None and s_v is not None:
                        s_trace[:, rec_idx] = s_v
                recorded += 1

            def _on_record_exact_u(rec_idx: int, t_val: float, u_owned: np.ndarray) -> None:
                _on_record_exact_accel(rec_idx, t_val, u_owned, None)

            if not needs_accel:
                self.solver.solve_with_rhs_callable(
                    rhs_fn=_rhs_fn,
                    n_steps=n_steps_2T,
                    record_every=substeps,
                    on_record=_on_record_exact_u,
                    return_final_u=False,
                    zero_initial_conditions=True,
                )
            else:
                self.solver.solve_with_rhs_callable(
                    rhs_fn=_rhs_fn,
                    n_steps=n_steps_2T,
                    record_every=substeps,
                    on_record_with_accel=_on_record_exact_accel,
                    return_final_u=False,
                    zero_initial_conditions=True,
                )
            if recorded != grid.n_tr:
                raise RuntimeError(
                    f"Expected {grid.n_tr} recorded trace samples, got {recorded}."
                )
        else:
            dt_fem = float(self.solver.time_config.dt)
            t_end_req = float(grid.times[-1])
            n_steps_sim = max(2, int(math.ceil(t_end_req / dt_fem - 1e-12)))
            if n_steps_sim * dt_fem < t_end_req - 1e-12:
                n_steps_sim += 1
            sim_stride = max(1, int(math.floor(grid.dt_r / (2.0 * dt_fem))))
            rem = n_steps_sim % sim_stride
            if rem != 0:
                n_steps_sim += sim_stride - rem
            n_sim_rec = (n_steps_sim // sim_stride) + 1
            t_sim = np.empty(n_sim_rec, dtype=np.float64)
            y_sim = np.zeros((n_obs, n_sim_rec), dtype=np.float64)
            s_sim = np.zeros((n_phi, n_sim_rec), dtype=np.float64) if n_phi > 0 else None
            recorded = 0

            def _on_record_spline_accel(
                rec_idx: int, t_val: float, u_owned: np.ndarray, a_owned: np.ndarray | None
            ) -> None:
                nonlocal recorded
                t_sim[rec_idx] = float(t_val)
                if rec_idx > 0:
                    obs_v, s_v = _record_sample(t_val, u_owned, a_owned)
                    y_sim[:, rec_idx] = obs_v
                    if s_sim is not None and s_v is not None:
                        s_sim[:, rec_idx] = s_v
                recorded += 1

            def _on_record_spline_u(rec_idx: int, t_val: float, u_owned: np.ndarray) -> None:
                _on_record_spline_accel(rec_idx, t_val, u_owned, None)

            if not needs_accel:
                self.solver.solve_with_rhs_callable(
                    rhs_fn=_rhs_fn,
                    n_steps=n_steps_sim,
                    record_every=sim_stride,
                    on_record=_on_record_spline_u,
                    return_final_u=False,
                    zero_initial_conditions=True,
                )
            else:
                self.solver.solve_with_rhs_callable(
                    rhs_fn=_rhs_fn,
                    n_steps=n_steps_sim,
                    record_every=sim_stride,
                    on_record_with_accel=_on_record_spline_accel,
                    return_final_u=False,
                    zero_initial_conditions=True,
                )
            if recorded != n_sim_rec:
                t_sim = t_sim[:recorded]
                y_sim = y_sim[:, :recorded]
                if s_sim is not None:
                    s_sim = s_sim[:, :recorded]
            y_sim[:, 0] = 0.0
            # For D-to-N, r_B(t) ~ psi_0''(t) ~ t near t=0 (nonzero slope for p=3), so use not-a-knot
            cs_interp = CubicSpline(t_sim, y_sim, axis=1, bc_type="not-a-knot")
            obs_trace = np.asarray(cs_interp(grid.times), dtype=np.float64)
            obs_trace[:, 0] = 0.0
            if s_sim is not None:
                s_sim[:, 0] = 0.0
                cs_s = CubicSpline(t_sim, s_sim, axis=1, bc_type="not-a-knot")
                s_trace = np.asarray(cs_s(grid.times), dtype=np.float64)
                s_trace[:, 0] = 0.0

        if use_discrete_flux:
            assert Q_rec is not None
            proj_trace = np.asarray(Q_rec.tocsr() @ obs_trace, dtype=np.float64)
            proj_trace[:, 0] = 0.0
            if w_r_arr is not None and (same_R_direct or same_R_consistent):
                s_trace = np.asarray(w_r_arr @ obs_trace, dtype=np.float64)
                s_trace[:, 0] = 0.0
            if return_raw_receivers:
                if s_trace is not None:
                    return proj_trace, obs_trace, s_trace
                return proj_trace, obs_trace
            if s_trace is not None:
                return proj_trace, s_trace
            return proj_trace

        if phi_r_arr is not None:
            assert s_trace is not None
            return obs_trace, s_trace
        return obs_trace

    def run_control_to_T(
        self,
        f_coeffs: np.ndarray,
        basis: BSplineBasis,
        C: sp.csr_matrix | None = None,
        grid: RecordingGrid | None = None,
        *,
        return_velocity: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Run the forward solver on ``[0, T]`` for a general control ``f = sum f_{i,j} psi_i phi_j``.

        Supports both ``bc_type='neumann'`` (passing coupling ``C`` of shape ``(N_xs, N_fem)``)
        and ``bc_type='dirichlet'`` (using ``self.P_dirichlet`` or passing prolongation ``P`` of
        shape ``(|B|, N_xs)``). Returns the final FEM DOF vector ``u^f(T)`` in ``float64`` (or
        ``(u^f(T), d_t u^f(T))`` when ``return_velocity=True``).
        """
        from petsc4py import PETSc

        dt_fem = float(self.solver.time_config.dt)
        n_owned = int(
            self.solver.V.dofmap.index_map.size_local * self.solver.V.dofmap.index_map_bs
        )

        is_exact_T = False
        n_steps_T = 0
        if grid is not None and self._exact_substeps_if_commensurate(grid) is not None:
            substeps = self._substeps_per_record(grid)
            n_steps_T = (grid.n_tr_T - 1) * substeps
            is_exact_T = True
        else:
            ratio = basis.T / dt_fem
            cand_steps = round(ratio)
            if cand_steps >= 1 and abs(cand_steps * dt_fem - basis.T) <= 1e-9 * max(1.0, basis.T):
                n_steps_T = int(cand_steps)
                is_exact_T = True

        def _solve_to_T(rhs_callable: Callable[[float, Any], bool]) -> tuple[np.ndarray, np.ndarray | None]:
            if is_exact_T:
                u_out = self.solver.solve_with_rhs_callable(
                    rhs_fn=rhs_callable,
                    n_steps=n_steps_T,
                    record_every=0,
                    on_record=None,
                    return_final_u=True,
                    zero_initial_conditions=True,
                )
                assert u_out is not None
                v_out = (
                    self.solver.v.x.array[:n_owned].astype(np.float64, copy=True)
                    if return_velocity
                    else None
                )
                return u_out, v_out

            # Non-commensurate T / dt_fem: advance 2 steps past T and evaluate local CubicSpline at T
            n_lo = max(0, int(math.floor(basis.T / dt_fem)) - 2)
            n_hi = max(n_lo + 4, int(math.ceil(basis.T / dt_fem)) + 2)
            win_t: list[float] = []
            win_u: list[np.ndarray] = []
            win_v: list[np.ndarray] = []

            def _on_rec_win(rec_idx: int, t_val: float, u_owned: np.ndarray) -> None:
                if rec_idx >= n_lo:
                    win_t.append(float(t_val))
                    win_u.append(u_owned.astype(np.float64, copy=True))
                    if return_velocity:
                        win_v.append(
                            self.solver.v.x.array[:n_owned].astype(np.float64, copy=True)
                        )

            self.solver.solve_with_rhs_callable(
                rhs_fn=rhs_callable,
                n_steps=n_hi,
                record_every=1,
                on_record=_on_rec_win,
                return_final_u=False,
                zero_initial_conditions=True,
            )
            t_arr = np.asarray(win_t, dtype=np.float64)
            u_out = np.asarray(
                CubicSpline(t_arr, np.vstack(win_u), axis=0)(basis.T), dtype=np.float64
            )
            v_out = (
                np.asarray(
                    CubicSpline(t_arr, np.vstack(win_v), axis=0)(basis.T), dtype=np.float64
                )
                if return_velocity
                else None
            )
            return u_out, v_out

        if self.bc_type == "dirichlet":
            b_dofs = self.solver.dirichlet_boundary_dofs
            if b_dofs is None:
                raise RuntimeError("WaveSolver has no assembled Dirichlet boundary operators.")
            P_op = self.P_dirichlet if self.P_dirichlet is not None else C
            if P_op is None:
                raise ValueError(
                    "run_control_to_T in bc_type='dirichlet' requires adapter.P_dirichlet or P passed in C."
                )
            P_csr = P_op.tocsr()
            if P_csr.shape[0] != b_dofs.size:
                raise ValueError(
                    f"Expected Dirichlet prolongation P of shape ({b_dofs.size}, N_xs), "
                    f"got {P_csr.shape}."
                )
            n_xs = int(P_csr.shape[1])
            F_mat = np.asarray(f_coeffs, dtype=np.float64).reshape(basis.n_ts, n_xs)
            _rhs_fn_dir = self._make_dirichlet_control_rhs(F_mat, P_csr, basis)

            u_T, v_T = _solve_to_T(_rhs_fn_dir)
            is_lifting = self.dirichlet_method == "lifting"
            if is_lifting:
                # For right-unclamped splines where f(T) != 0, reconstruct physical boundary lift u_B(T)
                idx0_T, vals0_T = basis.eval_active(basis.T)
                if idx0_T.size > 0:
                    u_T = u_T.copy()
                    u_T[b_dofs] = P_csr @ (vals0_T @ F_mat[idx0_T, :])
                else:
                    u_T = u_T.copy()
                    u_T[b_dofs] = 0.0
            if return_velocity:
                assert v_T is not None
                if is_lifting:
                    v_T = v_T.copy()
                    if basis.right_unclamped > 0:
                        dpsi_T = basis.eval_derivative_matrix(np.array([basis.T], dtype=np.float64))[:, 0]
                        if np.any(dpsi_T != 0.0):
                            v_T[b_dofs] = P_csr @ (dpsi_T @ F_mat)
                        else:
                            v_T[b_dofs] = 0.0
                    else:
                        v_T[b_dofs] = 0.0
                return u_T, v_T
            return u_T

        if C is None:
            raise ValueError("run_control_to_T in bc_type='neumann' requires coupling matrix C.")
        n_xs = C.shape[0]
        F_mat = np.asarray(f_coeffs, dtype=np.float64).reshape(basis.n_ts, n_xs)
        CT = C.T.tocsr()
        is_mpi = self._is_parallel_comm

        def _rhs_fn(t_val: float, out_vec: Any) -> bool:
            idx, vals = basis.eval_active(t_val)
            if idx.size == 0:
                return False
            spatial_w = vals @ F_mat[idx, :]  # (n_xs,)
            rhs_arr = CT @ spatial_w
            with out_vec.localForm() as loc:
                loc.array[:n_owned] = rhs_arr
            if is_mpi:
                out_vec.ghostUpdate(
                    addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD
                )
            return True

        u_T, v_T = _solve_to_T(_rhs_fn)
        if return_velocity:
            assert v_T is not None
            return u_T, v_T
        return u_T

    def run_control_trajectory(
        self,
        f_coeffs: np.ndarray,
        basis: BSplineBasis,
        C: sp.csr_matrix | None = None,
        *,
        t_end: float | None = None,
        grid: RecordingGrid | None = None,
        record_every: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run the forward solver on ``[0, t_end]`` recording both ``u`` and ``v = d_t u``.

        Supports both ``bc_type='neumann'`` and ``bc_type='dirichlet'`` (lifting and Symmetric
        Nitsche). Once ``t`` passes the support of the last B-spline, boundary forcing vanishes
        automatically, allowing continuous replay through focusing (``[0, T]``) and free radiation
        (``(T, t_end]``). Returns ``(times, u_snapshots, v_snapshots)`` with snapshot shapes
        ``(n_frames, n_owned)``.
        """
        from petsc4py import PETSc

        dt_fem = float(self.solver.time_config.dt)
        t_final = float(basis.T if t_end is None else t_end)
        if t_final <= 0.0:
            raise ValueError(f"t_end must be positive, got {t_final}")

        if (
            grid is not None
            and abs(t_final - basis.T) <= 1e-12 * max(1.0, basis.T)
            and self._exact_substeps_if_commensurate(grid) is not None
        ):
            substeps = self._substeps_per_record(grid)
            n_steps = (grid.n_tr_T - 1) * substeps
        elif (
            grid is not None
            and abs(t_final - 2.0 * basis.T) <= 1e-12 * max(1.0, basis.T)
            and self._exact_substeps_if_commensurate(grid) is not None
        ):
            substeps = self._substeps_per_record(grid)
            n_steps = (grid.n_tr - 1) * substeps
        else:
            ratio = t_final / dt_fem
            n_steps = round(ratio)
            if abs(n_steps * dt_fem - t_final) > 1e-9 * max(1.0, t_final):
                raise ValueError(
                    f"t_end={t_final} must be an integer multiple of solver dt_fem={dt_fem}."
                )

        n_owned = self.solver.V.dofmap.index_map.size_local * self.solver.V.dofmap.index_map_bs
        stride = max(1, int(record_every))

        is_dirichlet = self.bc_type == "dirichlet"
        is_lifting = is_dirichlet and self.dirichlet_method == "lifting"
        b_dofs: np.ndarray | None = None
        P_csr: sp.csr_matrix | None = None
        F_mat: np.ndarray

        if is_dirichlet:
            b_dofs = self.solver.dirichlet_boundary_dofs
            if b_dofs is None:
                raise RuntimeError("WaveSolver has no assembled Dirichlet boundary operators.")
            P_op = self.P_dirichlet if self.P_dirichlet is not None else C
            if P_op is None:
                raise ValueError(
                    "run_control_trajectory in bc_type='dirichlet' requires adapter.P_dirichlet "
                    "or P passed in C."
                )
            P_csr = P_op.tocsr()
            if P_csr.shape[0] != b_dofs.size:
                raise ValueError(
                    f"Expected Dirichlet prolongation P of shape ({b_dofs.size}, N_xs), "
                    f"got {P_csr.shape}."
                )
            n_xs = int(P_csr.shape[1])
            F_mat = np.asarray(f_coeffs, dtype=np.float64).reshape(basis.n_ts, n_xs)
            _rhs_fn = self._make_dirichlet_control_rhs(F_mat, P_csr, basis)
        else:
            if C is None:
                raise ValueError(
                    "run_control_trajectory in bc_type='neumann' requires coupling matrix C."
                )
            n_xs = C.shape[0]
            F_mat = np.asarray(f_coeffs, dtype=np.float64).reshape(basis.n_ts, n_xs)
            CT = C.T.tocsr()
            is_mpi = self._is_parallel_comm

            def _rhs_fn(t_val: float, out_vec: Any) -> bool:
                idx, vals = basis.eval_active(t_val)
                if idx.size == 0:
                    return False
                spatial_w = vals @ F_mat[idx, :]
                rhs_arr = CT @ spatial_w
                with out_vec.localForm() as loc:
                    loc.array[:n_owned] = rhs_arr
                if is_mpi:
                    out_vec.ghostUpdate(
                        addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD
                    )
                return True

        times_list: list[float] = []
        u_list: list[np.ndarray] = []
        v_list: list[np.ndarray] = []

        def _append_snapshot(t_val: float, u_owned: np.ndarray) -> None:
            u_snap = u_owned.astype(np.float64, copy=True)
            v_snap = self.solver.v.x.array[:n_owned].astype(np.float64, copy=True)
            if is_lifting:
                assert b_dofs is not None and P_csr is not None
                idx0, vals0 = basis.eval_active(t_val)
                if idx0.size > 0:
                    u_snap[b_dofs] = P_csr @ (vals0 @ F_mat[idx0, :])
                else:
                    u_snap[b_dofs] = 0.0
                dpsi_t = basis.eval_derivative_matrix(
                    np.array([t_val], dtype=np.float64)
                )[:, 0]
                if np.any(dpsi_t != 0.0):
                    v_snap[b_dofs] = P_csr @ (dpsi_t @ F_mat)
                else:
                    v_snap[b_dofs] = 0.0
            times_list.append(float(t_val))
            u_list.append(u_snap)
            v_list.append(v_snap)

        def _on_record(_rec_idx: int, t_val: float, u_owned: np.ndarray) -> None:
            _append_snapshot(t_val, u_owned)

        u_final = self.solver.solve_with_rhs_callable(
            rhs_fn=_rhs_fn,
            n_steps=n_steps,
            record_every=stride,
            on_record=_on_record,
            return_final_u=True,
            zero_initial_conditions=True,
        )
        assert u_final is not None
        if not times_list or abs(times_list[-1] - n_steps * dt_fem) > 1e-12:
            _append_snapshot(float(n_steps * dt_fem), u_final)

        return (
            np.asarray(times_list, dtype=np.float64),
            np.vstack(u_list),
            np.vstack(v_list),
        )

    def mass_inner_product(self, u1: np.ndarray, u2: np.ndarray) -> float:
        """Compute ``u1^T M_Omega u2`` using the underlying ``WaveSolver`` mass matrix."""
        return float(self.solver.mass_inner_product(u1, u2))

    def stiffness_inner_product(self, u1: np.ndarray, u2: np.ndarray) -> float:
        """Compute ``u1^T K_Omega u2`` using the underlying ``WaveSolver`` stiffness matrix."""
        return float(self.solver.stiffness_inner_product(u1, u2))

    def energy_inner_product(
        self,
        u1: np.ndarray,
        v1: np.ndarray,
        u2: np.ndarray | None = None,
        v2: np.ndarray | None = None,
    ) -> float:
        """Compute ``v1^T M v2 + u1^T K u2`` (equals ``2 * E_mech`` when ``u2 is None``)."""
        u_b = u1 if u2 is None else u2
        v_b = v1 if v2 is None else v2
        return self.mass_inner_product(v1, v_b) + self.stiffness_inner_product(u1, u_b)

    def solve_interior_source(
        self,
        times: np.ndarray,
        *,
        g_t: Callable[[float], float] | None = None,
        s_x: Callable[[np.ndarray], np.ndarray] | np.ndarray | None = None,
        F_fn: Callable[[float, np.ndarray], np.ndarray] | None = None,
        rhs_nodal_fn: Callable[[float], np.ndarray] | None = None,
        C: sp.spmatrix | None = None,
        E_collar: sp.spmatrix | None = None,
        support_end: float | None = None,
        time_resampling: str = "auto",
        return_final_u: bool = True,
    ) -> InteriorSourceResult:
        """Solve the homogeneous-Neumann wave equation driven by an interior source ``F(t, x)``.

        Solves ``d_t^2 w - A w = F`` with ``N w|_{dM} = 0`` and zero initial data, reusing the
        pre-assembled ``(M, K)`` operators and time stepper of ``self.solver`` in a
        ``pde_form``-agnostic way (``f_int(t) = M F_nodal(t)`` carries ``dV(x)`` automatically).

        Specify exactly one of:
        - Separable fast path: ``(g_t, s_x)`` where ``F(t, x) = g_t(t) * s_x(x)`` (precomputes
          ``b_s = M s_nodal`` once before the time loop).
        - Non-separable callable: ``F_fn(t, x) -> np.ndarray`` (DOLFINx ``(3, M) -> (M,)``).
        - Pre-nodalized callable: ``rhs_nodal_fn(t) -> np.ndarray`` returning ``F_nodal(t)``.
        """
        from dolfinx import fem
        from petsc4py import PETSc

        if self.bc_type != "neumann":
            raise RuntimeError(
                f"solve_interior_source requires bc_type='neumann', got {self.bc_type!r}."
            )
        if time_resampling not in ("auto", "exact_substeps", "cubic_spline"):
            raise ValueError(
                f"Unsupported time_resampling {time_resampling!r}; "
                f"expected 'auto', 'exact_substeps', or 'cubic_spline'."
            )

        has_sep = (g_t is not None) or (s_x is not None)
        if has_sep and (g_t is None or s_x is None):
            raise ValueError("Separable interior source requires both g_t and s_x.")
        n_modes = int(has_sep) + int(F_fn is not None) + int(rhs_nodal_fn is not None)
        if n_modes != 1:
            raise ValueError(
                "Specify exactly one of (g_t, s_x), F_fn, or rhs_nodal_fn."
            )

        t_arr = np.asarray(times, dtype=np.float64).reshape(-1)
        if t_arr.size < 2 or abs(float(t_arr[0])) > 1e-14 or np.any(np.diff(t_arr) <= 0.0):
            raise ValueError(
                "times must be a strictly increasing 1D array of length >= 2 starting at 0.0."
            )
        diffs = np.diff(t_arr)
        dt_out = float(diffs[0])
        is_uniform = bool(np.allclose(diffs, dt_out, rtol=1e-9, atol=1e-12))

        V = self.solver.V
        n_owned = int(V.dofmap.index_map.size_local * V.dofmap.index_map_bs)
        is_mpi = self._is_parallel_comm
        t_cut = float(support_end) if support_end is not None else None

        if has_sep:
            assert g_t is not None and s_x is not None
            if callable(s_x):
                s_fn = fem.Function(V)
                s_fn.interpolate(s_x)
                s_nodal = np.asarray(s_fn.x.array[:n_owned], dtype=np.float64).copy()
            else:
                s_nodal = np.asarray(s_x, dtype=np.float64).reshape(-1)
                if s_nodal.size != n_owned:
                    raise ValueError(
                        f"Expected s_x nodal vector of length {n_owned}, got {s_nodal.size}."
                    )
            b_s = self.solver.apply_mass_vector(s_nodal)
            nz_idx = np.flatnonzero(b_s)
            nz_vals = b_s[nz_idx]

            def _rhs_fn(t_val: float, out_vec: Any) -> bool:
                if t_val < 0.0 or (t_cut is not None and t_val >= t_cut):
                    return False
                scale = float(g_t(t_val))
                if scale == 0.0 or nz_idx.size == 0:
                    return False
                with out_vec.localForm() as loc:
                    loc.set(0.0)
                    loc.array[nz_idx] = scale * nz_vals
                if is_mpi:
                    out_vec.ghostUpdate(
                        addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD
                    )
                return True
        elif F_fn is not None:
            f_tmp = fem.Function(V)

            def _rhs_fn(t_val: float, out_vec: Any) -> bool:
                if t_val < 0.0 or (t_cut is not None and t_val >= t_cut):
                    return False
                f_tmp.interpolate(lambda x: F_fn(t_val, x))
                f_nodal = np.asarray(f_tmp.x.array[:n_owned], dtype=np.float64)
                if not np.any(f_nodal):
                    return False
                load = self.solver.apply_mass_vector(f_nodal)
                with out_vec.localForm() as loc:
                    loc.array[:n_owned] = load
                if is_mpi:
                    out_vec.ghostUpdate(
                        addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD
                    )
                return True
        else:
            assert rhs_nodal_fn is not None

            def _rhs_fn(t_val: float, out_vec: Any) -> bool:
                if t_val < 0.0 or (t_cut is not None and t_val >= t_cut):
                    return False
                f_nodal = np.asarray(rhs_nodal_fn(t_val), dtype=np.float64).reshape(-1)
                if f_nodal.size != n_owned:
                    raise ValueError(
                        f"rhs_nodal_fn returned length {f_nodal.size}, expected {n_owned}."
                    )
                if not np.any(f_nodal):
                    return False
                load = self.solver.apply_mass_vector(f_nodal)
                with out_vec.localForm() as loc:
                    loc.array[:n_owned] = load
                if is_mpi:
                    out_vec.ghostUpdate(
                        addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD
                    )
                return True

        C_csr = C.tocsr() if C is not None else None
        E_csr = E_collar.tocsr() if E_collar is not None else None

        dt_fem = float(self.solver.time_config.dt)
        exact_sub: int | None = None
        if is_uniform:
            ratio = dt_out / dt_fem
            cand = round(ratio)
            if cand >= 1 and abs(cand * dt_fem - dt_out) <= 1e-9 * dt_out:
                exact_sub = int(cand)

        if time_resampling == "exact_substeps" and exact_sub is None:
            raise ValueError(
                f"time_resampling='exact_substeps' requires uniform times with dt_out an integer "
                f"multiple of dt_fem={dt_fem:.6g}."
            )
        use_exact = (time_resampling == "exact_substeps") or (
            time_resampling == "auto" and exact_sub is not None
        )

        n_out = int(t_arr.size)
        W_gamma: np.ndarray | None = (
            np.zeros((int(C_csr.shape[0]), n_out), dtype=np.float64) if C_csr is not None else None
        )
        W_collar: np.ndarray | None = (
            np.zeros((int(E_csr.shape[0]), n_out), dtype=np.float64) if E_csr is not None else None
        )

        if use_exact:
            assert exact_sub is not None
            n_steps = (n_out - 1) * exact_sub
            recorded = 0

            def _on_rec_exact(rec_idx: int, _t_val: float, u_owned: np.ndarray) -> None:
                nonlocal recorded
                if W_gamma is not None and C_csr is not None:
                    W_gamma[:, rec_idx] = C_csr @ u_owned
                if W_collar is not None and E_csr is not None:
                    W_collar[:, rec_idx] = E_csr @ u_owned
                recorded += 1

            u_final = self.solver.solve_with_rhs_callable(
                rhs_fn=_rhs_fn,
                n_steps=n_steps,
                record_every=exact_sub,
                on_record=_on_rec_exact,
                return_final_u=return_final_u,
                zero_initial_conditions=True,
            )
            if recorded != n_out:
                raise RuntimeError(f"Expected {n_out} recorded snapshots, got {recorded}.")
        else:
            t_end_req = float(t_arr[-1])
            n_steps_sim = max(2, int(math.ceil(t_end_req / dt_fem - 1e-12)))
            if n_steps_sim * dt_fem < t_end_req - 1e-12:
                n_steps_sim += 1
            sim_stride = max(1, int(math.floor(dt_out / (2.0 * dt_fem)))) if is_uniform else 1
            rem = n_steps_sim % sim_stride
            if rem != 0:
                n_steps_sim += sim_stride - rem
            n_sim_rec = (n_steps_sim // sim_stride) + 1
            t_sim = np.empty(n_sim_rec, dtype=np.float64)
            wg_sim = (
                np.empty((int(C_csr.shape[0]), n_sim_rec), dtype=np.float64)
                if C_csr is not None
                else None
            )
            wc_sim = (
                np.empty((int(E_csr.shape[0]), n_sim_rec), dtype=np.float64)
                if E_csr is not None
                else None
            )
            recorded = 0

            def _on_rec_spline(rec_idx: int, t_val: float, u_owned: np.ndarray) -> None:
                nonlocal recorded
                t_sim[rec_idx] = float(t_val)
                if wg_sim is not None and C_csr is not None:
                    wg_sim[:, rec_idx] = C_csr @ u_owned
                if wc_sim is not None and E_csr is not None:
                    wc_sim[:, rec_idx] = E_csr @ u_owned
                recorded += 1

            u_final = self.solver.solve_with_rhs_callable(
                rhs_fn=_rhs_fn,
                n_steps=n_steps_sim,
                record_every=sim_stride,
                on_record=_on_rec_spline,
                return_final_u=return_final_u,
                zero_initial_conditions=True,
            )
            t_sim = t_sim[:recorded]
            if wg_sim is not None:
                wg_sim = wg_sim[:, :recorded]
                wg_sim[:, 0] = 0.0
                cs_g = CubicSpline(t_sim, wg_sim, axis=1, bc_type=("clamped", "not-a-knot"))
                W_gamma = np.asarray(cs_g(t_arr), dtype=np.float64)
                W_gamma[:, 0] = 0.0
            if wc_sim is not None:
                wc_sim = wc_sim[:, :recorded]
                wc_sim[:, 0] = 0.0
                cs_c = CubicSpline(t_sim, wc_sim, axis=1, bc_type=("clamped", "not-a-knot"))
                W_collar = np.asarray(cs_c(t_arr), dtype=np.float64)
                W_collar[:, 0] = 0.0

        return InteriorSourceResult(
            times=t_arr.copy(),
            W_gamma=W_gamma,
            W_collar=W_collar,
            u_final=u_final,
        )


@dataclass
class InteriorSourceResult:
    """Result of an interior-source forward solve (for Stage 0 / Stage 2 redatuming validation)."""

    times: np.ndarray
    W_gamma: np.ndarray | None = None
    W_collar: np.ndarray | None = None
    u_final: np.ndarray | None = None


def solve_interior_source(
    adapter: WaveSolverForwardAdapter,
    times: np.ndarray,
    *,
    g_t: Callable[[float], float] | None = None,
    s_x: Callable[[np.ndarray], np.ndarray] | np.ndarray | None = None,
    F_fn: Callable[[float, np.ndarray], np.ndarray] | None = None,
    rhs_nodal_fn: Callable[[float], np.ndarray] | None = None,
    C: sp.spmatrix | None = None,
    E_collar: sp.spmatrix | None = None,
    support_end: float | None = None,
    time_resampling: str = "auto",
    return_final_u: bool = True,
) -> InteriorSourceResult:
    """Module-level convenience wrapper around ``WaveSolverForwardAdapter.solve_interior_source``."""
    return adapter.solve_interior_source(
        times,
        g_t=g_t,
        s_x=s_x,
        F_fn=F_fn,
        rhs_nodal_fn=rhs_nodal_fn,
        C=C,
        E_collar=E_collar,
        support_end=support_end,
        time_resampling=time_resampling,
        return_final_u=return_final_u,
    )


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


@dataclass
class TraceDataset:
    """Archived Boundary Control response tensor ``D`` and decoupled boundary discretization metadata."""

    D: np.ndarray
    T: float
    n_ts: int
    dt_s: float
    dt_r: float
    substeps_per_spline: int
    G_x: sp.csc_matrix
    b_x: np.ndarray
    dof_coords: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)
    control_basis: GeometricBoundaryBasis | None = None
    U_rec: np.ndarray | None = None
    receiver_coords: np.ndarray | None = None
    pde_form: str = "divergence"
    bc_type: Literal["neumann", "dirichlet"] = "neumann"
    S_normal: np.ndarray | None = None
    S_one: np.ndarray | None = None
    S_x1: np.ndarray | None = None
    S_x2: np.ndarray | None = None
    receiver_weights: np.ndarray | None = None
    b_x_coords: np.ndarray | None = None
    d_normal: np.ndarray | None = None
    spline_degree: int = 3
    right_unclamped: int = 0

    @property
    def n_xs(self) -> int:
        return int(self.D.shape[0])

    @property
    def n_tr(self) -> int:
        return int(self.D.shape[2])

    @property
    def basis(self) -> BSplineBasis:
        return BSplineBasis(
            T=self.T,
            n_ts=self.n_ts,
            degree=int(self.spline_degree),
            right_unclamped=int(self.right_unclamped),
        )

    @property
    def grid(self) -> RecordingGrid:
        return self.basis.recording_grid(substeps_per_spline=self.substeps_per_spline)

    def with_right_unclamped(self, right_unclamped: int) -> TraceDataset:
        """Return a shallow view re-interpreting the ``[0, 2T]`` traces with ``right_unclamped`` splines crossing ``t = T``."""
        from dataclasses import replace

        new_basis = BSplineBasis.from_dt_s(
            self.T,
            self.dt_s,
            degree=int(self.spline_degree),
            right_unclamped=int(right_unclamped),
        )
        meta = dict(self.metadata)
        meta["right_unclamped"] = int(new_basis.right_unclamped)
        return replace(
            self,
            n_ts=int(new_basis.n_ts),
            right_unclamped=int(new_basis.right_unclamped),
            metadata=meta,
        )

    def save(self, path: str | Path, compression: str | None = "lzf") -> Path:
        """Save dataset to HDF5 (``.h5``/``.hdf5``, primary) or NumPy ``.npz``."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        suffix = out_path.suffix.lower()

        G_csr = self.G_x.tocsr()
        meta_json = json.dumps(self.metadata, default=_json_default)
        basis_json = (
            json.dumps(self.control_basis.to_dict(), default=_json_default)
            if self.control_basis is not None
            else ""
        )

        if suffix == ".npz":
            payload: dict[str, Any] = {
                "D": np.asarray(self.D, dtype=np.float64),
                "T": np.float64(self.T),
                "n_ts": np.int64(self.n_ts),
                "dt_s": np.float64(self.dt_s),
                "dt_r": np.float64(self.dt_r),
                "substeps_per_spline": np.int64(self.substeps_per_spline),
                "Gx_data": G_csr.data.astype(np.float64),
                "Gx_indices": G_csr.indices.astype(np.int32),
                "Gx_indptr": G_csr.indptr.astype(np.int32),
                "Gx_shape": np.asarray(G_csr.shape, dtype=np.int64),
                "b_x": np.asarray(self.b_x, dtype=np.float64),
                "dof_coords": np.asarray(self.dof_coords, dtype=np.float64),
                "metadata_json": np.array(meta_json),
                "control_basis_json": np.array(basis_json),
                "pde_form": np.array(str(self.pde_form)),
                "bc_type": np.array(str(self.bc_type)),
                "spline_degree": np.int64(self.spline_degree),
                "right_unclamped": np.int64(self.right_unclamped),
            }
            if self.U_rec is not None:
                payload["U_rec"] = np.asarray(self.U_rec, dtype=np.float64)
            if self.receiver_coords is not None:
                payload["receiver_coords"] = np.asarray(self.receiver_coords, dtype=np.float64)
            if self.S_normal is not None:
                payload["S_normal"] = np.asarray(self.S_normal, dtype=np.float64)
            if self.S_one is not None:
                payload["S_one"] = np.asarray(self.S_one, dtype=np.float64)
            if self.S_x1 is not None:
                payload["S_x1"] = np.asarray(self.S_x1, dtype=np.float64)
            if self.S_x2 is not None:
                payload["S_x2"] = np.asarray(self.S_x2, dtype=np.float64)
            if self.receiver_weights is not None:
                payload["receiver_weights"] = np.asarray(self.receiver_weights, dtype=np.float64)
            if self.b_x_coords is not None:
                payload["b_x_coords"] = np.asarray(self.b_x_coords, dtype=np.float64)
            if self.d_normal is not None:
                payload["d_normal"] = np.asarray(self.d_normal, dtype=np.float64)
            np.savez(out_path, **payload)
            return out_path

        if suffix in (".h5", ".hdf5"):
            import h5py

            chunks = (self.n_xs, min(self.n_xs, 16), self.n_tr)
            with h5py.File(out_path, "w") as hf:
                hf.create_dataset(
                    "D",
                    data=np.asarray(self.D, dtype=np.float64),
                    dtype="float64",
                    chunks=chunks,
                    compression=compression,
                )
                hf.create_dataset("b_x", data=np.asarray(self.b_x, dtype=np.float64), dtype="float64")
                hf.create_dataset(
                    "dof_coords", data=np.asarray(self.dof_coords, dtype=np.float64), dtype="float64"
                )
                if self.U_rec is not None:
                    u_arr = np.asarray(self.U_rec, dtype=np.float64)
                    u_chunks = (u_arr.shape[0], min(u_arr.shape[1], 16), u_arr.shape[2])
                    hf.create_dataset(
                        "U_rec", data=u_arr, dtype="float64", chunks=u_chunks, compression=compression
                    )
                if self.receiver_coords is not None:
                    hf.create_dataset(
                        "receiver_coords",
                        data=np.asarray(self.receiver_coords, dtype=np.float64),
                        dtype="float64",
                    )
                if self.S_normal is not None:
                    hf.create_dataset(
                        "S_normal",
                        data=np.asarray(self.S_normal, dtype=np.float64),
                        dtype="float64",
                    )
                if self.S_one is not None:
                    hf.create_dataset(
                        "S_one",
                        data=np.asarray(self.S_one, dtype=np.float64),
                        dtype="float64",
                    )
                if self.S_x1 is not None:
                    hf.create_dataset(
                        "S_x1",
                        data=np.asarray(self.S_x1, dtype=np.float64),
                        dtype="float64",
                    )
                if self.S_x2 is not None:
                    hf.create_dataset(
                        "S_x2",
                        data=np.asarray(self.S_x2, dtype=np.float64),
                        dtype="float64",
                    )
                if self.receiver_weights is not None:
                    hf.create_dataset(
                        "receiver_weights",
                        data=np.asarray(self.receiver_weights, dtype=np.float64),
                        dtype="float64",
                    )
                if self.b_x_coords is not None:
                    hf.create_dataset(
                        "b_x_coords",
                        data=np.asarray(self.b_x_coords, dtype=np.float64),
                        dtype="float64",
                    )
                if self.d_normal is not None:
                    hf.create_dataset(
                        "d_normal",
                        data=np.asarray(self.d_normal, dtype=np.float64),
                        dtype="float64",
                    )
                grp = hf.create_group("G_x")
                grp.create_dataset("data", data=G_csr.data.astype(np.float64), dtype="float64")
                grp.create_dataset("indices", data=G_csr.indices.astype(np.int32), dtype="int32")
                grp.create_dataset("indptr", data=G_csr.indptr.astype(np.int32), dtype="int32")
                grp.attrs["shape"] = np.asarray(G_csr.shape, dtype=np.int64)

                hf.attrs["T"] = float(self.T)
                hf.attrs["n_ts"] = int(self.n_ts)
                hf.attrs["dt_s"] = float(self.dt_s)
                hf.attrs["dt_r"] = float(self.dt_r)
                hf.attrs["substeps_per_spline"] = int(self.substeps_per_spline)
                hf.attrs["pde_form"] = str(self.pde_form)
                hf.attrs["bc_type"] = str(self.bc_type)
                hf.attrs["spline_degree"] = int(self.spline_degree)
                hf.attrs["right_unclamped"] = int(self.right_unclamped)
                hf.attrs["metadata_json"] = meta_json
                if basis_json:
                    hf.attrs["control_basis_json"] = basis_json
            return out_path

        raise ValueError(f"Unsupported archive suffix {suffix!r}; use '.h5', '.hdf5', or '.npz'.")

    @classmethod
    def load(cls, path: str | Path) -> TraceDataset:
        """Load a previously saved ``TraceDataset`` from HDF5 or ``.npz``."""
        in_path = Path(path)
        suffix = in_path.suffix.lower()

        if suffix == ".npz":
            with np.load(in_path, allow_pickle=False) as data:
                G_csr = sp.csr_matrix(
                    (
                        data["Gx_data"].astype(np.float64),
                        data["Gx_indices"].astype(np.int32),
                        data["Gx_indptr"].astype(np.int32),
                    ),
                    shape=tuple(int(s) for s in data["Gx_shape"]),
                    dtype=np.float64,
                )
                meta = json.loads(str(data["metadata_json"]))
                cb_json = str(data["control_basis_json"]) if "control_basis_json" in data else ""
                cb = control_basis_from_dict(json.loads(cb_json)) if cb_json else None
                U_rec = np.asarray(data["U_rec"], dtype=np.float64) if "U_rec" in data else None
                rec_coords = (
                    np.asarray(data["receiver_coords"], dtype=np.float64)
                    if "receiver_coords" in data
                    else None
                )
                pde_form = str(data["pde_form"])
                bc_type: Any = str(data["bc_type"])
                S_normal = (
                    np.asarray(data["S_normal"], dtype=np.float64) if "S_normal" in data else None
                )
                S_one = np.asarray(data["S_one"], dtype=np.float64) if "S_one" in data else None
                S_x1 = np.asarray(data["S_x1"], dtype=np.float64) if "S_x1" in data else None
                S_x2 = np.asarray(data["S_x2"], dtype=np.float64) if "S_x2" in data else None
                rec_weights = (
                    np.asarray(data["receiver_weights"], dtype=np.float64)
                    if "receiver_weights" in data
                    else None
                )
                b_x_coords = (
                    np.asarray(data["b_x_coords"], dtype=np.float64)
                    if "b_x_coords" in data
                    else None
                )
                d_normal = (
                    np.asarray(data["d_normal"], dtype=np.float64) if "d_normal" in data else None
                )
                spline_degree = int(data["spline_degree"])
                right_unclamped = int(data["right_unclamped"])
                return cls(
                    D=np.asarray(data["D"], dtype=np.float64),
                    T=float(data["T"]),
                    n_ts=int(data["n_ts"]),
                    dt_s=float(data["dt_s"]),
                    dt_r=float(data["dt_r"]),
                    substeps_per_spline=int(data["substeps_per_spline"]),
                    G_x=G_csr.tocsc(),
                    b_x=np.asarray(data["b_x"], dtype=np.float64),
                    dof_coords=np.asarray(data["dof_coords"], dtype=np.float64),
                    metadata=meta,
                    control_basis=cb,
                    U_rec=U_rec,
                    receiver_coords=rec_coords,
                    pde_form=pde_form,
                    bc_type=bc_type,
                    S_normal=S_normal,
                    S_one=S_one,
                    S_x1=S_x1,
                    S_x2=S_x2,
                    receiver_weights=rec_weights,
                    b_x_coords=b_x_coords,
                    d_normal=d_normal,
                    spline_degree=spline_degree,
                    right_unclamped=right_unclamped,
                )

        if suffix in (".h5", ".hdf5"):
            import h5py

            with h5py.File(in_path, "r") as hf:
                D = np.asarray(hf["D"][:], dtype=np.float64)
                b_x = np.asarray(hf["b_x"][:], dtype=np.float64)
                dof_coords = np.asarray(hf["dof_coords"][:], dtype=np.float64)
                U_rec = np.asarray(hf["U_rec"][:], dtype=np.float64) if "U_rec" in hf else None
                rec_coords = (
                    np.asarray(hf["receiver_coords"][:], dtype=np.float64)
                    if "receiver_coords" in hf
                    else None
                )
                S_normal = (
                    np.asarray(hf["S_normal"][:], dtype=np.float64) if "S_normal" in hf else None
                )
                S_one = np.asarray(hf["S_one"][:], dtype=np.float64) if "S_one" in hf else None
                S_x1 = np.asarray(hf["S_x1"][:], dtype=np.float64) if "S_x1" in hf else None
                S_x2 = np.asarray(hf["S_x2"][:], dtype=np.float64) if "S_x2" in hf else None
                rec_weights = (
                    np.asarray(hf["receiver_weights"][:], dtype=np.float64)
                    if "receiver_weights" in hf
                    else None
                )
                b_x_coords = (
                    np.asarray(hf["b_x_coords"][:], dtype=np.float64)
                    if "b_x_coords" in hf
                    else None
                )
                d_normal = (
                    np.asarray(hf["d_normal"][:], dtype=np.float64) if "d_normal" in hf else None
                )
                grp = hf["G_x"]
                G_csr = sp.csr_matrix(
                    (
                        np.asarray(grp["data"][:], dtype=np.float64),
                        np.asarray(grp["indices"][:], dtype=np.int32),
                        np.asarray(grp["indptr"][:], dtype=np.int32),
                    ),
                    shape=tuple(int(s) for s in grp.attrs["shape"]),
                    dtype=np.float64,
                )
                meta = json.loads(str(hf.attrs["metadata_json"]))
                cb_json = str(hf.attrs.get("control_basis_json", ""))
                cb = control_basis_from_dict(json.loads(cb_json)) if cb_json else None
                pde_form = str(hf.attrs["pde_form"])
                bc_type_h5: Any = str(hf.attrs["bc_type"])
                spline_degree_h5 = int(hf.attrs["spline_degree"])
                right_unclamped_h5 = int(hf.attrs["right_unclamped"])
                return cls(
                    D=D,
                    T=float(hf.attrs["T"]),
                    n_ts=int(hf.attrs["n_ts"]),
                    dt_s=float(hf.attrs["dt_s"]),
                    dt_r=float(hf.attrs["dt_r"]),
                    substeps_per_spline=int(hf.attrs["substeps_per_spline"]),
                    G_x=G_csr.tocsc(),
                    b_x=b_x,
                    dof_coords=dof_coords,
                    metadata=meta,
                    control_basis=cb,
                    U_rec=U_rec,
                    receiver_coords=rec_coords,
                    pde_form=pde_form,
                    bc_type=bc_type_h5,
                    S_normal=S_normal,
                    S_one=S_one,
                    S_x1=S_x1,
                    S_x2=S_x2,
                    receiver_weights=rec_weights,
                    b_x_coords=b_x_coords,
                    d_normal=d_normal,
                    spline_degree=spline_degree_h5,
                    right_unclamped=right_unclamped_h5,
                )

        raise ValueError(f"Unsupported archive suffix {suffix!r}; use '.h5', '.hdf5', or '.npz'.")


@dataclass(frozen=True)
class WaveSolverWorkerFactory:
    """Picklable factory creating a local single-core ``(WaveSolverForwardAdapter, acquisition_space)``.

    Defaults to ``acquisition_mode="discrete_receivers"``, which pairs a fixed, ``c``-independent
    ``GeometricBoundaryBasis`` with point-sampled discrete receivers integrated via boundary
    quadrature (never using the FEM boundary submesh as the control basis). Set
    ``acquisition_mode="exact_galerkin"`` explicitly to retain the matched FEM ``C / C^T`` path
    for code verification.
    """

    mesh_factory: Callable[..., Any]
    time_config: Any
    solver_config: Any
    c: Any = 1.0
    gamma_tags: int | Sequence[int] | None = None
    acquisition_mode: str = "discrete_receivers"
    geom_basis: GeometricBoundaryBasis | GeometricSurfaceBasis | None = None
    receivers: DiscreteReceiverArray | DiscreteReceiverGrid2D | None = None
    receiver_oversampling: float = 2.0
    receiver_quadrature: str = "trapezoidal"
    source_quad_order: int = 6
    control_degree: int = 1
    lagrange_variant: str = "auto"
    coarse_factor: int | None = None
    coarse_mesh_order: int | None = None
    pde_form: str = "divergence"
    bc_type: Literal["neumann", "dirichlet"] = "neumann"
    dirichlet_tags: int | Sequence[int] | None = None
    enforce_h01: bool = True
    record_normal_flux: bool = False
    receiver_aperture_tags: int | Sequence[int] | None = None
    extended_receivers: DiscreteReceiverArray | DiscreteReceiverGrid2D | None = None
    normal_flux_mode: str = "auto"
    dirichlet_flux_mode: Literal["variational", "consistent_flux", "direct_gradient"] = "variational"

    def __post_init__(self) -> None:
        if self.acquisition_mode not in ("discrete_receivers", "exact_galerkin"):
            raise ValueError(
                f"Unsupported acquisition_mode {self.acquisition_mode!r}; "
                f"expected 'discrete_receivers' or 'exact_galerkin'."
            )
        if self.pde_form not in ("divergence", "non_divergence"):
            raise ValueError(
                f"Unsupported pde_form {self.pde_form!r}; "
                f"expected 'divergence' or 'non_divergence'."
            )
        if self.bc_type not in ("neumann", "dirichlet"):
            raise ValueError(
                f"Unsupported bc_type {self.bc_type!r}; expected 'neumann' or 'dirichlet'."
            )
        if self.normal_flux_mode not in ("auto", "galerkin", "discrete"):
            raise ValueError(
                f"Unsupported normal_flux_mode {self.normal_flux_mode!r}; "
                f"expected 'auto', 'galerkin', or 'discrete'."
            )
        if self.dirichlet_flux_mode not in ("variational", "consistent_flux", "direct_gradient"):
            raise ValueError(
                f"Unsupported dirichlet_flux_mode {self.dirichlet_flux_mode!r}; "
                f"expected 'variational', 'consistent_flux', or 'direct_gradient'."
            )
        if self.dirichlet_flux_mode != "variational" and self.acquisition_mode != "discrete_receivers":
            raise ValueError(
                f"dirichlet_flux_mode={self.dirichlet_flux_mode!r} requires acquisition_mode='discrete_receivers'."
            )
        if self.acquisition_mode == "discrete_receivers" and self.geom_basis is None:
            raise ValueError(
                "acquisition_mode='discrete_receivers' requires geom_basis (a GeometricBoundaryBasis). "
                "Pass geom_basis=... or explicitly opt into acquisition_mode='exact_galerkin' for code verification."
            )
        if (
            self.bc_type == "dirichlet"
            and self.enforce_h01
            and self.geom_basis is not None
            and (not self.geom_basis.curve.closed)
            and (not self.geom_basis.zero_endpoints)
        ):
            object.__setattr__(self, "geom_basis", self.geom_basis.with_zero_endpoints())

    def __call__(self) -> tuple[WaveSolverForwardAdapter, BoundaryControlSpace | GeometricAcquisitionSpace]:
        from mpi4py import MPI

        from bcm.spatial import coarsen_boundary_mesh_1d
        from wave_solver.solver import WaveSolver
        from wave_solver.sources import WaveProblem

        built = self.mesh_factory(comm=MPI.COMM_SELF)
        if hasattr(built, "mesh"):
            domain = built.mesh
            facet_tags = built.facet_tags
        else:
            domain = built
            facet_tags = None

        problem = WaveProblem(
            mesh=domain,
            c=self.c,
            facet_tags=facet_tags,
            pde_form=self.pde_form,
            bc_type=self.bc_type,
            dirichlet_tags=self.dirichlet_tags,
        )
        solver = WaveSolver(problem, self.time_config, self.solver_config)
        solver.assemble()
        adapter = WaveSolverForwardAdapter(solver)

        use_zero_ep = self.bc_type == "dirichlet" and self.enforce_h01

        if self.acquisition_mode == "discrete_receivers":
            assert self.geom_basis is not None
            acq = GeometricAcquisitionSpace.build(
                domain,
                solver.V,
                self.geom_basis,
                receivers=self.receivers,
                receiver_oversampling=self.receiver_oversampling,
                receiver_quadrature=self.receiver_quadrature,
                facet_tags=facet_tags,
                gamma_tags=self.gamma_tags,
                source_quad_order=self.source_quad_order,
            )
            space_out: BoundaryControlSpace | GeometricAcquisitionSpace = acq
        else:
            if self.coarse_factor is None:
                cs = BoundaryControlSpace.from_domain(
                    domain,
                    solver.V,
                    facet_tags=facet_tags,
                    gamma_tags=self.gamma_tags,
                    control_degree=self.control_degree,
                    lagrange_variant=self.lagrange_variant,
                    zero_endpoints=use_zero_ep,
                )
            else:
                fem_deg = int(solver.V.element.basix_element.degree)
                cs_fine = BoundaryControlSpace.from_domain(
                    domain,
                    solver.V,
                    facet_tags=facet_tags,
                    gamma_tags=self.gamma_tags,
                    control_degree=fem_deg,
                    lagrange_variant=self.lagrange_variant,
                )
                coarse_mesh = coarsen_boundary_mesh_1d(
                    cs_fine.submesh, factor=self.coarse_factor, mesh_order=self.coarse_mesh_order
                )
                cs = BoundaryControlSpace.from_coarse_boundary_mesh(
                    domain,
                    solver.V,
                    coarse_mesh,
                    facet_tags=facet_tags,
                    gamma_tags=self.gamma_tags,
                    control_degree=self.control_degree,
                    lagrange_variant=self.lagrange_variant,
                    zero_endpoints=use_zero_ep,
                )
            space_out = cs

        if self.bc_type == "dirichlet":
            b_dofs = solver.dirichlet_boundary_dofs
            assert b_dofs is not None
            adapter.dirichlet_flux_mode = str(self.dirichlet_flux_mode)
            adapter.P_dirichlet = assemble_dirichlet_prolongation(
                domain,
                solver.V,
                space_out,
                b_dofs,
                facet_tags=facet_tags,
                gamma_tags=self.gamma_tags,
                dirichlet_tags=self.dirichlet_tags,
                enforce_zero_on_partial_endpoints=self.enforce_h01,
                projection="l2" if self.dirichlet_flux_mode != "variational" else "nodal",
            )
            if self.receiver_aperture_tags is None and self.extended_receivers is None:
                is_partial_gamma = (
                    isinstance(space_out, GeometricAcquisitionSpace)
                    and hasattr(space_out.geom_basis, "curve")
                    and not space_out.geom_basis.curve.closed
                )
                if (not is_partial_gamma) and self.gamma_tags is not None and facet_tags is not None:
                    from dolfinx import mesh as dmesh
                    from wave_solver.meshing import OBSTACLE_TAG

                    gamma_set = (
                        {int(self.gamma_tags)}
                        if isinstance(self.gamma_tags, (int, np.integer))
                        else {int(t) for t in self.gamma_tags}
                    )
                    if self.dirichlet_tags is not None:
                        outer_tags = (
                            {int(self.dirichlet_tags)}
                            if isinstance(self.dirichlet_tags, (int, np.integer))
                            else {int(t) for t in self.dirichlet_tags}
                        ) - {OBSTACLE_TAG}
                    else:
                        tdim = domain.topology.dim
                        fdim = tdim - 1
                        domain.topology.create_connectivity(fdim, tdim)
                        ext_facets = dmesh.exterior_facet_indices(domain.topology)
                        ext_mask = np.isin(facet_tags.indices, ext_facets)
                        outer_tags = {
                            int(t) for t in np.unique(facet_tags.values[ext_mask])
                        } - {OBSTACLE_TAG}
                    is_partial_gamma = bool(outer_tags - gamma_set)
                if is_partial_gamma:
                    warnings.warn(
                        "receiver_aperture_tags was omitted on a partial-boundary D-to-N setup; "
                        "S_one/S_x1/S_x2 will be truncated to Gamma rather than an extended "
                        "causal aperture R superset Gamma, which breaks Stage 0 volume and "
                        "harmonic functional identities once waves exit Gamma.",
                        UserWarning,
                        stacklevel=2,
                    )
            r_tags = (
                self.receiver_aperture_tags
                if self.receiver_aperture_tags is not None
                else self.gamma_tags
            )
            if self.dirichlet_flux_mode == "variational":
                adapter.Phi_R_dirichlet = assemble_dirichlet_receiver_weights(
                    domain,
                    solver.V,
                    b_dofs,
                    facet_tags=facet_tags,
                    receiver_tags=r_tags,
                    pde_form=self.pde_form,
                )
            else:
                assert isinstance(space_out, GeometricAcquisitionSpace)
                if self.extended_receivers is not None:
                    rec_R = self.extended_receivers
                    same_R = False
                elif self.receiver_aperture_tags is None or self.receiver_aperture_tags == self.gamma_tags:
                    rec_R = space_out.receivers
                    same_R = True
                else:
                    raise ValueError(
                        f"dirichlet_flux_mode={self.dirichlet_flux_mode!r} with extended "
                        f"receiver_aperture_tags={self.receiver_aperture_tags!r} requires "
                        f"extended_receivers (DiscreteReceiverArray on R)."
                    )
                adapter.W_R_dirichlet_discrete = assemble_dirichlet_discrete_receiver_weights(
                    rec_R, pde_form=self.pde_form
                )
                if self.dirichlet_flux_mode == "direct_gradient":
                    adapter.E_dnu_gamma, _ = assemble_dirichlet_direct_flux_matrix(
                        domain,
                        solver.V,
                        space_out.receivers.coords,
                        space_out.receivers.outward_normals,
                        c=self.c,
                        pde_form=self.pde_form,
                        facet_tags=facet_tags,
                        gamma_tags=self.gamma_tags,
                    )
                    if same_R:
                        adapter.E_dnu_R = adapter.E_dnu_gamma
                    else:
                        adapter.E_dnu_R, _ = assemble_dirichlet_direct_flux_matrix(
                            domain,
                            solver.V,
                            rec_R.coords,
                            rec_R.outward_normals,
                            c=self.c,
                            pde_form=self.pde_form,
                            facet_tags=facet_tags,
                            gamma_tags=r_tags,
                        )
                else:
                    adapter.consistent_flux_gamma = assemble_dirichlet_consistent_flux_operator(
                        domain,
                        solver.V,
                        b_dofs,
                        space_out.receivers.coords,
                        facet_tags=facet_tags,
                        gamma_tags=self.gamma_tags,
                        dirichlet_tags=self.dirichlet_tags,
                    )
                    if same_R:
                        adapter.consistent_flux_R = adapter.consistent_flux_gamma
                    else:
                        adapter.consistent_flux_R = assemble_dirichlet_consistent_flux_operator(
                            domain,
                            solver.V,
                            b_dofs,
                            rec_R.coords,
                            facet_tags=facet_tags,
                            gamma_tags=r_tags,
                            dirichlet_tags=self.dirichlet_tags,
                        )
        elif self.record_normal_flux:
            if self.receiver_aperture_tags is None and self.extended_receivers is None:
                is_partial_gamma = (
                    isinstance(space_out, GeometricAcquisitionSpace)
                    and hasattr(space_out.geom_basis, "curve")
                    and not space_out.geom_basis.curve.closed
                )
                if (not is_partial_gamma) and self.gamma_tags is not None and facet_tags is not None:
                    from dolfinx import mesh as dmesh
                    from wave_solver.meshing import OBSTACLE_TAG

                    gamma_set = (
                        {int(self.gamma_tags)}
                        if isinstance(self.gamma_tags, (int, np.integer))
                        else {int(t) for t in self.gamma_tags}
                    )
                    if self.dirichlet_tags is not None:
                        outer_tags = (
                            {int(self.dirichlet_tags)}
                            if isinstance(self.dirichlet_tags, (int, np.integer))
                            else {int(t) for t in self.dirichlet_tags}
                        ) - {OBSTACLE_TAG}
                    else:
                        tdim = domain.topology.dim
                        fdim = tdim - 1
                        domain.topology.create_connectivity(fdim, tdim)
                        ext_facets = dmesh.exterior_facet_indices(domain.topology)
                        ext_mask = np.isin(facet_tags.indices, ext_facets)
                        outer_tags = {
                            int(t) for t in np.unique(facet_tags.values[ext_mask])
                        } - {OBSTACLE_TAG}
                    is_partial_gamma = bool(outer_tags - gamma_set)
                if is_partial_gamma:
                    warnings.warn(
                        "receiver_aperture_tags was omitted on a partial-boundary D-to-N setup; "
                        "S_one/S_x1/S_x2 will be truncated to Gamma rather than an extended "
                        "causal aperture R superset Gamma, which breaks Stage 0 volume and "
                        "harmonic functional identities once waves exit Gamma.",
                        UserWarning,
                        stacklevel=2,
                    )
            r_tags = (
                self.receiver_aperture_tags
                if self.receiver_aperture_tags is not None
                else self.gamma_tags
            )
            use_discrete_flux = self.normal_flux_mode == "discrete" or (
                self.normal_flux_mode == "auto" and self.extended_receivers is not None
            )
            if use_discrete_flux:
                rec_R = (
                    self.extended_receivers
                    if self.extended_receivers is not None
                    else (
                        space_out.receivers
                        if isinstance(space_out, GeometricAcquisitionSpace)
                        else None
                    )
                )
                if rec_R is None:
                    raise ValueError(
                        "normal_flux_mode='discrete' requires extended_receivers or acquisition_mode='discrete_receivers'."
                    )
                adapter.W_dnu = assemble_normal_flux_operator(
                    domain,
                    solver.V,
                    facet_tags=facet_tags,
                    receiver_tags=r_tags,
                    receivers=rec_R,
                )
            else:
                adapter.W_dnu = assemble_normal_flux_operator(
                    domain,
                    solver.V,
                    facet_tags=facet_tags,
                    receiver_tags=r_tags,
                    quadrature_degree=getattr(self.solver_config, "quadrature_degree", None),
                )

        return adapter, space_out


def _set_single_thread_env() -> None:
    """Enforce single-threaded BLAS/OpenMP inside spawned worker processes."""
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"


def _extract_recording_operators(
    control_space: BoundaryControlSpace | GeometricAcquisitionSpace,
    store_receiver_traces: bool,
) -> tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix | None, sp.csr_matrix | None, str]:
    """Return ``(C_src, C_rec, E_rec, Q_rec, acquisition_mode)`` from an acquisition/control space."""
    if isinstance(control_space, GeometricAcquisitionSpace):
        return (
            control_space.C_src.tocsr(),
            control_space.C_rec.tocsr(),
            control_space.E_rec.tocsr() if store_receiver_traces else None,
            control_space.Q_rec.tocsr() if store_receiver_traces else None,
            "discrete_receivers",
        )
    if store_receiver_traces:
        raise ValueError(
            "store_receiver_traces=True requires GeometricAcquisitionSpace (discrete_receivers mode)."
        )
    C_csr = control_space.C.tocsr()
    return C_csr, C_csr, None, None, "exact_galerkin"


def _record_one_source(
    runner: Any,
    g_j: sp.csr_matrix,
    basis: BSplineBasis,
    grid: RecordingGrid,
    C_rec: sp.csr_matrix,
    *,
    time_resampling: str,
    E_rec: sp.csr_matrix | None,
    Q_rec: sp.csr_matrix | None,
    return_raw_receivers: bool,
    W_dnu: np.ndarray | sp.csr_matrix | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    has_normal = W_dnu is not None
    if isinstance(runner, WaveSolverForwardAdapter):
        out = runner.record_source(
            g_j=g_j,
            psi_0=basis.eval_psi0,
            grid=grid,
            C=C_rec,
            support_end=basis.support_end_psi0,
            time_resampling=time_resampling,
            E_rec=E_rec,
            Q_rec=Q_rec,
            return_raw_receivers=return_raw_receivers,
            W_dnu=W_dnu,
            return_normal_trace=has_normal,
        )
        if return_raw_receivers and has_normal:
            assert isinstance(out, tuple) and len(out) == 3
            return out[0], out[1], out[2]
        if return_raw_receivers:
            assert isinstance(out, tuple) and len(out) == 2
            return out[0], out[1], None
        if has_normal:
            assert isinstance(out, tuple) and len(out) == 2
            return out[0], None, out[1]
        assert isinstance(out, np.ndarray)
        return out, None, None

    if return_raw_receivers or has_normal:
        raise TypeError(
            "return_raw_receivers/W_dnu is only supported with WaveSolverForwardAdapter."
        )
    tr = runner.record_source(
        g_j=g_j,
        psi_0=basis.eval_psi0,
        grid=grid,
        C=C_rec,
        support_end=basis.support_end_psi0,
    )
    return tr, None, None


def _worker_record_chunk(
    args: tuple[Any, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, dict[str, Any] | None]:
    """Top-level picklable worker executing a disjoint subset of spatial sources on 1 core."""
    _set_single_thread_env()
    worker_factory, source_indices, basis, grid, return_spatial_meta, time_resampling, store_receiver_traces = args
    runner, control_space = worker_factory()
    try:
        is_dirichlet = (
            isinstance(runner, WaveSolverForwardAdapter) and runner.bc_type == "dirichlet"
        )
        if is_dirichlet:
            use_disc_flux = (
                runner.E_dnu_gamma is not None or runner.consistent_flux_gamma is not None
            )
            if store_receiver_traces and not use_disc_flux:
                raise ValueError(
                    "store_receiver_traces=True for bc_type='dirichlet' requires "
                    "dirichlet_flux_mode='consistent_flux' or 'direct_gradient'."
                )
            acq_mode = (
                "discrete_receivers"
                if isinstance(control_space, GeometricAcquisitionSpace)
                else "exact_galerkin"
            )
            P_dir = runner.P_dirichlet
            if P_dir is None:
                raise RuntimeError("Dirichlet runner is missing P_dirichlet prolongation matrix.")
            P_csc = P_dir.tocsc()
            phi_r = runner.Phi_R_dirichlet if not use_disc_flux else None
            w_r_disc = runner.W_R_dirichlet_discrete if use_disc_flux else None
            q_rec_d = (
                control_space.Q_rec.tocsr()
                if (use_disc_flux and isinstance(control_space, GeometricAcquisitionSpace))
                else None
            )
            n_xs = control_space.n_xs
            chunk = np.empty((n_xs, source_indices.size, grid.n_tr), dtype=np.float64)
            n_raw_d = (
                int(control_space.n_receivers)
                if (store_receiver_traces and isinstance(control_space, GeometricAcquisitionSpace))
                else 0
            )
            raw_chunk = (
                np.empty((n_raw_d, source_indices.size, grid.n_tr), dtype=np.float64)
                if n_raw_d > 0
                else None
            )
            n_s_d = (
                int(w_r_disc.shape[0])
                if w_r_disc is not None
                else (int(phi_r.shape[0]) if phi_r is not None else 0)
            )
            s_chunk = (
                np.empty((n_s_d, source_indices.size, grid.n_tr), dtype=np.float64)
                if n_s_d > 0
                else None
            )
            for local_k, j in enumerate(source_indices):
                out_d = runner.record_dirichlet_source(
                    p_j=P_csc.getcol(int(j)),
                    psi_0=basis.eval_psi0,
                    psi_0_d2=basis.eval_psi0_d2,
                    grid=grid,
                    P_rec=P_dir,
                    Phi_R=phi_r,
                    support_end=basis.support_end_psi0,
                    time_resampling=time_resampling,
                    Q_rec=q_rec_d,
                    E_dnu_gamma=runner.E_dnu_gamma,
                    E_dnu_R=runner.E_dnu_R,
                    consistent_flux_gamma=runner.consistent_flux_gamma,
                    consistent_flux_R=runner.consistent_flux_R,
                    W_R_discrete=w_r_disc,
                    return_raw_receivers=bool(raw_chunk is not None),
                    _emit_guardrails=False,
                )
                if raw_chunk is not None and s_chunk is not None:
                    assert isinstance(out_d, tuple) and len(out_d) == 3
                    chunk[:, local_k, :] = out_d[0]
                    raw_chunk[:, local_k, :] = out_d[1]
                    s_chunk[:, local_k, :] = out_d[2]
                elif raw_chunk is not None:
                    assert isinstance(out_d, tuple) and len(out_d) == 2
                    chunk[:, local_k, :] = out_d[0]
                    raw_chunk[:, local_k, :] = out_d[1]
                elif s_chunk is not None:
                    assert isinstance(out_d, tuple) and len(out_d) == 2
                    chunk[:, local_k, :] = out_d[0]
                    s_chunk[:, local_k, :] = out_d[1]
                else:
                    assert isinstance(out_d, np.ndarray)
                    chunk[:, local_k, :] = out_d
        else:
            C_src, C_rec, E_rec, Q_rec, acq_mode = _extract_recording_operators(
                control_space, store_receiver_traces
            )
            w_dnu = getattr(runner, "W_dnu", None)
            n_xs = control_space.n_xs
            chunk = np.empty((n_xs, source_indices.size, grid.n_tr), dtype=np.float64)
            raw_chunk = (
                np.empty((E_rec.shape[0], source_indices.size, grid.n_tr), dtype=np.float64)
                if (store_receiver_traces and E_rec is not None)
                else None
            )
            s_chunk = (
                np.empty((int(w_dnu.shape[0]), source_indices.size, grid.n_tr), dtype=np.float64)
                if w_dnu is not None
                else None
            )

            for local_k, j in enumerate(source_indices):
                proj, raw, s_tr = _record_one_source(
                    runner,
                    C_src.getrow(int(j)),
                    basis,
                    grid,
                    C_rec,
                    time_resampling=time_resampling,
                    E_rec=E_rec,
                    Q_rec=Q_rec,
                    return_raw_receivers=store_receiver_traces,
                    W_dnu=w_dnu,
                )
                chunk[:, local_k, :] = proj
                if raw_chunk is not None and raw is not None:
                    raw_chunk[:, local_k, :] = raw
                if s_chunk is not None and s_tr is not None:
                    s_chunk[:, local_k, :] = s_tr

        spatial_meta: dict[str, Any] | None = None
        if return_spatial_meta:
            dt_fem = (
                float(runner.solver.time_config.dt)
                if isinstance(runner, WaveSolverForwardAdapter)
                else None
            )
            pde_form_val = (
                str(runner.solver.problem.pde_form)
                if isinstance(runner, WaveSolverForwardAdapter)
                else str(getattr(worker_factory, "pde_form", "divergence"))
            )
            bc_type_val = (
                str(runner.bc_type)
                if isinstance(runner, WaveSolverForwardAdapter)
                else str(getattr(worker_factory, "bc_type", "neumann"))
            )
            b_x_coords_val = (
                np.vstack(control_space.coordinate_rhs())
                if isinstance(control_space, GeometricAcquisitionSpace)
                else getattr(control_space, "b_x_coords", None)
            )
            d_normal_val = (
                control_space.outward_normal_rhs()
                if isinstance(control_space, GeometricAcquisitionSpace)
                else getattr(control_space, "d_normal", None)
            )
            spatial_meta = {
                "G_x": control_space.G_x,
                "b_x": control_space.b_x,
                "dof_coords": control_space.dof_coords,
                "n_xs": control_space.n_xs,
                "n_fem": control_space.n_fem,
                "max_projection_distance": control_space.max_projection_distance,
                "acquisition_mode": acq_mode,
                "pde_form": pde_form_val,
                "bc_type": bc_type_val,
                "dirichlet_flux_mode": (
                    str(runner.dirichlet_flux_mode)
                    if isinstance(runner, WaveSolverForwardAdapter)
                    else str(getattr(worker_factory, "dirichlet_flux_mode", "variational"))
                ),
                "dirichlet_method": (
                    str(runner.dirichlet_method)
                    if isinstance(runner, WaveSolverForwardAdapter)
                    else str(
                        getattr(
                            getattr(worker_factory, "solver_config", None),
                            "dirichlet_method",
                            "lifting",
                        )
                    )
                ),
                "nitsche_gamma_factor": (
                    float(runner.solver.solver_config.nitsche_gamma_factor)
                    if isinstance(runner, WaveSolverForwardAdapter)
                    else (
                        float(worker_factory.solver_config.nitsche_gamma_factor)
                        if getattr(worker_factory, "solver_config", None) is not None
                        else None
                    )
                ),
                "dt_fem": dt_fem,
                "control_basis_dict": (
                    control_space.geom_basis.to_dict()
                    if isinstance(control_space, GeometricAcquisitionSpace)
                    else None
                ),
                "receiver_coords": (
                    control_space.receivers.coords
                    if isinstance(control_space, GeometricAcquisitionSpace)
                    else None
                ),
                "receiver_weights": (
                    control_space.receivers.weights
                    if isinstance(control_space, GeometricAcquisitionSpace)
                    else None
                ),
                "n_receivers": (
                    control_space.n_receivers
                    if isinstance(control_space, GeometricAcquisitionSpace)
                    else None
                ),
                "b_x_coords": b_x_coords_val,
                "d_normal": d_normal_val,
            }
        return source_indices, chunk, raw_chunk, s_chunk, spatial_meta
    finally:
        if hasattr(runner, "close"):
            runner.close()


def record_response_tensor(
    basis: BSplineBasis,
    grid: RecordingGrid,
    *,
    runner: ForwardRunnerProtocol | None = None,
    control_space: BoundaryControlSpace | GeometricAcquisitionSpace | None = None,
    worker_factory: Callable[[], tuple[ForwardRunnerProtocol, BoundaryControlSpace | GeometricAcquisitionSpace]] | None = None,
    n_workers: int = 1,
    n_xs: int | None = None,
    time_resampling: str = "auto",
    store_receiver_traces: bool = False,
    W_dnu: np.ndarray | sp.csr_matrix | None = None,
    pde_form: str | None = None,
    archive_path: str | Path | None = None,
    compression: str | None = "lzf",
    metadata: dict[str, Any] | None = None,
) -> TraceDataset:
    """Record the full projected Dirichlet trace tensor ``D[k, j, n]`` across all ``N_xs`` sources.

    Supports both ``GeometricAcquisitionSpace`` (discrete point-sampled receivers + boundary
    quadrature, default) and ``BoundaryControlSpace`` (exact-Galerkin code-verification mode).
    """
    if n_workers < 1:
        raise ValueError(f"n_workers must be >= 1, got {n_workers}")

    guardrails_checked = False
    if isinstance(runner, WaveSolverForwardAdapter):
        _warn_dton_temporal_guardrails(
            basis,
            runner.solver.time_config,
            runner.solver.solver_config,
            runner.bc_type,
            stacklevel=3,
        )
        guardrails_checked = True
    elif (
        worker_factory is not None
        and hasattr(worker_factory, "time_config")
        and hasattr(worker_factory, "solver_config")
        and hasattr(worker_factory, "bc_type")
    ):
        _warn_dton_temporal_guardrails(
            basis,
            worker_factory.time_config,
            worker_factory.solver_config,
            str(worker_factory.bc_type),
            stacklevel=3,
        )
        guardrails_checked = True

    t0 = time.perf_counter()
    extra_meta = dict(metadata) if metadata is not None else {}

    U_rec_all: np.ndarray | None = None
    S_raw_all: np.ndarray | None = None
    rec_coords: np.ndarray | None = None
    rec_weights: np.ndarray | None = None
    b_x_coords_val: np.ndarray | None = None
    d_normal_val: np.ndarray | None = None
    geom_basis_obj: GeometricBoundaryBasis | None = None
    acq_mode = "exact_galerkin"
    pde_form_val = str(pde_form) if pde_form is not None else "divergence"
    bc_type_val: Any = "neumann"
    dirichlet_flux_mode_val = "variational"
    dirichlet_method_val: str | None = None
    nitsche_gamma_val: float | None = None
    dt_fem_val: float | None = None
    n_receivers_val: int | None = None

    if n_workers == 1:
        created_locally = False
        if runner is None or control_space is None:
            if worker_factory is None:
                raise ValueError(
                    "Provide either (runner, control_space) or worker_factory."
                )
            runner, control_space = worker_factory()
            created_locally = True
            if (not guardrails_checked) and isinstance(runner, WaveSolverForwardAdapter):
                _warn_dton_temporal_guardrails(
                    basis,
                    runner.solver.time_config,
                    runner.solver.solver_config,
                    runner.bc_type,
                    stacklevel=3,
                )
                guardrails_checked = True
        try:
            is_dirichlet = (
                isinstance(runner, WaveSolverForwardAdapter) and runner.bc_type == "dirichlet"
            )
            if is_dirichlet:
                use_disc_flux = (
                    runner.E_dnu_gamma is not None or runner.consistent_flux_gamma is not None
                )
                dirichlet_flux_mode_val = str(runner.dirichlet_flux_mode)
                if store_receiver_traces and not use_disc_flux:
                    raise ValueError(
                        "store_receiver_traces=True for bc_type='dirichlet' requires "
                        "dirichlet_flux_mode='consistent_flux' or 'direct_gradient'."
                    )
                acq_mode = (
                    "discrete_receivers"
                    if isinstance(control_space, GeometricAcquisitionSpace)
                    else "exact_galerkin"
                )
                P_dir = runner.P_dirichlet
                if P_dir is None:
                    raise RuntimeError(
                        "Dirichlet runner is missing P_dirichlet prolongation matrix."
                    )
                P_csc = P_dir.tocsc()
                phi_r = runner.Phi_R_dirichlet if not use_disc_flux else None
                w_r_disc = runner.W_R_dirichlet_discrete if use_disc_flux else None
                q_rec_d = (
                    control_space.Q_rec.tocsr()
                    if (use_disc_flux and isinstance(control_space, GeometricAcquisitionSpace))
                    else None
                )
                n_src = control_space.n_xs
                D = np.empty((n_src, n_src, grid.n_tr), dtype=np.float64)
                if store_receiver_traces and isinstance(control_space, GeometricAcquisitionSpace):
                    U_rec_all = np.empty(
                        (control_space.n_receivers, n_src, grid.n_tr), dtype=np.float64
                    )
                n_s_d = (
                    int(w_r_disc.shape[0])
                    if w_r_disc is not None
                    else (int(phi_r.shape[0]) if phi_r is not None else 0)
                )
                if n_s_d > 0:
                    S_raw_all = np.empty((n_s_d, n_src, grid.n_tr), dtype=np.float64)
                for j in range(n_src):
                    out_d = runner.record_dirichlet_source(
                        p_j=P_csc.getcol(j),
                        psi_0=basis.eval_psi0,
                        psi_0_d2=basis.eval_psi0_d2,
                        grid=grid,
                        P_rec=P_dir,
                        Phi_R=phi_r,
                        support_end=basis.support_end_psi0,
                        time_resampling=time_resampling,
                        Q_rec=q_rec_d,
                        E_dnu_gamma=runner.E_dnu_gamma,
                        E_dnu_R=runner.E_dnu_R,
                        consistent_flux_gamma=runner.consistent_flux_gamma,
                        consistent_flux_R=runner.consistent_flux_R,
                        W_R_discrete=w_r_disc,
                        return_raw_receivers=bool(U_rec_all is not None),
                        _emit_guardrails=False,
                    )
                    if U_rec_all is not None and S_raw_all is not None:
                        assert isinstance(out_d, tuple) and len(out_d) == 3
                        D[:, j, :] = out_d[0]
                        U_rec_all[:, j, :] = out_d[1]
                        S_raw_all[:, j, :] = out_d[2]
                    elif U_rec_all is not None:
                        assert isinstance(out_d, tuple) and len(out_d) == 2
                        D[:, j, :] = out_d[0]
                        U_rec_all[:, j, :] = out_d[1]
                    elif S_raw_all is not None:
                        assert isinstance(out_d, tuple) and len(out_d) == 2
                        D[:, j, :] = out_d[0]
                        S_raw_all[:, j, :] = out_d[1]
                    else:
                        assert isinstance(out_d, np.ndarray)
                        D[:, j, :] = out_d
            else:
                C_src, C_rec, E_rec, Q_rec, acq_mode = _extract_recording_operators(
                    control_space, store_receiver_traces
                )
                w_dnu_eff = W_dnu if W_dnu is not None else getattr(runner, "W_dnu", None)
                n_src = control_space.n_xs
                D = np.empty((n_src, n_src, grid.n_tr), dtype=np.float64)
                if store_receiver_traces and E_rec is not None:
                    U_rec_all = np.empty((E_rec.shape[0], n_src, grid.n_tr), dtype=np.float64)
                if w_dnu_eff is not None:
                    S_raw_all = np.empty((int(w_dnu_eff.shape[0]), n_src, grid.n_tr), dtype=np.float64)

                for j in range(n_src):
                    proj, raw, s_tr = _record_one_source(
                        runner,
                        C_src.getrow(j),
                        basis,
                        grid,
                        C_rec,
                        time_resampling=time_resampling,
                        E_rec=E_rec,
                        Q_rec=Q_rec,
                        return_raw_receivers=store_receiver_traces,
                        W_dnu=w_dnu_eff,
                    )
                    D[:, j, :] = proj
                    if U_rec_all is not None and raw is not None:
                        U_rec_all[:, j, :] = raw
                    if S_raw_all is not None and s_tr is not None:
                        S_raw_all[:, j, :] = s_tr

            G_x = control_space.G_x
            b_x = control_space.b_x.copy()
            dof_coords = control_space.dof_coords.copy()
            n_fem = control_space.n_fem
            max_proj_dist = control_space.max_projection_distance
            if isinstance(control_space, GeometricAcquisitionSpace):
                geom_basis_obj = control_space.geom_basis
                rec_coords = control_space.receivers.coords.copy()
                rec_weights = control_space.receivers.weights.copy()
                n_receivers_val = control_space.n_receivers
                b_x_coords_val = np.vstack(control_space.coordinate_rhs())
                d_normal_val = control_space.outward_normal_rhs()
            else:
                b_x_coords_val = (
                    control_space.b_x_coords.copy()
                    if control_space.b_x_coords is not None
                    else None
                )
                d_normal_val = (
                    control_space.d_normal.copy()
                    if control_space.d_normal is not None
                    else None
                )
            if isinstance(runner, WaveSolverForwardAdapter):
                dt_fem_val = float(runner.solver.time_config.dt)
                bc_type_val = str(runner.bc_type)
                if bc_type_val == "dirichlet":
                    dirichlet_method_val = str(runner.dirichlet_method)
                    nitsche_gamma_val = float(runner.solver.solver_config.nitsche_gamma_factor)
                if pde_form is None:
                    pde_form_val = str(runner.solver.problem.pde_form)
        finally:
            if created_locally and hasattr(runner, "close"):
                runner.close()
    else:
        if worker_factory is None:
            raise ValueError(
                "Parallel recording (n_workers > 1) requires a picklable worker_factory."
            )
        if W_dnu is not None:
            raise ValueError(
                "For n_workers > 1, configure record_normal_flux=True on WaveSolverWorkerFactory "
                "instead of passing a process-local W_dnu."
            )
        if n_xs is None:
            if control_space is not None:
                n_src = control_space.n_xs
            elif getattr(worker_factory, "geom_basis", None) is not None:
                n_src = int(worker_factory.geom_basis.n_xs)  # type: ignore[union-attr]
            else:
                r_probe, cs_probe = worker_factory()
                try:
                    n_src = cs_probe.n_xs
                finally:
                    if hasattr(r_probe, "close"):
                        r_probe.close()
        else:
            n_src = int(n_xs)

        eff_workers = min(int(n_workers), n_src)
        chunks = [
            arr for arr in np.array_split(np.arange(n_src, dtype=np.int64), eff_workers) if arr.size > 0
        ]
        tasks = [
            (worker_factory, ch, basis, grid, idx == 0, time_resampling, store_receiver_traces)
            for idx, ch in enumerate(chunks)
        ]

        worker_env = dict(os.environ)
        for var in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            worker_env[var] = "1"

        D = np.empty((n_src, n_src, grid.n_tr), dtype=np.float64)
        spatial_meta: dict[str, Any] | None = None

        with tempfile.TemporaryDirectory(prefix="bcm_workers_") as tmpdir:
            tmp = Path(tmpdir)

            def _run_subprocess_worker(
                worker_idx: int, task_args: Any
            ) -> tuple[np.ndarray, Path, Path | None, Path | None, dict[str, Any] | None]:
                task_pkl = tmp / f"task_{worker_idx}.pkl"
                chunk_npy = tmp / f"chunk_{worker_idx}.npy"
                meta_pkl = tmp / f"meta_{worker_idx}.pkl"
                raw_npy = tmp / f"raw_{worker_idx}.npy"
                s_npy = tmp / f"s_{worker_idx}.npy"
                with task_pkl.open("wb") as fh:
                    pickle.dump(task_args, fh, protocol=pickle.HIGHEST_PROTOCOL)

                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "bcm._worker",
                        str(task_pkl),
                        str(chunk_npy),
                        str(meta_pkl),
                        str(raw_npy),
                        str(s_npy),
                    ],
                    env=worker_env,
                    capture_output=True,
                    text=True,
                )
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"BC worker {worker_idx} failed (exit code {proc.returncode}):\n"
                        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                    )

                with meta_pkl.open("rb") as fh:
                    meta_obj = pickle.load(fh)
                raw_path = raw_npy if meta_obj.get("has_raw_chunk", False) else None
                s_path = s_npy if meta_obj.get("has_s_chunk", False) else None
                return meta_obj["source_indices"], chunk_npy, raw_path, s_path, meta_obj["spatial_meta"]

            with concurrent.futures.ThreadPoolExecutor(max_workers=len(tasks)) as pool:
                futures = [
                    pool.submit(_run_subprocess_worker, w_idx, task_args)
                    for w_idx, task_args in enumerate(tasks)
                ]
                for fut in futures:
                    src_idx, chunk_path, raw_path, s_path, meta_part = fut.result()
                    D[:, src_idx, :] = np.load(chunk_path)
                    if raw_path is not None:
                        raw_part = np.load(raw_path)
                        if U_rec_all is None:
                            U_rec_all = np.empty((raw_part.shape[0], n_src, grid.n_tr), dtype=np.float64)
                        U_rec_all[:, src_idx, :] = raw_part
                    if s_path is not None:
                        s_part = np.load(s_path)
                        if S_raw_all is None:
                            S_raw_all = np.empty((s_part.shape[0], n_src, grid.n_tr), dtype=np.float64)
                        S_raw_all[:, src_idx, :] = s_part
                    if meta_part is not None:
                        spatial_meta = meta_part

        assert spatial_meta is not None
        G_x = spatial_meta["G_x"]
        b_x = spatial_meta["b_x"]
        dof_coords = spatial_meta["dof_coords"]
        n_fem = int(spatial_meta["n_fem"])
        max_proj_dist = float(spatial_meta["max_projection_distance"])
        acq_mode = str(spatial_meta.get("acquisition_mode", "exact_galerkin"))
        bc_type_val = str(spatial_meta.get("bc_type", "neumann"))
        dirichlet_flux_mode_val = str(spatial_meta.get("dirichlet_flux_mode", "variational"))
        dirichlet_method_val = (
            str(spatial_meta.get("dirichlet_method", "lifting"))
            if bc_type_val == "dirichlet"
            else None
        )
        raw_ngf = spatial_meta.get("nitsche_gamma_factor")
        nitsche_gamma_val = (
            float(raw_ngf) if (bc_type_val == "dirichlet" and raw_ngf is not None) else None
        )
        if pde_form is None:
            pde_form_val = str(spatial_meta.get("pde_form", "divergence"))
        dt_fem_val = spatial_meta.get("dt_fem")
        n_receivers_val = spatial_meta.get("n_receivers")
        rec_coords = spatial_meta.get("receiver_coords")
        rec_weights = spatial_meta.get("receiver_weights")
        b_x_coords_val = spatial_meta.get("b_x_coords")
        d_normal_val = spatial_meta.get("d_normal")
        cb_dict = spatial_meta.get("control_basis_dict")
        if cb_dict is not None:
            geom_basis_obj = control_basis_from_dict(cb_dict)

    S_normal_all: np.ndarray | None = None
    S_one_all: np.ndarray | None = None
    S_x1_all: np.ndarray | None = None
    S_x2_all: np.ndarray | None = None
    if S_raw_all is not None:
        if bc_type_val == "dirichlet":
            S_one_all = S_raw_all[0].copy()
            if S_raw_all.shape[0] >= 3:
                S_x1_all = S_raw_all[1].copy()
                S_x2_all = S_raw_all[2].copy()
        else:
            S_normal_all = S_raw_all

    elapsed = time.perf_counter() - t0
    data_prov = dict(extra_meta.get("data_provenance", {}))
    data_prov.update(
        {
            "acquisition_mode": acq_mode,
            "pde_form": pde_form_val,
            "bc_type": bc_type_val,
            "dirichlet_flux_mode": dirichlet_flux_mode_val if bc_type_val == "dirichlet" else None,
            "dirichlet_method": dirichlet_method_val if bc_type_val == "dirichlet" else None,
            "nitsche_gamma_factor": (
                float(nitsche_gamma_val)
                if (
                    bc_type_val == "dirichlet"
                    and dirichlet_method_val == "nitsche"
                    and nitsche_gamma_val is not None
                )
                else None
            ),
            "time_resampling": time_resampling,
            "n_fem": int(n_fem),
            "n_receivers": int(n_receivers_val) if n_receivers_val is not None else None,
            "dt_fem": float(dt_fem_val) if dt_fem_val is not None else None,
            "n_workers": int(n_workers),
            "record_wall_time": float(elapsed),
            "max_projection_distance": float(max_proj_dist),
            "has_normal_flux": S_normal_all is not None,
            "has_dirichlet_flux_integrals": S_one_all is not None,
        }
    )
    inv_disc = {
        "n_xs": int(D.shape[0]),
        "n_ts": int(basis.n_ts),
        "spline_degree": int(basis.degree),
        "right_unclamped": int(basis.right_unclamped),
        "T": float(basis.T),
        "dt_s": float(basis.dt_s),
        "dt_r": float(grid.dt_r),
        "n_tr": int(grid.n_tr),
        "has_geometric_basis": geom_basis_obj is not None,
    }
    extra_meta.update(
        {
            "n_xs": int(D.shape[0]),
            "n_fem": int(n_fem),
            "n_tr": int(grid.n_tr),
            "spline_degree": int(basis.degree),
            "right_unclamped": int(basis.right_unclamped),
            "n_workers": int(n_workers),
            "record_wall_time": float(elapsed),
            "max_projection_distance": float(max_proj_dist),
            "acquisition_mode": acq_mode,
            "pde_form": pde_form_val,
            "bc_type": bc_type_val,
            "data_provenance": data_prov,
            "inversion_discretization": inv_disc,
        }
    )

    dataset = TraceDataset(
        D=D,
        T=basis.T,
        n_ts=basis.n_ts,
        dt_s=basis.dt_s,
        dt_r=grid.dt_r,
        substeps_per_spline=grid.substeps_per_spline,
        G_x=G_x,
        b_x=b_x,
        dof_coords=dof_coords,
        metadata=extra_meta,
        control_basis=geom_basis_obj,
        U_rec=U_rec_all,
        receiver_coords=rec_coords,
        pde_form=pde_form_val,
        bc_type=bc_type_val,
        S_normal=S_normal_all,
        S_one=S_one_all,
        S_x1=S_x1_all,
        S_x2=S_x2_all,
        receiver_weights=rec_weights,
        b_x_coords=b_x_coords_val,
        d_normal=d_normal_val,
        spline_degree=int(basis.degree),
        right_unclamped=int(basis.right_unclamped),
    )
    if archive_path is not None:
        dataset.save(archive_path, compression=compression)
    return dataset
