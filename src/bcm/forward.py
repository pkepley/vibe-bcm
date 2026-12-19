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
from typing import Any, Protocol

import numpy as np
from scipy.interpolate import CubicSpline
import scipy.sparse as sp

from bcm.boundary_basis import DiscreteReceiverArray, GeometricBoundaryBasis
from bcm.spatial import BoundaryControlSpace, GeometricAcquisitionSpace
from bcm.temporal import CubicBSplineBasis, RecordingGrid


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
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Run one forward solve for spatial source load ``g_j``.

        Returns ``D[:, j, :]`` of shape ``(N_xs, N_tr)``, or ``(D[:, j, :], U_rec[:, j, :])``
        when ``return_raw_receivers=True`` (requires ``E_rec`` and ``Q_rec``).
        """
        from petsc4py import PETSc

        if time_resampling not in ("auto", "exact_substeps", "cubic_spline"):
            raise ValueError(
                f"Unsupported time_resampling {time_resampling!r}; "
                f"expected 'auto', 'exact_substeps', or 'cubic_spline'."
            )
        if return_raw_receivers and (E_rec is None or Q_rec is None):
            raise ValueError("return_raw_receivers=True requires both E_rec and Q_rec.")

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

        if use_exact:
            substeps = self._substeps_per_record(grid)
            n_steps_2T = (grid.n_tr - 1) * substeps
            obs_trace = np.zeros((n_obs, grid.n_tr), dtype=np.float64)
            recorded = 0

            def _on_record_exact(rec_idx: int, _t_val: float, u_owned: np.ndarray) -> None:
                nonlocal recorded
                obs_trace[:, rec_idx] = obs_op @ u_owned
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
            recorded = 0

            def _on_record_spline(rec_idx: int, t_val: float, u_owned: np.ndarray) -> None:
                nonlocal recorded
                t_sim[rec_idx] = float(t_val)
                y_sim[:, rec_idx] = obs_op @ u_owned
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
            y_sim[:, 0] = 0.0
            # Causal cubic spline: zero initial value & zero initial slope (psi_0 ~ t^3/6)
            cs_interp = CubicSpline(t_sim, y_sim, axis=1, bc_type=("clamped", "not-a-knot"))
            obs_trace = np.asarray(cs_interp(grid.times), dtype=np.float64)
            obs_trace[:, 0] = 0.0

        if return_raw_receivers:
            assert Q_rec is not None
            proj_trace = np.asarray(Q_rec.tocsr() @ obs_trace, dtype=np.float64)
            proj_trace[:, 0] = 0.0
            return proj_trace, obs_trace
        return obs_trace

    def run_control_to_T(
        self,
        f_coeffs: np.ndarray,
        basis: CubicBSplineBasis,
        C: sp.csr_matrix,
        grid: RecordingGrid | None = None,
    ) -> np.ndarray:
        """Run the forward solver on ``[0, T]`` for a general control ``f = sum f_{i,j} psi_i phi_j``.

        Returns the final interior FEM DOF vector ``u^f(T)`` in ``float64`` for direct
        verification of the Blagoveshchenskii identity or independent wave-steering replay.
        """
        from petsc4py import PETSc

        n_xs = C.shape[0]
        F_mat = np.asarray(f_coeffs, dtype=np.float64).reshape(basis.n_ts, n_xs)
        CT = C.T.tocsr()
        dt_fem = float(self.solver.time_config.dt)

        if grid is not None and self._exact_substeps_if_commensurate(grid) is not None:
            substeps = self._substeps_per_record(grid)
            n_steps_T = (grid.n_tr_T - 1) * substeps
        else:
            ratio = basis.T / dt_fem
            n_steps_T = round(ratio)
            if abs(n_steps_T * dt_fem - basis.T) > 1e-9 * basis.T:
                raise ValueError(
                    f"T={basis.T} must be an integer multiple of solver dt_fem={dt_fem}."
                )

        n_owned = self.solver.V.dofmap.index_map.size_local * self.solver.V.dofmap.index_map_bs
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

        u_T = self.solver.solve_with_rhs_callable(
            rhs_fn=_rhs_fn,
            n_steps=n_steps_T,
            record_every=0,
            on_record=None,
            return_final_u=True,
            zero_initial_conditions=True,
        )
        assert u_T is not None
        return u_T

    def mass_inner_product(self, u1: np.ndarray, u2: np.ndarray) -> float:
        """Compute ``u1^T M_Omega u2`` using the underlying ``WaveSolver`` mass matrix."""
        return float(self.solver.mass_inner_product(u1, u2))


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

    @property
    def n_xs(self) -> int:
        return int(self.D.shape[0])

    @property
    def n_tr(self) -> int:
        return int(self.D.shape[2])

    @property
    def basis(self) -> CubicBSplineBasis:
        return CubicBSplineBasis(T=self.T, n_ts=self.n_ts)

    @property
    def grid(self) -> RecordingGrid:
        return self.basis.recording_grid(substeps_per_spline=self.substeps_per_spline)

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
            }
            if self.U_rec is not None:
                payload["U_rec"] = np.asarray(self.U_rec, dtype=np.float64)
            if self.receiver_coords is not None:
                payload["receiver_coords"] = np.asarray(self.receiver_coords, dtype=np.float64)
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
                cb = GeometricBoundaryBasis.from_dict(json.loads(cb_json)) if cb_json else None
                U_rec = np.asarray(data["U_rec"], dtype=np.float64) if "U_rec" in data else None
                rec_coords = (
                    np.asarray(data["receiver_coords"], dtype=np.float64)
                    if "receiver_coords" in data
                    else None
                )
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
                meta = json.loads(str(hf.attrs.get("metadata_json", "{}")))
                cb_json = str(hf.attrs.get("control_basis_json", ""))
                cb = GeometricBoundaryBasis.from_dict(json.loads(cb_json)) if cb_json else None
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
    geom_basis: GeometricBoundaryBasis | None = None
    receivers: DiscreteReceiverArray | None = None
    receiver_oversampling: float = 2.0
    receiver_quadrature: str = "trapezoidal"
    source_quad_order: int = 6
    control_degree: int = 1
    lagrange_variant: str = "auto"
    coarse_factor: int | None = None
    coarse_mesh_order: int | None = None

    def __post_init__(self) -> None:
        if self.acquisition_mode not in ("discrete_receivers", "exact_galerkin"):
            raise ValueError(
                f"Unsupported acquisition_mode {self.acquisition_mode!r}; "
                f"expected 'discrete_receivers' or 'exact_galerkin'."
            )
        if self.acquisition_mode == "discrete_receivers" and self.geom_basis is None:
            raise ValueError(
                "acquisition_mode='discrete_receivers' requires geom_basis (a GeometricBoundaryBasis). "
                "Pass geom_basis=... or explicitly opt into acquisition_mode='exact_galerkin' for code verification."
            )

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

        problem = WaveProblem(mesh=domain, c=self.c)
        solver = WaveSolver(problem, self.time_config, self.solver_config)
        solver.assemble()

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
            return WaveSolverForwardAdapter(solver), acq

        if self.coarse_factor is None:
            cs = BoundaryControlSpace.from_domain(
                domain,
                solver.V,
                facet_tags=facet_tags,
                gamma_tags=self.gamma_tags,
                control_degree=self.control_degree,
                lagrange_variant=self.lagrange_variant,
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
            )

        return WaveSolverForwardAdapter(solver), cs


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


def _record_one_source_compat(
    runner: Any,
    g_j: sp.csr_matrix,
    basis: CubicBSplineBasis,
    grid: RecordingGrid,
    C_rec: sp.csr_matrix,
    *,
    time_resampling: str,
    E_rec: sp.csr_matrix | None,
    Q_rec: sp.csr_matrix | None,
    return_raw_receivers: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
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
        )
        if return_raw_receivers:
            assert isinstance(out, tuple)
            return out[0], out[1]
        assert isinstance(out, np.ndarray)
        return out, None

    if return_raw_receivers:
        raise TypeError("return_raw_receivers=True is only supported with WaveSolverForwardAdapter.")
    tr = runner.record_source(
        g_j=g_j,
        psi_0=basis.eval_psi0,
        grid=grid,
        C=C_rec,
        support_end=basis.support_end_psi0,
    )
    return tr, None


def _worker_record_chunk(
    args: tuple[Any, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict[str, Any] | None]:
    """Top-level picklable worker executing a disjoint subset of spatial sources on 1 core."""
    _set_single_thread_env()
    worker_factory, source_indices, basis, grid, return_spatial_meta, time_resampling, store_receiver_traces = args
    runner, control_space = worker_factory()
    try:
        C_src, C_rec, E_rec, Q_rec, acq_mode = _extract_recording_operators(
            control_space, store_receiver_traces
        )
        n_xs = control_space.n_xs
        chunk = np.empty((n_xs, source_indices.size, grid.n_tr), dtype=np.float64)
        raw_chunk: np.ndarray | None = (
            np.empty((E_rec.shape[0], source_indices.size, grid.n_tr), dtype=np.float64)
            if (store_receiver_traces and E_rec is not None)
            else None
        )

        for local_k, j in enumerate(source_indices):
            proj, raw = _record_one_source_compat(
                runner,
                C_src.getrow(int(j)),
                basis,
                grid,
                C_rec,
                time_resampling=time_resampling,
                E_rec=E_rec,
                Q_rec=Q_rec,
                return_raw_receivers=store_receiver_traces,
            )
            chunk[:, local_k, :] = proj
            if raw_chunk is not None and raw is not None:
                raw_chunk[:, local_k, :] = raw

        spatial_meta: dict[str, Any] | None = None
        if return_spatial_meta:
            dt_fem = (
                float(runner.solver.time_config.dt)
                if isinstance(runner, WaveSolverForwardAdapter)
                else None
            )
            spatial_meta = {
                "G_x": control_space.G_x,
                "b_x": control_space.b_x,
                "dof_coords": control_space.dof_coords,
                "n_xs": control_space.n_xs,
                "n_fem": control_space.n_fem,
                "max_projection_distance": control_space.max_projection_distance,
                "acquisition_mode": acq_mode,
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
                "n_receivers": (
                    control_space.n_receivers
                    if isinstance(control_space, GeometricAcquisitionSpace)
                    else None
                ),
            }
        return source_indices, chunk, raw_chunk, spatial_meta
    finally:
        if hasattr(runner, "close"):
            runner.close()


def record_response_tensor(
    basis: CubicBSplineBasis,
    grid: RecordingGrid,
    *,
    runner: ForwardRunnerProtocol | None = None,
    control_space: BoundaryControlSpace | GeometricAcquisitionSpace | None = None,
    worker_factory: Callable[[], tuple[ForwardRunnerProtocol, BoundaryControlSpace | GeometricAcquisitionSpace]] | None = None,
    n_workers: int = 1,
    n_xs: int | None = None,
    time_resampling: str = "auto",
    store_receiver_traces: bool = False,
    archive_path: str | Path | None = None,
    compression: str | None = "lzf",
    metadata: dict[str, Any] | None = None,
) -> TraceDataset:
    """Record the full projected Dirichlet trace tensor ``D[k, j, n]`` across all ``N_xs`` sources.

    Supports both ``GeometricAcquisitionSpace`` (discrete point-sampled receivers + boundary
    quadrature, default) and legacy ``BoundaryControlSpace`` (exact Galerkin code-verification mode).
    """
    if n_workers < 1:
        raise ValueError(f"n_workers must be >= 1, got {n_workers}")

    t0 = time.perf_counter()
    extra_meta = dict(metadata) if metadata is not None else {}

    U_rec_all: np.ndarray | None = None
    rec_coords: np.ndarray | None = None
    geom_basis_obj: GeometricBoundaryBasis | None = None
    acq_mode = "exact_galerkin"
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
        try:
            C_src, C_rec, E_rec, Q_rec, acq_mode = _extract_recording_operators(
                control_space, store_receiver_traces
            )
            n_src = control_space.n_xs
            D = np.empty((n_src, n_src, grid.n_tr), dtype=np.float64)
            if store_receiver_traces and E_rec is not None:
                U_rec_all = np.empty((E_rec.shape[0], n_src, grid.n_tr), dtype=np.float64)

            for j in range(n_src):
                proj, raw = _record_one_source_compat(
                    runner,
                    C_src.getrow(j),
                    basis,
                    grid,
                    C_rec,
                    time_resampling=time_resampling,
                    E_rec=E_rec,
                    Q_rec=Q_rec,
                    return_raw_receivers=store_receiver_traces,
                )
                D[:, j, :] = proj
                if U_rec_all is not None and raw is not None:
                    U_rec_all[:, j, :] = raw

            G_x = control_space.G_x
            b_x = control_space.b_x.copy()
            dof_coords = control_space.dof_coords.copy()
            n_fem = control_space.n_fem
            max_proj_dist = control_space.max_projection_distance
            if isinstance(control_space, GeometricAcquisitionSpace):
                geom_basis_obj = control_space.geom_basis
                rec_coords = control_space.receivers.coords.copy()
                n_receivers_val = control_space.n_receivers
            if isinstance(runner, WaveSolverForwardAdapter):
                dt_fem_val = float(runner.solver.time_config.dt)
        finally:
            if created_locally and hasattr(runner, "close"):
                runner.close()
    else:
        if worker_factory is None:
            raise ValueError(
                "Parallel recording (n_workers > 1) requires a picklable worker_factory."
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
            ) -> tuple[np.ndarray, Path, Path | None, dict[str, Any] | None]:
                task_pkl = tmp / f"task_{worker_idx}.pkl"
                chunk_npy = tmp / f"chunk_{worker_idx}.npy"
                meta_pkl = tmp / f"meta_{worker_idx}.pkl"
                raw_npy = tmp / f"raw_{worker_idx}.npy"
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
                return meta_obj["source_indices"], chunk_npy, raw_path, meta_obj["spatial_meta"]

            with concurrent.futures.ThreadPoolExecutor(max_workers=len(tasks)) as pool:
                futures = [
                    pool.submit(_run_subprocess_worker, w_idx, task_args)
                    for w_idx, task_args in enumerate(tasks)
                ]
                for fut in futures:
                    src_idx, chunk_path, raw_path, meta_part = fut.result()
                    D[:, src_idx, :] = np.load(chunk_path)
                    if raw_path is not None:
                        raw_part = np.load(raw_path)
                        if U_rec_all is None:
                            U_rec_all = np.empty((raw_part.shape[0], n_src, grid.n_tr), dtype=np.float64)
                        U_rec_all[:, src_idx, :] = raw_part
                    if meta_part is not None:
                        spatial_meta = meta_part

        assert spatial_meta is not None
        G_x = spatial_meta["G_x"]
        b_x = spatial_meta["b_x"]
        dof_coords = spatial_meta["dof_coords"]
        n_fem = int(spatial_meta["n_fem"])
        max_proj_dist = float(spatial_meta["max_projection_distance"])
        acq_mode = str(spatial_meta.get("acquisition_mode", "exact_galerkin"))
        dt_fem_val = spatial_meta.get("dt_fem")
        n_receivers_val = spatial_meta.get("n_receivers")
        rec_coords = spatial_meta.get("receiver_coords")
        cb_dict = spatial_meta.get("control_basis_dict")
        if cb_dict is not None:
            geom_basis_obj = GeometricBoundaryBasis.from_dict(cb_dict)

    elapsed = time.perf_counter() - t0
    data_prov = dict(extra_meta.get("data_provenance", {}))
    data_prov.update(
        {
            "acquisition_mode": acq_mode,
            "time_resampling": time_resampling,
            "n_fem": int(n_fem),
            "n_receivers": int(n_receivers_val) if n_receivers_val is not None else None,
            "dt_fem": float(dt_fem_val) if dt_fem_val is not None else None,
            "n_workers": int(n_workers),
            "record_wall_time": float(elapsed),
            "max_projection_distance": float(max_proj_dist),
        }
    )
    inv_disc = {
        "n_xs": int(D.shape[0]),
        "n_ts": int(basis.n_ts),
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
            "n_workers": int(n_workers),
            "record_wall_time": float(elapsed),
            "max_projection_distance": float(max_proj_dist),
            "acquisition_mode": acq_mode,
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
    )
    if archive_path is not None:
        dataset.save(archive_path, compression=compression)
    return dataset
