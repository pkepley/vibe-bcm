"""Solver-agnostic forward recording interface, single-core multiprocessing, and HDF5/NPZ archiving."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import concurrent.futures
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import time
from typing import Any, Protocol

import numpy as np
import scipy.sparse as sp

from bcm.spatial import BoundaryControlSpace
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
    functions ``j = 0, ..., N_xs - 1``, decouples ``dt_fem`` from ``dt_r`` via exact integer
    substeps, enforces ``float64`` throughout, and evaluates ``C @ u`` only at recording times.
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

    def _substeps_per_record(self, grid: RecordingGrid) -> int:
        dt_fem = float(self.solver.time_config.dt)
        ratio = grid.dt_r / dt_fem
        substeps = round(ratio)
        if substeps < 1 or abs(substeps * dt_fem - grid.dt_r) > 1e-9 * grid.dt_r:
            raise ValueError(
                f"Recording interval dt_r={grid.dt_r:.6g} must be an integer multiple of "
                f"solver dt_fem={dt_fem:.6g} (got ratio {ratio:.6f})."
            )
        return int(substeps)

    def record_source(
        self,
        g_j: np.ndarray | sp.csr_matrix,
        psi_0: Callable[[float], float],
        grid: RecordingGrid,
        C: sp.csr_matrix,
        support_end: float | None = None,
    ) -> np.ndarray:
        """Run one forward solve for spatial source load ``g_j`` and return ``(N_xs, N_tr)`` trace."""
        from petsc4py import PETSc

        substeps = self._substeps_per_record(grid)
        n_steps_2T = (grid.n_tr - 1) * substeps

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

        n_xs = C.shape[0]
        trace = np.zeros((n_xs, grid.n_tr), dtype=np.float64)
        C_csr = C.tocsr()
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

        recorded = 0

        def _on_record(rec_idx: int, _t_val: float, u_owned: np.ndarray) -> None:
            nonlocal recorded
            trace[:, rec_idx] = C_csr @ u_owned
            recorded += 1

        self.solver.solve_with_rhs_callable(
            rhs_fn=_rhs_fn,
            n_steps=n_steps_2T,
            record_every=substeps,
            on_record=_on_record,
            return_final_u=False,
            zero_initial_conditions=True,
        )

        if recorded != grid.n_tr:
            raise RuntimeError(
                f"Expected {grid.n_tr} recorded trace samples, got {recorded}."
            )
        return trace

    def run_control_to_T(
        self,
        f_coeffs: np.ndarray,
        basis: CubicBSplineBasis,
        C: sp.csr_matrix,
        grid: RecordingGrid | None = None,
    ) -> np.ndarray:
        """Run the forward solver on ``[0, T]`` for a general control ``f = sum f_{i,j} psi_i phi_j``.

        Returns the final interior FEM DOF vector ``u^f(T)`` in ``float64`` for direct
        verification of the Blagoveshchenskii identity.
        """
        from petsc4py import PETSc

        n_xs = C.shape[0]
        F_mat = np.asarray(f_coeffs, dtype=np.float64).reshape(basis.n_ts, n_xs)
        CT = C.T.tocsr()
        dt_fem = float(self.solver.time_config.dt)

        if grid is not None:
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
    """Archived Boundary Control response tensor ``D`` and associated boundary metadata."""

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

        if suffix == ".npz":
            np.savez(
                out_path,
                D=np.asarray(self.D, dtype=np.float64),
                T=np.float64(self.T),
                n_ts=np.int64(self.n_ts),
                dt_s=np.float64(self.dt_s),
                dt_r=np.float64(self.dt_r),
                substeps_per_spline=np.int64(self.substeps_per_spline),
                Gx_data=G_csr.data.astype(np.float64),
                Gx_indices=G_csr.indices.astype(np.int32),
                Gx_indptr=G_csr.indptr.astype(np.int32),
                Gx_shape=np.asarray(G_csr.shape, dtype=np.int64),
                b_x=np.asarray(self.b_x, dtype=np.float64),
                dof_coords=np.asarray(self.dof_coords, dtype=np.float64),
                metadata_json=np.array(meta_json),
            )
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
                )

        if suffix in (".h5", ".hdf5"):
            import h5py

            with h5py.File(in_path, "r") as hf:
                D = np.asarray(hf["D"][:], dtype=np.float64)
                b_x = np.asarray(hf["b_x"][:], dtype=np.float64)
                dof_coords = np.asarray(hf["dof_coords"][:], dtype=np.float64)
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
                )

        raise ValueError(f"Unsupported archive suffix {suffix!r}; use '.h5', '.hdf5', or '.npz'.")


@dataclass(frozen=True)
class WaveSolverWorkerFactory:
    """Picklable factory creating a local single-core ``(WaveSolverForwardAdapter, BoundaryControlSpace)``.

    ``mesh_factory`` must be a picklable callable accepting ``comm=...`` and returning either
    a ``wave_solver.MeshBundle`` or a ``dolfinx.mesh.Mesh``.
    """

    mesh_factory: Callable[..., Any]
    time_config: Any
    solver_config: Any
    c: Any = 1.0
    gamma_tags: int | Sequence[int] | None = None
    control_degree: int = 1
    lagrange_variant: str = "auto"
    coarse_factor: int | None = None
    coarse_mesh_order: int | None = None

    def __call__(self) -> tuple[WaveSolverForwardAdapter, BoundaryControlSpace]:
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


def _worker_record_chunk(
    args: tuple[
        Callable[[], tuple[ForwardRunnerProtocol, BoundaryControlSpace]],
        np.ndarray,
        CubicBSplineBasis,
        RecordingGrid,
        bool,
    ],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any] | None]:
    """Top-level picklable worker executing a disjoint subset of spatial sources on 1 core."""
    _set_single_thread_env()
    worker_factory, source_indices, basis, grid, return_spatial_meta = args
    runner, control_space = worker_factory()
    try:
        C_csr = control_space.C.tocsr()
        n_xs = control_space.n_xs
        chunk = np.empty((n_xs, source_indices.size, grid.n_tr), dtype=np.float64)
        for local_k, j in enumerate(source_indices):
            chunk[:, local_k, :] = runner.record_source(
                g_j=C_csr.getrow(int(j)),
                psi_0=basis.eval_psi0,
                grid=grid,
                C=C_csr,
                support_end=basis.support_end_psi0,
            )

        spatial_meta: dict[str, Any] | None = None
        if return_spatial_meta:
            spatial_meta = {
                "G_x": control_space.G_x,
                "b_x": control_space.b_x,
                "dof_coords": control_space.dof_coords,
                "n_xs": control_space.n_xs,
                "n_fem": control_space.n_fem,
                "max_projection_distance": control_space.max_projection_distance,
            }
        return source_indices, chunk, spatial_meta
    finally:
        if hasattr(runner, "close"):
            runner.close()


def record_response_tensor(
    basis: CubicBSplineBasis,
    grid: RecordingGrid,
    *,
    runner: ForwardRunnerProtocol | None = None,
    control_space: BoundaryControlSpace | None = None,
    worker_factory: Callable[[], tuple[ForwardRunnerProtocol, BoundaryControlSpace]] | None = None,
    n_workers: int = 1,
    n_xs: int | None = None,
    archive_path: str | Path | None = None,
    compression: str | None = "lzf",
    metadata: dict[str, Any] | None = None,
) -> TraceDataset:
    """Record the full projected Dirichlet trace tensor ``D[k, j, n]`` across all ``N_xs`` sources.

    Modes
    -----
    - **Serial (``n_workers == 1``)**: provide ``(runner, control_space)`` directly, or
      ``worker_factory``.
    - **Parallel (``n_workers > 1``)**: provide a picklable ``worker_factory() -> (runner, control_space)``
      that builds each worker's local ``MPI.COMM_SELF`` mesh and solver. Uses
      ``multiprocessing.get_context("spawn")`` with ``OMP_NUM_THREADS=1`` and
      ``OPENBLAS_NUM_THREADS=1`` to avoid MPI fork hazards and thread oversubscription.
    """
    if n_workers < 1:
        raise ValueError(f"n_workers must be >= 1, got {n_workers}")

    t0 = time.perf_counter()
    extra_meta = dict(metadata) if metadata is not None else {}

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
            C_csr = control_space.C.tocsr()
            n_src = control_space.n_xs
            D = np.empty((n_src, n_src, grid.n_tr), dtype=np.float64)
            for j in range(n_src):
                D[:, j, :] = runner.record_source(
                    g_j=C_csr.getrow(j),
                    psi_0=basis.eval_psi0,
                    grid=grid,
                    C=C_csr,
                    support_end=basis.support_end_psi0,
                )
            G_x = control_space.G_x
            b_x = control_space.b_x.copy()
            dof_coords = control_space.dof_coords.copy()
            n_fem = control_space.n_fem
            max_proj_dist = control_space.max_projection_distance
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
            else:
                # Probe once if caller didn't supply n_xs or control_space
                r_probe, cs_probe = worker_factory()
                try:
                    n_src = cs_probe.n_xs
                finally:
                    if hasattr(r_probe, "close"):
                        r_probe.close()
        else:
            n_src = int(n_xs)

        eff_workers = min(int(n_workers), n_src)
        chunks = [arr for arr in np.array_split(np.arange(n_src, dtype=np.int64), eff_workers) if arr.size > 0]
        tasks = [
            (worker_factory, ch, basis, grid, idx == 0)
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
            ) -> tuple[np.ndarray, Path, dict[str, Any] | None]:
                task_pkl = tmp / f"task_{worker_idx}.pkl"
                chunk_npy = tmp / f"chunk_{worker_idx}.npy"
                meta_pkl = tmp / f"meta_{worker_idx}.pkl"
                with task_pkl.open("wb") as fh:
                    pickle.dump(task_args, fh, protocol=pickle.HIGHEST_PROTOCOL)

                proc = subprocess.run(
                    [sys.executable, "-m", "bcm._worker", str(task_pkl), str(chunk_npy), str(meta_pkl)],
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
                return meta_obj["source_indices"], chunk_npy, meta_obj["spatial_meta"]

            with concurrent.futures.ThreadPoolExecutor(max_workers=len(tasks)) as pool:
                futures = [
                    pool.submit(_run_subprocess_worker, w_idx, task_args)
                    for w_idx, task_args in enumerate(tasks)
                ]
                for fut in futures:
                    src_idx, chunk_path, meta_part = fut.result()
                    D[:, src_idx, :] = np.load(chunk_path)
                    if meta_part is not None:
                        spatial_meta = meta_part

        assert spatial_meta is not None
        G_x = spatial_meta["G_x"]
        b_x = spatial_meta["b_x"]
        dof_coords = spatial_meta["dof_coords"]
        n_fem = int(spatial_meta["n_fem"])
        max_proj_dist = float(spatial_meta["max_projection_distance"])

    elapsed = time.perf_counter() - t0
    extra_meta.update(
        {
            "n_xs": int(D.shape[0]),
            "n_fem": int(n_fem),
            "n_tr": int(grid.n_tr),
            "n_workers": int(n_workers),
            "record_wall_time": float(elapsed),
            "max_projection_distance": float(max_proj_dist),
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
    )
    if archive_path is not None:
        dataset.save(archive_path, compression=compression)
    return dataset
