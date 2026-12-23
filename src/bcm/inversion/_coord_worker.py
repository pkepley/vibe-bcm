"""Single-core subprocess worker for parallel wave-cap coordinate transform solves.

Launched by ``bcm.inversion.coord_transform.reconstruct_coordinate_transform(..., n_workers > 1)``
with ``OMP_NUM_THREADS=1`` and ``OPENBLAS_NUM_THREADS=1`` set in the OS environment before
importing NumPy/SciPy, reading ``K_tilde`` via zero-copy read-only ``mmap_mode='r'``.
Supports both ``mode='slab_schur'`` (exact depth-slab Schur complement reduction) and
``mode='per_mask'`` (general fallback for non-direct or non-monotone masks).
"""

from __future__ import annotations

from pathlib import Path
import pickle
import sys
from typing import Any

import numpy as np

from bcm.control import solve_control_problem
from bcm.inversion.coord_transform import _solve_depth_slab_schur


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("Usage: python -m bcm.inversion._coord_worker <task.pkl> <out.pkl>", file=sys.stderr)
        return 2

    task_path = Path(argv[1])
    out_path = Path(argv[2])

    with task_path.open("rb") as fh:
        task = pickle.load(fh)

    K_tilde = np.load(task["k_npy_path"], mmap_mode="r")
    G_csc = task["G_csc"]
    Q_full = np.asarray(task["Q_full"], dtype=np.float64)
    alpha = float(task["alpha"])
    mode = str(task.get("mode", "per_mask"))

    if mode == "slab_schur":
        depth_tasks: list[tuple[int, np.ndarray, list[np.ndarray]]] = task["depth_tasks"]
        results_schur: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for j_idx, active_1, deltas_j in depth_tasks:
            results_schur[int(j_idx)] = _solve_depth_slab_schur(
                K_tilde, G_csc, Q_full, active_1, deltas_j, alpha
            )
        with out_path.open("wb") as fh:
            pickle.dump(results_schur, fh, protocol=pickle.HIGHEST_PROTOCOL)
        return 0

    q_one = Q_full[:, 0]
    n_cols = int(Q_full.shape[1])
    solver = str(task["solver"])
    preconditioner = str(task["preconditioner"])
    rtol = float(task["rtol"])
    maxiter = int(task["maxiter"])
    alpha_floor = task["alpha_floor"]
    unique_tasks: list[tuple[int, np.ndarray]] = task["unique_tasks"]

    results: dict[int, tuple[Any, int, bool]] = {}
    for mask_id, active_idx in unique_tasks:
        res = solve_control_problem(
            K_tilde=K_tilde,
            G=G_csc,
            b=q_one,
            active_indices=active_idx,
            alpha=alpha,
            solver=solver,
            preconditioner=preconditioner,
            rtol=rtol,
            maxiter=maxiter,
            compute_residual=False,
            alpha_floor=alpha_floor,
        )
        if active_idx.size == 0:
            vals = np.zeros(n_cols, dtype=np.float64)
        else:
            vals = np.asarray(Q_full[active_idx, :].T @ res.f_active, dtype=np.float64)
        results[mask_id] = (vals, int(res.n_iters), bool(res.converged))

    with out_path.open("wb") as fh:
        pickle.dump(results, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
