"""Single-core subprocess worker for parallel wave-cap coordinate transform solves.

Launched by ``bcm.inversion.coord_transform.reconstruct_coordinate_transform(..., n_workers > 1)``
with ``OMP_NUM_THREADS=1`` and ``OPENBLAS_NUM_THREADS=1`` set in the OS environment before
importing NumPy/SciPy, reading ``K_tilde`` via zero-copy read-only ``mmap_mode='r'``.
"""

from __future__ import annotations

from pathlib import Path
import pickle
import sys

import numpy as np

from bcm.control import solve_control_problem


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
    q_one = task["q_one"]
    q_x1 = task["q_x1"]
    q_x2 = task["q_x2"]
    alpha = float(task["alpha"])
    solver = str(task["solver"])
    preconditioner = str(task["preconditioner"])
    rtol = float(task["rtol"])
    maxiter = int(task["maxiter"])
    alpha_floor = task["alpha_floor"]
    unique_tasks: list[tuple[int, np.ndarray]] = task["unique_tasks"]

    results: dict[int, tuple[float, float, float, int, bool]] = {}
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
            v2 = n2_1 = n2_2 = 0.0
        else:
            f_act = res.f_active
            v2 = float(np.dot(q_one[active_idx], f_act))
            n2_1 = float(np.dot(q_x1[active_idx], f_act))
            n2_2 = float(np.dot(q_x2[active_idx], f_act))
        results[mask_id] = (v2, n2_1, n2_2, int(res.n_iters), bool(res.converged))

    with out_path.open("wb") as fh:
        pickle.dump(results, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
