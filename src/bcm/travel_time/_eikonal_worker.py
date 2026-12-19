"""Single-core subprocess worker entry point for parallel FEniCSx eikonal solves."""

from __future__ import annotations

from pathlib import Path
import pickle
import sys

import numpy as np

from bcm.travel_time.fenicsx_eikonal import _worker_solve_eikonal_chunk


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("Usage: python -m bcm.travel_time._eikonal_worker <in.pkl> <out.npz>", file=sys.stderr)
        return 2

    in_path = Path(argv[1])
    out_path = Path(argv[2])

    with in_path.open("rb") as fh:
        task_args = pickle.load(fh)

    src_indices, rows, tau_block = _worker_solve_eikonal_chunk(task_args)
    np.savez(out_path, src_indices=src_indices, rows=rows, tau_block=tau_block)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
