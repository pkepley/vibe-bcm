"""Single-core subprocess worker entry point for parallel BC trace recording.

Launched by ``bcm.forward.record_response_tensor(..., n_workers > 1)`` with
``OMP_NUM_THREADS=1`` and ``OPENBLAS_NUM_THREADS=1`` already set in the OS environment
before importing NumPy, PETSc, or DOLFINx.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

from bcm.forward import _worker_record_chunk


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        print("Usage: python -m bcm._worker <task.pkl> <chunk.npy> <meta.pkl>", file=sys.stderr)
        return 2

    task_path = Path(argv[1])
    chunk_path = Path(argv[2])
    meta_path = Path(argv[3])

    with task_path.open("rb") as fh:
        task_args = pickle.load(fh)

    source_indices, chunk, spatial_meta = _worker_record_chunk(task_args)
    np.save(chunk_path, chunk)

    payload = {"source_indices": source_indices, "spatial_meta": spatial_meta}
    with meta_path.open("wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
