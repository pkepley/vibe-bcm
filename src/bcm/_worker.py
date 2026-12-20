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
    if len(argv) not in (4, 5, 6):
        print(
            "Usage: python -m bcm._worker <task.pkl> <chunk.npy> <meta.pkl> [raw_chunk.npy] [s_chunk.npy]",
            file=sys.stderr,
        )
        return 2

    task_path = Path(argv[1])
    chunk_path = Path(argv[2])
    meta_path = Path(argv[3])
    raw_path = Path(argv[4]) if len(argv) >= 5 else None
    s_path = Path(argv[5]) if len(argv) >= 6 else None

    with task_path.open("rb") as fh:
        task_args = pickle.load(fh)

    source_indices, chunk, raw_chunk, s_chunk, spatial_meta = _worker_record_chunk(task_args)
    np.save(chunk_path, chunk)
    has_raw = raw_chunk is not None and raw_path is not None
    if has_raw:
        assert raw_path is not None and raw_chunk is not None
        np.save(raw_path, raw_chunk)
    has_s = s_chunk is not None and s_path is not None
    if has_s:
        assert s_path is not None and s_chunk is not None
        np.save(s_path, s_chunk)

    payload = {
        "source_indices": source_indices,
        "spatial_meta": spatial_meta,
        "has_raw_chunk": has_raw,
        "has_s_chunk": has_s,
    }
    with meta_path.open("wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
