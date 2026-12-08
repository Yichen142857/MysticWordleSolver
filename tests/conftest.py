"""Test-session setup: one math/numba/torch thread per process.

On shared machines (PACE login nodes) libraries otherwise start one thread per core the
node reports, far more than the user's CPU share, and the tests crawl. This also matches
how evaluate.py and the Slurm jobs run.
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

try:
    import torch

    torch.set_num_threads(1)
except ImportError:
    pass
