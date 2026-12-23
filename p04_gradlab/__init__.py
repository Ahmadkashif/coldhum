"""P4 Gradient Lab: learning from errors, and knowing how sure to be.

What it is: gradients, a linear model, a softmax classifier and a small neural
network written from scratch in NumPy, plus the tools that check whether a
probability means what it says.

Why it exists in a voice agent: every model in the stack ends in a softmax. The
agent acts when the probability passes a bar, so a "90%" that is right only 6
times in 10 causes wrong actions.
"""
import os
from pathlib import Path

# The matrices here are tiny, so extra threads only slow them down. This must run before NumPy loads.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

PACKAGE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PACKAGE_DIR / "outputs"
DATA_DIR = PACKAGE_DIR.parent / "data"
CACHE_DIR = DATA_DIR / "p04_cache"      # derived features, never committed

DEFAULT_SEED = 4
MAX_WORKERS = 4          # shared machine: at most 4 single-thread processes
EPS = 1e-12              # keeps logs and divisions finite
