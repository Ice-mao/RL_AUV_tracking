"""Merge the npz shards of scripts/collect_perception.py into one .npy per field (<dir>/npy/<field>.npy), which
scripts/pretrain_perception.py memory-maps instead of parsing the zip archives (minutes instead of tens of minutes).

    python scripts/shards_to_npy.py /dev/shm/utd_perception/c1 /dev/shm/utd_perception/c2
"""

import glob
import os
import sys

import numpy as np

for d in sys.argv[1:]:
    files = sorted(glob.glob(os.path.join(d, "shard_*.npz")))
    os.makedirs(os.path.join(d, "npy"), exist_ok=True)
    keys = np.load(files[0]).files
    for k in keys:
        arr = np.concatenate([np.load(f)[k] for f in files])
        np.save(os.path.join(d, "npy", f"{k}.npy"), arr)
        print(d, k, arr.shape, arr.dtype, flush=True)
