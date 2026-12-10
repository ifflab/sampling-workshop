"""Join point-charge sidecar parts (b2_io.load_pc format) into one file, for tools that take one --pc.
Usage: python join_pc.py OUT.npz PART.npz [PART.npz ...]"""
import sys

import numpy as np

parts = [np.load(f, allow_pickle=False) for f in sys.argv[2:]]
n_sites = np.cumsum([0] + [len(p["q"]) for p in parts])
offset = np.concatenate([[0]] + [p["offset"][1:] + n for p, n in zip(parts, n_sites)])
np.savez(sys.argv[1], frame_id=np.concatenate([p["frame_id"] for p in parts]), offset=offset,
         q=np.concatenate([p["q"] for p in parts]), pos=np.concatenate([p["pos"] for p in parts]))
