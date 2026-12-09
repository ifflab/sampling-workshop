"""Model-uncertainty input for reweight.py: the stage E input with dE replaced by E(seed 2027) - E(seed 2026)
per frame (MACE gas v3, float32, both from stage C tables), so "DFT/MM" in reweight.py's output reads as
"ML/MM reweighted to seed 2027". Frames are matched by frame_id and snapshot_sha256.
Usage: python seed_npz.py REPO input.npz mace_frames_2026.csv mace_frames_2027.csv out.npz"""
import csv
import sys

import numpy as np

repo, inp, c26, c27, out = sys.argv[1:6]
sys.path.insert(0, f"{repo}/scripts")
from make_stage_e_input import EV_TO_KCAL  # noqa: E402

rd = lambda p: {r["frame_id"]: r for r in csv.DictReader(open(p))}
a, b = rd(c26), rd(c27)
d = dict(np.load(inp))
ids = [str(x) for x in d["frame_id"]]
assert set(ids) == set(a) == set(b), "frame sets differ"
assert all(a[k]["snapshot_sha256"] == b[k]["snapshot_sha256"] for k in ids), "snapshot digests differ"
d["dE"] = np.array([float(b[k]["predicted_energy_eV"]) - float(a[k]["predicted_energy_eV"]) for k in ids]) * EV_TO_KCAL
d["level"] = np.array("MACE gas v3 seed 2027 (model-uncertainty check, not DFT)")
np.savez(out, **d)
print(f"{len(ids)} frames: dE(2027-2026) mean {d['dE'].mean():.3f}, SD {d['dE'].std(ddof=1):.3f} kcal/mol")
