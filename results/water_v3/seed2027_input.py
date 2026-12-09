"""Stage E input for the seed-2027 model check: the seed-2026 ML/MM input with dE replaced by
E_vac(MACE seed 2027) - E_vac(MACE seed 2026), so reweight.py's second profile is the seed-2026 ML/MM PMF
reweighted to seed 2027 (+ the same EMLE term, which cancels). Usage:
python seed2027_input.py input_water.npz mace_frames_2026.csv mace_frames_2027.csv out.npz"""
import csv
import sys

import numpy as np

KCAL_PER_EV = 627.5094740631 / 27.211386245988
d = dict(np.load(sys.argv[1], allow_pickle=False))
e = [{r["frame_id"]: (float(r["predicted_energy_eV"]), r["snapshot_sha256"]) for r in csv.DictReader(open(p))}
     for p in sys.argv[2:4]]
ids = [str(f) for f in d["frame_id"]]
assert set(ids) == set(e[0]) == set(e[1]), "frame sets differ"
assert all(e[0][f][1] == e[1][f][1] for f in ids), "snapshot_sha256 differs between the two tables"
d["dE"] = np.array([(e[1][f][0] - e[0][f][0]) * KCAL_PER_EV for f in ids])
d["level"] = np.array("MACE gas v3 seed 2027 (vacuum) + EMLE")
np.savez(sys.argv[4], **d)
print(f"{len(ids)} frames; dE = E2027 - E2026: mean {d['dE'].mean():.3f}, SD {d['dE'].std(ddof=1):.3f} kcal/mol")
