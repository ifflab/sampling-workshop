"""Stage C MACE (vacuum) + EMLE (static + induced) vs the ML/MM energy stage D recorded (server_energy_Eh).
stage D stores MACE as E - sum(E0); c_mace_eval gives E, so the difference is the constant sum(E0) of the
solute (same composition in every frame). Printed: that constant and the max deviation from it.
Usage: python check_server.py mace_frames.csv emle.json extraction_manifest.json"""
import csv
import json
import sys

import numpy as np

EV_PER_EH = 27.211386245988   # c_emle.HARTREE_TO_EV
KCAL_PER_EH = 627.5094740631
mace = {r["frame_id"]: float(r["predicted_energy_eV"]) for r in csv.DictReader(open(sys.argv[1]))}
emle = {r["frame_id"]: (float(r["predicted_eV"]), r["n_mm_sites"]) for r in json.load(open(sys.argv[2]))["frames"]}
man = {f["frame_id"]: f for f in json.load(open(sys.argv[3]))["frames"]}
assert set(mace) == set(emle) == set(man), "frame sets differ"
diff = np.array([((mace[k] + emle[k][0]) / EV_PER_EH - man[k]["server_energy_Eh"]) * KCAL_PER_EH for k in man])
n_bad = sum(emle[k][1] != man[k]["n_mm_sites"] for k in man)
print(f"{len(diff)} frames: stage C (MACE + EMLE) - server_energy_Eh = {diff.mean() / KCAL_PER_EH * EV_PER_EH:.4f} eV "
      f"(constant sum E0); max |deviation| {np.abs(diff - diff.mean()).max():.4f} kcal/mol, SD {diff.std():.4f}; "
      f"MM site count differs from the stage D manifest in {n_bad} frames")
