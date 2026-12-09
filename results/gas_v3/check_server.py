"""Stage C MACE (vacuum, float32) vs the energy stage D recorded for the same frame (server_energy_Eh).
The difference must be one constant for all frames (sum(E0) if stage D stored E - sum(E0); 0 for v3). Printed:
that constant and the max deviation from it. Usage: python check_server.py mace_frames.csv extraction_manifest.json"""
import csv
import json
import sys

import numpy as np

EV_PER_EH, KCAL_PER_EH = 27.211386245988, 627.5094740631
mace = {r["frame_id"]: float(r["predicted_energy_eV"]) for r in csv.DictReader(open(sys.argv[1]))}
man = {f["frame_id"]: f for f in json.load(open(sys.argv[2]))["frames"]}
assert set(mace) == set(man), "frame sets differ"
diff = np.array([(mace[k] / EV_PER_EH - man[k]["server_energy_Eh"]) * KCAL_PER_EH for k in man])
print(f"{len(diff)} frames: stage C MACE - server_energy_Eh = {diff.mean() / KCAL_PER_EH * EV_PER_EH:.4f} eV "
      f"(constant offset); max |deviation| {np.abs(diff - diff.mean()).max():.2e} kcal/mol")
