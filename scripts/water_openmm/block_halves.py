#!/usr/bin/env python
"""Block check for a d_openmm.py run: WHAM barrier (scripts/pmf.py) from the first and the second half
of each window's production DUMPAVE, plus the whole run with the same bins. Also packs the RC/s
time series into one compressed .npz. Usage: block_halves.py <run_dir> <out_npz>"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pmf  # noqa: E402

run, out = Path(sys.argv[1]), Path(sys.argv[2])
um = json.loads((run / "rc.json").read_text())["umbrella"]
centers = np.array(um["centers"])
kappas = np.full(len(centers), um["force_constant"]["k_harmonic"])
kT = pmf.KB * um["temperature_K"]
data = {w: np.loadtxt(run / "water" / f"w{w:02d}" / "rc_prod_part01.dat") for w in range(len(centers))}
n = min(len(d) for d in data.values())


def barrier(sl):
    rc = np.concatenate([data[w][sl, 1] for w in data])
    win = np.concatenate([np.full(len(data[w][sl, 1]), w) for w in data])
    x, F, _ = pmf.wham(rc, win, centers, kappas, kT, edges)
    return pmf.barrier(x, F)


edges = pmf.edges_for(np.concatenate([d[:n, 1] for d in data.values()]))
res = {name: dict(zip(("barrier_kcal", "ts_rc_A", "dF_rxn_kcal"), map(float, barrier(sl))))
       for name, sl in (("all", slice(0, n)), ("first_half", slice(0, n // 2)), ("second_half", slice(n // 2, n)))}
res["block_err_kcal"] = abs(res["first_half"]["barrier_kcal"] - res["second_half"]["barrier_kcal"]) / 2
res["frames_per_window"] = int(n)
print(json.dumps(res, indent=1))
np.savez_compressed(out, window=np.arange(len(centers)), centers=centers, step=data[0][:n, 0].astype(np.int32),
                    rc_A=np.array([data[w][:n, 1] for w in data], np.float32),
                    s_A=np.array([data[w][:n, 2] for w in data], np.float32))
