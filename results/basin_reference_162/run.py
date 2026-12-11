"""Replay #162 from the repository root: python results/basin_reference_162/run.py.

Single BLAS thread. Central profiles at both widths, 200 paired bootstrap draws
at headline width 0.1 A. The 45-minute computation cap includes verification.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import platform
import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from basin_reference import analyse

OUT = Path(__file__).resolve().parent
jobs = []
for r in range(4):
    jobs.append((f"baseline_gas_r{r}", [f"results/gas_v3/input_r{r}.npz"], False))
jobs.append(("baseline_water_r0", ["results/water_v3/input_water.npz"], False))
for r in range(4):
    jobs.append((f"replicas_gas_r{r}", [f"results/water_v3_replicas/inputs/gas_omm_r{r}.npz"], True))
for r in range(3):
    jobs.append((f"replicas_water_r{r}", [f"results/water_v3_replicas/inputs/water_r{r}_merged.npz"], True))
for phase, ids in (("gas",range(3)), ("gas",range(4)), ("water",range(3))):
    paths = [f"results/water_v3_replicas/inputs/{'gas_omm' if phase=='gas' else 'water'}_r{r}{'_merged' if phase=='water' else ''}.npz" for r in ids]
    jobs.append((f"pooled_{phase}_{''.join(map(str,ids))}", paths, True))


def write_manifest(elapsed_seconds, additional_validation_seconds=0.):
    records=[]
    for p in sorted((OUT/"data").glob("*.json")):
        result=json.loads(p.read_text())
        if "n_bins" not in result:
            result["n_bins"]=len(np.load(p.with_suffix(".npz"),allow_pickle=False)["edges"])-1
            p.write_text(json.dumps(result,separators=(",",":"))+"\n",encoding="utf-8")
        records.append({k:result[k] for k in ("dataset","requested_width_A","elapsed_seconds",
                                             "n_bootstrap","solver_parity_max_kcal_mol","max_solver_residual_kT")})
    script_paths = ["scripts/basin_reference.py","scripts/pmf.py","scripts/reweight.py",
                    "scripts/test_basin_reference.py", "results/basin_reference_162/run.py",
                    "results/basin_reference_162/summarize.py"]
    manifest = {"source_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                "elapsed_seconds":elapsed_seconds,"additional_validation_seconds":additional_validation_seconds,"records":records,
                "versions":{"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__},
                "script_sha256_lf":{p:hashlib.sha256((ROOT/p).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in script_paths},
                "scope":"historical 1D labelled subsets; not an equilibrium solvent-effect estimate"}
    (OUT/"provenance.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    start = time.perf_counter()
    for tag, paths, per_bin in jobs:
        for width, nboot in ((.1,200),(.05,0)):
            if time.perf_counter()-start > 2600:
                raise RuntimeError("computation cap reached; completed results retained")
            analyse(ROOT, paths, OUT/"data", tag, width, nboot, 162,
                    per_bin=per_bin, verify=width==.1,
                    bins=(66 if width==.1 else 133) if tag=="baseline_water_r0" else None)
    write_manifest(time.perf_counter()-start)
