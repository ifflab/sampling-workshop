"""Compare the merged gas-v1 model's native and numeric water backends on identical inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import importlib.util
import sys
import tempfile

import numpy as np
import torch
from ase.data import atomic_numbers
from emle.calculator import EMLECalculator

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from d_extract import _read_ptchrg, _read_qm_from_snapshot
from make_stage_e_input import snapshot_digest

EV = 27.211386245988
GRAD = EV / 0.529177210903
LIMIT = 1e-5


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def max_difference(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("inconsistent shapes or nonfinite values")
    return float(np.max(np.abs(a - b)))


def models():
    if torch.cuda.is_available():
        raise RuntimeError("reference parity requires CUDA hidden")
    source = ROOT / "models/stage-c-gas-v1.model"
    os.environ["D_VERIFIED_MODEL"] = str(source)
    os.environ["EMLE_GAS_MACE_MODEL"] = str(ROOT / "models/stage-c-gas-v1/weights.json")
    os.environ["EMLE_GAS_DEVICE"] = "cpu"
    os.environ["EMLE_GAS_DTYPE"] = "float32"
    # Only the separately published reference is deserialized. The existing CPU
    # adapter verifies its exact SHA and scopes nested JIT remapping to this file.
    old = torch.load
    try:
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["D_CPU_REMAP_AUDIT"] = str(Path(tmp) / "native-audit.jsonl")
            spec = importlib.util.spec_from_file_location(
                "reference_adapter", ROOT / "validation/stage_d_gas_pilot/cpu_native/sitecustomize.py")
            spec.loader.exec_module(importlib.util.module_from_spec(spec))
            native = EMLECalculator(backend="mace", mace_model=str(source), method="electrostatic", device="cpu")
    finally:
        torch.load = old
    numeric = EMLECalculator(external_backend="d_orca_capture.mace_water_vacuum_backend",
                             plugin_path=str(ROOT / "scripts"), method="electrostatic", device="cpu")
    return native, numeric


def evaluate(native, numeric, numbers, xyz, q, y, captured=None):
    a = native._calculate_energy_and_gradients(numbers, q, xyz, y)
    b = numeric._calculate_energy_and_gradients(numbers, q, xyz, y)
    tz = torch.as_tensor(numbers)
    tq, tx, ty = [torch.tensor(p, dtype=torch.float32) for p in (q, xyz, y)]
    terms = native._backends[0](tz, tq, tx, ty, None, 0).detach().cpu().numpy().ravel()
    embed = numeric._emle(tz, tq, tx, ty, None, 0).detach().cpu().numpy().ravel()
    if terms.shape != (3,) or embed.shape != (2,) or np.any(embed == 0) or not len(q):
        raise ValueError("expected both nonzero embedding components on a charged water field")
    result = {
        "snapshot_sha256": snapshot_digest(numbers, xyz, q, y),
        "n_qm": len(numbers), "n_mm": len(q), "sum_mm_charge_e": float(q.sum()),
        "native_Eh": dict(zip(("vacuum", "static", "induced", "total"), map(float, (*terms, a[2])))),
        "numeric_Eh": dict(zip(("vacuum", "static", "induced", "total"), map(float, (b[0], *embed, b[2])))),
        "delta_eV": {"vacuum": max_difference(a[0], b[0]) * EV,
                     "static": max_difference(terms[1], embed[0]) * EV,
                     "induced": max_difference(terms[2], embed[1]) * EV,
                     "total": max_difference(a[2], b[2]) * EV},
        "max_delta_gradient_eV_per_A": {"qm": max_difference(a[3], b[3]) * GRAD,
                                        "mm": max_difference(a[4][:len(q)], b[4][:len(q)]) * GRAD},
    }
    if captured:
        step_dir, mode = captured
        values = [float(line) for line in (step_dir / "orc_job.engrad").read_text().splitlines()
                  if line.strip() and not line.lstrip().startswith("#")]
        mm_file = step_dir / "orc_job.pcgrad"
        if int(mm_file.read_text().splitlines()[0]) != len(q):
            raise ValueError("captured point gradient count differs from its charge field")
        mm = np.loadtxt(mm_file, skiprows=1, ndmin=2)
        # Replay the identical serialized input against the other backend.
        expected = b if mode == "native" else a
        result["captured_vs_other"] = {
            "total_eV": max_difference(values[0], expected[2]) * EV,
            "qm_gradient_eV_per_A": max_difference(np.array(values[1:]).reshape(-1, 3), expected[3]) * GRAD,
            "mm_gradient_eV_per_A": max_difference(mm, expected[4][:len(q)]) * GRAD,
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    for mode in ("native", "numeric"):
        p.add_argument("--" + mode + "-captures", type=Path, help="completed window's snapshots directory")
    args = p.parse_args()
    native, numeric = models()
    rows = {}
    for field in ("atomwise_12A", "whole_water_12A"):
        root = ROOT / "validation/stage_d_embedding/inputs"
        path = root / f"ts_emb_{field}.inp"
        lines = path.read_text().split("* xyz 0 1")[1].split("*")[0].strip().splitlines()
        z = np.array([atomic_numbers[l.split()[0]] for l in lines])
        xyz = np.array([l.split()[1:] for l in lines], dtype=float)
        pc = path.with_suffix(".pc")
        q, y = _read_ptchrg(pc)
        rows[field] = dict(evaluate(native, numeric, z, xyz, q, y), input_sha256=digest(path), pc_sha256=digest(pc))
    for mode in ("native", "numeric"):
        captures = getattr(args, mode + "_captures")
        if captures is None:
            continue
        steps = sorted(captures.glob("part*/step_*"))
        if not steps:
            raise ValueError(f"no captures found in {captures}")
        # A new Stage D server starts each of these runs. EMLE pads to the largest
        # charge list seen so far, which changes float32 reduction order.
        native, numeric = models()
        for step_dir in steps:
            syms, xyz, pc = _read_qm_from_snapshot(step_dir)
            z = np.array([atomic_numbers[s] for s in syms])
            q, y = _read_ptchrg(step_dir / pc)
            key = f"{mode}/{step_dir.relative_to(captures).as_posix()}"
            rows[key] = evaluate(native, numeric, z, xyz, q, y, (step_dir, mode))
    passed = all(v <= LIMIT for r in rows.values()
                 for k in ("delta_eV", "max_delta_gradient_eV_per_A", "captured_vs_other")
                 for v in r.get(k, {}).values())
    from importlib.metadata import version
    import emle
    weights = ROOT / "models/stage-c-gas-v1/weights.json"
    engine_root = Path(emle.__file__).resolve().parent
    report = {
        "device": "cpu", "dtype": "float32", "native_sha256": digest(ROOT / "models/stage-c-gas-v1.model"),
        "descriptor_sha256": digest(weights), "state_dict_sha256": digest(weights.with_name("state_dict.npz")),
        "emle_model_sha256": digest(engine_root / "resources/emle_qm7_aev.mat"),
        "emle_source_files_sha256": {p: digest(engine_root / p) for p in ("calculator.py", "models/_mace.py")},
        "versions": {p: version(p) for p in ("mace-torch", "e3nn", "torch", "ase", "numpy")},
        "maximum_allowed_eV_or_eV_per_A": LIMIT, "results": rows, "passed": passed,
    }
    args.out.write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    print(f"{len(rows)} comparisons, passed={passed}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
