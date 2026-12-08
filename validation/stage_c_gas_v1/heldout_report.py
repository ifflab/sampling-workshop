"""Group two independent CPU evaluator reports using prespecified Stage C RC intervals."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def metrics(rows, summarize):
    if not rows:
        return {"n_frames": 0, "n_sources": 0, "metrics": None}
    from make_stage_e_input import EV_TO_KCAL
    from pmf import KB

    result = summarize(rows)
    delta = -np.asarray([r["energy_error_eV"] for r in rows])
    offset = float(np.mean(delta))
    spread = float(np.std(delta, ddof=1)) if len(delta) > 1 else None
    result["mean_ORCA_minus_MACE_eV"] = offset
    result["mean_ORCA_minus_MACE_kcal_mol"] = offset * EV_TO_KCAL
    result["sample_sd_ORCA_minus_MACE_eV"] = spread
    result["sample_sd_ORCA_minus_MACE_kcal_mol"] = None if spread is None else spread * EV_TO_KCAL
    if result["n_sources"] == 1 and result["n_windows"] == 1:
        log_weights = -delta * EV_TO_KCAL / (300.0 * KB)
        weights = np.exp(log_weights - np.max(log_weights))
        ess = float(weights.sum() ** 2 / np.dot(weights, weights))
        result["diagnostic_Kish_N_eff"] = ess
        result["diagnostic_Kish_N_eff_over_N"] = ess / len(weights)
    return result


def cohort(directory, labels, ts_rc, summarize, snapshot_digest):
    from b2_io import read_extxyz
    from make_stage_e_input import EV_TO_KCAL

    native = json.loads((directory / "mace_metrics.json").read_text())
    raw = labels.read_bytes()
    if native["test_sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError(f"evaluator input SHA-256 disagrees with {labels.name}")
    frames = read_extxyz(labels)
    refs = {f["info"]["frame_id"]: f for f in frames}
    if len(refs) != len(frames) or len(refs) not in (350, 12):
        raise ValueError(f"unexpected label count for {labels.name}")
    with (directory / "mace_frames.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    ids = {r["frame_id"] for r in rows}
    if len(ids) != len(rows) or ids != refs.keys():
        raise ValueError("output IDs do not exactly match evaluation inputs")
    for row in rows:
        fid = row["frame_id"]
        ref = refs[fid]
        info = ref["info"]
        for key in ("source_id", "phase", "window_id", "level"):
            if row[key] != str(info[key]):
                raise ValueError(f"{fid}: mismatched {key}")
        for key in ("rc_A", "predicted_energy_eV", "reference_energy_eV", "energy_error_eV",
                    "force_component_mae_eV_per_A", "force_component_rmse_eV_per_A"):
            row[key] = float(row[key])
            if not np.isfinite(row[key]):
                raise ValueError(f"{fid}: non-finite {key}")
        row["n_atoms"] = int(row["n_atoms"])
        if (row["phase"] != "gas" or row["n_atoms"] != 14 or row["rc_A"] != float(info["rc"])
                or row["reference_energy_eV"] != float(info["energy_vac"])
                or row["energy_error_eV"] != row["predicted_energy_eV"] - row["reference_energy_eV"]):
            raise ValueError(f"{fid}: inconsistent evaluation row")
        numbers = np.array([{"H": 1, "C": 6, "O": 8}[s] for s in ref["symbols"]])
        digest = snapshot_digest(numbers, ref["pos"])
        if row["solute_sha256"] != digest or row["snapshot_sha256"] != digest:
            raise ValueError(f"{fid}: snapshot mismatch")
    if summarize(rows) != native["overall"]:
        raise ValueError("global metrics disagree with native summary")
    # These intervals are those in merged c_prepare.RC_EDGES and proposal #39.
    bands = {
        "reactant_side_rc_lt_minus1": lambda x: x < -1.0,
        "transition_region_minus1_le_rc_lt_0.45": lambda x: -1.0 <= x < 0.45,
        "product_side_rc_ge_0.45": lambda x: x >= 0.45,
        "chair_TS_within_0.10_A": lambda x: abs(x-ts_rc) <= 0.10,
        "chair_TS_within_0.05_A": lambda x: abs(x-ts_rc) <= 0.05,
    }
    for row in rows:
        rc = row["rc_A"]
        row["rc_region"] = next(name for name, check in bands.items() if check(rc))
        row["within_chair_TS_0.10_A"] = int(bands["chair_TS_within_0.10_A"](rc))
        row["within_chair_TS_0.05_A"] = int(bands["chair_TS_within_0.05_A"](rc))
        row["ORCA_minus_MACE_eV"] = -row["energy_error_eV"]
        row["ORCA_minus_MACE_kcal_mol"] = row["ORCA_minus_MACE_eV"] * EV_TO_KCAL
    sources = {r["source_id"] for r in rows}
    result = {"model": native["model"], "input_sha256": native["test_sha256"],
              "overall": metrics(rows, summarize),
              "by_RC": {key: metrics([r for r in rows if match(r["rc_A"])], summarize)
                        for key, match in bands.items()},
              "by_source": {key: metrics([r for r in rows if r["source_id"] == key], summarize)
                            for key in sorted(sources)}}
    return result, ids, {r["snapshot_sha256"] for r in rows}, rows


def report(repo, prepared, heldout_dir, challenge_file, challenge_dir, out=None):
    sys.path.insert(0, str((repo / "scripts").resolve()))
    from c_mace_eval import summarize
    from make_stage_e_input import snapshot_digest
    positions = np.loadtxt(repo / "system/ts.xyz", skiprows=2, usecols=(1, 2, 3))
    center = float(np.linalg.norm(positions[2] - positions[3]) - np.linalg.norm(positions[0] - positions[5]))
    baseline, baseline_ids, baseline_digests, heldout_rows = cohort(
        heldout_dir, prepared / "test.extxyz", center, summarize, snapshot_digest)
    challenge, challenge_ids, challenge_digests, challenge_rows = cohort(
        challenge_dir, challenge_file, center, summarize, snapshot_digest)
    with (prepared / "split_manifest.csv").open(newline="") as handle:
        manifest = list(csv.DictReader(handle))
    train_valid = {r["source_id"] for r in manifest if r["split"] in ("train", "valid")}
    test_sources = set(baseline["by_source"])
    independent = set(challenge["by_source"])
    if (baseline["overall"]["n_frames"] != 350 or len(test_sources) != 7
            or challenge["overall"]["n_frames"] != 12 or independent != {"b1-ts-val-gas-r01"}
            or challenge["by_RC"]["chair_TS_within_0.10_A"]["n_frames"] != 12
            or test_sources & train_valid or independent & (train_valid | test_sources)
            or challenge_ids & {r["frame_id"] for r in manifest}
            or baseline_ids != {r["frame_id"] for r in manifest if r["split"] == "test"}
            or challenge_digests & baseline_digests or baseline["model"] != challenge["model"]):
        raise ValueError("split/source isolation, model, or independent challenge check failed")
    result = {"chair_TS_RC_A": center,
            "diagnostic": "B1/DFTB2 geometry distribution; production ESS requires actual Stage D samples.",
            "Kish_weights": "exp[-(E_ORCA-E_MACE)/(kB*300 K)], single-source single-window groups only; no autocorrelation correction or fitted offset.",
            "standard_deviation": "Sample SD (ddof=1).",
            "overlap": {"test_vs_train_or_validation_sources": sorted(test_sources & train_valid),
                        "external_vs_all_split_sources": sorted(independent & (train_valid | test_sources)),
                        "external_vs_all_split_ids": sorted(challenge_ids & {r["frame_id"] for r in manifest}),
                        "test_vs_external_snapshot_hash_count": len(challenge_digests & baseline_digests)},
            "original_source_heldout": baseline,
            "independent_TS_trajectory": challenge}
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        for name, rows in (("original_heldout", heldout_rows), ("independent_ts", challenge_rows)):
            with (out / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        (out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    for key in ("repo", "prepared", "heldout_dir", "challenge_file", "challenge_dir"):
        p.add_argument("--"+key.replace("_", "-"), dest=key, type=Path, required=True)
    report(**vars(p.parse_args()))
