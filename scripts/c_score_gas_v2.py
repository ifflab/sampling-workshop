"""CPU-only scoring of a fixed gas v2 candidate against the published #67 gates."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from c_mace_eval import evaluate, frame_errors, summarize, vacuum_reference
from make_stage_e_input import EV_TO_KCAL, HARTREE_TO_EV, snapshot_digest

REPO = Path(__file__).resolve().parents[1]
MODELS = ("v1", "v2")
METHODS = ("ORCA", *MODELS)
FRAGMENT_A = [0, 1, 2, 6, 7, 8]
FRAGMENT_B = [3, 4, 5, 9, 10, 11, 12, 13]
NUMBERS = [6, 6, 8, 6, 6, 6] + [1] * 8
PRIMARY_TARGETS = (2.50, 2.75, 3.00)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_rows(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def rmse(errors):
    return float(np.sqrt(np.mean(np.square(errors)))) if errors else None


def displacement_tangent(start, end, masses):
    """Cartesian change in each atom per Å of relative COM displacement."""
    displacement = np.asarray(end) - np.asarray(start)
    if displacement.shape != (14, 3) or not np.all(np.isfinite(displacement)):
        raise ValueError("Expected two finite ordered 14-atom geometries")
    com_changes = [np.average(displacement[ids], axis=0, weights=masses[ids])
                   for ids in (FRAGMENT_A, FRAGMENT_B)]
    length = float(np.linalg.norm(com_changes[1] - com_changes[0]))
    if length < 1e-8:
        raise ValueError("Degenerate relative fragment COM displacement")
    return displacement / length, length


def endpoint_rise(ordered):
    """#73 has three grid targets in [2.35, 3.00] Å. Use its outer pair."""
    chosen = []
    for target in (PRIMARY_TARGETS[0], PRIMARY_TARGETS[-1]):
        matches = [row for row in ordered if abs(row["target"] - target) <= 1e-6]
        if len(matches) != 1:
            return {"status": "missing or ambiguous endpoint", "v2_correct_sign": None}
        chosen.append(matches[0])
    first, last = chosen
    changes = {m: float(last["energies"][m] - first["energies"][m]) for m in METHODS}
    resolvable = abs(changes["ORCA"]) > 0.05
    return {"status": "resolvable" if resolvable else "reference change at most 0.05 eV",
            "start": first["frame_id"], "end": last["frame_id"], "delta_E_eV": changes,
            "v2_correct_sign": bool(changes["v2"] * changes["ORCA"] > 0) if resolvable else None}


def score_family(ordered, masses, digests):
    ordered = sorted(ordered, key=lambda x: (x["shorter"], x["frame_id"]))
    anchor = ordered[0]
    parent = {k: anchor[k] for k in ("split", "parent_source_id", "parent_frame_id")}
    curves, segments = [], []
    for point in ordered:
        for name in MODELS:
            de_ref = point["energies"]["ORCA"] - anchor["energies"]["ORCA"]
            de_pred = point["energies"][name] - anchor["energies"][name]
            measures = frame_errors(point["energies"]["ORCA"], point["energies"][name],
                                    point["forces"]["ORCA"], point["forces"][name])
            curves.append(dict(parent, frame_id=point["frame_id"], source_id=point["source_id"],
                               series_id=point.get("series_id", point["source_id"]),
                               snapshot_sha256=point["snapshot_sha256"], shorter_A=point["shorter"],
                               target_min_reactive_bond_A=point["target"],
                               rks_to_uhf_stability=point.get("rks_to_uhf_stability", "unmeasured"),
                               anchor_frame_id=anchor["frame_id"], model=name, mace_model_sha256=digests[name],
                               reference_delta_E_eV=de_ref, model_delta_E_eV=de_pred,
                               delta_E_error_eV=de_pred-de_ref, **measures))
    for left, right in zip(ordered, ordered[1:]):
        tangent, length = displacement_tangent(left["positions"], right["positions"], masses)
        for point in (left, right):
            reference = float(np.sum(point["forces"]["ORCA"] * tangent))
            for name in MODELS:
                predicted = float(np.sum(point["forces"][name] * tangent))
                segments.append(dict(parent, start_frame_id=left["frame_id"], end_frame_id=right["frame_id"],
                                     endpoint_frame_id=point["frame_id"], snapshot_sha256=point["snapshot_sha256"],
                                     segment_relative_COM_travel_A=length, model=name, mace_model_sha256=digests[name],
                                     ORCA_projected_force_eV_per_A=reference, model_projected_force_eV_per_A=predicted,
                                     error_eV_per_A=predicted-reference))
    return curves, segments, endpoint_rise(ordered)


def stretch_errors(curves, segments):
    result = {}
    for model in MODELS:
        rows = [r for r in curves if r["model"] == model]
        energies = [r["delta_E_error_eV"] for r in rows if r["frame_id"] != r["anchor_frame_id"]]
        forces = [r["error_eV_per_A"] for r in segments if r["model"] == model]
        # Exactly 42 Cartesian components per frame in this gas cohort.
        result[model] = {"frames": len(rows), "energy_differences": len(energies),
                         "projection_endpoints": len(forces), "delta_E_RMSE_eV": rmse(energies),
                         "projected_force_RMSE_eV_per_A": rmse(forces),
                         "cartesian_force_RMSE_eV_per_A": rmse([r["force_component_rmse_eV_per_A"] for r in rows])}
    return result


def stretch_report(prepared, calculators, digests, out):
    from ase import Atoms
    from ase.data import atomic_masses
    from ase.io import iread
    from c_prepare import b2_header
    with (prepared / "split_manifest.csv").open(encoding="utf-8", newline="") as handle:
        ledger = list(csv.DictReader(handle))
    source_split = {}
    for row in ledger:
        if row["origin"] == "v1" and source_split.setdefault(row["source_id"], row["split"]) != row["split"]:
            raise ValueError("An original B1 source crosses splits")
    additions = [row for row in ledger if row["origin"] == "augmentation"]
    by_id = {row["frame_id"]: row for row in additions}
    if len(by_id) != len(additions):
        raise ValueError("Duplicate augmentation ID")
    for row in additions:
        if row["split"] != source_split.get(row["parent_source_id"]):
            raise ValueError(f"Split differs from original parent: {row['frame_id']}")
    curves, segments, full_curves, full_segments, summary = [], [], [], [], {}
    for split in ("valid", "test"):
        in_split = [r for r in additions if r["split"] == split]
        eligible = {r["frame_id"] for r in in_split if int(r["presentations"]) > 0}
        families = defaultdict(list)
        seen = set()
        for frame in iread(prepared / f"{split}.extxyz", index=":", format="extxyz", properties_parser=b2_header):
            fid = str(frame.info["frame_id"])
            if fid not in by_id:
                continue
            row = by_id[fid]
            geo = snapshot_digest(frame.numbers, frame.positions)
            if (fid not in eligible or fid in seen or row["reason"] != "eligible"
                    or row["source_id"] != str(frame.info["source_id"]) or geo != row["snapshot_sha256"]
                    or list(frame.numbers) != NUMBERS or str(frame.info["window_id"]) != "-1"):
                raise ValueError(f"Inconsistent augmented {split} frame: {fid}")
            seen.add(fid)
            shorter = min(frame.get_distance(2, 3), frame.get_distance(0, 5))
            if shorter > 3.5 + 1e-8 or abs(shorter - float(row["min_reactive_bond_A"])) > 1e-8:
                raise ValueError(f"Wrong early-stretch distance: {fid}")
            energy, force = vacuum_reference(frame)
            energies, forces = {"ORCA": float(energy)}, {"ORCA": force}
            for model, calculator in calculators.items():
                vacuum = Atoms(numbers=frame.numbers, positions=frame.positions, pbc=False)
                vacuum.calc = calculator
                energies[model], forces[model] = vacuum.get_potential_energy(), vacuum.get_forces()
            families[row["parent_frame_id"]].append(dict(row, positions=frame.positions, shorter=shorter,
                                                         target=float(row["target_min_reactive_bond_A"]),
                                                         energies=energies, forces=forces))
        if seen != eligible:
            raise ValueError(f"Eligible {split} records missing from prepared data: {sorted(eligible-seen)}")
        planned = sorted({r["parent_frame_id"] for r in in_split})
        parents = {}
        for parent in planned:
            if parent not in families:
                parents[parent] = {"status": "no eligible reference", "v2_correct_sign": None}
                continue
            points = families[parent]
            c, s, _ = score_family(points, atomic_masses[NUMBERS], digests)
            full_curves.extend(c)
            full_segments.extend(s)
            primary = [p for p in points if any(abs(p["target"]-t) <= 1e-6 for t in PRIMARY_TARGETS)]
            if not primary:
                parents[parent] = {"status": "no primary interval points", "v2_correct_sign": None}
                continue
            c, s, sign = score_family(primary, atomic_masses[NUMBERS], digests)
            curves.extend(c)
            segments.extend(s)
            complete = all(sum(abs(p["target"] - t) <= 1e-6 for p in primary) == 1 for t in PRIMARY_TARGETS)
            parents[parent] = dict(sign, complete_primary_grid=complete, metrics=stretch_errors(c, s))
        metrics = stretch_errors([r for r in curves if r["split"] == split],
                                 [r for r in segments if r["split"] == split])
        missing = [p for p, result in parents.items() if not result.get("complete_primary_grid")]
        all_resolvable = [result["v2_correct_sign"] for result in parents.values()
                          if result["v2_correct_sign"] is not None]
        # At least two independent original test sources are needed to assess multiple parent families.
        coverage = len({r["parent_source_id"] for r in in_split if r["frame_id"] in seen}) >= 2
        improved = {k: (metrics["v2"][k] < metrics["v1"][k] if metrics["v2"][k] is not None else None)
                    for k in ("delta_E_RMSE_eV", "projected_force_RMSE_eV_per_A")}
        if split == "valid":
            status = "validation diagnostic"
        elif not coverage or missing or not all_resolvable:
            status = "inconclusive"
        else:
            status = "pass" if all(improved.values()) and all(all_resolvable) else "fail"
        stability = Counter(r.get("rks_to_uhf_stability", "unmeasured") for r in in_split if r["frame_id"] in seen)
        physical_state = ("all eligible references checked stable" if set(stability) == {"stable"} else
                          "inconclusive: eligible reference stability is unmeasured or an instability is present")
        summary[split] = {"RKS_numerical_gate": status, "eligible": len(eligible), "planned_parents": len(planned),
                          "eligible_RKS_to_UHF_checks": dict(stability), "electronic_state_evidence": physical_state,
                          "metrics": metrics, "v2_improved": improved, "parents": parents,
                          "parents_missing_primary_targets": missing,
                          "excluded_reasons": dict(Counter(r["reason"] for r in in_split if r["frame_id"] not in eligible))}
    write_rows(out / "stretch_curves.csv", curves)
    write_rows(out / "stretch_projected_forces.csv", segments)
    write_rows(out / "full_stretch_curves.csv", full_curves)
    write_rows(out / "full_stretch_projected_forces.csv", full_segments)
    return summary


def fixed_benchmarks(repo, original, challenge, calculators, provenance, out):
    sys.path.insert(0, str(repo / "validation/stage_c_gas_v1"))
    from heldout_report import report
    previous = repo / "validation/stage_c_gas_v1"
    reference = json.loads((previous / "provenance.json").read_bytes())["evaluations"]
    paths = {"original_heldout": original / "test.extxyz", "independent_ts": challenge}
    for name, path in paths.items():
        if file_hash(path) != reference[name]["input_sha256"]:
            raise ValueError(f"{name} input differs from the published #58 bytes")
    reports = {}
    with tempfile.TemporaryDirectory() as temp:
        for model, calculator in calculators.items():
            dirs = {}
            for name, path in paths.items():
                directory = Path(temp) / model / name
                directory.mkdir(parents=True)
                rows = evaluate(path, calculator)
                for row in rows:
                    row["mace_model_sha256"] = provenance[model]["mace_model_sha256"]
                write_rows(directory / "mace_frames.csv", rows)
                write_json(directory / "mace_metrics.json", {"model": provenance[model],
                           "test_sha256": file_hash(path), "overall": summarize(rows)})
                dirs[name] = directory
            reports[model] = report(repo, original, dirs["original_heldout"], challenge,
                                    dirs["independent_ts"], out / model)
    # Both metrics compare to the originally published v1 baseline, independent of current hardware.
    published = json.loads((previous / "metrics.json").read_bytes())
    gates = {}
    for group in ("original_source_heldout", "independent_TS_trajectory"):
        gates[group] = {}
        for key in ("energy_rmse_eV", "force_component_rmse_eV_per_A"):
            old = published[group]["overall"][key]
            current = reports["v1"][group]["overall"][key]
            value = reports["v2"][group]["overall"][key]
            gates[group][key] = {"published_v1": old, "rerun_v1": current,
                                 "v2": value, "ratio_to_published_v1": value/old, "passed": value <= 1.2*old}
    return gates


def stationary(repo, calculators, provenance):
    from ase.io import read
    system = repo / "system"
    points = json.loads((system / "energies.json").read_bytes())["stationary_points"]
    values, identities = {}, {}
    for name in ("reactant", "ts", "reactant_extended"):
        point = points[name]
        frames = read(system / point["xyz_file"], format="xyz")
        values[name] = {"ORCA": point["E_Eh"] * HARTREE_TO_EV}
        identities[name] = snapshot_digest(frames.numbers, frames.positions)
        for model, calculator in calculators.items():
            frames.calc = calculator
            values[name][model] = frames.get_potential_energy()
    changes = {}
    for name in ("ts", "reactant_extended"):
        changes[name + "_minus_folded_reactant"] = {m: (values[name][m] - values["reactant"][m]) * EV_TO_KCAL
                                                   for m in METHODS}
    return {"electronic_energy_eV": values, "difference_kcal_mol": changes, "snapshot_sha256": identities,
            "mace_model_sha256": {m: p["mace_model_sha256"] for m, p in provenance.items()}}


def score_fit_onset(prepared, calculators, provenance, out):
    """Score each of the three actual #61 train-side geometries once."""
    from ase import Atoms
    from ase.io import iread
    from c_prepare import b2_header
    with (prepared / "split_manifest.csv").open(newline="", encoding="utf-8") as handle:
        ledger = {r["frame_id"]: r for r in csv.DictReader(handle) if r["series_id"] == "al1-w21-onset"}
    if len(ledger) != 3 or any(r["split"] != "train" or r["reason"] != "eligible" for r in ledger.values()):
        raise ValueError("Expected three unique eligible train-side #61 onset records")
    count, rows = Counter(), []
    for frame in iread(prepared / "train.extxyz", index=":", format="extxyz", properties_parser=b2_header):
        fid = str(frame.info["frame_id"])
        if fid not in ledger:
            continue
        r = ledger[fid]
        if (snapshot_digest(frame.numbers, frame.positions) != r["snapshot_sha256"]
                or str(frame.info["source_id"]) != r["parent_source_id"] or str(frame.info["window_id"]) != "-1"):
            raise ValueError(f"{fid}: fit-side snapshot identity or lineage mismatch")
        count[fid] += 1
        if count[fid] > 1:
            continue
        energy, forces = vacuum_reference(frame)
        for model, calc in calculators.items():
            vacuum = Atoms(numbers=frame.numbers, positions=frame.positions, pbc=False)
            vacuum.calc = calc
            errors = frame_errors(energy, vacuum.get_potential_energy(), forces, vacuum.get_forces())
            rows.append({**{k:r[k] for k in ("frame_id","source_id","series_id","parent_frame_id","parent_source_id",
                                             "split","snapshot_sha256","min_reactive_bond_A","rks_to_uhf_stability")},
                         "window_id":-1, "model":model, "mace_model_sha256":provenance[model]["mace_model_sha256"],
                         "ORCA_minus_MACE_eV": -errors["energy_error_eV"], **errors})
    if any(count[fid] != int(r["presentations"]) for fid, r in ledger.items()):
        raise ValueError("Onset presentation counts differ from the frozen preparation")
    write_rows(out / "fit_side_onset.csv", rows)


def score(args):
    from c_export_mace_weights import VALID_SHA256
    from c_mace_weights import FORMAT, V2_FORMAT, verify_descriptor, load_calculator
    descriptors = {"v1": args.v1, "v2": args.v2}
    provenance = {}
    for model, path in descriptors.items():
        parsed = verify_descriptor(path)
        if parsed["format"] != {"v1": FORMAT, "v2": V2_FORMAT}[model]:
            raise ValueError(f"{model} descriptor has incorrect format")
        provenance[model] = {"mace_model_sha256": file_hash(path), "state_dict_sha256": parsed["weights"]["sha256"],
                             "native_sha256": parsed["source_model_sha256"]}
    parity = json.loads(args.v2.with_name("weights_parity.json").read_bytes())
    if (parity.get("passed") is not True or parity["valid_extxyz_sha256"] != VALID_SHA256
            or parity["validation_frames"] != 350 or parity["force_components"] != 14700
            or parity["descriptor_sha256"] != provenance["v2"]["mace_model_sha256"]
            or parity["native_sha256"] != provenance["v2"]["native_sha256"]
            or parity["weights_sha256"] != provenance["v2"]["state_dict_sha256"]):
        raise ValueError("Missing matching passed #53 validation-only CPU parity report")
    if args.out.exists():
        raise FileExistsError(f"Expected a fresh score output directory: {args.out}")
    inputs = json.loads((args.prepared / "provenance.json").read_bytes())
    for name in ("train.extxyz", "valid.extxyz", "test.extxyz", "split_manifest.csv"):
        if file_hash(args.prepared / name) != inputs["outputs_sha256"][name]:
            raise ValueError(f"Prepared input differs from its provenance: {name}")
    calculators = {m: load_calculator(path, device="cpu", dtype="float32") for m, path in descriptors.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        out = Path(temp) / "report"
        out.mkdir()
        score_fit_onset(args.prepared, calculators, provenance, out)
        result = {"model": provenance, "prepared_data_commit": inputs["revision"],
                  "prepared_provenance_sha256": file_hash(args.prepared / "provenance.json"),
                  "primary_nominal_targets_A": list(PRIMARY_TARGETS),
                  "reference_scope": "Numerical comparisons use the accepted neutral singlet RKS labels. "
                                     "SCF convergence alone does not establish stability against unrestricted solutions. "
                                     "Interpret the physical wall only alongside the independent electronic-state evidence.",
                  "fixed_benchmark_ratios": fixed_benchmarks(REPO, args.original_prepared, args.challenge,
                                                             calculators, provenance, out),
                  "early_stretch": stretch_report(args.prepared, calculators,
                                   {m: p["mace_model_sha256"] for m, p in provenance.items()}, out),
                  "stationary_points": stationary(REPO, calculators, provenance)}
        write_json(out / "gates.json", result)
        out.rename(args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1", type=Path, default=REPO / "models/stage-c-gas-v1/weights.json")
    parser.add_argument("--v2", type=Path, required=True, help="Fixed numeric descriptor with adjacent CPU parity report")
    parser.add_argument("--original-prepared", type=Path, required=True, help="Frozen v1 test.extxyz and split_manifest.csv")
    parser.add_argument("--prepared", type=Path, required=True, help="Output directory from c_prepare_v2.py")
    parser.add_argument("--challenge", type=Path, required=True, help="Canonical Git bytes of data/stage_c_ts_gas.extxyz")
    parser.add_argument("--out", type=Path, required=True, help="Fresh directory for curves, projected forces and gates")
    score(parser.parse_args())


if __name__ == "__main__":
    main()
