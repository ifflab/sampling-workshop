"""Prepare the lineage-preserving gas v2 fit from merged B1 and B2 labels (#67)."""

import argparse
import csv
import json
import subprocess
import tempfile
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np
from ase.io import iread

from b2_io import BOHR_TO_ANG, HARTREE_TO_EV
from c_prepare import LEVEL, METADATA, SPLITS, b2_header, file_hash, read_records, write_split
from make_stage_e_input import snapshot_digest


REPO = Path(__file__).resolve().parents[1]
ORIGINAL = "data/gas.extxyz"
B1 = "data/b1/gas.extxyz"
TS_TEST = "data/stage_c_ts_gas.extxyz"
MANIFEST = "models/stage-c-gas-v1/split_manifest.csv"
REFERENCE = "system/reactant.xyz"
V1_PROVENANCE = "models/stage-c-gas-v1/provenance.json"
ONSET = "validation/stage_d_w21_onset/onset_frames.extxyz"
LABELS = "data/gas_stretch_al1.extxyz"
EVIDENCE = "data/gas_stretch_al1_summary.json"
FROZEN_MANIFEST_SHA = "19675ed8790bbb65d029c511dee77b28729129e157df97f7c92f0b76555109fe"
ORIGINAL_SHA = "c3722507b52b17f3b56de241c5eba621ff7ac505d4d71452d793628fb28be1cf"


def index_parents(path):
    parents = {}
    for atoms in iread(path, index=":", format="extxyz", properties_parser=b2_header):
        frame_id = str(atoms.info["frame_id"])
        if frame_id in parents:
            raise ValueError(f"duplicate B1 parent: {frame_id}")
        parents[frame_id] = str(atoms.info["source_id"])
    return parents


def frozen_assignment(records, rows):
    assigned, source_split = {}, {}
    for row in rows:
        frame_id, source, split = row["frame_id"], row["source_id"], row["split"]
        if frame_id in assigned or frame_id not in records or split not in SPLITS:
            raise ValueError(f"invalid v1 frame assignment: {frame_id}")
        info = records[frame_id].info
        for key in METADATA:
            if str(info[key]) != row[key]:
                raise ValueError(f"v1 manifest and original label disagree: {frame_id} {key}")
        if source_split.setdefault(source, split) != split:
            raise ValueError(f"original parent source crosses splits: {source}")
        assigned[frame_id] = split
    if assigned.keys() != records.keys():
        raise ValueError("v1 assignment does not cover exactly the original labels")
    return assigned, source_split


def build_partitions(original, frozen, augmented, parents, reserved, decisions, onset=None):
    """Keep the original order and assignments. Record each distinct input once."""
    assigned, source_split = frozen_assignment(original, frozen)
    pools = {split: [] for split in SPLITS}
    ledger, current_hashes, series_parents = [], {}, {}

    def add_identity(frame_id, atoms):
        digest = snapshot_digest(atoms.numbers, atoms.positions)
        if digest in current_hashes:
            raise ValueError(f"duplicate snapshot for {frame_id} and {current_hashes[digest]}")
        current_hashes[digest] = frame_id
        return digest

    for frame_id, atoms in reserved.items():
        add_identity(frame_id, atoms)
    for frame_id, split in assigned.items():
        atoms = original[frame_id]
        if frame_id in reserved or parents.get(frame_id) != str(atoms.info["source_id"]):
            raise ValueError(f"original parent or independent test ID mismatch: {frame_id}")
        digest = add_identity(frame_id, atoms)
        pools[split].append(atoms)
        ledger.append(dict(frame_id=frame_id, source_id=atoms.info["source_id"], series_id=None,
                           parent_frame_id=frame_id, parent_source_id=atoms.info["source_id"],
                           split=split, snapshot_sha256=digest, origin="v1",
                           min_reactive_bond_A=None, target_min_reactive_bond_A=None,
                           rks_to_uhf_stability="unmeasured", bs_uks_minus_rks_kcal_mol=None,
                           presentations=1, reason="original"))

    if not augmented.keys() <= decisions.keys():
        raise ValueError("missing electronic-state/provenance decision for an augmented label")
    for frame_id, decision in sorted(decisions.items()):
        if frame_id in parents or frame_id in reserved or frame_id in original:
            raise ValueError(f"augmented ID collides with an existing B1 or test ID: {frame_id}")
        parent, source = decision["parent_frame_id"], decision["parent_source_id"]
        series = decision["series_id"]
        if parents.get(parent) != source or source not in source_split:
            raise ValueError(f"{frame_id}: unknown or inconsistent original B1 parent")
        if series_parents.setdefault(series, (parent, source)) != (parent, source):
            raise ValueError(f"augmentation series {series} claims distinct parents")
        split = source_split[source]
        if decision.get("stage_c_split", split) != split:
            raise ValueError(f"{frame_id}: reported split conflicts with frozen B1 parent")
        reason, digest, shorter = decision["reason"], None, None
        count = 0
        if frame_id in augmented:
            atoms = augmented[frame_id]
            info = atoms.info
            if info["source_id"] != source or info["phase"] != "gas" or str(info["window_id"]) != "-1":
                raise ValueError(f"{frame_id}: expected the diagnostic gas label for {series}, window -1")
            for key in ("parent_frame_id", "parent_source_id", "series_id"):
                if key in info and info[key] != decision[key]:
                    raise ValueError(f"{frame_id}: inconsistent {key}")
            digest = add_identity(frame_id, atoms)
            if digest != decision["snapshot_sha256"]:
                raise ValueError(f"{frame_id}: labelled geometry differs from the reference manifest")
            if decision.get("subset") == "subset_a_w21_onset" and (not onset or digest not in onset):
                raise ValueError(f"{frame_id}: cannot match ordered geometry to original #61 onset")
            if onset and digest in onset:
                intake = onset[digest]
                if (parent, source) != (intake["parent_frame_id"], intake["parent_source_id"]):
                    raise ValueError(f"{frame_id}: #61 replay parent disagrees with B1 lineage")
                if not intake["selected"] and reason == "eligible":
                    reason = "excluded #61 diagnostic geometry"
            positions = atoms.positions
            d_break = np.linalg.norm(positions[2] - positions[3])
            d_form = np.linalg.norm(positions[0] - positions[5])
            shorter = float(min(d_break, d_form))
            if abs(info["rc"] - (d_break - d_form)) > 1e-5:
                raise ValueError(f"{frame_id}: RC differs from ordered atomic coordinates")
            # Target construction in #63 can place a nominal 3.50 A endpoint a few ulps above 3.5.
            if reason == "eligible" and shorter > 3.5 + 1e-8:
                reason = "shorter bond exceeds 3.5 A"
            if reason == "eligible":
                count = 3 if split == "train" else 1
                pools[split].extend([atoms] * count)
        elif reason == "eligible":
            raise ValueError(f"{frame_id}: approved reference has no energy/forces")
        ledger.append(dict(frame_id=frame_id, source_id=source, series_id=series, parent_frame_id=parent,
                           parent_source_id=source, split=split, snapshot_sha256=digest,
                           origin="augmentation", min_reactive_bond_A=shorter,
                           target_min_reactive_bond_A=decision.get("target_min_reactive_bond_A"),
                           rks_to_uhf_stability=decision.get("rks_to_uhf_stability", "unmeasured"),
                           bs_uks_minus_rks_kcal_mol=decision.get("bs_uks_minus_rks_kcal_mol"),
                           presentations=count, reason=reason))
    return pools, ledger


def merged_inputs(repo, revision, paths, directory):
    git = ["git", "-C", str(repo)]
    commit = subprocess.check_output(git + ["rev-parse", "--verify", "--end-of-options",
                                            revision + "^{commit}"], text=True).strip()
    subprocess.run(git + ["merge-base", "--is-ancestor", commit, "refs/remotes/origin/main"], check=True)
    sources = {}
    for name in paths:
        rel = PurePosixPath(name)
        if (rel.is_absolute() or ".." in rel.parts or "\\" in name
                or ":" in name or not rel.parts):
            raise ValueError(f"expected a relative repository path: {name}")
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            subprocess.run(git + ["cat-file", "blob", f"{commit}:{name}"], stdout=handle, check=True)
        sources[name] = path
    return commit, sources


def write_prepared(out, pools, ledger, original_hashes, inputs, commit):
    # The parity set uses the exact 350 original validation frames in original order.
    original_valid = [r for r in ledger if r["origin"] == "v1" and r["split"] == "valid"]
    write_split(out / "original_valid.extxyz", pools["valid"][:len(original_valid)])
    if file_hash(out / "original_valid.extxyz") != original_hashes["valid"]:
        raise ValueError("original validation parity EXTXYZ differs from v1")
    for split in SPLITS:
        write_split(out / f"{split}.extxyz", pools[split])
    with (out / "split_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ledger[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(ledger)
    summary = {"revision": commit, "inputs_sha256": {name: file_hash(path) for name, path in inputs.items()},
               "presentation_counts": {split: len(pools[split]) for split in SPLITS},
               "unique_eligible_counts": dict(Counter(r["split"] for r in ledger if r["presentations"])),
               "outputs_sha256": {path.name: file_hash(path) for path in sorted(out.iterdir())}}
    (out / "provenance.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def read_decisions(path, label_path):
    """Read the converged constrained-RKS labels and separately retain measured UHF instabilities."""
    report = json.loads(path.read_text(encoding="utf-8"))
    dataset = report["dataset_files"]
    rows = report["frames"]
    if (report["level"] != LEVEL or report["keywords"] != "r2SCAN-3c TightSCF EnGrad"
            or (report["charge"], report["multiplicity"], report["spin_treatment"]) !=
            (0, 1, "closed-shell RKS singlet")):
        raise ValueError("expected neutral, singlet RKS r2SCAN-3c ORCA 6.1.0 EnGrad labels")
    if (dataset["extxyz"] != LABELS or dataset["extxyz_sha256"] != file_hash(label_path)
            or dataset["n_frames_converged"] != len(rows) or dataset["n_frames_attempted"] != len(rows)
            or dataset["n_frames_failed"] != 0):
        raise ValueError("label digest or complete convergence accounting differs from #63")
    if (report["constants"]["hartree_to_ev"] != HARTREE_TO_EV
            or report["constants"]["bohr_to_ang"] != BOHR_TO_ANG):
        raise ValueError("incompatible label unit conversions")
    rigid_checks = {r["frame_id"]: r for r in report["w21_rks_to_uhf_stability_check_subset_b"]["bins"]}
    decisions = {}
    for row in rows:
        fid = row["frame_id"]
        if fid in decisions:
            raise ValueError(f"duplicate electronic-state decision: {fid}")
        check = row.get("rks_to_uhf_stability", rigid_checks.get(fid))
        result = dict(row, reason="eligible", snapshot_sha256=row["solute_sha256"])
        if check is not None:
            if abs(check["rks_energy_Eh"] - row["energy_vac_Eh"]) > 1e-6:
                raise ValueError(f"{fid}: stability check and EnGrad RKS energies disagree")
            result["rks_to_uhf_stability"] = "unstable" if check["rks_instability_present"] else "stable"
            result["bs_uks_minus_rks_kcal_mol"] = check["bs_uks_minus_rks_kcal_mol"]
        decisions[fid] = result
    return decisions


def check_references(augmented, decisions, original):
    """Cross-check RKS energies, Cartesian force units, geometry and rigid-scan ancestry."""
    if augmented.keys() != decisions.keys():
        raise ValueError("reviewed #63 manifest and labelled frame ID sets differ")
    for fid, atoms in augmented.items():
        row = decisions[fid]
        force = atoms.arrays["forces_vac"]
        d_break = np.linalg.norm(atoms.positions[2] - atoms.positions[3])
        d_form = np.linalg.norm(atoms.positions[0] - atoms.positions[5])
        actual = (atoms.info["energy_vac"], atoms.info["energy_vac"] / HARTREE_TO_EV,
                  np.sqrt(np.mean(force**2)), np.max(np.abs(force)), d_break, d_form,
                  min(d_break, d_form))
        reported = tuple(row[key] for key in ("energy_vac_eV", "energy_vac_Eh", "orca_rms_force_eV_per_A",
                         "orca_max_abs_force_eV_per_A", "d_break_A", "d_form_A", "min_reactive_bond_A"))
        if not np.allclose(actual, reported, atol=1e-8, rtol=0) or atoms.info["selected"] != 0:
            raise ValueError(f"{fid}: reported RKS energy, forces, geometry or diagnostic marker mismatch")
        if row["subset"] == "subset_b_rigid_stretch":
            transform = row["rigid_transform"]
            if (transform["type"] != "rigid_translation_fragment2_along_com_vector"
                    or transform["fragment2_indices_0based"] != [3, 4, 5, 9, 10, 11, 12, 13]
                    or transform["tilt_deg"] != 0.0):
                raise ValueError(f"{fid}: unexpected B1 parent transform")
            transformed = original[row["parent_frame_id"]].positions.copy()
            transformed[transform["fragment2_indices_0based"]] += (
                np.asarray(transform["unit_vector"]) * transform["delta_A"])
            if not np.allclose(transformed, atoms.positions, atol=1e-8, rtol=0):
                raise ValueError(f"{fid}: cannot reconstruct from named B1 parent")
        elif row["subset"] != "subset_a_w21_onset":
            raise ValueError(f"{fid}: unknown augmentation subset")


def prepare(repo, revision, out):
    if out.exists():
        raise ValueError(f"output directory already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)
        commit, inputs = merged_inputs(repo, revision, [ORIGINAL, B1, TS_TEST, MANIFEST, REFERENCE, ONSET,
                                                       V1_PROVENANCE, LABELS, EVIDENCE],
                                       stage / "inputs")
        if file_hash(inputs[MANIFEST]) != FROZEN_MANIFEST_SHA or file_hash(inputs[ORIGINAL]) != ORIGINAL_SHA:
            raise ValueError("v1 split manifest or original B2 labels differ from the published frozen inputs")
        with inputs[MANIFEST].open(encoding="utf-8") as handle:
            frozen = list(csv.DictReader(handle))
        original = read_records([inputs[ORIGINAL]], LEVEL, inputs[REFERENCE])
        reserved = read_records([inputs[TS_TEST]], LEVEL, inputs[REFERENCE])
        augmented = read_records([inputs[LABELS]], LEVEL, inputs[REFERENCE])
        decisions = read_decisions(inputs[EVIDENCE], inputs[LABELS])
        check_references(augmented, decisions, original)
        onset = {snapshot_digest(a.numbers, a.positions): a.info for a in iread(inputs[ONSET], index=":")}
        pools, ledger = build_partitions(original, frozen, augmented, index_parents(inputs[B1]),
                                         reserved, decisions, onset)
        if not any(r["origin"] == "augmentation" and r["presentations"] == 3 for r in ledger):
            raise ValueError("no eligible augmented train records")
        original_hashes = json.loads(inputs[V1_PROVENANCE].read_text())["prepared_extxyz_sha256"]
        bundle = stage / "prepared"
        bundle.mkdir()
        write_prepared(bundle, pools, ledger, original_hashes, inputs, commit)
        bundle.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--data-commit", required=True, help="revision merged to origin/main containing #63")
    parser.add_argument("--out", required=True, type=Path, help="new directory for the prepared v2 data")
    args = parser.parse_args()
    try:
        prepare(args.repo, args.data_commit, args.out)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
