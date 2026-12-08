"""Prepare source-grouped, in-vacuo MACE datasets from stage B2 solute extxyz."""

import argparse
import csv
import hashlib
import json
import random
import re
import shlex
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from ase.io import iread, read
from ase.io.extxyz import key_val_str_to_dict, output_column_format


LEVEL = "r2SCAN-3c / ORCA 6.1.0"
BENCHMARKED_LEVELS = (LEVEL, "r2SCAN-3c / ORCA 6.1.1")
SPLITS = ("train", "valid", "test")
METADATA = ("frame_id", "source_id", "phase", "window_id", "rc", "level")
# Midpoints between the approximate reactant, TS and product RCs in roadmap #4.
RC_EDGES = (-1.0, 0.45)


def scalar(value, name):
    array = np.asarray(value)
    if array.shape != () or array.dtype.kind not in "iuf" or not np.isfinite(array):
        raise ValueError(f"{name} must be a finite number")
    return float(array)


def check_units(info):
    # B2 defines these units even when a file omits explicit unit fields.
    dimensions = {"energy": "ev", "force": "ev/a", "length": "a", "rc": "a"}
    for field, expected in dimensions.items():
        for key in (f"{field}_unit", f"{field}_units", f"units_{field}"):
            if key in info:
                unit = str(info[key]).strip().lower().replace("ångström", "a")
                unit = unit.replace("angstrom", "a").replace("å", "a").replace(" ", "")
                if unit != expected:
                    raise ValueError(f"incompatible {key}: {info[key]!r} (expected {expected})")


def validate(atoms, expected_numbers, level):
    info = atoms.info
    for key in ("frame_id", "source_id", "window_id"):
        value = info.get(key)
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (str, int, np.integer)) or not str(value).strip()):
            raise ValueError(f"missing or invalid {key}")
    if info.get("phase") not in ("gas", "water"):
        raise ValueError("phase must be gas or water")
    accepted_levels = (level,) if isinstance(level, str) else level
    if not isinstance(info.get("level"), str) or info["level"] not in accepted_levels:
        raise ValueError(f"reference level {info.get('level')!r} not in accepted levels {accepted_levels!r}")
    check_units(info)
    scalar(info.get("rc"), "rc")
    numbers = atoms.numbers
    if not len(numbers) or np.any(numbers <= 0) or not np.array_equal(numbers, expected_numbers):
        raise ValueError("missing or inconsistent ordered solute atomic numbers")
    if not np.all(np.isfinite(atoms.positions)):
        raise ValueError("nonfinite solute coordinates")
    if np.any(atoms.pbc):
        raise ValueError("in-vacuo MACE requires whole, nonperiodic solute geometries (pbc=F F F)")
    energy = scalar(info.get("energy_vac"), "energy_vac")
    for key in ("forces_vac", "forces_emb"):
        if key == "forces_vac" or key in atoms.arrays:
            forces = np.asarray(atoms.arrays.get(key))
            if (forces.shape != (len(atoms), 3) or forces.dtype.kind not in "iuf"
                    or not np.isfinite(forces).all()):
                raise ValueError(f"{key} must be a finite (n_atoms, 3) array")
    for key in ("energy_emb", "e_int"):
        if key in info:
            scalar(info[key], key)
    if "energy_emb" in info and "e_int" in info:
        if not np.isclose(info["energy_emb"] - energy, info["e_int"], rtol=0, atol=1e-4):
            raise ValueError("e_int differs from energy_emb - energy_vac by more than 0.0001 eV")
    info["REF_energy"] = energy
    atoms.set_array("REF_forces", None)
    atoms.set_array("REF_forces", atoms.arrays["forces_vac"].astype(float))
    info.update(energy_unit="eV", force_unit="eV/Angstrom", length_unit="Angstrom")


def b2_header(line):
    """Check the literal B2 join keys before ASE can collapse distinct spellings."""
    values = key_val_str_to_dict(line)
    for token in shlex.split(line):
        key, sep, literal = token.partition("=")
        if sep and key in ("frame_id", "source_id") and str(values[key]) != literal:
            raise ValueError(f"ambiguous {key} {literal!r}: ASE reads {values[key]!r}; "
                             "use an unambiguous ID in both the B2 records and their sidecars")
    return values


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_records(inputs, level, reference_xyz):
    records = {}
    numbers = None if reference_xyz is None else read(reference_xyz, index=0).numbers.copy()
    for path in inputs:
        frames = iread(path, index=":", format="extxyz", properties_parser=b2_header)
        for index, atoms in enumerate(frames, 1):
            if numbers is None:
                numbers = atoms.numbers.copy()
            try:
                validate(atoms, numbers, level)
                frame_id = str(atoms.info["frame_id"])
                if frame_id in records:
                    raise ValueError(f"duplicate frame_id {frame_id!r}")
            except ValueError as exc:
                raise ValueError(f"{path.name}, record {index} ({atoms.info.get('frame_id')!r}): {exc}") from exc
            records[frame_id] = atoms
    if not records:
        raise ValueError("no B2 frames in the input")
    return records


def split_sources(records, seed):
    phases = defaultdict(set)
    for atoms in records.values():
        phases[str(atoms.info["source_id"])].add(atoms.info["phase"])
    if len(phases) < 3:
        raise ValueError("train/valid/test require at least three independent source_id groups")
    rng = random.Random(seed)
    strata = defaultdict(list)
    for source in sorted(phases):
        strata[tuple(sorted(phases[source]))].append(source)
    # Split each phase stratum if possible. Pool sparse strata so each split
    # still receives complete sources; coverage.json exposes any absent phase.
    pools = list(strata.values()) if min(map(len, strata.values())) >= 3 else [sorted(phases)]
    assignment = {}
    for pool in pools:
        rng.shuffle(pool)
        held = max(1, round(0.15 * len(pool)))
        sizes = {"train": len(pool) - 2 * held, "valid": held, "test": held}
        buckets = {name: [] for name in SPLITS}
        remaining = pool.copy()
        # In small mixed pools, keep an independent water test source for EMLE
        # and give training access to both phases wherever capacity permits.
        for phase, order in (("water", ("test", "train", "valid")), ("gas", ("train", "test", "valid"))):
            for name in order:
                group = buckets[name]
                if len(group) < sizes[name] and not any(phase in phases[s] for s in group):
                    source = next((s for s in remaining if phase in phases[s]), None)
                    if source is not None:
                        group.append(source)
                        remaining.remove(source)
        rest = iter(remaining)
        for name, group in buckets.items():
            group.extend(next(rest) for _ in range(sizes[name] - len(group)))
            assignment.update((source, name) for source in group)
    return assignment


def coverage(frames, accepted_levels=()):
    report = {}
    for phase in ("gas", "water"):
        rows = [atoms.info for atoms in frames if atoms.info["phase"] == phase]
        rc = np.array([row["rc"] for row in rows])
        level_counts = Counter(row["level"] for row in rows)
        report[phase] = {
            "frames": len(rows),
            "level_counts": {level: level_counts[level] for level in accepted_levels or sorted(level_counts)},
            "sources": len({str(row["source_id"]) for row in rows}),
            "windows": sorted({str(row["window_id"]) for row in rows}),
            "rc_range_A": [float(rc.min()), float(rc.max())] if len(rc) else None,
            "rc_region_counts": np.bincount(np.digitize(rc, RC_EDGES), minlength=3).tolist(),
        }
    return report


def write_split(path, frames):
    """Use ASE's EXTXYZ schema with round-trip precision for per-atom floats."""
    with path.open("w", encoding="utf-8") as stream:
        for atoms in frames:
            arrays = {"symbols": np.asarray(atoms.get_chemical_symbols()), "positions": atoms.positions}
            arrays.update((key, array) for key, array in atoms.arrays.items()
                          if key not in ("symbols", "positions", "numbers", "species", "pos"))
            header, _, _, fmt = output_column_format(atoms, list(arrays), arrays)
            # ASE's eight fixed decimals can change coordinates at half-bin ties
            # before stage E computes the snapshot digest from the split file.
            fmt = re.sub(r"%[-+ 0-9.]*[eEfFgG]", "%.17g", fmt)
            stream.write(f"{len(atoms)}\n{header}\n")
            columns = [array.reshape(len(atoms), -1) for array in arrays.values()]
            for row in zip(*columns):
                stream.write(fmt % tuple(value for field in row for value in field))


def prepare(inputs, out, seed=2026, level=LEVEL, reference_xyz=None, allow_benchmarked_orca_versions=False):
    if out.exists():
        raise ValueError(f"output directory already exists: {out}")
    if allow_benchmarked_orca_versions and level not in BENCHMARKED_LEVELS:
        raise ValueError(f"--allow-benchmarked-orca-versions conflicts with --level {level!r}")
    accepted_levels = BENCHMARKED_LEVELS if allow_benchmarked_orca_versions else (level,)
    inputs = tuple(inputs)
    records = read_records(inputs, accepted_levels, reference_xyz)
    assignment = split_sources(records, seed)
    splits = {name: [] for name in SPLITS}
    for key in sorted(records):
        atoms = records[key]
        splits[assignment[str(atoms.info["source_id"])]].append(atoms)
    actual_levels = sorted({atoms.info["level"] for atoms in records.values()})
    summary = {
        "seed": seed, "level": actual_levels[0] if len(actual_levels) == 1 else None,
        "accepted_levels": list(accepted_levels), "actual_levels": actual_levels,
        "inputs": sorted(({"name": path.name, "sha256": file_hash(path)} for path in inputs),
                         key=lambda item: (item["name"], item["sha256"])),
        "ordered_atomic_numbers": next(iter(records.values())).numbers.tolist(),
        "units": {"energy": "eV", "forces": "eV/Angstrom", "positions": "Angstrom", "rc": "Angstrom"},
        "rc_region_edges_A": RC_EDGES, "rc_regions": ["reactant-side", "transition-region", "product-side"],
        "splits": {name: coverage(frames, accepted_levels) for name, frames in splits.items()},
    }
    if reference_xyz is not None:
        summary["reference_xyz"] = {"name": reference_xyz.name, "sha256": file_hash(reference_xyz)}
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as stage:
        bundle = Path(stage) / "prepared"
        bundle.mkdir()
        with (bundle / "split_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
            manifest = csv.DictWriter(stream, fieldnames=("split", *METADATA))
            manifest.writeheader()
            for name, frames in splits.items():
                write_split(bundle / f"{name}.extxyz", frames)
                for atoms in frames:
                    manifest.writerow({"split": name, **{key: atoms.info[key] for key in METADATA}})
        (bundle / "coverage.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        bundle.rename(out)
    for split, phases in summary["splits"].items():
        for phase, counts in phases.items():
            missing = [label for label, n in zip(summary["rc_regions"], counts["rc_region_counts"]) if n == 0]
            if missing:
                print(f"Warning: {split}/{phase} has no frames in RC regions {', '.join(missing)}.",
                      file=sys.stderr)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Writes train/valid/test.extxyz with REF_energy (eV) and REF_forces (eV/Angstrom), "
        "split_manifest.csv and per-split phase/RC coverage.json. Groups use approximate "
        "70/15/15 source counts, stratified by phase when possible. B2 labels and IDs remain "
        "on the records. Use the original B2 point-charge sidecars for EMLE."
    ))
    parser.add_argument("inputs", type=Path, nargs="+", help="one or more labelled B2 solute extxyz files")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--seed", type=int, default=2026, help="source shuffle seed (default 2026)")
    parser.add_argument("--level", default=LEVEL, help="required common B2 reference level (default %(default)s)")
    parser.add_argument("--allow-benchmarked-orca-versions", action="store_true",
                        help="accept r2SCAN-3c labels from both ORCA 6.1.0 and 6.1.1 under the stage X benchmark")
    parser.add_argument("--reference-xyz", type=Path,
                        help="compare the ordered solute elements to the stage A structure (e.g. system/reactant.xyz)")
    args = parser.parse_args()
    try:
        prepare(args.inputs, args.out, args.seed, args.level, args.reference_xyz,
                allow_benchmarked_orca_versions=args.allow_benchmarked_orca_versions)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
