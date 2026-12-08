"""Evaluate a Stage C vacuum MACE model on prepared or original B2-labelled frames."""

import argparse
import csv
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def frame_errors(ref_energy, pred_energy, ref_forces, pred_forces):
    """Return errors for total energy and Cartesian force components in ASE units."""
    energies = np.asarray([ref_energy, pred_energy], dtype=float)
    reference = np.asarray(ref_forces, dtype=float)
    prediction = np.asarray(pred_forces, dtype=float)
    if energies.shape != (2,) or not np.isfinite(energies).all():
        raise ValueError("Expected finite scalar reference and predicted energies")
    if reference.ndim != 2 or reference.shape[1] != 3 or not len(reference):
        raise ValueError("Expected reference forces with shape (n_atoms, 3)")
    if reference.shape != prediction.shape:
        raise ValueError("Reference and prediction force shapes differ")
    if not np.isfinite(reference).all() or not np.isfinite(prediction).all():
        raise ValueError("Non-finite reference or predicted force")
    delta = prediction - reference
    return {
        "n_atoms": len(reference),
        "reference_energy_eV": float(energies[0]),
        "predicted_energy_eV": float(energies[1]),
        "energy_error_eV": float(energies[1] - energies[0]),
        "force_component_mae_eV_per_A": float(np.mean(np.abs(delta))),
        "force_component_rmse_eV_per_A": float(np.sqrt(np.mean(delta**2))),
    }


def summarize(rows):
    """Weight total energies by frame and force-component errors by component."""
    if not rows:
        raise ValueError("No frames in held-out dataset")
    energy = np.array([row["energy_error_eV"] for row in rows])
    counts = np.array([3 * row["n_atoms"] for row in rows])
    mae = [row["force_component_mae_eV_per_A"] for row in rows]
    rmse = np.array([row["force_component_rmse_eV_per_A"] for row in rows])
    coords = [row["rc_A"] for row in rows]
    return {
        "n_frames": len(rows),
        "n_sources": len({row["source_id"] for row in rows}),
        "n_windows": len({row["window_id"] for row in rows}),
        "n_force_components": int(sum(counts)),
        "rc_min_A": min(coords),
        "rc_max_A": max(coords),
        "energy_mae_eV": float(np.mean(np.abs(energy))),
        "energy_rmse_eV": float(np.sqrt(np.mean(energy**2))),
        "force_component_mae_eV_per_A": float(np.average(mae, weights=counts)),
        "force_component_rmse_eV_per_A": float(np.sqrt(np.average(rmse**2, weights=counts))),
    }


def copy_model_blob(commit, path, destination):
    git = ["git", "-C", str(REPO)]
    blob = subprocess.check_output(git + ["rev-parse", "--verify", f"{commit}:{path}"], text=True).strip()
    with destination.open("wb") as output:
        subprocess.run(git + ["cat-file", "blob", blob], stdout=output, check=True)
    return blob


def copy_main_model(name, destination):
    """Copy the model and its required files from a single fetched origin/main commit."""
    path = PurePosixPath(name.replace("\\", "/"))
    if (path.parts[:1] != ("models",) or ".." in path.parts
            or not (path.suffix == ".model" or path.name == "weights.json")):
        raise ValueError("--model expects a .model or weights.json path under models/")
    commit = subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "--verify", "refs/remotes/origin/main"], text=True
    ).strip()
    blob = copy_model_blob(commit, path, destination)
    model_sha256 = hashlib.sha256(destination.read_bytes()).hexdigest()
    provenance = {"path": path.as_posix(), "git_commit": commit, "git_blob": blob,
                  "mace_model_sha256": model_sha256}
    if path.name == "weights.json":
        archive = path.with_name("state_dict.npz")
        staged = destination.with_name(archive.name)
        archive_blob = copy_model_blob(commit, archive, staged)
        provenance.update(descriptor_sha256=model_sha256,
                          state_dict_path=archive.as_posix(), state_dict_git_blob=archive_blob,
                          state_dict_sha256=hashlib.sha256(staged.read_bytes()).hexdigest())
    return provenance


def load_main_calculator(name, directory, device):
    model = directory / PurePosixPath(name.replace("\\", "/")).name
    provenance = copy_main_model(name, model)
    if model.name == "weights.json":
        from c_mace_weights import load_calculator
        calculator = load_calculator(model, device=device, dtype="float32")
    else:
        from mace.calculators import MACECalculator
        calculator = MACECalculator(model_paths=[str(model)], device=device)
    return calculator, provenance


def vacuum_reference(frame):
    """Read paired vacuum labels and require agreement when both conventions occur."""
    pairs = []
    for energy_key, force_key in (("REF_energy", "REF_forces"), ("energy_vac", "forces_vac")):
        has_energy = energy_key in frame.info
        has_forces = force_key in frame.arrays
        if has_energy != has_forces:
            raise ValueError(f"{frame.info['frame_id']}: {energy_key} and {force_key} must occur together")
        if has_energy:
            pairs.append((frame.info[energy_key], frame.arrays[force_key]))
    if not pairs:
        raise ValueError(f"{frame.info['frame_id']}: missing vacuum energy and forces")
    if len(pairs) == 2 and not all(np.array_equal(a, b) for a, b in zip(*pairs)):
        raise ValueError(f"{frame.info['frame_id']}: conflicting REF and B2 vacuum labels")
    return pairs[0]


def evaluate(test_file, calculator, sites=None):
    from ase import Atoms
    from ase.io import iread
    from c_prepare import b2_header
    from make_stage_e_input import snapshot_digest

    rows = []
    seen = set()
    for frame in iread(test_file, format="extxyz", index=":", properties_parser=b2_header):
        row = {key: str(frame.info[key]) for key in ("frame_id", "source_id", "phase", "window_id", "level")}
        row["rc_A"] = float(frame.info["rc"])
        if row["frame_id"] in seen or not np.isfinite(row["rc_A"]):
            raise ValueError(f"Duplicate frame ID or invalid RC at {row['frame_id']}")
        seen.add(row["frame_id"])
        ref_energy, ref_forces = vacuum_reference(frame)
        # Water-sampled solute geometries also receive vacuum predictions.
        vacuum = Atoms(numbers=frame.numbers, positions=frame.positions, pbc=False)
        solute_sha256 = snapshot_digest(vacuum.numbers, vacuum.positions)
        if row["phase"] == "gas":
            snapshot_sha256 = solute_sha256
        elif row["phase"] == "water":
            snapshot_sha256 = ""
            if sites is not None:
                frame_id = row["frame_id"]
                if frame_id not in sites or len(sites[frame_id][0]) == 0:
                    raise ValueError(f"{frame_id}: missing or empty B2 water point-charge record")
                # Sites identify the production snapshot; MACE sees only the solute.
                charges, positions = sites[frame_id]
                snapshot_sha256 = snapshot_digest(vacuum.numbers, vacuum.positions, charges, positions)
        else:
            raise ValueError(f"{row['frame_id']}: unknown phase {row['phase']!r}")
        vacuum.calc = calculator
        row.update(frame_errors(
            ref_energy, vacuum.get_potential_energy(), ref_forces, vacuum.get_forces(),
        ))
        row["solute_sha256"] = solute_sha256
        row["snapshot_sha256"] = snapshot_sha256
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, required=True,
                        help="Prepared REF_energy/REF_forces or original B2 energy_vac/forces_vac EXTXYZ")
    parser.add_argument("--model", required=True,
                        help="Tracked models/.../weights.json or native .model from a fetched origin/main")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for the table and metrics")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--charges", type=Path, nargs="+",
                        help="Original B2 sidecar(s) for recording complete water snapshot identities")
    args = parser.parse_args()

    sites = None
    if args.charges:
        from c_emle import load_charge_sites
        sites = load_charge_sites(args.charges)

    with tempfile.TemporaryDirectory() as scratch:
        calculator, provenance = load_main_calculator(args.model, Path(scratch), args.device)
        rows = evaluate(args.test, calculator, sites)
        for row in rows:
            row["mace_model_sha256"] = provenance["mace_model_sha256"]

    metrics = {
        "model": provenance,
        "test_sha256": hashlib.sha256(args.test.read_bytes()).hexdigest(),
        "overall": summarize(rows),
        "by_phase": {
            phase: summarize([row for row in rows if row["phase"] == phase])
            for phase in sorted({row["phase"] for row in rows})
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as staging:
        table = Path(staging) / "mace_frames.csv"
        with table.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        summary = Path(staging) / "mace_metrics.json"
        summary.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        table.replace(args.out / table.name)
        summary.replace(args.out / summary.name)


if __name__ == "__main__":
    main()
