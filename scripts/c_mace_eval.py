"""Evaluate a Stage C vacuum MACE model on the prepared held-out frames."""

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


def copy_main_model(name, destination):
    """Copy the exact tracked model bytes from origin/main, ignoring working-tree files."""
    path = PurePosixPath(name.replace("\\", "/"))
    if path.parts[:1] != ("models",) or ".." in path.parts or path.suffix != ".model":
        raise ValueError("--model expects a repository-relative models/... .model path")
    rev_parse = ["git", "-C", str(REPO), "rev-parse", "--verify"]
    commit = subprocess.check_output(rev_parse + ["refs/remotes/origin/main"], text=True).strip()
    blob = subprocess.check_output(rev_parse + [f"{commit}:{path}"], text=True).strip()
    with destination.open("wb") as output:
        subprocess.run(["git", "-C", str(REPO), "cat-file", "blob", blob], stdout=output, check=True)
    return {"path": path.as_posix(), "git_commit": commit, "git_blob": blob}


def evaluate(test_file, calculator):
    from ase import Atoms
    from ase.io import iread

    rows = []
    seen = set()
    for frame in iread(test_file, format="extxyz", index=":"):
        row = {key: str(frame.info[key]) for key in ("frame_id", "source_id", "phase", "window_id", "level")}
        row["rc_A"] = float(frame.info["rc"])
        if row["frame_id"] in seen or not np.isfinite(row["rc_A"]):
            raise ValueError(f"Duplicate frame ID or invalid RC at {row['frame_id']}")
        seen.add(row["frame_id"])
        # Water-sampled solute geometries also receive vacuum predictions.
        vacuum = Atoms(numbers=frame.numbers, positions=frame.positions, pbc=False)
        vacuum.calc = calculator
        row.update(frame_errors(
            frame.info["REF_energy"], vacuum.get_potential_energy(),
            frame.arrays["REF_forces"], vacuum.get_forces(),
        ))
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, required=True, help="Stage C prepared test.extxyz")
    parser.add_argument("--model", required=True, help="Model path relative to a fetched origin/main, under models/")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for the table and metrics")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()

    from mace.calculators import MACECalculator

    with tempfile.TemporaryDirectory() as scratch:
        model = Path(scratch) / "vacuum.model"
        provenance = copy_main_model(args.model, model)
        calculator = MACECalculator(model_paths=[str(model)], device=args.device)
        rows = evaluate(args.test, calculator)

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
