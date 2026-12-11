"""Compare default EMLE electrostatic embedding with paired B2 labels on held-out water frames."""

import argparse
import hashlib
import json
import platform
from importlib import metadata
from pathlib import Path

import numpy as np
from ase.io import iread
from c_prepare import b2_header


HARTREE_TO_EV = 27.211386245988  # CODATA 2018; model outputs Hartree.
EV_TO_KCAL_MOL = 96.48533212331002 / 4.184
THRESHOLD_KCAL_MOL = 1.0


def identifier(value):
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, (str, int, np.integer)) and not isinstance(value, bool):
        if str(value).strip():
            return str(value)
    raise ValueError(f"Expected a nonempty string or integer ID, got {value!r}")


def load_charge_sites(paths):
    """Index the original B2 water-only CSR sidecars by stable frame ID."""
    sites = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            ids, offset, q, pos = (data[key] for key in ("frame_id", "offset", "q", "pos"))
        if ids.ndim != 1 or offset.shape != (len(ids) + 1,) or offset.dtype.kind not in "iu":
            raise ValueError(f"{path}: invalid frame_id or offset dimensions/type")
        if (q.ndim != 1 or pos.shape != (len(q), 3) or offset[0] != 0
                or offset[-1] != len(q) or np.any(offset[1:] < offset[:-1])):
            raise ValueError(f"{path}: offsets must partition the q and pos arrays")
        if not np.isfinite(q).all() or not np.isfinite(pos).all():
            raise ValueError(f"{path}: nonfinite MM charges or coordinates")
        for i, value in enumerate(ids):
            frame_id = identifier(value)
            if frame_id in sites:
                raise ValueError(f"Duplicate point-charge frame_id: {frame_id}")
            start, end = offset[i:i+2]
            sites[frame_id] = q[start:end], pos[start:end]
    return sites


def default_emle(device_name, model_path=None, alpha_mode="species"):
    """Return one-frame inference function, yielding static and induced Hartree."""
    import torch
    from emle.models import EMLE

    device = torch.device(device_name)
    dtype = torch.float64
    model = EMLE(model=None if model_path is None else str(model_path), alpha_mode=alpha_mode,
                 device=device, dtype=dtype).eval()

    def predict(numbers, xyz, q, pos):
        # Explicit batch size one accommodates a different site count in every frame.
        with torch.no_grad():
            result = model(
                torch.as_tensor(numbers, dtype=torch.int64, device=device)[None],
                torch.as_tensor(q, dtype=dtype, device=device)[None],
                torch.as_tensor(xyz, dtype=dtype, device=device)[None],
                torch.as_tensor(pos, dtype=dtype, device=device)[None],
                qm_charge=0,
            )
        if tuple(result.shape) != (2, 1):
            raise ValueError(f"Expected EMLE static/induced output (2, 1), got {tuple(result.shape)}")
        return result[:, 0].detach().cpu().numpy()

    return predict


def evaluate(frames, sites, predict):
    """Evaluate only held-out water records, preserving the B2 join keys."""
    from make_stage_e_input import snapshot_digest

    rows = []
    seen = set()
    for atoms in frames:
        info = atoms.info
        frame_id = identifier(info["frame_id"])
        if frame_id in seen:
            raise ValueError(f"Duplicate held-out frame_id: {frame_id}")
        seen.add(frame_id)
        if info["phase"] == "gas":
            continue
        if info["phase"] != "water":
            raise ValueError(f"{frame_id}: unknown phase {info['phase']!r}")
        if frame_id not in sites:
            raise ValueError(f"{frame_id}: missing B2 point-charge record")
        reference = float(info["energy_emb"]) - float(info["energy_vac"])
        rc = float(info["rc"])
        if not np.isfinite([reference, rc]).all() or not np.isfinite(atoms.positions).all():
            raise ValueError(f"{frame_id}: nonfinite reference, reaction coordinate or geometry")
        if "e_int" in info and not np.isclose(reference, float(info["e_int"]), rtol=0, atol=1e-4):
            raise ValueError(f"{frame_id}: e_int differs from energy_emb - energy_vac (eV)")
        charges, positions = sites[frame_id]
        if len(charges) == 0:
            raise ValueError(f"{frame_id}: water frame has no embedding sites")
        numbers, xyz = atoms.numbers, atoms.positions
        solute_sha256 = snapshot_digest(numbers, xyz)
        snapshot_sha256 = snapshot_digest(numbers, xyz, charges, positions)
        components = np.asarray(predict(numbers, xyz, charges, positions))
        if components.shape != (2,) or not np.isfinite(components).all():
            raise ValueError(f"{frame_id}: expected two finite EMLE energy components")
        predicted = float(components.sum()) * HARTREE_TO_EV
        rows.append({
            "frame_id": frame_id, "source_id": identifier(info["source_id"]),
            "phase": "water", "window_id": identifier(info["window_id"]), "rc_A": rc,
            "solute_sha256": solute_sha256, "snapshot_sha256": snapshot_sha256,
            "n_mm_sites": len(charges), "reference_eV": reference,
            "predicted_eV": predicted, "error_eV": predicted - reference,
        })
    if not rows:
        raise ValueError("No held-out water frames available for the embedding MAE")
    mae_ev = float(np.mean([abs(row["error_eV"]) for row in rows]))
    mae_kcal = mae_ev * EV_TO_KCAL_MOL
    return {
        "reference": "energy_emb - energy_vac (identical solute geometry, no LJ)",
        "hartree_to_eV": HARTREE_TO_EV, "eV_to_kcal_mol": EV_TO_KCAL_MOL,
        "n_water_frames": len(rows), "mae_eV": mae_ev, "mae_kcal_mol": mae_kcal,
        "threshold_kcal_mol": THRESHOLD_KCAL_MOL,
        "threshold_exceeded": mae_kcal > THRESHOLD_KCAL_MOL, "frames": rows,
    }


def input_record(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"name": path.name, "sha256": digest.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("heldout", type=Path, help="Stage C held-out test.extxyz")
    parser.add_argument("--charges", type=Path, nargs="+", required=True,
                        help="Original B2 <name>_pc.npz sidecar(s) covering the water IDs")
    parser.add_argument("--output", type=Path, required=True, help="Per-frame and aggregate JSON report")
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu or cuda")
    parser.add_argument("--emle-model", type=Path, default=None,
                        help="EMLE .mat model (default: the package default model); match the MD's d_openmm.py --emle-model")
    parser.add_argument("--alpha-mode", choices=("species", "reference"), default="species",
                        help="EMLE polarizability mode; must match the MD (reference for models/emle-custom-r2scan3c)")
    args = parser.parse_args()
    sites = load_charge_sites(args.charges)
    frames = iread(args.heldout, format="extxyz", properties_parser=b2_header)
    report = evaluate(frames, sites, default_emle(args.device, args.emle_model, args.alpha_mode))
    if args.emle_model is None:
        report["model"] = "emle.models.EMLE (default electrostatic embedding, neutral solute)"
    else:
        report["model"] = f"emle.models.EMLE custom model {args.emle_model.name}, alpha_mode={args.alpha_mode}, neutral solute"
        report["emle_model"] = input_record(args.emle_model)
    report["alpha_mode"] = args.alpha_mode
    versions = {}
    for package in ("emle-engine", "torchani", "torch", "ase", "numpy", "scipy"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None  # an imported source checkout can lack package metadata
    report["runtime"] = {"python": platform.python_version(), "packages": versions,
                         "device": args.device, "dtype": "float64"}
    report["inputs"] = {"test": input_record(args.heldout),
                        "point_charge_sidecars": [input_record(p) for p in args.charges]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
