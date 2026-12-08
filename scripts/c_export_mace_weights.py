"""Export the SHA-pinned, merged gas-v1 native checkpoint; optionally check its 350 validation frames."""
import argparse
import csv
import hashlib
import io
import json
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from c_mace_weights import FORMAT, NATIVE_SHA256, VERSIONS, load_model

VALID_SHA256 = "df818efbf938fd774cd9f776ce8498d9d261383e53eb14ab435be60f11afc7a2"
LIMITS = {"total_eV": 5e-4, "interaction_eV": 1e-5, "force_eV_per_A": 1e-5}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_bytes((json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())


def read_pinned_native(path):
    from mace.modules import ScaleShiftMACE

    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != NATIVE_SHA256:
        raise ValueError("native source must be the exact merged gas-v1 checkpoint")
    # The archived e3nn code contains CUDA device tags independent of the outer map_location.
    jit_load = torch.jit.load
    def cpu_jit_load(*args, **kwargs):
        kwargs["map_location"] = "cpu"
        return jit_load(*args, **kwargs)
    with patch.object(torch.jit, "load", cpu_jit_load):
        model = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    if type(model) is not ScaleShiftMACE:
        raise ValueError("unexpected native model class")
    return model.eval()


def export(native, directory, *, model_format=FORMAT, source_sha256=NATIVE_SHA256):
    from e3nn.o3 import Irreps
    from mace.tools.scripts_utils import extract_config_mace_model

    directory.mkdir(exist_ok=True, parents=True)
    cfg = extract_config_mace_model(native)
    for key, value in cfg.items():
        if isinstance(value, (torch.Tensor, np.ndarray)):
            cfg[key] = value.tolist()
        elif isinstance(value, Irreps):
            cfg[key] = str(value)
        elif isinstance(value, type) or key == "gate":
            cfg[key] = value.__name__
    path = directory / "state_dict.npz"
    state = native.state_dict()
    np.savez(path, **{key: state[key].detach().cpu().numpy() for key in sorted(state)})
    descriptor = directory / "weights.json"
    write_json(descriptor, {
        "format": model_format, "dtype": "float32", "model_class": "ScaleShiftMACE",
        "architecture": cfg, "versions": VERSIONS, "source_model_sha256": source_sha256,
        "weights": {"file": path.name, "sha256": digest(path)},
    })
    return descriptor


def compare(native, rebuilt, descriptor, validation):
    from ase import Atoms
    from ase.io import iread
    from mace.calculators import MACECalculator

    if digest(validation) != VALID_SHA256:
        raise ValueError("expected the exact prepared 350-frame validation partition")
    captures = [{}, {}]
    def hook_for(slot):
        def record(_model, _inputs, result):
            captures[slot]["interaction"] = float(result["interaction_energy"].detach().cpu().item())
        return record
    models = [native, rebuilt]
    calculators = [MACECalculator(models=[m], device="cpu", default_dtype="float32") for m in models]
    hooks = [m.register_forward_hook(hook_for(i)) for i, m in enumerate(models)]
    maxima = {k: {"absolute_difference": -1.0} for k in LIMITS}
    records = {}
    components = 0
    try:
        for frame in iread(validation, index=":", format="extxyz"):
            frame_id = str(frame.info["frame_id"])
            if frame_id in records:
                raise ValueError(f"duplicate validation frame {frame_id}")
            predictions = []
            for i, calc in enumerate(calculators):
                captures[i].clear()
                atoms = Atoms(numbers=frame.numbers, positions=frame.positions, pbc=False)
                atoms.calc = calc
                predictions.append((atoms.get_potential_energy(), captures[i]["interaction"], atoms.get_forces()))
            first, second = predictions
            force_diff = np.abs(np.asarray(first[2], dtype=np.float64) - second[2])
            largest = np.unravel_index(force_diff.argmax(), force_diff.shape)
            values = dict(zip(LIMITS, (abs(first[0] - second[0]), abs(first[1] - second[1]),
                                       float(force_diff[largest]))))
            if not np.isfinite(list(values.values())).all():
                raise ValueError(f"non-finite comparison at {frame_id}")
            records[frame_id] = (frame_id, float(first[0]), float(second[0]), float(second[0] - first[0]),
                                 float(second[1] - first[1]), float(force_diff[largest]))
            components += force_diff.size
            for key, value in values.items():
                if value > maxima[key]["absolute_difference"]:
                    maxima[key] = {"absolute_difference": float(value), "frame_id": frame_id}
                    if key == "force_eV_per_A":
                        maxima[key].update(atom_index_0based=int(largest[0]), axis="xyz"[largest[1]])
    finally:
        for hook in hooks:
            hook.remove()
    if len(records) != 350 or components != 14700:
        raise ValueError("incorrect validation frame or force component count")
    per_frame = descriptor.with_name("weights_parity_frames.csv")
    with per_frame.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("frame_id", "native_total_eV", "rebuilt_total_eV", "rebuilt_minus_native_total_eV",
                         "rebuilt_minus_native_interaction_eV", "max_abs_force_diff_eV_per_A"))
        writer.writerows(records.values())
    passed = all(maxima[key]["absolute_difference"] <= bound for key, bound in LIMITS.items())
    result = {
        "device": "cpu", "dtype": "float32", "versions": {k: version(k) for k in ("mace-torch", "torch", "e3nn", "numpy", "ase")},
        "native_sha256": json.loads(descriptor.read_bytes())["source_model_sha256"], "descriptor_sha256": digest(descriptor),
        "weights_sha256": digest(descriptor.with_name("state_dict.npz")), "valid_extxyz_sha256": VALID_SHA256,
        "per_frame": {"file": per_frame.name, "sha256": digest(per_frame)},
        "validation_frames": len(records), "force_components": components, "maximum_absolute_difference": maxima,
        "acceptance_bounds": LIMITS, "passed": passed,
    }
    write_json(descriptor.with_name("weights_parity.json"), result)
    print(json.dumps(result, indent=2))
    if not passed:
        raise ValueError("CPU float32 parity threshold exceeded")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", required=True, type=Path, help="merged gas-v1 native checkpoint (SHA-pinned)")
    parser.add_argument("--out", required=True, type=Path, help="weights.json and state_dict.npz output directory")
    parser.add_argument("--validation", type=Path, help="prepared valid.extxyz, SHA-pinned; compare native and rebuilt on CPU")
    args = parser.parse_args()
    native = read_pinned_native(args.native)
    descriptor = export(native, args.out)
    rebuilt = load_model(descriptor)
    print(f"Verified numeric model {digest(descriptor)}")
    if args.validation:
        compare(native, rebuilt, descriptor, args.validation)


if __name__ == "__main__":
    main()
