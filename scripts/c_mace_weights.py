"""Read the workshop's version-pinned plain-data gas MACE packages for ASE and Stage D."""
import hashlib
import io
import json
import math
import re
import zipfile
from importlib.metadata import version
from pathlib import Path


FORMAT = "stage-c-gas-v1-mace-npz-v1"
V2_FORMAT = "stage-c-gas-v2-mace-npz-v1"
V3_FORMAT = "stage-c-gas-v3-mace-npz-v1"
# The validation-selected v2 export passed the 350-frame CPU parity check in the fit process.
V2_NATIVE_SHA256 = "2e6c3ebce5511f5e3eb01264d97c8c4734142c013c36d9056dcdb0cf13ee2f88"
V2_DESCRIPTOR_SHA256 = "91a7d5417a78946fc3f10494a58a7ed1c18f2d08741b6cc12d19a03e960c0aa8"
# The #98/#109 ZBL+Huber v3 export (seed=2026) passed the 350-frame CPU parity check in the fit process.
V3_NATIVE_SHA256 = "824668e9efba2205c3baf1666e0b6008fcf726c3dbed4be5ef01901d090bc593"
V3_DESCRIPTOR_SHA256 = "51942e808bd4e702ee126a789cb1cdcb0ebb551f8fd0d8c4a7c994aa6e2a96ec"
VERSIONS = {"mace-torch": "0.3.17", "e3nn": "0.4.4"}
NATIVE_SHA256 = "67df93eb8482866f33b1dd16baa4ebf29c138e79555235e215d68fbd4f6e9869"
# Only this architecture is supported. Names in submitted JSON never select imports.
FIXED = {
    "r_max": 5.0, "num_bessel": 8, "num_polynomial_cutoff": 5, "max_ell": 3,
    "interaction_cls": "RealAgnosticResidualInteractionBlock",
    "interaction_cls_first": "RealAgnosticInteractionBlock", "num_interactions": 2,
    "num_elements": 3, "hidden_irreps": "32x0e+32x1o", "edge_irreps": None,
    "MLP_irreps": "16x0e", "gate": "silu", "use_reduced_cg": False,
    "use_so3": False, "use_edge_irreps_first": False, "use_agnostic_product": False,
    "use_last_readout_only": False, "use_embedding_readout": False,
    "readout_cls": "NonLinearReadoutBlock", "cueq_config": None,
    "atomic_numbers": [1, 6, 8], "correlation": 2, "radial_type": "bessel",
    "embedding_specs": None, "apply_cutoff": True, "radial_MLP": [64, 64, 64],
    "pair_repulsion": False, "distance_transform": None, "heads": ["Default"],
}
V3_FIXED = {**FIXED, "pair_repulsion": True}
FITTED = {"atomic_energies", "atomic_inter_scale", "atomic_inter_shift", "avg_num_neighbors"}


def _unique(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate JSON key")
    return data


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _vector(value, length):
    return isinstance(value, list) and len(value) == length and all(_number(x) for x in value)


def _read_package(path, in_process_v2_sha256=None):
    path = Path(path)
    if path.stat().st_size > 32768:
        raise ValueError("oversized model descriptor")
    descriptor_bytes = path.read_bytes()
    d = json.loads(descriptor_bytes, object_pairs_hook=_unique)
    if not isinstance(d, dict) or set(d) != {
        "format", "model_class", "dtype", "versions", "source_model_sha256", "weights", "architecture"
    }:
        raise ValueError("unexpected model descriptor fields")
    expected_source = {
        FORMAT: NATIVE_SHA256,
        V2_FORMAT: in_process_v2_sha256 or V2_NATIVE_SHA256,
        V3_FORMAT: in_process_v2_sha256 or V3_NATIVE_SHA256,
    }.get(d["format"])
    if (not isinstance(expected_source, str) or not re.fullmatch("[a-f0-9]{64}", expected_source)
            or d["source_model_sha256"] != expected_source or d["model_class"] != "ScaleShiftMACE"
            or d["dtype"] != "float32" or d["versions"] != VERSIONS):
        raise ValueError("unsupported model descriptor")
    if (d["format"] == V2_FORMAT and in_process_v2_sha256 is None
            and hashlib.sha256(descriptor_bytes).hexdigest() != V2_DESCRIPTOR_SHA256):
        raise ValueError("unexpected frozen v2 descriptor SHA-256")
    if (d["format"] == V3_FORMAT and in_process_v2_sha256 is None
            and hashlib.sha256(descriptor_bytes).hexdigest() != V3_DESCRIPTOR_SHA256):
        raise ValueError("unexpected frozen v3 descriptor SHA-256")
    a = d["architecture"]
    expected_fixed = V3_FIXED if d["format"] == V3_FORMAT else FIXED
    if not isinstance(a, dict) or set(a) != set(expected_fixed) | FITTED:
        raise ValueError("unexpected architecture fields")
    if any(json.dumps(a[k]) != json.dumps(v) for k, v in expected_fixed.items()):
        raise ValueError("unsupported gas-v1 architecture")
    e0 = a["atomic_energies"]
    if not (isinstance(e0, list) and len(e0) == 1 and _vector(e0[0], 3)
            and _vector(a["atomic_inter_scale"], 1) and _vector(a["atomic_inter_shift"], 1)
            and _number(a["avg_num_neighbors"]) and a["avg_num_neighbors"] > 0):
        raise ValueError("invalid fitted architecture parameters")
    w = d["weights"]
    if (not isinstance(w, dict) or set(w) != {"file", "sha256"} or w["file"] != "state_dict.npz"
            or not isinstance(w["sha256"], str) or not re.fullmatch("[a-f0-9]{64}", w["sha256"])):
        raise ValueError("invalid weights descriptor")
    archive = path.with_name(w["file"])
    if archive.stat().st_size > 2_000_000:
        raise ValueError("oversized weights archive")
    raw = archive.read_bytes()
    if hashlib.sha256(raw).hexdigest() != w["sha256"]:
        raise ValueError("weights SHA-256 mismatch")
    return d, raw


def verify_descriptor(path):
    """Validate the JSON schema and its adjacent numeric archive SHA-256 using stdlib."""
    return _read_package(path)[0]


def load_model(path):
    """Read an approved release and restore its numeric tensors on CPU."""
    return _load_model(path)


def _load_model(path, in_process_v2_sha256=None):
    import numpy as np
    import torch
    from mace.modules import ScaleShiftMACE
    from e3nn import o3
    from mace.modules.blocks import (
        NonLinearReadoutBlock, RealAgnosticInteractionBlock, RealAgnosticResidualInteractionBlock,
    )

    descriptor, raw = _read_package(path, in_process_v2_sha256)
    for name, expected in VERSIONS.items():
        if version(name) != expected:
            raise ValueError(f"requires {name}=={expected}, found {version(name)}")
    cfg = descriptor["architecture"].copy()
    cfg.update(
        interaction_cls=RealAgnosticResidualInteractionBlock,
        interaction_cls_first=RealAgnosticInteractionBlock, readout_cls=NonLinearReadoutBlock,
        hidden_irreps=o3.Irreps(cfg["hidden_irreps"]), MLP_irreps=o3.Irreps(cfg["MLP_irreps"]),
        gate=torch.nn.functional.silu, atomic_energies=np.array(cfg["atomic_energies"], dtype=np.float32),
    )
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            model = ScaleShiftMACE(**cfg)
    finally:
        torch.set_default_dtype(previous)
    expected = model.state_dict()
    restored = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        entries = archive.infolist()
        if (len(entries) != len(expected) or {e.filename for e in entries} != {k + ".npy" for k in expected}
                or any(e.compress_type != zipfile.ZIP_STORED for e in entries)
                or sum(e.file_size for e in entries) > 2_000_000):
            raise ValueError("unexpected weights archive entries")
        for name, target in expected.items():
            member = io.BytesIO(archive.read(name + ".npy"))
            if np.lib.format.read_magic(member) != (1, 0):
                raise ValueError(f"unsupported NPY header for {name}")
            shape, _, dtype = np.lib.format.read_array_header_1_0(member)
            if shape != tuple(target.shape) or dtype != target.numpy().dtype:
                raise ValueError(f"invalid tensor shape or dtype for {name}")
            if member.getbuffer().nbytes - member.tell() != target.numel() * target.element_size():
                raise ValueError(f"invalid tensor byte length for {name}")
            member.seek(0)
            array = np.load(member, allow_pickle=False)
            if not np.isfinite(array).all():
                raise ValueError(f"non-finite tensor {name}")
            if name in {"atomic_numbers", "r_max", "num_interactions", "atomic_energies_fn.atomic_energies",
                        "scale_shift.scale", "scale_shift.shift",
                        "interactions.0.avg_num_neighbors", "interactions.1.avg_num_neighbors",
                        "pair_repulsion_fn.a_exp", "pair_repulsion_fn.a_prefactor",
                        "pair_repulsion_fn.c", "pair_repulsion_fn.covalent_radii", "pair_repulsion_fn.p"}:
                if not np.array_equal(array, target.numpy()):
                    raise ValueError(f"tensor contradicts descriptor: {name}")
            restored[name] = torch.from_numpy(array)
    model.load_state_dict(restored, strict=True)
    return model.eval()


def load_calculator(descriptor_path, device="cpu", dtype="float32"):
    """Return an ASE MACE calculator. The input is the JSON descriptor next to state_dict.npz."""
    if dtype not in ("float32", "float64"):
        raise ValueError("dtype must be float32 or float64")
    from mace.calculators import MACECalculator
    return MACECalculator(models=[load_model(descriptor_path)], device=device, default_dtype=dtype)
