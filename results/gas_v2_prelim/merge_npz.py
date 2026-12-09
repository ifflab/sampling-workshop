"""Concatenate per-replica make_stage_e_input.py outputs into one pmf.py/reweight.py input.
Replicas share the umbrella grid, so frames of the same window id are pooled. The metadata that
defines the Hamiltonian and grid must be identical; per-frame arrays are concatenated.
Usage: python merge_npz.py OUT.npz IN1.npz IN2.npz [...]"""
import sys

import numpy as np

out, inputs = sys.argv[1], [dict(np.load(p)) for p in sys.argv[2:]]
SAME = ("centers", "kappas", "temperature", "phase", "level", "selection", "ensemble", "pc_check",
        "mace_model_sha256")
CONCAT = ("rc", "window", "dE", "frame_id", "source_id")
first = inputs[0]
for d in inputs[1:]:
    for k in SAME:
        assert np.array_equal(d[k], first[k]), f"{k} differs between inputs"
    assert set(d) == set(first), "inputs have different keys"
merged = {k: first[k] for k in SAME}
merged.update({k: np.concatenate([d[k] for d in inputs]) for k in CONCAT})
assert len(set(merged["frame_id"].tolist())) == len(merged["frame_id"]), "duplicate frame_id"
merged["n_per_window"] = np.sum([d["n_per_window"] for d in inputs], axis=0)
assert merged["n_per_window"].sum() == len(merged["rc"])
merged["run_id"] = np.array("+".join(str(d["run_id"]) for d in inputs))
merged["snapshot_check"] = np.array("; ".join(str(d["snapshot_check"]) for d in inputs))
left = set(first) - set(merged)
assert not left, f"unhandled keys {left}"
np.savez(out, **merged)
print(f"wrote {out}: {len(merged['rc'])} frames, run_id {merged['run_id']}")
