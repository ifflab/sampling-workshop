"""Check the portable w21 diagnostic report, geometry trace and B2 input selectors."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from b2_io import Z_OF, read_extxyz
from make_stage_e_input import snapshot_digest


def first_step(rows, condition):
    return next(int(row["step"]) for row in rows if condition(row))


def main():
    report = json.loads((HERE / "report.json").read_bytes())
    path = HERE / "onset_frames.extxyz"
    assert hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == report["extxyz_sha256"]
    assert hashlib.sha256((HERE / "trace.csv").read_bytes().replace(b"\r\n", b"\n")).hexdigest() == report["trace_sha256"]
    with (HERE / "trace.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["step"]) for row in rows] == list(range(0, 1001, 5))
    for limit, crossing in report["paired_first_saved_crossings_steps"].items():
        def beyond(row):
            return min(float(row["d_O3_C4_A"]), float(row["d_C1_C6_A"])) > float(limit)
        assert first_step(rows, beyond) == crossing
    split = first_step(rows, lambda row: int(row["n_neighbor_components_5A"]) > 1)
    assert split == report["first_graph_split_step"]
    assert first_step(rows, lambda row: float(row["nearest_intergroup_heavy_A"]) > 5) == report["first_heavy_intergroup_above_5A_step"]
    frames = read_extxyz(path)
    assert len(frames) == len(report["selected_frames"]) == 7
    intake = []
    for frame, record in zip(frames, report["selected_frames"]):
        xyz, info = frame["pos"], frame["info"]
        assert info["frame_id"] == record["frame_id"]
        assert info["parent_frame_id"] == report["parent_frame_id"]
        assert info["parent_source_id"] == report["parent_source_id"]
        assert info["source_id"] == report["source_id"]
        assert (info["window_id"], info["source_window_id"]) == (-1, 21)
        assert record["snapshot_sha256"] == info["snapshot_sha256"] == snapshot_digest([Z_OF[s] for s in frame["symbols"]], xyz)
        trace = rows[int(info["step"]) // 5]
        for i, j, key in ((2, 3, "d_O3_C4_A"), (0, 5, "d_C1_C6_A")):
            distance = float(np.linalg.norm(xyz[i] - xyz[j]))
            assert abs(distance - float(trace[key])) < 1e-8
            assert abs(distance - record[key]) < 1e-8
        assert info["native_model_energy_eV"] == record["native_model_energy_eV"]
        forces = frame["arrays"]["native_model_forces_eV_per_A"]
        assert forces.shape == (14, 3) and np.isfinite(forces).all()
        assert float(abs(forces).max()) == record["force_max_abs_component_eV_per_A"]
        assert info["selected"] == record["selected"]
        if info["selected"]:
            intake.append(int(info["step"]))
            assert record["n_neighbor_components_5A"] == 1 and 2.194 < record["min_reactive_distance_A"] <= 3.5
    assert intake == [115, 120, 140]
    print(f"Verified {len(rows)} saved geometries, {len(frames)} frame digests, and B2 intake steps {intake}.")


if __name__ == "__main__":
    main()
