"""Recover the three recorded #56 ASCII starting geometries from pinned B1 data."""

import hashlib
import json
from pathlib import Path
import sys


def main():
    pinned, destination = map(Path, sys.argv[1:])
    info = json.loads(Path(__file__).with_name("pilot.json").read_text())
    sys.path.insert(0, str(pinned / "scripts"))
    from b2_io import read_extxyz

    src = pinned / "data/b1/gas.extxyz"
    if hashlib.sha256(src.read_bytes()).hexdigest() != info["input_sha256"]["data/b1/gas.extxyz"]:
        raise ValueError("B1 source differs from recorded data")
    by_id = {frame["info"]["frame_id"]: frame for frame in read_extxyz(src)}
    for tag, run in info["windows"].items():
        seed = run["b1_seed"]
        frame = by_id[seed["frame_id"]]
        xyz = frame["pos"].ravel()
        if len(xyz) != 42 or frame["info"]["source_id"] != seed["source_id"]:
            raise ValueError(f"unexpected B1 source geometry for {tag}")
        lines = ["".join(f"{v:12.7f}" for v in xyz[i:i+6]) for i in range(0,42,6)]
        raw = (seed["frame_id"] + "\n    14\n" + "\n".join(lines) + "\n").encode("ascii")
        if hashlib.sha256(raw).hexdigest() != seed["restart_sha256"]:
            raise ValueError(f"seed restart SHA-256 differs for {tag}")
        path = destination / "gas" / tag / "init.rst7"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)


if __name__ == "__main__":
    main()
