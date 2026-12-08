"""Reproduce the two fixed #67 diagnostic equilibration inputs, without launching MD."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

RELEASE = "d96898b69151d65a2db3edf0263ed3f61fc90637"
STARTS = {
    1: (
        "b1-gas-w21-00006",
        70990,
        "1a4d83e65b192896144fa2358e0a11c447d7814b63201c52d475da4f8650e475",
    ),
    2: (
        "b1-gas-w21-00972",
        71008,
        "4eca16b2cf55d8fb626714b93b799d19737050288ccca6a6ad27c0e2e7836b82",
    ),
}


def replace_once(s, old, new):
    if s.count(old) != 1:
        raise ValueError("Unexpected input from the pinned Stage D preparer")
    return s.replace(old, new)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo", required=True, type=Path, help="clean checkout of the v2 release revision"
    )
    parser.add_argument("--replica", required=True, type=int, choices=STARTS)
    parser.add_argument("--out", required=True, type=Path, help="new directory for this run")
    args = parser.parse_args()
    repo, run = args.repo.resolve(), args.out.resolve()
    current = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if current != RELEASE or run.exists():
        raise ValueError("Use the pinned release checkout and a new output directory")
    sys.path.insert(0, str(repo / "scripts"))
    from b2_io import read_extxyz

    fid, base_ig, expected = STARTS[args.replica]
    frames = [f for f in read_extxyz(repo / "data/b1/gas.extxyz") if f["info"]["frame_id"] == fid]
    if len(frames) != 1:
        raise ValueError(f"Expected a single B1 record for {fid}")
    pos = frames[0]["pos"]
    restart = (
        fid
        + "\n    14\n"
        + "".join("".join(f"{v:12.7f}" for v in row) + "\n" for row in pos.reshape(-1, 6))
    )
    if hashlib.sha256(restart.encode("ascii")).hexdigest() != expected:
        raise ValueError("Starting-geometry identity mismatch")
    seed_dir = run.parent / (run.name + "-seeds")
    seed = seed_dir / "gas/w21/init.rst7"
    seed.parent.mkdir(parents=True, exist_ok=False)
    seed.write_bytes(restart.encode("ascii"))
    model = repo / "models/stage-c-gas-v2/weights.json"
    rid = f"d_gas_v2_w21_gate_r0{args.replica}"
    cmd = [
        sys.executable,
        "-B",
        repo / "scripts/d_prepare.py",
        "--phase",
        "gas",
        "--windows",
        "21",
        "--run-id",
        rid,
        "--outdir",
        run,
        "--mace-model",
        model,
        "--mace-commit",
        RELEASE,
        "--init-dir",
        seed_dir,
        "--device",
        "cpu",
        "--dtype",
        "float32",
        "--min-steps",
        "50",
        "--eq-steps",
        "1000",
        "--prod-steps",
        "1000",
        "--dt",
        "0.001",
        "--seed",
        str(base_ig),
        "--dumpave-stride",
        "5",
        "--capture-stride",
        "5",
        "--ntwx",
        "5",
        "--ntpr",
        "5",
        "--ntwr",
        "200",
        "--no-sum-wall",
    ]
    subprocess.run(cmd, check=True, cwd=repo)
    eq = run / "gas/w21/eq.in"
    eq.write_text(replace_once(eq.read_text(), "ntwx=0,", "ntwx=5,"))
    native = (run / "run_window.sh").read_text()
    eq_cmd = '  "$SANDER_BIN" -O -i eq.in -o eq.out -p "$PRMTOP" -c "$EQ_INPCRD" -r eq.rst7'
    capture = """  export EMLE_CAPTURE_ACTIVE=1
  export EMLE_CAPTURE_STATE="$WDIR/eq_capture_count.txt"
  export EMLE_CAPTURE_DIR="$WDIR/capture_eq"
  export EMLE_CAPTURE_STRIDE=5 EMLE_CAPTURE_SKIP_FIRST=1 EMLE_CAPTURE_STEP_OFFSET=0
  export EMLE_CAPTURE_DT_PS=0.001 EMLE_CAPTURE_PART=1
  echo 0 > "$EMLE_CAPTURE_STATE"
"""
    native = replace_once(native, eq_cmd, capture + eq_cmd + " -x eq.nc")
    marker = "# Determine starting production part number"
    eq_only = replace_once(native, marker, 'test "$EQ_COMPLETED" -eq 1\nexit 0\n\n' + marker)
    (run / "run_eq_only.sh").write_text(eq_only)


if __name__ == "__main__":
    main()
