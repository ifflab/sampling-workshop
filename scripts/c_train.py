"""Train a vacuum MACE model on prepared stage C splits with a wall-time limit."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path


def git_commit(ref):
    repo = Path(__file__).resolve().parents[1]
    return subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "--verify", "--end-of-options", ref + "^{commit}"],
        text=True,
    ).strip()


def train(args):
    inputs = {part: (args.prepared / f"{part}.extxyz").resolve() for part in ("train", "valid")}
    settings = {
        "name": "stage_c", "model": "MACE", "num_interactions": 2,
        "hidden_irreps": "32x0e + 32x1o", "correlation": 2, "r_max": 5.0,
        "E0s": "average", "energy_key": "REF_energy", "forces_key": "REF_forces",
        "energy_weight": 1.0, "forces_weight": 100.0, "default_dtype": args.dtype,
        "batch_size": args.batch_size, "valid_batch_size": args.batch_size,
        "max_num_epochs": args.epochs, "seed": args.seed, "num_workers": 0,
        "device": args.device, "plot": False,
    }
    metadata = {
        "purpose": "synthetic smoke test" if args.smoke else "stage C fit",
        "code_commit": git_commit("HEAD"),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "data_commit": None if args.smoke else git_commit(args.data_commit),
        "split_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs.values()
        },
        "versions": {name: version(name) for name in ("mace-torch", "torch", "ase")},
        "settings": settings, "time_limit_minutes": args.minutes,
    }
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    record = run_dir / "training.json"

    def save():
        record.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    command = [sys.executable, "-m", "mace.cli.run_train"]
    command.extend(f"--{part}_file={path}" for part, path in inputs.items())
    command.extend(f"--{key}={value}" for key, value in settings.items())
    metadata["status"] = "running"
    save()
    start = time.monotonic()
    try:
        result = subprocess.run(command, cwd=run_dir, timeout=args.minutes * 60)
        metadata["status"] = "completed" if result.returncode == 0 else "failed"
        metadata["exit_code"] = result.returncode
    except subprocess.TimeoutExpired:
        metadata["status"] = "time limit reached"
        metadata["exit_code"] = 124
    except (KeyboardInterrupt, OSError):
        metadata["status"] = "interrupted"
        raise
    finally:
        metadata["wall_seconds"] = round(time.monotonic() - start, 2)
        save()
    return metadata["exit_code"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True, help="c_prepare.py output directory")
    parser.add_argument("--run-dir", type=Path, required=True, help="new directory for this run")
    origin = parser.add_mutually_exclusive_group(required=True)
    origin.add_argument("--data-commit", help="revision containing the original B2 labels")
    origin.add_argument("--smoke", action="store_true", help="mark synthetic inputs in the record")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32",
                        help="MACE training precision (default %(default)s)")
    parser.add_argument("--minutes", type=float, required=True, help="remaining wall-time allowance")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if not 0 < args.minutes < 120 or args.epochs < 1 or args.batch_size < 1:
        parser.error("require 0 < minutes < 120, epochs >= 1 and batch size >= 1")
    return train(args)


if __name__ == "__main__":
    sys.exit(main())
