"""Run MACE training and compare the numeric export to the selected, still-live model on CPU."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from c_export_mace_weights import VALID_SHA256, compare, digest, export, write_json
from c_mace_weights import V2_FORMAT, _load_model


def train_and_export(mace_args, *, native_path, output_dir, validation):
    from mace.cli import run_train
    from mace.modules import ScaleShiftMACE

    native_path, output_dir, validation = map(Path, (native_path, output_dir, validation))
    native_path = native_path.resolve()
    if digest(validation) != VALID_SHA256:
        raise ValueError("CPU parity requires the original 350-frame gas validation file")
    if native_path.exists():
        raise FileExistsError(f"Expected a fresh model output: {native_path}")
    output_dir.mkdir(parents=True, exist_ok=False)
    progress = output_dir / "in_memory_export.json"
    state = {"status": "training", "reference": "in-memory validation-selected MACE model",
             "validation_sha256": VALID_SHA256}
    write_json(progress, state)
    selected = []
    original_save = torch.save

    def capture(obj, f, *args, **kwargs):
        result = original_save(obj, f, *args, **kwargs)
        if isinstance(f, (str, Path)) and Path(f).resolve() == native_path:
            if selected or type(obj) is not ScaleShiftMACE:
                raise ValueError("Unexpected repeat or model type at selected MACE export")
            selected.append(obj)
        return result

    try:
        with patch.object(torch, "save", capture), patch.object(sys, "argv", ["mace_run_train", *mace_args]):
            run_train.main()
        if len(selected) != 1:
            raise RuntimeError("MACE did not save its selected model to --native-path")
        source_sha = digest(native_path)
        reference = selected.pop().cpu().eval()
        descriptor = export(reference, output_dir, model_format=V2_FORMAT, source_sha256=source_sha)
        state.update(status="CPU parity pending", native_sha256=source_sha,
                     descriptor_sha256=digest(descriptor), state_dict_sha256=digest(output_dir / "state_dict.npz"))
        write_json(progress, state)
        rebuilt = _load_model(descriptor, in_process_v2_sha256=source_sha)
        compare(reference, rebuilt, descriptor, validation)
        state["status"] = "CPU parity passed"
    except BaseException as exc:
        state.update(status="incomplete", reason=type(exc).__name__ + ": " + str(exc))
        raise
    finally:
        write_json(progress, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("mace_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.mace_args or args.mace_args[0] != "--":
        parser.error("supply MACE's arguments after --")
    train_and_export(args.mace_args[1:], native_path=args.native_path, output_dir=args.output_dir,
                     validation=args.validation)


if __name__ == "__main__":
    main()
