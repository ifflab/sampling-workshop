"""Run merged c_mace_eval on CPU, remapping nested e3nn TorchScript modules to CPU."""

import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch


def main():
    evaluator = Path(sys.argv[1]).resolve()
    sys.argv = [str(evaluator), *sys.argv[2:]]
    original = torch.jit.load

    def on_cpu(file, map_location=None, *args, **kwargs):
        return original(file, "cpu" if map_location is None else map_location, *args, **kwargs)

    sys.path.insert(0, str(evaluator.parent))
    with patch.object(torch.jit, "load", on_cpu):
        runpy.run_path(str(evaluator), run_name="__main__")


if __name__ == "__main__":
    main()
