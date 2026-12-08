"""CPU replay adapter for the pinned native Stage C gas checkpoint."""
import os
from pathlib import Path
import sys


def install():
    import functools
    import hashlib
    import io
    import json
    import unittest.mock
    import torch

    target = Path(os.environ["D_VERIFIED_MODEL"]).resolve()
    raw_outer = torch.load
    raw_jit = torch.jit.load

    @functools.wraps(raw_outer)
    def outer(f, *args, **kwargs):
        if not isinstance(f, (str, os.PathLike)) or Path(f).resolve() != target:
            return raw_outer(f, *args, **kwargs)
        if torch.cuda.is_available():
            raise RuntimeError("Hide CUDA before replaying the gas pilot on CPU")
        location = kwargs.get("map_location", args[0] if args else None)
        if str(location) != "cpu":
            raise ValueError("The native gas checkpoint requires map_location='cpu'")
        checkpoint = target.read_bytes()
        if hashlib.sha256(checkpoint).hexdigest() != "67df93eb8482866f33b1dd16baa4ebf29c138e79555235e215d68fbd4f6e9869":
            raise ValueError("Native gas checkpoint SHA-256 differs from the recorded model")
        count = 0

        @functools.wraps(raw_jit)
        def jit(f, map_location=None, *jit_args, **jit_kwargs):
            nonlocal count
            if map_location is None:
                map_location = "cpu"
                count += 1
            elif str(map_location) != "cpu":
                raise ValueError("Nested TorchScript modules require a CPU load location")
            return raw_jit(f, map_location, *jit_args, **jit_kwargs)

        try:
            with unittest.mock.patch.object(torch.jit, "load", jit):
                result = raw_outer(io.BytesIO(checkpoint), *args, **kwargs)
        finally:
            if torch.jit.load is not raw_jit:
                raise RuntimeError("The original TorchScript loader was not restored")
        with open(os.environ["D_CPU_REMAP_AUDIT"], "a") as fh:
            print(json.dumps({"program": Path(sys.argv[0]).name, "remapped_loads": count,
                              "cuda_available": torch.cuda.is_available()}), file=fh)
        return result

    torch.load = outer


if os.environ.get("D_VERIFIED_MODEL") and Path(sys.argv[0]).name in {"emle-server", "compare.py"}:
    install()
