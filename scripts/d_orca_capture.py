#!/usr/bin/env python3
"""Lossless ORCA-client capture shim for Stage D ML/MM umbrella sampling.

Invoked by Amber ``sander`` (via a short-path ``orca`` wrapper on ``PATH``)
during ``qm_theory='EXTERN'`` + ``emle-server`` runs. On non-captured steps
it updates the integer call counter and ``execv``s directly into the real
``emle`` ``orca`` client for minimal overhead. On selected production steps it
losslessly copies the exact inputs (``orc_job.inp``, referenced ``inpfile.xyz``
if present, and ``ptchrg.xyz`` if present) before forwarding to the real client,
then copies ``orc_job.engrad`` and ``orc_job.pcgrad`` (if present) and writes
``meta.json``.

Environment variables:
  EMLE_REAL_ORCA            Path to the real emle ``orca`` executable (required).
  EMLE_CAPTURE_ACTIVE       "1" to enable capture; otherwise pass through.
  EMLE_CAPTURE_STATE        Path to integer counter file (reset per sander part).
  EMLE_CAPTURE_DIR          Output directory for ``step_<NNNNNN>/`` folders.
  EMLE_CAPTURE_STRIDE       Capture every N MD steps (positive int, default 1).
  EMLE_CAPTURE_SKIP_FIRST   "1" for ``irest=0`` startup eval so call 1 -> step 0;
                            "0" (default) for ``irest=1`` where call 0 -> step 0.
  EMLE_CAPTURE_STEP_OFFSET  Global step offset for multi-part restarts (default 0).
  EMLE_CAPTURE_DT_PS        MD timestep in ps (default 0.001).
  EMLE_CAPTURE_PART         1-based production part index (default 1).

Stdlib only.
"""

import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


_XYZFILE_RE = re.compile(r"^\s*\*\s*xyzfile\s+\S+\s+\S+\s+(\S+)", re.IGNORECASE)
_PC_RE = re.compile(r'^\s*%pointcharges\s+"?([^"\s]+)"?', re.IGNORECASE)

# CODATA 2018 constants matching scripts/b2_io.py (kept inline so CLI shim stays stdlib-only).
_HARTREE_TO_EV = 27.211386245988
_BOHR_TO_ANG = 0.529177210903
_MACE_VAC_CACHE = {}


def _read_yaml_scalar(path: Path, key: str):
    if not path.is_file():
        return None
    prefix = f"{key}:"
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if s.startswith(prefix):
            return s[len(prefix):].strip().strip('"').strip("'")
    return None


def mace_vacuum_backend(atoms):
    """EMLE external_backend callback for vacuum (gas-phase) MACE evaluation.

    Used by ``emle-server`` for gas-phase windows (``len(xyz_mm) == 0``), where
    ``emle-engine``'s built-in ``MACEEMLE`` path hits an upstream missing
    ``.detach()`` on empty ``xyz_mm`` in ``emle/calculator.py``. Returns
    ``(E_vac_Eh, grad_vac_Eh_per_bohr)`` using Stage C's ``MACECalculator``.
    """
    return _vacuum_prediction(atoms, water=False)


def mace_water_vacuum_backend(atoms):
    """Return the vacuum interaction energy and QM gradient for EMLE's water callback.

    EMLE itself adds its static and induced energies and both QM and MM gradients.
    This matches the energy origin of its native MACEEMLE backend.
    """
    return _vacuum_prediction(atoms, water=True)


def _vacuum_prediction(atoms, water):
    model_path = os.environ.get("EMLE_GAS_MACE_MODEL", "").strip()
    device = os.environ.get("EMLE_GAS_DEVICE", "").strip()
    dtype = os.environ.get("EMLE_GAS_DTYPE", "float32").strip() or "float32"

    for cfg_name in ("emle_config_runtime.yaml", "emle_config.yaml"):
        cfg_path = Path(cfg_name)
        if cfg_path.is_file():
            if not model_path:
                model_path = _read_yaml_scalar(cfg_path, "mace_model") or ""
            if not device:
                device = _read_yaml_scalar(cfg_path, "device") or ""
            break
    if not model_path and Path("window_meta.json").is_file():
        meta = json.loads(Path("window_meta.json").read_text(encoding="utf-8"))
        model_path = str(meta.get("mace_model") or "")
    if not model_path:
        raise RuntimeError("mace_vacuum_backend: could not determine mace_model path")
    if water and Path(model_path).suffix.lower() != ".json":
        raise ValueError("numeric water callback requires a verified JSON weights descriptor")
    if not device:
        device = "cpu"

    cache_key = (os.path.abspath(model_path), device, dtype)
    calc = _MACE_VAC_CACHE.get(cache_key)
    if calc is None:
        if Path(model_path).suffix.lower() == ".json":
            # emle-server removes plugin_path from sys.path after importing this module.
            from importlib.util import module_from_spec, spec_from_file_location

            helper_path = Path(__file__).with_name("c_mace_weights.py")
            spec = spec_from_file_location("c_mace_weights", helper_path)
            helper = module_from_spec(spec)
            spec.loader.exec_module(helper)
            calc = helper.load_calculator(model_path, device=device, dtype=dtype)
        else:
            from mace.calculators import MACECalculator

            calc = MACECalculator(model_paths=[model_path], device=device, default_dtype=dtype)
        _MACE_VAC_CACHE[cache_key] = calc

    import numpy as np

    atoms.calc = calc
    if water:
        interaction = []
        def capture_interaction(_module, _inputs, result):
            interaction.append(float(result["interaction_energy"].detach().cpu().item()))
        # The ASE total includes E0. Capture the native water energy directly,
        # including on consecutive evaluations of the same cached geometry.
        with calc.models[0].register_forward_hook(capture_interaction):
            calc.calculate(atoms, properties=["energy", "forces"])
        e_ev, = interaction
    else:
        e_ev = float(atoms.get_potential_energy())
    f_ev_a = np.asarray(atoms.get_forces(), dtype=float)
    e_eh = e_ev / _HARTREE_TO_EV
    grad_eh_bohr = -f_ev_a * (_BOHR_TO_ANG / _HARTREE_TO_EV)
    return e_eh, grad_eh_bohr


def _read_and_increment_counter(state_path: Path) -> int:
    call_index = 0
    if state_path.exists():
        raw = state_path.read_text(encoding="utf-8").strip()
        if raw:
            call_index = int(raw)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(state_path.suffix + ".tmp")
    tmp.write_text(f"{call_index + 1}\n", encoding="utf-8")
    os.replace(tmp, state_path)
    return call_index


def _referenced_input_files(inp_path: Path):
    """Find external xyzfile and pointcharges files referenced by orc_job.inp."""
    xyz_name = None
    pc_name = None
    if inp_path.is_file():
        for line in inp_path.read_text(encoding="utf-8", errors="replace").splitlines():
            m_xyz = _XYZFILE_RE.match(line)
            if m_xyz:
                xyz_name = m_xyz.group(1)
            m_pc = _PC_RE.match(line)
            if m_pc:
                pc_name = m_pc.group(1)
    return xyz_name, pc_name


def _count_mm_sites(pc_path: Path) -> int:
    if not pc_path.is_file():
        return 0
    with pc_path.open("r", encoding="utf-8") as fh:
        first = fh.readline().strip()
    return int(first) if first else 0


def _parse_engrad_energy(engrad_path: Path):
    if not engrad_path.is_file():
        return None
    lines = engrad_path.read_text(encoding="utf-8", errors="replace").splitlines()
    for i, line in enumerate(lines):
        if "current total energy" in line.lower():
            for j in range(i + 1, len(lines)):
                s = lines[j].strip()
                if s and not s.startswith("#"):
                    try:
                        val = float(s)
                        return val if math.isfinite(val) else None
                    except ValueError:
                        return None
    return None


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    real_orca = os.environ.get("EMLE_REAL_ORCA", "").strip()
    if not real_orca:
        sys.stderr.write("ERROR: EMLE_REAL_ORCA is not set\n")
        return 2

    active = os.environ.get("EMLE_CAPTURE_ACTIVE", "0").strip() == "1"
    if not active:
        os.execv(real_orca, [real_orca] + args)

    state_env = os.environ.get("EMLE_CAPTURE_STATE", "").strip()
    capture_dir_env = os.environ.get("EMLE_CAPTURE_DIR", "").strip()
    if not state_env or not capture_dir_env:
        sys.stderr.write(
            "ERROR: EMLE_CAPTURE_STATE and EMLE_CAPTURE_DIR are required when EMLE_CAPTURE_ACTIVE=1\n"
        )
        return 2

    stride = int(os.environ.get("EMLE_CAPTURE_STRIDE", "1"))
    if stride < 1:
        sys.stderr.write(f"ERROR: EMLE_CAPTURE_STRIDE must be >= 1, got {stride}\n")
        return 2
    skip_first = os.environ.get("EMLE_CAPTURE_SKIP_FIRST", "0").strip() == "1"
    step_offset = int(os.environ.get("EMLE_CAPTURE_STEP_OFFSET", "0"))
    dt_ps = float(os.environ.get("EMLE_CAPTURE_DT_PS", "0.001"))
    part = int(os.environ.get("EMLE_CAPTURE_PART", "1"))

    call_index = _read_and_increment_counter(Path(state_env))
    if skip_first and call_index == 0:
        os.execv(real_orca, [real_orca] + args)

    local_step = call_index - 1 if skip_first else call_index
    md_step = step_offset + local_step
    if local_step < 0 or (md_step % stride != 0):
        os.execv(real_orca, [real_orca] + args)

    if not args:
        sys.stderr.write("ERROR: expected ORCA input filename argument\n")
        return 2

    inp_path = Path(args[0])
    workdir = inp_path.parent
    stem = inp_path.stem
    capture_root = Path(capture_dir_env)
    capture_root.mkdir(parents=True, exist_ok=True)
    step_dir = capture_root / f"step_{md_step:06d}"
    tmp_dir = capture_root / f"step_{md_step:06d}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        captured_files = []
        if inp_path.is_file():
            shutil.copy2(inp_path, tmp_dir / inp_path.name)
            captured_files.append(inp_path.name)

        xyz_name, pc_name = _referenced_input_files(inp_path)
        if xyz_name:
            xyz_src = workdir / xyz_name
            if xyz_src.is_file():
                shutil.copy2(xyz_src, tmp_dir / Path(xyz_name).name)
                captured_files.append(Path(xyz_name).name)
        else:
            default_xyz = workdir / "inpfile.xyz"
            if default_xyz.is_file():
                shutil.copy2(default_xyz, tmp_dir / "inpfile.xyz")
                captured_files.append("inpfile.xyz")

        pc_candidate = workdir / (pc_name if pc_name else "ptchrg.xyz")
        n_mm_sites = 0
        if pc_candidate.is_file():
            pc_dst_name = Path(pc_candidate.name).name
            shutil.copy2(pc_candidate, tmp_dir / pc_dst_name)
            captured_files.append(pc_dst_name)
            n_mm_sites = _count_mm_sites(pc_candidate)

        proc = subprocess.run([real_orca] + args)
        if proc.returncode != 0:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return proc.returncode

        engrad_src = workdir / f"{stem}.engrad"
        pcgrad_src = workdir / f"{stem}.pcgrad"
        server_energy_eh = _parse_engrad_energy(engrad_src)
        if not engrad_src.is_file() or server_energy_eh is None or not math.isfinite(server_energy_eh):
            shutil.rmtree(tmp_dir, ignore_errors=True)
            sys.stderr.write(
                f"ERROR: capture aborted for step {md_step}: "
                f"missing or non-finite server_energy_Eh in {engrad_src.name}\n"
            )
            return 1

        shutil.copy2(engrad_src, tmp_dir / engrad_src.name)
        captured_files.append(engrad_src.name)
        if pcgrad_src.is_file():
            shutil.copy2(pcgrad_src, tmp_dir / pcgrad_src.name)
            captured_files.append(pcgrad_src.name)

        meta = {
            "status": "ok",
            "call_index": call_index,
            "local_step": local_step,
            "md_step": md_step,
            "time_ps": round(md_step * dt_ps, 9),
            "part": part,
            "n_mm_sites": n_mm_sites,
            "server_energy_Eh": server_energy_eh,
            "files": captured_files,
        }
        (tmp_dir / "meta.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if step_dir.exists():
            shutil.rmtree(step_dir)
        os.rename(tmp_dir, step_dir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
