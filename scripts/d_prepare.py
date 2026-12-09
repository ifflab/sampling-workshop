#!/usr/bin/env python3
"""Stage D: prepare ML/MM umbrella sampling inputs and restartable runner scripts.

Reads Stage A's ``system/rc.json`` (validated with the same strict unit,
temperature, and ``k_amber == 0.5 * k_harmonic`` checks as Stage E), copies it
into ``<outdir>/rc.json``, generates per-window Amber ``sander`` + ``emle-server``
inputs under ``<outdir>/<phase>/w<WW>/``, and writes a restartable
``run_window.sh`` harness plus ``<outdir>/run_manifest.json``.

Requires numpy and Python stdlib (plus scipy when reading NetCDF Amber ``.rst7``
restarts; optionally inspects installed emle/torch versions if available in the
active Python environment).
"""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import stat
import sys
from importlib import metadata
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_stage_e_input  # noqa: E402


DEFAULT_RC_JSON = Path("system/rc.json")
DEFAULT_GAS_PRMTOP = Path("system/gas.prmtop")
DEFAULT_GAS_RST7 = Path("system/gas.rst7")
DEFAULT_WATER_PRMTOP = Path("system/water.prmtop")
DEFAULT_WATER_RST7 = Path("system/water.rst7")
DEFAULT_MIN_SOLUTE_SPAN_A = 6.5  # Conservative span across folded/extended AVE conformers
DEFAULT_SUM_WALL_MARGIN_A = 5.6  # B1 gas max (s - |RC0|) = 4.238 A (b1-gas-w23-00680); +1.36 A slack
DEFAULT_SUM_WALL_K_AMBER = 50.0  # Amber rk3 (kcal/mol/A^2): U_wall = k*(s - r3)^2 for r3 < s < r4
DEFAULT_SUM_WALL_WIDTH_A = 1.0   # Linear transition width: r4 = r3 + width
NETCDF_MAGIC = (b"CDF\x01", b"CDF\x02")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_rc_extension(raw_umbrella: dict, base_centers: np.ndarray, k_amber: float, k_harmonic: float):
    """Validate optional ``umbrella.extension`` block (Proposal #76).

    Matches ``scripts/b1/b1common.py:_load_extension`` plus dense per-phase
    contiguity required for ``centers[w]`` global-ID indexing.
    """
    ext = raw_umbrella.get("extension")
    if ext is None:
        return None
    if not isinstance(ext, dict):
        raise make_stage_e_input.InputError(
            f"rc.json: umbrella.extension must be an object, got {type(ext).__name__}"
        )
    required = ("window_ids", "centers", "phases", "k_amber", "k_harmonic")
    missing = [k for k in required if k not in ext]
    if missing:
        raise make_stage_e_input.InputError(
            f"rc.json: umbrella.extension missing required key(s): {missing}"
        )

    raw_ids = ext["window_ids"]
    raw_centers = ext["centers"]
    raw_phases = ext["phases"]
    raw_ka = ext["k_amber"]
    raw_kh = ext["k_harmonic"]

    if (
        not isinstance(raw_ids, list)
        or not raw_ids
        or not all(isinstance(x, int) and not isinstance(x, bool) for x in raw_ids)
    ):
        raise make_stage_e_input.InputError(
            f"rc.json: umbrella.extension.window_ids must be a non-empty list of ints, got {raw_ids!r}"
        )
    if (
        not isinstance(raw_centers, list)
        or not raw_centers
        or not all(
            isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))
            for x in raw_centers
        )
    ):
        raise make_stage_e_input.InputError(
            "rc.json: umbrella.extension.centers must be a non-empty list of finite numbers"
        )
    ids = [int(x) for x in raw_ids]
    ext_centers = [float(x) for x in raw_centers]
    if len(ids) != len(ext_centers):
        raise make_stage_e_input.InputError(
            f"rc.json: umbrella.extension window_ids ({len(ids)}) and centers ({len(ext_centers)}) "
            "must have equal length"
        )

    nb = len(base_centers)
    expected_ids = list(range(nb, nb + len(ids)))
    if ids != expected_ids:
        overlap = sorted(set(ids) & set(range(nb)))
        if overlap:
            raise make_stage_e_input.InputError(
                f"rc.json: umbrella.extension.window_ids {overlap} overlap base-grid ids 0..{nb - 1}"
            )
        raise make_stage_e_input.InputError(
            f"rc.json: umbrella.extension.window_ids must be unique and contiguous starting at {nb}, "
            f"got {ids}"
        )

    if (
        not isinstance(raw_ka, (int, float))
        or isinstance(raw_ka, bool)
        or not isinstance(raw_kh, (int, float))
        or isinstance(raw_kh, bool)
    ):
        raise make_stage_e_input.InputError(
            f"rc.json: umbrella.extension k_amber/k_harmonic must be numbers, got ({raw_ka!r}, {raw_kh!r})"
        )
    ext_ka = float(raw_ka)
    ext_kh = float(raw_kh)
    if not (math.isfinite(ext_ka) and ext_ka > 0.0 and math.isfinite(ext_kh) and ext_kh > 0.0):
        raise make_stage_e_input.InputError(
            f"rc.json: umbrella.extension k_amber/k_harmonic must be finite and positive, got ({ext_ka}, {ext_kh})"
        )
    if abs(ext_kh - 2.0 * ext_ka) > 1e-9 * max(1.0, ext_kh):
        raise make_stage_e_input.InputError(
            f"rc.json: umbrella.extension k_harmonic ({ext_kh}) != 2 * k_amber ({ext_ka})"
        )
    if (
        abs(ext_ka - k_amber) > 1e-9 * max(1.0, k_amber)
        or abs(ext_kh - k_harmonic) > 1e-9 * max(1.0, k_harmonic)
    ):
        raise make_stage_e_input.InputError(
            f"rc.json: umbrella.extension force constants (k_amber={ext_ka}, k_harmonic={ext_kh}) "
            f"differ from base grid (k_amber={k_amber}, k_harmonic={k_harmonic})"
        )

    all_rounded = [round(float(c), 9) for c in list(base_centers) + ext_centers]
    if len(set(all_rounded)) != len(all_rounded):
        raise make_stage_e_input.InputError(
            "rc.json: umbrella.extension repeats a base or extension center"
        )

    if not isinstance(raw_phases, dict):
        raise make_stage_e_input.InputError(
            f"rc.json: umbrella.extension.phases must be an object, got {type(raw_phases).__name__}"
        )
    id_set = set(ids)
    phases = {}
    for ph, pids in raw_phases.items():
        if not isinstance(ph, str) or not ph.strip():
            raise make_stage_e_input.InputError(
                f"rc.json: umbrella.extension.phases key must be a non-empty string, got {ph!r}"
            )
        if not isinstance(pids, list) or not all(
            isinstance(x, int) and not isinstance(x, bool) for x in pids
        ):
            raise make_stage_e_input.InputError(
                f"rc.json: umbrella.extension.phases.{ph} must be a list of ints, got {pids!r}"
            )
        pids_int = [int(x) for x in pids]
        if len(set(pids_int)) != len(pids_int):
            raise make_stage_e_input.InputError(
                f"rc.json: umbrella.extension.phases.{ph} contains duplicate window IDs: {pids_int}"
            )
        unknown = sorted(set(pids_int) - id_set)
        if unknown:
            raise make_stage_e_input.InputError(
                f"rc.json: umbrella.extension.phases.{ph} contains ID(s) not in window_ids: {unknown}"
            )
        if pids_int and sorted(pids_int) != list(range(nb, nb + len(pids_int))):
            raise make_stage_e_input.InputError(
                f"rc.json: umbrella.extension.phases.{ph} must be contiguous starting at {nb} "
                f"for dense window indexing, got {pids_int}"
            )
        phases[str(ph)] = sorted(pids_int)

    return {
        "window_ids": ids,
        "centers": ext_centers,
        "phases": phases,
        "k_amber": ext_ka,
        "k_harmonic": ext_kh,
    }


def phase_centers_array(rc_info: dict, phase: str, extended: bool = True) -> np.ndarray:
    """Return global-ID-indexed centers array for ``phase`` (base or extended)."""
    base = np.asarray(rc_info["base_centers"], dtype=float)
    if not extended:
        return base.copy()
    by_phase = rc_info.get("centers_by_phase", {})
    if phase in by_phase:
        return np.asarray(by_phase[phase], dtype=float).copy()
    return base.copy()


def load_and_validate_rc_json(path: Path):
    """Validate rc.json using Stage E's checks plus Amber DISANG and umbrella.extension fields."""
    centers, k_harmonic, temperature_k = make_stage_e_input.read_rc_json(str(path))
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    disang = raw.get("amber_disang")
    if not isinstance(disang, dict):
        raise make_stage_e_input.InputError("rc.json: missing amber_disang section")
    iat = disang.get("iat")
    rstwt = disang.get("rstwt")
    if (
        not isinstance(iat, list)
        or len(iat) != 4
        or not all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in iat)
    ):
        raise make_stage_e_input.InputError(f"rc.json: amber_disang.iat must be 4 positive ints, got {iat!r}")
    if (
        not isinstance(rstwt, list)
        or len(rstwt) != 2
        or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)) for x in rstwt)
    ):
        raise make_stage_e_input.InputError(f"rc.json: amber_disang.rstwt must be 2 finite floats, got {rstwt!r}")
    fc = raw["umbrella"]["force_constant"]
    k_amber = float(fc["k_amber"]) if fc.get("k_amber") is not None else 0.5 * k_harmonic
    residue_name = str(raw.get("residue_name", "AVE")).strip() or "AVE"
    n_solute_atoms = int(raw.get("n_solute_atoms", 14))

    reactive_bond_iat = [int(x) for x in iat]
    atoms_map = raw.get("atom_order_1based")
    if not isinstance(atoms_map, dict):
        atoms_map = raw.get("atoms")
    if isinstance(atoms_map, dict) and all(k in atoms_map for k in ("O3", "C4", "C1", "C6")):
        bond_vals = [atoms_map[k] for k in ("O3", "C4", "C1", "C6")]
        if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in bond_vals):
            raise make_stage_e_input.InputError(
                f"rc.json: atom_order_1based O3/C4/C1/C6 must be positive 1-based ints, got {bond_vals!r}"
            )
        reactive_bond_iat = [int(v) for v in bond_vals]
        if reactive_bond_iat != [int(x) for x in iat]:
            raise make_stage_e_input.InputError(
                f"rc.json: reactive bond indices (O3,C4,C1,C6)={reactive_bond_iat} disagree with "
                f"amber_disang.iat={[int(x) for x in iat]}"
            )

    extension = _validate_rc_extension(raw["umbrella"], centers, float(k_amber), float(k_harmonic))
    centers_by_phase = {}
    extension_ids_by_phase = {}
    all_phase_names = ["gas", "water"]
    if extension is not None:
        ext_cmap = dict(zip(extension["window_ids"], extension["centers"]))
        for ph in extension["phases"]:
            if ph not in all_phase_names:
                all_phase_names.append(ph)
        for ph in all_phase_names:
            pids = list(extension["phases"].get(ph, []))
            extension_ids_by_phase[ph] = pids
            centers_by_phase[ph] = np.asarray(
                list(centers) + [ext_cmap[w] for w in pids], dtype=float
            )
    else:
        for ph in all_phase_names:
            extension_ids_by_phase[ph] = []
            centers_by_phase[ph] = np.asarray(centers, dtype=float)

    return {
        "raw": raw,
        "centers": centers,
        "base_centers": centers,
        "extension": extension,
        "centers_by_phase": centers_by_phase,
        "extension_ids_by_phase": extension_ids_by_phase,
        "k_harmonic": float(k_harmonic),
        "k_amber": float(k_amber),
        "temperature_K": float(temperature_k),
        "iat": [int(x) for x in iat],
        "reactive_bond_iat": reactive_bond_iat,
        "rstwt": [float(x) for x in rstwt],
        "residue_name": residue_name,
        "n_solute_atoms": n_solute_atoms,
    }


def triclinic_min_height(box_lengths_angles) -> float:
    """Minimum perpendicular distance between opposing faces of a triclinic cell (Angstrom).

    For a truncated octahedron (a=b=c, alpha=beta=gamma=109.471219 deg), this equals
    a * sqrt(2/3), matching sander's ``2 * radius of largest sphere inside unit cell``.
    """
    a, b, c, alpha_deg, beta_deg, gamma_deg = [float(x) for x in box_lengths_angles]
    alpha = math.radians(alpha_deg)
    beta = math.radians(beta_deg)
    gamma = math.radians(gamma_deg)
    ca, cb, cg = math.cos(alpha), math.cos(beta), math.cos(gamma)
    sg = math.sin(gamma)
    if sg <= 0:
        raise ValueError(f"Invalid triclinic gamma angle: {gamma_deg}")
    v_a = np.array([a, 0.0, 0.0])
    v_b = np.array([b * cg, b * sg, 0.0])
    cx = c * cb
    cy = c * (ca - cb * cg) / sg
    cz_sq = c * c - cx * cx - cy * cy
    if cz_sq <= 0:
        raise ValueError(f"Non-physical triclinic box parameters: {box_lengths_angles}")
    v_c = np.array([cx, cy, math.sqrt(cz_sq)])
    vol = abs(float(np.dot(v_a, np.cross(v_b, v_c))))
    heights = [
        vol / float(np.linalg.norm(np.cross(v_b, v_c))),
        vol / float(np.linalg.norm(np.cross(v_c, v_a))),
        vol / float(np.linalg.norm(np.cross(v_a, v_b))),
    ]
    return min(heights)


def is_netcdf_rst7(rst7_path: Path) -> bool:
    """Return True if rst7_path starts with Amber NetCDF classic/64-bit magic bytes."""
    if not rst7_path or not rst7_path.is_file():
        return False
    with rst7_path.open("rb") as fh:
        return fh.read(4) in NETCDF_MAGIC


def _parse_ascii_rst7_floats(line: str):
    """Parse floats from an Amber ASCII .rst7 line (fixed 12-char columns or whitespace-separated)."""
    vals = []
    for i in range(0, len(line), 12):
        tok = line[i : i + 12].strip()
        if tok:
            for sub in tok.split():
                vals.append(float(sub))
    return vals


def rst7_has_velocities(rst7_path: Path) -> bool:
    """Detect whether an Amber .rst7 restart (NetCDF or ASCII) contains velocities."""
    if not rst7_path or not rst7_path.is_file():
        return False
    if is_netcdf_rst7(rst7_path):
        from scipy.io import netcdf_file

        with netcdf_file(str(rst7_path), "r", mmap=False) as nc:
            return "velocities" in nc.variables
    lines = rst7_path.read_text(encoding="utf-8", errors="replace").splitlines()
    while len(lines) > 2 and not lines[-1].strip():
        lines.pop()
    if len(lines) < 3:
        return False
    natoms = int(lines[1].split()[0])
    coord_lines = (natoms + 1) // 2
    return len(lines) >= 2 + 2 * coord_lines


def inspect_rst7_box_and_solute(rst7_path: Path, n_solute_atoms: int):
    """Read solute coordinate span and optional periodic box from a NetCDF or ASCII Amber .rst7."""
    if not rst7_path or not rst7_path.is_file():
        return None, None
    if is_netcdf_rst7(rst7_path):
        from scipy.io import netcdf_file

        with netcdf_file(str(rst7_path), "r", mmap=False) as nc:
            if "coordinates" not in nc.variables:
                return None, None
            coords = np.asarray(nc.variables["coordinates"][:], dtype=float)
            if coords.ndim != 2 or coords.shape[0] == 0 or coords.shape[1] != 3:
                return None, None
            solute = coords[: min(n_solute_atoms, coords.shape[0])]
            span = float(np.max(solute.max(axis=0) - solute.min(axis=0)))
            box = None
            if "cell_lengths" in nc.variables and "cell_angles" in nc.variables:
                lengths = [float(x) for x in nc.variables["cell_lengths"][:]]
                angles = [float(x) for x in nc.variables["cell_angles"][:]]
                if (
                    len(lengths) == 3
                    and len(angles) == 3
                    and all(math.isfinite(x) and x > 0 for x in lengths)
                    and all(math.isfinite(x) and 0.0 < x < 180.0 for x in angles)
                ):
                    box = lengths + angles
            return span, box

    lines = rst7_path.read_text(encoding="utf-8", errors="replace").splitlines()
    while len(lines) > 2 and not lines[-1].strip():
        lines.pop()
    if len(lines) < 3:
        return None, None
    natoms = int(lines[1].split()[0])
    coord_lines = (natoms + 1) // 2
    vals = []
    for line in lines[2 : 2 + coord_lines]:
        vals.extend(_parse_ascii_rst7_floats(line))
    if len(vals) < 3 * natoms:
        return None, None
    coords = np.asarray(vals[: 3 * natoms], float).reshape(natoms, 3)
    solute = coords[: min(n_solute_atoms, natoms)]
    span = float(np.max(solute.max(axis=0) - solute.min(axis=0)))
    # Box line is present iff there is 1 extra line after coords or after coords + velocities
    tail_idx = 2 + coord_lines
    box = None
    extra = len(lines) - tail_idx
    if extra in (1, coord_lines + 1):
        box_vals = _parse_ascii_rst7_floats(lines[-1])
        if (
            len(box_vals) == 6
            and all(math.isfinite(x) and x > 0 for x in box_vals[:3])
            and all(math.isfinite(x) and 0.0 < x < 180.0 for x in box_vals[3:])
        ):
            box = box_vals
    return span, box


def check_water_box_qmcut(rc_info: dict, water_rst7: Path, qmcut: float, min_span_a: float = DEFAULT_MIN_SOLUTE_SPAN_A):
    """Pre-flight check against sander's QM_CHECK_PERIODIC constraint."""
    rst_span, rst_box = inspect_rst7_box_and_solute(water_rst7, rc_info["n_solute_atoms"])
    box = rst_box
    box_source = water_rst7.name if rst_box is not None else None
    if box is None:
        sb = rc_info["raw"].get("solvated_box", {})
        if isinstance(sb, dict) and sb.get("equilibrated_box_angstrom_deg"):
            box = [float(x) for x in sb["equilibrated_box_angstrom_deg"]]
            box_source = "rc.json:solvated_box.equilibrated_box_angstrom_deg"
    if box is None:
        return {"checked": False, "passed": True, "reason": "no periodic box metadata available"}

    min_height = triclinic_min_height(box)
    inscribed_radius = 0.5 * min_height
    solute_span = max(float(min_span_a), float(rst_span) if rst_span is not None else 0.0)
    required_height = solute_span + 2.0 * float(qmcut)
    passed = required_height < min_height
    max_safe_qmcut = max(0.0, 0.5 * (min_height - solute_span))
    return {
        "checked": True,
        "passed": passed,
        "box_source": box_source,
        "box_angstrom_deg": [round(x, 6) for x in box],
        "min_box_height_A": round(min_height, 4),
        "inscribed_sphere_radius_A": round(inscribed_radius, 4),
        "observed_solute_span_A": round(rst_span, 4) if rst_span is not None else None,
        "conservative_solute_span_A": round(solute_span, 4),
        "qmcut_A": float(qmcut),
        "required_height_A": round(required_height, 4),
        "max_safe_qmcut_A": round(max_safe_qmcut, 4),
    }


def parse_window_selection(
    spec: str,
    n_windows: int,
    *,
    base_n_windows=None,
    extension_ids=None,
    phase=None,
    all_extension_ids=None,
):
    """Parse --windows like 'all', 'base', 'extension', '4', '0,46', or '46-65' into sorted unique 0-based indices."""
    base_n = n_windows if base_n_windows is None else int(base_n_windows)
    ext_ids = [] if extension_ids is None else sorted(int(w) for w in extension_ids)
    spec_norm = (spec or "all").strip().lower()
    if spec_norm == "all":
        return list(range(n_windows))
    if spec_norm == "base":
        return list(range(base_n))
    if spec_norm == "extension":
        if not ext_ids:
            ph_label = f" for phase {phase!r}" if phase else ""
            raise ValueError(
                f"--windows extension requested{ph_label}, but rc.json has no umbrella.extension windows{ph_label}"
            )
        return list(ext_ids)

    chosen = set()
    for part in spec.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi:
                raise ValueError(f"Invalid window range: {tok}")
            for w in range(lo, hi + 1):
                chosen.add(w)
        else:
            chosen.add(int(tok))
    indices = sorted(chosen)
    if not indices:
        raise ValueError(f"Empty --windows selection: {spec!r}")
    invalid = [w for w in indices if w < 0 or w >= n_windows]
    if invalid:
        ph_msg = f" for phase {phase!r}" if phase else ""
        extra = ""
        if all_extension_ids is not None:
            other_ext = [w for w in invalid if w in set(all_extension_ids)]
            if other_ext:
                extra = (
                    f" (window ID(s) {other_ext} exist in umbrella.extension but are not "
                    f"valid{ph_msg})"
                )
        raise ValueError(
            f"Window index(es) {invalid} out of range 0..{n_windows - 1}{ph_msg}{extra}"
        )
    return indices


def resolve_phase_window_plan(spec: str, rc_info: dict, phase: str):
    """Resolve ``(win_indices, grid_centers, grid_mode)`` for one phase."""
    base_centers = np.asarray(rc_info["base_centers"], dtype=float)
    base_n = len(base_centers)
    ext = rc_info.get("extension")
    ext_ids = list(rc_info.get("extension_ids_by_phase", {}).get(phase, []))
    full_centers = phase_centers_array(rc_info, phase, extended=True)
    all_ext_ids = ext["window_ids"] if ext is not None else None

    win_indices = parse_window_selection(
        spec,
        len(full_centers),
        base_n_windows=base_n,
        extension_ids=ext_ids,
        phase=phase,
        all_extension_ids=all_ext_ids,
    )
    spec_norm = (spec or "all").strip().lower()
    if spec_norm == "base":
        grid_mode = "base"
        grid_centers = base_centers
    elif spec_norm == "extension":
        grid_mode = "extended"
        grid_centers = full_centers
    elif spec_norm == "all":
        grid_mode = "extended" if ext_ids else "base"
        grid_centers = full_centers if ext_ids else base_centers
    else:
        if any(w >= base_n for w in win_indices):
            grid_mode = "extended"
            grid_centers = full_centers
        else:
            grid_mode = "base"
            grid_centers = base_centers
    return win_indices, grid_centers, grid_mode


def compute_sum_wall_bounds(rc0: float, margin: float, width: float):
    """Compute flat-bottom upper wall bounds (r3, r4) on s = d(O3-C4) + d(C1-C6)."""
    r3 = abs(float(rc0)) + float(margin)
    r4 = r3 + float(width)
    return r3, r4


def format_disang(
    iat,
    rstwt,
    rc0: float,
    k_amber: float,
    wall_margin: float = 10.0,
    *,
    sum_wall_enabled: bool = False,
    sum_wall_iat=None,
    sum_wall_r3=None,
    sum_wall_r4=None,
    sum_wall_k: float = DEFAULT_SUM_WALL_K_AMBER,
) -> str:
    r1 = rc0 - wall_margin
    r4 = rc0 + wall_margin
    iat_str = ",".join(str(int(x)) for x in iat)
    wt_str = ",".join(f"{float(x):.6g}" for x in rstwt)
    text = (
        "&rst\n"
        f"  iat={iat_str},\n"
        f"  rstwt={wt_str},\n"
        f"  r1={r1:.4f}, r2={rc0:.4f}, r3={rc0:.4f}, r4={r4:.4f},\n"
        f"  rk2={k_amber:.4f}, rk3={k_amber:.4f},\n"
        "/\n"
    )
    if sum_wall_enabled:
        if sum_wall_r3 is None or sum_wall_r4 is None:
            raise ValueError("sum_wall_r3 and sum_wall_r4 are required when sum_wall_enabled=True")
        wall_iat = iat if sum_wall_iat is None else sum_wall_iat
        wall_iat_str = ",".join(str(int(x)) for x in wall_iat)
        text += (
            " &rst\n"
            f"  iat={wall_iat_str},\n"
            "  rstwt=1.0,1.0,\n"
            f"  r1=0.0, r2=0.0, r3={float(sum_wall_r3):.6f}, r4={float(sum_wall_r4):.6f},\n"
            f"  rk2=0.0, rk3={float(sum_wall_k):.6f},\n"
            " &end\n"
        )
    return text


def _qmmm_block(phase: str, residue_name: str, qmcut: float) -> str:
    if phase == "gas":
        return (
            " &qmmm\n"
            f"  qmmask=':{residue_name}',\n"
            "  qmcharge=0,\n"
            "  qm_theory='EXTERN',\n"
            "  qm_ewald=0,\n"
            "  qmcut=999.0,\n"
            " /\n"
            " &orc\n"
            "  use_template=1,\n"
            " /\n"
        )
    return (
        " &qmmm\n"
        f"  qmmask=':{residue_name}',\n"
        "  qmcharge=0,\n"
        "  qm_theory='EXTERN',\n"
        "  qm_ewald=0,\n"
        f"  qmcut={qmcut:.2f},\n"
        "  qmmm_int=1,\n"
        "  adjust_q=0,\n"
        "  qmshake=0,\n"
        " /\n"
        " &orc\n"
        "  use_template=1,\n"
        " /\n"
    )


def format_min_in(
    phase: str,
    residue_name: str,
    min_steps: int,
    cut: float,
    qmcut: float,
    steepest_descent: bool = False,
) -> str:
    ncyc = max(1, min(min_steps // 2, 50)) if min_steps > 0 else 1
    # #122: a steepest-descent-only polish (ntmin=2) cannot stop on an uphill CG
    # line-search trial point, which is what left two gas v3 windows hot.
    mincyc = f"ntmin=2, maxcyc={min_steps}" if steepest_descent else f"maxcyc={min_steps}, ncyc={ncyc}"
    if phase == "gas":
        cntrl = (
            " &cntrl\n"
            f"  imin=1, {mincyc},\n"
            "  ntb=0, igb=0, cut=999.0,\n"
            "  ntc=1, ntf=1,\n"
            "  ntpr=10, ntwr=50, ntxo=1,\n"
            "  ifqnt=1, nmropt=1,\n"
            " /\n"
        )
    else:
        cntrl = (
            " &cntrl\n"
            f"  imin=1, {mincyc},\n"
            "  ntb=1, ntp=0,\n"
            f"  ntc=2, ntf=2, noshakemask=':{residue_name}',\n"
            f"  cut={cut:.2f}, iwrap=1,\n"
            "  ntpr=10, ntwr=50, ntxo=1,\n"
            "  ifqnt=1, nmropt=1,\n"
            " /\n"
        )
    return (
        f"Stage D {phase} ML/MM {'steepest-descent polish' if steepest_descent else 'minimization'}\n"
        + cntrl
        + _qmmm_block(phase, residue_name, qmcut)
        + " &wt type='END' /\n"
        "DISANG=disang.rst\n"
    )


def format_md_in(
    title: str,
    phase: str,
    residue_name: str,
    nstlim: int,
    dt_ps: float,
    temperature_k: float,
    gamma_ln: float,
    ig: int,
    dumpave_stride: int,
    dumpave_file: str,
    ntpr: int,
    ntwr: int,
    ntwx: int,
    cut: float,
    qmcut: float,
    ensemble_md: str,
    restart: bool,
) -> str:
    if phase == "water" and ensemble_md != "nvt":
        raise ValueError(
            f"Unsupported water MD ensemble {ensemble_md!r}: Stage D water ML/MM umbrella "
            "sampling is NVT-only (ntb=1, ntp=0). Amber sander's MC barostat (barostat=2) "
            "performs extra EXTERN energy evaluations per volume trial, breaking call-index-to-step "
            "alignment and DUMPAVE step counting."
        )
    irest_line = "  imin=0, irest=1, ntx=5,\n" if restart else "  imin=0, irest=0, ntx=1,\n"
    temp_line = (
        f"  ntt=3, gamma_ln={gamma_ln:.2f}, temp0={temperature_k:.2f}, ig={ig},\n"
        if restart
        else f"  ntt=3, gamma_ln={gamma_ln:.2f}, temp0={temperature_k:.2f}, tempi={temperature_k:.2f}, ig={ig},\n"
    )
    if phase == "gas":
        env_lines = (
            "  ntb=0, igb=0, cut=999.0,\n"
            "  ntc=1, ntf=1,\n"
        )
    else:
        pbc_line = "  ntb=1, ntp=0,\n"
        env_lines = (
            pbc_line
            + f"  ntc=2, ntf=2, noshakemask=':{residue_name}',\n"
            + f"  cut={cut:.2f}, iwrap=1,\n"
        )
    cntrl = (
        " &cntrl\n"
        + irest_line
        + f"  nstlim={nstlim}, dt={dt_ps:.6g},\n"
        + env_lines
        + temp_line
        + f"  ntpr={ntpr}, ntwr={ntwr}, ntwx={ntwx}, ntxo=1,\n"
        + "  ifqnt=1, nmropt=1,\n"
        + " /\n"
    )
    return (
        f"{title}\n"
        + cntrl
        + _qmmm_block(phase, residue_name, qmcut)
        + f" &wt type='DUMPFREQ', istep1={dumpave_stride} /\n"
        + " &wt type='END' /\n"
        + "DISANG=disang.rst\n"
        + f"DUMPAVE={dumpave_file}\n"
    )


def format_emle_config(
    mace_model_ref: str,
    device: str,
    phase: str = "water",
    emle_model_ref=None,
    energy_frequency: int = 1,
    energy_file: str = "emle_energy.txt",
) -> str:
    if phase == "gas" or Path(mace_model_ref).suffix.lower() == ".json":
        # Use emle-server's external_backend for gas phase (len(xyz_mm)==0) to avoid an
        # upstream missing .detach() in emle/calculator.py for built-in MACEEMLE.
        # Do not pass mace_model here because EMLECalculator expects _mace_model only
        # when using the internal mace backend; mace_model is read from window_meta.json
        # / EMLE_GAS_MACE_MODEL.
        lines = [
            ("external_backend: d_orca_capture.mace_vacuum_backend" if phase == "gas"
             else "external_backend: d_orca_capture.mace_water_vacuum_backend"),
            "plugin_path: ../..",
            "method: electrostatic",
        ]
    else:
        lines = [
            "backend: mace",
            f"mace_model: {mace_model_ref}",
            "method: electrostatic",
        ]
    if emle_model_ref:
        lines.append(f"model: {emle_model_ref}")
    lines.extend(
        [
            f"device: {device}",
            f"energy_frequency: {int(energy_frequency)}",
            f"energy_file: {energy_file}",
        ]
    )
    return "\n".join(lines) + "\n"


def _portable_label(path_str):
    """Return a repo-relative POSIX path if inside this repo, otherwise basename only (no absolute path leaks)."""
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_absolute():
        return p.as_posix()
    repo_root = Path(__file__).resolve().parents[1]
    try:
        return p.resolve().relative_to(repo_root).as_posix()
    except ValueError:
        return p.name


def _resolve_emle_model_info(emle_model_arg):
    if emle_model_arg:
        p = Path(emle_model_arg)
        return {
            "name": _portable_label(emle_model_arg),
            "sha256": sha256_file(p) if p.is_file() else None,
            "is_default": False,
        }
    try:
        os.environ.setdefault("EMLE_NO_RESOURCE_CHECK", "1")
        import emle  # type: ignore

        default_mat = Path(emle.__file__).resolve().parent / "resources" / "emle_qm7_aev.mat"
        if default_mat.is_file():
            return {
                "name": "default:emle_qm7_aev.mat",
                "sha256": sha256_file(default_mat),
                "is_default": True,
            }
    except Exception:
        pass
    return {
        "name": "default:emle_qm7_aev.mat",
        "sha256": None,
        "is_default": True,
    }


def _collect_software_versions():
    pkgs = {}
    for pkg in ("emle-engine", "mace-torch", "torch", "ase", "numpy", "scipy", "PyYAML"):
        try:
            pkgs[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pkgs[pkg] = None
    return {"python": platform.python_version(), "packages": pkgs}


RUN_WINDOW_SH = r'''#!/usr/bin/env bash
# Stage D restartable ML/MM umbrella window runner (sander + emle-server + lossless capture).
#
# Usage:
#   ./run_window.sh <phase> <window_dir_or_index> [options]
#
# Options:
#   --part N                 Run explicit 1-based production part N (default: auto-detect next)
#   --parts-to-run N         Number of sequential production parts to execute (default: 1)
#   --skip-min               Skip minimization even if min.rst7 is absent
#   --skip-eq                Skip equilibration even if eq.rst7 is absent
#   --device cpu|cuda        Override emle-server device from emle_config.yaml
#   --mace-model PATH        Override mace_model path for emle-server
#   --emle-model PATH        Override custom EMLE .mat model path
#   --prmtop PATH            Override Amber .prmtop path
#   --init-rst7 PATH         Override initial .rst7 coordinate file
#   --sander BIN             Path to sander executable (default: sander on PATH)
#   --emle-server BIN        Path to emle-server executable (default: emle-server on PATH)
#   --real-orca BIN          Path to emle's real orca client (default: resolved from PATH)
#   --capture-script PATH    Path to scripts/d_orca_capture.py
#   --python BIN             Python 3 interpreter for capture shim and helper utilities
#   --port PORT              Explicit localhost TCP port for emle-server (default: auto free port)
#   --startup-timeout SEC    Max seconds to wait for emle-server readiness (default: 180)
#   --max-temp K             Fail eq/prod parts whose sander TEMP(K) exceeds K (default: 1000)
#   --max-qm-drop KCAL       Fail when a QM energy lies KCAL kcal/mol below the window's first
#                            QM energy (model energy hole, #102 guard 3; default: 100; 0 = off)
#   --min-uphill-tol KCAL    Refuse min_done.json when the final minimisation energy is more than
#                            KCAL above the lowest energy printed in min.out/min_sd.out (#122; default 5)
#   --no-capture             Disable snapshot capture during production
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <gas|water> <wXX|index> [options]" >&2
  exit 2
fi

PHASE="$1"
WIN_ARG="$2"
shift 2

if [[ "$WIN_ARG" =~ ^[0-9]+$ ]]; then
  WIN_DIR=$(printf "w%02d" "$WIN_ARG")
else
  WIN_DIR="$WIN_ARG"
fi

RUN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ORIG_PWD="$(pwd)"
WDIR="$RUN_ROOT/$PHASE/$WIN_DIR"
if [ ! -d "$WDIR" ]; then
  echo "ERROR: window directory not found: $WDIR" >&2
  exit 1
fi

PART_ARG=""
PARTS_TO_RUN=1
SKIP_MIN=0
SKIP_EQ=0
DEVICE_OVR=""
MACE_MODEL_OVR=""
EMLE_MODEL_OVR=""
PRMTOP_OVR=""
INIT_RST7_OVR=""
SANDER_BIN="${SANDER_BIN:-sander}"
EMLE_SERVER_BIN="${EMLE_SERVER_BIN:-emle-server}"
REAL_ORCA_BIN="${EMLE_REAL_ORCA:-}"
CAPTURE_SCRIPT="${STAGE_D_CAPTURE_SCRIPT:-}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PORT_OVR="${EMLE_PORT:-}"
STARTUP_TIMEOUT=180
NO_CAPTURE=0
MAX_TEMP_K="${D_MAX_TEMP_K:-1000}"
MAX_QM_DROP_KCAL="${D_MAX_QM_DROP_KCAL:-100}"
MIN_UPHILL_TOL_KCAL="${D_MIN_UPHILL_TOL_KCAL:-5}"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --part) PART_ARG="$2"; shift 2 ;;
    --parts-to-run) PARTS_TO_RUN="$2"; shift 2 ;;
    --skip-min) SKIP_MIN=1; shift ;;
    --skip-eq) SKIP_EQ=1; shift ;;
    --device) DEVICE_OVR="$2"; shift 2 ;;
    --mace-model) MACE_MODEL_OVR="$2"; shift 2 ;;
    --emle-model) EMLE_MODEL_OVR="$2"; shift 2 ;;
    --prmtop) PRMTOP_OVR="$2"; shift 2 ;;
    --init-rst7) INIT_RST7_OVR="$2"; shift 2 ;;
    --sander) SANDER_BIN="$2"; shift 2 ;;
    --emle-server) EMLE_SERVER_BIN="$2"; shift 2 ;;
    --real-orca) REAL_ORCA_BIN="$2"; shift 2 ;;
    --capture-script) CAPTURE_SCRIPT="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --port) PORT_OVR="$2"; shift 2 ;;
    --startup-timeout) STARTUP_TIMEOUT="$2"; shift 2 ;;
    --no-capture) NO_CAPTURE=1; shift ;;
    --max-temp) MAX_TEMP_K="$2"; shift 2 ;;
    --max-qm-drop) MAX_QM_DROP_KCAL="$2"; shift 2 ;;
    --min-uphill-tol) MIN_UPHILL_TOL_KCAL="$2"; shift 2 ;;
    *) echo "ERROR: unknown argument: $1" >&2; exit 2 ;;
  esac
done

# Resolve paths relative to original CWD if overridden before cd into WDIR.
resolve_path() {
  local p="$1"
  if [[ "$p" = /* ]]; then
    echo "$p"
  else
    echo "$ORIG_PWD/$p"
  fi
}

[ -n "$MACE_MODEL_OVR" ] && MACE_MODEL_OVR="$(resolve_path "$MACE_MODEL_OVR")"
[ -n "$EMLE_MODEL_OVR" ] && EMLE_MODEL_OVR="$(resolve_path "$EMLE_MODEL_OVR")"
[ -n "$PRMTOP_OVR" ] && PRMTOP_OVR="$(resolve_path "$PRMTOP_OVR")"
[ -n "$INIT_RST7_OVR" ] && INIT_RST7_OVR="$(resolve_path "$INIT_RST7_OVR")"
[[ "$SANDER_BIN" == */* ]] && SANDER_BIN="$(resolve_path "$SANDER_BIN")"
[[ "$EMLE_SERVER_BIN" == */* ]] && EMLE_SERVER_BIN="$(resolve_path "$EMLE_SERVER_BIN")"
[ -n "$REAL_ORCA_BIN" ] && [[ "$REAL_ORCA_BIN" == */* ]] && REAL_ORCA_BIN="$(resolve_path "$REAL_ORCA_BIN")"

# Resolve real emle orca client strictly from emle-server's directory (never unsafe PATH fallback).
if [ -z "$REAL_ORCA_BIN" ]; then
  EMLE_SRV_PATH="$(command -v "$EMLE_SERVER_BIN" || true)"
  if [ -z "$EMLE_SRV_PATH" ]; then
    echo "ERROR: emle-server executable not found: $EMLE_SERVER_BIN" >&2
    exit 1
  fi
  EMLE_SRV_DIR="$(dirname "$EMLE_SRV_PATH")"
  if [ -x "$EMLE_SRV_DIR/orca" ]; then
    REAL_ORCA_BIN="$EMLE_SRV_DIR/orca"
  else
    echo "ERROR: emle 'orca' client not found next to $EMLE_SERVER_BIN ($EMLE_SRV_DIR/orca); refusing unsafe fallback to PATH 'orca'. Pass --real-orca or set EMLE_REAL_ORCA." >&2
    exit 1
  fi
fi
if [ ! -x "$REAL_ORCA_BIN" ]; then
  echo "ERROR: real emle orca client not executable: $REAL_ORCA_BIN" >&2
  exit 1
fi
# Verify REAL_ORCA_BIN is emle's socket client and NOT a real ORCA binary/wrapper.
"$PYTHON_BIN" - "$REAL_ORCA_BIN" <<'PY'
import pathlib, sys
p = pathlib.Path(sys.argv[1])
try:
    data = p.read_bytes()
except OSError as exc:
    sys.stderr.write(f"ERROR: cannot read {p}: {exc}\n")
    sys.exit(1)
if b"emle._socket" not in data and b"EMLE client" not in data:
    sys.stderr.write(
        f"ERROR: refusing {p}: does not appear to be emle's socket client "
        "(missing 'emle._socket' / 'EMLE client' marker). "
        "Point --real-orca / EMLE_REAL_ORCA to emle's orca client, not real ORCA.\n"
    )
    sys.exit(1)
PY

# Resolve capture script.
if [ -z "$CAPTURE_SCRIPT" ]; then
  if [ -f "$RUN_ROOT/d_orca_capture.py" ]; then
    CAPTURE_SCRIPT="$RUN_ROOT/d_orca_capture.py"
  elif [ -f "$ORIG_PWD/scripts/d_orca_capture.py" ]; then
    CAPTURE_SCRIPT="$ORIG_PWD/scripts/d_orca_capture.py"
  else
    echo "ERROR: cannot locate d_orca_capture.py; pass --capture-script PATH" >&2
    exit 1
  fi
fi
CAPTURE_SCRIPT="$(cd "$(dirname "$CAPTURE_SCRIPT")" && pwd)/$(basename "$CAPTURE_SCRIPT")"

cd "$WDIR"

# Load window metadata via Python stdlib.
eval "$("$PYTHON_BIN" - <<'PY'
import json, shlex
with open("window_meta.json") as fh:
    m = json.load(fh)
for k in ("window_id", "min_steps", "eq_steps", "prod_steps", "dumpave_stride",
          "capture_stride", "dt_ps", "base_seed", "prmtop", "init_rst7",
          "mace_model", "device", "dtype"):
    v = m.get(k, "")
    print(f"META_{k.upper()}={shlex.quote(str(v))}")
PY
)"

find_file() {
  local p="$1"
  if [ -f "$p" ]; then
    echo "$p"
  elif [ -f "$RUN_ROOT/$p" ]; then
    echo "$RUN_ROOT/$p"
  elif [ -f "$ORIG_PWD/$p" ]; then
    echo "$ORIG_PWD/$p"
  else
    echo "$p"
  fi
}

PRMTOP="$(find_file "${PRMTOP_OVR:-$META_PRMTOP}")"
INIT_RST7="$(find_file "${INIT_RST7_OVR:-$META_INIT_RST7}")"
if [ ! -f "$PRMTOP" ]; then
  echo "ERROR: prmtop not found: $PRMTOP" >&2
  exit 1
fi
if [ ! -f "$INIT_RST7" ]; then
  echo "ERROR: initial rst7 not found: $INIT_RST7" >&2
  exit 1
fi

# Pick a free TCP port without binding/TIME_WAIT collision.
if [ -n "$PORT_OVR" ]; then
  PORT="$PORT_OVR"
else
  PORT="$("$PYTHON_BIN" - <<'PY'
import random, socket
for _ in range(200):
    cand = random.randint(20000, 59000)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", cand)) != 0:
            print(cand)
            break
else:
    raise SystemExit("no free TCP port found")
PY
)"
fi

# Create a short /tmp shim dir so sander's ~80-char Fortran executable buffer never truncates `which orca`.
TMP_BIN="$(mktemp -d /tmp/emle_orca_XXXXXX)"
EMLE_PID=""
cleanup() {
  if [ -n "$EMLE_PID" ] && kill -0 "$EMLE_PID" 2>/dev/null; then
    kill "$EMLE_PID" 2>/dev/null || true
    wait "$EMLE_PID" 2>/dev/null || true
  fi
  rm -rf "$TMP_BIN"
}
trap cleanup EXIT INT TERM

cat > "$TMP_BIN/orca" <<EOF
#!/usr/bin/env bash
exec "$PYTHON_BIN" "$CAPTURE_SCRIPT" "\$@"
EOF
chmod +x "$TMP_BIN/orca"

# Remove stale port/pid files from any prior aborted run.
rm -f emle_port.txt emle_pid.txt

# Build effective emle config if runtime overrides or relative path resolution are needed.
if [ -z "$MACE_MODEL_OVR" ]; then
  CFG_MACE="$("$PYTHON_BIN" -c '
for line in open("emle_config.yaml", encoding="utf-8"):
    if line.startswith("mace_model:"):
        print(line.split(":", 1)[1].strip())
        break
')"
  if [ -n "$CFG_MACE" ] && [ ! -f "$CFG_MACE" ]; then
    RESOLVED_MACE="$(find_file "$CFG_MACE")"
    [ -f "$RESOLVED_MACE" ] && MACE_MODEL_OVR="$RESOLVED_MACE"
  fi
fi
if [ -z "$EMLE_MODEL_OVR" ]; then
  CFG_EMLE="$("$PYTHON_BIN" -c '
for line in open("emle_config.yaml", encoding="utf-8"):
    if line.startswith("model:"):
        print(line.split(":", 1)[1].strip())
        break
')"
  if [ -n "$CFG_EMLE" ] && [ ! -f "$CFG_EMLE" ]; then
    RESOLVED_EMLE="$(find_file "$CFG_EMLE")"
    [ -f "$RESOLVED_EMLE" ] && EMLE_MODEL_OVR="$RESOLVED_EMLE"
  fi
fi

EMLE_CFG="emle_config.yaml"
if [ -n "$DEVICE_OVR" ] || [ -n "$MACE_MODEL_OVR" ] || [ -n "$EMLE_MODEL_OVR" ]; then
  EMLE_CFG="emle_config_runtime.yaml"
  "$PYTHON_BIN" - "$DEVICE_OVR" "$MACE_MODEL_OVR" "$EMLE_MODEL_OVR" "$PHASE" <<'PY'
from pathlib import Path
import sys
dev_ovr, mace_ovr, emle_ovr, phase = sys.argv[1:5]
out = []
seen_model = False
for line in open("emle_config.yaml", encoding="utf-8"):
    if dev_ovr and line.startswith("device:"):
        out.append(f"device: {dev_ovr}\n")
    elif mace_ovr and line.startswith("mace_model:"):
        out.append(f"mace_model: {mace_ovr}\n")
    elif emle_ovr and line.startswith("model:"):
        out.append(f"model: {emle_ovr}\n")
        seen_model = True
    else:
        out.append(line)
if emle_ovr and not seen_model:
    out.append(f"model: {emle_ovr}\n")
if mace_ovr and phase == "water":
    out = [line for line in out if not line.startswith(("backend:", "external_backend:", "mace_model:", "plugin_path:"))]
    if Path(mace_ovr).suffix.lower() == ".json":
        out[:0] = ["external_backend: d_orca_capture.mace_water_vacuum_backend\n", "plugin_path: ../..\n"]
    else:
        out[:0] = ["backend: mace\n", f"mace_model: {mace_ovr}\n"]
open("emle_config_runtime.yaml", "w", encoding="utf-8").writelines(out)
PY
fi

export EMLE_NO_RESOURCE_CHECK=1
export PYTHONUNBUFFERED=1
export EMLE_PORT="$PORT"
export EMLE_REAL_ORCA="$REAL_ORCA_BIN"
export EMLE_GAS_MACE_MODEL="$(find_file "${MACE_MODEL_OVR:-$META_MACE_MODEL}")"
export EMLE_GAS_DEVICE="${DEVICE_OVR:-$META_DEVICE}"
export EMLE_GAS_DTYPE="${META_DTYPE:-float32}"
export PYTHONPATH="$RUN_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$TMP_BIN:$PATH"

# Verify the adjacent tensor archive before starting the server or reusing restart markers.
if [[ "${EMLE_GAS_MACE_MODEL,,}" == *.json ]]; then
  "$PYTHON_BIN" - "$RUN_ROOT" "$EMLE_GAS_MACE_MODEL" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from c_mace_weights import verify_descriptor
verify_descriptor(sys.argv[2])
PY
fi

# Compute exact runtime provenance (SHA-256 of effective rc.json, MACE model, EMLE model, prmtop, disang.rst).
eval "$("$PYTHON_BIN" - "$RUN_ROOT" "$ORIG_PWD" "$EMLE_CFG" "$EMLE_GAS_MACE_MODEL" "$EMLE_SERVER_BIN" "$PRMTOP" "disang.rst" <<'PY'
import hashlib, os, pathlib, shlex, shutil, subprocess, sys

run_root = pathlib.Path(sys.argv[1])
orig_pwd = pathlib.Path(sys.argv[2])
emle_cfg = pathlib.Path(sys.argv[3])
gas_mace = sys.argv[4]
emle_srv_bin = sys.argv[5]
prmtop_p = pathlib.Path(sys.argv[6])
disang_p = pathlib.Path(sys.argv[7])

def sha256_file(p: pathlib.Path):
    if not p or not p.is_file():
        return ""
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def locate(raw: str):
    if not raw:
        return None
    for cand in (pathlib.Path(raw), run_root / raw, orig_pwd / raw):
        if cand.is_file():
            return cand
    return None

cfg = {}
for line in emle_cfg.read_text(encoding="utf-8").splitlines():
    s = line.strip()
    if ":" in s and not s.startswith("#"):
        k, v = s.split(":", 1)
        cfg[k.strip()] = v.strip().strip('"').strip("'")

rc_path = run_root / "rc.json"
if not rc_path.is_file():
    sys.stderr.write(f"ERROR: rc.json not found at {rc_path}\n")
    sys.exit(1)
rc_sha = sha256_file(rc_path)

mace_raw = cfg.get("mace_model") or gas_mace
mace_path = locate(mace_raw)
mace_sha = sha256_file(mace_path)

emle_raw = cfg.get("model", "")
emle_sha = ""
if emle_raw:
    emle_path = locate(emle_raw)
    emle_sha = sha256_file(emle_path)
else:
    # Resolve default emle parameter file from installed emle package resources
    os.environ["EMLE_NO_RESOURCE_CHECK"] = "1"
    default_mat = None
    try:
        import emle  # type: ignore
        cand = pathlib.Path(emle.__file__).resolve().parent / "resources" / "emle_qm7_aev.mat"
        if cand.is_file():
            default_mat = cand
    except Exception:
        pass
    if default_mat is None:
        srv_path = shutil.which(emle_srv_bin) if "/" not in emle_srv_bin else emle_srv_bin
        if srv_path and pathlib.Path(srv_path).is_file():
            try:
                first_line = pathlib.Path(srv_path).read_bytes().splitlines()[0].decode("utf-8", errors="ignore")
                if first_line.startswith("#!") and "python" in first_line:
                    py_cmd = first_line[2:].strip().split()
                    out = subprocess.check_output(
                        py_cmd + ["-c", "import os, pathlib; os.environ['EMLE_NO_RESOURCE_CHECK']='1'; import emle; print(pathlib.Path(emle.__file__).resolve().parent / 'resources' / 'emle_qm7_aev.mat')"],
                        stderr=subprocess.DEVNULL,
                        text=True,
                    ).strip()
                    if out and pathlib.Path(out).is_file():
                        default_mat = pathlib.Path(out)
            except Exception:
                pass
    emle_sha = sha256_file(default_mat)

backend = cfg.get("backend") or cfg.get("external_backend") or "unknown"
method = cfg.get("method") or "electrostatic"
prmtop_sha = sha256_file(prmtop_p)
disang_sha = sha256_file(disang_p)

for k, v in (
    ("RUNTIME_RC_SHA256", rc_sha),
    ("RUNTIME_MACE_SHA256", mace_sha),
    ("RUNTIME_EMLE_SHA256", emle_sha),
    ("RUNTIME_PRMTOP_SHA256", prmtop_sha),
    ("RUNTIME_DISANG_SHA256", disang_sha),
    ("RUNTIME_BACKEND", backend),
    ("RUNTIME_METHOD", method),
):
    print(f"{k}={shlex.quote(str(v))}")
PY
)"

# Pass port strictly via EMLE_PORT env var (emle-server --port CLI flag is str-typed).
"$EMLE_SERVER_BIN" --config "$EMLE_CFG" > emle_server.log 2>&1 &
EMLE_PID=$!

# Wait until emle-server is listening.
READY=0
for ((i = 0; i < STARTUP_TIMEOUT * 4; i++)); do
  if ! kill -0 "$EMLE_PID" 2>/dev/null; then
    echo "ERROR: emle-server exited prematurely; log:" >&2
    cat emle_server.log >&2
    exit 1
  fi
  if [ -f emle_port.txt ] && grep -q "Waiting for a connection" emle_server.log 2>/dev/null; then
    READY=1
    break
  fi
  sleep 0.25
done
if [ "$READY" -ne 1 ]; then
  echo "ERROR: emle-server did not become ready within ${STARTUP_TIMEOUT}s; log:" >&2
  tail -n 40 emle_server.log >&2
  exit 1
fi

export EMLE_CAPTURE_ACTIVE=0
# #102 guards 2-3, enforced inside the capture shim on every QM call: stale engrad/pcgrad
# outputs are deleted before each call, and a QM energy far below the window's first one fails.
export EMLE_STRICT_ENGRAD=1
export EMLE_QM_EREF_FILE="$WDIR/qm_energy_ref.txt"
export EMLE_QM_MAX_DROP_KCAL="$MAX_QM_DROP_KCAL"
export D_MAX_TEMP_K="$MAX_TEMP_K"
export D_MIN_UPHILL_TOL_KCAL="$MIN_UPHILL_TOL_KCAL"

# #102 guard 1: after every sander stage, refuse to mark it completed if emle-server
# died or logged any 'Failed!' line (sander would otherwise integrate on stale forces).
check_server_health() {
  local label="$1"
  local nfail
  nfail="$(grep -c 'Failed!' emle_server.log 2>/dev/null || true)"
  nfail="${nfail:-0}"
  if ! kill -0 "$EMLE_PID" 2>/dev/null; then
    echo "ERROR: emle-server is no longer running after $label; log tail:" >&2
    tail -n 20 emle_server.log >&2 || true
    exit 1
  fi
  if [ "$nfail" -gt 0 ]; then
    echo "ERROR: emle-server logged $nfail 'Failed!' line(s) during $label; refusing to mark it completed (#102)" >&2
    grep -m 5 'Failed!' emle_server.log >&2 || true
    exit 1
  fi
  export EMLE_SERVER_FAILURES=0
}

# Validate an Amber .rst7 restart file (NetCDF CDF\x01/CDF\x02 or ASCII) for non-empty finite coordinates.
validate_rst7() {
  local rst_path="$1"
  "$PYTHON_BIN" - "$rst_path" <<'PY'
import math, pathlib, sys

p = pathlib.Path(sys.argv[1])
if not p.is_file() or p.stat().st_size == 0:
    sys.stderr.write(f"ERROR: missing or empty restart file: {p}\n")
    sys.exit(1)

with p.open("rb") as fh:
    magic = fh.read(4)

if magic in (b"CDF\x01", b"CDF\x02"):
    try:
        import numpy as np
        from scipy.io import netcdf_file
    except ImportError as exc:
        sys.stderr.write(f"ERROR: scipy/numpy required to validate NetCDF restart {p}: {exc}\n")
        sys.exit(1)
    try:
        with netcdf_file(str(p), "r", mmap=False) as nc:
            if "coordinates" not in nc.variables:
                sys.stderr.write(f"ERROR: NetCDF restart {p} missing 'coordinates' variable\n")
                sys.exit(1)
            coords = np.asarray(nc.variables["coordinates"][:], dtype=float)
            if coords.ndim != 2 or coords.shape[0] == 0 or coords.shape[1] != 3:
                sys.stderr.write(f"ERROR: NetCDF restart {p} has invalid coordinates shape {coords.shape}\n")
                sys.exit(1)
            if not bool(np.all(np.isfinite(coords))):
                sys.stderr.write(f"ERROR: NetCDF restart {p} contains non-finite coordinates\n")
                sys.exit(1)
            if "velocities" in nc.variables:
                vels = np.asarray(nc.variables["velocities"][:], dtype=float)
                if vels.shape != coords.shape or not bool(np.all(np.isfinite(vels))):
                    sys.stderr.write(f"ERROR: NetCDF restart {p} has invalid or non-finite velocities\n")
                    sys.exit(1)
    except SystemExit:
        raise
    except Exception as exc:
        sys.stderr.write(f"ERROR: invalid NetCDF restart {p}: {exc}\n")
        sys.exit(1)
else:
    try:
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        sys.stderr.write(f"ERROR: cannot read ASCII restart {p}: {exc}\n")
        sys.exit(1)
    while len(lines) > 2 and not lines[-1].strip():
        lines.pop()
    if len(lines) < 3:
        sys.stderr.write(f"ERROR: truncated ASCII restart {p}\n")
        sys.exit(1)
    try:
        nat = int(lines[1].split()[0])
    except Exception:
        sys.stderr.write(f"ERROR: invalid atom count in ASCII restart {p}\n")
        sys.exit(1)
    if nat <= 0:
        sys.stderr.write(f"ERROR: non-positive atom count ({nat}) in ASCII restart {p}\n")
        sys.exit(1)
    cl = (nat + 1) // 2
    if len(lines) < 2 + cl:
        sys.stderr.write(f"ERROR: truncated coordinates in ASCII restart {p}\n")
        sys.exit(1)
    vals = []
    try:
        for line in lines[2 : 2 + cl]:
            for i in range(0, len(line), 12):
                tok = line[i : i + 12].strip()
                if tok:
                    for sub in tok.split():
                        v = float(sub)
                        if not math.isfinite(v):
                            raise ValueError("non-finite coordinate")
                        vals.append(v)
    except ValueError as exc:
        sys.stderr.write(f"ERROR: corrupt coordinate in ASCII restart {p}: {exc}\n")
        sys.exit(1)
    if len(vals) < 3 * nat:
        sys.stderr.write(f"ERROR: ASCII restart {p} has {len(vals)} coord values, expected {3 * nat}\n")
        sys.exit(1)
PY
}

# Helper: check whether eq is genuinely completed (valid eq_done.json AND valid eq.rst7).
EQ_COMPLETED="$("$PYTHON_BIN" - <<'PY'
import json, pathlib
done_p = pathlib.Path("eq_done.json")
rst_p = pathlib.Path("eq.rst7")
ok = False
if done_p.is_file() and rst_p.is_file() and rst_p.stat().st_size > 0:
    try:
        d = json.loads(done_p.read_text(encoding="utf-8"))
        ok = isinstance(d, dict) and d.get("status") == "completed"
    except Exception:
        ok = False
print(1 if ok else 0)
PY
)"
if [ "$EQ_COMPLETED" -eq 1 ] && ! validate_rst7 "eq.rst7" >/dev/null 2>&1; then
  EQ_COMPLETED=0
fi

MIN_COMPLETED="$("$PYTHON_BIN" - <<'PY'
import json, pathlib
done_p = pathlib.Path("min_done.json")
rst_p = pathlib.Path("min.rst7")
ok = False
if done_p.is_file() and rst_p.is_file() and rst_p.stat().st_size > 0:
    try:
        d = json.loads(done_p.read_text(encoding="utf-8"))
        ok = isinstance(d, dict) and d.get("status") == "completed"
    except Exception:
        ok = False
print(1 if ok else 0)
PY
)"
if [ "$MIN_COMPLETED" -eq 1 ] && ! validate_rst7 "min.rst7" >/dev/null 2>&1; then
  MIN_COMPLETED=0
fi

# Stage 1: Minimization (skip only if eq is completed or min_done.json + valid min.rst7 exist).
if [ "$SKIP_MIN" -eq 0 ] && [ "$META_MIN_STEPS" -gt 0 ] && [ "$EQ_COMPLETED" -eq 0 ] && [ "$MIN_COMPLETED" -eq 0 ]; then
  rm -f min.rst7 min_done.json qm_energy_ref.txt min_sd.out min_sd.rst7
  "$SANDER_BIN" -O -i min.in -o min.out -p "$PRMTOP" -c "$INIT_RST7" -r min.rst7
  check_server_health "minimization"
  validate_rst7 "min.rst7"
  # #122: CG can stop on an uphill line-search trial point; polish with steepest descent.
  if [ -f min_sd.in ]; then
    "$SANDER_BIN" -O -i min_sd.in -o min_sd.out -p "$PRMTOP" -c min.rst7 -r min_sd.rst7
    check_server_health "minimization polish"
    validate_rst7 "min_sd.rst7"
    mv -f min_sd.rst7 min.rst7
  fi
  "$PYTHON_BIN" - "$META_MIN_STEPS" "$RUNTIME_RC_SHA256" "$RUNTIME_MACE_SHA256" "$RUNTIME_EMLE_SHA256" "$RUNTIME_PRMTOP_SHA256" "$RUNTIME_DISANG_SHA256" "$RUNTIME_BACKEND" "$RUNTIME_METHOD" <<'PY'
import json, os, pathlib, re, sys
nsteps = int(sys.argv[1])
rc_sha, mace_sha, emle_sha, prmtop_sha, disang_sha, backend, method = sys.argv[2:9]
min_files = [p for p in (pathlib.Path("min.out"), pathlib.Path("min_sd.out")) if p.name == "min.out" or p.is_file()]
energy_re = re.compile(r"^\s*NSTEP\s+ENERGY\s+RMS\s+GMAX.*\n\s*\d+\s+(\S+)", re.MULTILINE)
all_energies = []
final_energy = None
for out_p in min_files:
    out_txt = out_p.read_text(encoding="utf-8", errors="replace") if out_p.is_file() else ""
    for marker in ("SANDER BOMB", "QM_CHECK_PERIODIC"):
        if marker in out_txt:
            sys.stderr.write(f"ERROR: {out_p} contains fatal Amber abort marker ({marker!r})\n")
            sys.exit(1)
    min_footers = ("5.  TIMINGS", "Run   done at", "Total wall time")
    if "FINAL RESULTS" not in out_txt or not any(m in out_txt for m in min_footers):
        sys.stderr.write(
            f"ERROR: {out_p} does not show normal Amber minimization termination "
            "('FINAL RESULTS' plus '5.  TIMINGS', 'Run   done at', or 'Total wall time')\n"
        )
        sys.exit(1)
    final_idx = out_txt.rfind("FINAL RESULTS")
    timings_idx = out_txt.find("5.  TIMINGS", final_idx)
    final_block = out_txt[final_idx : timings_idx if timings_idx != -1 else len(out_txt)]
    if re.search(r"(?<![A-Za-z])(?:NaN|Infinity)(?![A-Za-z])", final_block, re.IGNORECASE) or re.search(
        r"(?:^\s*\d+\s+|=\s*)\*{4,}", final_block, re.MULTILINE
    ):
        sys.stderr.write(f"ERROR: {out_p} shows NaN/overflow in FINAL RESULTS\n")
        sys.exit(1)
    vals = []
    for tok in energy_re.findall(out_txt):
        try:
            vals.append(float(tok))
        except ValueError:
            pass
    all_energies.extend(vals)
    if vals:
        final_energy = vals[-1]
# #122: refuse a minimisation that ended far above its own lowest printed energy
# (CG stopped on an uphill line-search trial point; equilibration would start hot).
uphill_tol = float(os.environ.get("D_MIN_UPHILL_TOL_KCAL", "5"))
if not all_energies:
    # Kept as a warning (the energy table layout may differ between Amber versions), but
    # recorded in the marker so an unchecked end point is visible (#128 review).
    sys.stderr.write(
        "WARNING: no 'NSTEP ENERGY' rows parsed from the minimisation output(s); "
        "the #122 uphill end-point check was NOT applied (min_energies_parsed = 0)\n"
    )
lowest_energy = min(all_energies) if all_energies else None
min_uphill = (final_energy - lowest_energy) if all_energies else None
if min_uphill is not None and uphill_tol > 0 and min_uphill > uphill_tol:
    sys.stderr.write(
        f"ERROR: minimisation ended {min_uphill:.2f} kcal/mol above its lowest printed energy "
        f"({final_energy:.4f} vs {lowest_energy:.4f}; tolerance {uphill_tol:g}) -- uphill final point (#122)\n"
    )
    sys.exit(1)
rec = {
    "status": "completed",
    "nsteps": nsteps,
    "rc_json_sha256": rc_sha or None,
    "mace_model_sha256": mace_sha or None,
    "mace_energy_origin": ("total_with_elemental_offsets" if backend == "d_orca_capture.mace_vacuum_backend" else "elemental_offsets_excluded"),
    "emle_model_sha256": emle_sha or None,
    "prmtop_sha256": prmtop_sha or None,
    "disang_sha256": disang_sha or None,
    "backend": backend,
    "method": method,
    "emle_server_failures": int(os.environ.get("EMLE_SERVER_FAILURES", "-1")),
    "qm_max_drop_kcal": float(os.environ.get("EMLE_QM_MAX_DROP_KCAL", "0")),
    "min_polished": pathlib.Path("min_sd.out").is_file(),
    "min_final_energy_kcal": final_energy,
    "min_lowest_energy_kcal": lowest_energy,
    "min_uphill_kcal": min_uphill,
    "min_uphill_tol_kcal": uphill_tol,
    "min_energies_parsed": len(all_energies),
}
tmp = pathlib.Path("min_done.json.tmp")
tmp.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(tmp, "min_done.json")
PY
  MIN_COMPLETED=1
fi

# Stage 2: Equilibration (skip ONLY if eq_done.json AND valid eq.rst7 exist; rerun cleanly if eq.rst7 lacks eq_done.json).
if [ "$SKIP_EQ" -eq 0 ] && [ "$META_EQ_STEPS" -gt 0 ] && [ "$EQ_COMPLETED" -eq 0 ]; then
  rm -f eq.rst7 eq_done.json
  [ "$MIN_COMPLETED" -eq 1 ] || rm -f qm_energy_ref.txt
  EQ_INPCRD="$INIT_RST7"
  if [ "$MIN_COMPLETED" -eq 1 ] && [ -f min.rst7 ]; then
    EQ_INPCRD="min.rst7"
  elif [ "$SKIP_MIN" -eq 1 ] && [ -f min.rst7 ]; then
    EQ_INPCRD="min.rst7"
  fi
  "$SANDER_BIN" -O -i eq.in -o eq.out -p "$PRMTOP" -c "$EQ_INPCRD" -r eq.rst7
  check_server_health "equilibration"
  validate_rst7 "eq.rst7"
  "$PYTHON_BIN" - "$META_EQ_STEPS" "$META_DT_PS" "$RUNTIME_RC_SHA256" "$RUNTIME_MACE_SHA256" "$RUNTIME_EMLE_SHA256" "$RUNTIME_PRMTOP_SHA256" "$RUNTIME_DISANG_SHA256" "$RUNTIME_BACKEND" "$RUNTIME_METHOD" <<'PY'
import json, os, pathlib, re, sys
expected_nsteps = int(sys.argv[1])
dt_ps = float(sys.argv[2])
rc_sha, mace_sha, emle_sha, prmtop_sha, disang_sha, backend, method = sys.argv[3:10]
out_p = pathlib.Path("eq.out")
out_txt = out_p.read_text(encoding="utf-8", errors="replace") if out_p.is_file() else ""
for marker in ("SANDER BOMB", "QM_CHECK_PERIODIC"):
    if marker in out_txt:
        sys.stderr.write(f"ERROR: eq.out contains fatal Amber abort marker ({marker!r})\n")
        sys.exit(1)
md_footers = ("Final Performance Info:", "Run   done at", "5.  TIMINGS", "Total wall time")
if not any(m in out_txt for m in md_footers):
    sys.stderr.write(
        "ERROR: eq.out does not show normal Amber MD termination "
        "(expected one of 'Final Performance Info:', 'Run   done at', '5.  TIMINGS', 'Total wall time')\n"
    )
    sys.exit(1)
step_re = re.compile(r"\bNSTEP\s*=\s*(\d+)\s+TIME\(PS\)\s*=\s*([-+]?\d+(?:\.\d+)?)")
lines = out_txt.splitlines()
final_nstep = None
first_final_idx = None
rms_idx = len(lines)
for idx, line in enumerate(lines):
    if "R M S  F L U C T U A T I O N S" in line:
        rms_idx = idx
        break
    m = step_re.search(line)
    if m:
        st = int(m.group(1))
        if final_nstep is None or st > final_nstep:
            final_nstep = st
            first_final_idx = idx
if final_nstep != expected_nsteps:
    sys.stderr.write(
        f"ERROR: eq.out final NSTEP={final_nstep} != expected eq_steps={expected_nsteps}\n"
    )
    sys.exit(1)
end_idx = rms_idx
for idx in range(first_final_idx, rms_idx):
    if "5.  TIMINGS" in lines[idx]:
        end_idx = idx
        break
energy_block = "\n".join(lines[first_final_idx:end_idx])
if re.search(r"(?<![A-Za-z])(?:NaN|Infinity)(?![A-Za-z])", energy_block, re.IGNORECASE) or re.search(
    r"=\s*\*{4,}", energy_block
):
    sys.stderr.write("ERROR: eq.out shows NaN/overflow in final energy block\n")
    sys.exit(1)
temp_vals = [float(x) for x in re.findall(r"TEMP\(K\)\s*=\s*([-+]?\d+(?:\.\d+)?)", "\n".join(lines[:rms_idx]))]
max_temp = max(temp_vals) if temp_vals else None
max_temp_lim = float(os.environ.get("D_MAX_TEMP_K", "1000"))
if max_temp is not None and max_temp > max_temp_lim:
    sys.stderr.write(f"ERROR: eq.out TEMP(K) reached {max_temp:.1f} K > {max_temp_lim:g} K (blow-up, #102)\n")
    sys.exit(1)
rec = {
    "status": "completed",
    "nsteps": expected_nsteps,
    "final_nstep": final_nstep,
    "dt_ps": dt_ps,
    "max_temp_K": max_temp,
    "rc_json_sha256": rc_sha or None,
    "mace_model_sha256": mace_sha or None,
    "mace_energy_origin": ("total_with_elemental_offsets" if backend == "d_orca_capture.mace_vacuum_backend" else "elemental_offsets_excluded"),
    "emle_model_sha256": emle_sha or None,
    "prmtop_sha256": prmtop_sha or None,
    "disang_sha256": disang_sha or None,
    "backend": backend,
    "method": method,
    "emle_server_failures": int(os.environ.get("EMLE_SERVER_FAILURES", "-1")),
    "qm_max_drop_kcal": float(os.environ.get("EMLE_QM_MAX_DROP_KCAL", "0")),
}
tmp = pathlib.Path("eq_done.json.tmp")
tmp.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(tmp, "eq_done.json")
PY
  EQ_COMPLETED=1
fi

# Determine starting production part number strictly from completed partNN_done.json + prod_partNN.rst7.
if [ -n "$PART_ARG" ]; then
  START_PART="$PART_ARG"
else
  START_PART="$("$PYTHON_BIN" - <<'PY'
import json, pathlib
part = 1
while True:
    tag = f"{part:02d}"
    done_p = pathlib.Path(f"part{tag}_done.json")
    rst_p = pathlib.Path(f"prod_part{tag}.rst7")
    if not (done_p.is_file() and rst_p.is_file() and rst_p.stat().st_size > 0):
        break
    try:
        d = json.loads(done_p.read_text(encoding="utf-8"))
        exp = d.get("expected_nsteps")
        fin = d.get("final_nstep")
        if d.get("status") != "completed" or not isinstance(exp, int) or exp <= 0 or fin != exp:
            break
    except Exception:
        break
    part += 1
print(part)
PY
)"
fi

# Run requested production part(s).
for ((offset = 0; offset < PARTS_TO_RUN; offset++)); do
  PART=$((START_PART + offset))
  PART_TAG=$(printf "%02d" "$PART")
  PART_IG=$(( META_BASE_SEED + 10000 * PART + META_WINDOW_ID ))

  if [ "$PART" -eq 1 ]; then
    STEP_OFFSET=0
    if [ "$EQ_COMPLETED" -eq 1 ] && [ -f eq.rst7 ]; then
      INPCRD="eq.rst7"
      USE_RESTART=1
    elif [ -f min.rst7 ]; then
      INPCRD="min.rst7"
      USE_RESTART=0
    else
      INPCRD="$INIT_RST7"
      # Check if initial rst7 (NetCDF CDF\x01/CDF\x02 or ASCII) has velocities
      USE_RESTART=$("$PYTHON_BIN" - "$INPCRD" <<'PY'
import pathlib, sys
p = pathlib.Path(sys.argv[1])
with p.open("rb") as fh:
    magic = fh.read(4)
if magic in (b"CDF\x01", b"CDF\x02"):
    try:
        from scipy.io import netcdf_file
    except ImportError as exc:
        sys.stderr.write(f"ERROR: scipy required to inspect NetCDF restart {p}: {exc}\n")
        sys.exit(1)
    with netcdf_file(str(p), "r", mmap=False) as nc:
        print(1 if "velocities" in nc.variables else 0)
else:
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    while len(lines) > 2 and not lines[-1].strip():
        lines.pop()
    nat = int(lines[1].split()[0])
    cl = (nat + 1) // 2
    print(1 if len(lines) >= 2 + 2 * cl else 0)
PY
)
    fi
  else
    PREV_TAG=$(printf "%02d" $((PART - 1)))
    INPCRD="prod_part${PREV_TAG}.rst7"
    validate_rst7 "$INPCRD"
    STEP_OFFSET="$("$PYTHON_BIN" - "$PREV_TAG" <<'PY'
import json, pathlib, sys
prev_tag = sys.argv[1]
done_p = pathlib.Path(f"part{prev_tag}_done.json")
rst_p = pathlib.Path(f"prod_part{prev_tag}.rst7")
if not rst_p.is_file() or rst_p.stat().st_size == 0:
    sys.stderr.write(f"ERROR: missing previous restart file: {rst_p}\n")
    sys.exit(1)
if not done_p.is_file():
    sys.stderr.write(f"ERROR: missing completed marker for previous part: {done_p}\n")
    sys.exit(1)
d = json.loads(done_p.read_text(encoding="utf-8"))
if d.get("status") != "completed" or d.get("final_nstep") != d.get("expected_nsteps"):
    sys.stderr.write(f"ERROR: previous part {prev_tag} is not cleanly completed ({done_p})\n")
    sys.exit(1)
print(int(d["end_step"]))
PY
)"
    USE_RESTART=1
  fi

  # Refuse to overwrite a part if any later completed partMM_done.json exists (would break the chain).
  "$PYTHON_BIN" - "$PART" <<'PY'
import pathlib, re, sys
target = int(sys.argv[1])
later = []
for p in sorted(pathlib.Path(".").glob("part*_done.json")):
    m = re.fullmatch(r"part(\d+)_done\.json", p.name)
    if m and int(m.group(1)) > target:
        later.append(p.name)
if later:
    sys.stderr.write(
        f"ERROR: refusing to rerun part {target:02d} while later completed marker(s) exist "
        f"({', '.join(later)}); remove later part outputs explicitly before rerunning an earlier part.\n"
    )
    sys.exit(1)
PY

  # Clean any partial/interrupted artifacts for this part before running.
  rm -rf "snapshots/part${PART_TAG}" "rc_prod_part${PART_TAG}.dat" \
    "prod_part${PART_TAG}.rst7" "prod_part${PART_TAG}.nc" \
    "prod_part${PART_TAG}.out" "part${PART_TAG}_done.json" \
    "capture_state_part${PART_TAG}.txt"

  TEMPLATE_IN="prod.in"
  SKIP_FIRST=1
  if [ "$USE_RESTART" -eq 1 ]; then
    TEMPLATE_IN="prod_restart.in"
    SKIP_FIRST=0
  fi

  PART_IN="prod_part${PART_TAG}.in"
  "$PYTHON_BIN" - "$TEMPLATE_IN" "$PART_IN" "$PART_TAG" "$PART_IG" <<'PY'
import re, sys
src, dst, tag, ig = sys.argv[1:5]
txt = open(src, encoding="utf-8").read()
txt = re.sub(r"ig\s*=\s*-?\d+", f"ig={ig}", txt)
txt = re.sub(r"DUMPAVE\s*=\s*\S+", f"DUMPAVE=rc_prod_part{tag}.dat", txt)
open(dst, "w", encoding="utf-8").write(txt)
PY

  STATE_FILE="capture_state_part${PART_TAG}.txt"
  echo "0" > "$STATE_FILE"
  if [ "$NO_CAPTURE" -eq 1 ]; then
    export EMLE_CAPTURE_ACTIVE=0
  else
    export EMLE_CAPTURE_ACTIVE=1
  fi
  export EMLE_CAPTURE_STATE="$WDIR/$STATE_FILE"
  export EMLE_CAPTURE_DIR="$WDIR/snapshots/part${PART_TAG}"
  export EMLE_CAPTURE_STRIDE="$META_CAPTURE_STRIDE"
  export EMLE_CAPTURE_SKIP_FIRST="$SKIP_FIRST"
  export EMLE_CAPTURE_STEP_OFFSET="$STEP_OFFSET"
  export EMLE_CAPTURE_DT_PS="$META_DT_PS"
  export EMLE_CAPTURE_PART="$PART"

  T0=$("$PYTHON_BIN" -c "import time; print(time.monotonic())")
  "$SANDER_BIN" -O \
    -i "$PART_IN" \
    -o "prod_part${PART_TAG}.out" \
    -p "$PRMTOP" \
    -c "$INPCRD" \
    -r "prod_part${PART_TAG}.rst7" \
    -x "prod_part${PART_TAG}.nc"
  T1=$("$PYTHON_BIN" -c "import time; print(time.monotonic())")

  check_server_health "production part${PART_TAG}"
  validate_rst7 "prod_part${PART_TAG}.rst7"
  "$PYTHON_BIN" - "$PART" "$PART_TAG" "$STEP_OFFSET" "$META_PROD_STEPS" "$META_DT_PS" "$PART_IG" "$USE_RESTART" "$T0" "$T1" "$RUNTIME_RC_SHA256" "$RUNTIME_MACE_SHA256" "$RUNTIME_EMLE_SHA256" "$RUNTIME_PRMTOP_SHA256" "$RUNTIME_DISANG_SHA256" "$RUNTIME_BACKEND" "$RUNTIME_METHOD" <<'PY'
import json, os, pathlib, re, sys
part = int(sys.argv[1])
tag = sys.argv[2]
start_step = int(sys.argv[3])
expected_nsteps = int(sys.argv[4])
dt_ps = float(sys.argv[5])
ig = int(sys.argv[6])
irest = int(sys.argv[7])
wall_s = max(1e-9, float(sys.argv[9]) - float(sys.argv[8]))
rc_sha, mace_sha, emle_sha, prmtop_sha, disang_sha, backend, method = sys.argv[10:17]

out_p = pathlib.Path(f"prod_part{tag}.out")
out_txt = out_p.read_text(encoding="utf-8", errors="replace") if out_p.is_file() else ""
for marker in ("SANDER BOMB", "QM_CHECK_PERIODIC"):
    if marker in out_txt:
        sys.stderr.write(f"ERROR: {out_p} contains fatal Amber abort marker ({marker!r})\n")
        sys.exit(1)
md_footers = ("Final Performance Info:", "Run   done at", "5.  TIMINGS", "Total wall time")
if not any(m in out_txt for m in md_footers):
    sys.stderr.write(
        f"ERROR: {out_p} does not show normal Amber MD termination "
        "(expected one of 'Final Performance Info:', 'Run   done at', '5.  TIMINGS', 'Total wall time')\n"
    )
    sys.exit(1)

step_re = re.compile(r"\bNSTEP\s*=\s*(\d+)\s+TIME\(PS\)\s*=\s*([-+]?\d+(?:\.\d+)?)")
lines = out_txt.splitlines()
final_nstep = None
sander_end_time_ps = None
first_final_idx = None
rms_idx = len(lines)
for idx, line in enumerate(lines):
    if "R M S  F L U C T U A T I O N S" in line:
        rms_idx = idx
        break
    m = step_re.search(line)
    if m:
        st = int(m.group(1))
        tm = float(m.group(2))
        if final_nstep is None or st > final_nstep:
            final_nstep = st
            sander_end_time_ps = tm
            first_final_idx = idx
        elif st == final_nstep:
            sander_end_time_ps = tm

if final_nstep != expected_nsteps:
    sys.stderr.write(
        f"ERROR: {out_p} final NSTEP={final_nstep} != expected_nsteps={expected_nsteps}; "
        f"refusing to mark part{tag} as completed.\n"
    )
    sys.exit(1)

end_idx = rms_idx
for idx in range(first_final_idx, rms_idx):
    if "5.  TIMINGS" in lines[idx]:
        end_idx = idx
        break
energy_block = "\n".join(lines[first_final_idx:end_idx])
if re.search(r"(?<![A-Za-z])(?:NaN|Infinity)(?![A-Za-z])", energy_block, re.IGNORECASE) or re.search(
    r"=\s*\*{4,}", energy_block
):
    sys.stderr.write(f"ERROR: {out_p} shows NaN/overflow in final energy block\n")
    sys.exit(1)
temp_vals = [float(x) for x in re.findall(r"TEMP\(K\)\s*=\s*([-+]?\d+(?:\.\d+)?)", "\n".join(lines[:rms_idx]))]
max_temp = max(temp_vals) if temp_vals else None
max_temp_lim = float(os.environ.get("D_MAX_TEMP_K", "1000"))
if max_temp is not None and max_temp > max_temp_lim:
    sys.stderr.write(f"ERROR: {out_p} TEMP(K) reached {max_temp:.1f} K > {max_temp_lim:g} K (blow-up, #102)\n")
    sys.exit(1)

end_step = start_step + final_nstep
start_time_ps = round(start_step * dt_ps, 9)
end_time_ps = round(end_step * dt_ps, 9)
ms_per_step = 1000.0 * wall_s / max(1, final_nstep)
ps_per_day = (final_nstep * dt_ps) / (wall_s / 86400.0)
rec = {
    "part": part,
    "part_tag": tag,
    "status": "completed",
    "start_step": start_step,
    "step_offset": start_step,
    "expected_nsteps": expected_nsteps,
    "nstlim": expected_nsteps,
    "final_nstep": final_nstep,
    "end_step": end_step,
    "dt_ps": dt_ps,
    "start_time_ps": start_time_ps,
    "end_time_ps": end_time_ps,
    "sander_end_time_ps": sander_end_time_ps,
    "ig": ig,
    "irest": irest,
    "rc_json_sha256": rc_sha or None,
    "mace_model_sha256": mace_sha or None,
    "mace_energy_origin": ("total_with_elemental_offsets" if backend == "d_orca_capture.mace_vacuum_backend" else "elemental_offsets_excluded"),
    "emle_model_sha256": emle_sha or None,
    "prmtop_sha256": prmtop_sha or None,
    "disang_sha256": disang_sha or None,
    "backend": backend,
    "method": method,
    "emle_server_failures": int(os.environ.get("EMLE_SERVER_FAILURES", "-1")),
    "qm_max_drop_kcal": float(os.environ.get("EMLE_QM_MAX_DROP_KCAL", "0")),
    "max_temp_K": max_temp,
    "wall_seconds": round(wall_s, 4),
    "ms_per_step": round(ms_per_step, 4),
    "ps_per_day": round(ps_per_day, 2),
}
tmp = pathlib.Path(f"part{tag}_done.json.tmp")
tmp.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(tmp, f"part{tag}_done.json")
print(f"part{tag}: {final_nstep} steps in {wall_s:.2f}s ({ms_per_step:.2f} ms/step, {ps_per_day:.1f} ps/day)")
PY
done
'''


def _window_launcher_sh(phase: str, win_tag: str) -> str:
    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        f'exec "$HERE/../../run_window.sh" "{phase}" "{win_tag}" "$@"\n'
    )


def _write_executable(path: Path, text: str):
    path.write_text(text, encoding="utf-8")
    mode = path.stat().st_mode
    path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _relative_or_given(target: Path, base_dir: Path) -> str:
    """Return a clean relative path if target and base_dir share the repo root, else target as given."""
    repo_root = Path(__file__).resolve().parents[1]
    try:
        t_res = target.resolve()
        b_res = base_dir.resolve()
        t_res.relative_to(repo_root)
        b_res.relative_to(repo_root)
        return os.path.relpath(t_res, b_res).replace(os.sep, "/")
    except ValueError:
        return str(target)


def resolve_init_rst7(init_dir: Path, phase: str, win_tag: str):
    """Locate a per-window Stage B1 seed .rst7 under init_dir, or return None.

    Checks the merged Stage B1 layout first (prod.rst7 -> eq.rst7 -> seed.rst7
    under <phase>/wXX, win_<phase>/wXX, and wXX), then legacy init.rst7 / wXX.rst7.
    """
    candidates = (
        init_dir / phase / win_tag / "prod.rst7",
        init_dir / phase / win_tag / "eq.rst7",
        init_dir / phase / win_tag / "seed.rst7",
        init_dir / f"win_{phase}" / win_tag / "prod.rst7",
        init_dir / f"win_{phase}" / win_tag / "eq.rst7",
        init_dir / f"win_{phase}" / win_tag / "seed.rst7",
        init_dir / win_tag / "prod.rst7",
        init_dir / win_tag / "eq.rst7",
        init_dir / win_tag / "seed.rst7",
        init_dir / phase / win_tag / "init.rst7",
        init_dir / f"win_{phase}" / win_tag / "init.rst7",
        init_dir / win_tag / "init.rst7",
        init_dir / phase / f"{win_tag}.rst7",
        init_dir / f"win_{phase}" / f"{win_tag}.rst7",
        init_dir / f"{win_tag}.rst7",
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def prepare(args):
    if args.ensemble_md != "nvt":
        raise ValueError(
            f"Unsupported --ensemble-md {args.ensemble_md!r}: Stage D water ML/MM umbrella "
            "sampling is NVT-only (ntb=1, ntp=0). Amber sander's MC barostat (barostat=2) "
            "performs extra EXTERN energy evaluations per volume trial, breaking call-index-to-step "
            "alignment and DUMPAVE step counting."
        )
    if args.seed < 1:
        raise ValueError(f"--seed must be >= 1 for deterministic Amber ig seeds, got {args.seed}")

    sum_wall_enabled = not bool(args.no_sum_wall)
    if sum_wall_enabled:
        if not math.isfinite(args.sum_wall_margin) or args.sum_wall_margin <= 0.0:
            raise ValueError(
                f"--sum-wall-margin must be finite and > 0 when sum wall is enabled, "
                f"got {args.sum_wall_margin!r} (pass --no-sum-wall to disable)"
            )
        if not math.isfinite(args.sum_wall_k) or args.sum_wall_k <= 0.0:
            raise ValueError(
                f"--sum-wall-k must be finite and > 0 when sum wall is enabled, got {args.sum_wall_k!r}"
            )
        if not math.isfinite(args.sum_wall_width) or args.sum_wall_width <= 0.0:
            raise ValueError(
                f"--sum-wall-width must be finite and > 0 when sum wall is enabled, got {args.sum_wall_width!r}"
            )

    rc_path = Path(args.rc_json)
    rc_info = load_and_validate_rc_json(rc_path)
    phases = ["gas", "water"] if args.phase == "both" else [args.phase]
    phase_win_indices = {}
    phase_grid_centers = {}
    phase_grid_mode = {}
    for phase in phases:
        w_idx, g_cen, g_mode = resolve_phase_window_plan(args.windows, rc_info, phase)
        phase_win_indices[phase] = w_idx
        phase_grid_centers[phase] = g_cen
        phase_grid_mode[phase] = g_mode
    mace_model_path = Path(args.mace_model)
    weights = None
    if mace_model_path.suffix.lower() == ".json":
        from c_mace_weights import verify_descriptor

        weights = verify_descriptor(mace_model_path)["weights"]

    # Resolve --init-dir per-window restarts up front and FAIL FAST if ANY requested window is missing
    init_dir = Path(args.init_dir) if args.init_dir else None
    init_rst7_map = {}
    if init_dir is not None:
        if not init_dir.is_dir():
            raise FileNotFoundError(f"--init-dir does not exist or is not a directory: {init_dir}")
        missing_by_phase = {}
        for phase in phases:
            missing = []
            for w in phase_win_indices[phase]:
                win_tag = f"w{w:02d}"
                found = resolve_init_rst7(init_dir, phase, win_tag)
                if found is None:
                    missing.append(w)
                else:
                    init_rst7_map[(phase, w)] = found
            if missing:
                missing_by_phase[phase] = missing
        if missing_by_phase:
            details = "; ".join(
                f"{ph}: " + ", ".join(f"w{w:02d} ({w})" for w in ws)
                for ph, ws in missing_by_phase.items()
            )
            raise FileNotFoundError(
                f"--init-dir {init_dir} is missing per-window .rst7 seed(s) for requested windows "
                f"[{details}] (refusing to silently fall back to the shared reactant structure; "
                "searched prod.rst7, eq.rst7, seed.rst7, init.rst7, wXX.rst7)."
            )

    # Periodic-box vs qmcut pre-flight check for water (all requested init rst7 files; strict by default; opt out via --allow-small-box)
    box_check = None
    if "water" in phases:
        water_targets = []
        if init_dir is not None:
            for w in phase_win_indices["water"]:
                water_targets.append((f"w{w:02d}", init_rst7_map[("water", w)]))
        else:
            water_targets.append(("default", Path(args.water_rst7)))

        worst_chk = None
        failures = []
        for label, rst_p in water_targets:
            chk = check_water_box_qmcut(rc_info, rst_p, args.qmcut)
            if chk["checked"]:
                if worst_chk is None or chk["min_box_height_A"] < worst_chk["min_box_height_A"]:
                    worst_chk = dict(chk)
                    worst_chk["worst_window"] = label
                if not chk["passed"]:
                    failures.append((label, chk))
            elif worst_chk is None:
                worst_chk = dict(chk)
                worst_chk["worst_window"] = label

        box_check = worst_chk
        if box_check is not None:
            box_check["windows_checked"] = len(water_targets)
            box_check["failed_windows"] = [lbl for lbl, _ in failures]
        if failures:
            worst_lbl, chk = min(failures, key=lambda item: item[1]["min_box_height_A"])
            msg = (
                f"Periodic water box ({chk['box_source']}, {worst_lbl}; "
                f"{len(failures)}/{len(water_targets)} window(s) failed) has min height "
                f"{chk['min_box_height_A']:.3f} A (inscribed radius "
                f"{chk['inscribed_sphere_radius_A']:.3f} A), which is too small for "
                f"sander QM_CHECK_PERIODIC with qmcut={args.qmcut:.2f} A and solute span "
                f"{chk['conservative_solute_span_A']:.2f} A "
                f"(required > {chk['required_height_A']:.3f} A; max safe qmcut "
                f"~ {chk['max_safe_qmcut_A']:.2f} A). "
                "Use a larger solvated box (e.g. >= 18 A buffer), pass a smaller --qmcut, "
                "or pass --allow-small-box for legacy 12 A box testing."
            )
            if not args.allow_small_box:
                raise ValueError(msg)
            sys.stderr.write(f"WARNING: {msg}\n")

    outdir = Path(args.outdir)

    # Pre-render disang.rst for every requested window and refuse to re-prepare an
    # existing run directory with modified restraint/wall parameters if any window
    # already has completed min_done.json, eq_done.json, or part*_done.json markers.
    full_centers_by_phase = {
        ph: phase_centers_array(rc_info, ph, extended=True) for ph in ("gas", "water")
    }

    def _render_window_disang(ph: str, w_idx: int):
        rc0_val = float(full_centers_by_phase[ph][w_idx])
        w_r3, w_r4 = (
            compute_sum_wall_bounds(rc0_val, args.sum_wall_margin, args.sum_wall_width)
            if sum_wall_enabled
            else (None, None)
        )
        d_txt = format_disang(
            rc_info["iat"],
            rc_info["rstwt"],
            rc0_val,
            rc_info["k_amber"],
            sum_wall_enabled=sum_wall_enabled,
            sum_wall_iat=rc_info["reactive_bond_iat"],
            sum_wall_r3=w_r3,
            sum_wall_r4=w_r4,
            sum_wall_k=args.sum_wall_k,
        )
        return d_txt, w_r3, w_r4

    rendered_disang = {
        (ph, w): _render_window_disang(ph, w)
        for ph in phases
        for w in phase_win_indices[ph]
    }
    preserved_disang_bytes: dict[tuple[str, int], bytes] = {}

    if outdir.is_dir():
        win_dir_re = re.compile(r"^w(\d+)$")
        check_targets = {(ph, w) for ph in phases for w in phase_win_indices[ph]}
        for ph in ("gas", "water"):
            ph_dir = outdir / ph
            if not ph_dir.is_dir():
                continue
            ph_n_max = len(full_centers_by_phase[ph])
            for child in ph_dir.iterdir():
                if child.is_dir():
                    m_w = win_dir_re.match(child.name)
                    if m_w:
                        w_idx = int(m_w.group(1))
                        if 0 <= w_idx < ph_n_max:
                            check_targets.add((ph, w_idx))

        reprepare_conflicts = []
        for ph, w_idx in sorted(check_targets):
            wdir_chk = outdir / ph / f"w{w_idx:02d}"
            if not wdir_chk.is_dir():
                continue
            done_files = []
            for marker_name in ("min_done.json", "eq_done.json"):
                marker_p = wdir_chk / marker_name
                if marker_p.is_file():
                    done_files.append(marker_p)
            done_files.extend(sorted(p for p in wdir_chk.glob("part*_done.json") if p.is_file()))

            disang_txt = (
                rendered_disang[(ph, w_idx)][0]
                if (ph, w_idx) in rendered_disang
                else _render_window_disang(ph, w_idx)[0]
            )
            lf_bytes = disang_txt.encode("utf-8")
            lf_sha = hashlib.sha256(lf_bytes).hexdigest()
            existing_disang = wdir_chk / "disang.rst"

            # Preserve exact on-disk bytes (e.g. legacy CRLF on Windows) when semantically identical,
            # so resuming an existing run keeps its original disang_sha256 intact.
            expected_sha = lf_sha
            if existing_disang.is_file():
                existing_bytes = existing_disang.read_bytes()
                existing_sha = hashlib.sha256(existing_bytes).hexdigest()
                if existing_bytes.replace(b"\r\n", b"\n") == lf_bytes:
                    preserved_disang_bytes[(ph, w_idx)] = existing_bytes
                    expected_sha = existing_sha
                elif done_files:
                    reprepare_conflicts.append(
                        f"{ph}/w{w_idx:02d}: existing disang.rst ({existing_sha[:12]}...) != "
                        f"newly rendered disang.rst ({lf_sha[:12]}...)"
                    )

            if not done_files:
                continue

            for done_p in done_files:
                try:
                    done_data = json.loads(done_p.read_text(encoding="utf-8"))
                except Exception as exc:
                    reprepare_conflicts.append(
                        f"{ph}/w{w_idx:02d}/{done_p.name}: unreadable completion marker ({exc})"
                    )
                    continue
                if not isinstance(done_data, dict):
                    reprepare_conflicts.append(
                        f"{ph}/w{w_idx:02d}/{done_p.name}: completion marker is not a JSON object"
                    )
                    continue
                rec_sha = done_data.get("disang_sha256")
                if not rec_sha:
                    reprepare_conflicts.append(
                        f"{ph}/w{w_idx:02d}/{done_p.name}: missing disang_sha256 (unknown provenance; "
                        "cannot verify existing min/eq/part restart matches current disang.rst)"
                    )
                elif str(rec_sha) != expected_sha:
                    reprepare_conflicts.append(
                        f"{ph}/w{w_idx:02d}/{done_p.name}: recorded disang_sha256={str(rec_sha)[:12]}... "
                        f"!= expected disang.rst ({expected_sha[:12]}...)"
                    )

        if reprepare_conflicts:
            raise ValueError(
                "Refusing to re-prepare existing run directory with modified or unverifiable "
                "restraint/wall provenance while completed min/eq/production part(s) exist ("
                + "; ".join(reprepare_conflicts)
                + "). Use a fresh --outdir and --run-id when changing the sampling Hamiltonian/restraints."
            )

    outdir.mkdir(parents=True, exist_ok=True)

    # Copy rc.json verbatim into <outdir>/rc.json
    dst_rc = outdir / "rc.json"
    if rc_path.resolve() != dst_rc.resolve():
        shutil.copy2(rc_path, dst_rc)
    rc_sha256 = sha256_file(dst_rc)

    # Copy d_orca_capture.py into <outdir>/d_orca_capture.py for self-contained portability
    src_capture = Path(__file__).resolve().parent / "d_orca_capture.py"
    dst_capture = outdir / "d_orca_capture.py"
    if src_capture.is_file() and src_capture.resolve() != dst_capture.resolve():
        shutil.copy2(src_capture, dst_capture)
        dst_capture.chmod(dst_capture.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    # Keep the loader with the gas plugin, including when a model is supplied at runtime.
    helper = src_capture.with_name("c_mace_weights.py")
    dest_helper = outdir / helper.name
    if helper.resolve() != dest_helper.resolve() and (helper.is_file() or weights is not None):
        shutil.copyfile(helper, dest_helper)

    mace_sha256 = sha256_file(mace_model_path) if mace_model_path.is_file() else None
    if weights is not None:
        # The descriptor digest identifies both constructor settings and the validated archive digest.
        model_dir = outdir / "mace_weights" / mace_sha256
        model_dir.mkdir(parents=True, exist_ok=True)
        for name in (mace_model_path.name, weights["file"]):
            source, target = mace_model_path.with_name(name), model_dir / name
            if source.resolve() != target.resolve():
                shutil.copyfile(source, target)
        mace_model_path = model_dir / mace_model_path.name
        verify_descriptor(mace_model_path)
        if sha256_file(mace_model_path) != mace_sha256:
            raise ValueError("Stage C descriptor changed while staging gas weights")
    emle_info = _resolve_emle_model_info(args.emle_model)

    # Write shared runner script
    _write_executable(outdir / "run_window.sh", RUN_WINDOW_SH)

    ntpr = args.ntpr if args.ntpr is not None else max(1, min(100, args.prod_steps))
    ntwr = args.ntwr if args.ntwr is not None else max(1, min(1000, args.prod_steps))

    for phase in phases:
        prmtop_src = Path(args.gas_prmtop if phase == "gas" else args.water_prmtop)
        default_rst7 = Path(args.gas_rst7 if phase == "gas" else args.water_rst7)
        centers = phase_grid_centers[phase]

        for w in phase_win_indices[phase]:
            win_tag = f"w{w:02d}"
            wdir = outdir / phase / win_tag
            wdir.mkdir(parents=True, exist_ok=True)
            rc0 = float(centers[w])

            rst7_src = init_rst7_map[(phase, w)] if init_dir is not None else default_rst7

            disang_text, wall_r3, wall_r4 = rendered_disang[(phase, w)]
            disang_bytes = preserved_disang_bytes.get((phase, w), disang_text.encode("utf-8"))
            (wdir / "disang.rst").write_bytes(disang_bytes)
            (wdir / "orc_job.tpl").write_text("! EnGrad\n", encoding="utf-8")
            (wdir / "min.in").write_text(
                format_min_in(phase, rc_info["residue_name"], args.min_steps, args.cut, args.qmcut),
                encoding="utf-8",
            )
            if args.min_steps > 0 and args.min_polish_steps > 0:
                (wdir / "min_sd.in").write_text(
                    format_min_in(phase, rc_info["residue_name"], args.min_polish_steps, args.cut, args.qmcut,
                                  steepest_descent=True),
                    encoding="utf-8",
                )
            # Collision-free seeds: base + 10000 * part + window_id (part=0 for eq, part>=1 for prod)
            eq_seed = args.seed + w
            prod_seed = args.seed + 10000 + w
            (wdir / "eq.in").write_text(
                format_md_in(
                    title=f"Stage D {phase} {win_tag} equilibration (RC0={rc0:.2f} A)",
                    phase=phase,
                    residue_name=rc_info["residue_name"],
                    nstlim=args.eq_steps,
                    dt_ps=args.dt,
                    temperature_k=rc_info["temperature_K"],
                    gamma_ln=args.gamma_ln,
                    ig=eq_seed,
                    dumpave_stride=args.dumpave_stride,
                    dumpave_file="rc_eq.dat",
                    ntpr=min(ntpr, max(1, args.eq_steps)) if args.eq_steps > 0 else 10,
                    ntwr=min(ntwr, max(1, args.eq_steps)) if args.eq_steps > 0 else 10,
                    ntwx=0,
                    cut=args.cut,
                    qmcut=args.qmcut,
                    ensemble_md=args.ensemble_md,
                    restart=False,
                ),
                encoding="utf-8",
            )
            (wdir / "prod.in").write_text(
                format_md_in(
                    title=f"Stage D {phase} {win_tag} production (RC0={rc0:.2f} A)",
                    phase=phase,
                    residue_name=rc_info["residue_name"],
                    nstlim=args.prod_steps,
                    dt_ps=args.dt,
                    temperature_k=rc_info["temperature_K"],
                    gamma_ln=args.gamma_ln,
                    ig=prod_seed,
                    dumpave_stride=args.dumpave_stride,
                    dumpave_file="rc_prod.dat",
                    ntpr=ntpr,
                    ntwr=ntwr,
                    ntwx=args.ntwx,
                    cut=args.cut,
                    qmcut=args.qmcut,
                    ensemble_md=args.ensemble_md,
                    restart=False,
                ),
                encoding="utf-8",
            )
            (wdir / "prod_restart.in").write_text(
                format_md_in(
                    title=f"Stage D {phase} {win_tag} production restart (RC0={rc0:.2f} A)",
                    phase=phase,
                    residue_name=rc_info["residue_name"],
                    nstlim=args.prod_steps,
                    dt_ps=args.dt,
                    temperature_k=rc_info["temperature_K"],
                    gamma_ln=args.gamma_ln,
                    ig=prod_seed,
                    dumpave_stride=args.dumpave_stride,
                    dumpave_file="rc_prod.dat",
                    ntpr=ntpr,
                    ntwr=ntwr,
                    ntwx=args.ntwx,
                    cut=args.cut,
                    qmcut=args.qmcut,
                    ensemble_md=args.ensemble_md,
                    restart=True,
                ),
                encoding="utf-8",
            )

            mace_ref = (Path(os.path.relpath(mace_model_path, wdir)).as_posix() if weights is not None
                        else _relative_or_given(mace_model_path, wdir))
            emle_ref = _relative_or_given(Path(args.emle_model), wdir) if args.emle_model else None
            (wdir / "emle_config.yaml").write_text(
                format_emle_config(
                    mace_model_ref=mace_ref,
                    device=args.device,
                    phase=phase,
                    emle_model_ref=emle_ref,
                    energy_frequency=args.energy_frequency,
                ),
                encoding="utf-8",
            )
            _write_executable(wdir / "run_window.sh", _window_launcher_sh(phase, win_tag))

            wmeta = {
                "run_id": args.run_id,
                "phase": phase,
                "mace_energy_origin": ("elemental_offsets_excluded" if phase == "water" else "total_with_elemental_offsets"),
                **({"embedding_field_convention": f"sander_atomwise_{args.qmcut:g}A"} if phase == "water" else {}),
                "window_id": w,
                "window_tag": win_tag,
                "grid_mode": phase_grid_mode[phase],
                "rc0_A": rc0,
                "k_amber": rc_info["k_amber"],
                "k_harmonic": rc_info["k_harmonic"],
                "temperature_K": rc_info["temperature_K"],
                "dt_ps": args.dt,
                "min_steps": args.min_steps,
                "min_polish_steps": args.min_polish_steps,
                "eq_steps": args.eq_steps,
                "prod_steps": args.prod_steps,
                "dumpave_stride": args.dumpave_stride,
                "capture_stride": args.capture_stride,
                "ntwx": args.ntwx,
                "ensemble_md": args.ensemble_md if phase == "water" else "nvt_gas",
                "base_seed": args.seed,
                "mace_model": mace_ref,
                "device": args.device,
                "dtype": args.dtype,
                "prmtop": _relative_or_given(prmtop_src, wdir),
                "init_rst7": _relative_or_given(rst7_src, wdir),
                "sum_wall_enabled": sum_wall_enabled,
                "sum_wall_r3_A": round(wall_r3, 6) if sum_wall_enabled else None,
                "sum_wall_r4_A": round(wall_r4, 6) if sum_wall_enabled else None,
                "sum_wall_k_amber": float(args.sum_wall_k) if sum_wall_enabled else None,
            }
            (wdir / "window_meta.json").write_text(
                json.dumps(wmeta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )

    sum_wall_r3_by_phase = (
        {
            ph: [
                round(compute_sum_wall_bounds(float(c), args.sum_wall_margin, args.sum_wall_width)[0], 6)
                for c in phase_grid_centers[ph]
            ]
            for ph in phases
        }
        if sum_wall_enabled
        else None
    )
    n_windows_by_phase = {ph: int(len(phase_grid_centers[ph])) for ph in phases}
    windows_prepared_by_phase = {ph: list(phase_win_indices[ph]) for ph in phases}
    grid_mode_by_phase = {ph: phase_grid_mode[ph] for ph in phases}
    same_grid = (
        len({n_windows_by_phase[ph] for ph in phases}) == 1
        and len({grid_mode_by_phase[ph] for ph in phases}) == 1
    )
    same_prepared = len({tuple(windows_prepared_by_phase[ph]) for ph in phases}) == 1
    first_phase = phases[0]
    sum_wall_r3_per_window = (
        sum_wall_r3_by_phase[first_phase] if (sum_wall_enabled and same_grid) else None
    )
    manifest = {
        "schema": "stage_d_run_manifest_v1",
        "run_id": args.run_id,
        "phase": args.phase,
        "phases": phases,
        "grid_mode": grid_mode_by_phase[first_phase] if len(set(grid_mode_by_phase.values())) == 1 else "mixed",
        "grid_mode_by_phase": grid_mode_by_phase,
        "rc_json": "rc.json",
        "rc_json_sha256": rc_sha256,
        "temperature_K": rc_info["temperature_K"],
        "k_amber": rc_info["k_amber"],
        "k_harmonic": rc_info["k_harmonic"],
        "amber_disang": {"iat": rc_info["iat"], "rstwt": rc_info["rstwt"]},
        "sum_wall_enabled": sum_wall_enabled,
        "sum_wall_margin_A": float(args.sum_wall_margin) if sum_wall_enabled else None,
        "sum_wall_k_amber": float(args.sum_wall_k) if sum_wall_enabled else None,
        "sum_wall_width_A": float(args.sum_wall_width) if sum_wall_enabled else None,
        "sum_wall_r3_per_window": sum_wall_r3_per_window,
        "sum_wall_r3_by_phase": sum_wall_r3_by_phase,
        "n_windows_total": n_windows_by_phase[first_phase] if same_grid else None,
        "n_windows_by_phase": n_windows_by_phase,
        "windows_prepared": windows_prepared_by_phase[first_phase] if same_prepared else None,
        "windows_prepared_by_phase": windows_prepared_by_phase,
        "mace_model": _portable_label(args.mace_model),
        "mace_model_commit": args.mace_commit,
        "mace_model_sha256": mace_sha256,
        "mace_energy_origin_by_phase": {phase: ("elemental_offsets_excluded" if phase == "water" else
                                               "total_with_elemental_offsets") for phase in phases},
        **({"embedding_field_convention": f"sander_atomwise_{args.qmcut:g}A"} if "water" in phases else {}),
        **({"mace_weights_sha256": weights["sha256"]} if weights is not None else {}),
        "emle_model": emle_info["name"],
        "emle_model_sha256": emle_info["sha256"],
        "device": args.device,
        "dtype": args.dtype,
        "ensemble_md": args.ensemble_md,
        "md_settings": {
            "dt_ps": args.dt,
            "gamma_ln_ps_inv": args.gamma_ln,
            "cut_A": args.cut,
            "qmcut_A": args.qmcut,
            "min_steps": args.min_steps,
            "min_polish_steps": args.min_polish_steps,
            "eq_steps": args.eq_steps,
            "prod_steps": args.prod_steps,
            "dumpave_stride": args.dumpave_stride,
            "capture_stride": args.capture_stride,
            "ntwx": args.ntwx,
            "seed": args.seed,
        },
        "box_qmcut_check": box_check,
        "software_versions": _collect_software_versions(),
    }
    (outdir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Prepare Stage D ML/MM umbrella sampling inputs.")
    p.add_argument("--rc-json", default=str(DEFAULT_RC_JSON), help="Path to Stage A system/rc.json")
    p.add_argument("--outdir", required=True, help="Output run directory")
    p.add_argument("--phase", choices=("gas", "water", "both"), default="both")
    p.add_argument(
        "--windows",
        default="all",
        help="0-based window subset: 'all' (phase base + extension), 'base' (0..45), 'extension' (phase extension IDs), or explicit IDs/ranges (e.g. '4', '0-45', '46-65', '0,46')",
    )
    p.add_argument("--run-id", required=True, help="Stage D run identifier (e.g. 'd1_prod')")
    p.add_argument("--mace-model", default="models/stage-c.model",
                   help="MACE model or weights.json descriptor and adjacent state_dict.npz for emle-server")
    p.add_argument("--mace-commit", default="unknown", help="Git commit SHA of the MACE model")
    p.add_argument("--emle-model", default=None, help="Optional custom EMLE .mat model path")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--dtype", choices=("float32", "float64"), default="float32",
                   help="Recorded inference dtype (note: emle-server MACEEMLE runs in float32)")
    p.add_argument("--ensemble-md", choices=("nvt", "npt"), default="nvt",
                   help="Water MD ensemble: NVT only (ntb=1, ntp=0); 'npt' is explicitly rejected due to Amber MC barostat EXTERN calls")
    p.add_argument("--min-steps", type=int, default=200)
    p.add_argument("--min-polish-steps", type=int, default=50,
                   help="Steepest-descent (ntmin=2) polish after the CG minimisation, so it cannot end "
                        "on an uphill line-search point (#122; 0 = off)")
    p.add_argument("--eq-steps", type=int, default=5000)
    p.add_argument("--prod-steps", type=int, default=20000)
    p.add_argument("--dt", type=float, default=0.001, help="MD timestep in ps (default 0.001 = 1 fs)")
    p.add_argument("--gamma-ln", type=float, default=2.0, help="Langevin collision frequency in ps^-1")
    p.add_argument("--cut", type=float, default=10.0, help="Water MM nonbonded cutoff in A")
    p.add_argument("--qmcut", type=float, default=12.0, help="Water QM/MM electrostatic cutoff in A")
    p.add_argument("--dumpave-stride", type=int, default=10, help="DUMPAVE output stride in steps")
    p.add_argument("--capture-stride", type=int, default=50, help="Lossless snapshot capture stride in steps")
    p.add_argument("--ntwx", type=int, default=100, help="NetCDF trajectory write stride in steps")
    p.add_argument("--ntpr", type=int, default=None, help="Energy log stride in steps")
    p.add_argument("--ntwr", type=int, default=None, help="Restart write stride in steps")
    p.add_argument("--energy-frequency", type=int, default=1, help="emle-server energy_frequency")
    p.add_argument("--seed", type=int, default=2026, help="Base RNG seed for deterministic per-window ig")
    p.add_argument("--gas-prmtop", default=str(DEFAULT_GAS_PRMTOP))
    p.add_argument("--gas-rst7", default=str(DEFAULT_GAS_RST7))
    p.add_argument("--water-prmtop", default=str(DEFAULT_WATER_PRMTOP))
    p.add_argument("--water-rst7", default=str(DEFAULT_WATER_RST7))
    p.add_argument("--init-dir", default=None, help="Optional per-window Stage B1 .rst7 seed directory")
    p.add_argument("--strict-box", action="store_true",
                   help="Enforce periodic-box qmcut check (enabled by default; retained for CLI compatibility)")
    p.add_argument("--allow-small-box", action="store_true",
                   help="Warn instead of failing if water box violates sander QM_CHECK_PERIODIC (for legacy 12 A box tests only)")
    p.add_argument("--sum-wall-margin", type=float, default=DEFAULT_SUM_WALL_MARGIN_A,
                   help="Flat-bottom upper wall margin on s = d(O3-C4)+d(C1-C6): r3 = |RC0| + margin (default 5.6 A)")
    p.add_argument("--sum-wall-k", type=float, default=DEFAULT_SUM_WALL_K_AMBER,
                   help="Amber rk3 force constant for upper sum wall in kcal/(mol*A^2) (default 50.0)")
    p.add_argument("--sum-wall-width", type=float, default=DEFAULT_SUM_WALL_WIDTH_A,
                   help="Quadratic-to-linear transition width in A: r4 = r3 + width (default 1.0)")
    p.add_argument("--no-sum-wall", action="store_true",
                   help="Disable the flat-bottom upper wall on s = d(O3-C4)+d(C1-C6) (emit single RC &rst block only)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        manifest = prepare(args)
    except (ValueError, make_stage_e_input.InputError, FileNotFoundError) as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 1
    if manifest["windows_prepared"] is not None:
        win_summary = f"{len(manifest['windows_prepared'])} window(s)"
    else:
        win_summary = (
            ", ".join(f"{ph}={len(ws)}" for ph, ws in manifest["windows_prepared_by_phase"].items())
            + " window(s)"
        )
    print(
        f"Prepared Stage D run '{manifest['run_id']}' ({manifest['phase']}): "
        f"{win_summary}, T={manifest['temperature_K']} K, "
        f"k_amber={manifest['k_amber']} kcal/(mol*A^2)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
