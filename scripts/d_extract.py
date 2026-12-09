#!/usr/bin/env python3
"""Stage D: extract ML/MM PMF inputs and unbiased decorrelated snapshots for Stage B2/C/E.

Reads a Stage D run directory (``rc.json``, ``run_manifest.json``, per-window
``rc_prod*.dat`` DUMPAVE logs, and lossless ``snapshots/`` captured by
``d_orca_capture.py``).

Produces:
  1. ``<phase>_ml_full.npz``   — all post-equilibration DUMPAVE frames (for central WHAM).
  2. ``<phase>_ml_decorr.npz`` — decorrelated (>= 2*tau) DUMPAVE subset (for WHAM bootstrap).
  3. Quick WHAM diagnostic with explicit reactant-minimum edge warning.
  4. Unbiased uniform random subsampled Stage B2 inputs (``frames.extxyz`` +
     ``frames_pc.npz`` for water) and ``extraction_manifest.json`` with exact
     post-serialization ``snapshot_sha256`` digests.
     In ``--selection active`` mode, writes strictly to separate ``active_frames.extxyz``,
     ``active_frames_pc.npz``, and ``active_manifest.json`` files so Stage E
     ``--selection random`` never ingests active-learning frames.

Requires numpy, scipy, and Python stdlib only.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import sys
from importlib import metadata
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b2_io  # noqa: E402
import d_prepare  # noqa: E402
import make_stage_e_input  # noqa: E402
import pmf  # noqa: E402


_PART_DUMP_RE = re.compile(r"^rc_prod_part(\d+)\.dat$")
_PART_RST_RE = re.compile(r"^prod_part(\d+)\.rst7$")
_PART_DONE_RE = re.compile(r"^part(\d+)_done\.json$")
_PART_DIR_RE = re.compile(r"^part(\d+)$")
_WIN_DIR_RE = re.compile(r"^w(\d+)$")
_STEP_DIR_RE = re.compile(r"^step_(\d+)$")
_STEP_TMP_RE = re.compile(r"^step_(\d+)\.tmp$")
_XYZFILE_RE = re.compile(r"^\s*\*\s*xyzfile\s+\S+\s+\S+\s+(\S+)", re.IGNORECASE)
_XYZ_INLINE_RE = re.compile(r"^\s*\*\s*xyz\s+\S+\s+\S+", re.IGNORECASE)
_PC_RE = re.compile(r'^\s*%pointcharges\s+"?([^"\s]+)"?', re.IGNORECASE)

NETCDF_MAGIC = (b"CDF\x01", b"CDF\x02")
DEFAULT_MAX_MIN_BOND_A = 3.0
DEFAULT_WARN_MIN_BOND_A = 2.5
DEFAULT_WALL_CROSS_BIAS_CUTOFF_KCAL = 50.0
DEFAULT_WALL_BOLTZMANN_TOL = 1e-8
DEFAULT_NEIGHBOR_OVERLAP_BIN_A = 0.02
DEFAULT_MIN_NEIGHBOR_OVERLAP = 0.03
# Whole-molecule topology gate (#102 guard 4): every H keeps the heavy atom it has in the
# stage A reactant, no H is farther than DEFAULT_MAX_XH_A from any heavy atom, and no two
# heavy atoms are closer than DEFAULT_MIN_HEAVY_PAIR_A.
DEFAULT_TOPOLOGY_REF = Path(__file__).resolve().parents[1] / "system" / "reactant.xyz"
DEFAULT_MAX_XH_A = 1.6
DEFAULT_MIN_HEAVY_PAIR_A = 1.0
# Heavy-atom bonds of the reference (pairs closer than REFERENCE_BOND_CUTOFF_A) other than the two
# reactive bonds must stay below DEFAULT_MAX_BOND_RATIO x their reference length (r3 w32, #107).
REFERENCE_BOND_CUTOFF_A = 1.75
DEFAULT_MAX_BOND_RATIO = 1.35
R_KCAL_MOL_K = 0.00198720425864083


def eval_amber_upper_wall_kcal(
    s_arr: np.ndarray,
    r3_arr: np.ndarray,
    k_amber: float,
    width_a: float,
) -> np.ndarray:
    """Evaluate Amber's flat-bottom upper wall E(s) in kcal/mol.

    Matches Amber DISANG ``r3 = r3``, ``r4 = r3 + width``, ``rk3 = k_amber``:
      - ``s <= r3``: ``0``
      - ``r3 < s <= r4``: ``k_amber * (s - r3)^2``
      - ``s > r4``: ``k_amber * width * (2 * (s - r3) - width)`` (C1 linear tail)
    """
    excess = np.maximum(np.asarray(s_arr, dtype=np.float64) - np.asarray(r3_arr, dtype=np.float64), 0.0)
    k_val = float(k_amber)
    w_val = float(width_a)
    if k_val <= 0.0:
        return np.zeros_like(excess, dtype=np.float64)
    if w_val > 0.0:
        return np.where(excess <= w_val, k_val * (excess ** 2), k_val * w_val * (2.0 * excess - w_val))
    return k_val * (excess ** 2)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def integrated_autocorrelation_samples(series: np.ndarray) -> float:
    """Sokal / Geyer initial-positive-sequence integrated autocorrelation time in sample units.

    Returns ``tau_int >= 0.5`` such that the statistical inefficiency is
    ``g = 2 * tau_int = 1 + 2 * sum_{k=1}^{K} rho(k) >= 1.0``, and
    ``ceil(2 * tau_int) = ceil(g) >= 1`` is the decorrelation stride in samples.
    """
    x = np.asarray(series, dtype=float)
    n = len(x)
    if n < 4:
        return 0.5
    x = x - np.mean(x)
    var = float(np.dot(x, x))
    if not np.isfinite(var) or var <= 1e-30:
        return 0.5

    # Unbiased-ish FFT autocorrelation normalized by var at lag 0
    nfft = 1 << (2 * n - 1).bit_length()
    fx = np.fft.rfft(x, n=nfft)
    acf = np.fft.irfft(fx * np.conjugate(fx), n=nfft)[:n]
    # Divide by (n - k) for unbiased lag-k covariance, normalized by lag 0
    counts = np.arange(n, 0, -1, dtype=float)
    cov = acf / counts
    if cov[0] <= 0:
        return 0.5
    rho = cov / cov[0]

    # Geyer initial positive sequence (sum pairs rho[2m] + rho[2m+1] while > 0, up to lag n//2)
    max_lag = max(2, n // 2)
    s = 0.0
    m = 0
    while 2 * m + 1 < max_lag:
        k0 = 2 * m
        k1 = 2 * m + 1
        pair = float(rho[k0]) + float(rho[k1])
        if m > 0 and pair <= 0.0:
            break
        if m == 0:
            # k0 == 0 is rho[0] = 1.0; only add rho[1] to the 2*sum_{k>=1} term
            if float(rho[1]) <= 0.0:
                break
            s += float(rho[1])
        else:
            s += pair
        m += 1

    g = max(1.0, 1.0 + 2.0 * s)
    return 0.5 * g


def parse_dumpave_file(path: Path):
    """Read a sander DUMPAVE file -> ``(local_steps (M,), rc (M,), s (M,) or None)``.

    Supports both legacy 2-column (``step rc``) and wall-enabled 3-column
    (``step rc s``, where ``s = d(O3-C4) + d(C1-C6)``) DUMPAVE files.
    Drops sander's duplicate initial step-0 evaluation when ``irest=0`` writes
    two consecutive leading rows with ``step == 0``.
    Raises ``ValueError`` on non-finite values or inconsistent column counts.
    """
    steps, rcs, s_vals = [], [], []
    has_s = None
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line_no, line in enumerate(fh, start=1):
            txt = line.strip()
            if not txt or txt.startswith("#"):
                continue
            toks = txt.split()
            if len(toks) < 2:
                continue
            try:
                st = int(float(toks[0]))
                val = float(toks[1])
            except ValueError:
                continue
            if not math.isfinite(val):
                raise ValueError(f"{path}:{line_no}: non-finite RC value {toks[1]!r}")
            row_has_s = len(toks) >= 3
            s_val = None
            if row_has_s:
                try:
                    s_val = float(toks[2])
                except ValueError as exc:
                    raise ValueError(f"{path}:{line_no}: malformed 3rd DUMPAVE column {toks[2]!r}") from exc
                if not math.isfinite(s_val):
                    raise ValueError(f"{path}:{line_no}: non-finite sum-coordinate s value {toks[2]!r}")
            if has_s is None:
                has_s = row_has_s
            elif row_has_s != has_s:
                raise ValueError(
                    f"{path}:{line_no}: inconsistent DUMPAVE column count "
                    f"(expected {3 if has_s else 2} columns, got {len(toks)})"
                )
            steps.append(st)
            rcs.append(val)
            if has_s:
                s_vals.append(s_val)
    if len(steps) >= 2 and steps[0] == 0 and steps[1] == 0:
        steps = steps[1:]
        rcs = rcs[1:]
        if has_s:
            s_vals = s_vals[1:]
    s_arr = np.asarray(s_vals, dtype=np.float64) if has_s else None
    return np.asarray(steps, dtype=np.int64), np.asarray(rcs, dtype=np.float64), s_arr


def _is_int(val) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def load_window_dumpave(
    wdir: Path,
    ensemble: str = "production",
    default_dt_ps: float = 0.001,
    default_prod_steps: int = 0,
    default_dumpave_stride: int = 1,
    expect_sum_col: bool = False,
):
    """Load and validate all production DUMPAVE files for one window in part order.

    In ``production`` mode, every production part present in ``wdir`` (via
    ``rc_prod_partNN.dat``, ``prod_partNN.rst7``, ``partNN_done.json``, or
    ``snapshots/partNN/``) MUST have a valid completed ``partNN_done.json``
    (``status == "completed"``, ``final_nstep == expected_nsteps``, contiguous
    part numbering starting at 1, contiguous step chain starting at 0, and
    DUMPAVE coverage consistent with ``expected_nsteps``). Any violation raises
    ``ValueError``. In ``diagnostic`` mode, invalid/incomplete parts are recorded
    in ``incomplete_parts`` and skipped cleanly.
    """
    meta_path = wdir / "window_meta.json"
    wmeta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    dt_ps = float(wmeta.get("dt_ps", default_dt_ps))
    wmeta_dump_stride = max(1, int(wmeta.get("dumpave_stride", default_dumpave_stride)))

    discovered_parts = set()
    for p in wdir.iterdir():
        if p.is_file():
            for rx in (_PART_DUMP_RE, _PART_RST_RE, _PART_DONE_RE):
                m = rx.match(p.name)
                if m:
                    discovered_parts.add(int(m.group(1)))
    snap_root = wdir / "snapshots"
    if snap_root.is_dir():
        for child in snap_root.iterdir():
            if child.is_dir():
                m = _PART_DIR_RE.match(child.name)
                if m:
                    discovered_parts.add(int(m.group(1)))

    incomplete_parts = []
    accepted_parts = []

    if not discovered_parts and (wdir / "rc_prod.dat").is_file():
        reason = "legacy rc_prod.dat present without completed part01_done.json"
        if ensemble == "production":
            raise ValueError(f"{wdir.name}: {reason}")
        incomplete_parts.append({"part": 1, "reason": reason})

    all_parts, all_local, all_global, all_rc, all_s = [], [], [], [], []
    seen_has_s = None
    expected_part_idx = 1
    expected_start_step = 0

    for part_idx in sorted(discovered_parts):
        tag = f"{part_idx:02d}"
        done_path = wdir / f"part{tag}_done.json"
        dump_path = wdir / f"rc_prod_part{tag}.dat"
        reason = None
        done = None
        lsteps = None
        rcs = None
        s_vals = None

        if not done_path.is_file():
            reason = f"missing completion marker {done_path.name}"
        else:
            try:
                done = json.loads(done_path.read_text(encoding="utf-8"))
                if not isinstance(done, dict):
                    reason = f"{done_path.name} is not a JSON object"
            except Exception as exc:
                reason = f"invalid JSON in {done_path.name}: {exc}"

        if reason is None:
            if done.get("status") != "completed":
                reason = f"{done_path.name} status={done.get('status')!r} != 'completed'"
            elif "part" in done and done.get("part") != part_idx:
                reason = f"{done_path.name} part={done.get('part')!r} != {part_idx}"
            else:
                expected_nsteps = done.get("expected_nsteps")
                final_nstep = done.get("final_nstep")
                start_step = done.get("start_step")
                end_step = done.get("end_step")
                if not _is_int(expected_nsteps) or expected_nsteps <= 0:
                    reason = f"{done_path.name} invalid expected_nsteps={expected_nsteps!r}"
                elif not _is_int(final_nstep) or final_nstep != expected_nsteps:
                    reason = (
                        f"{done_path.name} final_nstep={final_nstep!r} != "
                        f"expected_nsteps={expected_nsteps!r}"
                    )
                elif not _is_int(start_step) or start_step < 0:
                    reason = f"{done_path.name} invalid start_step={start_step!r}"
                elif not _is_int(end_step) or end_step != start_step + final_nstep:
                    reason = (
                        f"{done_path.name} end_step={end_step!r} != "
                        f"start_step + final_nstep ({start_step + final_nstep})"
                    )

        if reason is None:
            if not dump_path.is_file():
                reason = f"missing DUMPAVE file {dump_path.name}"
            else:
                try:
                    lsteps, rcs, s_vals = parse_dumpave_file(dump_path)
                except ValueError as exc:
                    reason = str(exc)
                    lsteps = np.zeros(0, dtype=np.int64)
                if reason is None and len(lsteps) == 0:
                    reason = f"empty DUMPAVE file {dump_path.name}"
                elif reason is None and expect_sum_col and s_vals is None:
                    reason = (
                        f"{dump_path.name} has only 2 columns (step rc); expected 3-column "
                        "DUMPAVE (step rc s) because sum_wall_enabled=True"
                    )
                elif reason is None and seen_has_s is not None and (s_vals is not None) != seen_has_s:
                    reason = (
                        f"{dump_path.name} has {3 if s_vals is not None else 2} columns, "
                        f"inconsistent with previous part(s) ({3 if seen_has_s else 2} columns)"
                    )
                elif reason is None:
                    min_local = int(np.min(lsteps))
                    max_local = int(np.max(lsteps))
                    last_local = int(lsteps[-1])
                    diffs = np.diff(lsteps)
                    pos_diffs = diffs[diffs > 0]
                    obs_stride = int(np.median(pos_diffs)) if len(pos_diffs) > 0 else wmeta_dump_stride
                    eff_stride = max(1, wmeta_dump_stride, obs_stride)
                    if min_local < 0:
                        reason = f"{dump_path.name} contains negative local step {min_local}"
                    elif max_local > expected_nsteps:
                        reason = (
                            f"{dump_path.name} max local step {max_local} exceeds "
                            f"expected_nsteps={expected_nsteps} in {done_path.name}"
                        )
                    elif last_local < expected_nsteps - eff_stride:
                        reason = (
                            f"{dump_path.name} ends at local step {last_local}, short of "
                            f"expected_nsteps - dumpave_stride = {expected_nsteps - eff_stride}"
                        )

        if reason is None:
            if part_idx != expected_part_idx:
                reason = (
                    f"non-contiguous part numbering: expected part{expected_part_idx:02d}, "
                    f"found part{tag}"
                )
            elif start_step != expected_start_step:
                reason = (
                    f"non-contiguous step chain: part{tag} start_step={start_step} != "
                    f"expected {expected_start_step}"
                )

        if reason is not None:
            if ensemble == "production":
                raise ValueError(f"{wdir.name} part{tag}: {reason}")
            incomplete_parts.append({"part": part_idx, "reason": reason})
            continue

        gsteps = start_step + lsteps
        all_parts.append(np.full(len(lsteps), part_idx, dtype=np.int64))
        all_local.append(lsteps)
        all_global.append(gsteps)
        all_rc.append(rcs)
        if seen_has_s is None:
            seen_has_s = s_vals is not None
        if s_vals is not None:
            all_s.append(s_vals)
        accepted_parts.append(
            {
                "part": part_idx,
                "start_step": int(start_step),
                "expected_nsteps": int(expected_nsteps),
                "final_nstep": int(final_nstep),
                "end_step": int(end_step),
                "done": done,
            }
        )
        expected_part_idx = part_idx + 1
        expected_start_step = int(end_step)

    if not all_rc:
        return {
            "part": np.zeros(0, dtype=np.int64),
            "local_step": np.zeros(0, dtype=np.int64),
            "global_step": np.zeros(0, dtype=np.int64),
            "time_ps": np.zeros(0, dtype=float),
            "rc": np.zeros(0, dtype=float),
            "s": None,
            "dt_ps": dt_ps,
            "dump_stride_steps": wmeta_dump_stride,
            "accepted_parts": accepted_parts,
            "incomplete_parts": incomplete_parts,
        }

    parts = np.concatenate(all_parts)
    local_steps = np.concatenate(all_local)
    global_steps = np.concatenate(all_global)
    rc_vals = np.concatenate(all_rc)
    s_all = np.concatenate(all_s) if all_s else None
    order = np.argsort(global_steps, kind="mergesort")
    parts = parts[order]
    local_steps = local_steps[order]
    global_steps = global_steps[order]
    rc_vals = rc_vals[order]
    if s_all is not None:
        s_all = s_all[order]

    diffs = np.diff(global_steps)
    pos_diffs = diffs[diffs > 0]
    dump_stride = int(np.median(pos_diffs)) if len(pos_diffs) > 0 else wmeta_dump_stride
    return {
        "part": parts,
        "local_step": local_steps,
        "global_step": global_steps,
        "time_ps": global_steps * dt_ps,
        "rc": rc_vals,
        "s": s_all,
        "dt_ps": dt_ps,
        "dump_stride_steps": max(1, dump_stride),
        "accepted_parts": accepted_parts,
        "incomplete_parts": incomplete_parts,
    }


def _read_xyz_file(path: Path):
    lines = path.read_text(encoding="utf-8").splitlines()
    n = int(lines[0].strip())
    symbols, coords = [], []
    for line in lines[2 : 2 + n]:
        toks = line.split()
        symbols.append(toks[0])
        coords.append([float(toks[1]), float(toks[2]), float(toks[3])])
    return symbols, np.asarray(coords, dtype=float)


def _read_qm_from_snapshot(step_dir: Path):
    """Losslessly read QM symbols and positions (Angstrom) from a captured step directory."""
    inp_path = step_dir / "orc_job.inp"
    xyz_name = None
    pc_name = None
    inp_lines = []
    if inp_path.is_file():
        inp_lines = inp_path.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in inp_lines:
            m_xyz = _XYZFILE_RE.match(line)
            if m_xyz:
                xyz_name = Path(m_xyz.group(1)).name
            m_pc = _PC_RE.match(line)
            if m_pc:
                pc_name = Path(m_pc.group(1)).name

    if xyz_name and (step_dir / xyz_name).is_file():
        symbols, pos = _read_xyz_file(step_dir / xyz_name)
        return symbols, pos, pc_name

    if (step_dir / "inpfile.xyz").is_file():
        symbols, pos = _read_xyz_file(step_dir / "inpfile.xyz")
        return symbols, pos, pc_name

    # Fall back to inline `* xyz charge mult ... *` block inside orc_job.inp
    in_xyz = False
    symbols, coords = [], []
    for line in inp_lines:
        if not in_xyz:
            if _XYZ_INLINE_RE.match(line):
                in_xyz = True
            continue
        s = line.strip()
        if s == "*":
            break
        if not s:
            continue
        toks = s.split()
        symbols.append(toks[0])
        coords.append([float(toks[1]), float(toks[2]), float(toks[3])])
    if not symbols:
        raise ValueError(f"{step_dir}: could not locate QM coordinates in inpfile.xyz or orc_job.inp")
    return symbols, np.asarray(coords, dtype=float), pc_name


def _read_ptchrg(path: Path):
    """Read ORCA/sander point-charge file (count, blank/comment, then q x y z)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        return np.zeros(0, dtype=float), np.zeros((0, 3), dtype=float)
    n = int(lines[0].strip())
    qs, xyzs = [], []
    for line in lines[1:]:
        s = line.strip()
        if not s:
            continue
        toks = s.split()
        if len(toks) < 4:
            continue
        qs.append(float(toks[0]))
        xyzs.append([float(toks[1]), float(toks[2]), float(toks[3])])
    if len(qs) != n:
        raise ValueError(f"{path}: header declares {n} charges, found {len(qs)} rows")
    return np.asarray(qs, dtype=float), np.asarray(xyzs, dtype=float).reshape(n, 3)


def _read_engrad_energy(path: Path):
    if not path.is_file():
        return None
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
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


def compute_rc(pos: np.ndarray, iat_1based, rstwt) -> float:
    """Compute generalized distance RC = w0 * d(i0, i1) + w1 * d(i2, i3) in Angstrom."""
    i0, i1, i2, i3 = [int(idx) - 1 for idx in iat_1based]
    w0, w1 = float(rstwt[0]), float(rstwt[1])
    d1 = float(np.linalg.norm(pos[i0] - pos[i1]))
    d2 = float(np.linalg.norm(pos[i2] - pos[i3]))
    return w0 * d1 + w1 * d2


def extract_reactive_bond_indices(rc_raw: dict):
    """Extract 1-based reactive-bond atom indices ``(O3, C4, C1, C6)`` from ``rc.json``.

    Uses 1-based ``atom_order_1based`` (or ``atoms``) matching ``d_prepare.py``'s 1-based
    convention and cross-checks against ``amber_disang.iat`` when both are present.
    """
    from_atoms = None
    atoms_map = rc_raw.get("atom_order_1based")
    if not isinstance(atoms_map, dict):
        atoms_map = rc_raw.get("atoms")
    if isinstance(atoms_map, dict):
        required = ("O3", "C4", "C1", "C6")
        if all(k in atoms_map for k in required):
            vals = [atoms_map[k] for k in required]
            if not all(_is_int(v) and v > 0 for v in vals):
                raise ValueError(
                    f"rc.json: reactive bond indices O3/C4/C1/C6 must be positive 1-based ints, got {vals!r}"
                )
            from_atoms = tuple(int(v) for v in vals)

    from_iat = None
    disang = rc_raw.get("amber_disang")
    if isinstance(disang, dict) and disang.get("iat") is not None:
        iat = disang.get("iat")
        if not isinstance(iat, list) or len(iat) != 4 or not all(_is_int(v) and v > 0 for v in iat):
            raise ValueError(f"rc.json: amber_disang.iat must be 4 positive 1-based ints, got {iat!r}")
        from_iat = tuple(int(v) for v in iat)

    if from_atoms is not None and from_iat is not None and from_atoms != from_iat:
        raise ValueError(
            f"rc.json: reactive bond indices (O3,C4,C1,C6)={from_atoms} disagree with "
            f"amber_disang.iat={from_iat}"
        )

    indices = from_atoms if from_atoms is not None else from_iat
    if indices is None:
        raise ValueError(
            "rc.json: missing reactive bond atom indices (need 1-based atom_order_1based O3/C4/C1/C6 "
            "or amber_disang.iat)"
        )
    if len(set(indices)) != 4:
        raise ValueError(f"rc.json: reactive bond atom indices must be distinct, got {indices!r}")
    return indices


def compute_reactive_bonds(pos: np.ndarray, bond_indices_1based):
    """Compute ``(d_break_A, d_form_A, d_sum_A, min_reactive_bond_A)`` for one frame ``(N, 3)``.

    Converts 1-based ``(O3, C4, C1, C6)`` to 0-based ``idx - 1`` and validates finiteness.
    """
    arr = np.asarray(pos, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected coordinate array of shape (N, 3), got {arr.shape}")
    i_o3, i_c4, i_c1, i_c6 = [int(idx) - 1 for idx in bond_indices_1based]
    max_idx = max(i_o3, i_c4, i_c1, i_c6)
    if arr.shape[0] <= max_idx:
        raise ValueError(
            f"Coordinate array has {arr.shape[0]} atom(s), fewer than required 1-based index {max_idx + 1}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite coordinates encountered")
    d_break = float(np.linalg.norm(arr[i_o3] - arr[i_c4]))
    d_form = float(np.linalg.norm(arr[i_c1] - arr[i_c6]))
    return d_break, d_form, d_break + d_form, min(d_break, d_form)


def is_netcdf_file(path: Path) -> bool:
    """Return True if path starts with Amber NetCDF classic/64-bit magic bytes."""
    if not path or not path.is_file():
        return False
    with path.open("rb") as fh:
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


def read_rst7_coordinates(rst7_path: Path) -> np.ndarray:
    """Read finite Cartesian coordinates ``(natoms, 3)`` from a NetCDF or ASCII Amber ``.rst7``."""
    if not rst7_path or not rst7_path.is_file():
        raise FileNotFoundError(f"Restart file not found: {rst7_path}")
    if rst7_path.stat().st_size == 0:
        raise ValueError(f"{rst7_path}: empty restart file")

    if is_netcdf_file(rst7_path):
        from scipy.io import netcdf_file

        try:
            with netcdf_file(str(rst7_path), "r", mmap=False) as nc:
                if "coordinates" not in nc.variables:
                    raise ValueError("missing 'coordinates' variable")
                coords = np.asarray(nc.variables["coordinates"][:], dtype=float)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"{rst7_path}: unreadable NetCDF restart ({exc})") from exc
        if coords.ndim != 2 or coords.shape[0] == 0 or coords.shape[1] != 3:
            raise ValueError(f"{rst7_path}: invalid NetCDF coordinate shape {coords.shape}")
        if not np.all(np.isfinite(coords)):
            raise ValueError(f"{rst7_path}: non-finite coordinates in NetCDF restart")
        return coords

    try:
        lines = rst7_path.read_text(encoding="utf-8").splitlines()
    except Exception as exc:
        raise ValueError(f"{rst7_path}: unreadable ASCII restart ({exc})") from exc
    while len(lines) > 2 and not lines[-1].strip():
        lines.pop()
    if len(lines) < 3:
        raise ValueError(f"{rst7_path}: truncated ASCII restart (fewer than 3 lines)")
    try:
        natoms = int(lines[1].split()[0])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"{rst7_path}: invalid atom count line ({exc})") from exc
    if natoms <= 0:
        raise ValueError(f"{rst7_path}: invalid atom count {natoms}")
    coord_lines = (natoms + 1) // 2
    if len(lines) < 2 + coord_lines:
        raise ValueError(
            f"{rst7_path}: truncated ASCII restart (expected >= {2 + coord_lines} lines, found {len(lines)})"
        )
    vals = []
    try:
        for line in lines[2 : 2 + coord_lines]:
            vals.extend(_parse_ascii_rst7_floats(line))
    except ValueError as exc:
        raise ValueError(f"{rst7_path}: malformed coordinate values ({exc})") from exc
    if len(vals) < 3 * natoms:
        raise ValueError(
            f"{rst7_path}: expected {3 * natoms} coordinate floats, found {len(vals)}"
        )
    coords = np.asarray(vals[: 3 * natoms], dtype=float).reshape(natoms, 3)
    if not np.all(np.isfinite(coords)):
        raise ValueError(f"{rst7_path}: non-finite coordinates in ASCII restart")
    return coords


def iter_netcdf_trajectory_bonds(nc_path: Path, bond_indices_1based, chunk_size: int = 256):
    """Yield ``(frame_offset, d_break, d_form, d_sum, min_bond)`` chunks for an Amber ``.nc`` file.

    Gracefully yields nothing if ``nc_path`` does not exist, is 0 bytes, or has 0 frames.
    Raises ``ValueError`` if the file is corrupt, has invalid shape, or contains non-finite coordinates.
    """
    if not nc_path or not nc_path.is_file():
        return
    if nc_path.stat().st_size == 0:
        return
    if not is_netcdf_file(nc_path):
        raise ValueError(f"{nc_path}: corrupt NetCDF trajectory (invalid magic header)")

    from scipy.io import netcdf_file

    i_o3, i_c4, i_c1, i_c6 = [int(idx) - 1 for idx in bond_indices_1based]
    max_idx = max(i_o3, i_c4, i_c1, i_c6)
    try:
        with netcdf_file(str(nc_path), "r", mmap=False) as nc:
            if "coordinates" not in nc.variables:
                raise ValueError(f"{nc_path}: NetCDF trajectory missing 'coordinates' variable")
            var = nc.variables["coordinates"]
            shape = var.shape
            if len(shape) != 3 or shape[2] != 3:
                raise ValueError(f"{nc_path}: invalid NetCDF trajectory coordinate shape {shape}")
            n_frames, n_atoms, _ = shape
            if n_frames == 0:
                return
            if n_atoms <= max_idx:
                raise ValueError(
                    f"{nc_path}: NetCDF trajectory has {n_atoms} atom(s), fewer than required index {max_idx + 1}"
                )
            for start in range(0, n_frames, chunk_size):
                end = min(n_frames, start + chunk_size)
                chunk = np.asarray(var[start:end], dtype=float)
                if not np.all(np.isfinite(chunk)):
                    raise ValueError(
                        f"{nc_path}: non-finite coordinates in NetCDF trajectory frames [{start}:{end})"
                    )
                d_break = np.linalg.norm(chunk[:, i_o3, :] - chunk[:, i_c4, :], axis=1)
                d_form = np.linalg.norm(chunk[:, i_c1, :] - chunk[:, i_c6, :], axis=1)
                d_sum = d_break + d_form
                min_bond = np.minimum(d_break, d_form)
                yield start, d_break, d_form, d_sum, min_bond
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"{nc_path}: corrupt NetCDF trajectory ({exc})") from exc


def _read_netcdf_times_ps(nc_path: Path, n_frames: int):
    """Return 1D float64 array of NetCDF ``time`` values (ps) if present and finite, else None."""
    from scipy.io import netcdf_file

    try:
        with netcdf_file(str(nc_path), "r", mmap=False) as nc:
            if "time" not in nc.variables:
                return None
            arr = np.asarray(nc.variables["time"][:], dtype=np.float64)
            if arr.ndim == 1 and len(arr) == n_frames and np.all(np.isfinite(arr)):
                return arr
    except Exception:
        return None
    return None


def _read_part_ntwx(wdir: Path, part_idx: int, window_meta: dict | None = None):
    """Return positive integer ``ntwx`` stride for a production part from its .in file or window_meta."""
    tag = f"{int(part_idx):02d}"
    for fname in (f"prod_part{tag}.in", "prod.in", "prod_restart.in"):
        p = wdir / fname
        if p.is_file():
            try:
                m = re.search(r"\bntwx\s*=\s*(\d+)", p.read_text(encoding="utf-8", errors="replace"), re.IGNORECASE)
                if m and int(m.group(1)) > 0:
                    return int(m.group(1))
            except Exception:
                pass
    if isinstance(window_meta, dict) and window_meta.get("ntwx"):
        try:
            val = int(window_meta["ntwx"])
            if val > 0:
                return val
        except (TypeError, ValueError):
            pass
    return None


def _resolve_netcdf_frame_steps(
    nc_path: Path,
    n_frames: int,
    wdir: Path,
    part_idx: int,
    part_start,
    part_end,
    dt_ps: float,
    window_meta: dict | None = None,
) -> np.ndarray | None:
    """Resolve global production MD step numbers for frames in ``prod_partNN.nc``.

    Amber production trajectories started with ``irest=1`` from ``eq.rst7`` continue the
    equilibration clock in NetCDF ``time`` (e.g., ``1.05..2.00 ps`` for ``part01`` with
    ``start_step=0, end_step=1000, ntwx=50`` after a 1 ps equilibration). Absolute NetCDF
    timestamps therefore cannot be treated directly as production time.

    Resolution and verification:
      1. Determine ``ntwx`` from ``prod_partNN.in`` / ``prod.in`` / ``prod_restart.in`` /
         ``window_meta.json``, or (if absent) from the spacing ``diff(time) / dt_ps`` of
         the NetCDF ``time`` variable (invariant to any equilibration clock offset).
      2. Anchor production steps at ``part_start + (k + 1) * ntwx`` and verify the exact
         Amber frame count ``(part_end - part_start) // ntwx == n_frames``.
      3. When NetCDF ``time`` is present, anchor ``t_origin = time[0] - ntwx * dt_ps`` and
         verify every frame timestamp matches ``t_origin + (k + 1) * ntwx * dt_ps`` within
         ``1e-2`` steps. Raise ``ValueError`` on stride/count/clock inconsistency.
    """
    if n_frames <= 0:
        return np.zeros(0, dtype=np.float64)
    times_ps = _read_netcdf_times_ps(nc_path, n_frames)
    ntwx = _read_part_ntwx(wdir, part_idx, window_meta=window_meta)

    if ntwx is None and times_ps is not None and dt_ps > 0.0 and n_frames >= 2:
        diffs = np.diff(times_ps) / float(dt_ps)
        med = float(np.median(diffs))
        if med >= 1.0 and np.all(np.abs(diffs - round(med)) <= 0.05):
            ntwx = int(round(med))

    if ntwx is not None and ntwx > 0 and part_start is not None:
        p_start = int(part_start)
        if part_end is not None:
            nsteps_part = int(part_end) - p_start
            expected_n = nsteps_part // int(ntwx)
            if expected_n != n_frames:
                raise ValueError(
                    f"{nc_path}: frame count {n_frames} disagrees with part length "
                    f"{nsteps_part} steps and ntwx={ntwx} (expected {expected_n})"
                )
        if times_ps is not None and dt_ps > 0.0:
            t_origin = float(times_ps[0]) - float(ntwx) * float(dt_ps)
            local_steps_from_time = (times_ps - t_origin) / float(dt_ps)
            expected_local = (np.arange(n_frames, dtype=np.float64) + 1.0) * float(ntwx)
            max_err = float(np.max(np.abs(local_steps_from_time - expected_local)))
            if max_err > 0.05:
                raise ValueError(
                    f"{nc_path}: NetCDF time spacing disagrees with ntwx={ntwx} and dt={dt_ps} ps "
                    f"(max step discrepancy {max_err:.4f})"
                )
        return float(p_start) + (np.arange(n_frames, dtype=np.float64) + 1.0) * float(ntwx)

    if part_start is not None and part_end is not None:
        idx = np.arange(n_frames, dtype=np.float64) + 1.0
        return float(part_start) + idx * (float(int(part_end) - int(part_start)) / float(n_frames))
    return None


def inspect_window_reactive_bonds(
    wdir: Path,
    snaps,
    accepted_parts,
    bond_indices_1based,
    max_min_bond: float,
    warn_min_bond: float,
    wall_r3=None,
    min_retained_step=None,
    equil_ps: float = 0.0,
    dt_ps: float = 0.001,
    window_meta: dict | None = None,
):
    """Inspect reactive-bond distances across eq/prod restarts, captures, and NetCDF trajectories.

    Annotates each snapshot record in ``snaps`` in place with ``d_break_A``, ``d_form_A``,
    ``d_sum_A``, and ``min_reactive_bond_A``. Reactive-bond dissociation history is scanned
    across ALL geometries (including ``eq.rst7`` and discarded pre-equilibration production
    frames). Sum-wall contacts (``s > wall_r3``) are counted separately for:
      - equilibration boundary restart (``wall_contacts_eq_restarts``),
      - discarded pre-equilibration production geometries (``wall_contacts_discarded_*``), and
      - retained post-equilibration production geometries (``wall_contacts_captures``,
        ``wall_contacts_restarts``, ``wall_contacts_nc_frames``, ``wall_contacts_geometries_total``).
    """
    d_break_min = d_break_max = None
    d_form_min = d_form_max = None
    d_sum_min = d_sum_max = None
    min_bond_min = min_bond_max = None

    n_geometries_checked = 0
    n_warn_above_threshold = 0
    n_dissociated_captures = 0
    n_dissociated_restarts = 0
    n_dissociated_nc_frames = 0
    n_wall_contacts_eq_restarts = 0
    n_wall_contacts_discarded_captures = 0
    n_wall_contacts_discarded_restarts = 0
    n_wall_contacts_discarded_nc_frames = 0
    n_wall_contacts_captures = 0
    n_wall_contacts_restarts = 0
    n_wall_contacts_nc_frames = 0
    first_dissociation = None

    def _rel(path: Path) -> str:
        try:
            return path.relative_to(wdir).as_posix()
        except ValueError:
            return path.name

    def _update_bounds(b_lo, b_hi, f_lo, f_hi, s_lo, s_hi, m_lo, m_hi):
        nonlocal d_break_min, d_break_max, d_form_min, d_form_max
        nonlocal d_sum_min, d_sum_max, min_bond_min, min_bond_max
        d_break_min = b_lo if d_break_min is None else min(d_break_min, b_lo)
        d_break_max = b_hi if d_break_max is None else max(d_break_max, b_hi)
        d_form_min = f_lo if d_form_min is None else min(d_form_min, f_lo)
        d_form_max = f_hi if d_form_max is None else max(d_form_max, f_hi)
        d_sum_min = s_lo if d_sum_min is None else min(d_sum_min, s_lo)
        d_sum_max = s_hi if d_sum_max is None else max(d_sum_max, s_hi)
        min_bond_min = m_lo if min_bond_min is None else min(min_bond_min, m_lo)
        min_bond_max = m_hi if min_bond_max is None else max(min_bond_max, m_hi)

    def _record_single(
        d_break,
        d_form,
        d_sum,
        min_bond,
        kind,
        source,
        path_label,
        part,
        step,
        wall_bucket="retained",
    ):
        nonlocal n_geometries_checked, n_warn_above_threshold
        nonlocal n_dissociated_captures, n_dissociated_restarts, first_dissociation
        nonlocal n_wall_contacts_eq_restarts
        nonlocal n_wall_contacts_discarded_captures, n_wall_contacts_discarded_restarts
        nonlocal n_wall_contacts_captures, n_wall_contacts_restarts
        _update_bounds(d_break, d_break, d_form, d_form, d_sum, d_sum, min_bond, min_bond)
        n_geometries_checked += 1
        if wall_r3 is not None and d_sum > wall_r3:
            if wall_bucket == "eq":
                n_wall_contacts_eq_restarts += 1
            elif wall_bucket == "discarded":
                if kind == "capture":
                    n_wall_contacts_discarded_captures += 1
                else:
                    n_wall_contacts_discarded_restarts += 1
            else:
                if kind == "capture":
                    n_wall_contacts_captures += 1
                else:
                    n_wall_contacts_restarts += 1
        if min_bond > warn_min_bond:
            n_warn_above_threshold += 1
        if min_bond > max_min_bond:
            if kind == "capture":
                n_dissociated_captures += 1
            else:
                n_dissociated_restarts += 1
            if first_dissociation is None:
                first_dissociation = {
                    "source": source,
                    "path": path_label,
                    "part": int(part),
                    "step": None if step is None else int(step),
                    "frame_index": None,
                    "d_break_A": round(float(d_break), 6),
                    "d_form_A": round(float(d_form), 6),
                    "min_reactive_bond_A": round(float(min_bond), 6),
                }

    # 1. Equilibration boundary restart (eq.rst7) if present:
    #    scanned for dissociation history, while wall contacts are recorded in wall_contacts_eq_restarts only.
    eq_rst = wdir / "eq.rst7"
    if eq_rst.is_file():
        coords = read_rst7_coordinates(eq_rst)
        d_break, d_form, d_sum, min_bond = compute_reactive_bonds(coords, bond_indices_1based)
        _record_single(
            d_break, d_form, d_sum, min_bond, "restart", "restart", eq_rst.name, 0, 0, wall_bucket="eq"
        )

    # Group valid production captures by part in ascending step order
    snaps_by_part: dict[int, list] = {}
    for rec in sorted(snaps, key=lambda r: (int(r["part"]), int(r["md_step"]), int(r["local_step"]))):
        snaps_by_part.setdefault(int(rec["part"]), []).append(rec)

    # 2. Per accepted production part: captures -> NetCDF trajectory -> boundary restart
    for prec in sorted(accepted_parts, key=lambda r: int(r["part"])):
        part_idx = int(prec["part"])
        tag = f"{part_idx:02d}"
        part_start = prec.get("start_step")
        part_end = prec.get("end_step")

        for rec in snaps_by_part.get(part_idx, []):
            d_break, d_form, d_sum, min_bond = compute_reactive_bonds(rec["pos"], bond_indices_1based)
            rec["d_break_A"] = d_break
            rec["d_form_A"] = d_form
            rec["d_sum_A"] = d_sum
            rec["min_reactive_bond_A"] = min_bond
            is_retained_snap = (
                min_retained_step is not None
                and int(rec["md_step"]) >= int(min_retained_step)
                and float(rec["time_ps"]) >= float(equil_ps) - 1e-12
            )
            _record_single(
                d_break,
                d_form,
                d_sum,
                min_bond,
                "capture",
                "snapshot",
                _rel(rec["dir"]),
                part_idx,
                rec["md_step"],
                wall_bucket="retained" if is_retained_snap else "discarded",
            )

        nc_path = wdir / f"prod_part{tag}.nc"
        if nc_path.is_file():
            nc_chunks = list(iter_netcdf_trajectory_bonds(nc_path, bond_indices_1based))
            n_nc_total = sum(len(mb_arr) for _, _, _, _, mb_arr in nc_chunks)
            nc_frame_steps = _resolve_netcdf_frame_steps(
                nc_path, n_nc_total, wdir, part_idx, part_start, part_end, dt_ps, window_meta=window_meta
            )
            for frame_offset, db_arr, df_arr, ds_arr, mb_arr in nc_chunks:
                _update_bounds(
                    float(np.min(db_arr)),
                    float(np.max(db_arr)),
                    float(np.min(df_arr)),
                    float(np.max(df_arr)),
                    float(np.min(ds_arr)),
                    float(np.max(ds_arr)),
                    float(np.min(mb_arr)),
                    float(np.max(mb_arr)),
                )
                n_geometries_checked += int(len(mb_arr))
                if wall_r3 is not None:
                    hit_arr = ds_arr > wall_r3
                    if np.any(hit_arr):
                        if min_retained_step is None:
                            n_wall_contacts_discarded_nc_frames += int(np.sum(hit_arr))
                        elif nc_frame_steps is not None:
                            chunk_steps = nc_frame_steps[frame_offset : frame_offset + len(ds_arr)]
                            ret_mask = (chunk_steps >= float(min_retained_step) - 1e-9) & (
                                chunk_steps * float(dt_ps) >= float(equil_ps) - 1e-12
                            )
                            n_wall_contacts_nc_frames += int(np.sum(hit_arr & ret_mask))
                            n_wall_contacts_discarded_nc_frames += int(np.sum(hit_arr & (~ret_mask)))
                        elif part_start is not None and int(part_start) >= int(min_retained_step):
                            n_wall_contacts_nc_frames += int(np.sum(hit_arr))
                        elif part_end is not None and int(part_end) < int(min_retained_step):
                            n_wall_contacts_discarded_nc_frames += int(np.sum(hit_arr))
                        else:
                            n_wall_contacts_nc_frames += int(np.sum(hit_arr))
                n_warn_above_threshold += int(np.sum(mb_arr > warn_min_bond))
                bad_idx = np.flatnonzero(mb_arr > max_min_bond)
                if bad_idx.size > 0:
                    n_dissociated_nc_frames += int(bad_idx.size)
                    if first_dissociation is None:
                        k = int(bad_idx[0])
                        first_dissociation = {
                            "source": "nc_trajectory",
                            "path": nc_path.name,
                            "part": part_idx,
                            "step": None,
                            "frame_index": int(frame_offset + k),
                            "d_break_A": round(float(db_arr[k]), 6),
                            "d_form_A": round(float(df_arr[k]), 6),
                            "min_reactive_bond_A": round(float(mb_arr[k]), 6),
                        }

        part_rst = wdir / f"prod_part{tag}.rst7"
        if part_rst.is_file():
            coords = read_rst7_coordinates(part_rst)
            d_break, d_form, d_sum, min_bond = compute_reactive_bonds(coords, bond_indices_1based)
            is_retained_rst = (
                min_retained_step is not None
                and (part_end is None or int(part_end) >= int(min_retained_step))
            )
            _record_single(
                d_break,
                d_form,
                d_sum,
                min_bond,
                "restart",
                "restart",
                part_rst.name,
                part_idx,
                part_end,
                wall_bucket="retained" if is_retained_rst else "discarded",
            )

    def _r6(val):
        return None if val is None else round(float(val), 6)

    n_dissociated_total = n_dissociated_captures + n_dissociated_restarts + n_dissociated_nc_frames
    n_wall_contacts_discarded_geometries = (
        n_wall_contacts_discarded_captures
        + n_wall_contacts_discarded_restarts
        + n_wall_contacts_discarded_nc_frames
    )
    n_wall_contacts_geometries = (
        n_wall_contacts_captures + n_wall_contacts_restarts + n_wall_contacts_nc_frames
    )
    return {
        "d_break_min_A": _r6(d_break_min),
        "d_break_max_A": _r6(d_break_max),
        "d_form_min_A": _r6(d_form_min),
        "d_form_max_A": _r6(d_form_max),
        "d_sum_min_A": _r6(d_sum_min),
        "d_sum_max_A": _r6(d_sum_max),
        "min_reactive_bond_min_A": _r6(min_bond_min),
        "min_reactive_bond_max_A": _r6(min_bond_max),
        "n_geometries_checked": int(n_geometries_checked),
        "n_warn_above_threshold": int(n_warn_above_threshold),
        "n_dissociated_captures": int(n_dissociated_captures),
        "n_dissociated_restarts": int(n_dissociated_restarts),
        "n_dissociated_nc_frames": int(n_dissociated_nc_frames),
        "n_dissociated_total": int(n_dissociated_total),
        "wall_contacts_eq_restarts": int(n_wall_contacts_eq_restarts),
        "wall_contacts_discarded_captures": int(n_wall_contacts_discarded_captures),
        "wall_contacts_discarded_restarts": int(n_wall_contacts_discarded_restarts),
        "wall_contacts_discarded_nc_frames": int(n_wall_contacts_discarded_nc_frames),
        "wall_contacts_discarded_geometries_total": int(n_wall_contacts_discarded_geometries),
        "wall_contacts_captures": int(n_wall_contacts_captures),
        "wall_contacts_restarts": int(n_wall_contacts_restarts),
        "wall_contacts_nc_frames": int(n_wall_contacts_nc_frames),
        "wall_contacts_geometries_total": int(n_wall_contacts_geometries),
        "first_dissociation": first_dissociation,
    }


def load_topology_reference(path: Path):
    """Return ``(symbols, {h_index0: heavy_index0})`` from a reference XYZ (nearest heavy atom per H)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"topology reference not found: {path}")
    symbols, pos = _read_xyz_file(path)
    ref = h_heavy_partners(symbols, pos)
    if not ref:
        raise ValueError(f"{path}: topology reference has no hydrogen atoms")
    return list(symbols), {h: j for h, (j, _) in ref.items()}


def h_heavy_partners(symbols, pos):
    """Map each H index (0-based) to ``(nearest heavy-atom index, distance in A)``."""
    pos = np.asarray(pos, dtype=float)
    heavy = [i for i, s in enumerate(symbols) if s.upper() != "H"]
    if not heavy:
        return {}
    hpos = pos[heavy]
    out = {}
    for i, s in enumerate(symbols):
        if s.upper() != "H":
            continue
        d = np.sqrt(((hpos - pos[i]) ** 2).sum(axis=1))
        k = int(np.argmin(d))
        out[i] = (heavy[k], float(d[k]))
    return out


def load_reference_heavy_bonds(path: Path, exclude_pairs=(), cutoff: float = REFERENCE_BOND_CUTOFF_A):
    """Return ``[(i, j, d_ref)]`` (0-based) for heavy-atom pairs bonded in the reference XYZ.

    A pair counts as bonded when its reference distance is below ``cutoff``. ``exclude_pairs``
    holds 0-based pairs (in either order) to skip, normally the two reactive bonds from rc.json.
    """
    symbols, pos = _read_xyz_file(Path(path))
    skip = {tuple(sorted((int(a), int(b)))) for a, b in exclude_pairs}
    heavy = [i for i, s in enumerate(symbols) if s.upper() != "H"]
    bonds = []
    for a, i in enumerate(heavy):
        for k in heavy[a + 1 :]:
            d = float(np.linalg.norm(pos[i] - pos[k]))
            if d < cutoff and (i, k) not in skip:
                bonds.append((i, k, d))
    return bonds


def frame_topology_problems(
    symbols,
    pos,
    ref_symbols,
    ref_partners,
    max_xh: float,
    min_heavy_pair: float,
    ref_bonds=None,
    max_bond_ratio: float = DEFAULT_MAX_BOND_RATIO,
):
    """List whole-molecule topology violations of one QM geometry (empty list = intact).

    Checks: element order matches the reference; every H's nearest heavy atom is its reference
    partner and lies within ``max_xh``; every heavy-atom pair is at least ``min_heavy_pair`` apart;
    and, when ``ref_bonds`` (from :func:`load_reference_heavy_bonds`) is given, every bonded
    heavy-atom pair stays below ``max_bond_ratio`` times its reference length.
    Labels are 1-based (``H13:C6->C5``) to match rc.json and stage A numbering.
    """
    symbols = [str(x) for x in symbols]
    if [x.upper() for x in symbols] != [x.upper() for x in ref_symbols]:
        return [f"element order {''.join(symbols)} != reference {''.join(ref_symbols)}"]
    pos = np.asarray(pos, dtype=float)
    problems = []
    for h, (j, d) in sorted(h_heavy_partners(symbols, pos).items()):
        j_ref = ref_partners[h]
        if j != j_ref:
            problems.append(
                f"H{h + 1}:{symbols[j_ref]}{j_ref + 1}->{symbols[j]}{j + 1} ({d:.2f} A)"
            )
        elif d > max_xh:
            problems.append(f"H{h + 1}-{symbols[j]}{j + 1} {d:.2f} A > {max_xh:.2f} A")
    heavy = [i for i, s in enumerate(symbols) if s.upper() != "H"]
    for a, i in enumerate(heavy):
        for k in heavy[a + 1 :]:
            d = float(np.linalg.norm(pos[i] - pos[k]))
            if d < min_heavy_pair:
                problems.append(
                    f"{symbols[i]}{i + 1}-{symbols[k]}{k + 1} {d:.2f} A < {min_heavy_pair:.2f} A"
                )
    for i, k, d_ref in ref_bonds or ():
        d = float(np.linalg.norm(pos[i] - pos[k]))
        if d > max_bond_ratio * d_ref:
            problems.append(
                f"bond {symbols[i]}{i + 1}-{symbols[k]}{k + 1} {d:.2f} A > "
                f"{max_bond_ratio:.2f} x {d_ref:.2f} A"
            )
    return problems


def inspect_window_topology(
    snaps,
    ref_symbols,
    ref_partners,
    max_xh: float,
    min_heavy_pair: float,
    ref_bonds=None,
    max_bond_ratio: float = DEFAULT_MAX_BOND_RATIO,
):
    """Apply :func:`frame_topology_problems` to every accepted capture of a window."""
    n_bad = 0
    first = None
    for rec in sorted(snaps, key=lambda r: (int(r["part"]), int(r["md_step"]))):
        probs = frame_topology_problems(
            rec["symbols"], rec["pos"], ref_symbols, ref_partners, max_xh, min_heavy_pair,
            ref_bonds=ref_bonds, max_bond_ratio=max_bond_ratio,
        )
        if probs:
            n_bad += 1
            if first is None:
                first = {"part": int(rec["part"]), "step": int(rec["md_step"]), "problems": probs}
    return {
        "n_topology_checked": int(len(snaps)),
        "n_topology_broken": int(n_bad),
        "first_topology_break": first,
    }


def discover_snapshots(wdir: Path, dt_ps: float, phase: str, accepted_parts):
    """Find and validate completed captured snapshots under ``<wdir>/snapshots/``.

    Returns ``(valid_records, incomplete_captures)``. Only capture directories
    that belong to an accepted completed part, have a valid ``meta.json`` with
    ``status == "ok"`` (or finite ``server_energy_Eh``), an existing readable
    ``orc_job.engrad`` with finite energy, readable QM coordinates, and valid
    point charges (for water) are accepted. All malformed/partial/unaccepted
    directories are recorded in ``incomplete_captures`` and never enter candidates.
    """
    accepted_set = set(int(p) for p in accepted_parts)
    snap_root = wdir / "snapshots"
    if not snap_root.is_dir():
        return [], []

    found = []
    incomplete_captures = []

    def _rel(path: Path) -> str:
        try:
            return path.relative_to(wdir).as_posix()
        except ValueError:
            return path.name

    for child in sorted(snap_root.iterdir()):
        if not child.is_dir():
            continue
        m_part = _PART_DIR_RE.match(child.name)
        if m_part:
            part_num = int(m_part.group(1))
            for sdir in sorted(child.iterdir()):
                if not sdir.is_dir():
                    continue
                if _STEP_TMP_RE.match(sdir.name):
                    incomplete_captures.append(
                        {"path": _rel(sdir), "part": part_num, "reason": "orphaned staging directory (.tmp)"}
                    )
                    continue
                if _STEP_DIR_RE.match(sdir.name):
                    if part_num not in accepted_set:
                        incomplete_captures.append(
                            {"path": _rel(sdir), "part": part_num, "reason": f"belongs to unaccepted part {part_num}"}
                        )
                    else:
                        found.append((part_num, True, sdir))
        elif _STEP_TMP_RE.match(child.name):
            incomplete_captures.append(
                {"path": _rel(child), "part": 1, "reason": "orphaned staging directory (.tmp)"}
            )
        elif _STEP_DIR_RE.match(child.name):
            if 1 not in accepted_set:
                incomplete_captures.append(
                    {"path": _rel(child), "part": 1, "reason": "belongs to unaccepted part 1"}
                )
            else:
                found.append((1, False, child))

    records = []
    for part_fallback, from_part_dir, sdir in found:
        rel_path = _rel(sdir)
        meta_path = sdir / "meta.json"
        if not meta_path.is_file():
            incomplete_captures.append(
                {"path": rel_path, "part": part_fallback, "reason": "missing meta.json"}
            )
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(meta, dict):
                raise ValueError("meta.json is not a JSON object")
        except Exception as exc:
            incomplete_captures.append(
                {"path": rel_path, "part": part_fallback, "reason": f"invalid meta.json: {exc}"}
            )
            continue

        status = meta.get("status")
        if status is not None and status != "ok":
            incomplete_captures.append(
                {"path": rel_path, "part": part_fallback, "reason": f"meta.json status={status!r} != 'ok'"}
            )
            continue

        engrad_path = sdir / "orc_job.engrad"
        engrad_energy = _read_engrad_energy(engrad_path)
        meta_energy = meta.get("server_energy_Eh")
        meta_energy_ok = (
            isinstance(meta_energy, (int, float))
            and not isinstance(meta_energy, bool)
            and math.isfinite(float(meta_energy))
        )
        if not engrad_path.is_file() or engrad_energy is None:
            incomplete_captures.append(
                {"path": rel_path, "part": part_fallback, "reason": "missing or unreadable orc_job.engrad energy"}
            )
            continue
        if status is None and not meta_energy_ok:
            incomplete_captures.append(
                {"path": rel_path, "part": part_fallback, "reason": "meta.json lacks status=='ok' and finite server_energy_Eh"}
            )
            continue
        if meta_energy is not None and not meta_energy_ok:
            incomplete_captures.append(
                {"path": rel_path, "part": part_fallback, "reason": f"non-finite meta server_energy_Eh={meta_energy!r}"}
            )
            continue

        m_step = _STEP_DIR_RE.match(sdir.name)
        try:
            md_step = int(meta["md_step"]) if "md_step" in meta else int(m_step.group(1))
            part = int(meta.get("part", part_fallback))
            local_step = int(meta.get("local_step", md_step))
            time_ps = float(meta["time_ps"]) if "time_ps" in meta else md_step * dt_ps
        except (TypeError, ValueError) as exc:
            incomplete_captures.append(
                {"path": rel_path, "part": part_fallback, "reason": f"invalid step metadata: {exc}"}
            )
            continue

        if from_part_dir and part != part_fallback:
            incomplete_captures.append(
                {"path": rel_path, "part": part_fallback, "reason": f"meta part={part} != directory part={part_fallback}"}
            )
            continue
        if part not in accepted_set:
            incomplete_captures.append(
                {"path": rel_path, "part": part, "reason": f"belongs to unaccepted part {part}"}
            )
            continue

        try:
            symbols, pos, pc_name = _read_qm_from_snapshot(sdir)
        except Exception as exc:
            incomplete_captures.append(
                {"path": rel_path, "part": part, "reason": f"unreadable QM coordinates: {exc}"}
            )
            continue

        q, mm_pos = None, None
        n_mm_sites = 0
        pc_path = sdir / (pc_name if pc_name else "ptchrg.xyz")
        if phase == "water":
            if not pc_path.is_file():
                incomplete_captures.append(
                    {"path": rel_path, "part": part, "reason": f"water snapshot missing {pc_path.name}"}
                )
                continue
            try:
                q, mm_pos = _read_ptchrg(pc_path)
            except Exception as exc:
                incomplete_captures.append(
                    {"path": rel_path, "part": part, "reason": f"unreadable {pc_path.name}: {exc}"}
                )
                continue
            n_mm_sites = len(q)
            if n_mm_sites == 0:
                incomplete_captures.append(
                    {"path": rel_path, "part": part, "reason": "water snapshot has 0 point charges"}
                )
                continue
        else:
            if pc_path.is_file():
                try:
                    q_check, _ = _read_ptchrg(pc_path)
                except Exception as exc:
                    incomplete_captures.append(
                        {"path": rel_path, "part": part, "reason": f"corrupt {pc_path.name}: {exc}"}
                    )
                    continue
                if len(q_check) > 0:
                    incomplete_captures.append(
                        {"path": rel_path, "part": part, "reason": f"gas snapshot contains {len(q_check)} point charges"}
                    )
                    continue

        records.append(
            {
                "dir": sdir,
                "part": part,
                "md_step": md_step,
                "local_step": local_step,
                "time_ps": time_ps,
                "server_energy_Eh": float(meta_energy) if meta_energy_ok else float(engrad_energy),
                "symbols": symbols,
                "pos": pos,
                "q": q,
                "mm_pos": mm_pos,
                "n_mm_sites": n_mm_sites,
                "meta": meta,
            }
        )
    records.sort(key=lambda r: (r["md_step"], r["part"]))
    return records, incomplete_captures


def select_decorrelated_snapshots(records, min_spacing_steps: int):
    """Greedily retain snapshots with spacing >= min_spacing_steps (ordered by md_step)."""
    kept = []
    last_step = None
    for rec in sorted(records, key=lambda r: r["md_step"]):
        if last_step is None or (rec["md_step"] - last_step) >= min_spacing_steps:
            kept.append(rec)
            last_step = rec["md_step"]
    return kept


def resolve_extract_grid(
    rc_info: dict,
    phase: str,
    phase_dir: Path,
    run_manifest: dict,
    grid_arg: str = "auto",
):
    """Resolve global-ID-indexed ``(centers, grid_mode)`` for ``phase`` under ``--grid auto|base|extended``.

    Always rejects on-disk window directories outside the phase's valid grid (e.g. water-only
    ``w66..w68`` under ``gas/``), and under ``--grid base`` refuses if any ``w >= len(base)``
    exists on disk. Under ``--grid auto``, existing 46-window runs stay on the base grid even
    when ``rc.json`` includes ``umbrella.extension``.
    """
    base_centers = np.asarray(rc_info["base_centers"], dtype=float)
    base_n = len(base_centers)
    ext = rc_info.get("extension")
    ext_ids_phase = list(rc_info.get("extension_ids_by_phase", {}).get(phase, []))
    ext_centers = d_prepare.phase_centers_array(rc_info, phase, extended=True)
    ext_n = len(ext_centers)

    disk_win_ids = sorted(
        {
            int(m.group(1))
            for child in phase_dir.iterdir()
            if child.is_dir() and (m := _WIN_DIR_RE.match(child.name)) is not None
        }
    )

    invalid_disk = [w for w in disk_win_ids if w < 0 or w >= ext_n]
    if invalid_disk:
        tags = [f"w{w:02d}" for w in invalid_disk]
        extra = ""
        if ext is not None:
            other_ext = [w for w in invalid_disk if w in set(ext["window_ids"])]
            if other_ext:
                extra = (
                    f" (window ID(s) {other_ext} exist in umbrella.extension but are not "
                    f"valid for phase {phase!r})"
                )
        raise ValueError(
            f"Invalid window directory/directories {tags} under {phase_dir} for phase {phase!r} "
            f"(valid IDs 0..{ext_n - 1}){extra}"
        )

    if grid_arg == "base":
        ext_on_disk = [w for w in disk_win_ids if w >= base_n]
        if ext_on_disk:
            raise ValueError(
                f"--grid base refused for phase {phase!r}: found extension window "
                f"directory/directories {[f'w{w:02d}' for w in ext_on_disk]} (>= {base_n}) "
                f"under {phase_dir}"
            )
        return base_centers.copy(), "base"

    if grid_arg == "extended":
        if not ext_ids_phase:
            raise ValueError(
                f"--grid extended requested for phase {phase!r}, but rc.json has no "
                f"umbrella.extension windows for phase {phase!r}"
            )
        return ext_centers.copy(), "extended"

    if grid_arg != "auto":
        raise ValueError(f"Unsupported --grid mode: {grid_arg!r}")

    has_ext_on_disk = any(w >= base_n for w in disk_win_ids)
    gmbp = run_manifest.get("grid_mode_by_phase")
    manifest_gmode = gmbp.get(phase) if isinstance(gmbp, dict) else run_manifest.get("grid_mode")
    nwbp = run_manifest.get("n_windows_by_phase")
    manifest_n = nwbp.get(phase) if isinstance(nwbp, dict) else run_manifest.get("n_windows_total")
    wpbp = run_manifest.get("windows_prepared_by_phase")
    manifest_prep = wpbp.get(phase) if isinstance(wpbp, dict) else run_manifest.get("windows_prepared")

    has_ext_in_manifest = (
        manifest_gmode == "extended"
        or (_is_int(manifest_n) and manifest_n > base_n)
        or (isinstance(manifest_prep, list) and any(_is_int(w) and w >= base_n for w in manifest_prep))
    )

    if has_ext_on_disk or has_ext_in_manifest:
        if not ext_ids_phase:
            raise ValueError(
                f"Run contains or declares extension window(s) for phase {phase!r}, "
                f"but rc.json has no umbrella.extension windows for phase {phase!r}"
            )
        return ext_centers.copy(), "extended"

    return base_centers.copy(), "base"


def compute_center_sorted_neighbor_overlap(
    rc_by_window: dict,
    centers: np.ndarray,
    bin_width: float = DEFAULT_NEIGHBOR_OVERLAP_BIN_A,
):
    """Compute RC histogram overlap for consecutive grid neighbors sorted strictly by RC center.

    Only consecutive pairs in ``np.argsort(centers)`` where both windows are present are
    evaluated, so missing windows are never bridged and non-monotonic window IDs (e.g.
    ``w46 (-2.6 A)`` vs ``w00 (-2.5 A)``, NOT ``w45 (+2.0 A)``) are paired accurately.
    """
    cen = np.asarray(centers, dtype=float)
    order = np.argsort(cen).astype(int).tolist()
    present = {int(w): np.asarray(arr, dtype=float) for w, arr in rc_by_window.items() if len(arr) > 0}
    if len(present) < 2:
        return []

    data_min = min(float(np.min(arr)) for arr in present.values())
    data_max = max(float(np.max(arr)) for arr in present.values())
    lo = min(float(np.min(cen)), data_min) - float(bin_width)
    hi = max(float(np.max(cen)), data_max) + float(bin_width)
    edges = np.arange(lo, hi + float(bin_width), float(bin_width))
    hists = {w: np.histogram(arr, edges)[0] / float(len(arr)) for w, arr in present.items()}

    rows = []
    for w_left, w_right in zip(order[:-1], order[1:]):
        if w_left in hists and w_right in hists:
            ov = float(np.minimum(hists[w_left], hists[w_right]).sum())
            rows.append(
                {
                    "left_window_id": int(w_left),
                    "left_window_tag": f"w{w_left:02d}",
                    "left_center_A": round(float(cen[w_left]), 6),
                    "right_window_id": int(w_right),
                    "right_window_tag": f"w{w_right:02d}",
                    "right_center_A": round(float(cen[w_right]), 6),
                    "overlap": round(ov, 6),
                }
            )
    return rows


def run_wham_check(rc_all, win_all, centers, k_harmonic, temperature_k, nbins=80, ts_window=(-1.0, 0.5)):
    """Run quick WHAM check via pmf.py and detect reactant-minimum edge pinning."""
    centers = np.asarray(centers, dtype=float)
    reactant_edge = float(np.min(centers))
    product_edge = float(np.max(centers))
    counts = np.bincount(win_all, minlength=len(centers))
    missing_windows = np.flatnonzero(counts == 0).tolist()
    if missing_windows:
        return {
            "status": "skipped",
            "reason": f"{len(missing_windows)}/{len(centers)} windows have no post-equilibration samples",
            "missing_windows": missing_windows,
            "reactant_edge_A": round(reactant_edge, 4),
            "product_edge_A": round(product_edge, 4),
            "reactant_edge_warning": None,
        }

    lo = float(min(reactant_edge - 0.15, np.min(rc_all) - 0.05))
    hi = float(max(product_edge + 0.15, np.max(rc_all) + 0.05))
    edges = pmf.make_edges(lo, hi, nbins)
    kT = pmf.KB * temperature_k
    kappas = np.full(len(centers), float(k_harmonic))
    x, F, _ = pmf.wham(rc_all, win_all, centers, kappas, kT, edges)
    bar, ts_rc, dg = pmf.barrier(x, F, tuple(ts_window))

    fin = np.isfinite(F)
    fin_idx = np.flatnonzero(fin)
    reactant_rc = None
    edge_warning = None
    if fin_idx.size > 0 and np.isfinite(ts_rc):
        i_ts = int(np.argmin(np.abs(x - ts_rc)))
        left = fin_idx[fin_idx < i_ts]
        if left.size > 0:
            i_left = int(left[np.argmin(F[left])])
            reactant_rc = float(x[i_left])
            if i_left <= int(fin_idx[0]) + 1:
                edge_warning = (
                    f"Reactant minimum lies at the left edge of the sampled RC grid "
                    f"(rc = {reactant_rc:.3f} A, grid min = {float(x[fin_idx[0]]):.3f} A, "
                    f"reactant center edge = {reactant_edge:.3f} A); "
                    "consider extending umbrella windows to more negative RC."
                )
            elif i_left >= int(fin_idx[-1]) - 1:
                edge_warning = (
                    f"Reactant minimum lies at the right edge of the sampled RC grid "
                    f"(rc = {reactant_rc:.3f} A, grid max = {float(x[fin_idx[-1]]):.3f} A, "
                    f"product center edge = {product_edge:.3f} A)."
                )
    elif fin_idx.size > 0:
        # Even if TS window isn't resolved, check global minimum on the left half
        i_min = int(fin_idx[np.argmin(F[fin_idx])])
        reactant_rc = float(x[i_min])
        if i_min <= int(fin_idx[0]) + 1:
            edge_warning = (
                f"Lowest free-energy bin lies at the left edge of the sampled RC grid "
                f"(rc = {reactant_rc:.3f} A, grid min = {float(x[fin_idx[0]]):.3f} A, "
                f"reactant center edge = {reactant_edge:.3f} A)."
            )
        elif i_min >= int(fin_idx[-1]) - 1:
            edge_warning = (
                f"Lowest free-energy bin lies at the right edge of the sampled RC grid "
                f"(rc = {reactant_rc:.3f} A, grid max = {float(x[fin_idx[-1]]):.3f} A, "
                f"product center edge = {product_edge:.3f} A)."
            )

    return {
        "status": "ok",
        "range_A": [round(lo, 4), round(hi, 4)],
        "reactant_edge_A": round(reactant_edge, 4),
        "product_edge_A": round(product_edge, 4),
        "nbins": int(nbins),
        "barrier_kcal_mol": None if np.isnan(bar) else round(float(bar), 4),
        "ts_rc_A": None if np.isnan(ts_rc) else round(float(ts_rc), 4),
        "reaction_dg_kcal_mol": None if np.isnan(dg) else round(float(dg), 4),
        "reactant_min_rc_A": None if reactant_rc is None else round(reactant_rc, 4),
        "edge_margin_A": None if reactant_rc is None else round(float(reactant_rc - reactant_edge), 4),
        "reactant_edge_warning": edge_warning,
    }


def _collect_software_versions():
    pkgs = {}
    for pkg in ("emle-engine", "mace-torch", "torch", "ase", "numpy", "scipy"):
        try:
            pkgs[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pkgs[pkg] = None
    return {"python": platform.python_version(), "packages": pkgs}


def _verify_hamiltonian_provenance(
    part_records,
    rc_sha256: str,
    run_manifest: dict,
    phase: str,
    ensemble: str,
):
    """Verify rc.json, per-window disang.rst, and Hamiltonian SHA-256 provenance across all accepted parts."""
    manifest_mace = run_manifest.get("mace_model_sha256")
    manifest_emle = run_manifest.get("emle_model_sha256")

    mismatches = []
    rc_shas = set()
    mace_shas = set()
    emle_shas = set()
    prmtop_shas = set()
    disang_shas_by_win: dict[str, set] = {}
    actual_disang_by_win: dict[str, str | None] = {}
    backends = set()
    methods = set()

    # Pre-compute active on-disk disang.rst SHA-256 for every window with accepted parts
    for rec in part_records:
        wtag = rec["window_tag"]
        if wtag in actual_disang_by_win:
            continue
        wdir = rec.get("wdir")
        if wdir is not None:
            disang_path = Path(wdir) / "disang.rst"
            if disang_path.is_file():
                actual_disang_by_win[wtag] = sha256_file(disang_path)
            else:
                actual_disang_by_win[wtag] = None
                mismatches.append(f"{wtag}: missing disang.rst")

    for rec in part_records:
        wtag = rec["window_tag"]
        label = f"{wtag}/part{rec['part']:02d}"
        done = rec["done"]
        p_rc = done.get("rc_json_sha256")
        p_mace = done.get("mace_model_sha256")
        p_emle = done.get("emle_model_sha256")
        p_prmtop = done.get("prmtop_sha256")
        p_disang = done.get("disang_sha256")
        p_backend = done.get("backend")
        p_method = done.get("method")

        rc_shas.add(p_rc)
        mace_shas.add(p_mace)
        emle_shas.add(p_emle)
        if p_prmtop is not None:
            prmtop_shas.add(str(p_prmtop))
        if p_disang:
            disang_shas_by_win.setdefault(wtag, set()).add(str(p_disang))
        if p_backend is not None:
            backends.add(str(p_backend))
        if p_method is not None:
            methods.add(str(p_method))

        if not p_rc:
            mismatches.append(f"{label}: missing rc_json_sha256")
        elif p_rc != rc_sha256:
            mismatches.append(f"{label}: rc_json_sha256={p_rc} != active rc.json ({rc_sha256})")

        if not p_mace:
            mismatches.append(f"{label}: missing mace_model_sha256")
        elif manifest_mace and p_mace != manifest_mace:
            mismatches.append(
                f"{label}: mace_model_sha256={p_mace} != run_manifest.json ({manifest_mace})"
            )

        if phase == "water" and not p_emle:
            mismatches.append(f"{label}: missing emle_model_sha256 for water phase")
        elif manifest_emle and p_emle != manifest_emle:
            mismatches.append(
                f"{label}: emle_model_sha256={p_emle} != run_manifest.json ({manifest_emle})"
            )

        if not p_disang:
            mismatches.append(f"{label}: missing disang_sha256")
        else:
            actual_disang = actual_disang_by_win.get(wtag)
            if actual_disang is not None and str(p_disang) != actual_disang:
                mismatches.append(
                    f"{label}: disang_sha256={p_disang} != active {wtag}/disang.rst ({actual_disang})"
                )

    if len(mace_shas) > 1:
        mismatches.append(
            f"multiple mace_model_sha256 values across parts: {sorted(str(x) for x in mace_shas)}"
        )
    if len(emle_shas) > 1:
        mismatches.append(
            f"multiple emle_model_sha256 values across parts: {sorted(str(x) for x in emle_shas)}"
        )
    if len(prmtop_shas) > 1:
        mismatches.append(
            f"multiple prmtop_sha256 values across parts: {sorted(prmtop_shas)}"
        )
    for wtag, dshas in sorted(disang_shas_by_win.items()):
        if len(dshas) > 1:
            mismatches.append(
                f"{wtag}: multiple disang_sha256 values across parts: {sorted(dshas)}"
            )
    if len(backends) > 1:
        mismatches.append(f"multiple backends across parts: {sorted(backends)}")
    if len(methods) > 1:
        mismatches.append(f"multiple methods across parts: {sorted(methods)}")

    verified = (len(part_records) > 0) and (len(mismatches) == 0)
    summary = {
        "verified": verified,
        "n_parts_checked": len(part_records),
        "rc_json_sha256": rc_sha256,
        "mace_model_sha256": next(iter(mace_shas)) if len(mace_shas) == 1 else None,
        "emle_model_sha256": next(iter(emle_shas)) if len(emle_shas) == 1 else None,
        "prmtop_sha256": next(iter(prmtop_shas)) if len(prmtop_shas) == 1 else None,
        "backends": sorted(backends),
        "methods": sorted(methods),
        "mismatches": mismatches,
    }
    if ensemble == "production" and mismatches:
        raise ValueError(
            "Hamiltonian / rc.json provenance verification failed for production extraction: "
            + "; ".join(mismatches)
        )
    return summary


def resolve_sum_wall_config(run_manifest: dict, centers: np.ndarray, phase: str = None) -> dict:
    """Resolve flat-bottom sum-wall metadata from ``run_manifest.json``."""
    n_windows = len(centers)
    enabled = bool(run_manifest.get("sum_wall_enabled", False))
    if not enabled:
        return {
            "enabled": False,
            "margin_A": None,
            "k_amber": 0.0,
            "width_A": 0.0,
            "r3_per_window": np.full(n_windows, np.nan, dtype=np.float64),
        }

    margin_raw = run_manifest.get("sum_wall_margin_A")
    k_raw = run_manifest.get("sum_wall_k_amber")
    width_raw = run_manifest.get("sum_wall_width_A")
    r3_by_phase = run_manifest.get("sum_wall_r3_by_phase")
    if phase is not None and isinstance(r3_by_phase, dict) and phase in r3_by_phase:
        r3_raw = r3_by_phase[phase]
    else:
        r3_raw = run_manifest.get("sum_wall_r3_per_window")

    margin_a = None
    if margin_raw is not None:
        margin_a = float(margin_raw)
        if not math.isfinite(margin_a) or margin_a <= 0.0:
            raise ValueError(f"run_manifest.json: invalid sum_wall_margin_A={margin_raw!r}")

    if k_raw is None or not math.isfinite(float(k_raw)) or float(k_raw) <= 0.0:
        raise ValueError(f"run_manifest.json: invalid sum_wall_k_amber={k_raw!r}")
    k_amber = float(k_raw)

    if width_raw is None or not math.isfinite(float(width_raw)) or float(width_raw) <= 0.0:
        raise ValueError(f"run_manifest.json: invalid sum_wall_width_A={width_raw!r}")
    width_a = float(width_raw)

    if r3_raw is not None:
        if not isinstance(r3_raw, list):
            raise ValueError(
                f"run_manifest.json: sum_wall_r3_per_window must be a list of length {n_windows}, "
                f"got {type(r3_raw).__name__}"
            )
        r3_vals = np.asarray(r3_raw, dtype=np.float64)
        if not np.all(np.isfinite(r3_vals)) or np.any(r3_vals <= 0.0):
            raise ValueError("run_manifest.json: sum_wall_r3_per_window must contain finite positive values")
        if len(r3_vals) == n_windows:
            r3_arr = r3_vals
        elif len(r3_vals) > n_windows:
            # Slicing an extended manifest down to the base grid (indices 0..base_n-1 are identical)
            r3_arr = r3_vals[:n_windows].copy()
        elif margin_a is not None and np.allclose(
            r3_vals, np.abs(centers[: len(r3_vals)]) + margin_a, atol=1e-5
        ):
            # Merged base+extension run directory using a base manifest with consistent margin
            r3_arr = np.concatenate(
                [r3_vals, np.abs(centers[len(r3_vals) :]) + margin_a]
            ).astype(np.float64)
        else:
            raise ValueError(
                f"run_manifest.json: sum_wall_r3_per_window must be a list of length {n_windows}, "
                f"got list len={len(r3_raw)}"
            )
    elif margin_a is not None:
        r3_arr = np.asarray([abs(float(c)) + margin_a for c in centers], dtype=np.float64)
    else:
        raise ValueError(
            "run_manifest.json: sum_wall_enabled=True requires sum_wall_r3_per_window or sum_wall_margin_A"
        )

    return {
        "enabled": True,
        "margin_A": margin_a,
        "k_amber": k_amber,
        "width_A": width_a,
        "r3_per_window": r3_arr,
    }


def compute_cross_window_wall_contacts(
    rc_arr: np.ndarray,
    win_arr: np.ndarray,
    s_arr: np.ndarray,
    centers: np.ndarray,
    k_harmonic: float,
    wall_r3_per_window: np.ndarray,
    bias_cutoff_kcal_mol: float = DEFAULT_WALL_CROSS_BIAS_CUTOFF_KCAL,
    wall_k_amber: float = 0.0,
    wall_width_a: float = 1.0,
    temperature_k: float = 300.0,
    boltzmann_tol: float = DEFAULT_WALL_BOLTZMANN_TOL,
    chunk_size: int = 16384,
) -> dict:
    """Count (frame i, window j) wall-contact pairs under both Boltzmann-weight and harmonic cutoffs.

    For each pair ``(i, j)`` with ``s_i > r3_j``:
      - ``delta_weight = exp(-u_harm_j / kT) * (1 - exp(-u_wall_j / kT))`` measures the exact
        change in window ``j``'s Boltzmann factor caused by the flat-bottom wall potential.
        Pairs with ``delta_weight > boltzmann_tol`` (default ``1e-8``) are counted in
        ``n_significant_*``; distant pairs (e.g. reactant-edge vs TS windows with
        ``u_harm >= 334 kcal/mol``) have ``delta_weight == 0`` to float64 precision.
      - Pairs with ``u_harm < bias_cutoff_kcal_mol`` (default ``50 kcal/mol``) are also
        reported for diagnostic parity, alongside raw unfiltered counts.
    """
    n_frames_total = len(rc_arr)
    n_windows = len(centers)
    if n_frames_total == 0 or s_arr is None:
        return {
            "n_pairs": 0,
            "n_frames": 0,
            "n_cross_pairs": 0,
            "n_cross_frames": 0,
            "n_significant_pairs": 0,
            "n_significant_frames": 0,
            "n_significant_cross_pairs": 0,
            "n_significant_cross_frames": 0,
            "n_raw_cross_pairs": 0,
            "max_s_minus_r3_A": None,
            "max_delta_boltzmann_weight": 0.0,
            "affected_windows": [],
            "significant_affected_windows": [],
        }

    rc_f = np.asarray(rc_arr, dtype=np.float64)
    win_i = np.asarray(win_arr, dtype=np.int64)
    s_f = np.asarray(s_arr, dtype=np.float64)
    cen = np.asarray(centers, dtype=np.float64)
    r3 = np.asarray(wall_r3_per_window, dtype=np.float64)
    win_cols = np.arange(n_windows, dtype=np.int64)[None, :]
    # Only sampled target windows (N_j > 0) enter WHAM's denominator (relevant under --allow-missing-windows).
    active_target_mask = (np.bincount(win_i, minlength=n_windows) > 0)[None, :]
    kt = float(R_KCAL_MOL_K) * float(temperature_k)

    n_pairs = 0
    n_frames = 0
    n_cross_pairs = 0
    n_cross_frames = 0
    n_sig_pairs = 0
    n_sig_frames = 0
    n_sig_cross_pairs = 0
    n_sig_cross_frames = 0
    n_raw_cross_pairs = 0
    max_excess = None
    max_delta_w = 0.0
    affected_mask = np.zeros(n_windows, dtype=bool)
    sig_affected_mask = np.zeros(n_windows, dtype=bool)

    for start in range(0, n_frames_total, chunk_size):
        end = min(n_frames_total, start + chunk_size)
        rc_c = rc_f[start:end]
        win_c = win_i[start:end]
        s_c = s_f[start:end]

        u_harm = 0.5 * float(k_harmonic) * (rc_c[:, None] - cen[None, :]) ** 2
        excess = s_c[:, None] - r3[None, :]
        raw_hit = (excess > 0.0) & active_target_mask
        if np.any(raw_hit):
            is_cross = win_c[:, None] != win_cols
            n_raw_cross_pairs += int(np.sum(raw_hit & is_cross))

            hit = raw_hit & (u_harm < float(bias_cutoff_kcal_mol))
            if np.any(hit):
                n_pairs += int(np.sum(hit))
                n_frames += int(np.sum(np.any(hit, axis=1)))
                cross_hit = hit & is_cross
                if np.any(cross_hit):
                    n_cross_pairs += int(np.sum(cross_hit))
                    n_cross_frames += int(np.sum(np.any(cross_hit, axis=1)))
                affected_mask |= np.any(hit, axis=0)
                chunk_max = float(np.max(excess[hit]))
                max_excess = chunk_max if max_excess is None else max(max_excess, chunk_max)

            u_wall = eval_amber_upper_wall_kcal(s_c[:, None], r3[None, :], wall_k_amber, wall_width_a)
            delta_w = np.exp(-u_harm / kt) * (-np.expm1(-u_wall / kt))
            chunk_max_dw = float(np.max(delta_w[raw_hit]))
            if chunk_max_dw > max_delta_w:
                max_delta_w = chunk_max_dw
            sig_hit = raw_hit & (delta_w > float(boltzmann_tol))
            if np.any(sig_hit):
                n_sig_pairs += int(np.sum(sig_hit))
                n_sig_frames += int(np.sum(np.any(sig_hit, axis=1)))
                sig_cross = sig_hit & is_cross
                if np.any(sig_cross):
                    n_sig_cross_pairs += int(np.sum(sig_cross))
                    n_sig_cross_frames += int(np.sum(np.any(sig_cross, axis=1)))
                sig_affected_mask |= np.any(sig_hit, axis=0)

    return {
        "n_pairs": int(n_pairs),
        "n_frames": int(n_frames),
        "n_cross_pairs": int(n_cross_pairs),
        "n_cross_frames": int(n_cross_frames),
        "n_significant_pairs": int(n_sig_pairs),
        "n_significant_frames": int(n_sig_frames),
        "n_significant_cross_pairs": int(n_sig_cross_pairs),
        "n_significant_cross_frames": int(n_sig_cross_frames),
        "n_raw_cross_pairs": int(n_raw_cross_pairs),
        "max_s_minus_r3_A": None if max_excess is None else round(float(max_excess), 6),
        "max_delta_boltzmann_weight": float(max_delta_w),
        "affected_windows": np.flatnonzero(affected_mask).astype(int).tolist(),
        "significant_affected_windows": np.flatnonzero(sig_affected_mask).astype(int).tolist(),
    }


def extract(args):
    max_min_bond = float(args.max_min_bond)
    warn_min_bond = float(args.warn_min_bond)
    allow_dissociated = bool(args.allow_dissociated)
    if allow_dissociated and args.ensemble == "production":
        raise ValueError(
            "--allow-dissociated cannot be combined with --ensemble production; "
            "pass --ensemble diagnostic for quarantined diagnostic exports"
        )
    if not math.isfinite(max_min_bond) or max_min_bond <= 0.0:
        raise ValueError(f"--max-min-bond must be finite and > 0, got {args.max_min_bond!r}")
    if not math.isfinite(warn_min_bond) or warn_min_bond <= 0.0:
        raise ValueError(f"--warn-min-bond must be finite and > 0, got {args.warn_min_bond!r}")

    run_dir = Path(args.run_dir)
    rc_path = Path(args.rc_json) if args.rc_json else (run_dir / "rc.json")
    if not rc_path.is_file():
        raise FileNotFoundError(f"rc.json not found at {rc_path}")

    rc_info = d_prepare.load_and_validate_rc_json(rc_path)
    k_harmonic = float(rc_info["k_harmonic"])
    temperature_k = float(rc_info["temperature_K"])
    rc_raw = rc_info["raw"]
    rc_sha256 = sha256_file(rc_path)
    iat = rc_info["iat"]
    rstwt = rc_info["rstwt"]
    bond_indices_1based = extract_reactive_bond_indices(rc_raw)

    max_xh = float(getattr(args, "max_xh", DEFAULT_MAX_XH_A))
    min_heavy_pair = float(getattr(args, "min_heavy_pair", DEFAULT_MIN_HEAVY_PAIR_A))
    if not math.isfinite(max_xh) or max_xh <= 0.0:
        raise ValueError(f"--max-xh must be finite and > 0, got {max_xh!r}")
    if not math.isfinite(min_heavy_pair) or min_heavy_pair <= 0.0:
        raise ValueError(f"--min-heavy-pair must be finite and > 0, got {min_heavy_pair!r}")
    topo_ref_path = Path(getattr(args, "topology_ref", None) or DEFAULT_TOPOLOGY_REF)
    topo_ref_symbols, topo_ref_partners = load_topology_reference(topo_ref_path)
    max_bond_ratio = float(getattr(args, "max_bond_ratio", DEFAULT_MAX_BOND_RATIO))
    if not math.isfinite(max_bond_ratio) or max_bond_ratio <= 1.0:
        raise ValueError(f"--max-bond-ratio must be finite and > 1, got {max_bond_ratio!r}")
    o3, c4, c1, c6 = (int(i) - 1 for i in bond_indices_1based)  # flat (O3, C4, C1, C6), 1-based
    reactive_pairs_0 = [(o3, c4), (c1, c6)]
    topo_ref_bonds = load_reference_heavy_bonds(topo_ref_path, exclude_pairs=reactive_pairs_0)

    run_manifest_path = run_dir / "run_manifest.json"
    if args.ensemble == "production" and not run_manifest_path.is_file():
        raise ValueError(f"run_manifest.json not found in {run_dir} (required for --ensemble production)")
    run_manifest = (
        json.loads(run_manifest_path.read_text(encoding="utf-8"))
        if run_manifest_path.is_file()
        else {}
    )
    if args.ensemble == "production":
        manifest_rc_sha = run_manifest.get("rc_json_sha256")
        if not manifest_rc_sha or rc_sha256 != manifest_rc_sha:
            raise ValueError(
                f"rc.json SHA-256 mismatch: {rc_path} ({rc_sha256}) != "
                f"run_manifest.json ({manifest_rc_sha}); refusing mismatched rc.json in production mode"
            )

    run_id = args.run_id or run_manifest.get("run_id") or run_dir.name
    b2_io.check_label(run_id, "run_id")

    phase = args.phase
    if args.ensemble == "production" and run_id.lower().startswith(make_stage_e_input.PRODUCTION_REJECT_PREFIXES):
        raise ValueError(f"production ensemble cannot use Stage B1-prefixed run_id {run_id!r}")

    phase_dir = run_dir / phase
    if not phase_dir.is_dir():
        raise FileNotFoundError(f"Phase directory not found: {phase_dir}")

    grid_arg = getattr(args, "grid", "auto")
    centers, grid_mode = resolve_extract_grid(
        rc_info, phase, phase_dir, run_manifest, grid_arg=grid_arg
    )
    window_order_by_center = np.argsort(centers).astype(int).tolist()

    outdir = Path(args.outdir)
    rng = np.random.default_rng(args.seed)
    md_settings = run_manifest.get("md_settings", {})
    default_dt_ps = float(md_settings.get("dt_ps", 0.001))
    default_prod_steps = int(md_settings.get("prod_steps", 0))
    default_dumpave_stride = max(1, int(md_settings.get("dumpave_stride", 1)))
    wall_cfg = resolve_sum_wall_config(run_manifest, centers, phase=phase)

    full_rc_list, full_win_list, full_s_list = [], [], []
    decorr_rc_list, decorr_win_list, decorr_s_list = [], [], []
    rc_post_by_win = {}
    has_s_windows = []
    tau_ps_arr = np.full(len(centers), np.nan, dtype=float)
    stride_steps_arr = np.zeros(len(centers), dtype=np.int64)
    wall_contacts_per_window = np.zeros(len(centers), dtype=np.int64)
    wall_retained_contacts_per_window = np.zeros(len(centers), dtype=np.int64)
    wall_contact_fraction_per_window = np.zeros(len(centers), dtype=np.float64)

    per_window_stats = []
    warnings_list = []
    missing_windows = []
    empty_windows = []
    dissociated_windows = []
    dissociated_reports = []
    server_health_unverified = []
    topology_broken_windows = []
    topology_reports = []
    all_incomplete_parts = {}
    all_incomplete_captures = {}
    all_accepted_parts = []

    selected_frames = []
    pc_ids, pc_charges, pc_positions = [], [], []
    frame_meta_rows = []

    for w in range(len(centers)):
        win_tag = f"w{w:02d}"
        wdir = phase_dir / win_tag
        if not wdir.is_dir():
            missing_windows.append(int(w))
            continue

        # Cross-check per-window sum-wall metadata against run_manifest.json
        wmeta = {}
        wmeta_path = wdir / "window_meta.json"
        if wmeta_path.is_file():
            wmeta = json.loads(wmeta_path.read_text(encoding="utf-8"))
            if "sum_wall_enabled" in wmeta:
                w_enabled = bool(wmeta["sum_wall_enabled"])
                if w_enabled != wall_cfg["enabled"]:
                    msg = (
                        f"{win_tag}: window_meta.json sum_wall_enabled={w_enabled} != "
                        f"run_manifest.json ({wall_cfg['enabled']})"
                    )
                    if args.ensemble == "production":
                        raise ValueError(msg)
                    warnings_list.append(msg)
                elif wall_cfg["enabled"] and wmeta.get("sum_wall_r3_A") is not None:
                    expected_r3 = float(wall_cfg["r3_per_window"][w])
                    obs_r3 = float(wmeta["sum_wall_r3_A"])
                    if abs(obs_r3 - expected_r3) > 1e-5:
                        msg = (
                            f"{win_tag}: window_meta.json sum_wall_r3_A={obs_r3:.6f} != "
                            f"run_manifest.json ({expected_r3:.6f})"
                        )
                        if args.ensemble == "production":
                            raise ValueError(msg)
                        warnings_list.append(msg)

        dump = load_window_dumpave(
            wdir,
            ensemble=args.ensemble,
            default_dt_ps=default_dt_ps,
            default_prod_steps=default_prod_steps,
            default_dumpave_stride=default_dumpave_stride,
            expect_sum_col=wall_cfg["enabled"],
        )
        if dump["incomplete_parts"]:
            all_incomplete_parts[win_tag] = dump["incomplete_parts"]
            warnings_list.append(
                f"window {w} ({win_tag}): skipped {len(dump['incomplete_parts'])} incomplete part(s)"
            )

        # Refuse 3-column DUMPAVE (step rc s) when sum_wall_enabled is False so prior wall-on
        # samples can never be silently mislabeled as wall_enabled=False.
        manifest_wall_false = (
            "sum_wall_enabled" in run_manifest and (run_manifest.get("sum_wall_enabled") is False)
        )
        wmeta_wall_false = (
            isinstance(wmeta, dict)
            and "sum_wall_enabled" in wmeta
            and (wmeta.get("sum_wall_enabled") is False)
        )
        if dump["s"] is not None and (manifest_wall_false or wmeta_wall_false or not wall_cfg["enabled"]):
            msg = (
                f"{win_tag}: accepted DUMPAVE has 3 columns (step rc s) while sum_wall_enabled=False "
                f"(run_manifest.sum_wall_enabled={run_manifest.get('sum_wall_enabled')!r}, "
                f"window_meta.sum_wall_enabled={wmeta.get('sum_wall_enabled') if isinstance(wmeta, dict) else None!r}); "
                "refusing to mislabel prior wall-on samples as wall_enabled=False"
            )
            if args.ensemble == "production":
                raise ValueError(msg)
            warnings_list.append(msg)

        for prec in dump["accepted_parts"]:
            all_accepted_parts.append(
                {
                    "window_id": int(w),
                    "window_tag": win_tag,
                    "wdir": wdir,
                    "part": prec["part"],
                    "done": prec["done"],
                }
            )

        n_total = len(dump["rc"])
        if n_total == 0:
            missing_windows.append(int(w))
            warnings_list.append(f"window {w} ({win_tag}): no completed production parts / DUMPAVE entries found")
            continue

        dt_ps = dump["dt_ps"]
        accepted_part_nums = [int(pr["part"]) for pr in dump["accepted_parts"]]

        # #102 guard 1: run_window.sh records emle_server_failures (0) in every done marker it
        # writes after checking emle_server.log. A positive count is refused in production; a
        # missing field (runs prepared before #102) is only reported.
        health_markers = [("eq", wdir / "eq_done.json")] if (wdir / "eq_done.json").is_file() else []
        health_recs = [(name, json.loads(path.read_text(encoding="utf-8"))) for name, path in health_markers]
        health_recs += [(f"part{int(pr['part']):02d}", pr.get("done") or {}) for pr in dump["accepted_parts"]]
        bad_health = [
            f"{name}: emle_server_failures={rec['emle_server_failures']}"
            for name, rec in health_recs
            if isinstance(rec.get("emle_server_failures"), int) and rec["emle_server_failures"] != 0
        ]
        unverified = [name for name, rec in health_recs if "emle_server_failures" not in rec]
        if bad_health:
            msg = f"window {w} ({win_tag}): emle-server failures recorded ({'; '.join(bad_health)}) (#102)"
            if args.ensemble == "production":
                raise ValueError(f"{msg}; refusing production extraction")
            warnings_list.append(f"DIAGNOSTIC: {msg}")
        if unverified:
            server_health_unverified.append(int(w))

        # Load completed snapshots belonging to accepted parts; reject malformed/incomplete captures
        snaps, incomplete_caps = discover_snapshots(wdir, dt_ps, phase, accepted_part_nums)
        if incomplete_caps:
            all_incomplete_captures[win_tag] = incomplete_caps
            warnings_list.append(
                f"window {w} ({win_tag}): rejected {len(incomplete_caps)} incomplete/unaccepted capture(s)"
            )

        frac_cut = int(math.floor(args.equil_frac * n_total))
        time_mask = dump["time_ps"] >= args.equil_ps - 1e-12
        idx_mask = np.arange(n_total) >= frac_cut
        keep_mask = time_mask & idx_mask
        n_discarded = int(np.sum(~keep_mask))
        rc_post = dump["rc"][keep_mask]
        steps_post = dump["global_step"][keep_mask]
        min_retained_step = int(steps_post[0]) if len(steps_post) > 0 else None

        # Evaluate reactive-bond integrity across eq/prod restarts, all captures, and .nc trajectories.
        # Full dissociation history includes eq/discarded frames; wall contacts are separated by phase.
        wall_r3_w = float(wall_cfg["r3_per_window"][w]) if wall_cfg["enabled"] else None
        wmeta_path = wdir / "window_meta.json"
        wmeta = (
            json.loads(wmeta_path.read_text(encoding="utf-8"))
            if wmeta_path.is_file()
            else None
        )
        integrity = inspect_window_reactive_bonds(
            wdir,
            snaps,
            dump["accepted_parts"],
            bond_indices_1based,
            max_min_bond=max_min_bond,
            warn_min_bond=warn_min_bond,
            wall_r3=wall_r3_w,
            min_retained_step=min_retained_step,
            equil_ps=float(args.equil_ps),
            dt_ps=float(dt_ps),
            window_meta=wmeta,
        )
        integrity.update(
            inspect_window_topology(
                snaps, topo_ref_symbols, topo_ref_partners, max_xh, min_heavy_pair,
                ref_bonds=topo_ref_bonds, max_bond_ratio=max_bond_ratio,
            )
        )
        if integrity["n_topology_broken"] > 0:
            topology_broken_windows.append(int(w))
            topology_reports.append((int(w), win_tag, integrity))
        if integrity["n_dissociated_total"] > 0:
            dissociated_windows.append(int(w))
            dissociated_reports.append((int(w), win_tag, integrity))
        elif integrity["n_warn_above_threshold"] > 0:
            warnings_list.append(
                f"window {w} ({win_tag}): {integrity['n_warn_above_threshold']} geometry/frame(s) "
                f"exceeded warn_min_bond={warn_min_bond:.2f} A "
                f"(max min_reactive_bond={integrity['min_reactive_bond_max_A']:.4f} A)"
            )

        if len(rc_post) == 0:
            empty_windows.append(int(w))
            warnings_list.append(f"window {w} ({win_tag}): 0 frames remain after equilibration discard")
            continue

        tau_samples = integrated_autocorrelation_samples(rc_post)
        dump_stride = dump["dump_stride_steps"]
        tau_steps = tau_samples * dump_stride
        tau_ps = tau_steps * dt_ps
        stride_samples = max(1, int(math.ceil(2.0 * tau_samples)))
        stride_steps = max(dump_stride, int(math.ceil(2.0 * tau_steps)))
        tau_ps_arr[w] = tau_ps
        stride_steps_arr[w] = stride_steps

        rc_post_by_win[int(w)] = rc_post
        full_rc_list.append(rc_post)
        full_win_list.append(np.full(len(rc_post), w, dtype=np.int64))

        rc_decorr = rc_post[::stride_samples]
        decorr_rc_list.append(rc_decorr)
        decorr_win_list.append(np.full(len(rc_decorr), w, dtype=np.int64))

        s_all_dump = dump["s"]
        if s_all_dump is not None:
            s_post = s_all_dump[keep_mask]
            if not np.all(np.isfinite(s_post)):
                raise ValueError(f"{win_tag}: non-finite sum-coordinate s values in DUMPAVE")
            s_decorr = s_post[::stride_samples]
            full_s_list.append(s_post)
            decorr_s_list.append(s_decorr)
            has_s_windows.append(True)
            wall_s_max_post = float(np.max(s_post))
            if wall_r3_w is not None:
                n_wc_all_incl_eq = int(np.sum(s_all_dump > wall_r3_w))
                n_wc_discarded = int(np.sum(s_all_dump[~keep_mask] > wall_r3_w))
                n_wc_post = int(np.sum(s_post > wall_r3_w))
                n_wc_decorr = int(np.sum(s_decorr > wall_r3_w))
                frac_wc_post = float(n_wc_post) / float(len(s_post))
                wall_contacts_per_window[w] = n_wc_post
                wall_retained_contacts_per_window[w] = n_wc_decorr
                wall_contact_fraction_per_window[w] = frac_wc_post
            else:
                n_wc_all_incl_eq = 0
                n_wc_discarded = 0
                n_wc_post = 0
                n_wc_decorr = 0
                frac_wc_post = 0.0
        else:
            has_s_windows.append(False)
            wall_s_max_post = integrity["d_sum_max_A"]
            n_wc_all_incl_eq = 0
            n_wc_discarded = 0
            n_wc_post = 0
            n_wc_decorr = 0
            frac_wc_post = 0.0

        # Build DUMPAVE lookup by (part, local_step) -> (global_step, rc, s_or_None) for exact cross-check
        if s_all_dump is not None:
            dump_by_part_local = {
                (int(p), int(ls)): (int(gs), float(val), float(sval))
                for p, ls, gs, val, sval in zip(
                    dump["part"], dump["local_step"], dump["global_step"], dump["rc"], s_all_dump
                )
            }
        else:
            dump_by_part_local = {
                (int(p), int(ls)): (int(gs), float(val), None)
                for p, ls, gs, val in zip(dump["part"], dump["local_step"], dump["global_step"], dump["rc"])
            }
        min_post_step = int(steps_post[0])

        post_snaps = [
            s for s in snaps
            if s["time_ps"] >= args.equil_ps - 1e-12 and s["md_step"] >= min_post_step
        ]

        # Match & validate RC (and sum coordinate s when 3-column DUMPAVE is present) BEFORE subsampling!
        candidate_snaps = []
        unmatched_steps = []
        for rec in post_snaps:
            rc_val = compute_rc(rec["pos"], iat, rstwt)
            key = (int(rec["part"]), int(rec["local_step"]))
            matched_entry = dump_by_part_local.get(key)
            dumpave_matched = matched_entry is not None and matched_entry[0] == int(rec["md_step"])
            if dumpave_matched:
                dumpave_rc = matched_entry[1]
                dumpave_s = matched_entry[2]
                rc_diff = abs(rc_val - dumpave_rc)
                if rc_diff > args.rc_tol:
                    raise ValueError(
                        f"{win_tag} step {rec['md_step']} (part {rec['part']}, local {rec['local_step']}): "
                        f"RC mismatch between captured QM geometry ({rc_val:.6f} A) "
                        f"and DUMPAVE ({dumpave_rc:.6f} A), diff={rc_diff:.6f} A > {args.rc_tol}"
                    )
                s_diff = None
                if dumpave_s is not None:
                    s_diff = abs(float(rec["d_sum_A"]) - float(dumpave_s))
                    if s_diff > args.rc_tol:
                        raise ValueError(
                            f"{win_tag} step {rec['md_step']} (part {rec['part']}, local {rec['local_step']}): "
                            f"sum-coordinate s mismatch between captured QM geometry ({rec['d_sum_A']:.6f} A) "
                            f"and DUMPAVE ({dumpave_s:.6f} A), diff={s_diff:.6f} A > {args.rc_tol}"
                        )
                rec = dict(rec)
                rec["rc_val"] = rc_val
                rec["dumpave_rc"] = dumpave_rc
                rec["rc_diff"] = rc_diff
                rec["dumpave_s"] = dumpave_s
                rec["s_diff"] = s_diff
                rec["dumpave_matched"] = True
                candidate_snaps.append(rec)
            else:
                unmatched_steps.append(int(rec["md_step"]))
                # In production mode, unmatched captures NEVER enter the candidate pool!
                if args.ensemble != "production":
                    rec = dict(rec)
                    rec["rc_val"] = rc_val
                    rec["dumpave_rc"] = None
                    rec["rc_diff"] = None
                    rec["dumpave_s"] = None
                    rec["s_diff"] = None
                    rec["dumpave_matched"] = False
                    candidate_snaps.append(rec)

        decorr_snaps = select_decorrelated_snapshots(candidate_snaps, stride_steps)
        n_avail = len(decorr_snaps)

        # Unbiased uniform random subsampling without replacement; NEVER pad sparse windows
        if n_avail < args.n_per_window:
            msg = (
                f"window {w} ({win_tag}): only {n_avail} decorrelated snapshot(s) available "
                f"(< requested {args.n_per_window}); keeping all {n_avail} without padding"
            )
            warnings_list.append(msg)
            sys.stderr.write(f"WARNING: {msg}\n")
            chosen_idx = np.arange(n_avail, dtype=int)
        else:
            chosen_idx = np.sort(rng.choice(n_avail, size=args.n_per_window, replace=False))

        source_id = b2_io.check_label(f"{run_id}_{phase}_{win_tag}", "source_id")
        if args.ensemble == "production" and source_id.lower().startswith(
            make_stage_e_input.PRODUCTION_REJECT_PREFIXES
        ):
            raise ValueError(f"production ensemble cannot emit Stage B1-prefixed source_id {source_id!r}")

        n_kept = 0
        for idx in chosen_idx:
            rec = decorr_snaps[int(idx)]
            rc_val = rec["rc_val"]
            dumpave_rc = rec["dumpave_rc"]
            rc_diff = rec["rc_diff"]
            dumpave_s = rec["dumpave_s"]
            s_diff = rec["s_diff"]
            dumpave_matched = rec["dumpave_matched"]

            frame_id = b2_io.check_id(f"{run_id}_{phase}_{win_tag}_s{rec['md_step']:06d}", "frame_id")
            info = {
                "frame_id": frame_id,
                "source_id": source_id,
                "window_id": int(w),
                "rc": float(rc_val),
                "d_break_A": float(rec["d_break_A"]),
                "d_form_A": float(rec["d_form_A"]),
                "d_sum_A": float(rec["d_sum_A"]),
                "min_reactive_bond_A": float(rec["min_reactive_bond_A"]),
                "phase": phase,
                "selected": 0 if allow_dissociated else 1,
                "step": int(rec["md_step"]),
                "time_ps": float(rec["time_ps"]),
                "part": int(rec["part"]),
                "run_id": str(run_id),
                "selection": str(args.selection),
            }
            selected_frames.append({"symbols": rec["symbols"], "pos": rec["pos"], "arrays": {}, "info": info})
            if phase == "water":
                pc_ids.append(frame_id)
                pc_charges.append(rec["q"])
                pc_positions.append(rec["mm_pos"])

            frame_meta_rows.append(
                {
                    "frame_id": frame_id,
                    "source_id": source_id,
                    "phase": phase,
                    "window_id": int(w),
                    "part": int(rec["part"]),
                    "step": int(rec["md_step"]),
                    "time_ps": round(float(rec["time_ps"]), 9),
                    "rc": round(float(rc_val), 8),
                    "d_break_A": round(float(rec["d_break_A"]), 6),
                    "d_form_A": round(float(rec["d_form_A"]), 6),
                    "d_sum_A": round(float(rec["d_sum_A"]), 6),
                    "min_reactive_bond_A": round(float(rec["min_reactive_bond_A"]), 6),
                    "dumpave_rc": None if dumpave_rc is None else round(float(dumpave_rc), 6),
                    "rc_diff_A": None if rc_diff is None else round(float(rc_diff), 8),
                    "dumpave_s": None if dumpave_s is None else round(float(dumpave_s), 6),
                    "s_diff_A": None if s_diff is None else round(float(s_diff), 8),
                    "dumpave_matched": bool(dumpave_matched),
                    "n_mm_sites": int(rec["n_mm_sites"]),
                    "server_energy_Eh": rec["server_energy_Eh"],
                    "snapshot_sha256": None,  # Filled after disk serialization
                }
            )
            n_kept += 1

        per_window_stats.append(
            {
                "window_id": int(w),
                "window_tag": win_tag,
                "rc0_A": float(centers[w]),
                "n_parts_accepted": len(dump["accepted_parts"]),
                "incomplete_parts": dump["incomplete_parts"],
                "tau_samples": round(float(tau_samples), 4),
                "tau_steps": round(float(tau_steps), 4),
                "tau_ps": round(float(tau_ps), 6),
                "stride_samples": int(stride_samples),
                "stride_steps": int(stride_steps),
                "n_total": int(n_total),
                "n_discarded": int(n_discarded),
                "n_post_equil": int(len(rc_post)),
                "n_decorr": int(len(rc_decorr)),
                "n_snapshots_total": int(len(snaps)),
                "n_snapshots_post_equil": int(len(post_snaps)),
                "n_snapshots_validated": int(len(candidate_snaps)),
                "n_incomplete_captures": int(len(incomplete_caps)),
                "n_available": int(n_avail),
                "n_kept": int(n_kept),
                "unmatched_snapshot_steps": unmatched_steps,
                "rc_mean": round(float(np.mean(rc_post)), 6),
                "rc_std": round(float(np.std(rc_post)), 6),
                "wall_enabled": bool(wall_cfg["enabled"]),
                "wall_r3_A": None if wall_r3_w is None else round(float(wall_r3_w), 6),
                "wall_s_max_A": None if wall_s_max_post is None else round(float(wall_s_max_post), 6),
                "wall_contacts_dumpave": int(n_wc_post),
                "wall_contacts_discarded_dumpave": int(n_wc_discarded),
                "wall_contacts_dumpave_incl_equil": int(n_wc_all_incl_eq),
                "wall_contacts_retained": int(n_wc_decorr),
                "wall_contact_fraction": round(float(frac_wc_post), 8),
                **integrity,
            }
        )

    # Verify per-part Hamiltonian & rc.json provenance across all accepted parts
    hamiltonian_prov = _verify_hamiltonian_provenance(
        all_accepted_parts,
        rc_sha256=rc_sha256,
        run_manifest=run_manifest,
        phase=phase,
        ensemble=args.ensemble,
    )
    if hamiltonian_prov["mismatches"]:
        warnings_list.extend(hamiltonian_prov["mismatches"])

    # Enforce reactive-bond integrity gate across ALL evaluated windows BEFORE writing any outputs
    integrity_gate_passed = len(dissociated_windows) == 0
    integrity_gate_bypassed = bool(allow_dissociated)
    if dissociated_reports:
        offending_details = []
        for w_id, w_tag, integ in dissociated_reports:
            fd = integ["first_dissociation"]
            loc = (
                f"step={fd['step']}"
                if fd["step"] is not None
                else f"frame_index={fd['frame_index']}"
            )
            offending_details.append(
                f"{w_tag} (window_id={w_id}, max_min_bond={integ['min_reactive_bond_max_A']:.4f} A, "
                f"n_dissociated={integ['n_dissociated_total']} "
                f"[captures={integ['n_dissociated_captures']}, "
                f"restarts={integ['n_dissociated_restarts']}, "
                f"nc={integ['n_dissociated_nc_frames']}], "
                f"first={fd['source']}:{fd['path']} part={fd['part']} {loc} "
                f"d_break={fd['d_break_A']:.4f} A d_form={fd['d_form_A']:.4f} A "
                f"min={fd['min_reactive_bond_A']:.4f} A)"
            )
        gate_msg = (
            f"Reactive-bond integrity gate failed for {phase}: "
            f"{len(dissociated_windows)} window(s) exceeded max_min_bond={max_min_bond:.3f} A "
            f"(dissociated_windows={dissociated_windows}): "
            + "; ".join(offending_details)
        )
        if not integrity_gate_bypassed:
            raise ValueError(
                f"{gate_msg}. Pass --allow-dissociated for explicit diagnostic bypass only."
            )
        bypass_msg = f"DIAGNOSTIC BYPASS (--allow-dissociated): {gate_msg}"
        warnings_list.append(bypass_msg)
        sys.stderr.write(f"WARNING: {bypass_msg}\n")
    elif integrity_gate_bypassed:
        bypass_msg = (
            "DIAGNOSTIC BYPASS (--allow-dissociated) active; 0 dissociated windows detected, "
            "marking ensemble_status='diagnostic_bypassed'."
        )
        warnings_list.append(bypass_msg)
        sys.stderr.write(f"WARNING: {bypass_msg}\n")

    if server_health_unverified:
        warnings_list.append(
            f"{len(server_health_unverified)} window(s) {server_health_unverified} have done markers without "
            "emle_server_failures (runs prepared before #102); emle-server health is unverified for them"
        )

    # Whole-molecule topology gate (#102 guard 4): refuse production, warn in diagnostic mode
    topology_gate_passed = len(topology_broken_windows) == 0
    if topology_reports:
        details = []
        for w_id, w_tag, integ in topology_reports:
            ft = integ["first_topology_break"]
            details.append(
                f"{w_tag} (window_id={w_id}, {integ['n_topology_broken']}/{integ['n_topology_checked']} "
                f"capture(s); first part={ft['part']} step={ft['step']}: {', '.join(ft['problems'][:4])})"
            )
        topo_msg = (
            f"Topology gate failed for {phase}: {len(topology_broken_windows)} window(s) "
            f"{topology_broken_windows} have captures with a moved/detached H (max X-H {max_xh:.2f} A) "
            f"or heavy atoms closer than {min_heavy_pair:.2f} A or a non-reactive heavy-atom bond "
            f"stretched beyond {max_bond_ratio:.2f}x: " + "; ".join(details)
        )
        if args.ensemble == "production":
            raise ValueError(
                f"{topo_msg}. Drop or rerun these windows; --ensemble diagnostic only warns."
            )
        warnings_list.append(f"DIAGNOSTIC: {topo_msg}")
        sys.stderr.write(f"WARNING: {topo_msg}\n")

    # Enforce complete window coverage in production mode unless --allow-missing-windows is passed
    if missing_windows or empty_windows:
        cov_msg = (
            f"Incomplete window coverage for {phase}: "
            f"{len(missing_windows)} missing window(s) {missing_windows}, "
            f"{len(empty_windows)} empty post-equilibration window(s) {empty_windows}"
        )
        if args.ensemble == "production" and not args.allow_missing_windows:
            raise ValueError(
                f"{cov_msg}. Pass --allow-missing-windows to explicitly allow partial coverage."
            )
        warnings_list.append(cov_msg)
        sys.stderr.write(f"WARNING: {cov_msg}\n")

    if not full_rc_list:
        raise ValueError(f"No post-equilibration DUMPAVE data found under {phase_dir}")

    if any(has_s_windows) and not all(has_s_windows):
        raise ValueError(
            f"Inconsistent DUMPAVE format across windows for {phase}: some windows have 3 columns "
            "(step rc s) while others have 2 columns (step rc)"
        )
    has_s_array = bool(has_s_windows and all(has_s_windows))

    full_rc = np.concatenate(full_rc_list)
    full_win = np.concatenate(full_win_list)
    decorr_rc = np.concatenate(decorr_rc_list)
    decorr_win = np.concatenate(decorr_win_list)
    full_s = np.concatenate(full_s_list) if has_s_array else None
    decorr_s = np.concatenate(decorr_s_list) if has_s_array else None
    kappas = np.full(len(centers), float(k_harmonic), dtype=float)

    if wall_cfg["enabled"] and has_s_array:
        cw_full = compute_cross_window_wall_contacts(
            full_rc,
            full_win,
            full_s,
            centers,
            k_harmonic,
            wall_cfg["r3_per_window"],
            bias_cutoff_kcal_mol=DEFAULT_WALL_CROSS_BIAS_CUTOFF_KCAL,
            wall_k_amber=float(wall_cfg["k_amber"]),
            wall_width_a=float(wall_cfg["width_A"]),
            temperature_k=float(temperature_k),
            boltzmann_tol=DEFAULT_WALL_BOLTZMANN_TOL,
        )
        cw_decorr = compute_cross_window_wall_contacts(
            decorr_rc,
            decorr_win,
            decorr_s,
            centers,
            k_harmonic,
            wall_cfg["r3_per_window"],
            bias_cutoff_kcal_mol=DEFAULT_WALL_CROSS_BIAS_CUTOFF_KCAL,
            wall_k_amber=float(wall_cfg["k_amber"]),
            wall_width_a=float(wall_cfg["width_A"]),
            temperature_k=float(temperature_k),
            boltzmann_tol=DEFAULT_WALL_BOLTZMANN_TOL,
        )
        wall_cross_window_contacts = {
            "bias_cutoff_kcal_mol": float(DEFAULT_WALL_CROSS_BIAS_CUTOFF_KCAL),
            "boltzmann_tol": float(DEFAULT_WALL_BOLTZMANN_TOL),
            "n_pairs_full": cw_full["n_pairs"],
            "n_frames_full": cw_full["n_frames"],
            "n_cross_window_pairs_full": cw_full["n_cross_pairs"],
            "n_cross_window_frames_full": cw_full["n_cross_frames"],
            "n_significant_pairs_full": cw_full["n_significant_pairs"],
            "n_significant_frames_full": cw_full["n_significant_frames"],
            "n_significant_cross_window_pairs_full": cw_full["n_significant_cross_pairs"],
            "n_significant_cross_window_frames_full": cw_full["n_significant_cross_frames"],
            "n_raw_cross_window_pairs_full": cw_full["n_raw_cross_pairs"],
            "n_pairs_decorr": cw_decorr["n_pairs"],
            "n_frames_decorr": cw_decorr["n_frames"],
            "n_cross_window_pairs_decorr": cw_decorr["n_cross_pairs"],
            "n_cross_window_frames_decorr": cw_decorr["n_cross_frames"],
            "n_significant_pairs_decorr": cw_decorr["n_significant_pairs"],
            "n_significant_cross_window_pairs_decorr": cw_decorr["n_significant_cross_pairs"],
            "max_s_minus_r3_A": cw_full["max_s_minus_r3_A"],
            "max_delta_boltzmann_weight": cw_full["max_delta_boltzmann_weight"],
            "affected_windows": cw_full["affected_windows"],
            "significant_affected_windows": cw_full["significant_affected_windows"],
        }
        if cw_full["n_significant_pairs"] > 0 or cw_full["n_pairs"] > 0:
            warnings_list.append(
                f"Sum-wall contact check ({phase}): {cw_full['n_significant_pairs']} Boltzmann-significant "
                f"pair(s) (delta_weight > {DEFAULT_WALL_BOLTZMANN_TOL:.0e}, "
                f"{cw_full['n_significant_cross_pairs']} cross-window) and {cw_full['n_pairs']} pair(s) "
                f"below {DEFAULT_WALL_CROSS_BIAS_CUTOFF_KCAL:.1f} kcal/mol "
                f"({cw_full['n_cross_pairs']} cross-window, {cw_full['n_raw_cross_pairs']} raw unfiltered) "
                f"(significant windows={cw_full['significant_affected_windows']}, "
                f"max delta_weight={cw_full['max_delta_boltzmann_weight']:.3e})"
            )
    else:
        wall_cross_window_contacts = {
            "bias_cutoff_kcal_mol": float(DEFAULT_WALL_CROSS_BIAS_CUTOFF_KCAL),
            "boltzmann_tol": float(DEFAULT_WALL_BOLTZMANN_TOL),
            "n_pairs_full": 0,
            "n_frames_full": 0,
            "n_cross_window_pairs_full": 0,
            "n_cross_window_frames_full": 0,
            "n_significant_pairs_full": 0,
            "n_significant_frames_full": 0,
            "n_significant_cross_window_pairs_full": 0,
            "n_significant_cross_window_frames_full": 0,
            "n_raw_cross_window_pairs_full": 0,
            "n_pairs_decorr": 0,
            "n_frames_decorr": 0,
            "n_cross_window_pairs_decorr": 0,
            "n_cross_window_frames_decorr": 0,
            "n_significant_pairs_decorr": 0,
            "n_significant_cross_window_pairs_decorr": 0,
            "max_s_minus_r3_A": None,
            "max_delta_boltzmann_weight": 0.0,
            "affected_windows": [],
            "significant_affected_windows": [],
        }

    # Evaluate wall-contact gate BEFORE creating outdir or writing any output files.
    # Only retained post-equilibration own-window contacts and Boltzmann-significant cross-window
    # contacts gate plain 1D WHAM; eq.rst7 and discarded pre-equilibration contacts are tracked
    # separately and do NOT trip production refusal.
    total_dumpave_contacts = int(np.sum(wall_contacts_per_window))
    total_retained_contacts = int(np.sum(wall_retained_contacts_per_window))
    total_geom_contacts = int(sum(r["wall_contacts_geometries_total"] for r in per_window_stats))
    total_eq_contacts = int(sum(r["wall_contacts_eq_restarts"] for r in per_window_stats))
    total_discarded_dumpave_contacts = int(
        sum(r["wall_contacts_discarded_dumpave"] for r in per_window_stats)
    )
    total_discarded_geom_contacts = int(
        sum(r["wall_contacts_discarded_geometries_total"] for r in per_window_stats)
    )
    own_wall_contact_windows = [
        int(r["window_id"])
        for r in per_window_stats
        if (
            r["wall_contacts_dumpave"] > 0
            or r["wall_contacts_retained"] > 0
            or r["wall_contacts_captures"] > 0
            or r["wall_contacts_restarts"] > 0
            or r["wall_contacts_nc_frames"] > 0
        )
    ]
    wall_contact_windows = (
        sorted(
            set(own_wall_contact_windows)
            | set(int(w) for w in wall_cross_window_contacts["affected_windows"])
            | set(int(w) for w in wall_cross_window_contacts["significant_affected_windows"])
        )
        if wall_cfg["enabled"]
        else []
    )
    wall_affected = bool(
        wall_cfg["enabled"]
        and (
            len(own_wall_contact_windows) > 0
            or int(wall_cross_window_contacts["n_cross_window_pairs_full"]) > 0
            or int(wall_cross_window_contacts["n_significant_cross_window_pairs_full"]) > 0
        )
    )
    if wall_affected:
        win_wall_details = []
        for r in per_window_stats:
            if (
                r["wall_contacts_dumpave"] > 0
                or r["wall_contacts_retained"] > 0
                or r["wall_contacts_captures"] > 0
                or r["wall_contacts_restarts"] > 0
                or r["wall_contacts_nc_frames"] > 0
            ):
                win_wall_details.append(
                    f"{r['window_tag']} (window_id={r['window_id']}, "
                    f"dumpave={r['wall_contacts_dumpave']}, "
                    f"retained={r['wall_contacts_retained']}, "
                    f"geometries={r['wall_contacts_geometries_total']} "
                    f"[captures={r['wall_contacts_captures']}, "
                    f"restarts={r['wall_contacts_restarts']}, "
                    f"nc={r['wall_contacts_nc_frames']}])"
                )
        wall_gate_summary = (
            f"wall_contact_windows={wall_contact_windows}, "
            f"dumpave_contacts={total_dumpave_contacts}, "
            f"retained_contacts={total_retained_contacts}, "
            f"geometry_contacts={total_geom_contacts}, "
            f"cross_window_pairs={wall_cross_window_contacts['n_cross_window_pairs_full']}, "
            f"significant_cross_window_pairs={wall_cross_window_contacts['n_significant_cross_window_pairs_full']}, "
            f"max_delta_boltzmann_weight={wall_cross_window_contacts['max_delta_boltzmann_weight']:.3e}"
            + (f"; per-window: {'; '.join(win_wall_details)}" if win_wall_details else "")
        )
        if args.ensemble == "production":
            raise ValueError(
                f"Sum-wall contacts detected for {phase} ({wall_gate_summary}). "
                "Plain 1D WHAM does not model the flat-bottom sum-wall bias; refusing production "
                "extraction. Re-run with --ensemble diagnostic to retain the MD data "
                "(aligned s, d_sum_A, wall_*) for inspection or future wall-aware reweighting."
            )
        quarantine_msg = (
            f"DIAGNOSTIC QUARANTINE (wall_affected=True): sum-wall contacts detected for {phase} "
            f"({wall_gate_summary}); stamping selected=0 on exported frames and skipping plain 1D WHAM."
        )
        warnings_list.append(quarantine_msg)
        sys.stderr.write(f"WARNING: {quarantine_msg}\n")

    if allow_dissociated or wall_affected:
        for fr in selected_frames:
            fr["info"]["selected"] = 0

    outdir.mkdir(parents=True, exist_ok=True)

    wall_npz_kwargs = {
        "wall_enabled": np.array(bool(wall_cfg["enabled"]), dtype=bool),
        "wall_affected": np.array(bool(wall_affected), dtype=bool),
        "wall_r3_per_window": wall_cfg["r3_per_window"].astype(np.float64),
        "wall_k_amber": np.array(float(wall_cfg["k_amber"]), dtype=np.float64),
        "wall_width_A": np.array(float(wall_cfg["width_A"]), dtype=np.float64),
        "wall_contacts_per_window": wall_contacts_per_window,
        "wall_retained_contacts_per_window": wall_retained_contacts_per_window,
        "wall_contact_fraction_per_window": wall_contact_fraction_per_window,
    }

    # Write ML/MM-only .npz files compatible with scripts/pmf.py
    full_npz_path = outdir / f"{phase}_ml_full.npz"
    decorr_npz_path = outdir / f"{phase}_ml_decorr.npz"
    full_save = {
        "rc": full_rc,
        "window": full_win,
        "centers": centers,
        "kappas": kappas,
        "temperature": np.array(float(temperature_k)),
        "phase": np.array(phase),
        "run_id": np.array(str(run_id)),
        "ensemble": np.array(str(args.ensemble)),
        "grid_mode": np.array(str(grid_mode)),
        "window_order_by_center": np.asarray(window_order_by_center, dtype=np.int64),
        "integrity_gate_passed": np.array(bool(integrity_gate_passed)),
        "integrity_gate_bypassed": np.array(bool(integrity_gate_bypassed)),
        "n_per_window": np.bincount(full_win, minlength=len(centers)),
        **wall_npz_kwargs,
    }
    if full_s is not None:
        full_save["s"] = full_s
        full_save["d_sum_A"] = full_s
    np.savez(full_npz_path, **full_save)

    decorr_save = {
        "rc": decorr_rc,
        "window": decorr_win,
        "centers": centers,
        "kappas": kappas,
        "temperature": np.array(float(temperature_k)),
        "phase": np.array(phase),
        "run_id": np.array(str(run_id)),
        "ensemble": np.array(str(args.ensemble)),
        "grid_mode": np.array(str(grid_mode)),
        "window_order_by_center": np.asarray(window_order_by_center, dtype=np.int64),
        "integrity_gate_passed": np.array(bool(integrity_gate_passed)),
        "integrity_gate_bypassed": np.array(bool(integrity_gate_bypassed)),
        "n_per_window": np.bincount(decorr_win, minlength=len(centers)),
        "tau_ps_per_window": tau_ps_arr,
        "stride_steps_per_window": stride_steps_arr,
        **wall_npz_kwargs,
    }
    if decorr_s is not None:
        decorr_save["s"] = decorr_s
        decorr_save["d_sum_A"] = decorr_s
    np.savez(decorr_npz_path, **decorr_save)

    # Center-sorted neighbor overlap check (never pairs by integer window ID)
    neighbor_overlap_by_center = compute_center_sorted_neighbor_overlap(rc_post_by_win, centers)
    for pair in neighbor_overlap_by_center:
        if pair["overlap"] < DEFAULT_MIN_NEIGHBOR_OVERLAP:
            warnings_list.append(
                f"Low RC overlap between center-adjacent windows "
                f"{pair['left_window_tag']} ({pair['left_center_A']:.2f} A) and "
                f"{pair['right_window_tag']} ({pair['right_center_A']:.2f} A): "
                f"overlap={pair['overlap']:.4f} < {DEFAULT_MIN_NEIGHBOR_OVERLAP:.2f}"
            )

    # Quick WHAM check via pmf.py (skipped when bypassing dissociated windows or when wall-affected)
    if integrity_gate_bypassed and dissociated_windows:
        wham_check = {
            "status": "skipped_dissociated_bypass",
            "dissociated_windows": list(dissociated_windows),
            "reactant_edge_warning": None,
        }
    elif wall_affected:
        wham_check = {
            "status": "skipped_wall_contacts",
            "wall_contact_windows": list(wall_contact_windows),
            "n_cross_window_pairs": int(wall_cross_window_contacts["n_cross_window_pairs_full"]),
            "n_total_wall_pairs": int(wall_cross_window_contacts["n_pairs_full"]),
            "reactant_edge_warning": None,
        }
    else:
        wham_check = run_wham_check(
            full_rc, full_win, centers, k_harmonic, temperature_k,
            nbins=args.wham_bins, ts_window=tuple(args.wham_ts_window),
        )
    if wham_check.get("reactant_edge_warning"):
        warnings_list.append(wham_check["reactant_edge_warning"])
        sys.stderr.write(f"WARNING: {wham_check['reactant_edge_warning']}\n")

    # Separate filenames for active-learning mode so Stage E --selection random never sees them
    if args.selection == "active":
        extxyz_path = outdir / "active_frames.extxyz"
        pc_path_out = outdir / "active_frames_pc.npz"
        manifest_path = outdir / "active_manifest.json"
    else:
        extxyz_path = outdir / "frames.extxyz"
        pc_path_out = outdir / "frames_pc.npz"
        manifest_path = outdir / "extraction_manifest.json"

    if selected_frames:
        b2_io.write_extxyz(str(extxyz_path), selected_frames)
        if phase == "water":
            b2_io.save_pc(str(pc_path_out), pc_ids, pc_charges, pc_positions)

        # Compute snapshot_sha256 strictly on the exact serialized arrays read back from disk
        disk_frames = b2_io.read_extxyz(str(extxyz_path))
        disk_pc = b2_io.load_pc(str(pc_path_out)) if phase == "water" else {}
        for fr, row in zip(disk_frames, frame_meta_rows):
            fid = str(fr["info"]["frame_id"])
            if fid != row["frame_id"]:
                raise RuntimeError(f"Frame order mismatch after serialization: {fid} vs {row['frame_id']}")
            nums = [b2_io.Z_OF[s] for s in fr["symbols"]]
            if phase == "water":
                q_disk, pos_disk = disk_pc[fid]
                digest = make_stage_e_input.snapshot_digest(nums, fr["pos"], q_disk, pos_disk)
            else:
                digest = make_stage_e_input.snapshot_digest(nums, fr["pos"])
            row["snapshot_sha256"] = digest
    else:
        warnings_list.append("No captured snapshots were extracted (0 frames written)")

    if integrity_gate_bypassed:
        ensemble_status = "diagnostic_bypassed"
    elif wall_affected:
        ensemble_status = "diagnostic_wall_affected"
    else:
        ensemble_status = str(args.ensemble)

    manifest = {
        "schema": "stage_d_extraction_manifest_v1",
        "run_id": str(run_id),
        "ensemble": str(args.ensemble),
        "ensemble_status": ensemble_status,
        "selection": str(args.selection),
        "phase": phase,
        "grid_mode": grid_mode,
        "grid_arg": str(grid_arg),
        "window_order_by_center": window_order_by_center,
        "neighbor_overlap_by_center": neighbor_overlap_by_center,
        "temperature_K": float(temperature_k),
        "k_harmonic": float(k_harmonic),
        "k_amber": float(0.5 * k_harmonic),
        "max_min_bond_A": float(max_min_bond),
        "warn_min_bond_A": float(warn_min_bond),
        "integrity_gate_bypassed": bool(integrity_gate_bypassed),
        "integrity_gate_passed": bool(integrity_gate_passed),
        "dissociated_windows": dissociated_windows,
        "server_health_unverified_windows": server_health_unverified,
        "topology_gate_passed": bool(topology_gate_passed),
        "topology_broken_windows": topology_broken_windows,
        "topology_reference": {"file": topo_ref_path.name, "sha256": sha256_file(topo_ref_path)},
        "max_xh_A": float(max_xh),
        "min_heavy_pair_A": float(min_heavy_pair),
        "max_bond_ratio": float(max_bond_ratio),
        "topology_reference_bonds": [
            [int(i) + 1, int(k) + 1, round(float(d), 4)] for i, k, d in topo_ref_bonds
        ],
        "wall_enabled": bool(wall_cfg["enabled"]),
        "wall_affected": bool(wall_affected),
        "wall_margin_A": wall_cfg["margin_A"],
        "wall_k_amber": float(wall_cfg["k_amber"]),
        "wall_width_A": float(wall_cfg["width_A"]),
        "wall_r3_per_window": (
            [round(float(x), 6) for x in wall_cfg["r3_per_window"]]
            if wall_cfg["enabled"]
            else None
        ),
        "wall_contacts_per_window": [int(x) for x in wall_contacts_per_window],
        "wall_retained_contacts_per_window": [int(x) for x in wall_retained_contacts_per_window],
        "wall_contact_fraction_per_window": [round(float(x), 8) for x in wall_contact_fraction_per_window],
        "wall_contacts_total_eq": total_eq_contacts,
        "wall_contacts_total_discarded_dumpave": total_discarded_dumpave_contacts,
        "wall_contacts_total_discarded_geometries": total_discarded_geom_contacts,
        "wall_contacts_total_dumpave": total_dumpave_contacts,
        "wall_contacts_total_retained": total_retained_contacts,
        "wall_contacts_total_geometries": total_geom_contacts,
        "wall_cross_window_contacts": wall_cross_window_contacts,
        "rc_json": {
            "n_windows": int(len(centers)),
            "grid_mode": grid_mode,
            "range_A": [float(np.min(centers)), float(np.max(centers))],
            "reactant_edge_A": float(np.min(centers)),
            "product_edge_A": float(np.max(centers)),
            "sha256": rc_sha256,
        },
        "mace_model": run_manifest.get("mace_model"),
        "mace_model_commit": run_manifest.get("mace_model_commit"),
        "mace_model_sha256": hamiltonian_prov["mace_model_sha256"] or run_manifest.get("mace_model_sha256"),
        "emle_model": run_manifest.get("emle_model"),
        "emle_model_sha256": hamiltonian_prov["emle_model_sha256"] or run_manifest.get("emle_model_sha256"),
        "hamiltonian_provenance": hamiltonian_prov,
        "dtype": run_manifest.get("dtype", "float32"),
        "device": run_manifest.get("device"),
        "software_versions": _collect_software_versions(),
        "seed": int(args.seed),
        "equil_ps": float(args.equil_ps),
        "equil_frac": float(args.equil_frac),
        "n_per_window_requested": int(args.n_per_window),
        "allow_missing_windows": bool(args.allow_missing_windows),
        "missing_windows": missing_windows,
        "empty_windows": empty_windows,
        "incomplete_parts": all_incomplete_parts,
        "incomplete_captures": all_incomplete_captures,
        "outputs": {
            "ml_full_npz": full_npz_path.name,
            "ml_decorr_npz": decorr_npz_path.name,
            "frames_extxyz": extxyz_path.name if selected_frames else None,
            "frames_pc_npz": pc_path_out.name if (selected_frames and phase == "water") else None,
        },
        "wham_check": wham_check,
        "reactant_edge_warning": wham_check.get("reactant_edge_warning"),
        "warnings": warnings_list,
        "per_window": per_window_stats,
        "frames": frame_meta_rows,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Extract Stage D ML/MM PMF inputs and Stage B2/C/E snapshots.")
    p.add_argument("run_dir", help="Stage D run directory produced by d_prepare.py")
    p.add_argument("--phase", choices=("gas", "water"), required=True)
    p.add_argument("--outdir", required=True, help="Output directory for extracted files")
    p.add_argument("--rc-json", default=None, help="Override path to rc.json (default: <run_dir>/rc.json)")
    p.add_argument(
        "--grid",
        choices=("auto", "base", "extended"),
        default="auto",
        help=(
            "Umbrella window grid: 'auto' uses extended phase grid if any window >= len(base) "
            "is present on disk or in run_manifest.json, else base 0..45 (default: auto)"
        ),
    )
    p.add_argument("--run-id", default=None, help="Override run_id (default: from run_manifest.json)")
    p.add_argument("--ensemble", choices=("production", "diagnostic"), default="production")
    p.add_argument("--selection", choices=("random", "active"), default="random",
                   help="random = unbiased Stage E inputs; active = separate active_frames.* files")
    p.add_argument("--equil-ps", type=float, default=0.0, help="Discard initial equilibration time (ps)")
    p.add_argument("--equil-frac", type=float, default=0.0, help="Discard initial fraction of samples [0, 1)")
    p.add_argument("--n-per-window", type=int, default=20, help="Max decorrelated snapshots per window")
    p.add_argument("--seed", type=int, default=2026, help="RNG seed for uniform random subsampling")
    p.add_argument("--rc-tol", type=float, default=0.002,
                   help="Max allowed |RC(snapshot) - RC(DUMPAVE)| in Angstrom (default 0.002)")
    p.add_argument("--max-min-bond", type=float, default=DEFAULT_MAX_MIN_BOND_A,
                   help="Max allowed min(d(O3-C4), d(C1-C6)) in Angstrom before failing integrity gate (default 3.0)")
    p.add_argument("--warn-min-bond", type=float, default=DEFAULT_WARN_MIN_BOND_A,
                   help="Early-warning threshold on min(d(O3-C4), d(C1-C6)) in Angstrom (default 2.5)")
    p.add_argument("--allow-dissociated", action="store_true",
                   help="Explicit diagnostic bypass when reactive-bond integrity gate detects dissociation")
    p.add_argument("--topology-ref", default=None,
                   help="Reference XYZ for the H -> heavy-atom topology gate (default: system/reactant.xyz)")
    p.add_argument("--max-xh", type=float, default=DEFAULT_MAX_XH_A,
                   help="Max distance (A) from any H to its heavy atom before the topology gate fails (default 1.6)")
    p.add_argument("--max-bond-ratio", type=float, default=DEFAULT_MAX_BOND_RATIO,
                   help="Max stretch of each non-reactive reference heavy-atom bond, as a multiple of its "
                        "reference length (default 1.35)")
    p.add_argument("--min-heavy-pair", type=float, default=DEFAULT_MIN_HEAVY_PAIR_A,
                   help="Min allowed heavy-atom pair distance (A) in captures (default 1.0)")
    p.add_argument("--allow-missing-windows", action="store_true",
                   help="Allow missing or empty post-equilibration windows in --ensemble production")
    p.add_argument("--wham-bins", type=int, default=80)
    p.add_argument("--wham-ts-window", type=float, nargs=2, default=list(pmf.DEFAULT_TS_WINDOW))
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if not (0.0 <= args.equil_frac < 1.0):
        sys.stderr.write("ERROR: --equil-frac must be in [0, 1)\n")
        return 1
    if args.equil_ps < 0.0:
        sys.stderr.write("ERROR: --equil-ps must be >= 0\n")
        return 1
    if args.n_per_window < 1:
        sys.stderr.write("ERROR: --n-per-window must be >= 1\n")
        return 1
    if not math.isfinite(args.max_min_bond) or args.max_min_bond <= 0.0:
        sys.stderr.write("ERROR: --max-min-bond must be finite and > 0\n")
        return 1
    if not math.isfinite(args.warn_min_bond) or args.warn_min_bond <= 0.0:
        sys.stderr.write("ERROR: --warn-min-bond must be finite and > 0\n")
        return 1
    try:
        manifest = extract(args)
    except (ValueError, FileNotFoundError, make_stage_e_input.InputError) as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 1
    print(
        f"Extracted Stage D {manifest['phase']} ({manifest['selection']}, {manifest['ensemble']}): "
        f"{len(manifest['per_window'])} window(s), {len(manifest['frames'])} snapshot(s), "
        f"WHAM={manifest['wham_check']['status']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
