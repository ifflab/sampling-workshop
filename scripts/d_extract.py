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
import make_stage_e_input  # noqa: E402
import pmf  # noqa: E402


_PART_DUMP_RE = re.compile(r"^rc_prod_part(\d+)\.dat$")
_PART_DIR_RE = re.compile(r"^part(\d+)$")
_STEP_DIR_RE = re.compile(r"^step_(\d+)$")
_XYZFILE_RE = re.compile(r"^\s*\*\s*xyzfile\s+\S+\s+\S+\s+(\S+)", re.IGNORECASE)
_XYZ_INLINE_RE = re.compile(r"^\s*\*\s*xyz\s+\S+\s+\S+", re.IGNORECASE)
_PC_RE = re.compile(r'^\s*%pointcharges\s+"?([^"\s]+)"?', re.IGNORECASE)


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
    """Read a sander DUMPAVE file -> (local_steps (M,), rc (M,)).

    Drops sander's duplicate initial step-0 evaluation when ``irest=0`` writes
    two consecutive leading rows with ``step == 0``.
    """
    steps, rcs = [], []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            toks = s.split()
            if len(toks) < 2:
                continue
            try:
                st = int(float(toks[0]))
                val = float(toks[1])
            except ValueError:
                continue
            steps.append(st)
            rcs.append(val)
    if len(steps) >= 2 and steps[0] == 0 and steps[1] == 0:
        steps = steps[1:]
        rcs = rcs[1:]
    return np.asarray(steps, dtype=np.int64), np.asarray(rcs, dtype=float)


def load_window_dumpave(wdir: Path, default_dt_ps: float = 0.001, default_prod_steps: int = 0):
    """Load all production DUMPAVE files for one window in part order."""
    meta_path = wdir / "window_meta.json"
    wmeta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    dt_ps = float(wmeta.get("dt_ps", default_dt_ps))
    prod_steps = int(wmeta.get("prod_steps", default_prod_steps))

    part_files = []
    for p in wdir.iterdir():
        if p.is_file():
            m = _PART_DUMP_RE.match(p.name)
            if m:
                part_files.append((int(m.group(1)), p))
    part_files.sort(key=lambda t: t[0])

    if not part_files and (wdir / "rc_prod.dat").is_file():
        part_files = [(1, wdir / "rc_prod.dat")]

    all_parts, all_local, all_global, all_rc = [], [], [], []
    running_offset = 0
    for part_idx, fpath in part_files:
        lsteps, rcs = parse_dumpave_file(fpath)
        if len(lsteps) == 0:
            continue
        done_path = wdir / f"part{part_idx:02d}_done.json"
        if done_path.is_file():
            done = json.loads(done_path.read_text(encoding="utf-8"))
            offset = int(done.get("step_offset", running_offset))
            nstlim = int(done.get("nstlim", prod_steps))
        else:
            offset = running_offset
            nstlim = prod_steps
        gsteps = offset + lsteps
        all_parts.append(np.full(len(lsteps), part_idx, dtype=np.int64))
        all_local.append(lsteps)
        all_global.append(gsteps)
        all_rc.append(rcs)

        if nstlim > 0:
            running_offset = offset + nstlim
        else:
            stride_est = int(lsteps[1] - lsteps[0]) if len(lsteps) > 1 else 1
            running_offset = int(gsteps[-1]) + max(1, stride_est)

    if not all_rc:
        return {
            "part": np.zeros(0, dtype=np.int64),
            "local_step": np.zeros(0, dtype=np.int64),
            "global_step": np.zeros(0, dtype=np.int64),
            "time_ps": np.zeros(0, dtype=float),
            "rc": np.zeros(0, dtype=float),
            "dt_ps": dt_ps,
            "dump_stride_steps": int(wmeta.get("dumpave_stride", 1)),
        }

    parts = np.concatenate(all_parts)
    local_steps = np.concatenate(all_local)
    global_steps = np.concatenate(all_global)
    rc_vals = np.concatenate(all_rc)
    order = np.argsort(global_steps, kind="mergesort")
    parts = parts[order]
    local_steps = local_steps[order]
    global_steps = global_steps[order]
    rc_vals = rc_vals[order]

    diffs = np.diff(global_steps)
    pos_diffs = diffs[diffs > 0]
    dump_stride = int(np.median(pos_diffs)) if len(pos_diffs) > 0 else int(wmeta.get("dumpave_stride", 1))
    return {
        "part": parts,
        "local_step": local_steps,
        "global_step": global_steps,
        "time_ps": global_steps * dt_ps,
        "rc": rc_vals,
        "dt_ps": dt_ps,
        "dump_stride_steps": max(1, dump_stride),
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
                        return float(s)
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


def discover_snapshots(wdir: Path, dt_ps: float):
    """Find all captured snapshot step directories under <wdir>/snapshots/."""
    snap_root = wdir / "snapshots"
    if not snap_root.is_dir():
        return []
    found = []
    for child in sorted(snap_root.iterdir()):
        if not child.is_dir():
            continue
        m_part = _PART_DIR_RE.match(child.name)
        if m_part:
            part_num = int(m_part.group(1))
            for sdir in sorted(child.iterdir()):
                if sdir.is_dir() and _STEP_DIR_RE.match(sdir.name):
                    found.append((part_num, sdir))
        elif _STEP_DIR_RE.match(child.name):
            found.append((1, child))

    records = []
    for part_fallback, sdir in found:
        meta_path = sdir / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        m_step = _STEP_DIR_RE.match(sdir.name)
        md_step = int(meta["md_step"]) if "md_step" in meta else int(m_step.group(1))
        part = int(meta.get("part", part_fallback))
        time_ps = float(meta["time_ps"]) if "time_ps" in meta else md_step * dt_ps
        server_energy_eh = meta.get("server_energy_Eh")
        if server_energy_eh is None:
            server_energy_eh = _read_engrad_energy(sdir / "orc_job.engrad")
        records.append(
            {
                "dir": sdir,
                "part": part,
                "md_step": md_step,
                "local_step": int(meta.get("local_step", md_step)),
                "time_ps": time_ps,
                "server_energy_Eh": server_energy_eh,
                "meta": meta,
            }
        )
    records.sort(key=lambda r: (r["md_step"], r["part"]))
    return records


def select_decorrelated_snapshots(records, min_spacing_steps: int):
    """Greedily retain snapshots with spacing >= min_spacing_steps (ordered by md_step)."""
    kept = []
    last_step = None
    for rec in sorted(records, key=lambda r: r["md_step"]):
        if last_step is None or (rec["md_step"] - last_step) >= min_spacing_steps:
            kept.append(rec)
            last_step = rec["md_step"]
    return kept


def run_wham_check(rc_all, win_all, centers, k_harmonic, temperature_k, nbins=80, ts_window=(-1.0, 0.5)):
    """Run quick WHAM check via pmf.py and detect reactant-minimum edge pinning."""
    counts = np.bincount(win_all, minlength=len(centers))
    missing_windows = np.flatnonzero(counts == 0).tolist()
    if missing_windows:
        return {
            "status": "skipped",
            "reason": f"{len(missing_windows)}/{len(centers)} windows have no post-equilibration samples",
            "missing_windows": missing_windows,
            "reactant_edge_warning": None,
        }

    lo = float(min(centers.min() - 0.15, np.min(rc_all) - 0.05))
    hi = float(max(centers.max() + 0.15, np.max(rc_all) + 0.05))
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
                    f"(rc = {reactant_rc:.3f} A, grid min = {float(x[fin_idx[0]]):.3f} A); "
                    "consider extending umbrella windows to more negative RC."
                )
            elif i_left >= int(fin_idx[-1]) - 1:
                edge_warning = (
                    f"Reactant minimum lies at the right edge of the sampled RC grid "
                    f"(rc = {reactant_rc:.3f} A, grid max = {float(x[fin_idx[-1]]):.3f} A)."
                )
    elif fin_idx.size > 0:
        # Even if TS window isn't resolved, check global minimum on the left half
        i_min = int(fin_idx[np.argmin(F[fin_idx])])
        reactant_rc = float(x[i_min])
        if i_min <= int(fin_idx[0]) + 1:
            edge_warning = (
                f"Lowest free-energy bin lies at the left edge of the sampled RC grid "
                f"(rc = {reactant_rc:.3f} A, grid min = {float(x[fin_idx[0]]):.3f} A)."
            )
        elif i_min >= int(fin_idx[-1]) - 1:
            edge_warning = (
                f"Lowest free-energy bin lies at the right edge of the sampled RC grid "
                f"(rc = {reactant_rc:.3f} A, grid max = {float(x[fin_idx[-1]]):.3f} A)."
            )

    return {
        "status": "ok",
        "range_A": [round(lo, 4), round(hi, 4)],
        "nbins": int(nbins),
        "barrier_kcal_mol": None if np.isnan(bar) else round(float(bar), 4),
        "ts_rc_A": None if np.isnan(ts_rc) else round(float(ts_rc), 4),
        "reaction_dg_kcal_mol": None if np.isnan(dg) else round(float(dg), 4),
        "reactant_min_rc_A": None if reactant_rc is None else round(reactant_rc, 4),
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


def extract(args):
    run_dir = Path(args.run_dir)
    rc_path = Path(args.rc_json) if args.rc_json else (run_dir / "rc.json")
    if not rc_path.is_file():
        raise FileNotFoundError(f"rc.json not found at {rc_path}")

    centers, k_harmonic, temperature_k = make_stage_e_input.read_rc_json(str(rc_path))
    rc_raw = json.loads(rc_path.read_text(encoding="utf-8"))
    rc_sha256 = sha256_file(rc_path)
    iat = rc_raw["amber_disang"]["iat"]
    rstwt = rc_raw["amber_disang"]["rstwt"]

    run_manifest_path = run_dir / "run_manifest.json"
    run_manifest = (
        json.loads(run_manifest_path.read_text(encoding="utf-8"))
        if run_manifest_path.is_file()
        else {}
    )
    run_id = args.run_id or run_manifest.get("run_id") or run_dir.name
    b2_io.check_label(run_id, "run_id")

    phase = args.phase
    if args.ensemble == "production" and run_id.lower().startswith(make_stage_e_input.PRODUCTION_REJECT_PREFIXES):
        raise ValueError(f"production ensemble cannot use Stage B1-prefixed run_id {run_id!r}")

    phase_dir = run_dir / phase
    if not phase_dir.is_dir():
        raise FileNotFoundError(f"Phase directory not found: {phase_dir}")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    default_dt_ps = float(run_manifest.get("md_settings", {}).get("dt_ps", 0.001))
    default_prod_steps = int(run_manifest.get("md_settings", {}).get("prod_steps", 0))

    full_rc_list, full_win_list = [], []
    decorr_rc_list, decorr_win_list = [], []
    tau_ps_arr = np.full(len(centers), np.nan, dtype=float)
    stride_steps_arr = np.zeros(len(centers), dtype=np.int64)

    per_window_stats = []
    warnings_list = []

    selected_frames = []
    pc_ids, pc_charges, pc_positions = [], [], []
    frame_meta_rows = []

    for w in range(len(centers)):
        win_tag = f"w{w:02d}"
        wdir = phase_dir / win_tag
        if not wdir.is_dir():
            continue

        dump = load_window_dumpave(wdir, default_dt_ps=default_dt_ps, default_prod_steps=default_prod_steps)
        n_total = len(dump["rc"])
        if n_total == 0:
            warnings_list.append(f"window {w} ({win_tag}): no DUMPAVE entries found")
            continue

        frac_cut = int(math.floor(args.equil_frac * n_total))
        time_mask = dump["time_ps"] >= args.equil_ps - 1e-12
        idx_mask = np.arange(n_total) >= frac_cut
        keep_mask = time_mask & idx_mask
        n_discarded = int(np.sum(~keep_mask))
        rc_post = dump["rc"][keep_mask]
        steps_post = dump["global_step"][keep_mask]
        time_post = dump["time_ps"][keep_mask]

        if len(rc_post) == 0:
            warnings_list.append(f"window {w} ({win_tag}): 0 frames remain after equilibration discard")
            continue

        tau_samples = integrated_autocorrelation_samples(rc_post)
        dump_stride = dump["dump_stride_steps"]
        dt_ps = dump["dt_ps"]
        tau_steps = tau_samples * dump_stride
        tau_ps = tau_steps * dt_ps
        stride_samples = max(1, int(math.ceil(2.0 * tau_samples)))
        stride_steps = max(dump_stride, int(math.ceil(2.0 * tau_steps)))
        tau_ps_arr[w] = tau_ps
        stride_steps_arr[w] = stride_steps

        full_rc_list.append(rc_post)
        full_win_list.append(np.full(len(rc_post), w, dtype=np.int64))

        rc_decorr = rc_post[::stride_samples]
        decorr_rc_list.append(rc_decorr)
        decorr_win_list.append(np.full(len(rc_decorr), w, dtype=np.int64))

        # Build DUMPAVE lookup by global_step for exact RC cross-check
        dump_by_step = {int(st): float(val) for st, val in zip(dump["global_step"], dump["rc"])}
        min_post_step = int(steps_post[0])

        # Load and filter captured snapshots
        snaps = discover_snapshots(wdir, dt_ps)
        post_snaps = [
            s for s in snaps
            if s["time_ps"] >= args.equil_ps - 1e-12 and s["md_step"] >= min_post_step
        ]
        decorr_snaps = select_decorrelated_snapshots(post_snaps, stride_steps)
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
        unmatched_steps = []
        for idx in chosen_idx:
            rec = decorr_snaps[int(idx)]
            sdir = rec["dir"]
            symbols, pos, pc_name = _read_qm_from_snapshot(sdir)
            rc_val = compute_rc(pos, iat, rstwt)

            dumpave_matched = rec["md_step"] in dump_by_step
            dumpave_rc = None
            rc_diff = None
            if dumpave_matched:
                dumpave_rc = dump_by_step[rec["md_step"]]
                rc_diff = abs(rc_val - dumpave_rc)
                if rc_diff > args.rc_tol:
                    raise ValueError(
                        f"{win_tag} step {rec['md_step']} (part {rec['part']}): "
                        f"RC mismatch between captured QM geometry ({rc_val:.6f} A) "
                        f"and DUMPAVE ({dumpave_rc:.6f} A), diff={rc_diff:.6f} A > {args.rc_tol}"
                    )
            else:
                unmatched_steps.append(int(rec["md_step"]))

            q, mm_pos = None, None
            n_mm_sites = 0
            if phase == "water":
                pc_path = sdir / (pc_name if pc_name else "ptchrg.xyz")
                if not pc_path.is_file():
                    raise FileNotFoundError(f"{sdir}: water snapshot missing point-charge file {pc_path.name}")
                q, mm_pos = _read_ptchrg(pc_path)
                n_mm_sites = len(q)
                if n_mm_sites == 0:
                    raise ValueError(f"{sdir}: water snapshot has 0 point charges")
            else:
                pc_path = sdir / (pc_name if pc_name else "ptchrg.xyz")
                if pc_path.is_file():
                    q_check, _ = _read_ptchrg(pc_path)
                    if len(q_check) > 0:
                        raise ValueError(f"{sdir}: gas snapshot unexpectedly contains {len(q_check)} point charges")

            frame_id = b2_io.check_id(f"{run_id}_{phase}_{win_tag}_s{rec['md_step']:06d}", "frame_id")
            info = {
                "frame_id": frame_id,
                "source_id": source_id,
                "window_id": int(w),
                "rc": float(rc_val),
                "phase": phase,
                "selected": 1,
                "step": int(rec["md_step"]),
                "time_ps": float(rec["time_ps"]),
                "part": int(rec["part"]),
                "run_id": str(run_id),
                "selection": str(args.selection),
            }
            selected_frames.append({"symbols": symbols, "pos": pos, "arrays": {}, "info": info})
            if phase == "water":
                pc_ids.append(frame_id)
                pc_charges.append(q)
                pc_positions.append(mm_pos)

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
                    "dumpave_rc": None if dumpave_rc is None else round(float(dumpave_rc), 6),
                    "rc_diff_A": None if rc_diff is None else round(float(rc_diff), 8),
                    "dumpave_matched": bool(dumpave_matched),
                    "n_mm_sites": int(n_mm_sites),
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
                "n_available": int(n_avail),
                "n_kept": int(n_kept),
                "unmatched_snapshot_steps": unmatched_steps,
                "rc_mean": round(float(np.mean(rc_post)), 6),
                "rc_std": round(float(np.std(rc_post)), 6),
            }
        )

    if not full_rc_list:
        raise ValueError(f"No post-equilibration DUMPAVE data found under {phase_dir}")

    full_rc = np.concatenate(full_rc_list)
    full_win = np.concatenate(full_win_list)
    decorr_rc = np.concatenate(decorr_rc_list)
    decorr_win = np.concatenate(decorr_win_list)
    kappas = np.full(len(centers), float(k_harmonic), dtype=float)

    # Write ML/MM-only .npz files compatible with scripts/pmf.py
    full_npz_path = outdir / f"{phase}_ml_full.npz"
    decorr_npz_path = outdir / f"{phase}_ml_decorr.npz"
    np.savez(
        full_npz_path,
        rc=full_rc,
        window=full_win,
        centers=centers,
        kappas=kappas,
        temperature=np.array(float(temperature_k)),
        phase=np.array(phase),
        run_id=np.array(str(run_id)),
        ensemble=np.array(str(args.ensemble)),
        n_per_window=np.bincount(full_win, minlength=len(centers)),
    )
    np.savez(
        decorr_npz_path,
        rc=decorr_rc,
        window=decorr_win,
        centers=centers,
        kappas=kappas,
        temperature=np.array(float(temperature_k)),
        phase=np.array(phase),
        run_id=np.array(str(run_id)),
        ensemble=np.array(str(args.ensemble)),
        n_per_window=np.bincount(decorr_win, minlength=len(centers)),
        tau_ps_per_window=tau_ps_arr,
        stride_steps_per_window=stride_steps_arr,
    )

    # Quick WHAM check via pmf.py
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

    manifest = {
        "schema": "stage_d_extraction_manifest_v1",
        "run_id": str(run_id),
        "ensemble": str(args.ensemble),
        "selection": str(args.selection),
        "phase": phase,
        "temperature_K": float(temperature_k),
        "k_harmonic": float(k_harmonic),
        "k_amber": float(0.5 * k_harmonic),
        "rc_json": {
            "n_windows": int(len(centers)),
            "range_A": [float(centers.min()), float(centers.max())],
            "sha256": rc_sha256,
        },
        "mace_model": run_manifest.get("mace_model"),
        "mace_model_commit": run_manifest.get("mace_model_commit"),
        "mace_model_sha256": run_manifest.get("mace_model_sha256"),
        "emle_model": run_manifest.get("emle_model"),
        "emle_model_sha256": run_manifest.get("emle_model_sha256"),
        "dtype": run_manifest.get("dtype", "float32"),
        "device": run_manifest.get("device"),
        "software_versions": _collect_software_versions(),
        "seed": int(args.seed),
        "equil_ps": float(args.equil_ps),
        "equil_frac": float(args.equil_frac),
        "n_per_window_requested": int(args.n_per_window),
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
