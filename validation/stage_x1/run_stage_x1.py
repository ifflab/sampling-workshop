#!/usr/bin/env python3
"""Stage X1: End-to-end ORCA 6.1.0 r2SCAN-3c B2 pipeline and electrostatic-embedding verification.

Executes Proposal #26 checks using the merged Stage A structures (`system/`) and merged Stage B2
scripts (`scripts/b2_make_inputs.py`, `scripts/b2_parse.py`):
  1. Builds 3 gas stationary-point frames (reactant, ts, product) and 3 solvated frames
     (x1_water_q100, x1_water_q050, x1_water_q000) using exact Wigner-Seitz triclinic minimum-image
     wrapping of the truncated octahedron water box (12.0 A any-atom cutoff, 414 intact OPC3 waters).
  2. Runs `scripts/b2_make_inputs.py --keywords-from system/orca/reactant.inp`, executes ORCA jobs,
     and parses both phases with `scripts/b2_parse.py`.
  3. Runs decisive diagnostic controls in a separate scratch folder (outside the B2 dataset):
     - Matched `! DoEQ` control vs analytic point-charge self-interaction E_pcpc.
     - Charge lambda-scaling (q=0.0, 0.5, 1.0) decomposition into static (a) and induction (b).
     - Central finite-difference force verification (atom 0 / C1, dx = +-0.005 A) vs b2_parse.py.
     - Optional default EMLE cross-check via `scripts/c_emle.py`.

Pure numpy + standard library (plus ORCA binary; optional EMLE Python environment for c_emle.py).
All ORCA scratch files are written exclusively under `--workdir`.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import numpy as np


EV_TO_KCAL_MOL = 96.48533212331002 / 4.184  # CODATA 2018 (exact 1 cal = 4.184 J)
HARTREE_TO_KCAL_MOL = 627.5094740631
AMBER_CHARGE_SCALE = 18.2223  # Amber prmtop CHARGE unit conversion to elementary charge e
WATER_CUTOFF_ANG = 12.0
FD_STEP_ANG = 0.005


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_xyz(path: Path):
    lines = path.read_text(encoding="utf-8").splitlines()
    n = int(lines[0].strip())
    symbols, coords = [], []
    for ln in lines[2:2 + n]:
        parts = ln.split()
        symbols.append(parts[0])
        coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return symbols, np.asarray(coords, dtype=float)


def compute_rc(pos: np.ndarray) -> float:
    """Reaction coordinate RC = d(O3-C4) - d(C1-C6) in Angstrom (0-based indices 2,3 and 0,5)."""
    d_o3_c4 = float(np.linalg.norm(pos[2] - pos[3]))
    d_c1_c6 = float(np.linalg.norm(pos[0] - pos[5]))
    return d_o3_c4 - d_c1_c6


def read_amber_prmtop(prmtop_path: Path):
    """Parse Amber prmtop CHARGE, RESIDUE_LABEL, RESIDUE_POINTER, ATOMIC_NUMBER using numpy only."""
    sections = {}
    cur = None
    with prmtop_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("%FLAG"):
                cur = line.split()[1]
                sections[cur] = []
            elif line.startswith("%"):
                continue
            elif cur is not None:
                sections[cur].append(line.rstrip("\n"))

    def parse_fixed_floats(lines, width=16):
        vals = []
        for ln in lines:
            for i in range(0, len(ln), width):
                s = ln[i:i + width].strip()
                if s:
                    vals.append(float(s))
        return np.asarray(vals, dtype=float)

    def parse_fixed_ints(lines, width=8):
        vals = []
        for ln in lines:
            for i in range(0, len(ln), width):
                s = ln[i:i + width].strip()
                if s:
                    vals.append(int(s))
        return np.asarray(vals, dtype=int)

    def parse_fixed_str(lines, width=4):
        vals = []
        for ln in lines:
            for i in range(0, len(ln), width):
                s = ln[i:i + width].strip()
                if s:
                    vals.append(s)
        return vals

    charges = parse_fixed_floats(sections["CHARGE"]) / AMBER_CHARGE_SCALE
    res_labels = parse_fixed_str(sections["RESIDUE_LABEL"])
    res_ptrs = parse_fixed_ints(sections["RESIDUE_POINTER"]) - 1  # 0-based atom start index
    atomic_nums = parse_fixed_ints(sections["ATOMIC_NUMBER"])
    return charges, res_labels, res_ptrs, atomic_nums


def read_amber_rst7(rst7_path: Path):
    """Read coordinates (n_atoms, 3) and box (a, b, c, alpha, beta, gamma) from Amber ASCII rst7."""
    lines = rst7_path.read_text(encoding="utf-8").splitlines()
    n_atoms = int(lines[1].split()[0])
    n_coord_lines = (3 * n_atoms + 5) // 6
    vals = []
    for ln in lines[2:2 + n_coord_lines]:
        for i in range(0, len(ln), 12):
            s = ln[i:i + 12].strip()
            if s:
                vals.append(float(s))
    coords = np.asarray(vals[:3 * n_atoms], dtype=float).reshape(n_atoms, 3)
    box_line = next(ln for ln in reversed(lines) if ln.strip())
    box = np.asarray([float(box_line[i:i + 12]) for i in range(0, 72, 12)], dtype=float)
    return coords, box


def triclinic_box_vectors(box: np.ndarray) -> np.ndarray:
    """Amber/OpenMM triclinic box vectors (rows a, b, c) in Angstrom from (a, b, c, alpha, beta, gamma)."""
    a, b, c, alpha, beta, gamma = [float(x) for x in box]
    ar, br, gr = map(math.radians, (alpha, beta, gamma))
    ca, cb, cg = math.cos(ar), math.cos(br), math.cos(gr)
    sg = math.sin(gr)
    v1 = np.array([a, 0.0, 0.0])
    v2 = np.array([b * cg, b * sg, 0.0])
    cx = c * cb
    cy = c * (ca - cb * cg) / sg
    cz = math.sqrt(max(c * c - cx * cx - cy * cy, 0.0))
    v3 = np.array([cx, cy, cz])
    return np.vstack([v1, v2, v3])


def extract_water_shell(prmtop_path: Path, rst7_path: Path, cutoff: float = WATER_CUTOFF_ANG):
    """Extract intact OPC3 water molecules within `cutoff` A (any water atom to any solute atom)
    using exact Wigner-Seitz triclinic minimum-image wrapping for the truncated octahedron box.
    """
    charges, res_labels, res_ptrs, atomic_nums = read_amber_prmtop(prmtop_path)
    coords, box = read_amber_rst7(rst7_path)
    box_mat = triclinic_box_vectors(box)
    box_inv = np.linalg.inv(box_mat)

    # All 27 adjacent integer lattice shifts for exact Wigner-Seitz minimum-image reduction
    grid = np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1])).T.reshape(-1, 3)
    shifts_cart = grid @ box_mat

    n_atoms = len(charges)
    res_ends = np.append(res_ptrs[1:], n_atoms)
    if res_labels[0] != "AVE" or res_ends[0] != 14:
        raise ValueError(f"Unexpected solute residue: {res_labels[0]} ({res_ends[0]} atoms)")

    sol_pos = coords[:14].copy()
    sol_nums = atomic_nums[:14].copy()
    sol_center = sol_pos.mean(axis=0)

    sel_q, sel_pos = [], []
    min_atom_dist = float("inf")
    max_sel_min_dist = 0.0
    max_oh_bond = 0.0
    n_waters_total = 0
    n_waters_sel = 0

    for label, start, end in zip(res_labels[1:], res_ptrs[1:], res_ends[1:]):
        if label != "WAT" or (end - start) != 3:
            raise ValueError(f"Unexpected solvent residue {label} with {end - start} atoms")
        n_waters_total += 1
        p = coords[start:end].copy()
        # Ensure water molecule is internally intact relative to oxygen (index 0)
        for j in (1, 2):
            dv = p[j] - p[0]
            frac = dv @ box_inv
            dv_cand = (frac - np.round(frac)) @ box_mat + shifts_cart
            best = int(np.argmin(np.sum(dv_cand * dv_cand, axis=1)))
            p[j] = p[0] + dv_cand[best]
            max_oh_bond = max(max_oh_bond, float(np.linalg.norm(p[j] - p[0])))

        # Exact Wigner-Seitz minimum-image shift of whole water relative to solute centroid
        dv_o = p[0] - sol_center
        frac_o = dv_o @ box_inv
        base_shift = -np.round(frac_o) @ box_mat
        dv_cand = (frac_o - np.round(frac_o)) @ box_mat + shifts_cart
        best = int(np.argmin(np.sum(dv_cand * dv_cand, axis=1)))
        p_img = p + base_shift + shifts_cart[best]

        dists = np.linalg.norm(p_img[:, None, :] - sol_pos[None, :, :], axis=-1)
        d_min = float(dists.min())
        if d_min <= cutoff:
            n_waters_sel += 1
            min_atom_dist = min(min_atom_dist, d_min)
            max_sel_min_dist = max(max_sel_min_dist, d_min)
            sel_q.append(charges[start:end])
            sel_pos.append(p_img)

    q_arr = np.concatenate(sel_q)
    pos_arr = np.concatenate(sel_pos, axis=0)
    meta = {
        "n_waters_total_in_box": n_waters_total,
        "n_waters_selected": n_waters_sel,
        "n_mm_sites": int(len(q_arr)),
        "cutoff_A": float(cutoff),
        "total_mm_charge_e": float(q_arr.sum()),
        "min_solute_mm_dist_A": min_atom_dist,
        "max_selected_water_min_dist_A": max_sel_min_dist,
        "max_water_OH_bond_A": max_oh_bond,
        "box_params_A_deg": [float(x) for x in box],
        "box_volume_A3": float(abs(np.linalg.det(box_mat))),
    }
    return sol_nums, sol_pos, q_arr, pos_arr, meta


def compute_analytic_pcpc_eh(q: np.ndarray, pos_ang: np.ndarray, bohr_to_ang: float):
    """Compute exact Coulomb self-energy E_pcpc = sum_{i<j} q_i q_j / r_ij in Hartree,
    returning (total_Eh, intra_water_Eh, inter_water_Eh)."""
    pos_bohr = np.asarray(pos_ang, dtype=np.float64) / bohr_to_ang
    q = np.asarray(q, dtype=np.float64)
    n = len(q)
    # Pairwise distances using float64 matrix (1242x1242 ~ 12 MB, exact and fast)
    diff = pos_bohr[:, None, :] - pos_bohr[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    iu, ju = np.triu_indices(n, k=1)
    pair_e = (q[iu] * q[ju]) / dist[iu, ju]
    total_eh = float(np.sum(pair_e))
    same_water = (iu // 3) == (ju // 3)
    intra_eh = float(np.sum(pair_e[same_water]))
    inter_eh = float(np.sum(pair_e[~same_water]))
    return total_eh, intra_eh, inter_eh


def run_orca_job(orca_bin: str, inp_path: Path):
    """Run one ORCA input file inside its own directory and write <stem>.out."""
    out_path = inp_path.with_suffix(".out")
    t0 = time.monotonic()
    with out_path.open("w", encoding="utf-8") as fh:
        proc = subprocess.run(
            [orca_bin, inp_path.name],
            cwd=str(inp_path.parent),
            stdout=fh,
            stderr=subprocess.STDOUT,
            check=False,
        )
    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"ORCA failed ({proc.returncode}) on {inp_path.name} in {inp_path.parent}")
    return str(inp_path.name), elapsed


def extract_orca_headers(out_text: str):
    """Extract sanitized ORCA Program Version line and echoed '!' keyword line(s)."""
    ver_line = None
    for ln in out_text.splitlines():
        if "Program Version" in ln:
            ver_line = ln.strip()
            break
    echo_lines = [
        ln.strip() for ln in out_text.splitlines()
        if re.match(r"^\s*\|\s*\d+>\s*!", ln)
    ]
    return ver_line, echo_lines


def parse_orca_final_energy_eh(out_text: str) -> float:
    m = re.findall(r"FINAL SINGLE POINT ENERGY\s+([-+]?\d+\.\d+)", out_text)
    if not m:
        raise ValueError("FINAL SINGLE POINT ENERGY not found in ORCA output")
    return float(m[-1])


def main(argv=None):
    default_repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=default_repo,
                        help="Repository root containing system/ and scripts/")
    parser.add_argument("--workdir", type=Path, required=True,
                        help="Scratch working directory for ORCA runs (keep outside the repo)")
    parser.add_argument("--orca", default=os.environ.get("ORCA_BIN") or shutil.which("orca") or "orca",
                        help="Path to ORCA 6.1.0 executable")
    parser.add_argument("--workers", type=int, default=6,
                        help="Number of parallel 1-core ORCA single-point jobs")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Optional directory to write results.json and clean inputs/ (e.g. validation/stage_x1)")
    parser.add_argument("--emle-python", default=None,
                        help="Optional Python executable with emle/ase/torch to run scripts/c_emle.py")
    parser.add_argument("--skip-orca", action="store_true",
                        help="Reuse existing ORCA outputs in --workdir instead of re-running ORCA")
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    scripts_dir = repo_root / "scripts"
    system_dir = repo_root / "system"
    sys.path.insert(0, str(scripts_dir))
    import b2_io  # noqa: E402
    import b2_parse  # noqa: E402
    from make_stage_e_input import snapshot_digest  # noqa: E402

    workdir = args.workdir.resolve()
    b2_input_dir = workdir / "b2_input"
    b2_jobs_dir = workdir / "b2_jobs"
    b2_parsed_dir = workdir / "b2_parsed"
    diag_dir = workdir / "diagnostics"
    for d in (b2_input_dir, b2_jobs_dir, b2_parsed_dir, diag_dir):
        d.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ 1. Build Stage X1 frames
    gas_specs = [
        ("x1_gas_reactant", system_dir / "reactant.xyz", "reactant"),
        ("x1_gas_ts", system_dir / "ts.xyz", "ts"),
        ("x1_gas_product", system_dir / "product.xyz", "product"),
    ]
    frames = []
    for fid, xyz_path, _ in gas_specs:
        syms, pos = read_xyz(xyz_path)
        frames.append({
            "symbols": syms,
            "pos": pos,
            "arrays": {},
            "info": {
                "frame_id": fid,
                "source_id": "x1_stage_a",
                "window_id": 0,
                "rc": compute_rc(pos),
                "phase": "gas",
                "selected": 1,
            },
        })

    sol_nums, sol_pos, q100, mm_pos, water_meta = extract_water_shell(
        system_dir / "water.prmtop",
        system_dir / "water.rst7",
        cutoff=WATER_CUTOFF_ANG,
    )
    sol_syms = [b2_io.ELEMENTS[int(z)] for z in sol_nums]
    water_rc = compute_rc(sol_pos)

    water_scales = [
        ("x1_water_q100", 1.0),
        ("x1_water_q050", 0.5),
        ("x1_water_q000", 0.0),
    ]
    pc_ids, pc_qs, pc_poss = [], [], []
    for fid, scale in water_scales:
        frames.append({
            "symbols": sol_syms,
            "pos": sol_pos,
            "arrays": {},
            "info": {
                "frame_id": fid,
                "source_id": "x1_stage_a",
                "window_id": 0,
                "rc": water_rc,
                "phase": "water",
                "selected": 1,
            },
        })
        pc_ids.append(fid)
        pc_qs.append(q100 * scale)
        pc_poss.append(mm_pos)

    frames_path = b2_input_dir / "frames.extxyz"
    frames_pc_path = b2_input_dir / "frames_pc.npz"
    b2_io.write_extxyz(str(frames_path), frames)
    b2_io.save_pc(str(frames_pc_path), pc_ids, pc_qs, pc_poss)

    # ------------------------------------------------------------------ 2. Run real b2_make_inputs.py
    make_cmd = [
        sys.executable,
        str(scripts_dir / "b2_make_inputs.py"),
        str(frames_path),
        "--pc", str(frames_pc_path),
        "--outdir", str(b2_jobs_dir),
        "--keywords-from", str(system_dir / "orca" / "reactant.inp"),
        "--nprocs", "1",
    ]
    make_res = subprocess.run(make_cmd, capture_output=True, text=True, check=True)
    manifest = json.loads((b2_jobs_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest_by_id = {e["frame_id"]: e for e in manifest["frames"]}

    # ------------------------------------------------------------------ 3. Build diagnostic jobs
    q100_jobdir = b2_jobs_dir / manifest_by_id["x1_water_q100"]["jobdir"]
    q100_emb_pc_text = (q100_jobdir / "emb.pc").read_text(encoding="utf-8")
    q100_emb_inp_text = (q100_jobdir / "emb.inp").read_text(encoding="utf-8")

    # 3a. Matched ! DoEQ control (exact same emb.pc, adding DoEQ to the exact B2 keyword line)
    doeq_dir = diag_dir / "doeq"
    doeq_dir.mkdir(parents=True, exist_ok=True)
    (doeq_dir / "emb.pc").write_text(q100_emb_pc_text, encoding="utf-8")
    doeq_inp_text = q100_emb_inp_text.replace(
        "! r2SCAN-3c TightSCF EnGrad",
        "! r2SCAN-3c TightSCF DoEQ EnGrad",
        1,
    )
    if "DoEQ" not in doeq_inp_text:
        raise RuntimeError("Failed to inject DoEQ into matched control input")
    doeq_inp = doeq_dir / "x1_water_q100_doeq.inp"
    doeq_inp.write_text(doeq_inp_text, encoding="utf-8")

    # 3b. Central finite-difference force check on x1_water_q100 solute (atom 0 / C1, x +- 0.005 A)
    def make_vac_sp_inp(pos_arr: np.ndarray) -> str:
        lines = ["! r2SCAN-3c TightSCF", "* xyz 0 1"]
        lines += [f"{s} {x:.10f} {y:.10f} {z:.10f}" for s, (x, y, z) in zip(sol_syms, pos_arr)]
        lines.append("*")
        return "\n".join(lines) + "\n"

    fd_plus_dir = diag_dir / "fd_plus"
    fd_minus_dir = diag_dir / "fd_minus"
    fd_plus_dir.mkdir(parents=True, exist_ok=True)
    fd_minus_dir.mkdir(parents=True, exist_ok=True)
    pos_plus = sol_pos.copy()
    pos_plus[0, 0] += FD_STEP_ANG
    pos_minus = sol_pos.copy()
    pos_minus[0, 0] -= FD_STEP_ANG
    fd_plus_inp = fd_plus_dir / "fd_plus.inp"
    fd_minus_inp = fd_minus_dir / "fd_minus.inp"
    fd_plus_inp.write_text(make_vac_sp_inp(pos_plus), encoding="utf-8")
    fd_minus_inp.write_text(make_vac_sp_inp(pos_minus), encoding="utf-8")

    # ------------------------------------------------------------------ 4. Execute ORCA jobs
    b2_jobs_rel = [ln.strip() for ln in (b2_jobs_dir / "jobs.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    all_inps = [b2_jobs_dir / rel for rel in b2_jobs_rel] + [doeq_inp, fd_plus_inp, fd_minus_inp]

    timings = {}
    if not args.skip_orca:
        t_all = time.monotonic()
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = {pool.submit(run_orca_job, args.orca, p): p for p in all_inps}
            for fut in as_completed(futs):
                p = futs[fut]
                name, dt = fut.result()
                rel_key = str(p.relative_to(workdir))
                timings[rel_key] = round(dt, 3)
        total_wall_s = round(time.monotonic() - t_all, 3)
    else:
        total_wall_s = None

    # ------------------------------------------------------------------ 5. Run real b2_parse.py
    parse_gas_cmd = [
        sys.executable, str(scripts_dir / "b2_parse.py"),
        str(b2_jobs_dir),
        "--frames", str(frames_path),
        "--phase", "gas",
        "--name", "gas",
        "--outdir", str(b2_parsed_dir),
    ]
    parse_water_cmd = [
        sys.executable, str(scripts_dir / "b2_parse.py"),
        str(b2_jobs_dir),
        "--frames", str(frames_path),
        "--phase", "water",
        "--name", "water",
        "--outdir", str(b2_parsed_dir),
    ]
    parse_gas_res = subprocess.run(parse_gas_cmd, capture_output=True, text=True, check=True)
    parse_water_res = subprocess.run(parse_water_cmd, capture_output=True, text=True, check=True)

    gas_failed_file = b2_parsed_dir / "gas_failed.json"
    water_failed_file = b2_parsed_dir / "water_failed.json"
    if gas_failed_file.exists() or water_failed_file.exists():
        raise RuntimeError("b2_parse.py reported failures!")

    gas_records = {str(r["info"]["frame_id"]): r for r in b2_io.read_extxyz(str(b2_parsed_dir / "gas.extxyz"))}
    water_records = {str(r["info"]["frame_id"]): r for r in b2_io.read_extxyz(str(b2_parsed_dir / "water.extxyz"))}
    water_pc_parsed = b2_io.load_pc(str(b2_parsed_dir / "water_pc.npz"))

    # Read ORCA version and echo headers from real outputs
    reactant_out = (b2_jobs_dir / manifest_by_id["x1_gas_reactant"]["jobdir"] / "vac.out").read_text(encoding="utf-8")
    q100_emb_out = (q100_jobdir / "emb.out").read_text(encoding="utf-8")
    orca_version_line, vac_echo_lines = extract_orca_headers(reactant_out)
    _, emb_echo_lines = extract_orca_headers(q100_emb_out)

    # ------------------------------------------------------------------ 6. Analyze gas check vs Stage A
    stage_a_energies = json.loads((system_dir / "energies.json").read_text(encoding="utf-8"))
    gas_results = {}
    for fid, _, stage_a_key in gas_specs:
        rec = gas_records[fid]
        jobdir = b2_jobs_dir / manifest_by_id[fid]["jobdir"]
        e_eh, grad_eh_bohr, _, _ = b2_parse.parse_engrad((jobdir / "vac.engrad").read_text(encoding="utf-8"))
        ref_eh = float(stage_a_energies["stationary_points"][stage_a_key]["E_Eh"])
        diff_eh = e_eh - ref_eh
        f_vac = rec["arrays"]["forces_vac"]
        gas_results[fid] = {
            "stage_a_key": stage_a_key,
            "rc_A": float(rec["info"]["rc"]),
            "energy_vac_Eh": e_eh,
            "energy_vac_eV": float(rec["info"]["energy_vac"]),
            "stage_a_ref_Eh": ref_eh,
            "diff_vs_stage_a_Eh": diff_eh,
            "diff_vs_stage_a_kcal_mol": diff_eh * HARTREE_TO_KCAL_MOL,
            "max_abs_force_eV_A": float(np.abs(f_vac).max()),
            "rms_force_eV_A": float(np.sqrt(np.mean(f_vac * f_vac))),
            "solute_sha256": snapshot_digest([b2_io.Z_OF[s] for s in rec["symbols"]], rec["pos"]),
            "level": rec["info"]["level"],
        }

    gas_barriers = {
        "ts_minus_reactant_Eh": gas_results["x1_gas_ts"]["energy_vac_Eh"] - gas_results["x1_gas_reactant"]["energy_vac_Eh"],
        "ts_minus_reactant_kcal_mol": (gas_results["x1_gas_ts"]["energy_vac_Eh"] - gas_results["x1_gas_reactant"]["energy_vac_Eh"]) * HARTREE_TO_KCAL_MOL,
        "product_minus_reactant_Eh": gas_results["x1_gas_product"]["energy_vac_Eh"] - gas_results["x1_gas_reactant"]["energy_vac_Eh"],
        "product_minus_reactant_kcal_mol": (gas_results["x1_gas_product"]["energy_vac_Eh"] - gas_results["x1_gas_reactant"]["energy_vac_Eh"]) * HARTREE_TO_KCAL_MOL,
    }

    # ------------------------------------------------------------------ 7. Analyze water + lambda-scaling
    water_results = {}
    for fid, scale in water_scales:
        rec = water_records[fid]
        jobdir = b2_jobs_dir / manifest_by_id[fid]["jobdir"]
        e_vac_eh, g_vac, _, _ = b2_parse.parse_engrad((jobdir / "vac.engrad").read_text(encoding="utf-8"))
        e_emb_eh, g_emb, _, _ = b2_parse.parse_engrad((jobdir / "emb.engrad").read_text(encoding="utf-8"))
        e_int_eh = e_emb_eh - e_vac_eh
        q_p, pos_p = water_pc_parsed[fid]
        f_vac = rec["arrays"]["forces_vac"]
        f_emb = rec["arrays"]["forces_emb"]
        nums = [b2_io.Z_OF[s] for s in rec["symbols"]]
        water_results[fid] = {
            "charge_scale": scale,
            "rc_A": float(rec["info"]["rc"]),
            "n_mm_sites": int(len(q_p)),
            "sum_mm_charge_e": float(q_p.sum()),
            "energy_vac_Eh": e_vac_eh,
            "energy_emb_Eh": e_emb_eh,
            "e_int_Eh": e_int_eh,
            "energy_vac_eV": float(rec["info"]["energy_vac"]),
            "energy_emb_eV": float(rec["info"]["energy_emb"]),
            "e_int_eV": float(rec["info"]["e_int"]),
            "e_int_kcal_mol": float(rec["info"]["e_int"]) * EV_TO_KCAL_MOL,
            "max_abs_force_vac_eV_A": float(np.abs(f_vac).max()),
            "max_abs_force_emb_eV_A": float(np.abs(f_emb).max()),
            "max_abs_delta_force_eV_A": float(np.abs(f_emb - f_vac).max()),
            "solute_sha256": snapshot_digest(nums, rec["pos"]),
            "snapshot_sha256": snapshot_digest(nums, rec["pos"], q_p, pos_p),
            "level": rec["info"]["level"],
        }

    e_int_000_eh = water_results["x1_water_q000"]["e_int_Eh"]
    e_int_050_eh = water_results["x1_water_q050"]["e_int_Eh"]
    e_int_100_eh = water_results["x1_water_q100"]["e_int_Eh"]
    # e_int(lambda) = a * lambda + b * lambda^2 (neglecting lambda^3 hyperpolarizability)
    a_static_eh = 4.0 * e_int_050_eh - e_int_100_eh
    b_pol_eh = 2.0 * e_int_100_eh - 4.0 * e_int_050_eh

    # ------------------------------------------------------------------ 8. Analyze DoEQ control vs analytic E_pcpc
    q_ser, pos_ser = b2_parse.read_pc_file(q100_emb_pc_text)
    e_pcpc_total_eh, e_pcpc_intra_eh, e_pcpc_inter_eh = compute_analytic_pcpc_eh(
        q_ser, pos_ser, b2_io.BOHR_TO_ANG
    )
    orca_bohr_to_ang_codata1998 = 0.5291772083
    e_pcpc_codata1998_eh, _, _ = compute_analytic_pcpc_eh(
        q_ser, pos_ser, orca_bohr_to_ang_codata1998
    )
    doeq_out_text = doeq_inp.with_suffix(".out").read_text(encoding="utf-8")
    if not b2_parse.terminated_ok(doeq_out_text):
        raise RuntimeError("DoEQ control ORCA job did not terminate normally")
    e_doeq_eh, g_doeq, _, _ = b2_parse.parse_engrad(doeq_inp.with_suffix(".engrad").read_text(encoding="utf-8"))
    e_def_eh, g_def, _, _ = b2_parse.parse_engrad((q100_jobdir / "emb.engrad").read_text(encoding="utf-8"))
    diff_doeq_eh = e_doeq_eh - e_def_eh
    doeq_residual_eh = diff_doeq_eh - e_pcpc_total_eh
    doeq_residual_codata1998_eh = diff_doeq_eh - e_pcpc_codata1998_eh

    doeq_results = {
        "n_mm_sites": int(len(q_ser)),
        "E_emb_default_Eh": e_def_eh,
        "E_emb_DoEQ_Eh": e_doeq_eh,
        "E_DoEQ_minus_default_Eh": diff_doeq_eh,
        "E_pcpc_analytic_total_Eh": e_pcpc_total_eh,
        "E_pcpc_analytic_intra_water_Eh": e_pcpc_intra_eh,
        "E_pcpc_analytic_inter_water_Eh": e_pcpc_inter_eh,
        "residual_DoEQ_minus_pcpc_Eh": doeq_residual_eh,
        "residual_DoEQ_minus_pcpc_eV": doeq_residual_eh * b2_io.HARTREE_TO_EV,
        "E_pcpc_analytic_orca_bohr_codata1998_Eh": e_pcpc_codata1998_eh,
        "residual_DoEQ_minus_pcpc_orca_bohr_Eh": doeq_residual_codata1998_eh,
        "E_DoEQ_minus_default_eV": diff_doeq_eh * b2_io.HARTREE_TO_EV,
        "E_pcpc_analytic_total_eV": e_pcpc_total_eh * b2_io.HARTREE_TO_EV,
        "max_abs_qm_grad_diff_Eh_bohr": float(np.abs(g_doeq - g_def).max()),
    }

    lambda_scaling = {
        "e_int_q000_Eh": e_int_000_eh,
        "e_int_q000_eV": e_int_000_eh * b2_io.HARTREE_TO_EV,
        "e_int_q050_Eh": e_int_050_eh,
        "e_int_q050_eV": e_int_050_eh * b2_io.HARTREE_TO_EV,
        "e_int_q050_kcal_mol": e_int_050_eh * HARTREE_TO_KCAL_MOL,
        "e_int_q100_Eh": e_int_100_eh,
        "e_int_q100_eV": e_int_100_eh * b2_io.HARTREE_TO_EV,
        "e_int_q100_kcal_mol": e_int_100_eh * HARTREE_TO_KCAL_MOL,
        "ratio_q050_over_q100": e_int_050_eh / e_int_100_eh,
        "a_static_Eh": a_static_eh,
        "a_static_eV": a_static_eh * b2_io.HARTREE_TO_EV,
        "a_static_kcal_mol": a_static_eh * HARTREE_TO_KCAL_MOL,
        "b_polarization_Eh": b_pol_eh,
        "b_polarization_eV": b_pol_eh * b2_io.HARTREE_TO_EV,
        "b_polarization_kcal_mol": b_pol_eh * HARTREE_TO_KCAL_MOL,
        "ratio_b_over_E_pcpc": b_pol_eh / e_pcpc_total_eh,
        "max_abs_force_diff_q000_eV_A": water_results["x1_water_q000"]["max_abs_delta_force_eV_A"],
    }

    # ------------------------------------------------------------------ 9. Finite-difference force check
    fd_plus_out = fd_plus_inp.with_suffix(".out").read_text(encoding="utf-8")
    fd_minus_out = fd_minus_inp.with_suffix(".out").read_text(encoding="utf-8")
    if not (b2_parse.terminated_ok(fd_plus_out) and b2_parse.terminated_ok(fd_minus_out)):
        raise RuntimeError("FD ORCA job did not terminate normally")
    e_plus_eh = parse_orca_final_energy_eh(fd_plus_out)
    e_minus_eh = parse_orca_final_energy_eh(fd_minus_out)
    e_plus_ev = e_plus_eh * b2_io.HARTREE_TO_EV
    e_minus_ev = e_minus_eh * b2_io.HARTREE_TO_EV
    f_x_fd_ev_a = -(e_plus_ev - e_minus_ev) / (2.0 * FD_STEP_ANG)
    f_x_fd_eh_bohr = -(e_plus_eh - e_minus_eh) / (2.0 * (FD_STEP_ANG / b2_io.BOHR_TO_ANG))

    _, g_q100_vac, _, _ = b2_parse.parse_engrad((q100_jobdir / "vac.engrad").read_text(encoding="utf-8"))
    f_x_analytic_eh_bohr = float(-g_q100_vac[0, 0])
    f_x_b2_parse_ev_a = float(water_records["x1_water_q100"]["arrays"]["forces_vac"][0, 0])
    fd_diff_ev_a = f_x_b2_parse_ev_a - f_x_fd_ev_a
    fd_rel_err = abs(fd_diff_ev_a) / abs(f_x_fd_ev_a)

    fd_results = {
        "frame_id": "x1_water_q100",
        "atom_index_0based": 0,
        "atom_label": "C1",
        "axis": "x",
        "step_h_A": FD_STEP_ANG,
        "E_plus_Eh": e_plus_eh,
        "E_minus_Eh": e_minus_eh,
        "E_plus_eV": e_plus_ev,
        "E_minus_eV": e_minus_ev,
        "F_x_FD_Eh_bohr": f_x_fd_eh_bohr,
        "F_x_analytic_engrad_Eh_bohr": f_x_analytic_eh_bohr,
        "F_x_FD_eV_A": f_x_fd_ev_a,
        "F_x_b2_parse_eV_A": f_x_b2_parse_ev_a,
        "diff_analytic_minus_FD_eV_A": fd_diff_ev_a,
        "relative_error": fd_rel_err,
        "sign_match": bool(np.sign(f_x_fd_ev_a) == np.sign(f_x_b2_parse_ev_a)),
        "force_conversion_factor_eV_A_per_Eh_bohr": b2_io.HARTREE_TO_EV / b2_io.BOHR_TO_ANG,
    }

    # ------------------------------------------------------------------ 10. Optional c_emle.py cross-check
    emle_results = None
    emle_py = args.emle_python
    if emle_py is None:
        # Try current interpreter if emle is installed
        probe = subprocess.run(
            [sys.executable, "-c", "import emle, ase, torch"],
            capture_output=True, text=True, check=False,
        )
        if probe.returncode == 0:
            emle_py = sys.executable

    if emle_py:
        q100_only_extxyz = diag_dir / "x1_water_q100_only.extxyz"
        b2_io.write_extxyz(str(q100_only_extxyz), [water_records["x1_water_q100"]])
        emle_json_path = diag_dir / "emle_q100.json"
        emle_cmd = [
            emle_py, str(scripts_dir / "c_emle.py"),
            str(q100_only_extxyz),
            "--charges", str(b2_parsed_dir / "water_pc.npz"),
            "--output", str(emle_json_path),
            "--device", "cpu",
        ]
        subprocess.run(emle_cmd, check=True)
        emle_report = json.loads(emle_json_path.read_text(encoding="utf-8"))
        # Also extract static/induced decomposition directly from default_emle
        comp_code = (
            f"import json, sys; sys.path.insert(0, {str(scripts_dir)!r}); "
            f"import b2_io, c_emle; "
            f"r = b2_io.read_extxyz({str(q100_only_extxyz)!r})[0]; "
            f"q, p = b2_io.load_pc({str(b2_parsed_dir / 'water_pc.npz')!r})['x1_water_q100']; "
            f"nums = [b2_io.Z_OF[s] for s in r['symbols']]; "
            f"c = c_emle.default_emle('cpu')(nums, r['pos'], q, p); "
            f"print(json.dumps([float(c[0]), float(c[1])]))"
        )
        comp_proc = subprocess.run([emle_py, "-c", comp_code], capture_output=True, text=True, check=True)
        emle_static_eh, emle_ind_eh = json.loads(comp_proc.stdout.strip().splitlines()[-1])
        row0 = emle_report["frames"][0]
        emle_results = {
            "n_mm_sites": row0["n_mm_sites"],
            "solute_sha256": row0["solute_sha256"],
            "snapshot_sha256": row0["snapshot_sha256"],
            "orca_e_int_eV": row0["reference_eV"],
            "orca_e_int_kcal_mol": row0["reference_eV"] * EV_TO_KCAL_MOL,
            "emle_e_int_eV": row0["predicted_eV"],
            "emle_e_int_kcal_mol": row0["predicted_eV"] * EV_TO_KCAL_MOL,
            "emle_minus_orca_eV": row0["error_eV"],
            "emle_minus_orca_kcal_mol": row0["error_eV"] * EV_TO_KCAL_MOL,
            "emle_static_Eh": emle_static_eh,
            "emle_static_eV": emle_static_eh * b2_io.HARTREE_TO_EV,
            "emle_static_kcal_mol": emle_static_eh * HARTREE_TO_KCAL_MOL,
            "emle_induced_Eh": emle_ind_eh,
            "emle_induced_eV": emle_ind_eh * b2_io.HARTREE_TO_EV,
            "emle_induced_kcal_mol": emle_ind_eh * HARTREE_TO_KCAL_MOL,
            "packages": emle_report["runtime"]["packages"],
        }

    # ------------------------------------------------------------------ 11. Export clean inputs & results.json
    exported_hashes = {}
    if args.output_dir is not None:
        out_dir = args.output_dir.resolve()
        inp_dir = out_dir / "inputs"
        inp_dir.mkdir(parents=True, exist_ok=True)

        export_map = {
            "x1_gas_reactant.inp": (b2_jobs_dir / manifest_by_id["x1_gas_reactant"]["jobdir"] / "vac.inp").read_text(encoding="utf-8"),
            "x1_gas_ts.inp": (b2_jobs_dir / manifest_by_id["x1_gas_ts"]["jobdir"] / "vac.inp").read_text(encoding="utf-8"),
            "x1_gas_product.inp": (b2_jobs_dir / manifest_by_id["x1_gas_product"]["jobdir"] / "vac.inp").read_text(encoding="utf-8"),
            "x1_water_q100_vac.inp": (q100_jobdir / "vac.inp").read_text(encoding="utf-8"),
            "x1_water_q100_emb.pc": q100_emb_pc_text,
            "x1_water_q100_emb.inp": q100_emb_inp_text.replace('%pointcharges "emb.pc"', '%pointcharges "x1_water_q100_emb.pc"'),
            "x1_water_q050_emb.pc": (b2_jobs_dir / manifest_by_id["x1_water_q050"]["jobdir"] / "emb.pc").read_text(encoding="utf-8"),
            "x1_water_q050_emb.inp": (b2_jobs_dir / manifest_by_id["x1_water_q050"]["jobdir"] / "emb.inp").read_text(encoding="utf-8").replace('%pointcharges "emb.pc"', '%pointcharges "x1_water_q050_emb.pc"'),
            "x1_water_q000_emb.pc": (b2_jobs_dir / manifest_by_id["x1_water_q000"]["jobdir"] / "emb.pc").read_text(encoding="utf-8"),
            "x1_water_q000_emb.inp": (b2_jobs_dir / manifest_by_id["x1_water_q000"]["jobdir"] / "emb.inp").read_text(encoding="utf-8").replace('%pointcharges "emb.pc"', '%pointcharges "x1_water_q000_emb.pc"'),
            "x1_water_q100_doeq.inp": doeq_inp_text.replace('%pointcharges "emb.pc"', '%pointcharges "x1_water_q100_emb.pc"'),
        }
        for fname, content in export_map.items():
            (inp_dir / fname).write_text(content, encoding="utf-8")
            exported_hashes[fname] = sha256_text(content)

    summary = {
        "stage": "X1",
        "proposal": "#26",
        "level": b2_io.LEVEL,
        "constants": {
            "hartree_to_eV": b2_io.HARTREE_TO_EV,
            "bohr_to_ang": b2_io.BOHR_TO_ANG,
            "eV_to_kcal_mol": EV_TO_KCAL_MOL,
            "hartree_to_kcal_mol": HARTREE_TO_KCAL_MOL,
        },
        "orca": {
            "version_line": orca_version_line,
            "vac_keyword_echo": vac_echo_lines,
            "emb_keyword_echo": emb_echo_lines,
            "b2_make_inputs_keywords": manifest["keywords"],
        },
        "b2_pipeline": {
            "b2_make_inputs_stdout": make_res.stdout.strip(),
            "b2_parse_gas_stdout": parse_gas_res.stdout.strip(),
            "b2_parse_water_stdout": parse_water_res.stdout.strip(),
            "gas_failures": 0,
            "water_failures": 0,
            "total_orca_wall_seconds": total_wall_s,
        },
        "water_shell": water_meta,
        "gas_frames": gas_results,
        "gas_barriers": gas_barriers,
        "water_frames": water_results,
        "doeq_control": doeq_results,
        "lambda_scaling": lambda_scaling,
        "finite_difference_force": fd_results,
        "emle_crosscheck": emle_results,
        "exported_input_sha256": exported_hashes,
    }

    (workdir / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.output_dir is not None:
        (args.output_dir.resolve() / "results.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )

    print(json.dumps({
        "b2_parse_gas": parse_gas_res.stdout.strip(),
        "b2_parse_water": parse_water_res.stdout.strip(),
        "orca_version_line": orca_version_line,
        "n_waters": water_meta["n_waters_selected"],
        "n_mm_sites": water_meta["n_mm_sites"],
        "e_int_q100_eV": water_results["x1_water_q100"]["e_int_eV"],
        "e_int_q100_kcal_mol": water_results["x1_water_q100"]["e_int_kcal_mol"],
        "doeq_residual_Eh": doeq_results["residual_DoEQ_minus_pcpc_Eh"],
        "fd_diff_eV_A": fd_results["diff_analytic_minus_FD_eV_A"],
        "emle_e_int_eV": emle_results["emle_e_int_eV"] if emle_results else None,
        "wall_s": total_wall_s,
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
