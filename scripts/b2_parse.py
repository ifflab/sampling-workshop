#!/usr/bin/env python3
"""Stage B2: parse finished ORCA jobs into labelled data (proposal #9).

Reads <workdir>/manifest.json written by b2_make_inputs.py and the ORCA results next to the
inputs (<jobdir>/vac.out, vac.engrad and, for water frames, emb.out, emb.engrad, where <jobdir> is
the versioned folder named in the manifest). For one
phase it writes
    <outdir>/<name>.extxyz      per frame: frame_id, source_id, window_id, rc, phase, selected,
                                energy_vac, forces_vac and, for water, energy_emb, forces_emb,
                                e_int = energy_emb - energy_vac
    <outdir>/<name>_pc.npz      water only: the point charges of each frame (b2_io.save_pc),
                                read back from the emb.pc that was given to ORCA
    <outdir>/<name>_failed.json only if some frames failed, with the reason
and updates the status of every frame of that phase in the manifest (done / failed: reason).

Units: energies eV, forces eV/A (forces = -gradient), positions A, charges e. The CODATA
constants used are stored in every frame (hartree_to_ev, bohr_to_ang).
A frame is only written if every job terminated normally with SCF converged, the input files
are unchanged since the manifest, the atoms/coordinates in the .engrad match the frame, the
output shows an r2SCAN-3c input and an ORCA version from --orca-versions (default 6.1.0 only;
add 6.1.1 only after the benchmark agreed in #4). The level stored in each frame is built from
the version actually found in the output.
GAFF2 Lennard-Jones is not part of any label.
Requires numpy only.
"""

import argparse
import hashlib
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b2_io  # noqa: E402

FORCE_FACTOR = b2_io.HARTREE_TO_EV / b2_io.BOHR_TO_ANG   # Eh/bohr -> eV/A
COORD_TOL = 1e-5                                          # A

_TITLES = (("number of atoms", "natoms"), ("current total energy", "energy"),
           ("current gradient", "grad"), ("atomic numbers", "atoms"))


class JobError(Exception):
    pass


def parse_engrad(text):
    """Parse an ORCA .engrad file. Returns (energy in Eh, gradient (n,3) in Eh/bohr,
    atomic numbers (n,), coordinates (n,3) in bohr)."""
    sec, data = None, {k: [] for _, k in _TITLES}
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            body = s.lstrip("# ").lower()
            for title, key in _TITLES:
                if title in body:
                    sec = key
                    break
            else:
                if body:
                    sec = None
            continue
        if sec:
            data[sec].append(s.split())
    try:
        n = int(data["natoms"][0][0])
        energy = float(data["energy"][0][0])
        grad = np.array([float(r[0]) for r in data["grad"]])
        atoms = np.array(data["atoms"], float)
    except (IndexError, ValueError) as exc:
        raise JobError(f"unreadable .engrad ({exc})")
    if grad.size != 3 * n or atoms.shape != (n, 4):
        raise JobError("inconsistent number of atoms in .engrad")
    return energy, grad.reshape(n, 3), atoms[:, 0].astype(int), atoms[:, 1:]


def terminated_ok(out_text):
    return "ORCA TERMINATED NORMALLY" in out_text and "SCF NOT CONVERGED" not in out_text.upper()


def read_pc_file(text):
    try:
        rows = text.split("\n")
        n = int(rows[0])
        arr = np.array([r.split() for r in rows[1:1 + n]], float).reshape(n, 4)
    except (IndexError, ValueError) as exc:
        raise JobError(f"unreadable emb.pc ({exc})")
    return arr[:, 0], arr[:, 1:]


def check_output(text, allowed_versions):
    """ORCA version found in the output; checks the method echo. Raises JobError."""
    m = re.search(r"Program Version\s+(\d+\.\d+\.\d+)", text)
    if not m:
        raise JobError("cannot read the ORCA version from the output")
    if m.group(1) not in allowed_versions:
        raise JobError(f"ORCA version {m.group(1)} not in the allowed list {sorted(allowed_versions)}")
    # active keywords of the echoed input: text after '#' is a comment in ORCA
    echo = re.findall(r"^\s*\|\s*\d+>\s*!(.*)$", text, re.M)
    toks = {t.lower() for line in echo for t in line.split("#", 1)[0].split()}
    if "r2scan-3c" not in toks:
        raise JobError("the output does not show an r2SCAN-3c input (outside comments)")
    if "doeq" in toks:
        raise JobError("the input used DoEQ (charge-charge interaction)")
    return m.group(1)


def read_job(jobdir, name, expected_hash, symbols, pos, allowed_versions=("6.1.0",)):
    """Results of one job -> (energy eV, forces eV/A, ORCA version). Raises JobError with the reason."""
    inp = os.path.join(jobdir, name + ".inp")
    out = os.path.join(jobdir, name + ".out")
    eng = os.path.join(jobdir, name + ".engrad")
    for path in (inp, out, eng):
        if not os.path.exists(path):
            raise JobError(f"{os.path.basename(path)} missing")
    with open(inp) as fh:
        if hashlib.sha256(fh.read().encode()).hexdigest() != expected_hash:
            raise JobError(f"{name}.inp changed since the manifest")
    with open(out) as fh:
        out_text = fh.read()
    if not terminated_ok(out_text):
        raise JobError(f"{name}: ORCA did not terminate normally or SCF not converged")
    try:
        version = check_output(out_text, allowed_versions)
    except JobError as exc:
        raise JobError(f"{name}: {exc}")
    with open(eng) as fh:
        energy, grad, z, coords = parse_engrad(fh.read())
    if len(z) != len(symbols) or any(b2_io.Z_OF.get(s, -1) != zi for s, zi in zip(symbols, z)):
        raise JobError(f"{name}: atoms in .engrad differ from the frame")
    if np.abs(coords * b2_io.BOHR_TO_ANG - pos).max() > COORD_TOL:
        raise JobError(f"{name}: coordinates in .engrad differ from the frame")
    return energy * b2_io.HARTREE_TO_EV, -grad * FORCE_FACTOR, version


def process(workdir, frames_path, phase, name, outdir, allowed_versions=("6.1.0",)):
    """Parse all selected frames of one phase. Returns (n_done, failures dict)."""
    manifest_path = os.path.join(workdir, "manifest.json")
    with open(manifest_path) as fh:
        manifest = json.load(fh)
    frames = {str(f["info"]["frame_id"]): f for f in b2_io.read_extxyz(frames_path)}

    records, failures = [], {}
    pc_ids, pc_q, pc_pos = [], [], []
    for entry in manifest["frames"]:
        if entry["phase"] != phase or not entry["selected"]:
            continue
        fid, fr = entry["frame_id"], frames.get(entry["frame_id"])
        jobdir = os.path.join(workdir, entry.get("jobdir", fid))
        try:
            if fr is None:
                raise JobError("frame not found in the frames file")
            e_vac, f_vac, version = read_job(jobdir, "vac", entry["inputs"]["vac.inp"], fr["symbols"],
                                             fr["pos"], allowed_versions)
            info = {"frame_id": fid, "source_id": entry["source_id"], "window_id": entry["window_id"],
                    "rc": entry["rc"], "phase": phase, "selected": entry["selected"],
                    "energy_vac": e_vac, "level": f"r2SCAN-3c / ORCA {version}",
                    "hartree_to_ev": b2_io.HARTREE_TO_EV, "bohr_to_ang": b2_io.BOHR_TO_ANG}
            arrays = {"forces_vac": f_vac}
            if phase == "water":
                e_emb, f_emb, v_emb = read_job(jobdir, "emb", entry["inputs"]["emb.inp"], fr["symbols"],
                                               fr["pos"], allowed_versions)
                if v_emb != version:
                    raise JobError(f"ORCA versions differ between vac ({version}) and emb ({v_emb})")
                with open(os.path.join(jobdir, "emb.pc")) as fh:
                    pc_text = fh.read()
                if hashlib.sha256(pc_text.encode()).hexdigest() != entry["inputs"]["emb.pc"]:
                    raise JobError("emb.pc changed since the manifest")
                q, cpos = read_pc_file(pc_text)
                info.update(energy_emb=e_emb, e_int=e_emb - e_vac)
                arrays["forces_emb"] = f_emb
                pc_ids.append(fid), pc_q.append(q), pc_pos.append(cpos)
            records.append({"symbols": fr["symbols"], "pos": fr["pos"], "arrays": arrays, "info": info})
            entry["status"] = "done"
        except JobError as exc:
            failures[fid] = str(exc)
            entry["status"] = f"failed: {exc}"

    os.makedirs(outdir, exist_ok=True)
    b2_io.write_extxyz(os.path.join(outdir, name + ".extxyz"), records)
    if phase == "water":
        b2_io.save_pc(os.path.join(outdir, name + "_pc.npz"), pc_ids, pc_q, pc_pos)
    failed_path = os.path.join(outdir, name + "_failed.json")
    if failures:
        with open(failed_path, "w") as fh:
            json.dump(failures, fh, indent=1, sort_keys=True)
    elif os.path.exists(failed_path):
        os.remove(failed_path)
    with open(manifest_path, "w") as fh:
        json.dump(manifest, fh, indent=1, sort_keys=True)
    return len(records), failures


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Parse finished ORCA jobs into labelled data.")
    p.add_argument("workdir", help="directory with manifest.json and the <frame_id>/ job folders")
    p.add_argument("--frames", required=True, help="the frames.extxyz the inputs were made from")
    p.add_argument("--phase", required=True, choices=("gas", "water"))
    p.add_argument("--name", required=True, help="output name, e.g. gas or water")
    p.add_argument("--outdir", default="data")
    p.add_argument("--orca-versions", default="6.1.0",
                   help="comma-separated ORCA versions accepted as the reference (default 6.1.0)")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    n, failures = process(a.workdir, a.frames, a.phase, a.name, a.outdir,
                          tuple(v.strip() for v in a.orca_versions.split(",")))
    print(f"{a.name}: {n} frames written, {len(failures)} failed")
    for fid, reason in sorted(failures.items()):
        print(f"  {fid}: {reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
