#!/usr/bin/env python3
"""Stage B1: pick decorrelated frames from the umbrella windows for B2 labelling (proposal #12).

For every window of <windows_dir> (written by make_windows.py, run by run_windows.sh) this
reads the production trajectory prod.nc, computes RC = d(O3-C4) - d(C1-C6) per frame,
estimates the integrated autocorrelation time tau of RC, and keeps candidates spaced by
at least 2*tau (at most --max-per-window, evenly spread). From the candidates a seeded
random subset of --n-select per window is flagged selected=1 (the rest selected=0), so
the labelled frames are a random subset of each window (needed by stage E's reweighting).

Output (the format read by scripts/b2_make_inputs.py):
    <outdir>/<phase>.extxyz     solute only, atom order of the prmtop (= system/rc.json),
                                positions in A. Per frame: frame_id, source_id, window_id,
                                rc, phase, selected, rc_center, k_amber, k_harmonic,
                                time_ps, tau_ps, level.
    <outdir>/water_pc.npz       water only, selected frames only: point charges (e) and
                                positions (A) of the MM sites around the solute (CSR layout
                                of b2_io.save_pc). Every MM molecule is minimum-imaged around
                                the solute as a whole; --pc-selection then keeps
                                  atomwise (default): every MM site within --cutoff of any
                                    solute atom, the field sander (qmcut, qm_ewald=0) and
                                    sire.qm.emle use in stage D ("sander_atomwise_12A",
                                    #54, #99); boundary waters can be split;
                                  molecule: every site of each molecule with any site within
                                    --cutoff (whole, neutral waters; "whole_water_12A").
    <outdir>/<phase>_select.json per window: n_frames, tau_ps, stride, n_candidates, n_selected.

IDs: frame_id = b1-<phase>-w<ii>-<frame index>, source_id = b1-<phase>-w<ii> (one
production trajectory per window). Requires numpy and scipy (NetCDF reader).
"""

import argparse
import json
import math
import os
import sys

import numpy as np
from scipy.io import netcdf_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b1common as bc  # noqa: E402

ELEMENTS = "X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca".split()


def lattice(lengths, angles):
    """Rows = box vectors, from a, b, c (A) and alpha, beta, gamma (deg)."""
    a, b, c = lengths
    al, be, ga = np.radians(angles)
    v1 = [a, 0.0, 0.0]
    v2 = [b * np.cos(ga), b * np.sin(ga), 0.0]
    cx = c * np.cos(be)
    cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    v3 = [cx, cy, np.sqrt(max(c * c - cx * cx - cy * cy, 0.0))]
    return np.array([v1, v2, v3])


_SHIFTS = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], float)


def image_near_solute(mm_xyz, mol_start, solute_xyz, L):
    """Place every MM molecule (rigidly, by one lattice translation) in the periodic image
    whose closest site is nearest to any solute atom.

    mm_xyz: (N, 3) MM sites, molecules contiguous; mol_start: index of each molecule's first
    site in mm_xyz. Returns (imaged sites (N, 3), per-molecule min site-solute distance (M,)).
    Candidate images: the 27 cells around the image of the first site nearest the solute
    centroid, which contains the true nearest image for cells whose shortest lattice vector
    exceeds the solute size plus the cut-off."""
    mol_index = np.repeat(np.arange(len(mol_start)), np.diff(np.append(mol_start, len(mm_xyz))))
    Linv = np.linalg.inv(L)
    center = solute_xyz.mean(axis=0)
    f = (mm_xyz[mol_start] - center) @ Linv
    base = mm_xyz - (np.round(f) @ L)[mol_index]          # first site of each molecule near the centroid
    best_d = np.full(len(mol_start), np.inf)
    best_s = np.zeros((len(mol_start), 3))
    for s in _SHIFTS @ L:
        pos = base + s
        dsite = np.sqrt(((pos[:, None, :] - solute_xyz[None, :, :]) ** 2).sum(-1)).min(axis=1)
        dmol = np.minimum.reduceat(dsite, mol_start)
        better = dmol < best_d
        best_d[better] = dmol[better]
        best_s[better] = s
    return base + best_s[mol_index], best_d


def autocorr_time(x, dt):
    """Integrated autocorrelation time (same unit as dt), summed up to the first
    non-positive autocorrelation value."""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    if n < 4 or not np.any(x):
        return dt
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf /= acf[0]
    tau = 0.5
    for k in range(1, n // 2):
        if acf[k] <= 0:
            break
        tau += acf[k]
    return max(tau, 0.5) * dt


def fmt_info(v):
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    s = str(v)
    return f'"{s}"' if any(ch in s for ch in ' ="') else s


def write_extxyz(fh, symbols, pos, info):
    fh.write(f"{len(symbols)}\n")
    fh.write("Properties=species:S:1:pos:R:3 " + " ".join(f"{k}={fmt_info(v)}" for k, v in info.items()) + "\n")
    for s, (x, y, z) in zip(symbols, pos):
        fh.write(f"{s} {x:.8f} {y:.8f} {z:.8f}\n")


FIELD_CONVENTION = {"atomwise": "sander_atomwise_{:g}A", "molecule": "whole_water_{:g}A"}


def pc_keep(pos_mm, dmol, mol_start, solute_xyz, cutoff, selection):
    """Boolean mask over MM sites (already imaged by image_near_solute).
    atomwise: site within cutoff of any solute atom (sander qmcut / sire.qm.emle, #99);
    molecule: all sites of each molecule whose closest site is within cutoff."""
    if selection == "molecule":
        return np.repeat(dmol <= cutoff, np.diff(np.append(mol_start, len(pos_mm))))
    d2 = ((pos_mm[:, None, :] - solute_xyz[None, :, :]) ** 2).sum(-1).min(axis=1)
    return d2 <= cutoff * cutoff


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("windows_dir")
    p.add_argument("--prmtop", required=True)
    p.add_argument("--outdir", default="data/b1")
    p.add_argument("--max-per-window", type=int, default=200)
    p.add_argument("--n-select", type=int, default=50, help="random subset flagged selected=1")
    p.add_argument("--cutoff", type=float, default=12.0, help="point-charge cut-off, A (water)")
    p.add_argument("--pc-selection", choices=("atomwise", "molecule"), default="atomwise",
                   help="water point charges: sites within --cutoff of any solute atom (atomwise, the "
                        "stage D sander/sire field) or whole molecules with any site within it")
    p.add_argument("--min-spacing", type=float, default=2.0, help="candidate spacing in units of tau")
    p.add_argument("--seed", type=int, default=12)
    p.add_argument("--windows", help="comma-separated window indices (default: all in windows.json)")
    p.add_argument("--allow-partial", action="store_true",
                   help="skip incomplete windows instead of refusing to write any output")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    meta = json.load(open(os.path.join(a.windows_dir, "windows.json")))
    phase, atoms = meta["phase"], meta["atoms_1based"]
    top = bc.read_prmtop(a.prmtop)
    res = np.array(bc.residue_of_atoms(top))
    q_all = np.array(top["CHARGE"]) / bc.AMBER_CHARGE_UNIT
    z_all = np.array(top["ATOMIC_NUMBER"])
    solute = np.flatnonzero(res == 0)
    mm = np.flatnonzero(res != 0)
    symbols = [ELEMENTS[z] for z in z_all[solute]]
    rc_idx = {k: v - 1 for k, v in atoms.items()}
    if phase == "water":
        mm_res = res[mm]
        if np.any(np.diff(mm_res) < 0):
            sys.exit("MM residues are not contiguous in the prmtop")
        mol_start = np.flatnonzero(np.r_[True, np.diff(mm_res) != 0])

    wins = meta["windows"]
    if a.windows:
        wanted = {int(i) for i in a.windows.split(",")}
        unknown = wanted - {w["window_id"] for w in wins}
        if unknown:
            sys.exit(f"unknown window ids: {sorted(unknown)}")
        wins = [w for w in wins if w["window_id"] in wanted]
    status = {w["window_id"]: bc.window_status(os.path.join(a.windows_dir, w["dir"])) for w in wins}
    bad = {i: s for i, s in status.items() if s != "complete"}
    if bad:
        for i, s in sorted(bad.items()):
            print(f"w{i:02d}: {s}", file=sys.stderr)
        if not a.allow_partial:
            sys.exit(f"{len(bad)} of {len(wins)} windows incomplete; no output written "
                     "(use --allow-partial to skip them)")
        wins = [w for w in wins if w["window_id"] not in bad]
    os.makedirs(a.outdir, exist_ok=True)
    final = {"xyz": os.path.join(a.outdir, f"{phase}.extxyz"),
             "pc": os.path.join(a.outdir, "water_pc.npz"),
             "json": os.path.join(a.outdir, f"{phase}_select.json")}
    tmp = {k: v + ".tmp" for k, v in final.items()}
    tmp["pc"] = os.path.join(a.outdir, "water_pc.tmp.npz")  # savez appends .npz otherwise
    out_xyz = open(tmp["xyz"], "w")
    pc_ids, pc_q, pc_pos, summary = [], [], [], []
    for w in wins:
        i = w["window_id"]
        nc_path = os.path.join(a.windows_dir, w["dir"], "prod.nc")
        with netcdf_file(nc_path, "r", mmap=False) as nc:
            xyz = np.array(nc.variables["coordinates"][:], float)
            t = np.array(nc.variables["time"][:], float)
            box = (np.array(nc.variables["cell_lengths"][:], float),
                   np.array(nc.variables["cell_angles"][:], float)) if "cell_lengths" in nc.variables else None
        d = lambda p, q: np.linalg.norm(xyz[:, rc_idx[p]] - xyz[:, rc_idx[q]], axis=1)  # noqa: E731
        rc = d("O3", "C4") - d("C1", "C6")
        dt = float(t[1] - t[0]) if len(t) > 1 else meta["save_ps"]
        tau = autocorr_time(rc, dt)
        stride = max(1, math.ceil(a.min_spacing * tau / dt - 1e-9))
        cand = np.arange(0, len(rc), stride)
        if len(cand) > a.max_per_window:
            cand = cand[np.unique(np.linspace(0, len(cand) - 1, a.max_per_window).round().astype(int))]
        rng = np.random.default_rng(a.seed * 1000 + i + (0 if phase == "gas" else 500))
        sel = set(rng.choice(cand, min(a.n_select, len(cand)), replace=False).tolist())
        src = f"b1-{phase}-w{i:02d}"
        for f in cand:
            fid = f"{src}-{f:05d}"
            info = {"frame_id": fid, "source_id": src, "window_id": i, "rc": float(rc[f]),
                    "phase": phase, "selected": int(f in sel), "rc_center": w["center"],
                    "k_amber": meta["k_amber"], "k_harmonic": meta["k_harmonic"],
                    "time_ps": float(t[f]), "tau_ps": float(tau), "level": meta["level"]}
            write_extxyz(out_xyz, symbols, xyz[f, solute], info)
            if phase == "water" and f in sel:
                L = lattice(box[0][f], box[1][f])
                pos_mm, dmol = image_near_solute(xyz[f, mm], mol_start, xyz[f, solute], L)
                keep = pc_keep(pos_mm, dmol, mol_start, xyz[f, solute], a.cutoff, a.pc_selection)
                pc_ids.append(fid)
                pc_q.append(q_all[mm][keep])
                pc_pos.append(pos_mm[keep])
        summary.append({"window_id": i, "center": w["center"], "n_frames": int(len(rc)),
                        "tau_ps": float(tau), "stride": int(stride), "n_candidates": int(len(cand)),
                        "n_selected": len(sel), "rc_mean": float(rc.mean()), "rc_std": float(rc.std())})
        print(f"w{i:02d} center {w['center']:+.2f}: {len(rc)} frames, tau {tau:.3f} ps, "
              f"stride {stride}, {len(cand)} candidates, {len(sel)} selected")
    out_xyz.close()
    if phase == "water":
        offset = np.concatenate([[0], np.cumsum([len(q) for q in pc_q])]).astype(np.int64)
        np.savez_compressed(tmp["pc"], frame_id=np.array(pc_ids),
                            offset=offset,
                            q=np.concatenate(pc_q) if pc_q else np.zeros(0),
                            pos=np.concatenate(pc_pos) if pc_pos else np.zeros((0, 3)))
    with open(tmp["json"], "w") as fh:
        json.dump({"phase": phase, "cutoff_A": a.cutoff, "seed": a.seed,
                   "pc_selection": a.pc_selection if phase == "water" else None,
                   "embedding_field_convention": (FIELD_CONVENTION[a.pc_selection].format(a.cutoff)
                                                  if phase == "water" else None),
                   "skipped_incomplete": {f"w{i:02d}": s for i, s in sorted(bad.items())},
                   "windows": summary}, fh, indent=1)
    for k in ("xyz", "pc", "json"):  # publish only after every file is complete
        if k == "pc" and phase != "water":
            continue
        os.replace(tmp[k], final[k])


if __name__ == "__main__":
    sys.exit(main())
