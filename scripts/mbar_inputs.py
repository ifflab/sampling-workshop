#!/usr/bin/env python3
"""Build a pmf_mbar.py input .npz from d_openmm.py run directories (#157).

Each RUN is a d_openmm outdir (holding <phase>/wNN/). Per window, samples are taken every
--stride MD steps of every finished production part:
  - 2D window (window_meta.json has phi_restraint): rc from rc_prod_partNN.dat, phi from phi_prod_partNN.dat;
  - 1D window: rc from rc_prod_partNN.dat, phi (C1-C2-O3-C4) from the lossless snapshot at the same
    step (snapshot dirs carry the global MD step, rc_prod the local one; a part's first snapshot is its
    local step 0), so --stride must be a multiple of the run's capture_stride.
--exclude-1d drops 1D windows by window id (for example the w15-w19 windows the 2D set replaces).
kappas = 2 * k_amber (pmf.py convention 0.5*kappa*(rc - c)^2); phi_centers NaN for 1D windows.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d_openmm import PHI_ATOMS_1BASED, compute_phi_deg  # noqa: E402


def read_xyz(path):
    with open(path) as f:
        lines = f.read().split("\n")
    n = int(lines[0])
    return np.array([[float(t) for t in l.split()[1:4]] for l in lines[2:2 + n]])


def window_samples(wdir, stride):
    with open(os.path.join(wdir, "window_meta.json")) as f:
        meta = json.load(f)
    phi_r = meta.get("phi_restraint")
    rc, phi, time = [], [], []
    parts = sorted(glob.glob(os.path.join(wdir, "part[0-9][0-9]_done.json")))
    for done in parts:
        tag = os.path.basename(done)[4:6]
        dat = np.loadtxt(os.path.join(wdir, f"rc_prod_part{tag}.dat"), ndmin=2)
        steps = dat[:, 0].astype(int)
        keep = (steps % stride == 0) & (steps < steps.max())  # last row = first row of the next part
        if phi_r is not None:
            p = np.loadtxt(os.path.join(wdir, f"phi_prod_part{tag}.dat"), ndmin=2)
            if not np.array_equal(p[:, 0].astype(int), steps):
                raise ValueError(f"{wdir} part{tag}: rc and phi steps differ")
            ph = p[keep, 1]
        else:
            if stride % int(meta["capture_stride"]):
                raise ValueError(f"{wdir}: --stride {stride} is not a multiple of capture_stride {meta['capture_stride']}")
            # snapshot dirs are named by the global MD step; rc_prod steps are local to the part
            snap = sorted(glob.glob(os.path.join(wdir, "snapshots", f"part{tag}", "step_*")))
            if not snap:
                raise ValueError(f"{wdir} part{tag}: no snapshots")
            start = int(os.path.basename(snap[0])[5:])
            ph = np.array([compute_phi_deg(read_xyz(os.path.join(wdir, "snapshots", f"part{tag}", f"step_{start + s:06d}", "inpfile.xyz")))
                           for s in steps[keep]])
        rc.append(dat[keep, 1]); phi.append(ph); time.append(int(tag) * 10**7 + steps[keep])
    if not rc:
        raise ValueError(f"{wdir}: no finished production part")
    return meta, np.concatenate(rc), np.concatenate(phi), np.concatenate(time)


def build(runs, stride, exclude_1d=()):
    out = {k: [] for k in ("rc", "phi", "window", "time")}
    cen, kap, pc, kp, temps, labels = [], [], [], [], set(), []
    for run in runs:
        for wdir in sorted(glob.glob(os.path.join(run, "*", "w[0-9][0-9]"))):
            if not glob.glob(os.path.join(wdir, "part[0-9][0-9]_done.json")):
                continue
            meta, rc, phi, time = window_samples(wdir, stride)
            phi_r = meta.get("phi_restraint")
            if phi_r is None and int(meta["window_id"]) in exclude_1d:
                continue
            if phi_r is not None and list(phi_r["atoms_1based"]) != list(PHI_ATOMS_1BASED):
                raise ValueError(f"{wdir}: phi restraint on atoms {phi_r['atoms_1based']}")
            k = len(cen)
            out["rc"].append(rc); out["phi"].append(phi); out["time"].append(time); out["window"].append(np.full(len(rc), k))
            cen.append(float(meta["rc0_A"])); kap.append(2.0 * float(meta["k_amber"]))
            pc.append(np.nan if phi_r is None else float(phi_r["phi0_deg"]))
            kp.append(0.0 if phi_r is None else float(phi_r["k_kcal_per_deg2"]))
            temps.add(float(meta["temperature_K"])); labels.append(os.path.relpath(wdir, os.path.dirname(run.rstrip("/"))))
    if len(temps) != 1:
        raise ValueError(f"need exactly one temperature, got {sorted(temps)}")
    d = {k: np.concatenate(v) for k, v in out.items()}
    d.update(centers=np.array(cen), kappas=np.array(kap), phi_centers=np.array(pc), k_phi=np.array(kp),
             temperature=np.array(temps.pop()), labels=np.array(labels))
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="d_openmm outdirs")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--stride", type=int, default=50, help="MD steps between samples (default 50)")
    ap.add_argument("--exclude-1d", type=int, nargs="*", default=[], metavar="W", help="1D window ids to drop")
    a = ap.parse_args(argv)
    d = build(a.runs, a.stride, set(a.exclude_1d))
    np.savez(a.out, **d)
    n2 = int(np.isfinite(d["phi_centers"]).sum())
    print(f"{a.out}: {len(d['rc'])} samples, {len(d['centers'])} windows ({n2} 2D, {len(d['centers']) - n2} 1D), T = {float(d['temperature'])} K")


if __name__ == "__main__":
    main()
