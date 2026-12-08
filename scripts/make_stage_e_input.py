#!/usr/bin/env python3
"""Build the input .npz of pmf.py / reweight.py from B2 labels and ML/MM predictions.

For frames sampled by ML/MM in umbrella window i, everything identical on the DFT/MM
and ML/MM side cancels (MM-MM, GAFF2 Lennard-Jones, same solute geometry), so

    dE = [E_vac(r2SCAN-3c) - E_vac(MACE)] + [e_int(r2SCAN-3c) - e_int(EMLE)]

Gas phase: only the first bracket. Water: both brackets, with e_int = energy_emb -
energy_vac from B2 and e_int(EMLE) the EMLE embedding energy of the same frame.
The second bracket only cancels if both sides used the same MM point charges, so the
number of charges in the B2 sidecar must equal the one EMLE used (column n_pc).

Inputs
  labels   B2 output data/<name>.extxyz (eV; one phase per file)
  --ml     CSV (or .npz) with columns  frame_id, e_vac_mace [, e_int_emle, n_pc, rc]  in eV.
           e_int_emle and n_pc are required for water frames. rc, if given, is compared
           with the label's rc (must agree to 1e-3 A).
  --pc     B2 point-charge sidecar (default: <labels without .extxyz>_pc.npz), water only
Window centres/force constants: --centers LO HI N and --kappa K (kcal/mol/A^2, E = 0.5 k
(x - x0)^2). window_id of the labels must be the index into the centres (0..N-1).

Output .npz (numpy only, no pickles): rc, window, centers, kappas, dE (kcal/mol), frame_id,
phase, level, selection, pc_check, n_per_window.

The reweighting is unbiased only if the labelled frames are a random subset of each window;
declare it with --selection random|uncertainty|unknown (default unknown, with a warning).
"""

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b2_io  # noqa: E402

HARTREE_TO_EV = b2_io.HARTREE_TO_EV
EV_TO_KCAL = 23.06054801  # 96.485332123 kJ/mol per eV / 4.184 kJ/kcal (CODATA 2018)
RC_TOL = 1e-3  # A
WINDOW_DRIFT_WARN = 0.2  # A between a window's mean rc and its centre


class InputError(ValueError):
    pass


def read_ml_table(path):
    """Returns {frame_id: {column: value}} from a CSV or .npz table."""
    if path.endswith(".npz"):
        d = np.load(path, allow_pickle=False)
        cols = {k: d[k] for k in d.files}
        ids = [str(f) for f in cols["frame_id"]]
        return {f: {k: (v[i].item() if hasattr(v[i], "item") else v[i])
                    for k, v in cols.items() if k != "frame_id"} for i, f in enumerate(ids)}
    table = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            fid = row.pop("frame_id")
            if fid in table:
                raise InputError(f"duplicate frame_id {fid} in the ML table")
            table[fid] = {k: (float(v) if v not in ("", None) else None) for k, v in row.items()}
    return table


def build(frames, ml, pc=None, centers=None, kappa=None, selection="unknown", skip_pc_check=False):
    """frames: list from b2_io.read_extxyz. Returns (dict of arrays, list of warnings)."""
    warnings = []
    if not frames:
        raise InputError("no labelled frames")
    infos = [fr["info"] for fr in frames]
    ids = [str(i["frame_id"]) for i in infos]
    if len(set(ids)) != len(ids):
        raise InputError("duplicate frame_id in the labels")
    phases = {str(i["phase"]) for i in infos}
    if len(phases) != 1:
        raise InputError(f"labels mix phases {sorted(phases)}; build one input per phase")
    phase = phases.pop()
    if phase not in ("gas", "water"):
        raise InputError(f"unknown phase {phase!r}")
    levels = {str(i["level"]) for i in infos}
    if len(levels) != 1:
        raise InputError(f"labels mix reference levels {sorted(levels)}")
    level = levels.pop()
    if any(int(i.get("selected", 1)) == 0 for i in infos):
        raise InputError("a frame with selected = 0 is in the labels")
    centers = np.asarray(centers, float)

    window = np.array([int(i["window_id"]) for i in infos])
    if window.min() < 0 or window.max() >= len(centers):
        raise InputError(f"window_id outside 0..{len(centers) - 1}: window_id must index the centres")
    rc = np.array([float(i["rc"]) for i in infos])

    missing = [f for f in ids if f not in ml]
    if missing:
        raise InputError(f"{len(missing)} labelled frame(s) have no ML prediction, e.g. {missing[:3]}")

    d_vac, d_int = np.zeros(len(ids)), np.zeros(len(ids))
    for k, (fid, info) in enumerate(zip(ids, infos)):
        row = ml[fid]
        if row.get("e_vac_mace") is None:
            raise InputError(f"{fid}: e_vac_mace missing")
        if row.get("rc") is not None and abs(row["rc"] - rc[k]) > RC_TOL:
            raise InputError(f"{fid}: rc differs between labels ({rc[k]:.4f}) and ML table ({row['rc']:.4f}):"
                             " not the same geometry")
        d_vac[k] = float(info["energy_vac"]) - row["e_vac_mace"]
        if phase == "water":
            if row.get("e_int_emle") is None:
                raise InputError(f"{fid}: e_int_emle missing (required for water)")
            d_int[k] = float(info["e_int"]) - row["e_int_emle"]

    pc_check = "not applicable (gas)"
    if phase == "water":
        if skip_pc_check:
            pc_check = "SKIPPED"
            warnings.append("point-charge count check skipped: the second bracket may not cancel")
        else:
            if pc is None:
                raise InputError("water frames need the B2 point-charge sidecar (--pc)")
            for fid in ids:
                n_ml = ml[fid].get("n_pc")
                if n_ml is None:
                    raise InputError(f"{fid}: n_pc missing in the ML table (use --skip-pc-check to override)")
                if fid not in pc:
                    raise InputError(f"{fid}: not in the point-charge sidecar")
                n_b2 = len(pc[fid][0])
                if int(round(n_ml)) != n_b2:
                    raise InputError(f"{fid}: EMLE saw {int(round(n_ml))} point charges, B2 used {n_b2}:"
                                     " the embedding terms do not cancel")
            pc_check = "passed"

    dE = (d_vac + d_int) * EV_TO_KCAL  # kcal/mol

    counts = np.bincount(window, minlength=len(centers))
    empty = np.flatnonzero(counts == 0)
    if empty.size:
        warnings.append(f"{empty.size} window(s) without labelled frames: {empty.tolist()}")
    for w in np.flatnonzero(counts > 0):
        drift = abs(rc[window == w].mean() - centers[w])
        if drift > WINDOW_DRIFT_WARN:
            warnings.append(f"window {w}: mean rc is {drift:.2f} A from the centre; "
                            "is window_id the index into --centers?")
    if selection == "unknown":
        warnings.append("selection of labelled frames not declared (--selection): reweighting is "
                        "unbiased only for a random subset of each window")
    elif selection == "uncertainty":
        warnings.append("frames were selected by uncertainty: the per-window weights are biased")

    out = {
        "rc": rc, "window": window, "centers": centers,
        "kappas": np.full(len(centers), float(kappa)), "dE": dE,
        "frame_id": np.array(ids), "phase": np.array(phase), "level": np.array(level),
        "selection": np.array(selection), "pc_check": np.array(pc_check), "n_per_window": counts,
    }
    return out, warnings


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("labels")
    p.add_argument("--ml", required=True)
    p.add_argument("--pc", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--centers", type=float, nargs=3, metavar=("LO", "HI", "N"), required=True)
    p.add_argument("--kappa", type=float, required=True, help="kcal/mol/A^2, E = 0.5 k (x - x0)^2")
    p.add_argument("--selection", choices=("random", "uncertainty", "unknown"), default="unknown")
    p.add_argument("--skip-pc-check", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    lo, hi, n = args.centers
    centers = np.linspace(lo, hi, int(n))
    frames = b2_io.read_extxyz(args.labels)
    pc_path = args.pc or (args.labels[:-len(".extxyz")] if args.labels.endswith(".extxyz")
                          else args.labels) + "_pc.npz"
    pc = b2_io.load_pc(pc_path) if os.path.exists(pc_path) else None
    try:
        out, warnings = build(frames, read_ml_table(args.ml), pc, centers, args.kappa,
                              args.selection, args.skip_pc_check)
    except InputError as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 1
    for w in warnings:
        sys.stderr.write(f"WARNING: {w}\n")
    np.savez(args.out, **out)
    print(f"wrote {args.out}: {len(out['rc'])} frames in {int((out['n_per_window'] > 0).sum())} windows, "
          f"phase {out['phase']}, level {out['level']}, "
          f"dE mean {out['dE'].mean():.3f} std {out['dE'].std():.3f} kcal/mol, pc check {out['pc_check']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
