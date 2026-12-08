#!/usr/bin/env python3
"""Generate Stage B2 AL1 stretched-bond wall geometries in the TS region (proposal #63).

Selects 11 intact parent frames (one per window w16..w26, distinct source_id) from
data/b1/gas.extxyz and rigidly translates the allyl fragment away from the vinyloxy
fragment along the inter-fragment mass-weighted COM unit vector so that
min(d(O3-C4), d(C1-C6)) hits 2.30, 2.50, 2.75, 3.00, 3.25, 3.50 A (66 gas frames).

Every frame is assigned:
  - window_id = -1 (excluded from Stage E umbrella windows by construction)
  - source_id = parent_source_id (preserves parent trajectory grouping in Stage C splits)
  - phase = "gas"
  - selected = 1 in the B2 input extxyz (required so b2_make_inputs.py and b2_parse.py
    process the frames; use stamp_final_extxyz() or --stamp-parsed to set selected=0
    and attach parent_frame_id/parent_source_id/series_id on the parsed B2 output).
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
if (Path.cwd() / "scripts").is_dir() and str(Path.cwd() / "scripts") not in sys.path:
    sys.path.insert(0, str(Path.cwd() / "scripts"))

import b2_io  # noqa: E402

ATOMIC_MASS = {"C": 12.011, "O": 15.999, "H": 1.008}
FRAG1_HEAVY = (0, 1, 2)  # C1, C2, O3 (vinyloxy)
FRAG2_HEAVY = (3, 4, 5)  # C4, C5, C6 (allyl)
INTRA_HEAVY_BONDS = ((0, 1), (1, 2), (3, 4), (4, 5))
INTRA_CH_BONDS = ((0, 6), (0, 7), (1, 8), (3, 9), (3, 10), (4, 11), (5, 12), (5, 13))
DEFAULT_WINDOWS = tuple(range(16, 27))
DEFAULT_TARGETS = (2.30, 2.50, 2.75, 3.00, 3.25, 3.50)
H_BOND_CUTOFF = 1.30  # A


def identify_fragments(symbols, pos):
    """Assign hydrogens by < 1.3 A covalent bond to vinyloxy vs allyl heavy atoms."""
    if len(symbols) != 14 or symbols[:6] != ["C", "C", "O", "C", "C", "C"] or any(s != "H" for s in symbols[6:]):
        raise ValueError(f"unexpected solute atom ordering: {symbols}")
    frag1 = list(FRAG1_HEAVY)
    frag2 = list(FRAG2_HEAVY)
    for h_idx in range(6, 14):
        d1 = min(float(np.linalg.norm(pos[h_idx] - pos[a])) for a in FRAG1_HEAVY)
        d2 = min(float(np.linalg.norm(pos[h_idx] - pos[a])) for a in FRAG2_HEAVY)
        if d1 < H_BOND_CUTOFF and d2 >= H_BOND_CUTOFF:
            frag1.append(h_idx)
        elif d2 < H_BOND_CUTOFF and d1 >= H_BOND_CUTOFF:
            frag2.append(h_idx)
        else:
            return None, None
    frag1.sort()
    frag2.sort()
    if len(frag1) != 6 or len(frag2) != 8:
        return None, None
    return frag1, frag2


def is_intact_parent(frame, max_init_min_bond=2.25):
    """Verify covalent integrity of both fragments and intact reactive bond < target grid."""
    pos = frame["pos"]
    frag1, frag2 = identify_fragments(frame["symbols"], pos)
    if frag1 != [0, 1, 2, 6, 7, 8] or frag2 != [3, 4, 5, 9, 10, 11, 12, 13]:
        return False
    d_heavy = [float(np.linalg.norm(pos[i] - pos[j])) for i, j in INTRA_HEAVY_BONDS]
    d_ch = [float(np.linalg.norm(pos[i] - pos[j])) for i, j in INTRA_CH_BONDS]
    d_break = float(np.linalg.norm(pos[2] - pos[3]))
    d_form = float(np.linalg.norm(pos[0] - pos[5]))
    return (
        min(d_heavy) > 1.10 and max(d_heavy) < 1.70
        and min(d_ch) > 0.90 and max(d_ch) < 1.25
        and min(d_break, d_form) < max_init_min_bond
    )


def fragment_com(symbols, pos, indices):
    weights = np.array([ATOMIC_MASS[symbols[i]] for i in indices], dtype=float)
    return np.average(pos[indices], axis=0, weights=weights)


def pair_distances(pos, idxs_a, idxs_b):
    diffs = pos[idxs_a, None, :] - pos[None, idxs_b, :]
    return np.linalg.norm(diffs, axis=-1)


def max_intra_drift(pos0, pos1, frag1, frag2):
    drifts = []
    for group in (frag1, frag2):
        d0 = pair_distances(pos0, group, group)
        d1 = pair_distances(pos1, group, group)
        drifts.append(float(np.max(np.abs(d1 - d0))))
    return max(drifts)


def generate_stretch_frames(b1_frames, windows=DEFAULT_WINDOWS, targets=DEFAULT_TARGETS):
    """Build 66 rigidly stretched TS-region frames and full geometry provenance."""
    out_frames = []
    meta_records = []
    seen_sources = set()

    for w in windows:
        w_frames = [f for f in b1_frames if int(f["info"]["window_id"]) == w]
        if not w_frames:
            raise ValueError(f"no frames found for window_id={w}")
        median_rc = float(np.median([float(f["info"]["rc"]) for f in w_frames]))
        candidates = [
            f for f in w_frames
            if int(f["info"].get("selected", 0)) == 1 and is_intact_parent(f)
        ]
        if not candidates:
            raise ValueError(f"no intact selected=1 parent candidates in window_id={w}")
        parent = min(candidates, key=lambda f: (abs(float(f["info"]["rc"]) - median_rc), str(f["info"]["frame_id"])))
        parent_fid = str(parent["info"]["frame_id"])
        parent_src = str(parent["info"]["source_id"])
        if parent_src in seen_sources:
            raise ValueError(f"duplicate parent source_id {parent_src!r}")
        seen_sources.add(parent_src)

        pos0 = np.array(parent["pos"], dtype=float)
        symbols = list(parent["symbols"])
        frag1, frag2 = identify_fragments(symbols, pos0)
        com1 = fragment_com(symbols, pos0, frag1)
        com2 = fragment_com(symbols, pos0, frag2)
        vec = com2 - com1
        unit_vec = vec / float(np.linalg.norm(vec))
        series_id = f"al1-stretch-w{w:02d}"

        parent_d_break = float(np.linalg.norm(pos0[2] - pos0[3]))
        parent_d_form = float(np.linalg.norm(pos0[0] - pos0[5]))

        def min_reactive(delta):
            p = pos0.copy()
            p[frag2] += delta * unit_vec
            return min(float(np.linalg.norm(p[2] - p[3])), float(np.linalg.norm(p[0] - p[5])))

        h1 = [i for i in frag1 if symbols[i] == "H"]
        h2 = [i for i in frag2 if symbols[i] == "H"]

        for target in targets:
            delta = float(brentq(lambda d: min_reactive(d) - target, 0.0, 6.0, xtol=1e-12, rtol=1e-12))
            pos = pos0.copy()
            pos[frag2] += delta * unit_vec

            d_break = float(np.linalg.norm(pos[2] - pos[3]))
            d_form = float(np.linalg.norm(pos[0] - pos[5]))
            d_min = min(d_break, d_form)
            if abs(d_min - target) > 1e-4:
                raise RuntimeError(f"stretch target mismatch for {series_id} at {target}: got {d_min}")

            intra_drift = max_intra_drift(pos0, pos, frag1, frag2)
            if intra_drift > 1e-10:
                raise RuntimeError(f"rigid-body check failed ({intra_drift:.2e} A)")

            min_heavy_inter = float(pair_distances(pos, list(FRAG1_HEAVY), list(FRAG2_HEAVY)).min())
            min_hh_inter = float(pair_distances(pos, h1, h2).min())
            min_all_inter = float(pair_distances(pos, frag1, frag2).min())
            if min_hh_inter < 1.0:
                raise RuntimeError(f"H-H clash ({min_hh_inter:.3f} A) for {series_id} at {target}")

            rc = d_break - d_form
            fid = f"{series_id}-d{int(round(target * 100)):03d}"
            b2_io.check_id(fid)
            b2_io.check_label(parent_src, "source_id")

            info = {
                "frame_id": fid,
                "source_id": parent_src,
                "window_id": -1,
                "rc": rc,
                "phase": "gas",
                "selected": 1,
            }
            out_frames.append({"symbols": symbols, "pos": pos, "arrays": {}, "info": info})
            meta_records.append({
                "frame_id": fid,
                "series_id": series_id,
                "parent_frame_id": parent_fid,
                "parent_source_id": parent_src,
                "parent_window_id": w,
                "parent_window_median_rc_A": median_rc,
                "parent_rc_A": float(parent["info"]["rc"]),
                "parent_d_break_A": parent_d_break,
                "parent_d_form_A": parent_d_form,
                "target_min_reactive_bond_A": float(target),
                "rigid_transform": {
                    "type": "rigid_translation_fragment2_along_com_vector",
                    "fragment1_indices_0based": frag1,
                    "fragment2_indices_0based": frag2,
                    "delta_A": delta,
                    "unit_vector": [float(x) for x in unit_vec],
                    "tilt_deg": 0.0,
                },
                "d_break_A": d_break,
                "d_form_A": d_form,
                "d_sum_A": d_break + d_form,
                "min_reactive_bond_A": d_min,
                "rc_A": rc,
                "min_interfragment_heavy_A": min_heavy_inter,
                "min_interfragment_hh_A": min_hh_inter,
                "min_interfragment_all_A": min_all_inter,
                "max_intramolecular_drift_A": intra_drift,
            })

    return out_frames, meta_records


def stamp_parsed_extxyz(parsed_path, meta_path, out_path, onset_parsed_path=None):
    """Set selected=0 (Stage E exclusion alongside window_id=-1) and add parent provenance.

    If onset_parsed_path is provided, also appends the parsed Subset A w21 onset frames
    stamped with window_id=-1, selected=0, phase="gas", source_id="b1-gas-w21",
    parent_source_id="b1-gas-w21", parent_frame_id="b1-gas-w21-00502", and
    series_id="al1-w21-onset".
    """
    frames = b2_io.read_extxyz(str(parsed_path))
    with open(meta_path) as fh:
        meta_by_id = {row["frame_id"]: row for row in json.load(fh)["frames"]}
    stamped = []
    for fr in frames:
        fid = str(fr["info"]["frame_id"])
        m = meta_by_id[fid]
        info = dict(fr["info"])
        info["window_id"] = -1
        info["selected"] = 0
        info["parent_frame_id"] = m["parent_frame_id"]
        info["parent_source_id"] = m["parent_source_id"]
        info["series_id"] = m["series_id"]
        stamped.append({"symbols": fr["symbols"], "pos": fr["pos"], "arrays": fr["arrays"], "info": info})
    if onset_parsed_path is not None:
        onset_frames = b2_io.read_extxyz(str(onset_parsed_path))
        for fr in onset_frames:
            info = dict(fr["info"])
            info["source_id"] = "b1-gas-w21"
            info["window_id"] = -1
            info["selected"] = 0
            info["phase"] = "gas"
            info["parent_frame_id"] = "b1-gas-w21-00502"
            info["parent_source_id"] = "b1-gas-w21"
            info["series_id"] = "al1-w21-onset"
            stamped.append({"symbols": fr["symbols"], "pos": fr["pos"], "arrays": fr["arrays"], "info": info})
    b2_io.write_extxyz(str(out_path), stamped)
    return len(stamped)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="Generate stretched-bond B2 input extxyz and geometry metadata")
    g.add_argument("--b1-gas", default="data/b1/gas.extxyz", help="Stage B1 gas frames extxyz")
    g.add_argument("--out-extxyz", required=True, help="Output input extxyz for b2_make_inputs.py")
    g.add_argument("--out-meta", required=True, help="Output JSON with parent/transform provenance")

    s = sub.add_parser("stamp", help="Stamp selected=0 and parent metadata onto parsed B2 extxyz")
    s.add_argument("--parsed", required=True, help="Parsed Subset B extxyz from b2_parse.py")
    s.add_argument("--meta", required=True, help="Geometry metadata JSON from generate")
    s.add_argument("--append-onset", default=None, help="Optional parsed Subset A w21 onset extxyz from b2_parse.py")
    s.add_argument("--out", required=True, help="Final labelled extxyz")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.cmd == "generate":
        b1_frames = b2_io.read_extxyz(args.b1_gas)
        frames, meta = generate_stretch_frames(b1_frames)
        os.makedirs(os.path.dirname(os.path.abspath(args.out_extxyz)), exist_ok=True)
        os.makedirs(os.path.dirname(os.path.abspath(args.out_meta)), exist_ok=True)
        b2_io.write_extxyz(args.out_extxyz, frames)
        with open(args.out_meta, "w") as fh:
            json.dump({"n_frames": len(meta), "windows": list(DEFAULT_WINDOWS),
                       "targets_A": list(DEFAULT_TARGETS), "frames": meta}, fh, indent=2)
        print(f"generated {len(frames)} frames across {len(DEFAULT_WINDOWS)} parents -> {args.out_extxyz}")
        return 0
    if args.cmd == "stamp":
        n = stamp_parsed_extxyz(args.parsed, args.meta, args.out, onset_parsed_path=args.append_onset)
        print(f"stamped {n} frames (selected=0, window_id=-1, parent metadata) -> {args.out}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
