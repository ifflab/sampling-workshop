#!/usr/bin/env python3
"""Stage B1: pick a small, conformationally diverse subset of labelled B1 frames.

Farthest-point sampling (FPS) on a standardized conformational descriptor:
  - the 15 inverse heavy-atom distances 1/r_ij (atoms C1, C2, O3, C4, C5, C6), sorted, so the
    descriptor does not depend on atom permutations among them;
  - sin and cos of the heavy-atom dihedrals C1-C2-O3-C4, C2-O3-C4-C5 and O3-C4-C5-C6.
Each column is standardized (zero mean, unit variance over the candidate pool).

Candidates are the frames with selected=1 in --frames whose hydrogens keep the nearest heavy
atom they have in the reference structure (H-topology guard of #83). Every window first gets
--per-window frames: its candidates farthest from all frames picked so far (FPS restricted to
the window). The remaining slots are then filled by FPS over the whole pool. The output
JSON lists frame ids with the reason each was picked, plus coverage statistics; the input
file is not changed.

Use: select_diverse.py --frames data/b1/gasext.extxyz --n 100 --per-window 3 \
         --out data/b1/gasext_diverse100.json
"""

import argparse
import json
import math
import os
import sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, ".."))
import b1common as bc  # noqa: E402
import b2_io  # noqa: E402

ROOT = os.path.join(here, "..", "..")
HEAVY = (1, 2, 3, 4, 5, 6)          # 1-based: C1 C2 O3 C4 C5 C6 (system/rc.json atom order)
DIHEDRALS = ((1, 2, 3, 4), (2, 3, 4, 5), (3, 4, 5, 6))


def dihedral(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return math.atan2(np.dot(np.cross(b1, v), w), np.dot(v, w))


def descriptor(xyz):
    """Raw (unstandardized) descriptor of one frame: 15 sorted 1/r + 3 x (sin, cos)."""
    x = np.asarray(xyz, float)
    h = [x[i - 1] for i in HEAVY]
    inv = sorted(1.0 / np.linalg.norm(h[a] - h[b]) for a in range(len(h)) for b in range(a + 1, len(h)))
    ang = [dihedral(*(x[i - 1] for i in d)) for d in DIHEDRALS]
    return np.array(inv + [f(a) for a in ang for f in (math.sin, math.cos)])


def standardize(d):
    sd = d.std(axis=0)
    sd[sd == 0] = 1.0
    return (d - d.mean(axis=0)) / sd


def fps(z, n, start, chosen=()):
    """Farthest-point sampling: indices of z, starting from `chosen` (or [start])."""
    picked = list(chosen) or [start]
    dmin = np.min(np.linalg.norm(z[:, None, :] - z[picked][None, :, :], axis=2), axis=1)
    while len(picked) < n:
        k = int(np.argmax(dmin))
        if dmin[k] == 0:
            break
        picked.append(k)
        dmin = np.minimum(dmin, np.linalg.norm(z - z[k], axis=1))
    return picked


def select(z, windows, n, per_window):
    """Returns [(index, reason)]. Windows in id order each get per_window frames, each the
    window's candidate farthest from everything picked so far (the very first frame is the one
    nearest its window's mean). The remaining slots are filled by global FPS."""
    out, picked = [], []
    dmin = np.full(len(z), np.inf)
    for w in sorted(set(windows)):
        idx = np.flatnonzero(windows == w)
        for _ in range(min(per_window, len(idx))):
            if not picked:
                sub = z[idx]
                k, why = int(idx[np.argmin(np.linalg.norm(sub - sub.mean(axis=0), axis=1))]), "nearest window mean"
            else:
                k, why = int(idx[np.argmax(dmin[idx])]), "per-window minimum, FPS"
            out.append((k, f"window {w}: {why}"))
            picked.append(k)
            dmin = np.minimum(dmin, np.linalg.norm(z - z[k], axis=1))
    if len(out) > n:
        raise ValueError(f"{len(out)} frames needed for --per-window {per_window}, more than --n {n}")
    for i in fps(z, n, picked[0], picked)[len(picked):]:
        out.append((int(i), "global FPS"))
    return out


def bins(deg, width=30.0):
    return set(np.floor((np.asarray(deg) + 180.0) / width).astype(int) % int(360 / width))


def jbins(deg, width=30.0):
    """Occupied cells of the joint 3-dihedral grid."""
    b = np.floor((np.asarray(deg) + 180.0) / width).astype(int) % int(360 / width)
    return set(map(tuple, b))


def coverage(z, sel):
    """Coverage of the pool z by the subset sel (indices)."""
    d_all = np.linalg.norm(z[:, None, :] - z[sel][None, :, :], axis=2).min(axis=1)
    total = float(np.mean(np.sum((z - z.mean(axis=0)) ** 2, axis=1)))
    pair = np.linalg.norm(z[sel][:, None, :] - z[sel][None, :, :], axis=2)
    pair[np.diag_indices_from(pair)] = np.inf
    return {"min_pairwise_distance": float(pair.min()),
            "mean_nn_distance_in_subset": float(pair.min(axis=1).mean()),
            "max_distance_pool_to_subset": float(d_all.max()),
            "mean_distance_pool_to_subset": float(d_all.mean()),
            "variance_captured": float(1.0 - np.mean(d_all ** 2) / total)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--frames", default=os.path.join(ROOT, "data", "b1", "gasext.extxyz"))
    p.add_argument("--reference", default=os.path.join(ROOT, "system", "gas.rst7"),
                   help="structure whose H -> nearest heavy atom map is required (#83 guard)")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--per-window", type=int, default=3)
    p.add_argument("--n-random", type=int, default=20, help="random subsets for the coverage baseline")
    p.add_argument("--seed", type=int, default=12)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    frames = [f for f in b2_io.read_extxyz(a.frames) if int(f["info"]["selected"]) == 1]
    if not frames:
        sys.exit(f"no selected=1 frames in {a.frames}")
    ref = bc.h_topology(frames[0]["symbols"], bc.read_rst7(a.reference))
    keep, hop = [], []
    for f in frames:
        (hop if bc.h_moves(f["symbols"], np.asarray(f["pos"], float).tolist(), ref) else keep).append(f)
    raw = np.array([descriptor(f["pos"]) for f in keep])
    z = standardize(raw)
    win = np.array([int(f["info"]["window_id"]) for f in keep])
    rc = np.array([float(f["info"]["rc"]) for f in keep])
    picked = select(z, win, a.n, a.per_window)
    sel = [i for i, _ in picked]

    rng = np.random.default_rng(a.seed)
    ang = np.degrees(np.arctan2(raw[:, 15::2], raw[:, 16::2]))
    rand = []
    for _ in range(a.n_random):
        r = rng.choice(len(z), size=len(sel), replace=False)
        rand.append({**coverage(z, r), "dihedral_joint_bins30_occupied": len(jbins(ang[r]))})
    per_win = {int(w): int(np.sum(win[sel] == w)) for w in sorted(set(win))}
    out = {
        "source": os.path.basename(a.frames),
        "method": "farthest-point sampling on standardized [sorted 1/r of 6 heavy atoms, sin/cos of dihedrals "
                  "C1-C2-O3-C4, C2-O3-C4-C5, O3-C4-C5-C6]; per-window minimum first, then global FPS",
        "n": len(sel), "per_window_min": a.per_window, "n_pool": len(keep),
        "n_excluded_h_topology": len(hop),
        "rc_range_subset": [float(rc[sel].min()), float(rc[sel].max())],
        "rc_range_pool": [float(rc.min()), float(rc.max())],
        "per_window": per_win,
        # dihedrals wrap at +-180, so coverage is counted in 30-degree bins (12 per dihedral)
        "dihedral_bins30_occupied_subset_of_pool": {
            n: [len(bins(ang[sel, k]) & bins(ang[:, k])), len(bins(ang[:, k]))]
            for k, n in enumerate(("C1-C2-O3-C4", "C2-O3-C4-C5", "O3-C4-C5-C6"))},
        "dihedral_bins30_joint_occupied_subset_of_pool": [
            len(jbins(ang[sel]) & jbins(ang)), len(jbins(ang))],
        "coverage_subset": coverage(z, sel),
        "coverage_random_mean": {k: float(np.mean([r[k] for r in rand])) for k in rand[0]},
        "frames": [{"frame_id": keep[i]["info"]["frame_id"], "window_id": int(win[i]),
                    "rc": float(rc[i]), "reason": why} for i, why in picked],
    }
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")
    c, r = out["coverage_subset"], out["coverage_random_mean"]
    print(f"{len(sel)} of {len(keep)} frames ({len(hop)} excluded by the H guard) -> {a.out}")
    print(f"per window: {per_win}")
    print(f"variance captured {c['variance_captured']:.3f} (random {r['variance_captured']:.3f}); "
          f"min pairwise {c['min_pairwise_distance']:.2f} (random {r['min_pairwise_distance']:.2f}); "
          f"max pool->subset {c['max_distance_pool_to_subset']:.2f} (random {r['max_distance_pool_to_subset']:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
