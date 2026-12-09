#!/usr/bin/env python3
"""One-off (#98): write the frames for the two v2 gas failure paths in the B2 input format.

1. r0 w18 energy hole: the hole geometry (14 atoms, same atom order as the start) is
   Kabsch-aligned onto the B1 start frame (rigid translation + rotation removed), then
   x(lam) = (1 - lam) * x_start + lam * x_end_aligned for lam = 0.1 ... 1.0.
2. r1 w00: all window-0 frames of a stage D extraction file, copied unchanged.

Usage: make_v2_failure_paths.py B1_GAS START_ID HOLE_XYZ D_FRAMES OUT
Prints C5-C6 and the shortest heavy-atom pair distance per frame. Requires numpy only.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import b2_io  # noqa: E402

# 0-based atom indices: C1, O3, C4, C5, C6; RC = d(O3-C4) - d(C1-C6)
C1, O3, C4, C5, C6 = 0, 2, 3, 4, 5


def kabsch_align(mobile, ref):
    """mobile rotated and translated onto ref (least squares, no reflection)."""
    pm, pr = mobile - mobile.mean(0), ref - ref.mean(0)
    u, _, vt = np.linalg.svd(pm.T @ pr)
    d = np.sign(np.linalg.det(u @ vt))
    rot = u @ np.diag([1.0, 1.0, d]) @ vt
    return pm @ rot + ref.mean(0)


def dist(pos, i, j):
    return float(np.linalg.norm(pos[i] - pos[j]))


def min_heavy_pair(symbols, pos):
    heavy = [i for i, s in enumerate(symbols) if s != "H"]
    return min(dist(pos, i, j) for a, i in enumerate(heavy) for j in heavy[a + 1:])


def main(b1_gas, start_id, hole_xyz, d_frames, out):
    start = next(f for f in b2_io.read_extxyz(b1_gas) if f["info"]["frame_id"] == start_id)
    sym, x0 = start["symbols"][:14], start["pos"][:14]
    lines = open(hole_xyz).read().splitlines()
    hole_sym = [ln.split()[0] for ln in lines[2:2 + int(lines[0])]]
    x1 = np.array([ln.split()[1:4] for ln in lines[2:2 + int(lines[0])]], float)
    assert hole_sym == sym, (hole_sym, sym)
    aligned = kabsch_align(x1, x0)
    pairs = lambda p: np.linalg.norm(p[:, None] - p[None], axis=-1)  # noqa: E731
    assert np.abs(pairs(aligned) - pairs(x1)).max() < 1e-9, "alignment must be rigid"
    x1 = aligned

    frames = []
    for k in range(1, 11):
        lam = k / 10
        x = (1 - lam) * x0 + lam * x1
        info = {"frame_id": f"v2fail-r0w18-lam{lam:.1f}", "source_id": "v2fail-r0w18",
                "window_id": 18, "rc": dist(x, O3, C4) - dist(x, C1, C6), "phase": "gas",
                "selected": 1, "lam": lam, "parent_frame_id": start_id}
        frames.append({"symbols": sym, "pos": x, "arrays": {}, "info": info})
    for f in b2_io.read_extxyz(d_frames):
        if f["info"].get("window_id") == 0:
            info = {k: f["info"][k] for k in ("frame_id", "source_id", "window_id", "rc")}
            info.update(phase="gas", selected=1)
            frames.append({"symbols": f["symbols"], "pos": f["pos"], "arrays": {}, "info": info})
    b2_io.write_extxyz(out, frames)

    print("frame_id C5-C6/A min_heavy_pair/A max_dist_from_centroid/A")
    for f in frames:
        p = f["pos"]
        far = np.linalg.norm(p - p[[i for i, s in enumerate(f["symbols"]) if s != "H"]].mean(0), axis=1)
        print(f["info"]["frame_id"], f"{dist(p, C5, C6):.3f}", f"{min_heavy_pair(f['symbols'], p):.3f}",
              f"{far.max():.1f}")


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
