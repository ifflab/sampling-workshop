"""Topology screen of D gas v2 frames: d_extract whole-molecule gate + heavy-atom bond-stretch check.

Bond check: every heavy-atom pair bonded in the reference (< 1.75 A) must stay below 1.3x its
reference length, except the reactive bonds O3-C4 and C1-C6. Reference: system/reactant.xyz for
windows with centre < 0, system/product.xyz for centre >= 0.
Usage: python topology_check.py REPO frames.extxyz [...]
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

repo = Path(sys.argv[1])
sys.path.insert(0, str(repo / "scripts"))
import b2_io  # noqa: E402
import d_extract as dx  # noqa: E402
import make_stage_e_input as mse  # noqa: E402

REACTIVE = {frozenset((2, 3)), frozenset((0, 5))}  # O3-C4, C1-C6 (0-based)
ref_sym, ref_partners = dx.load_topology_reference(repo / "system/reactant.xyz")
centers, _, _ = mse.read_rc_json(str(repo / "system/rc.json"))


def bonds(path):
    sym, pos = dx._read_xyz_file(path)
    pos = np.asarray(pos, float)
    heavy = [i for i, s in enumerate(sym) if s.upper() != "H"]
    out = {}
    for a, i in enumerate(heavy):
        for k in heavy[a + 1:]:
            d = float(np.linalg.norm(pos[i] - pos[k]))
            if d < 1.75 and frozenset((i, k)) not in REACTIVE:
                out[(i, k)] = d
    return sym, out


sym_r, B_r = bonds(repo / "system/reactant.xyz")
_, B_p = bonds(repo / "system/product.xyz")
lab = lambda i: f"{sym_r[i]}{i + 1}"
print("reactant bonds:", {f"{lab(i)}-{lab(k)}": round(d, 3) for (i, k), d in B_r.items()})
print("product bonds: ", {f"{lab(i)}-{lab(k)}": round(d, 3) for (i, k), d in B_p.items()})

for path in sys.argv[2:]:
    frames = b2_io.read_extxyz(path)
    bad = defaultdict(list)
    worst = (0.0, None)
    for fr in frames:
        w = int(fr["info"]["window_id"])
        pos = np.asarray(fr["pos"], float)
        probs = dx.frame_topology_problems(fr["symbols"], pos, ref_sym, ref_partners,
                                           dx.DEFAULT_MAX_XH_A, dx.DEFAULT_MIN_HEAVY_PAIR_A)
        ref = B_r if centers[w] < 0 else B_p
        for (i, k), d0 in ref.items():
            ratio = float(np.linalg.norm(pos[i] - pos[k])) / d0
            if ratio > worst[0]:
                worst = (ratio, f"{fr['info']['frame_id']} {lab(i)}-{lab(k)}")
            if ratio >= 1.3:
                probs.append(f"{lab(i)}-{lab(k)} {ratio:.2f}x ref")
        if probs:
            bad[w].append((fr["info"]["frame_id"], probs))
    print(f"\n{path}: {len(frames)} frames; windows with problems: {sorted(bad)}")
    for w, items in sorted(bad.items()):
        print(f"  w{w:02d}: {len(items)} frames, e.g. {items[0][0]}: {items[0][1]}")
    print(f"  largest bond ratio: {worst[0]:.3f} ({worst[1]})")
    # largest ratio excluding flagged windows
