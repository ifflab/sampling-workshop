#!/usr/bin/env python
"""Per-window integrity of every captured solute frame of a d_openmm.py run:
H topology vs stage A system/reactant.xyz (b1common.h_moves) and the minimum heavy-atom pair
distance (fails below 1.0 A). Usage: check_integrity.py <run_dir> <out_json>"""
import glob
import itertools
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "b1"))
from b1common import h_moves, h_topology  # noqa: E402


def read_xyz(path, n=14):
    lines = Path(path).read_text().splitlines()
    rows = [ln.split() for ln in lines[2:2 + n]]
    return [r[0] for r in rows], [tuple(map(float, r[1:4])) for r in rows]


sym_ref, xyz_ref = read_xyz(REPO / "system/reactant.xyz")
ref = h_topology(sym_ref, xyz_ref)
heavy = [i for i, s in enumerate(sym_ref) if s != "H"]
out, failed = {}, []
for wdir in sorted(Path(sys.argv[1], "water").glob("w[0-9][0-9]")):
    frames = sorted(glob.glob(str(wdir / "snapshots/part*/step_*/inpfile.xyz")))
    moves, min_hh, n_bad_hh = [], math.inf, 0
    for f in frames:
        sym, xyz = read_xyz(f)
        assert sym == sym_ref, f
        m = h_moves(sym, xyz, ref)
        if m:
            moves.append({"frame": str(Path(f).parent.relative_to(wdir)), "moves": m})
        d = min(math.dist(xyz[i], xyz[j]) for i, j in itertools.combinations(heavy, 2))
        min_hh = min(min_hh, d)
        n_bad_hh += d < 1.0
    ok = bool(frames) and not moves and n_bad_hh == 0
    out[wdir.name] = {"n_frames": len(frames), "n_h_move_frames": len(moves), "first_h_moves": moves[:3],
                      "min_heavy_pair_A": round(min_hh, 4), "n_heavy_pair_below_1A": n_bad_hh, "ok": ok}
    if not ok:
        failed.append(wdir.name)
summary = {"reference": "system/reactant.xyz (stage A)", "windows": len(out), "failed_windows": failed,
           "total_frames": sum(v["n_frames"] for v in out.values()), "per_window": out}
Path(sys.argv[2]).write_text(json.dumps(summary, indent=1))
print(json.dumps({k: v for k, v in summary.items() if k != "per_window"}))
