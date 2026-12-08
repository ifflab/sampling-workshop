#!/usr/bin/env python3
"""Stage B1: RC coverage of the umbrella windows (proposal #12).

Reads the production RC time series of every window (<windows_dir>/w<ii>/prod_rc.dat, the
sander DUMPAVE file: time, RC), histograms them on a common grid, and reports per window
the mean, std and range of RC, plus the overlap with the next window in RC order (overlap coefficient
sum_b min(p_i(b), p_j(b))). Grid bins over [first centre, last centre] that no window
visits are listed as gaps.

Output: <out>.json and, if matplotlib is available, <out>.png. Requires numpy.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b1common as bc  # noqa: E402


def read_dumpave(path):
    d = np.loadtxt(path, ndmin=2)
    return d[:, 1]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("windows_dir")
    p.add_argument("--out", default=None, help="output prefix (default <windows_dir>/coverage)")
    p.add_argument("--bin", type=float, default=0.02, help="A")
    p.add_argument("--min-overlap", type=float, default=0.03, help="flag neighbours below this")
    p.add_argument("--include-partial", action="store_true",
                   help="also histogram windows whose production is incomplete (reported separately)")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    meta = json.load(open(os.path.join(a.windows_dir, "windows.json")))
    out = a.out or os.path.join(a.windows_dir, "coverage")
    series, incomplete = {}, {}
    for w in meta["windows"]:
        wd = os.path.join(a.windows_dir, w["dir"])
        st = bc.window_status(wd)
        if st != "complete":
            incomplete[w["window_id"]] = st
            if not a.include_partial:
                continue
        f = os.path.join(wd, "prod_rc.dat")
        if os.path.exists(f) and os.path.getsize(f) > 0:
            series[w["window_id"]] = (w["center"], read_dumpave(f))
    if not series:
        sys.exit("no usable window found")
    centers = [w["center"] for w in meta["windows"]]
    lo = min(min(centers), min(s.min() for _, s in series.values())) - a.bin
    hi = max(max(centers), max(s.max() for _, s in series.values())) + a.bin
    edges = np.arange(lo, hi + a.bin, a.bin)
    hists = {i: np.histogram(s, edges)[0] / len(s) for i, (_, s) in series.items()}

    rows, flags = [], []
    # neighbours are consecutive windows of the full rc.json grid in RC order (windows.json
    # "grid"), so ids need not follow the RC and a window left out of a run is never bridged.
    # Older windows.json without "grid": neighbours are ids i and i + 1.
    if "grid" in meta:
        grid = sorted(meta["grid"], key=lambda w: w["center"])
        next_of = {w["window_id"]: grid[k + 1]["window_id"] for k, w in enumerate(grid[:-1])}
    else:
        next_of = {w["window_id"]: w["window_id"] + 1 for w in meta["windows"]}
    for i in sorted(series, key=lambda i: series[i][0]):
        c, s = series[i]
        row = {"window_id": i, "center": c, "n": int(len(s)), "mean": float(s.mean()),
               "std": float(s.std()), "min": float(s.min()), "max": float(s.max())}
        j = next_of.get(i)
        if j is not None and j in series:
            ov = float(np.minimum(hists[i], hists[j]).sum())
            row["next_window_id"] = j
            row["overlap_next"] = ov
            if ov < a.min_overlap:
                flags.append(f"low overlap between windows {i} and {j}: {ov:.3f}")
        rows.append(row)
    total = sum(hists.values())
    xb = 0.5 * (edges[1:] + edges[:-1])
    inside = (xb >= min(centers)) & (xb <= max(centers))
    gaps = [float(x) for x in xb[inside & (total == 0)]]
    missing = [w["window_id"] for w in meta["windows"] if w["window_id"] not in series]

    for r in rows:
        r["complete"] = r["window_id"] not in incomplete
    res = {"phase": meta["phase"], "bin_A": a.bin, "windows": rows, "missing_windows": missing,
           "incomplete_windows": {f"w{i:02d}": st for i, st in sorted(incomplete.items())},
           "partial_included": bool(a.include_partial),
           "empty_bins_A": gaps, "flags": flags}
    with open(out + ".json", "w") as fh:
        json.dump(res, fh, indent=1)
    for r in rows:
        print(f"w{r['window_id']:02d} c={r['center']:+.2f} mean={r['mean']:+.3f} std={r['std']:.3f} "
              f"[{r['min']:+.2f},{r['max']:+.2f}] overlap_next={r.get('overlap_next', float('nan')):.3f}")
    print(f"missing windows: {missing}; empty bins inside the grid: {len(gaps)}")
    for i, st in sorted(incomplete.items()):
        print(f"INCOMPLETE w{i:02d}: {st}" + (" (included)" if a.include_partial and i in series else ""))
    for f in flags:
        print("FLAG:", f)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 3))
        for i in sorted(series, key=lambda i: series[i][0]):
            ax.plot(xb, hists[i], lw=1)
        ax.set_xlabel("RC = d(O3-C4) - d(C1-C6) / Å")
        ax.set_ylabel("fraction per bin")
        ax.set_title(f"B1 {meta['phase']}: {len(series)} windows")
        fig.tight_layout()
        fig.savefig(out + ".png", dpi=150)
    except ImportError:
        pass


if __name__ == "__main__":
    sys.exit(main())
