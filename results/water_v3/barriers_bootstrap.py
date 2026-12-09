"""Barriers from two reactant minima, dF_rxn and the reactant-edge rise, with bootstrap errors.
Extends results/water_v2_prelim_reweighted/rxn_bootstrap.py (same resampling: seed, per-window draws, empty
windows dropped as reweight.py does). Per profile (ML/MM and the reweighted one) and per resample:
  barrier      pmf.barrier()[0]: TS top minus the lowest F left of it (the resolved extended-reactant minimum)
  barrier_base TS top minus the lowest F left of it among bins with rc >= BASE_LO (the base-grid minimum)
  dF_rxn       pmf.barrier()[2]
  edge rise    F of the lowest populated bin minus the reactant minimum (central profile only)
Self-check: the barrier SD must equal reweight.py's.
Usage: python barriers_bootstrap.py REPO input.npz reweight.txt [n_boot=200] [seed=0] [bins=default]"""
import re
import sys

import numpy as np

repo, npz, rw_txt = sys.argv[1:4]
n_boot = int(sys.argv[4]) if len(sys.argv) > 4 else 200
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
bins = int(sys.argv[6]) if len(sys.argv) > 6 else None
BASE_LO = -2.5  # first base-grid centre (system/rc.json umbrella.range_angstrom[0])
sys.path.insert(0, f"{repo}/scripts")
import pmf  # noqa: E402
import reweight  # noqa: E402

d = pmf.load_npz(npz)
kT = pmf.KB * pmf.resolve_temperature(None, d)
edges = pmf.edges_for(d["rc"], None, bins)
rc, (window, centers, kappas, _) = d["rc"], reweight.drop_empty_windows(d["window"], d["centers"], d["kappas"])
stated = dict(re.findall(r"# barrier (ML/MM|DFT/MM) *= [\d.]+ \+/- ([\d.]+)", open(rw_txt).read()))
per_window = [np.flatnonzero(window == i) for i in range(len(centers))]


def stats(x, F):
    bar, ts, dg = pmf.barrier(x, F)
    if not np.isfinite(bar):
        return np.nan, np.nan, np.nan, np.nan, np.nan
    left = (x < ts) & np.isfinite(F)
    base = left & (x >= BASE_LO)
    f_ts = F[np.argmin(np.abs(x - ts))]
    x_min = x[left][np.argmin(F[left])]
    return bar, f_ts - F[base].min(), dg, ts, x_min


print(f"# bins: {len(edges) - 1} ({edges[1] - edges[0]:.3f} A), {n_boot} resamples, seed {seed}; "
      f"windows with frames: {len(centers)}; base-grid minimum = lowest F at rc >= {BASE_LO} A left of the TS top")
for tag, w in (("ML/MM", None), ("DFT/MM", reweight.frame_weights(d["dE"], kT))):
    x, F, _ = pmf.wham(rc, window, centers, kappas, kT, edges, w)
    bar, bar_base, dg, ts, x_min = stats(x, F)
    fin = np.isfinite(F)
    left = fin & (x < ts)
    base = left & (x >= BASE_LO)
    x_bmin = x[base][np.argmin(F[base])]
    rise = F[fin][0] - F[left].min()
    rng = np.random.default_rng(seed)
    res = []
    for _ in range(n_boot):
        pick = np.concatenate([rng.choice(ix, len(ix)) for ix in per_window])
        try:
            xb, Fb, _ = pmf.wham(rc[pick], window[pick], centers, kappas, kT, edges, None if w is None else w[pick])
            res.append(stats(xb, Fb)[:3])
        except pmf.EmptyWindowError:
            res.append((np.nan, np.nan, np.nan))
    res = np.array(res)
    sd = [np.std(res[np.isfinite(res[:, j]), j], ddof=1) for j in range(3)]
    nv = [int(np.isfinite(res[:, j]).sum()) for j in range(3)]
    assert abs(sd[0] - float(stated[tag])) < 0.006, (tag, sd[0], stated[tag])
    print(f"{tag}: barrier {bar:.2f} +/- {sd[0]:.2f} (valid {nv[0]}/{n_boot}; reactant min {x_min:.3f} A, TS top "
          f"{ts:.3f} A); barrier from base-grid min {bar_base:.2f} +/- {sd[1]:.2f} (valid {nv[1]}/{n_boot}; "
          f"min {x_bmin:.3f} A); dF_rxn {dg:.2f} +/- {sd[2]:.2f} (valid {nv[2]}/{n_boot}); "
          f"edge rise {rise:.2f} (lowest bin {x[fin][0]:.3f} A)")
