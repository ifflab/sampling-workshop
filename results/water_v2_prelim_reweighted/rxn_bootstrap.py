"""Bootstrap error of dF_rxn (pmf.barrier()[2]), which reweight.py does not print.
Repeats pmf.bootstrap's resampling exactly (same seed, same per-window draws), for ML/MM and DFT/MM, and
keeps barrier and dF_rxn of every resample. Self-check: the barrier SD must equal reweight.py's.
Usage: python rxn_bootstrap.py REPO input.npz reweight.txt [n_boot=200] [seed=0]"""
import re
import sys

import numpy as np

repo, npz, rw_txt = sys.argv[1:4]
n_boot = int(sys.argv[4]) if len(sys.argv) > 4 else 200
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
sys.path.insert(0, f"{repo}/scripts")
import pmf  # noqa: E402
import reweight  # noqa: E402

d = pmf.load_npz(npz)
kT = pmf.KB * pmf.resolve_temperature(None, d)
edges = pmf.edges_for(d["rc"])
rc, (window, centers, kappas, _) = d["rc"], reweight.drop_empty_windows(d["window"], d["centers"], d["kappas"])
stated = dict(re.findall(r"# barrier (ML/MM|DFT/MM) *= [\d.]+ \+/- ([\d.]+)", open(rw_txt).read()))
per_window = [np.flatnonzero(window == i) for i in range(len(centers))]
for tag, w in (("ML/MM", None), ("DFT/MM", reweight.frame_weights(d["dE"], kT))):
    x, F, _ = pmf.wham(rc, window, centers, kappas, kT, edges, w)
    bar, ts, dg = pmf.barrier(x, F)
    rng = np.random.default_rng(seed)
    res = []
    for _ in range(n_boot):
        pick = np.concatenate([rng.choice(ix, len(ix)) for ix in per_window])
        try:
            xb, Fb, _ = pmf.wham(rc[pick], window[pick], centers, kappas, kT, edges, None if w is None else w[pick])
            res.append(pmf.barrier(xb, Fb)[::2])
        except pmf.EmptyWindowError:
            res.append((np.nan, np.nan))
    res = np.array(res)
    vb, vr = res[np.isfinite(res[:, 0]), 0], res[np.isfinite(res[:, 1]), 1]
    sb, sr = np.std(vb, ddof=1), np.std(vr, ddof=1)
    assert abs(sb - float(stated[tag])) < 0.006, (tag, sb, stated[tag])
    print(f"{tag}: barrier {bar:.2f} +/- {sb:.2f} (valid {len(vb)}/{n_boot}, TS top {ts:.3f} A); "
          f"dF_rxn {dg:.2f} +/- {sr:.2f} (valid {len(vr)}/{n_boot})")
