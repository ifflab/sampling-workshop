"""Stage E numbers reweight.py does not print, with bootstrap errors: dF_rxn and the base-grid barrier
(reactant minimum restricted to RC >= -2.5 A, the base grid's first centre), for ML/MM and DFT/MM.
The resampling repeats pmf.bootstrap exactly (same seed, same per-window draws), as #119's rxn_bootstrap.py.
Self-check: the extended barrier and its SD must equal reweight.py's.
Usage: python e_summary.py REPO input.npz reweight.txt BIN_WIDTH_A [n_boot=200] [seed=0]  -> JSON on stdout"""
import json
import re
import sys

import numpy as np

repo, npz, rw_txt, width = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
n_boot = int(sys.argv[5]) if len(sys.argv) > 5 else 200
seed = int(sys.argv[6]) if len(sys.argv) > 6 else 0
BASE_LO = -2.5
sys.path.insert(0, f"{repo}/scripts")
import pmf  # noqa: E402
import reweight  # noqa: E402


def base_barrier(x, F):
    """pmf.barrier's TS top, but the reactant minimum only over RC >= BASE_LO."""
    bar, ts, _ = pmf.barrier(x, F)
    if not np.isfinite(bar):
        return np.nan, np.nan
    i_ts = int(np.flatnonzero(x == ts)[0])
    left = np.flatnonzero(np.isfinite(F) & (x >= BASE_LO) & (np.arange(len(x)) < i_ts))
    if not left.size:
        return np.nan, np.nan
    i = left[np.argmin(F[left])]
    return F[i_ts] - F[i], x[i]


def stats(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return (float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")), int(len(v))


d = pmf.load_npz(npz)
kT = pmf.KB * pmf.resolve_temperature(None, d)
edges = pmf.edges_for(d["rc"], None, None, width)
rc, (window, centers, kappas, _) = d["rc"], reweight.drop_empty_windows(d["window"], d["centers"], d["kappas"])
stated = dict(re.findall(r"# barrier (ML/MM|DFT/MM) *= ([\d.]+ \+/- [\d.]+)", open(rw_txt).read()))
per_window = [np.flatnonzero(window == i) for i in range(len(centers))]
out = {"npz": npz.split("/")[-1], "bin_width_A": width, "n_bins": len(edges) - 1, "n_boot": n_boot, "seed": seed,
       "n_frames": int(len(rc)), "n_windows": int(len(centers))}
for tag, w in (("ML/MM", None), ("DFT/MM", reweight.frame_weights(d["dE"], kT))):
    x, F, _ = pmf.wham(rc, window, centers, kappas, kT, edges, w)
    bar, ts, dg = pmf.barrier(x, F)
    i_min = np.flatnonzero(np.isfinite(F) & (x < ts))
    bb, bb_rc = base_barrier(x, F)
    rng = np.random.default_rng(seed)
    res = []
    for _ in range(n_boot):
        pick = np.concatenate([rng.choice(ix, len(ix)) for ix in per_window])
        try:
            xb, Fb, _ = pmf.wham(rc[pick], window[pick], centers, kappas, kT, edges, None if w is None else w[pick])
            b, _, g = pmf.barrier(xb, Fb)
            res.append((b, g, base_barrier(xb, Fb)[0]))
        except pmf.EmptyWindowError:
            res.append((np.nan, np.nan, np.nan))
    res = np.array(res)
    sb, nb = stats(res[:, 0])
    sv, sd = (float(t) for t in stated[tag].split(" +/- "))
    assert abs(bar - sv) < 0.006 and abs(sb - sd) < 0.006, (tag, bar, sb, stated[tag])
    sr, nr = stats(res[:, 1])
    sbb, nbb = stats(res[:, 2])
    out[tag] = {"barrier": float(bar), "barrier_err": sb, "barrier_valid": nb, "ts_rc": float(ts),
                "reactant_min_rc": float(x[i_min[np.argmin(F[i_min])]]),
                "barrier_base": float(bb), "barrier_base_err": sbb, "barrier_base_valid": nbb,
                "base_min_rc": float(bb_rc), "dF_rxn": float(dg), "dF_rxn_err": sr, "dF_rxn_valid": nr}
print(json.dumps(out))
