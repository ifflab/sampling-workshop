"""#133 TS check: replace w19-23 samples of a replica decorr npz with the 20 ps TS-set samples."""
import sys, numpy as np
base, ts, out = sys.argv[1:4]
b = dict(np.load(base, allow_pickle=True)); t = dict(np.load(ts, allow_pickle=True))
assert np.allclose(b["centers"], t["centers"]) and np.allclose(b["kappas"], t["kappas"])
W = [19, 20, 21, 22, 23]
keep = ~np.isin(b["window"], W); add = np.isin(t["window"], W)
n = len(b["window"])
for k, v in b.items():
    if isinstance(v, np.ndarray) and v.ndim == 1 and len(v) == n:
        b[k] = np.concatenate([v[keep], t[k][add]])
for k in ("n_per_window", "tau_ps_per_window", "stride_steps_per_window"):
    if k in b: b[k] = b[k].copy(); b[k][W] = t[k][W]
print(out, "samples", n, "->", len(b["window"]), "w19-23:", [int((b["window"] == w).sum()) for w in W])
np.savez(out, **b)
