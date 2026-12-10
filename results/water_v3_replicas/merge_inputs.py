"""#133 stage E: merge a replica main input (100 frames/window, 5 ps) with its TS-set input (w19-23, 20 ps, 300/window).
TS-set frames replace the main frames in w19-23. Usage: merge_inputs.py main.npz ts.npz out.npz"""
import sys, numpy as np
m = dict(np.load(sys.argv[1], allow_pickle=False)); t = dict(np.load(sys.argv[2], allow_pickle=False))
assert np.allclose(m["centers"], t["centers"]) and np.allclose(m["kappas"], t["kappas"])
W = [19, 20, 21, 22, 23]; n = len(m["window"])
keep = ~np.isin(m["window"], W); add = np.isin(t["window"], W)
for k, v in m.items():
    if isinstance(v, np.ndarray) and v.ndim == 1 and len(v) == n:
        m[k] = np.concatenate([v[keep], t[k][add]])
m["n_per_window"] = np.bincount(m["window"], minlength=len(m["centers"]))
m["run_id"] = np.array(str(m["run_id"]) + "+ts")
print("frames", n, "->", len(m["window"]), "w19-23", m["n_per_window"][W].tolist())
np.savez(sys.argv[3], **m)
