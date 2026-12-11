"""#144 stage E: replace the frames of windows W (w17,18,24,25,54-62) in a replica's merged input by its 20 ps 300/window set.
A window keeps its original frames if the 20 ps set has fewer (e.g. r1 w18: 6 decorrelated snapshots over 20 ps).
Usage: merge144.py merged.npz set144.npz out.npz"""
import sys, numpy as np
m = dict(np.load(sys.argv[1], allow_pickle=False)); t = dict(np.load(sys.argv[2], allow_pickle=False))
assert np.allclose(m["centers"], t["centers"]) and np.allclose(m["kappas"], t["kappas"])
W = [17, 18, 24, 25] + list(range(54, 63)); n = len(m["window"])
assert set(np.unique(t["window"])) == set(W), np.unique(t["window"])
old = np.bincount(m["window"], minlength=len(m["centers"])); new = np.bincount(t["window"], minlength=len(m["centers"]))
Wr = [w for w in W if new[w] >= old[w]]
if len(Wr) < len(W): print("kept original frames in", [w for w in W if w not in Wr], "new", [int(new[w]) for w in W if w not in Wr], "old", [int(old[w]) for w in W if w not in Wr])
keep = ~np.isin(m["window"], Wr); add = np.isin(t["window"], Wr)
for k, v in m.items():
    if isinstance(v, np.ndarray) and v.ndim == 1 and len(v) == n:
        m[k] = np.concatenate([v[keep], t[k][add]])
m["n_per_window"] = np.bincount(m["window"], minlength=len(m["centers"]))
m["run_id"] = np.array(str(m["run_id"]) + "+144")
print("frames", n, "->", len(m["window"]), "per window W", m["n_per_window"][W].tolist())
np.savez(sys.argv[3], **m)
