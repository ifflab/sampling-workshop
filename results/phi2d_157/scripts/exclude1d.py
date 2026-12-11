"""Drop 1D (k_phi = 0) windows w11-w14 from a committed *_v3.npz (#165, 1D w15-w19 already excluded) -> *_v3x.npz,
the final #157 state set (= mbar_inputs.py --exclude-1d 11 ... 19). Usage: exclude1d.py IN.npz OUT.npz"""
import sys, numpy as np
d = np.load(sys.argv[1]); lab = d["labels"].astype(str)
drop = np.array([d["k_phi"][i] == 0 and int(l.rsplit("/w", 1)[1]) in (11, 12, 13, 14) for i, l in enumerate(lab)])
keep = np.flatnonzero(~drop); new = -np.ones(len(lab), int); new[keep] = np.arange(len(keep))
s = ~drop[d["window"]]
out = {k: d[k][s] for k in ("rc", "phi", "time")}
out["window"] = new[d["window"][s]]
out.update({k: d[k][keep] for k in ("centers", "kappas", "phi_centers", "k_phi", "labels")})
out["temperature"] = d["temperature"]
np.savez(sys.argv[2], **out)
print(f"{sys.argv[1]}: dropped {list(lab[drop])}; samples {len(s)} -> {s.sum()}")
