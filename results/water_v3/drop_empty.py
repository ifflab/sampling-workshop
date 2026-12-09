"""Copy of a pmf.py input npz without the windows that have no frames (water w66-68 were not run), so
pmf.py can run on it (it stops with EmptyWindowError otherwise). Usage: python drop_empty.py REPO in.npz out.npz"""
import sys

import numpy as np

sys.path.insert(0, f"{sys.argv[1]}/scripts")
import reweight  # noqa: E402

d = dict(np.load(sys.argv[2], allow_pickle=False))
n = len(d["centers"])
d["window"], d["centers"], kappas, keep = reweight.drop_empty_windows(d["window"], d["centers"], d["kappas"])
if np.ndim(d["kappas"]):
    d["kappas"] = kappas
for k in ("n_per_window", "window_order_by_center"):
    d.pop(k, None)  # per-window arrays of the full grid; not used by pmf.py
np.savez(sys.argv[3], **d)
print(f"kept {len(keep)} of {n} windows; dropped {sorted(set(range(n)) - set(keep.tolist()))}", file=sys.stderr)
