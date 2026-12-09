"""Central (no bootstrap) barriers with and without window 18 (6 frames), both bin widths, same WHAM and
reweighting as barriers_bootstrap.py. Usage: python drop_w18_check.py REPO input.npz"""
import sys

import numpy as np

repo, npz = sys.argv[1:3]
sys.path.insert(0, f"{repo}/scripts")
import pmf  # noqa: E402
import reweight  # noqa: E402

d = pmf.load_npz(npz)
kT = pmf.KB * pmf.resolve_temperature(None, d)
nb = round((d["rc"].max() - d["rc"].min()) / 0.1)
for bins in (None, nb):
    edges = pmf.edges_for(d["rc"], None, bins)
    for label, keep in (("all", np.ones(len(d["rc"]), bool)), ("no w18", d["window"] != 18)):
        window, centers, kappas, _ = reweight.drop_empty_windows(d["window"][keep], d["centers"], d["kappas"])
        out = []
        for tag, w in (("ML/MM", None), ("DFT/MM", reweight.frame_weights(d["dE"], kT)[keep])):
            x, F, _ = pmf.wham(d["rc"][keep], window, centers, kappas, kT, edges, w)
            bar, ts, dg = pmf.barrier(x, F)
            left = np.isfinite(F) & (x < ts)
            base = left & (x >= -2.5)
            out.append(f"{tag} {bar:.2f} (base {F[np.argmin(np.abs(x - ts))] - F[base].min():.2f}, TS {ts:.3f})")
        print(f"{edges[1] - edges[0]:.3f} A, {label:6s} ({keep.sum()} frames): " + "; ".join(out))
