"""#166: barrier from a pmf_mbar profile + per-bin corrections from estimators_mbar output (raw/MBAR x exp/cumulant).
Bins with ESS_MBAR < 1 are dropped. Barrier = max over TS window - min over rc < -1.5 (as corr2d.py).
Usage: bar166.py profile.txt estimators_mbar.out"""
import sys, numpy as np
P = np.array([[float(t) for t in l.split()[:2]] for l in open(sys.argv[1]) if l.strip() and not l.startswith("#")])
x, F = P[:, 0], P[:, 1]
E = np.array([[float(t) for t in l.split()] for l in open(sys.argv[2]) if l.strip() and not l.startswith("#")])
xc = E[:, 0]; h = 0.5 * np.median(np.diff(xc))
cols = {"raw exp": 3, "raw cum": 4, "MBAR exp": 6, "MBAR cum": 7}
TS = (-1.0, 0.5)  # pmf.DEFAULT_TS_WINDOW
def bar(Fx):
    R = (x < -1.5) & np.isfinite(Fx); T = (x >= TS[0]) & (x <= TS[1]) & np.isfinite(Fx)
    return Fx[T].max() - Fx[R].min(), x[T][np.argmax(Fx[T])]
out = [f"ML {bar(F)[0]:.2f}"]
for k, c in cols.items():
    corr = np.full(len(x), np.nan)
    for j, xx in enumerate(x):
        b = np.flatnonzero(np.abs(xc - xx) <= h + 1e-9)
        if len(b) and E[b[0], 8] >= 1: corr[j] = E[b[0], c]
    B, top = bar(F + corr)
    out.append(f"{k} {B:.2f} ({B - bar(F)[0]:+.2f}, top {top:.2f})")
print(sys.argv[2].split("/")[-1], "|", "; ".join(out))
