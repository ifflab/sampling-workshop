"""#157 DFT/MM on 2D-MBAR ML/MM profiles: F_DFT(x) = F_2D(x) + c(x), c from labelled frames (stage E input, dE = E_DFT - E_ML).
c_cum = <dE> - beta/2 var(dE); c_exp = -kT ln <exp(-beta dE)> per 0.1 A bin (>= 2 frames), as results/water_v3_replicas/estimators.py.
Barrier = max over TS window - min over reactant (rc < -1.5) over bins with labels. Check: same on the labelled-frame WHAM profile
reproduces estimators.py. Bootstrap: labelled frames resampled within windows (the 2D profile held fixed).
Usage: corr2d.py REPO stageE_input.npz profile2d.txt [n_boot]"""
import sys, numpy as np
sys.path.insert(0, f"{sys.argv[1]}/scripts")
import pmf, reweight
from scipy.special import logsumexp
d = np.load(sys.argv[2]); kT = pmf.KB * float(d["temperature"]); beta = 1 / kT
rc, dE = d["rc"].astype(float), d["dE"].astype(float)
window, centers, kappas, _ = reweight.drop_empty_windows(d["window"], d["centers"], d["kappas"])
edges = pmf.edges_for(rc, width=0.1); xl = 0.5 * (edges[1:] + edges[:-1])
P = np.array([[float(t) for t in l.split()[:2]] for l in open(sys.argv[3]) if l.strip() and not l.startswith("#")])
x2, F2 = P[:, 0], P[:, 1]
TSW = pmf.DEFAULT_TS_WINDOW
def corr(idx):
    b = np.clip(np.digitize(rc[idx], edges) - 1, 0, len(xl) - 1); cu = np.full(len(xl), np.nan); ex = cu.copy()
    for i in range(len(xl)):
        e = dE[idx][b == i]
        if len(e) >= 2:
            cu[i] = e.mean() - 0.5 * beta * e.var(ddof=1); ex[i] = -kT * (logsumexp(-beta * e) - np.log(len(e)))
    return cu, ex
def bar(x, F):
    R = (x < -1.5) & np.isfinite(F); T = (x >= TSW[0]) & (x <= TSW[1]) & np.isfinite(F)
    return F[T].max() - F[R].min() if R.any() and T.any() else np.nan
def on2d(c):  # c on labelled bins -> 2D grid (bin containing each 2D centre)
    j = np.digitize(x2, edges) - 1; ok = (j >= 0) & (j < len(xl)); out = np.full(len(x2), np.nan); out[ok] = c[j[ok]]; return out
def all_bars(idx, check=False):
    cu, ex = corr(idx); r = [bar(x2, F2), bar(x2, F2 + on2d(cu)), bar(x2, F2 + on2d(ex))]
    if check:
        x, Fml, _ = pmf.wham(rc[idx], window[idx], centers, kappas, kT, edges)
        r.append(pmf.barrier(x, Fml)[0])
    return r
cen = all_bars(np.arange(len(rc)), check=True)
print(f"{sys.argv[2].split('sampling-workshop/')[-1]} | 2D ML {cen[0]:.2f}; 2D+cum {cen[1]:.2f} ({cen[1]-cen[0]:+.2f}); 2D+exp {cen[2]:.2f} ({cen[2]-cen[0]:+.2f}) | check: labelled ML {cen[3]:.2f}")
nb = int(sys.argv[4]) if len(sys.argv) > 4 else 100; rng = np.random.default_rng(0)
by_w = [np.flatnonzero(window == w) for w in np.unique(window)]
bs = np.array([all_bars(np.concatenate([rng.choice(g, len(g)) for g in by_w])) for _ in range(nb)])
dc, de = bs[:, 1] - bs[:, 0], bs[:, 2] - bs[:, 0]
print(f"   corr cum {cen[1]-cen[0]:+.2f} +/- {np.nanstd(dc, ddof=1):.2f}; corr exp {cen[2]-cen[0]:+.2f} +/- {np.nanstd(de, ddof=1):.2f} (n_boot {nb})", flush=True)
