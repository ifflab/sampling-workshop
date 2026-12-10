"""#133: per-bin DFT/MM PMFs (second-order cumulant and exponential average) next to reweight.py's weighted WHAM, from a stage E input (rc, window, centers, kappas, dE = E_DFT - E_ML).
cumulant: F(x) = F_ML(x) + <dE>_x - (beta/2) var_x(dE); exp: F(x) = F_ML(x) - kT ln <exp(-dE/kT)>_x (frames in bin x);
wham: pmf.wham with reweight.frame_weights. F_ML from pmf.wham on the same frames.
Bootstrap: frames resampled within windows. Empty windows dropped as reweight.py does.
Usage: python estimators.py REPO input.npz [n_boot=200] [seed=0] [width=0.1]"""
import sys
import numpy as np
sys.path.insert(0, f"{sys.argv[1]}/scripts")
import pmf, reweight  # noqa: E402
from scipy.special import logsumexp  # noqa: E402

d = np.load(sys.argv[2], allow_pickle=False)
n_boot = int(sys.argv[3]) if len(sys.argv) > 3 else 200
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
width = float(sys.argv[5]) if len(sys.argv) > 5 else 0.1
kT = pmf.KB * float(d["temperature"]); beta = 1.0 / kT
rc, dE = d["rc"].astype(float), d["dE"].astype(float)
window, centers, kappas, _ = reweight.drop_empty_windows(d["window"], d["centers"], d["kappas"])
edges = pmf.edges_for(rc, width=width)


def profiles(idx):
    x, F_ml, _ = pmf.wham(rc[idx], window[idx], centers, kappas, kT, edges)
    b = np.clip(np.digitize(rc[idx], edges) - 1, 0, len(x) - 1)
    cu = np.full(len(x), np.nan); ex = np.full(len(x), np.nan)
    for i in range(len(x)):
        e = dE[idx][b == i]
        if len(e) >= 2:
            cu[i] = e.mean() - 0.5 * beta * e.var(ddof=1)
            ex[i] = -kT * (logsumexp(-beta * e) - np.log(len(e)))
    out = [F_ml]
    for c in (cu, ex):
        F = F_ml + c; F = F - np.nanmin(np.where(np.isfinite(F), F, np.nan)); F[~np.isfinite(F)] = np.inf; out.append(F)
    out.append(pmf.wham(rc[idx], window[idx], centers, kappas, kT, edges, weights=reweight.frame_weights(dE[idx], kT))[1])
    return x, out


names = ["ML/MM", "DFT/MM cumulant2", "DFT/MM per-bin exp", "DFT/MM weighted WHAM"]
x, Fs = profiles(np.arange(len(rc)))
cen = np.array([pmf.barrier(x, F)[0] for F in Fs])
rng = np.random.default_rng(seed)
by_w = [np.flatnonzero(window == w) for w in np.unique(window)]
boot = []
for _ in range(n_boot):
    _, B = profiles(np.concatenate([rng.choice(g, len(g)) for g in by_w]))
    boot.append([pmf.barrier(x, F)[0] for F in B])
boot = np.array(boot, float)
print(f"bins {len(x)} width {width} frames {len(rc)} n_boot {n_boot} seed {seed}")
for k, nm in enumerate(names):
    ok = np.isfinite(boot[:, k]) & np.isfinite(boot[:, 0])
    line = f"barrier {nm:22s} {cen[k]:6.2f} +/- {np.std(boot[ok, k], ddof=1):.2f} (valid {ok.sum()})"
    if k: line += f"   minus ML {cen[k] - cen[0]:+.2f} +/- {np.std(boot[ok, k] - boot[ok, 0], ddof=1):.2f}"
    print(line)
