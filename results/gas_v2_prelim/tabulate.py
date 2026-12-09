"""Turn reweight.py output + its input .npz into CSVs and a plot.
Usage: python tabulate.py OUTDIR TAG reweight_TAG.txt TAG.npz [TAG2 rw2.txt npz2 ...]
Writes OUTDIR/pmf_TAG.csv, OUTDIR/windows_TAG.csv; with several tags, OUTDIR/pmf.svg/.png."""
import csv
import re
import sys

import numpy as np

out, args = sys.argv[1], sys.argv[2:]
runs = [args[i:i + 3] for i in range(0, len(args), 3)]
curves = {}
for tag, txt, npz in runs:
    lines = open(txt).read().splitlines()
    d = np.load(npz)
    win, pmf_rows, mode = [], [], None
    for ln in lines:
        if ln.startswith("# window"):
            mode = "win"; continue
        if ln.startswith("# rc[A]"):
            mode = "pmf"; continue
        if ln.startswith("#") or not ln.strip():
            if mode == "pmf" and ln.startswith("#"):
                mode = None
            continue
        f = ln.split()
        if mode == "win":
            w = int(f[0])
            e = d["dE"][d["window"] == w]
            row = {"window": w, "center_A": float(f[1])}
            if "EMPTY" in ln:
                row.update(N=0, flag="EMPTY")
            else:
                row.update(dF_kcal=float(f[2]), dF_err=float(f[3]), ESS=float(f[4]), n90=int(f[5]), N=int(f[6]),
                           ESS_over_N=float(f[4]) / int(f[6]), flag=f[7] if len(f) > 7 else "")
                a = np.exp(-(e - e.min()) / (0.0019872041 * 300.0))
                row.update(rc_mean_A=float(d["rc"][d["window"] == w].mean()), dE_mean_kcal=float(e.mean()),
                           dE_sd_kcal=float(e.std(ddof=1)), dE_min=float(e.min()), dE_max=float(e.max()),
                           max_weight_fraction=float(a.max() / a.sum()))
            win.append(row)
        elif mode == "pmf":
            pmf_rows.append([float(x) for x in f])
    keys = ["window", "center_A", "N", "rc_mean_A", "dE_mean_kcal", "dE_sd_kcal", "dE_min", "dE_max", "dF_kcal",
            "dF_err", "ESS", "ESS_over_N", "n90", "max_weight_fraction", "flag"]
    with open(f"{out}/windows_{tag}.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, keys); wr.writeheader()
        for r in win:
            wr.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    with open(f"{out}/pmf_{tag}.csv", "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(["rc_A", "F_MLMM_kcal", "F_MLMM_err", "F_DFTMM_kcal", "F_DFTMM_err"])
        for r in pmf_rows:
            wr.writerow([f"{x:.4f}" if np.isfinite(x) else "inf" for x in r])
    curves[tag] = np.array(pmf_rows)

if len(runs) > 1:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (col, title) in zip(axes, ((1, "ML/MM (MACE gas v2)"), (3, "DFT/MM reweighted (r2SCAN-3c)"))):
        for tag, c in curves.items():
            ok = np.isfinite(c[:, col])
            ax.plot(c[ok, 0], c[ok, col], label=tag, lw=2 if tag == "r2r3" else 1)
            ax.fill_between(c[ok, 0], c[ok, col] - c[ok, col + 1], c[ok, col] + c[ok, col + 1], alpha=0.2)
        ax.set_title(title); ax.set_xlabel("RC = d(O3-C4) - d(C1-C6) / A"); ax.grid(alpha=0.3)
        ax.axvline(-2.5, color="grey", ls=":", lw=1)
    axes[0].set_ylabel("F / kcal mol$^{-1}$"); axes[0].legend()
    fig.suptitle("Gas phase, base grid only (no reactant extension), PRELIMINARY", fontsize=10)
    fig.tight_layout()
    for ext in ("svg", "png"):
        fig.savefig(f"{out}/pmf.{ext}", dpi=120)
