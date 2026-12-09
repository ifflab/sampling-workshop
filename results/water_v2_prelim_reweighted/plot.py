"""Water ML/MM and DFT/MM PMFs next to the gas r2+r3 profiles of results/gas_v2_prelim.
Usage: python plot.py OUTDIR pmf_water.csv pmf_gas_r2r3.csv"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = sys.argv[1]
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, (col, title) in zip(axes, ((1, "ML/MM (MACE gas v2 + EMLE)"), (3, "DFT/MM reweighted (r2SCAN-3c)"))):
    for path, label, lw in ((sys.argv[2], "water (OpenMM, #113)", 2), (sys.argv[3], "gas r2+r3 (#112)", 1)):
        c = np.genfromtxt(path, delimiter=",", skip_header=1)
        ok = np.isfinite(c[:, col])
        ax.plot(c[ok, 0], c[ok, col], label=label, lw=lw)
        ax.fill_between(c[ok, 0], c[ok, col] - c[ok, col + 1], c[ok, col] + c[ok, col + 1], alpha=0.2)
    ax.set_title(title); ax.set_xlabel("RC = d(O3-C4) - d(C1-C6) / A"); ax.grid(alpha=0.3)
    ax.axvline(-2.5, color="grey", ls=":", lw=1)
axes[0].set_ylabel("F / kcal mol$^{-1}$"); axes[0].legend()
fig.suptitle("Base grid only (no reactant extension), MACE v2, PRELIMINARY", fontsize=10)
fig.tight_layout()
for ext in ("svg", "png"):
    fig.savefig(f"{out}/pmf.{ext}", dpi=120)
