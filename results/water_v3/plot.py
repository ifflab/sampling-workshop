"""Water v3 ML/MM and DFT/MM PMFs next to water v2 (#119) and gas r2+r3 (#112).
Each curve is shifted so that its lowest F left of RC = -0.5 A (reactant side) is zero.
Usage: python plot.py OUTDIR pmf_water.csv pmf_water_v2.csv pmf_gas_r2r3.csv"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = sys.argv[1]
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, (col, title) in zip(axes, ((1, "ML/MM (MACE gas + EMLE)"), (3, "DFT/MM reweighted (r2SCAN-3c)"))):
    for path, label, lw in ((sys.argv[2], "water v3 (base + extension)", 2), (sys.argv[3], "water v2 (#119, base)", 1),
                            (sys.argv[4], "gas v2 r2+r3 (#112, base)", 1)):
        c = np.genfromtxt(path, delimiter=",", skip_header=1)
        ok = np.isfinite(c[:, col])
        y = c[ok, col] - np.min(c[ok & (c[:, 0] < -0.5), col])
        ax.plot(c[ok, 0], y, label=label, lw=lw)
        ax.fill_between(c[ok, 0], y - c[ok, col + 1], y + c[ok, col + 1], alpha=0.2)
    ax.set_title(title); ax.set_xlabel("RC = d(O3-C4) - d(C1-C6) / A"); ax.grid(alpha=0.3)
    ax.axvline(-2.5, color="grey", ls=":", lw=1)
axes[0].set_ylabel("F - F(reactant min) / kcal mol$^{-1}$"); axes[0].legend(fontsize=8)
fig.suptitle("Water v3: MACE gas v3 + EMLE, 66 windows (w66-68 not run). Dotted: base-grid edge", fontsize=10)
fig.tight_layout()
for ext in ("svg", "png"):
    fig.savefig(f"{out}/pmf.{ext}", dpi=120)
