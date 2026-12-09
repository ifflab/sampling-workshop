"""Per-replica and mean +/- SD (n = 4) tables and the plot for results/gas_v3.
Usage: python e_table.py OUTDIR   (reads summary_r{0..3}_b{005,010}.json, windows_r*.csv, pmf_r*.csv)
Writes OUTDIR/summary.md, OUTDIR/summary.csv, OUTDIR/pmf.svg/.png."""
import csv
import json
import sys

import numpy as np

out = sys.argv[1]
R = ["r0", "r1", "r2", "r3"]
rows, md = [], []
for b in ("005", "010"):
    S = {r: json.load(open(f"{out}/summary_{r}_b{b}.json")) for r in R}
    md.append(f"\n### {S['r0']['bin_width_A']} A bins (n_boot {S['r0']['n_boot']})\n")
    md.append("| quantity | " + " | ".join(R) + " | mean ± SD (n = 4) |")
    md.append("|---|" + "---:|" * (len(R) + 1))
    for key, lab in (("barrier", "ΔF‡ from extended minimum"), ("barrier_base", "ΔF‡ from base-grid minimum (RC ≥ −2.5 Å)"),
                     ("dF_rxn", "ΔF_rxn")):
        for t in ("ML/MM", "DFT/MM"):
            v = np.array([S[r][t][key] for r in R])
            cells = [f"{S[r][t][key]:.2f} ± {S[r][t][key + '_err']:.2f} ({S[r][t][key + '_valid']})" for r in R]
            md.append(f"| {lab}, {t} | " + " | ".join(cells) + f" | **{v.mean():.2f} ± {v.std(ddof=1):.2f}** |")
            rows.append({"bin_A": S["r0"]["bin_width_A"], "quantity": key, "method": t,
                         **{r: f"{S[r][t][key]:.3f}" for r in R}, **{r + "_err": f"{S[r][t][key + '_err']:.3f}" for r in R},
                         "mean": f"{v.mean():.3f}", "sd": f"{v.std(ddof=1):.3f}"})
    for key, lab in (("barrier", "ΔF‡ DFT/MM − ML/MM, extended"), ("barrier_base", "ΔF‡ DFT/MM − ML/MM, base grid"),
                     ("dF_rxn", "ΔF_rxn DFT/MM − ML/MM")):
        v = np.array([S[r]["DFT/MM"][key] - S[r]["ML/MM"][key] for r in R])
        md.append(f"| {lab} | " + " | ".join(f"{x:+.2f}" for x in v) + f" | {v.mean():+.2f} ± {v.std(ddof=1):.2f} |")
    for key, lab in (("reactant_min_rc", "reactant minimum, Å"), ("base_min_rc", "base-grid minimum, Å"), ("ts_rc", "TS top, Å")):
        md.append(f"| {lab} (ML / DFT) | " + " | ".join(f"{S[r]['ML/MM'][key]:.2f} / {S[r]['DFT/MM'][key]:.2f}" for r in R) + " | |")

S = {r: json.load(open(f"{out}/summary_seed2027_{r}_b005.json")) for r in R}
md.append("\n### Model-uncertainty check: ML/MM (seed 2026) reweighted to seed 2027 (#125), 0.05 A bins\n")
md.append("| quantity | " + " | ".join(R) + " | mean ± SD (n = 4) |")
md.append("|---|" + "---:|" * (len(R) + 1))
for key, lab in (("barrier", "ΔF‡ extended"), ("barrier_base", "ΔF‡ base grid"), ("dF_rxn", "ΔF_rxn")):
    v = np.array([S[r]["DFT/MM"][key] for r in R]); u = v - np.array([S[r]["ML/MM"][key] for r in R])
    md.append(f"| {lab}, seed 2027 | " + " | ".join(f"{S[r]['DFT/MM'][key]:.2f} ± {S[r]['DFT/MM'][key + '_err']:.2f}" for r in R)
              + f" | {v.mean():.2f} ± {v.std(ddof=1):.2f} |")
    md.append(f"| {lab}, seed 2027 − seed 2026 | " + " | ".join(f"{x:+.2f}" for x in u) + f" | {u.mean():+.2f} ± {u.std(ddof=1):.2f} |")

md.append("\n### Reweighting per window (0.05 A input; ESS/N, max single-frame weight fraction)\n")
md.append("| replica | ΔE SD range | ESS/N min (window) | max weight fraction (window) | LOW-OVERLAP windows | ESS < 5 |")
md.append("|---|---|---|---|---|---|")
for r in R:
    W = list(csv.DictReader(open(f"{out}/windows_{r}.csv")))
    sd = [float(w["dE_sd_kcal"]) for w in W]
    e = min(W, key=lambda w: float(w["ESS_over_N"])); m = max(W, key=lambda w: float(w["max_weight_fraction"]))
    low = [w["window"] for w in W if w["flag"] == "LOW-OVERLAP"]
    ess5 = [w["window"] for w in W if float(w["ESS"]) < 5]
    md.append(f"| {r} | {min(sd):.2f}–{max(sd):.2f} | {float(e['ESS_over_N']):.2f} (w{e['window']}) | "
              f"{float(m['max_weight_fraction']):.2f} (w{m['window']}) | {', '.join(low) or 'none'} | {', '.join(ess5) or 'none'} |")
open(f"{out}/summary.md", "w").write("\n".join(md).lstrip() + "\n")
with open(f"{out}/summary.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, list(rows[0])); wr.writeheader(); wr.writerows(rows)
print("\n".join(md))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, (col, title) in zip(axes, ((1, "ML/MM (MACE gas v3)"), (3, "DFT/MM reweighted (r2SCAN-3c)"))):
    for r in R:
        c = np.array([[float(v) for v in row] for row in list(csv.reader(open(f"{out}/pmf_{r}.csv")))[1:]])
        ok = np.isfinite(c[:, col])
        ax.plot(c[ok, 0], c[ok, col], label=r, lw=1)
        ax.fill_between(c[ok, 0], c[ok, col] - c[ok, col + 1], c[ok, col] + c[ok, col + 1], alpha=0.2)
    ax.set_title(title); ax.set_xlabel("RC = d(O3-C4) - d(C1-C6) / A"); ax.grid(alpha=0.3)
    ax.axvline(-2.5, color="grey", ls=":", lw=1)
axes[0].set_ylabel("F / kcal mol$^{-1}$"); axes[0].legend()
fig.suptitle("Gas phase, MACE gas v3, base + extension grid (0.05 A bins)", fontsize=10)
fig.tight_layout()
for ext in ("svg", "png"):
    fig.savefig(f"{out}/pmf.{ext}", dpi=120)
