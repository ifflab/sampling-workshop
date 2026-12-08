"""Plot the shorter reactive distance for the published v1 and v2 w21 trajectories."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    t = np.array([float(r["time_ps"]) for r in rows])
    shorter = np.array([min(float(r["d_O3_C4_A"]), float(r["d_C1_C6_A"])) for r in rows])
    if (
        t.shape != (201,)
        or not np.allclose(t, np.arange(201) * 0.005)
        or not np.isfinite(shorter).all()
    ):
        raise ValueError(f"Expected 201 finite states at 5 fs intervals: {path.name}")
    return t, shorter


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1", type=Path, default=here.parent / "stage_d_w21_onset/trace.csv")
    parser.add_argument("--v2-dir", type=Path, default=here)
    parser.add_argument("--out", type=Path, default=here / "w21_stability.png")
    args = parser.parse_args()
    v1 = load(args.v1)
    v2 = [load(args.v2_dir / f"d_gas_v2_w21_gate_r0{i}_trace.csv") for i in (1, 2)]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#55616A",
            "axes.linewidth": 0.7,
        }
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.3, 3.65))
    fig.subplots_adjust(left=0.083, right=0.975, bottom=0.25, top=0.79, wspace=0.31)
    fig.suptitle(
        "Shorter reactive distance during gas w21 equilibration",
        x=0.083,
        y=0.98,
        ha="left",
        fontsize=14,
        fontweight="bold",
        color="#172933",
    )
    for ax in (left, right):
        ax.set_xlim(0, 1)
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.tick_params(length=3, colors="#384650")
        ax.set_xlabel("Time (ps)")
        ax.grid(axis="y", color="#E2E5E7", linewidth=0.65)
        ax.set_axisbelow(True)
        ax.axhline(3, color="#45505C", linestyle=(0, (3, 3)), linewidth=1.0)
    left.set_title("v1 onset replay", loc="left", fontsize=10.5, fontweight="bold", pad=8)
    right.set_title(
        "v2 fresh trials · expanded vertical scale",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    left.set_ylabel("min[O3–C4, C1–C6] (Å)")
    left.set_ylim(0, max(14, 2 * np.ceil(max(v1[1]) / 2)))
    left.set_yticks(np.arange(0, left.get_ylim()[1] + 0.1, 2))
    left.plot(*v1, color="#99481D", linewidth=1.45)
    k = np.flatnonzero(v1[1] > 3)[0]
    left.scatter(
        v1[0][k], v1[1][k], s=22, color="#99481D", edgecolors="white", linewidth=0.6, zorder=4
    )
    left.annotate(
        f"First above 3 Å\n{v1[0][k]:.3f} ps",
        (v1[0][k], v1[1][k]),
        xytext=(0.23, 0.7),
        textcoords="data",
        fontsize=8.4,
        color="#673914",
        arrowprops={"arrowstyle": "-", "color": "#845232", "lw": 0.8},
    )
    right.set_ylim(1.58, 3.16)
    right.set_yticks([1.6, 2, 2.4, 2.8, 3])
    right.text(0.985, 3.035, "3 Å threshold", ha="right", va="bottom", fontsize=8, color="#45505C")
    right.plot(*v2[0], color="#145B92", label="v2 · 00006", linewidth=1.35)
    right.plot(*v2[1], color="#007F69", label="v2 · 00972", linestyle=(0, (4, 2)), linewidth=1.35)
    right.legend(
        loc="upper left",
        bbox_to_anchor=(0.01, 0.90),
        ncol=2,
        frameon=False,
        fontsize=8.2,
        handlelength=2.3,
        columnspacing=1.2,
    )
    fig.text(
        0.083,
        0.045,
        "v1 started from B1 w21 frame 00502. v2 started from 00006 and 00972. Each trial used a different thermostat seed.",
        color="#47545D",
        fontsize=8.5,
    )
    fig.savefig(
        args.out, dpi=190, facecolor="white", metadata={"Title": "Gas w21 reactive distances"}
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
