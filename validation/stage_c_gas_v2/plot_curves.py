"""Render the held-out parent curves from the fixed score tables."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return [r for r in csv.DictReader(handle) if r["split"] == "test"]


def plot(folder):
    curves = read(folder / "full_stretch_curves.csv")
    segments = read(folder / "full_stretch_projected_forces.csv")
    parents = sorted({r["parent_frame_id"] for r in curves})
    fig, axes = plt.subplots(2, len(parents), figsize=(4.4*len(parents), 6.0), squeeze=False,
                             sharex="col", sharey="row", layout="constrained")
    colors = {"RKS": "#262626", "v1": "#b65d12", "v2": "#20679a"}
    styles = {"RKS": "-", "v1": "--", "v2": "-"}
    for col, parent in enumerate(parents):
        ax_e, ax_f = axes[:, col]
        ax_e.set_title(parent)
        for name in colors:
            model = "v1" if name == "RKS" else name
            points = sorted((r for r in curves if r["model"] == model and r["parent_frame_id"] == parent),
                            key=lambda r: float(r["shorter_A"]))
            x = {r["frame_id"]: float(r["shorter_A"]) for r in points}
            energy = "reference_delta_E_eV" if name == "RKS" else "model_delta_E_eV"
            ax_e.plot(list(x.values()), [float(r[energy]) for r in points], styles[name],
                      color=colors[name], marker="o", ms=3.5, label=name)
            force = "ORCA_projected_force_eV_per_A" if name == "RKS" else "model_projected_force_eV_per_A"
            groups = {}
            for r in segments:
                if r["model"] == model and r["parent_frame_id"] == parent:
                    group = groups.setdefault((r["start_frame_id"], r["end_frame_id"]), [])
                    group.append((x[r["endpoint_frame_id"]], float(r[force])))
            for segment in groups.values():
                sx, sy = zip(*sorted(segment))
                ax_f.plot(sx, sy, styles[name], color=colors[name], marker="o", ms=3.5)
        for ax in (ax_e, ax_f):
            ax.axvspan(2.5, 3., color="#e6edf0", alpha=0.65, zorder=-2)
            ax.axhline(0., color="0.75", linewidth=0.8, zorder=-1)
            ax.spines[["top","right"]].set_visible(False)
        ax_f.set_xlabel("Shorter reactive bond (Å)")
    axes[0,0].set_ylabel("Energy above shortest point (eV)")
    axes[1,0].set_ylabel("Outward projected force (eV/Å)")
    axes[0,0].legend(frameon=False, loc="upper left")
    fig.savefig(folder / "heldout_stretch.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    plot(parser.parse_args().folder)
