#!/usr/bin/env python3
"""Summarize the frozen Stage-C gas-v2 extension benchmark outputs."""

import argparse
import csv
import hashlib
import json
import math
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EV_TO_KCAL_MOL = 23.06054783061903


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tracked_blob(repo, commit, path):
    revision = f"{commit}:{path}"
    blob = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "--verify", revision], text=True
    ).strip()
    content = subprocess.check_output(["git", "-C", str(repo), "cat-file", "blob", blob])
    return blob, content


def group_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[int(row["window_id"])].append(row)
    return groups


def stats(rows, baseline):
    energies = [float(row["energy_error_eV"]) for row in rows]
    kcal = [value * EV_TO_KCAL_MOL for value in energies]
    rc = [float(row["rc_A"]) for row in rows]
    n = len(rows)
    mean = statistics.mean(kcal)
    sd = statistics.stdev(kcal) if n > 1 else 0.0
    ordered = sorted(rows, key=lambda row: int(row["frame_id"].rsplit("-", 1)[1]))
    split = max(1, n // 2)
    first = [float(row["energy_error_eV"]) * EV_TO_KCAL_MOL for row in ordered[:split]]
    second = [float(row["energy_error_eV"]) * EV_TO_KCAL_MOL for row in ordered[split:]]
    components = sum(3 * int(row["n_atoms"]) for row in rows)
    force_mae = sum(
        float(row["force_component_mae_eV_per_A"]) * 3 * int(row["n_atoms"])
        for row in rows
    ) / components
    force_rmse = math.sqrt(sum(
        float(row["force_component_rmse_eV_per_A"]) ** 2 * 3 * int(row["n_atoms"])
        for row in rows
    ) / components)
    return {
        "n_frames": n,
        "rc_mean_A": statistics.mean(rc),
        "rc_min_A": min(rc),
        "rc_max_A": max(rc),
        "energy_mean_mace_minus_orca_kcal_mol": mean,
        "energy_sd_kcal_mol": sd,
        "energy_se_iid_kcal_mol": sd / math.sqrt(n) if n > 1 else 0.0,
        "energy_rmse_kcal_mol": math.sqrt(statistics.mean(value * value for value in kcal)),
        "energy_mae_kcal_mol": statistics.mean(abs(value) for value in kcal),
        "first_half_mean_kcal_mol": statistics.mean(first),
        "second_half_mean_kcal_mol": statistics.mean(second) if second else None,
        "second_minus_first_kcal_mol": statistics.mean(second) - statistics.mean(first) if second else None,
        "relative_to_original_test_mean_kcal_mol": mean - baseline,
        "force_component_mae_eV_per_A": force_mae,
        "force_component_rmse_eV_per_A": force_rmse,
        "n_force_components": components,
    }


def write_summary(path, groups, baseline, w46_mean):
    fields = [
        "window_id", "n_frames", "rc_mean_A", "rc_min_A", "rc_max_A",
        "energy_mean_mace_minus_orca_kcal_mol", "energy_sd_kcal_mol",
        "energy_se_iid_kcal_mol", "energy_rmse_kcal_mol", "energy_mae_kcal_mol",
        "relative_to_original_test_mean_kcal_mol", "relative_to_w46_kcal_mol",
        "first_half_mean_kcal_mol", "second_half_mean_kcal_mol",
        "second_minus_first_kcal_mol", "force_component_mae_eV_per_A",
        "force_component_rmse_eV_per_A", "n_force_components",
    ]
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for window in sorted(groups):
            result = stats(groups[window], baseline)
            result["window_id"] = window
            result["relative_to_w46_kcal_mol"] = result["energy_mean_mace_minus_orca_kcal_mol"] - w46_mean
            writer.writerow(result)


def write_plot(path, full, fps, baseline):
    width, height = 1000, 560
    left, right, top, bottom = 92, 28, 58, 86
    x0, x1 = 46, 65
    plotted = [stats(rows, baseline) for groups in (full, fps) for rows in groups.values()]
    values = [row["energy_mean_mace_minus_orca_kcal_mol"] for row in plotted]
    errors = [row["energy_se_iid_kcal_mol"] for row in plotted]
    low = min([baseline] + [v - e for v, e in zip(values, errors)]) - 0.5
    high = max([baseline] + [v + e for v, e in zip(values, errors)]) + 0.5
    if high - low < 1.0:
        low -= 0.5
        high += 0.5
    inner_w, inner_h = width - left - right, height - top - bottom

    def xp(window):
        return left + (window - x0) * inner_w / (x1 - x0)

    def yp(value):
        return top + (high - value) * inner_h / (high - low)

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#253247}.grid{stroke:#d8dee8;stroke-width:1}.axis{stroke:#34445c;stroke-width:1.5}.full{stroke:#1769aa;fill:#1769aa}.fps{stroke:#c45124;fill:#c45124}</style>',
        f'<text x="{width/2}" y="28" text-anchor="middle" font-size="19" font-weight="bold">Frozen gas-v2 residual by extension window</text>',
    ]
    ticks = 6
    for i in range(ticks + 1):
        value = low + (high - low) * i / ticks
        y = yp(value)
        svg.append(f'<line class="grid" x1="{left}" x2="{width-right}" y1="{y:.1f}" y2="{y:.1f}"/>')
        svg.append(f'<text x="{left-12}" y="{y+4:.1f}" text-anchor="end" font-size="12">{value:.1f}</text>')
    for window in range(x0, x1 + 1):
        x = xp(window)
        svg.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{top}" y2="{height-bottom}" opacity="0.42"/>')
        svg.append(f'<text x="{x:.1f}" y="{height-bottom+22}" text-anchor="middle" font-size="11">{window}</text>')
    svg.extend([
        f'<line class="axis" x1="{left}" x2="{width-right}" y1="{height-bottom}" y2="{height-bottom}"/>',
        f'<line class="axis" x1="{left}" x2="{left}" y1="{top}" y2="{height-bottom}"/>',
        f'<line x1="{left}" x2="{width-right}" y1="{yp(baseline):.1f}" y2="{yp(baseline):.1f}" stroke="#667085" stroke-dasharray="7,5"/>',
        f'<text x="{width-right-4}" y="{yp(baseline)-7:.1f}" text-anchor="end" font-size="11" fill="#667085">#58 mean {baseline:.2f}</text>',
        f'<text x="{(left+width-right)/2}" y="{height-20}" text-anchor="middle" font-size="14">B1 window index</text>',
        f'<text x="22" y="{top+inner_h/2}" text-anchor="middle" font-size="14" transform="rotate(-90 22 {top+inner_h/2})">MACE − ORCA mean (kcal/mol)</text>',
    ])
    for groups, class_name, offset in ((full, "full", -3), (fps, "fps", 3)):
        for window, rows in sorted(groups.items()):
            result = stats(rows, baseline)
            x = xp(window) + offset
            y = yp(result["energy_mean_mace_minus_orca_kcal_mol"])
            err = result["energy_se_iid_kcal_mol"] * inner_h / (high - low)
            svg.append(f'<line class="{class_name}" x1="{x:.1f}" x2="{x:.1f}" y1="{y-err:.1f}" y2="{y+err:.1f}" stroke-width="1.2"/>')
            svg.append(f'<line class="{class_name}" x1="{x-3:.1f}" x2="{x+3:.1f}" y1="{y-err:.1f}" y2="{y-err:.1f}" stroke-width="1.2"/>')
            svg.append(f'<line class="{class_name}" x1="{x-3:.1f}" x2="{x+3:.1f}" y1="{y+err:.1f}" y2="{y+err:.1f}" stroke-width="1.2"/>')
            svg.append(f'<circle class="{class_name}" cx="{x:.1f}" cy="{y:.1f}" r="3.5"/>')
    svg.extend([
        '<circle class="full" cx="710" cy="47" r="4"/><text x="721" y="51" font-size="12">All 1,000 labels</text>',
        '<circle class="fps" cx="845" cy="47" r="4"/><text x="856" y="51" font-size="12">FPS 100</text>',
        '</svg>',
    ])
    Path(path).write_text("\n".join(svg) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--selector", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    all_rows = read_csv(args.scores)
    selector = json.loads(args.selector.read_text(encoding="utf-8"))
    fps_ids = {frame["frame_id"] for frame in selector["frames"]}
    scored_ids = {row["frame_id"] for row in all_rows}
    if len(all_rows) != 1000 or len(scored_ids) != 1000:
        raise ValueError(f"Expected 1,000 uniquely scored frames; found {len(all_rows)} rows / {len(scored_ids)} IDs")
    if len(fps_ids) != 100 or not fps_ids.issubset(scored_ids):
        raise ValueError(f"Expected 100 FPS IDs included in score; found {len(fps_ids)} IDs, {len(fps_ids & scored_ids)} matched")
    baseline_rows = read_csv(args.baseline)
    baseline = -statistics.mean(float(row["ORCA_minus_MACE_eV"]) for row in baseline_rows) * EV_TO_KCAL_MOL
    fps_rows = [row for row in all_rows if row["frame_id"] in fps_ids]
    if len(fps_rows) != 100:
        raise ValueError(f"Expected 100 FPS scored rows; found {len(fps_rows)}")
    full_groups, fps_groups = group_rows(all_rows), group_rows(fps_rows)
    if set(full_groups) != set(range(46, 66)):
        raise ValueError(f"Unexpected full-set window IDs: {sorted(full_groups)}")
    if len(full_groups[46]) == 0:
        raise ValueError("Window 46 has no full-set reference labels")
    full_w46 = stats(full_groups[46], baseline)["energy_mean_mace_minus_orca_kcal_mol"]
    fps_w46 = stats(fps_groups[46], baseline)["energy_mean_mace_minus_orca_kcal_mol"]
    args.out.mkdir(parents=True, exist_ok=True)
    all_table = args.out / "extension_frames_1000.csv"
    with all_table.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    fps_table = args.out / "extension_frames_fps100.csv"
    with fps_table.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fps_rows[0]))
        writer.writeheader()
        writer.writerows(fps_rows)
    write_summary(args.out / "window_metrics_1000.csv", full_groups, baseline, full_w46)
    write_summary(args.out / "window_metrics_fps100.csv", fps_groups, baseline, fps_w46)
    write_plot(args.out / "window_residuals.svg", full_groups, fps_groups, baseline)

    full_summary = stats(all_rows, baseline)
    fps_summary = stats(fps_rows, baseline)
    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    input_path = REPO / "data/gasext.extxyz"
    working_bytes = input_path.read_bytes()
    source_commit = metrics["model"]["git_commit"]
    input_blob, tracked_bytes = tracked_blob(REPO, source_commit, "data/gasext.extxyz")
    if hashlib.sha256(working_bytes).hexdigest() != metrics["test_sha256"]:
        raise ValueError("Current working-tree input hash differs from the scored input hash")
    normalized_bytes = working_bytes.replace(b"\r\n", b"\n")
    if normalized_bytes != tracked_bytes:
        raise ValueError("Working-tree input differs from the source Git blob beyond CRLF/LF normalization")
    line_ending = "CRLF" if b"\r\n" in working_bytes else "LF"
    metrics.update({
        "input_provenance": {
            "path": "data/gasext.extxyz",
            "source_commit": source_commit,
            "git_blob_sha1": input_blob,
            "git_blob_sha256": hashlib.sha256(tracked_bytes).hexdigest(),
            "scored_working_tree_sha256": metrics["test_sha256"],
            "working_tree_line_endings": line_ending,
            "normalized_working_tree_matches_git_blob": True,
        },
        "execution": {
            "platform": "WSL2 Ubuntu",
            "environment": "pre-existing emle-gpu; no packages installed",
            "device": "cpu",
            "torch_threads": 2,
            "torch_interop_threads": 2,
            "cuda_available_but_unused": True,
            "python": "3.12.16",
            "packages": {
                "numpy": "2.5.5",
                "scipy": "1.18.1",
                "ase": "3.30.0",
                "torch": "2.14.1",
                "e3nn": "0.4.4",
                "mace-torch": "0.3.17",
                "emle-engine": "2.2.0.dev7+g1fd14ce18",
            },
            "emle_used_for_this_mace_inference": False,
        },
        "baseline_original_test": {
            "path": str(args.baseline).replace("\\", "/"),
            "n_frames": len(baseline_rows),
            "mean_mace_minus_orca_kcal_mol": baseline,
        },
        "extension_full_1000": full_summary,
        "extension_fps100": fps_summary,
        "selector": {
            "path": str(args.selector).replace("\\", "/"),
            "method": selector["method"],
            "n_frames": len(fps_ids),
            "per_window": selector["per_window"],
        },
        "score_table_sha256": sha256(args.scores),
        "fps_frame_ids_sha256": hashlib.sha256("\n".join(sorted(fps_ids)).encode()).hexdigest(),
        "uncertainty_note": "Per-window SE is sample SD/sqrt(n) across selected configurations. It is descriptive and does not correct for temporal correlation or the serially seeded 20-window chain. FPS100 is a deterministic diversity subset, so its SE is not a sampling uncertainty.",
    })
    metrics_path = args.out / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    report = [
        "# Frozen Stage-C gas-v2 reactant-extension benchmark",
        "",
        "## Scope",
        "",
        "This is a fixed-model evaluation, not a fit, PMF estimate, or reweighting calculation. The frozen descriptor and weights are identified by SHA256 in `metrics.json`; the evaluator loaded them from the main-branch snapshot recorded there. The labeled extension comprises B1 DFTB2/mio-1-1 configurations from 20 serially seeded windows, with 50 ORCA 6.1.0 labels per window.",
        "",
        "The evaluator scored every frame in the 1,000-frame pool. The #90 farthest-point subset of 100 frames is reported separately for training-set planning; it is a deterministic diversity sample and must not be interpreted as an ensemble sample or D-ensemble weight.",
        "",
        "Inference ran in the pre-existing WSL2 `emle-gpu` environment with MACE 0.3.17, Torch 2.14.1 and two CPU threads. CUDA was available but unused; `emle-engine` was installed but not called by this vacuum MACE scorer. No packages were installed.",
        "",
        "The scored input's raw working-tree SHA256 and canonical Git-blob SHA256 are both recorded in `metrics.json`. The WSL run read a CRLF Windows working-tree checkout; its bytes match the recorded source commit after CRLF→LF normalization. This line-ending difference does not change parsed frame data.",
        "",
        "## Overall results",
        "",
        f"- Full set: {len(all_rows)} frames, {full_summary['n_force_components']} force components; mean signed MACE−ORCA energy residual {full_summary['energy_mean_mace_minus_orca_kcal_mol']:.3f} kcal/mol (frame SD {full_summary['energy_sd_kcal_mol']:.3f}; descriptive iid SE {full_summary['energy_se_iid_kcal_mol']:.3f}); energy RMSE {full_summary['energy_rmse_kcal_mol']:.3f} kcal/mol.",
        f"- FPS subset: {len(fps_rows)} frames; mean signed residual {fps_summary['energy_mean_mace_minus_orca_kcal_mol']:.3f} kcal/mol; energy RMSE {fps_summary['energy_rmse_kcal_mol']:.3f} kcal/mol.",
        f"- #58 original held-out mean (same MACE−ORCA sign): {baseline:.3f} kcal/mol.",
        f"- The full-set window-46 mean is {full_w46:.3f} kcal/mol; the FPS100 window-46 mean is {fps_w46:.3f} kcal/mol.",
        "",
        "## Full-set window means",
        "",
        "Residuals and contrasts are in kcal/mol. `vs #58` is the window mean minus the frozen original held-out mean. `vs w46` is the window mean minus the full-set w46 mean. SE is the descriptive frame-level sample SD/√n.",
        "",
        "| Window | n | Mean | SE | vs #58 | vs w46 | RC range (Å) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for window in sorted(full_groups):
        row = stats(full_groups[window], baseline)
        report.append(f"| {window} | {row['n_frames']} | {row['energy_mean_mace_minus_orca_kcal_mol']:.3f} | {row['energy_se_iid_kcal_mol']:.3f} | {row['relative_to_original_test_mean_kcal_mol']:.3f} | {row['energy_mean_mace_minus_orca_kcal_mol']-full_w46:.3f} | {row['rc_min_A']:.3f}…{row['rc_max_A']:.3f} |")
    report.extend([
        "",
        "## Interpretation limits",
        "",
        "- The B1 configurations were generated with DFTB2/mio-1-1, so this evaluates v2 on geometries visited by that Hamiltonian. It does not establish that v2 dynamics remains in the extension basin.",
        "- The windows are one serially seeded chain rather than 20 independent replicas. Frame-level SEs ignore time correlation; lower- and upper-frame-ID half means and their difference are included in the window CSV as a simple drift diagnostic. Frame IDs preserve source trajectory ordering. In particular, the previously reported slow torsional correlation in w55 limits iid interpretations.",
        "- Windows 60–62 are retained separately in the full window table to show the off-centre extension region.",
        "- No v3 model is fitted here. Any future fit must declare new held-out data because these public benchmark labels have now been scored.",
        "",
        "## Artifacts",
        "",
        "- `extension_frames_1000.csv`: per-frame IDs, window/RC, signed energy residual, force-error summaries, and model hashes.",
        "- `extension_frames_fps100.csv`: separate per-frame table for the deterministic #90 subset.",
        "- `window_metrics_1000.csv` and `window_metrics_fps100.csv`: per-window summary tables.",
        "- `window_residuals.svg`: full-set and FPS100 signed residuals by window, with descriptive SE bars and the #58 mean reference.",
        "- `metrics.json`: source commit, model and data hashes, summary metrics, selector provenance, and uncertainty note.",
        "",
    ])
    (args.out / "README.md").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()
