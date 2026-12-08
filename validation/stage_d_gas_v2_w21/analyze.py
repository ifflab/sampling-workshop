"""Check 201 saved states of one diagnostic gas equilibration. No calculators or dynamics."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from scipy.io import netcdf_file
from scipy.sparse.csgraph import connected_components

symbols = ["C", "C", "O", "C", "C", "C"] + ["H"] * 8
z = np.array([6, 6, 8, 6, 6, 6] + [1] * 8, dtype="<i8")
heavy = ["C1", "C2", "O3", "C4", "C5", "C6"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(x):
    return hashlib.sha256(z.tobytes() + np.round(x, 8).astype("<f8").tobytes()).hexdigest()


def xyz_rst(path):
    if path.read_bytes()[:3] == b"CDF":
        with netcdf_file(str(path), "r", mmap=False) as nc:
            return np.asarray(nc.variables["coordinates"][:], float).reshape(14, 3)
    lines = path.read_text().splitlines()
    if int(lines[1].split()[0]) != 14:
        raise ValueError("Amber restart atom count")
    values = [
        float(line[i : i + 12])
        for line in lines[2:9]
        for i in range(0, len(line), 12)
        if line[i : i + 12].strip()
    ]
    return np.array(values).reshape(14, 3)


def geom(x):
    if x.shape != (14, 3) or not np.all(np.isfinite(x)):
        raise ValueError("invalid solute geometry")
    ds = np.linalg.norm(x[:, None] - x[None, :], axis=-1)
    a, b = float(ds[2, 3]), float(ds[0, 5])
    k = int(np.argmin(ds[8, :6]))
    count = int(connected_components(ds < 5.0, directed=False, return_labels=False))
    return dict(
        d_O3_C4_A=a,
        d_C1_C6_A=b,
        rc_A=a - b,
        min_reactive_A=min(a, b),
        n_components_5A=count,
        at_least_one_bond_le3A=int(min(a, b) <= 3),
        connected_5A=int(count == 1),
        H9_C2_A=float(ds[8, 1]),
        H9_C6_A=float(ds[8, 5]),
        H9_nearest_heavy_atom=heavy[k],
        H9_nearest_heavy_distance_A=float(ds[8, k]),
        snapshot_sha256=digest(x),
    )


def read_trial(wd, caproot):
    with netcdf_file(str(wd / "eq.nc"), "r", mmap=False) as nc:
        pos = nc.variables["coordinates"][:].copy().astype(float)
        times = nc.variables["time"][:].copy()
    if pos.shape != (200, 14, 3) or not np.allclose(
        times, np.arange(1, 201) * 0.005, rtol=0, atol=2e-7
    ):
        raise ValueError("incomplete or mistimed 5-fs trajectory")
    raw = sorted(caproot.glob("step_*"))
    expected = [f"step_{s:06d}" for s in range(0, 1000, 5)]
    if [p.name for p in raw] != expected:
        raise ValueError("missing or unexpected EXTERN snapshot")
    rows = []
    largest = 0.0
    x0 = xyz_rst(wd / "min.rst7")
    for s in range(0, 1001, 5):
        rendered = x0 if s == 0 else pos[s // 5 - 1]
        if s < 1000:
            folder = caproot / expected[s // 5]
            xyz = [
                line.split()
                for line in (folder / "inpfile.xyz").read_text().splitlines()[2:]
                if line.strip()
            ]
            if [line[0] for line in xyz] != symbols:
                raise ValueError("atom identity mismatch")
            x = np.array([line[1:4] for line in xyz], float)
            tag = json.loads((folder / "meta.json").read_bytes())
            ef = np.array(
                [
                    float(line)
                    for line in (folder / "orc_job.engrad").read_text().splitlines()
                    if line.strip() and not line.lstrip().startswith("#")
                ]
            )
            if (
                tag["status"] != "ok"
                or tag["n_mm_sites"] != 0
                or tag["md_step"] != s
                or ef.shape != (43,)
                or not np.all(np.isfinite(ef))
                or abs(ef[0] - tag["server_energy_Eh"]) > 1e-10
            ):
                raise ValueError(f"invalid vacuum reference capture at {s}")
            source = "EXTERN"
        else:
            x = xyz_rst(wd / "eq.rst7")
            source = "terminal_restart"
        delta = float(np.max(abs(rendered - x)))
        largest = max(largest, delta)
        if delta > 2e-5:
            raise ValueError(f"trajectory mismatch at {s}: {delta}")
        rows.append(dict(step=s, time_ps=s * 0.001, coordinate_source=source, **geom(x)))
    return rows, largest


def summarize(rows):
    bad_bond = [r for r in rows if not r["at_least_one_bond_le3A"]]
    bad_graph = [r for r in rows if not r["connected_5A"]]
    changes = [
        dict(
            step=b["step"], from_atom=a["H9_nearest_heavy_atom"], to_atom=b["H9_nearest_heavy_atom"]
        )
        for a, b in zip(rows, rows[1:])
        if a["H9_nearest_heavy_atom"] != b["H9_nearest_heavy_atom"]
    ]

    def bounds(k):
        return [min(r[k] for r in rows), max(r[k] for r in rows)]

    return dict(
        n_saved=len(rows),
        connected_5A_pass=len(rows) - len(bad_graph),
        first_graph_failure_step=bad_graph[0]["step"] if bad_graph else None,
        at_least_one_bond_le3A_pass=len(rows) - len(bad_bond),
        first_bond_failure_step=bad_bond[0]["step"] if bad_bond else None,
        passed_primary=not (bad_bond or bad_graph),
        ranges_A={
            k: bounds(k)
            for k in ("d_O3_C4_A", "d_C1_C6_A", "rc_A", "min_reactive_A", "H9_C2_A", "H9_C6_A")
        },
        H9_nearest_heavy_initial=rows[0]["H9_nearest_heavy_atom"],
        H9_nearest_heavy_final=rows[-1]["H9_nearest_heavy_atom"],
        H9_nearest_heavy_counts={
            h: sum(r["H9_nearest_heavy_atom"] == h for r in rows) for h in heavy
        },
        H9_nearest_heavy_changes=changes,
    )


def temperature(wd):
    text = (wd / "eq.out").read_text()
    pattern = r"NSTEP\s*=\s*(\d+)\s+TIME\(PS\)\s*=\s*([.0-9]+)\s+TEMP\(K\)\s*=\s*([.0-9]+)"
    records = re.findall(pattern, text.split("A V E R A G E S", 1)[0])
    avg = re.findall(pattern, text.split("A V E R A G E S", 1)[1].split("R M S", 1)[0])
    if not records or int(records[-1][0]) != 1000 or not avg:
        raise ValueError("incomplete thermodynamic record")
    return dict(
        mean_K=float(avg[0][2]),
        final_K=float(records[-1][2]),
        logged_range_K=[min(float(r[2]) for r in records), max(float(r[2]) for r in records)],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--window", required=True, type=Path, help="completed Stage D gas/w21 output directory"
    )
    parser.add_argument("--out", required=True, type=Path, help="path for the derived geometry CSV")
    args = parser.parse_args()
    rows, delta = read_trial(args.window, args.window / "capture_eq")
    with args.out.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(
        json.dumps(
            dict(
                **summarize(rows),
                temperatures=temperature(args.window),
                max_coordinate_crosscheck_A=delta,
                trace_sha256=sha(args.out),
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
