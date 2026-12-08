#!/usr/bin/env python3
"""Stage B1 extra (proposal #70, row 6): DFTB2 gas windows on the stretched-bond wall.

The v1 gas MACE model has a spurious minimum where both reactive bonds stretch at a fixed
RC = d(O3-C4) - d(C1-C6) (#55, #61, #69). B1's umbrella windows never go there: the
shorter reactive bond is <= 2.19 A in all 8,894 B1 gas frames. These windows add a second
harmonic restraint on the bond sum s = d(O3-C4) + d(C1-C6), so the thermal DFTB2 ensemble
on that wall can be labelled by B2 and used for training (alongside #63's rigid scans).

For every RC window id in --rc-windows (ids of system/rc.json) this writes one directory
<out>/rc<id> laid out like make_windows.py output, so run_windows.sh, select_frames.py and
check_coverage.py work unchanged:
    w<id*10+k>/  one window per s centre k (ascending), restraints in rc.rst
    windows.json (phase "gasstretch", so frame IDs are b1-gasstretch-w<id*10+k>-<frame>)
    chains.txt   one seeding chain, s ascending, from <out>/rc<id>/start.rst7
start.rst7 is written from the first selected frame of that RC window in the B1 gas data
(--b1-frames, default data/b1/gas.extxyz). Since s = |RC| + 2 min(d1, d2), an s centre
of |RC0| + 2 m puts the shorter reactive bond near m.

After select_frames.py has run in every <out>/rc<id> (output in <out>/rc<id>/frames),
    stretch_windows.py --handoff <out> --handoff-file data/b1/gasstretch.extxyz
writes the B2 handoff: phase=gas (read by b2_make_inputs.py), window_id=-1 (not a PMF
window; E excludes it), and the provenance in source_window_id, rc_window_id, s_center,
min_bond_target, parent_frame_id/parent_source_id (the B1 start frame of the chain) and
sibling_group (b1-gasstretch-rc<id>: the six windows of one chain are correlated through
the seeding chain, so C should keep a group in one split). H-topology guard (#81): a frame
where an H's nearest heavy atom differs from the chain's start structure gets h_topology_ok=0,
h_moved (e.g. "H9:C2->C6") and selected=0, unless --keep-h-migration. Frame and source IDs keep the
b1-gasstretch-w<id> form.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b1common as bc  # noqa: E402
import make_windows as mw  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")


def sum_restraint(atoms, s0, k_amber):
    iat = ",".join(str(atoms[a]) for a in ("O3", "C4", "C1", "C6"))
    return (f"# s = d(O3-C4) + d(C1-C6), E = {k_amber} * (s - {s0})^2 kcal/mol\n"
            f" &rst iat={iat}, rstwt=1.0,1.0,\n"
            f"  r1={s0 - 50.0:.4f}, r2={s0:.4f}, r3={s0:.4f}, r4={s0 + 50.0:.4f},\n"
            f"  rk2={k_amber}, rk3={k_amber}, /\n")


def write_rst7(path, xyz, title="B1 stretch start"):
    """Amber ASCII restart, coordinates only (sander starts it with irest=0)."""
    lines = [title, f"{len(xyz):6d}"]
    flat = [v for p in xyz for v in p]
    for i in range(0, len(flat), 6):
        lines.append("".join(f"{v:12.7f}" for v in flat[i:i + 6]))
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def first_selected(frames, window_id):
    for f in frames:
        if f["info"]["window_id"] == window_id and f["info"]["selected"] == 1:
            return f
    raise ValueError(f"no selected B1 frame for window {window_id}")


def handoff(out, path, keep_h_migration=False):
    """Merge <out>/rc*/frames/gasstretch.extxyz into one B2-ready file (see module doc).

    H-topology guard (#81): every frame is compared with its chain's start structure
    (<out>/rc<id>/start.rst7, a B1 reactant-path frame); a frame where any H's nearest heavy
    atom changed (e.g. H9 C2->C6, propene + ketene) gets h_topology_ok=0 and h_moved, and is
    deselected (selected=0, not sent to B2) unless keep_h_migration."""
    import glob
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import b2_io
    frames = []
    for d in sorted(glob.glob(os.path.join(out, "rc*"))):
        meta = json.load(open(os.path.join(d, "windows.json")))
        rid = int(os.path.basename(d)[2:])
        wins = {w["window_id"]: w for w in meta["windows"]}
        parent = meta["start_frame_id"]
        ref = None
        for fr in b2_io.read_extxyz(os.path.join(d, "frames", "gasstretch.extxyz")):
            info = fr["info"]
            w = wins[info["window_id"]]
            if ref is None:
                ref = bc.h_topology(fr["symbols"], bc.read_rst7(os.path.join(d, "start.rst7")))
            moved = bc.h_moves(fr["symbols"], [list(map(float, x)) for x in fr["pos"]], ref)
            selected = int(info["selected"]) if (keep_h_migration or not moved) else 0
            new = {"frame_id": info["frame_id"], "source_id": info["source_id"], "window_id": -1,
                   "rc": info["rc"], "phase": "gas", "selected": selected,
                   "source_window_id": info["window_id"], "rc_window_id": rid, "rc_center": w["center"],
                   "s_center": w["s_center"], "min_bond_target": w["min_bond_target"],
                   "parent_frame_id": parent, "parent_source_id": parent.rsplit("-", 1)[0],
                   "sibling_group": f"b1-gasstretch-rc{rid:02d}", "k_amber": info["k_amber"],
                   "k_sum_amber": meta["k_sum_amber"], "time_ps": info["time_ps"], "tau_ps": info["tau_ps"],
                   "level": info["level"], "ensemble": "diagnostic",
                   "h_topology_ok": int(not moved), "h_moved": ",".join(moved) or "none"}
            frames.append({"symbols": fr["symbols"], "pos": fr["pos"], "arrays": {}, "info": new})
    b2_io.write_extxyz(path, frames)
    return frames


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rc-json", default=os.path.join(ROOT, "system", "rc.json"))
    p.add_argument("--b1-frames", default=os.path.join(ROOT, "data", "b1", "gas.extxyz"))
    p.add_argument("--out", help="output directory (window mode)")
    p.add_argument("--handoff", help="merge the frames of an existing <out> into a B2 handoff file")
    p.add_argument("--handoff-file", default=os.path.join(ROOT, "data", "b1", "gasstretch.extxyz"))
    p.add_argument("--keep-h-migration", action="store_true",
                   help="handoff: keep frames whose H topology changed selected (still flagged h_topology_ok=0)")
    p.add_argument("--rc-windows", default="19,20,21,22,23", help="rc.json window ids (TS region)")
    p.add_argument("--min-bond", default="2.3,2.5,2.75,3.0,3.5,4.0",
                   help="target shorter reactive bond m (A); s centre = |RC0| + 2 m")
    p.add_argument("--k-sum", type=float, default=50.0, help="k_amber of the s restraint")
    p.add_argument("--slko", default=mw.default_slko())
    p.add_argument("--seed-ps", type=float, default=1.0)
    p.add_argument("--eq-ps", type=float, default=5.0)
    p.add_argument("--prod-ps", type=float, default=20.0)
    p.add_argument("--save-ps", type=float, default=0.1)
    p.add_argument("--dt", type=float, default=0.001)
    p.add_argument("--ig-base", type=int, default=9100)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if a.handoff:
        fr = handoff(a.handoff, a.handoff_file, a.keep_h_migration)
        bad = [f for f in fr if not f["info"]["h_topology_ok"]]
        print(f"{len(fr)} frames, {sum(f['info']['selected'] for f in fr)} selected -> {a.handoff_file}; "
              f"H topology changed in {len(bad)} ({sum(f['info']['selected'] for f in bad)} of them selected)")
        return 0
    if not a.out:
        sys.exit("--out is required")
    if not a.slko:
        sys.exit("--slko not given and AMBERHOME not set")
    slko = a.slko if a.slko.endswith("/") else a.slko + "/"
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import b2_io
    rc = bc.load_rc(a.rc_json)
    k, temp, atoms = rc["k_amber"], rc["temperature_K"], rc["atoms"]
    frames = b2_io.read_extxyz(a.b1_frames)
    mins = [float(x) for x in a.min_bond.split(",")]
    if len(mins) > 10 or mins != sorted(mins):
        sys.exit("--min-bond: at most 10 increasing values")
    steps = lambda ps: int(round(ps / a.dt))  # noqa: E731
    save = steps(a.save_ps)
    qmmask = ":1"
    for rid in (int(x) for x in a.rc_windows.split(",")):
        c = rc["centers"][rid]
        d = os.path.join(a.out, f"rc{rid:02d}")
        os.makedirs(d, exist_ok=True)
        f0 = first_selected(frames, rid)
        write_rst7(os.path.join(d, "start.rst7"), f0["pos"], f"B1 stretch start from {f0['info']['frame_id']}")
        windows, ids = [], []
        for kk, m in enumerate(mins):
            i = rid * 10 + kk
            s0 = abs(c) + 2.0 * m
            wd = os.path.join(d, f"w{i:02d}")
            os.makedirs(wd, exist_ok=True)
            ig = a.ig_base + i
            files = {
                "rc.rst": mw.restraint(atoms, c, k) + sum_restraint(atoms, s0, a.k_sum),
                "seed_first.in": mw.md_input(f"B1 stretch w{i} seed (first)", "gas", steps(a.seed_ps), 0, ig,
                                             save, a.dt, qmmask, slko, "seed_rc.dat", temp),
                "seed.in": mw.md_input(f"B1 stretch w{i} seed", "gas", steps(a.seed_ps), 1, ig,
                                       save, a.dt, qmmask, slko, "seed_rc.dat", temp),
                "eq.in": mw.md_input(f"B1 stretch w{i} equilibration", "gas", steps(a.eq_ps), 1, ig + 1000,
                                     save, a.dt, qmmask, slko, "eq_rc.dat", temp),
                "prod.in": mw.md_input(f"B1 stretch w{i} production", "gas", steps(a.prod_ps), 1, ig + 2000,
                                       save, a.dt, qmmask, slko, "prod_rc.dat", temp),
            }
            for name, txt in files.items():
                with open(os.path.join(wd, name), "w") as fh:
                    fh.write(txt)
            windows.append({"window_id": i, "dir": f"w{i:02d}", "center": c, "rc_window_id": rid,
                            "s_center": s0, "min_bond_target": m})
            ids.append(i)
        meta = {
            "stage": "B1-stretch", "phase": "gasstretch", "rc": "d(O3-C4) - d(C1-C6)", "rc_unit": "A",
            "atoms_1based": atoms, "k_amber": k, "k_harmonic": rc["k_harmonic"],
            "s": "d(O3-C4) + d(C1-C6)", "k_sum_amber": a.k_sum,
            "k_amber_convention": "E = k_amber * (RC - RC0)^2 + k_sum_amber * (s - s0)^2",
            "level": f"{bc.THEORY}/{bc.SLKO_SET} (sander)", "temperature_K": temp,
            "dt_ps": a.dt, "save_ps": a.save_ps, "seed_ps": a.seed_ps, "eq_ps": a.eq_ps, "prod_ps": a.prod_ps,
            "start_frame_id": f0["info"]["frame_id"], "start_rc": [bc.rc_value(f0["pos"], atoms)],
            "chains": [{"start": 0, "up": ids, "down": []}], "windows": windows,
            "note": "not an umbrella grid for a PMF: training/labelling geometries only",
        }
        with open(os.path.join(d, "windows.json"), "w") as fh:
            json.dump(meta, fh, indent=1)
        with open(os.path.join(d, "chains.txt"), "w") as fh:
            fh.write(f"0 up {' '.join(map(str, ids))} down \n")
        print(f"rc{rid:02d} (RC0 {c:+.2f}): windows {ids[0]}..{ids[-1]}, s0 = "
              + ", ".join(f"{abs(c) + 2 * m:.2f}" for m in mins) + f"; start {f0['info']['frame_id']}")


if __name__ == "__main__":
    sys.exit(main())
