#!/usr/bin/env python3
"""Stage B1: write sander DFTB2/MM umbrella-sampling inputs along the RC (proposal #12).

RC = d(O3-C4) - d(C1-C6) (A), restrained with sander's generalised distance restraint
(iat = O3,C4,C1,C6 ; rstwt = 1.0,-1.0), E = k_amber * (RC - RC0)^2.

For every window i this writes <out>/w<ii>/:
    seed_first.in   first window of a seeding chain (new velocities, from the start structure)
    seed.in         later windows of a chain (continues from the previous window's seed)
    eq.in, prod.in  equilibration and production, started from this window's seed
    rc.rst          the restraint (DISANG file)
and <out>/windows.json with the window centres, both force-constant conventions, the
seeding chains, the MD settings and the QM level, plus chains.txt for run_windows.sh.

Seeding: one chain starts from --start (the reactant) at the window nearest its RC and walks
outwards in both directions, each window seeded from the previous one. An optional second
start structure (--start2, e.g. the TS) seeds the windows nearer to its RC than to the
reactant's; the reactant chain then stops there.

Gas phase: whole solute DFTB2, no periodicity (igb=6). Water: solute (--qmmask) DFTB2,
OPC3 MM with electrostatic embedding, PME (qm_ewald=1), NVT. Both at umbrella.temperature_K of rc.json (Langevin), 1 fs.
Standard library only, so it runs on any login node.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b1common as bc  # noqa: E402


def default_slko():
    home = os.environ.get("AMBERHOME")
    return os.path.join(home, "dat", "slko", bc.SLKO_SET) + "/" if home else None


def cntrl(phase, nsteps, irest, ig, save_steps, dt, temp, dumpave):
    c = {
        "imin": 0, "nstlim": nsteps, "dt": dt,
        "irest": irest, "ntx": 5 if irest else 1, "tempi": temp, "temp0": temp,
        "ntt": 3, "ig": ig, "ntpr": 10 * save_steps, "ntwr": nsteps,
        "ntwx": save_steps if dumpave == "prod_rc.dat" else 0, "ioutfm": 1, "nmropt": 1, "ifqnt": 1,
    }
    if phase == "gas":
        c.update(ntb=0, igb=6, cut=999.0, ntc=1, ntf=1, gamma_ln=5.0)
    else:
        c.update(ntb=1, cut=10.0, ntc=2, ntf=2, noshakemask="':1'", gamma_ln=2.0, iwrap=0)
    return c


def qmmm(phase, qmmask, slko):
    q = {"qmmask": f"'{qmmask}'", "qmcharge": 0, "spin": 1, "qm_theory": f"'{bc.THEORY}'",
         "qmshake": 0, "dftb_slko_path": f"'{slko}'", "writepdb": 0}
    if phase == "water":
        # qmcut 8 A (Amber default): QM extent + 2*qmcut must fit in the cell; stage A's
        # truncated octahedron has an inscribed radius of 12.7 A, so 10 A does not fit.
        q.update(qmcut=8.0, qm_ewald=1)
    return q


def namelist(name, d):
    body = ",\n".join(f"  {k}={v}" for k, v in d.items())
    return f" &{name}\n{body},\n /\n"


def md_input(title, phase, nsteps, irest, ig, save_steps, dt, qmmask, slko, dumpave, temp):
    txt = f"{title}\n" + namelist("cntrl", cntrl(phase, nsteps, irest, ig, save_steps, dt, temp, dumpave))
    txt += namelist("qmmm", qmmm(phase, qmmask, slko))
    txt += f" &wt type='DUMPFREQ', istep1={save_steps} /\n &wt type='END' /\n"
    txt += f"DISANG=rc.rst\nDUMPAVE={dumpave}\n"
    return txt


def restraint(atoms, center, k_amber):
    iat = ",".join(str(atoms[a]) for a in ("O3", "C4", "C1", "C6"))
    return (f"# RC = d(O3-C4) - d(C1-C6), E = {k_amber} * (RC - {center})^2 kcal/mol\n"
            f" &rst iat={iat}, rstwt=1.0,-1.0,\n"
            f"  r1={center - 50.0:.4f}, r2={center:.4f}, r3={center:.4f}, r4={center + 50.0:.4f},\n"
            f"  rk2={k_amber}, rk3={k_amber}, /\n")


def chains(centers, rc_start, rc_start2=None):
    """Seeding chains as lists of window indices; the first entry of a chain starts from
    its structure, the rest from the previous window."""
    n = len(centers)
    near = lambda r: min(range(n), key=lambda i: abs(centers[i] - r))  # noqa: E731
    owner = [0] * n
    if rc_start2 is not None:
        owner = [0 if abs(c - rc_start) <= abs(c - rc_start2) else 1 for c in centers]
    out = []
    for s, r in ((0, rc_start), (1, rc_start2)):
        if r is None:
            continue
        i0 = near(r)
        if owner[i0] != s:
            raise ValueError("start structures are too close to separate their windows")
        up = [i for i in range(i0, n) if owner[i] == s]
        up = up[:next((k for k in range(len(up)) if up[k] != i0 + k), len(up))]
        down = [i for i in range(i0 - 1, -1, -1) if owner[i] == s]
        down = down[:next((k for k in range(len(down)) if down[k] != i0 - 1 - k), len(down))]
        out.append({"start": s, "up": up, "down": down})
    missing = set(range(n)) - {i for c in out for i in c["up"] + c["down"]}
    if missing:
        raise ValueError(f"windows not reached by any chain: {sorted(missing)}")
    return out


def seeding_chains(ids, centers, rc_start, rc_start2=None):
    """chains() over windows given by global ids and centres in any order: neighbours are
    taken in RC order, and the chains list global ids."""
    order = sorted(range(len(ids)), key=lambda p: centers[p])
    gid = [ids[p] for p in order]
    return [{"start": ch["start"], "up": [gid[p] for p in ch["up"]], "down": [gid[p] for p in ch["down"]]}
            for ch in chains([centers[p] for p in order], rc_start, rc_start2)]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--phase", required=True, choices=("gas", "water"))
    p.add_argument("--rc-json", required=True, help="system/rc.json from stage A")
    p.add_argument("--start", required=True, help="start structure (.rst7), the reactant")
    p.add_argument("--start2", help="optional second start structure (.rst7), e.g. the TS")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--qmmask", default=":1")
    p.add_argument("--slko", default=default_slko(),
                   help=f"DFTB parameter directory (default $AMBERHOME/dat/slko/{bc.SLKO_SET}/)")
    p.add_argument("--windows", help="comma-separated window ids of rc.json to write (default: all of the phase,"
                   " base grid plus umbrella.extension ids listed for the phase);"
                   " indices keep their rc.json numbering, e.g. for a smoke test")
    p.add_argument("--seed-ps", type=float, default=2.0)
    p.add_argument("--eq-ps", type=float, default=20.0)
    p.add_argument("--prod-ps", type=float, default=100.0)
    p.add_argument("--save-ps", type=float, default=0.1, help="trajectory/RC output interval")
    p.add_argument("--dt", type=float, default=0.001, help="ps")
    p.add_argument("--ig-base", type=int, default=7100, help="random seed of window i = ig_base + i")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if not a.slko:
        sys.exit("--slko not given and AMBERHOME not set")
    if not a.slko.endswith("/"):
        a.slko += "/"
    rc = bc.load_rc(a.rc_json)
    k, temp = rc["k_amber"], rc["temperature_K"]
    all_centers = bc.phase_windows(rc, a.phase)  # {id: centre}: base grid + this phase's extension
    ids = sorted({int(x) for x in a.windows.split(",") if x.strip()}) if a.windows else sorted(all_centers)
    bad = [i for i in ids if i not in all_centers]
    if bad:
        sys.exit(f"--windows {bad} not in the {a.phase} grid of rc.json (ids {sorted(all_centers)})")
    centers = [all_centers[i] for i in ids]
    rc0 = bc.rc_value(bc.read_rst7(a.start), rc["atoms"])
    rc1 = bc.rc_value(bc.read_rst7(a.start2), rc["atoms"]) if a.start2 else None
    seeding = seeding_chains(ids, centers, rc0, rc1)

    steps = lambda ps: int(round(ps / a.dt))  # noqa: E731
    save = steps(a.save_ps)
    os.makedirs(a.out, exist_ok=True)
    windows = []
    for i, c in zip(ids, centers):
        wd = os.path.join(a.out, f"w{i:02d}")
        os.makedirs(wd, exist_ok=True)
        ig = a.ig_base + i
        files = {
            "rc.rst": restraint(rc["atoms"], c, k),
            "seed_first.in": md_input(f"B1 {a.phase} w{i:02d} seed (first)", a.phase, steps(a.seed_ps), 0,
                                      ig, save, a.dt, a.qmmask, a.slko, "seed_rc.dat", temp),
            "seed.in": md_input(f"B1 {a.phase} w{i:02d} seed", a.phase, steps(a.seed_ps), 1,
                                ig, save, a.dt, a.qmmask, a.slko, "seed_rc.dat", temp),
            "eq.in": md_input(f"B1 {a.phase} w{i:02d} equilibration", a.phase, steps(a.eq_ps), 1,
                              ig + 1000, save, a.dt, a.qmmask, a.slko, "eq_rc.dat", temp),
            "prod.in": md_input(f"B1 {a.phase} w{i:02d} production", a.phase, steps(a.prod_ps), 1,
                                ig + 2000, save, a.dt, a.qmmask, a.slko, "prod_rc.dat", temp),
        }
        for name, txt in files.items():
            with open(os.path.join(wd, name), "w") as fh:
                fh.write(txt)
        windows.append({"window_id": i, "phase": a.phase, "dir": f"w{i:02d}", "center": c})

    meta = {
        "stage": "B1", "phase": a.phase, "rc": "d(O3-C4) - d(C1-C6)", "rc_unit": "A",
        "atoms_1based": rc["atoms"], "k_amber": k, "k_harmonic": rc["k_harmonic"],
        "k_unit": "kcal/mol/A^2", "k_amber_convention": "E = k_amber * (RC - RC0)^2",
        "k_harmonic_convention": "E = 0.5 * k_harmonic * (RC - RC0)^2",
        "level": f"{bc.THEORY}/{bc.SLKO_SET} (sander)", "temperature_K": temp,
        "dt_ps": a.dt, "save_ps": a.save_ps, "seed_ps": a.seed_ps, "eq_ps": a.eq_ps,
        "prod_ps": a.prod_ps, "start_rc": [rc0] + ([rc1] if rc1 is not None else []),
        "n_windows_grid": len(all_centers),
        # full grid in RC order (ids of rc.json), so coverage pairs true grid neighbours only
        # (base grid plus this phase's umbrella.extension windows, #76)
        "grid": [{"window_id": i, "center": all_centers[i]}
                 for i in sorted(all_centers, key=lambda i: all_centers[i])],
        "chains": seeding, "windows": windows,
    }
    with open(os.path.join(a.out, "windows.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    with open(os.path.join(a.out, "chains.txt"), "w") as fh:  # read by run_windows.sh
        for ch in seeding:
            fh.write(f"{ch['start']} up {' '.join(map(str, ch['up']))} down {' '.join(map(str, ch['down']))}\n")
    print(f"{len(windows)} windows ({a.phase}) in {a.out}; start RC = {rc0:.3f}"
          + (f", {rc1:.3f}" if rc1 is not None else "") + f"; k_amber = {k}")
    for ch in seeding:
        print(f"  chain from start {ch['start']}: up {ch['up']}  down {ch['down']}")


if __name__ == "__main__":
    sys.exit(main())
