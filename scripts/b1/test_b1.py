#!/usr/bin/env python3
"""Checks for the stage B1 helpers (no sander needed). Run: python3 scripts/b1/test_b1.py"""

import json
import os
import sys
import tempfile

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import b1common as bc  # noqa: E402
import make_windows as mw  # noqa: E402
import select_frames as sf  # noqa: E402

ROOT = os.path.join(here, "..", "..")
ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok &= bool(cond)


# 1. stage A rc.json is read exactly, no defaults
rc = bc.load_rc(os.path.join(ROOT, "system", "rc.json"))
check("rc.json atoms O3=3 C4=4 C1=1 C6=6", rc["atoms"] == {"C1": 1, "O3": 3, "C4": 4, "C6": 6})
check("rc.json 46 centres -2.5..2.0", len(rc["centers"]) == 46 and rc["centers"][0] == -2.5 and rc["centers"][-1] == 2.0)
check("rc.json k_amber 50, k_harmonic 100", rc["k_amber"] == 50.0 and rc["k_harmonic"] == 100.0)
check("rc.json temperature 300 K", rc["temperature_K"] == 300.0)

with tempfile.TemporaryDirectory() as d:
    src = json.load(open(os.path.join(ROOT, "system", "rc.json")))
    for mutate, label in ((lambda r: r["umbrella"].pop("centers"), "missing centres"),
                          (lambda r: r["umbrella"]["force_constant"].pop("k_amber"), "missing k_amber"),
                          (lambda r: r["umbrella"]["force_constant"].__setitem__("k_harmonic", 50.0), "k_harmonic != 2 k_amber"),
                          (lambda r: r["amber_disang"].__setitem__("iat", [4, 3, 1, 6]), "wrong iat")):
        r = json.loads(json.dumps(src))
        mutate(r)
        p = os.path.join(d, "rc.json")
        json.dump(r, open(p, "w"))
        try:
            bc.load_rc(p)
            check(f"{label} -> error", False)
        except (KeyError, ValueError):
            check(f"{label} -> error", True)

# 2. RC from the stage A start structures matches rc.json
xyz = bc.read_rst7(os.path.join(ROOT, "system", "gas.rst7"))
check("gas.rst7 RC = -2.110 (rc.json reactant -2.1105)", abs(bc.rc_value(xyz, rc["atoms"]) + 2.1105) < 2e-3)

# 3. restraint text: generalised distance, E = k (RC - RC0)^2
txt = mw.restraint(rc["atoms"], -0.4, 50.0)
check("restraint iat/rstwt/r2/rk2", "iat=3,4,1,6" in txt and "rstwt=1.0,-1.0" in txt
      and "r2=-0.4000" in txt and "rk2=50.0" in txt)

# 4. seeding chains cover every window once, neighbour to neighbour
ch = mw.chains(rc["centers"], -2.11)
seen = [i for c in ch for i in c["up"] + c["down"]]
check("one chain covers all 46 windows once", sorted(seen) == list(range(46)))
check("chain starts at the window nearest the reactant", ch[0]["up"][0] == 4)
ch2 = mw.chains(rc["centers"], -2.11, -0.43)
seen2 = sorted(i for c in ch2 for i in c["up"] + c["down"])
check("two chains (reactant + TS) cover all windows once", seen2 == list(range(46)))

# 5. autocorrelation time of an AR(1) series with known tau
rng = np.random.default_rng(1)
phi, n = 0.9, 200000
x = np.zeros(n)
for i in range(1, n):
    x[i] = phi * x[i - 1] + rng.normal()
tau_exact = 0.5 * (1 + phi) / (1 - phi)  # integrated autocorrelation time, in steps
tau = sf.autocorr_time(x, 1.0)
check(f"AR(1) tau {tau:.2f} vs exact {tau_exact:.2f} (10%)", abs(tau - tau_exact) / tau_exact < 0.1)

# 6. imaging of whole MM molecules around the solute (truncated octahedron, triclinic cell)
L = sf.lattice([31.0, 31.0, 31.0], [109.4712206, 109.4712206, 109.4712206])
solute = np.array(bc.read_rst7(os.path.join(ROOT, "system", "gas.rst7")), float)
solute = solute - solute.mean(axis=0)
n_mol = 400
oxy = rng.uniform(-40, 40, size=(n_mol, 3))
hh = rng.normal(scale=0.6, size=(n_mol, 2, 3))
mm = np.concatenate([oxy[:, None, :], oxy[:, None, :] + hh], axis=1).reshape(-1, 3)
mol_start = np.arange(0, 3 * n_mol, 3)
img, dmol = sf.image_near_solute(mm, mol_start, solute, L)
shift = (img - mm).reshape(n_mol, 3, 3)
check("each molecule moved rigidly", np.allclose(shift, shift[:, :1, :], atol=1e-9))
frac = shift[:, 0] @ np.linalg.inv(L)
check("imaging shifts are lattice vectors", np.allclose(frac, np.round(frac), atol=1e-8))
cells = np.array([[i, j, k] for i in range(-3, 4) for j in range(-3, 4) for k in range(-3, 4)]) @ L
mols = mm.reshape(n_mol, 3, 3)
brute = np.array([min(np.linalg.norm(m[:, None, :] + c - solute[None], axis=-1).min() for c in cells)
                  for m in mols])
check("per-molecule distance = brute-force min over images of min site-solute distance",
      np.allclose(dmol, brute, atol=1e-8))
got = np.linalg.norm(img.reshape(n_mol, 3, 1, 3) - solute[None, None], axis=-1).min(axis=(1, 2))
check("returned positions realise that distance", np.allclose(got, brute, atol=1e-8))

# 6b. review case: O beyond the cut-off, one H inside it -> the whole water is kept
far = solute[np.argmax(solute[:, 0])]
o = far + np.array([12.4, 0.0, 0.0])
h1 = far + np.array([11.5, 0.0, 0.0])  # 0.9 A from O, toward the solute
h2 = o + np.array([0.3, 0.9, 0.0])
wat = np.array([o, h1, h2]) + 2 * L[0] - L[2]   # start from a distant periodic image
img1, d1 = sf.image_near_solute(wat, np.array([0]), solute, L)
keep = np.repeat(d1 <= 12.0, 3)
check(f"water with H at 11.5 A / O at 12.4 A: kept whole (d={d1[0]:.2f})", keep.all() and abs(d1[0] - 11.5) < 1e-6)
check("kept water placed next to the solute, not at the far image", np.allclose(img1, [o, h1, h2], atol=1e-8))

# 7. window completion status
from scipy.io import netcdf_file  # noqa: E402


def fake_window(d, nframes=20, nrc=20, done=True, finished=True, natom=None, xyz0=None, rcs=None):
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "prod.in"), "w").write(
        " &cntrl\n  nstlim=2000,\n  ntwx=100,\n /\n &wt type='DUMPFREQ', istep1=100 /\n")
    open(os.path.join(d, "prod.out"), "w").write("...\n" + ("   Final Performance Info:\n" if finished else ""))
    rcs = [-2.1] * nrc if rcs is None else rcs
    open(os.path.join(d, "prod_rc.dat"), "w").write("".join(f"{100 * k:8d} {rcs[k]:9.3f}\n" for k in range(nrc)))
    if done:
        open(os.path.join(d, "prod.done"), "w").close()
    natom = natom or len(xyz0)
    with netcdf_file(os.path.join(d, "prod.nc"), "w") as nc:
        nc.createDimension("frame", None)
        nc.createDimension("atom", natom)
        nc.createDimension("spatial", 3)
        t = nc.createVariable("time", "f", ("frame",))
        c = nc.createVariable("coordinates", "f", ("frame", "atom", "spatial"))
        r = np.random.default_rng(len(d))
        for k in range(nframes):
            t[k] = 0.1 * (k + 1)
            c[k] = xyz0 + r.normal(scale=0.05, size=xyz0.shape)


gas0 = np.array(bc.read_rst7(os.path.join(ROOT, "system", "gas.rst7")), float)
with tempfile.TemporaryDirectory() as d:
    cases = {"ok": {}, "nodone": {"done": False}, "crashed": {"finished": False},
             "short_nc": {"nframes": 12}, "short_rc": {"nrc": 11}}
    for name, kw in cases.items():
        fake_window(os.path.join(d, name), xyz0=gas0, **kw)
    st = {n: bc.window_status(os.path.join(d, n)) for n in cases}
    check("finished window -> complete", st["ok"] == "complete")
    check("no prod.done -> incomplete", st["nodone"].startswith("incomplete"))
    check("no normal termination -> incomplete", st["crashed"].startswith("incomplete"))
    check("truncated prod.nc -> incomplete", "prod.nc has 12" in st["short_nc"])
    check("truncated prod_rc.dat -> incomplete", "prod_rc.dat has 11" in st["short_rc"])

    # 8. select_frames refuses partial input and never leaves partial output
    wd, outd = os.path.join(d, "win"), os.path.join(d, "out")
    fake_window(os.path.join(wd, "w04"), xyz0=gas0)
    fake_window(os.path.join(wd, "w05"), xyz0=gas0, nframes=7)
    json.dump({"phase": "gas", "atoms_1based": rc["atoms"], "k_amber": 50.0, "k_harmonic": 100.0,
               "level": "test", "save_ps": 0.1,
               "windows": [{"window_id": 4, "dir": "w04", "center": -2.1},
                           {"window_id": 5, "dir": "w05", "center": -2.0}]},
              open(os.path.join(wd, "windows.json"), "w"))
    args = [wd, "--prmtop", os.path.join(ROOT, "system", "gas.prmtop"), "--outdir", outd, "--n-select", "3"]
    try:
        sf.main(args)
        check("incomplete window -> select_frames exits", False)
    except SystemExit as e:
        check("incomplete window -> select_frames exits", e.code not in (0, None))
    check("... and writes no output", not os.path.exists(outd) or not os.listdir(outd))
    sf.main(args + ["--allow-partial"])
    frames = open(os.path.join(outd, "gas.extxyz")).read()
    sel = json.load(open(os.path.join(outd, "gas_select.json")))
    check("--allow-partial: only the complete window is used, skip recorded",
          "b1-gas-w04-" in frames and "b1-gas-w05-" not in frames and "w05" in sel["skipped_incomplete"])
    check("no temporary files left", sorted(os.listdir(outd)) == ["gas.extxyz", "gas_select.json"])


# 9. window ids need not follow the RC (e.g. extension windows appended with new ids)
ids9 = [0, 1, 2, 3, 4, 5]
cen9 = [-2.5, -2.4, -2.3, -2.2, -2.6, -2.7]
ch9 = mw.seeding_chains(ids9, cen9, -2.45)
check("seeding chains follow RC order across appended ids",
      ch9 == [{"start": 0, "up": [0, 1, 2, 3], "down": [4, 5]}])
import check_coverage as cc  # noqa: E402
with tempfile.TemporaryDirectory() as d:
    rng9 = np.random.default_rng(9)
    for i, c in zip(ids9, cen9):
        fake_window(os.path.join(d, f"w{i:02d}"), xyz0=gas0, rcs=list(c + 0.05 * rng9.normal(size=20)))
    grid9 = [{"window_id": i, "center": c} for i, c in zip(ids9, cen9)]
    json.dump({"phase": "gas", "grid": grid9,
               "windows": [{"window_id": i, "dir": f"w{i:02d}", "center": c} for i, c in zip(ids9, cen9)]},
              open(os.path.join(d, "windows.json"), "w"))
    cc.main([d, "--out", os.path.join(d, "cov")])
    cov = json.load(open(os.path.join(d, "cov.json")))
    nxt = {r["window_id"]: r.get("next_window_id") for r in cov["windows"]}
    check("coverage pairs neighbours by RC: 5->4->0->1->2->3, none after 3",
          nxt == {5: 4, 4: 0, 0: 1, 1: 2, 2: 3, 3: None})
    check("no fictitious low-overlap flag between the last base and first appended id",
          not any("3 and 4" in f for f in cov["flags"]))

    # subset run (e.g. --windows 0,2 or an extension id left out): never pair across a gap
    json.dump({"phase": "gas", "grid": grid9,
               "windows": [{"window_id": i, "dir": f"w{i:02d}", "center": c}
                           for i, c in zip(ids9, cen9) if i in (0, 2, 5)]},
              open(os.path.join(d, "windows.json"), "w"))
    cc.main([d, "--out", os.path.join(d, "cov2")])
    nxt2 = {r["window_id"]: r.get("next_window_id") for r in json.load(open(os.path.join(d, "cov2.json")))["windows"]}
    check("subset 0,2,5 of the grid: no pair across omitted windows 1 and 4", nxt2 == {0: None, 2: None, 5: None})

# 10. make_windows records the full grid in RC order for check_coverage
with tempfile.TemporaryDirectory() as d:
    mw.main(["--phase", "gas", "--rc-json", os.path.join(ROOT, "system", "rc.json"), "--windows", "4,5",
             "--start", os.path.join(ROOT, "system", "gas.rst7"), "--out", d, "--slko", "/x/"])
    g = json.load(open(os.path.join(d, "windows.json")))["grid"]
    gas_grid = sorted(bc.phase_windows(rc, "gas").items(), key=lambda t: t[1])
    check("windows.json grid = base + gas extension (66 windows) in RC order",
          [(w["window_id"], w["center"]) for w in g] == gas_grid and len(g) == 66)

# 10b. umbrella.extension (#76): stable ids 46.., per-phase lists, validation
ext = rc["extension"]
check("extension ids 46..68, centres -2.6..-4.8, k as base",
      ext["window_ids"] == list(range(46, 69)) and ext["centers"][0] == -2.6 and ext["centers"][-1] == -4.8)
check("gas = base + 46..65 (to -4.5), water = base + 46..68 (to -4.8)",
      sorted(bc.phase_windows(rc, "gas")) == list(range(66)) and min(bc.phase_windows(rc, "gas").values()) == -4.5
      and sorted(bc.phase_windows(rc, "water")) == list(range(69)) and min(bc.phase_windows(rc, "water").values()) == -4.8)
check("phase None = base grid only", bc.phase_windows(rc) == dict(enumerate(rc["centers"])))
check("base centres unchanged by the extension", rc["centers"] == [round(-2.5 + 0.1 * i, 1) for i in range(46)])
order = [i for i, _ in sorted(bc.phase_windows(rc, "gas").items(), key=lambda t: t[1])]
check("RC neighbour of w00 is w46, not w45 (join regression)",
      order[order.index(0) - 1] == 46 and order.index(45) == len(order) - 1)


def _ext_mut(f):
    def m(r):
        f(r["umbrella"]["extension"])
    return m


with tempfile.TemporaryDirectory() as d:
    src = json.load(open(os.path.join(ROOT, "system", "rc.json")))
    for mutate, label in (
            (_ext_mut(lambda e: e["window_ids"].__setitem__(0, 45)), "extension id repeats a base id"),
            (_ext_mut(lambda e: e["window_ids"].__setitem__(1, 46)), "duplicate extension id"),
            (_ext_mut(lambda e: e["window_ids"].__setitem__(-1, 70)), "non-contiguous extension ids"),
            (_ext_mut(lambda e: e["centers"].pop()), "ids/centres length mismatch"),
            (_ext_mut(lambda e: e["phases"]["gas"].append(99)), "phase id outside window_ids"),
            (_ext_mut(lambda e: e.__setitem__("k_amber", 40.0)), "extension k differs from base"),
            (_ext_mut(lambda e: e.pop("phases")), "missing phases"),
            (_ext_mut(lambda e: e["centers"].__setitem__(0, -2.5)), "extension centre repeats a base centre")):
        r = json.loads(json.dumps(src))
        mutate(r)
        p = os.path.join(d, "rc.json")
        json.dump(r, open(p, "w"))
        try:
            bc.load_rc(p)
            check(f"{label} -> error", False)
        except (KeyError, ValueError):
            check(f"{label} -> error", True)
    r = json.loads(json.dumps(src))
    r["umbrella"].pop("extension")
    json.dump(r, open(os.path.join(d, "rc.json"), "w"))
    r0 = bc.load_rc(os.path.join(d, "rc.json"))
    check("rc.json without extension still reads (extension None, gas = base)",
          r0["extension"] is None and bc.phase_windows(r0, "gas") == dict(enumerate(r0["centers"])))

# 10c. make_windows: extension ids for the phase, phase stored with each id, wrong phase refused
with tempfile.TemporaryDirectory() as d:
    mw.main(["--phase", "gas", "--rc-json", os.path.join(ROOT, "system", "rc.json"), "--windows", "46,65",
             "--start", os.path.join(ROOT, "system", "gas.rst7"), "--out", d, "--slko", "/x/"])
    meta = json.load(open(os.path.join(d, "windows.json")))
    check("gas extension windows w46 (-2.6), w65 (-4.5), phase stored per window",
          [(w["window_id"], w["center"], w["phase"]) for w in meta["windows"]] == [(46, -2.6, "gas"), (65, -4.5, "gas")])
    check("w46 restraint r2 = -2.6", "r2=-2.6000" in open(os.path.join(d, "w46", "rc.rst")).read())
    check("extension chain starts at w46 (nearest the reactant start) and seeds down to w65",
          len(meta["chains"]) == 1 and meta["chains"][0]["up"] == [46] and meta["chains"][0]["down"] == [65])
    try:
        mw.main(["--phase", "gas", "--rc-json", os.path.join(ROOT, "system", "rc.json"), "--windows", "66",
                 "--start", os.path.join(ROOT, "system", "gas.rst7"), "--out", d, "--slko", "/x/"])
        check("gas --windows 66 (water-only id) refused", False)
    except SystemExit as e:
        check("gas --windows 66 (water-only id) refused", "not in the gas grid" in str(e))

# 11. start structures may be NetCDF restarts (sander ntxo=2, e.g. a B1 prod.rst7)
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "start.rst7")
    with netcdf_file(p, "w") as nc:
        nc.Conventions = b"AMBERRESTART"
        nc.createDimension("atom", len(gas0))
        nc.createDimension("spatial", 3)
        nc.createVariable("coordinates", "d", ("atom", "spatial"))[:] = gas0
    back = np.array(bc.read_rst7(p), float)
    check("NetCDF restart read = ASCII coordinates", np.array_equal(back, gas0))
    check("NetCDF restart RC", abs(bc.rc_value(bc.read_rst7(p), rc["atoms"]) + 2.1105) < 2e-3)

# 12. stretched-bond wall windows (#70 row 6): s restraint and start-structure writer
import stretch_windows as sw  # noqa: E402
txt = sw.sum_restraint(rc["atoms"], 6.4, 50.0)
check("s restraint: iat 3,4,1,6, rstwt 1,1, r2=r3=s0, rk 50",
      "iat=3,4,1,6" in txt and "rstwt=1.0,1.0" in txt and "r2=6.4000, r3=6.4000" in txt and "rk2=50.0" in txt)
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "s.rst7")
    sw.write_rst7(p, gas0)
    check("stretch start rst7 round-trips to 1e-7 A", np.abs(np.array(bc.read_rst7(p)) - gas0).max() < 1e-7)

# 13. H-topology guard (#81): H migration such as H9 C2->C6 is caught
sym = ["C", "C", "O", "C", "C", "C"] + ["H"] * 8
ref_top = bc.h_topology(sym, gas0.tolist())
check("reactant H topology: H9 on C2", ref_top[9] == 2 and set(ref_top) == set(range(7, 15)))
check("unchanged structure: no H moves", bc.h_moves(sym, gas0.tolist(), ref_top) == [])
mig = gas0.copy()
mig[8] = gas0[5] + (gas0[8] - gas0[1])  # put H9 on C6 with its C2-H9 bond vector
check("H9 moved onto C6 -> 'H9:C2->C6'", bc.h_moves(sym, mig.tolist(), ref_top) == ["H9:C2->C6"])

# 14. diverse subset (select_diverse.py): descriptor, FPS, per-window minimum, H guard
import select_diverse as sd  # noqa: E402
rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
check("descriptor invariant to rotation + translation",
      np.allclose(sd.descriptor(gas0), sd.descriptor(gas0 @ rot.T + 3.0)))
line = np.array([[0.0], [1.0], [2.0], [10.0], [9.0]])
check("FPS on a line picks the two ends first", sd.fps(line, 2, 0) == [0, 3])
zz = np.array([[0.0], [0.1], [0.2], [5.0], [5.1], [9.0]])
pk = sd.select(zz, np.array([1, 1, 1, 2, 2, 2]), 4, 1)
check("select: >= per_window from each window, then global FPS",
      len(pk) == 4 and {int(zz[i, 0] < 4) for i, _ in pk[:2]} == {0, 1} and pk[-1][1] == "global FPS")
with tempfile.TemporaryDirectory() as d:
    sym = ["C", "C", "O", "C", "C", "C"] + ["H"] * 8
    rng = np.random.default_rng(3)
    frs = []
    for k in range(12):
        x = gas0 + rng.normal(0, 0.05, gas0.shape)
        if k == 5:
            x[8] = gas0[5] + (gas0[8] - gas0[1])  # H9 onto C6
        frs.append({"symbols": sym, "pos": x.tolist(), "arrays": {},
                    "info": {"frame_id": f"t-w{46 + k // 6}-{k:05d}", "source_id": f"t-w{46 + k // 6}",
                             "window_id": 46 + k // 6, "rc": -2.6 - 0.1 * (k // 6), "phase": "gas", "selected": 1}})
    sys.path.insert(0, os.path.join(here, ".."))
    import b2_io  # noqa: E402
    b2_io.write_extxyz(os.path.join(d, "f.extxyz"), frs)
    sd.main(["--frames", os.path.join(d, "f.extxyz"), "--n", "4", "--per-window", "2", "--n-random", "3",
             "--out", os.path.join(d, "o.json")])
    o = json.load(open(os.path.join(d, "o.json")))
    ids = [f["frame_id"] for f in o["frames"]]
    check("diverse subset: H-hop frame excluded, 2 per window, unique ids",
          o["n_excluded_h_topology"] == 1 and "t-w46-00005" not in ids and o["per_window"] == {"46": 2, "47": 2})
    check("diverse subset: ids unique and n = 4", len(set(ids)) == 4 == o["n"])

# 15. water point-charge selection: atomwise (stage D sander/sire field, #99) vs whole molecule
sol1 = np.zeros((1, 3))
wat = np.array([[11.5, 0, 0], [12.4, 0, 0], [11.0, 0.9, 0]])        # O inside 12 A, one H outside
far = np.array([[20.0, 0, 0], [20.9, 0, 0], [19.5, 0.9, 0]])
mm_pos = np.vstack([wat, far])
dm = np.array([np.linalg.norm(wat, axis=1).min(), np.linalg.norm(far, axis=1).min()])
ms = np.array([0, 3])
check("pc atomwise keeps the sites within the cut-off only (splits the boundary water)",
      sf.pc_keep(mm_pos, dm, ms, sol1, 12.0, "atomwise").tolist() == [True, False, True, False, False, False])
check("pc molecule keeps the whole boundary water",
      sf.pc_keep(mm_pos, dm, ms, sol1, 12.0, "molecule").tolist() == [True, True, True, False, False, False])
seed21 = os.path.join(ROOT, "data", "b1", "water_seeds", "w21.rst7")
if os.path.exists(seed21):
    from scipy.io import netcdf_file as _nc
    with _nc(seed21, "r", mmap=False) as nc:
        x21 = nc.variables["coordinates"][:].astype(float)
        L21 = sf.lattice(nc.variables["cell_lengths"][:].copy(), nc.variables["cell_angles"][:].copy())
    top = bc.read_prmtop(os.path.join(ROOT, "system", "water.prmtop"))
    res = np.array(bc.residue_of_atoms(top))
    sol, mmi = np.flatnonzero(res == 0), np.flatnonzero(res != 0)
    ms21 = np.flatnonzero(np.r_[True, np.diff(res[mmi]) != 0])
    p21, d21 = sf.image_near_solute(x21[mmi], ms21, x21[sol], L21)
    check("w21 water seed: atomwise 12 A = 1,088 sites, as sander and sire.qm.emle (#99)",
          int(sf.pc_keep(p21, d21, ms21, x21[sol], 12.0, "atomwise").sum()) == 1088)
    check("w21 water seed: whole-molecule 12 A is neutral",
          abs(float((np.array(top["CHARGE"]) / bc.AMBER_CHARGE_UNIT)[mmi][
              sf.pc_keep(p21, d21, ms21, x21[sol], 12.0, "molecule")].sum())) < 1e-6)

print("ALL PASSED" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
