#!/usr/bin/env python3
"""Tests for the stage B2 labelling scripts (proposal #9). No ORCA needed.

Run: python3 scripts/test_b2.py

ORCA is replaced by mock .out/.engrad files in ORCA's documented layout. The first real
check of the parser and inputs is the stage X cross-check with a local ORCA 6.1.0.
"""

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b2_io  # noqa: E402
import b2_make_inputs as mk  # noqa: E402
import b2_parse as ps  # noqa: E402
from make_stage_e_input import snapshot_digest  # noqa: E402

# Independent literals (not taken from b2_io) for the unit checks.
EH_TO_EV = 27.2113862
GRAD_TO_FORCE = 51.4220675          # (eV/A) per (Eh/bohr)

SYMBOLS = ["C", "O", "H", "H"]
POS = np.array([[0.0, 0.0, 0.0], [1.2, 0.1, 0.0], [-0.6, 0.9, 0.2], [-0.5, -0.9, -0.3]])
KW = "r2SCAN-3c EnGrad"
OK = True


def check(name, cond, detail=""):
    global OK
    OK &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}")


def close(a, b, rtol=1e-8, atol=0.0):
    return bool(np.allclose(a, b, rtol=rtol, atol=atol))


def write_engrad(path, energy, grad, shift=0.0):
    bohr = (POS + shift) / b2_io.BOHR_TO_ANG
    lines = ["#", "# Number of atoms", "#", f" {len(SYMBOLS)}", "#",
             "# The current total energy in Eh", "#", f"   {energy:.12f}", "#",
             "# The current gradient in Eh/bohr", "#"]
    lines += [f"   {g:.12f}" for g in np.ravel(grad)]
    lines += ["#", "# The atomic numbers and current coordinates in Bohr", "#"]
    lines += [f"{b2_io.Z_OF[s]:4d} " + " ".join(f"{x:.12f}" for x in row) for s, row in zip(SYMBOLS, bohr)]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def finish(work, jobdir, job, energy, grad, scf_ok=True, shift=0.0, version="6.1.0",
           method="r2SCAN-3c EnGrad", header=True):
    d = os.path.join(work, jobdir)
    text = (f" Program Version {version}  -  RELEASE  -\n" if header else "")
    text += f"|  1> ! {method}\n"
    text += "" if scf_ok else "!!! SCF NOT CONVERGED AFTER 125 CYCLES !!!\n"
    with open(os.path.join(d, job + ".out"), "w") as fh:
        fh.write(text + "****ORCA TERMINATED NORMALLY****\n")
    write_engrad(os.path.join(d, job + ".engrad"), energy, grad, shift)


def frame(fid, phase, window, selected=1):
    return {"symbols": SYMBOLS, "pos": POS.copy(), "arrays": {},
            "info": {"frame_id": fid, "source_id": f"traj_{window}", "window_id": window,
                     "rc": -2.0 + 0.1 * window, "phase": phase, "selected": selected}}


def all_text(root):
    for dp, _, fns in os.walk(root):
        for fn in fns:
            if fn.endswith((".inp", ".pc", ".json", ".txt", ".extxyz")):
                with open(os.path.join(dp, fn)) as fh:
                    yield os.path.join(dp, fn), fh.read()


def raises(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def check_snapshot_precision(tmp):
    xyz = tmp / "frames.extxyz"
    legacy_pos = np.array([[-0.0, 1.2, -0.375]])
    legacy = {"symbols": ["H"], "pos": legacy_pos, "info": {"phase": "gas"},
              "arrays": {"value": np.array([[0.125]])}}
    b2_io.write_extxyz(xyz, [legacy])
    row = "H -0.0000000000 1.2000000000 -0.3750000000"
    old_xyz = f"1\nProperties=species:S:1:pos:R:3:value:R:1 phase=gas\n{row} 0.1250000000\n"
    old_pc = "1\n-0.1250000000 -0.0000000000 1.2000000000 -0.3750000000\n"
    check("legacy EXTXYZ bytes unchanged", xyz.read_bytes() == old_xyz.replace("\n", os.linesep).encode())
    check("legacy ORCA geometry and charge text unchanged",
          mk.orca_input(KW, ["H"], legacy_pos) == f"! {KW}\n* xyz 0 1\n{row}\n*\n"
          and mk.pc_file_text([-0.125], legacy_pos) == old_pc)
    old_q, old_sites = ps.read_pc_file(old_pc)
    check("legacy EXTXYZ and charge rows remain readable",
          np.array_equal(b2_io.read_extxyz(xyz)[0]["pos"], legacy_pos)
          and np.array_equal(old_q, [-0.125]) and np.array_equal(old_sites, legacy_pos))

    # First site is from a real sander NVT capture. The solute shift and second
    # charge exercise the same 8-decimal rounding boundary in the other fields.
    fr = frame("precision", "water", 3)
    shift = 5.0001e-9
    fr["pos"] += shift
    fr["arrays"]["value"] = fr["pos"][:, :1].copy()
    q = np.array([-0.8951700004939002, -0.8951700050001])
    sites = np.array([[0.9955216850349884, -7.7242899218262764, 5.5335155246011318],
                      [1.0, 2.0, 3.0]])
    check("ten decimal places cross the digest boundary for solute, charge, and site",
          all(np.round(v, 8) != np.round(float(f"{v:.10f}"), 8) for v in (shift, q[1], sites[0, 0])))
    numbers = [b2_io.Z_OF[s] for s in SYMBOLS]
    expected = snapshot_digest(numbers, fr["pos"], q, sites)
    b2_io.write_extxyz(xyz, [fr])
    source = b2_io.read_extxyz(xyz)
    check("EXTXYZ coordinates and extra real array retain full precision",
          np.array_equal(source[0]["pos"], fr["pos"])
          and np.array_equal(source[0]["arrays"]["value"], fr["arrays"]["value"]))
    work = tmp / "work"
    entry = mk.build(source, {"precision": (q, sites)}, work, KW)["frames"][0]
    job = work / entry["jobdir"]
    disk_q, disk_sites = ps.read_pc_file((job / "emb.pc").read_text())
    check("ORCA emb.pc retains site charges and coordinates exactly",
          np.array_equal(disk_q, q) and np.array_equal(disk_sites, sites))
    for name in ("vac", "emb"):
        lines = (job / (name + ".inp")).read_text().split("* xyz 0 1\n")[1].splitlines()[:-1]
        qm = np.array([line.split()[1:] for line in lines], float)
        check(f"{name}.inp retains the exact solute coordinates", np.array_equal(qm, fr["pos"]))
        finish(work, entry["jobdir"], name, -231.0, np.zeros_like(POS), shift=shift)
    n, fail = ps.process(work, xyz, "water", "labels", tmp)
    check("B2 parses the precision fixture", n == 1 and not fail, str(fail))
    if n == 1:
        labelled = b2_io.read_extxyz(tmp / "labels.extxyz")[0]
        out_q, out_sites = b2_io.load_pc(tmp / "labels_pc.npz")["precision"]
        check("snapshot digest survives ORCA inputs and B2 label export",
              snapshot_digest(numbers, labelled["pos"], out_q, out_sites) == expected)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        check_snapshot_precision(Path(tmp))

    # ---- keywords and IDs
    check("keywords from an optimisation line",
          mk.engrad_keywords(["! r2SCAN-3c TightOpt Freq TightSCF"]) == "r2SCAN-3c TightSCF EnGrad")
    check("keywords: OptTS dropped, EnGrad not duplicated",
          mk.engrad_keywords(["! r2SCAN-3c OptTS", "! EnGrad"]) == "r2SCAN-3c EnGrad")
    check("other methods rejected", raises(lambda: mk.validate_keywords("B3LYP def2-SVP EnGrad")))
    check("DoEQ rejected", raises(lambda: mk.validate_keywords("r2SCAN-3c DoEQ EnGrad")))
    check("r2SCAN-3c with extras accepted", mk.validate_keywords("r2SCAN-3c TightSCF EnGrad"))
    check("unsafe frame IDs rejected", all(raises(lambda s=s: b2_io.check_id(s))
                                           for s in ("../x", "a b", "", "x/y", ".", "..")))

    # ---- IDs that extxyz readers would turn into numbers or booleans
    bad = ("007", "7", "1e5", "T", "nan", "inf", "0.5")
    check("number-like frame IDs rejected", all(raises(lambda s=s: b2_io.check_id(s)) for s in bad))
    check("IDs with a letter accepted", all(b2_io.check_id(s) == s for s in ("w007", "g1", "a-1", "x.5")))
    check("number-like source IDs rejected", all(raises(lambda s=s: b2_io.check_label(s)) for s in bad + ("", " ")))
    check("a number read from a file is rejected with a clear reason",
          raises(lambda: b2_io.check_id(7)) and raises(lambda: b2_io.check_label(7)))
    with tempfile.TemporaryDirectory() as tmp0:
        hand = os.path.join(tmp0, "hand.extxyz")      # bare 007, as an extxyz reader would see it
        with open(hand, "w") as fh:
            fh.write("1\nProperties=species:S:1:pos:R:3 frame_id=007 source_id=a1 window_id=0 rc=-2.0 phase=gas\n"
                     "C 0.0 0.0 0.0\n")
        fr0 = b2_io.read_extxyz(hand)
        check("reader gives the integer 7 for a bare 007", fr0[0]["info"]["frame_id"] == 7)
        check("make_inputs refuses it", raises(lambda: mk.build(fr0, {}, os.path.join(tmp0, "w"), KW)))
        fr1 = [frame("g1", "gas", 0)]
        fr1[0]["info"]["source_id"] = "5"             # written bare, read back as the integer 5
        b2_io.write_extxyz(hand, fr1)
        check("number-like source_id refused", raises(lambda: mk.build(b2_io.read_extxyz(hand), {},
                                                                       os.path.join(tmp0, "w"), KW)))

    # ---- fixtures
    rng = np.random.default_rng(0)
    frames = [frame("g1", "gas", 0), frame("g2", "gas", 5), frame("g3", "gas", 9, selected=0),
              frame("g4", "gas", 10),
              frame("w1", "water", 3), frame("w2", "water", 4), frame("w3", "water", 6),
              frame("w4", "water", 7), frame("w5", "water", 8)]
    pcs = {f["info"]["frame_id"]: (rng.normal(size=n), rng.normal(size=(n, 3)) * 5)
           for f, n in zip(frames[4:], (3, 2, 2, 2, 2))}

    with tempfile.TemporaryDirectory() as tmp:
        fx = os.path.join(tmp, "frames.extxyz")
        pcf = os.path.join(tmp, "frames_pc.npz")
        work, data = os.path.join(tmp, "work"), os.path.join(tmp, "data")
        b2_io.write_extxyz(fx, frames)
        ids = list(pcs)
        b2_io.save_pc(pcf, ids, [pcs[i][0] for i in ids], [pcs[i][1] for i in ids])

        back = b2_io.read_extxyz(fx)
        check("extxyz round trip", len(back) == 9 and back[4]["info"]["frame_id"] == "w1"
              and close(back[0]["pos"], POS, atol=1e-9) and back[2]["info"]["selected"] == 0)

        # ---- inputs
        m = mk.build(b2_io.read_extxyz(fx), b2_io.load_pc(pcf), work, KW, nprocs=4)
        J = {e["frame_id"]: e["jobdir"] for e in m["frames"] if "jobdir" in e}
        vac = open(os.path.join(work, J["g1"], "vac.inp")).read()
        emb = open(os.path.join(work, J["w1"], "emb.inp")).read()
        pc = open(os.path.join(work, J["w1"], "emb.pc")).read().split("\n")
        check("vacuum input", vac.startswith("! r2SCAN-3c EnGrad\n%pal nprocs 4 end\n* xyz 0 1\nC ")
              and vac.rstrip().endswith("*") and "pointcharges" not in vac)
        check("embedded input names a relative point-charge file", '%pointcharges "emb.pc"' in emb)
        check("point-charge file: count, then q x y z", pc[0] == "3" and len(pc[1].split()) == 4
              and close(float(pc[1].split()[0]), pcs["w1"][0][0], atol=1e-9))
        check("job folder is versioned by the inputs", J["g1"].startswith("g1/") and len(J["g1"].split("/")[1]) == 12)
        check("unselected frame gets no input, is recorded",
              not os.path.exists(os.path.join(work, "g3"))
              and [e for e in m["frames"] if e["frame_id"] == "g3"][0]["status"] == "not_selected")
        jobs = open(os.path.join(work, "jobs.txt")).read().split()
        want = [f"{J[f]}/vac.inp" for f in ("g1", "g2", "g4")]
        want += [f"{J[f'w{k}']}/{n}.inp" for k in range(1, 6) for n in ("vac", "emb")]
        check("jobs list", sorted(jobs) == sorted(want))

        # ---- mock ORCA results
        base = np.array([[0.010, -0.020, 0.0], [0.0, 0.0, 0.003], [0.001, 0.0, 0.0], [0.0, 0.002, 0.0]])
        finish(work, J["g1"], "vac", -231.0, base)
        finish(work, J["g2"], "vac", -230.9, 2 * base, version="6.1.1")           # other ORCA version
        finish(work, J["g4"], "vac", -231.0, base, method="B3LYP def2-SVP EnGrad")  # wrong method
        finish(work, J["w1"], "vac", -231.0, base)
        finish(work, J["w1"], "emb", -231.0123, 1.5 * base)
        finish(work, J["w2"], "vac", -231.0, base)                                  # emb.out missing
        finish(work, J["w3"], "vac", -231.0, base, scf_ok=False)                    # SCF not converged
        finish(work, J["w3"], "emb", -231.0, base)
        finish(work, J["w4"], "vac", -231.0, base)
        finish(work, J["w4"], "emb", -231.0, base, shift=0.01)                      # wrong coordinates
        finish(work, J["w5"], "vac", -231.0, base)
        finish(work, J["w5"], "emb", -231.0, base)
        with open(os.path.join(work, J["w5"], "emb.inp"), "a") as fh:                # input edited later
            fh.write("\n")

        # ---- parse gas
        n, fail = ps.process(work, fx, "gas", "gas", data)
        g = b2_io.read_extxyz(os.path.join(data, "gas.extxyz"))
        check("gas: only the valid frame written", n == 1 and [f["info"]["frame_id"] for f in g] == ["g1"])
        check("other ORCA version rejected by default", "version 6.1.1" in fail.get("g2", ""), str(fail.get("g2")))
        check("wrong method rejected", "r2SCAN-3c" in fail.get("g4", ""), str(fail.get("g4")))
        n, fail = ps.process(work, fx, "gas", "gas", data, allowed_versions=("6.1.0", "6.1.1"))
        g = b2_io.read_extxyz(os.path.join(data, "gas.extxyz"))
        check("version allowed on request, level stamped from the output",
              n == 2 and set(fail) == {"g4"} and g[0]["info"]["level"] == "r2SCAN-3c / ORCA 6.1.0"
              and g[1]["info"]["level"] == "r2SCAN-3c / ORCA 6.1.1")
        check("energy Eh -> eV", close(g[0]["info"]["energy_vac"], -231.0 * EH_TO_EV, rtol=1e-8))
        fv = g[0]["arrays"]["forces_vac"]
        check("force = -gradient (sign) and Eh/bohr -> eV/A",
              fv[0, 0] < 0 < fv[0, 1] and close(fv, -base * GRAD_TO_FORCE, rtol=1e-8, atol=1e-9),
              f"(atom 0 x: {fv[0, 0]:.6f}, expected {-0.010 * GRAD_TO_FORCE:.6f})")
        check("record fields", all(k in g[0]["info"] for k in
              ("frame_id", "source_id", "window_id", "rc", "phase", "selected", "level",
               "hartree_to_ev", "bohr_to_ang")) and g[1]["info"]["source_id"] == "traj_5"
              and abs(g[1]["info"]["rc"] - (-1.5)) < 1e-12)

        # ---- parse water
        n, fail = ps.process(work, fx, "water", "water", data)
        w = b2_io.read_extxyz(os.path.join(data, "water.extxyz"))
        check("water: only the good frame written", n == 1 and w[0]["info"]["frame_id"] == "w1")
        check("water: every failure reported with its reason", set(fail) == {"w2", "w3", "w4", "w5"}
              and "missing" in fail["w2"] and "SCF" in fail["w3"] and "coordinates" in fail["w4"]
              and "changed" in fail["w5"], str(fail))
        i = w[0]["info"]
        check("e_int = energy_emb - energy_vac", close(i["e_int"], i["energy_emb"] - i["energy_vac"], atol=1e-9)
              and close(i["e_int"], -0.0123 * EH_TO_EV, rtol=1e-5))
        check("forces_emb present and converted", close(w[0]["arrays"]["forces_emb"], -1.5 * base * GRAD_TO_FORCE,
                                                       rtol=1e-8, atol=1e-9))
        side = b2_io.load_pc(os.path.join(data, "water_pc.npz"))
        check("point-charge sidecar: only good frames, same charges as in the ORCA input",
              list(side) == ["w1"] and close(side["w1"][0], pcs["w1"][0], atol=1e-9)
              and close(side["w1"][1], pcs["w1"][1], atol=1e-9))
        check("failed list written", json.load(open(os.path.join(data, "water_failed.json"))).keys()
              == {"w2", "w3", "w4", "w5"})
        status = {e["frame_id"]: e["status"] for e in json.load(open(os.path.join(work, "manifest.json")))["frames"]}
        check("manifest status", status["g1"] == "done" and status["w1"] == "done"
              and status["w3"].startswith("failed") and status["g3"] == "not_selected")

        # ---- a hand-edited input is never silently restored over its results
        check("hand-edited input folder is not overwritten on regenerate",
              raises(lambda: mk.build(b2_io.read_extxyz(fx), b2_io.load_pc(pcf), work, KW, nprocs=4)))
        edited = os.path.join(work, J["w5"], "emb.inp")
        with open(edited) as fh:
            txt = fh.read()
        with open(edited, "w") as fh:
            fh.write(txt[:-1])   # undo the edit (the extra newline)

        # ---- resume: done frames kept and not rerun, failed ones are pending again
        m2 = mk.build(b2_io.read_extxyz(fx), b2_io.load_pc(pcf), work, KW, nprocs=4)
        st2 = {e["frame_id"]: e["status"] for e in m2["frames"]}
        jobs2 = open(os.path.join(work, "jobs.txt")).read().split()
        check("resume keeps done frames", st2["g1"] == st2["g2"] == st2["w1"] == "done")
        check("resume re-queues failed frames only",
              sorted({j.split("/")[0] for j in jobs2}) == ["g4", "w2", "w3", "w4", "w5"])

        # ---- stale labels: same coordinates, other charges -> new folder, no old result is reused
        pcs2 = dict(pcs)
        pcs2["w1"] = (pcs["w1"][0] * 1.5, pcs["w1"][1])
        ids2 = list(pcs2)
        pcf2 = os.path.join(tmp, "frames_pc2.npz")
        b2_io.save_pc(pcf2, ids2, [pcs2[i][0] for i in ids2], [pcs2[i][1] for i in ids2])
        m3 = mk.build(b2_io.read_extxyz(fx), b2_io.load_pc(pcf2), work, KW, nprocs=4)
        J3 = {e["frame_id"]: e["jobdir"] for e in m3["frames"] if "jobdir" in e}
        st3 = {e["frame_id"]: e["status"] for e in m3["frames"]}
        check("changed charges -> new job folder, frame pending again",
              J3["w1"] != J["w1"] and st3["w1"] == "pending" and J3["g1"] == J["g1"] and st3["g1"] == "done")
        check("old results stay in the old folder, untouched",
              os.path.exists(os.path.join(work, J["w1"], "emb.engrad"))
              and not os.path.exists(os.path.join(work, J3["w1"], "emb.engrad")))
        n, fail = ps.process(work, fx, "water", "water2", data)
        w2 = b2_io.read_extxyz(os.path.join(data, "water2.extxyz"))
        check("no embedded label for the frame until it is rerun",
              [f["info"]["frame_id"] for f in w2] == ["w5"] and "w1" in fail and "missing" in fail["w1"],
              str(fail.get("w1")))

        # ---- hygiene: no absolute paths of this machine in anything that is written
        leaks = [p for p, t in all_text(tmp) if tmp in t or "/Users/" in t or "/home/" in t]
        check("no absolute paths in inputs, manifest, jobs or data", not leaks, str(leaks))
        check("path-traversal frame ID rejected",
              raises(lambda: mk.build([frame("../evil", "gas", 0)], {}, work, KW)))

    # ---- ORCA comments (#18): only active keywords count
    check("inline comment after Opt keyword: EnGrad is not commented out",
          mk.engrad_keywords(["! r2SCAN-3c TightOpt # use reference"]) == "r2SCAN-3c EnGrad")
    check("method named only in a comment is rejected",
          raises(lambda: mk.validate_keywords("B3LYP def2-SVP EnGrad # r2SCAN-3c")))
    check("comments are removed from the keywords that are written",
          mk.validate_keywords("r2SCAN-3c EnGrad # B3LYP") == "r2SCAN-3c EnGrad")
    check("EnGrad is required, and not only in a comment",
          raises(lambda: mk.validate_keywords("r2SCAN-3c TightSCF"))
          and raises(lambda: mk.validate_keywords("r2SCAN-3c # EnGrad")))

    def echo_ok(line):
        try:
            return ps.check_output(f" Program Version 6.1.0  -  RELEASE  -\n{line}\n", ("6.1.0",)) == "6.1.0"
        except ps.JobError:
            return False

    check("output echo: a comment mentioning another method is ignored", echo_ok("|  1> ! r2SCAN-3c EnGrad # B3LYP"))
    check("output echo: method only in a comment rejected", not echo_ok("|  1> ! B3LYP def2-SVP EnGrad # r2SCAN-3c"))
    check("output echo: DoEQ rejected", not echo_ok("|  1> ! r2SCAN-3c DoEQ EnGrad"))
    check("output echo: DoEQ in a comment is fine", echo_ok("|  1> ! r2SCAN-3c EnGrad # no DoEQ here"))

    # ---- restart state (#18): "done" needs the same folder and all outputs
    with tempfile.TemporaryDirectory() as t2:
        work2, fx2, d2 = os.path.join(t2, "work"), os.path.join(t2, "f.extxyz"), os.path.join(t2, "d")
        fr = [frame("g1", "gas", 0)]
        b2_io.write_extxyz(fx2, fr)
        m = mk.build(fr, {}, work2, KW)
        jd = m["frames"][0]["jobdir"]
        finish(work2, jd, "vac", -231.0, np.full((4, 3), 0.001))
        n, _ = ps.process(work2, fx2, "gas", "g", d2)

        def state():
            mm = mk.build(fr, {}, work2, KW)
            return mm["frames"][0]["status"], open(os.path.join(work2, "jobs.txt")).read().split()

        st, jobs_ = state()
        check("complete job stays done and is not requeued", n == 1 and st == "done" and jobs_ == [])
        os.remove(os.path.join(work2, jd, "vac.engrad"))
        st, jobs_ = state()
        check("done frame with a missing output is queued again", st == "pending" and jobs_ == [f"{jd}/vac.inp"])
        finish(work2, jd, "vac", -231.0, np.full((4, 3), 0.001))
        n, _ = ps.process(work2, fx2, "gas", "g", d2)
        mp = os.path.join(work2, "manifest.json")
        with open(mp) as fh:
            dd = json.load(fh)
        del dd["frames"][0]["jobdir"]                      # manifest of the previous layout
        with open(mp, "w") as fh:
            json.dump(dd, fh)
        st, jobs_ = state()
        check("job from the previous layout (no jobdir) is queued again", n == 1 and st == "pending"
              and jobs_ == [f"{jd}/vac.inp"])

    print("ALL PASSED" if OK else "SOME CHECKS FAILED")
    return 0 if OK else 1


if __name__ == "__main__":
    sys.exit(main())
