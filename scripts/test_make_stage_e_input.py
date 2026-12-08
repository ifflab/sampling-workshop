#!/usr/bin/env python3
"""Tests for make_stage_e_input.py on mock B2 labels and a mock ML table (no QM, no data).

Run: python3 scripts/test_make_stage_e_input.py
"""

import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import b2_io  # noqa: E402
import make_stage_e_input as mk  # noqa: E402
import pmf  # noqa: E402
import reweight  # noqa: E402

H1 = "a" * 64  # a stand-in MACE model digest

CENTERS = np.linspace(-2.0, 1.6, 37)
KAPPA = 20.0
LEVEL = "r2SCAN-3c / ORCA 6.1.0"
RESULTS = []


def check(name, ok):
    RESULTS.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'} {name}")


def raises(fn, text=""):
    try:
        fn()
    except mk.InputError as exc:
        return text in str(exc)
    return False


def frame(fid, window, rc, phase, e_vac, e_int=None, level=LEVEL, selected=1, src="s"):
    info = {"frame_id": fid, "source_id": src, "window_id": window, "rc": rc, "phase": phase,
            "selected": selected, "level": level, "energy_vac": e_vac}
    if e_int is not None:
        info["e_int"] = e_int
    return {"symbols": ["C"], "pos": np.zeros((1, 3)), "arrays": {}, "info": info}


def gas_data(n=40):
    frames, ml = [], {}
    for k in range(n):
        w = k % 37
        fid = f"g{k}"
        frames.append(frame(fid, w, float(CENTERS[w]), "gas", -100.0 + 0.001 * k))
        ml[fid] = {"e_vac_mace": -100.0 + 0.001 * k - 0.02 - 0.0005 * (k % 3)}
    return frames, ml


def water_data(n=10, npc=30):
    frames, ml, pc = [], {}, {}
    for k in range(n):
        fid = f"w{k}"
        frames.append(frame(fid, k, float(CENTERS[k]), "water", -100.0, e_int=-0.30 - 0.001 * k))
        ml[fid] = {"e_vac_mace": -100.0 + 0.010, "e_int_emle": -0.30 - 0.001 * k + 0.004, "n_pc": float(npc)}
        pc[fid] = (np.zeros(npc), np.zeros((npc, 3)))
    return frames, ml, pc


def main():
    # 1. unit constant against an independent literal: 1 Eh = 627.5094740631 kcal/mol
    check("eV->kcal/mol agrees with 1 Eh = 627.5094740631 kcal/mol",
          abs(mk.HARTREE_TO_EV * mk.EV_TO_KCAL - 627.5094740631) < 1e-5)

    # 2. gas dE = E_vac(DFT) - E_vac(MACE), converted
    frames, ml = gas_data()
    out, warns = mk.build(frames, ml, None, CENTERS, KAPPA, "random")
    want = np.array([(-100.0 + 0.001 * k) - ml[f"g{k}"]["e_vac_mace"] for k in range(40)]) * 23.06054801
    check("gas dE matches the hand-computed value", np.allclose(out["dE"], want, atol=1e-9))
    check("only the diagnostic/digest notices for a random-subset gas set",
          all(("DIAGNOSTIC" in w or "snapshot digest" in w or "MACE model digest" in w) for w in warns)
          and len(warns) == 3)
    check("window indices and counts", out["n_per_window"].sum() == 40 and out["window"][5] == 5)

    # 3. water dE = both brackets
    frames, ml, pc = water_data()
    out, _ = mk.build(frames, ml, pc, CENTERS, KAPPA, "random")
    want_w = np.full(10, ((-100.0 - (-100.0 + 0.010)) + (-0.004)) * 23.06054801)
    check("water dE = vacuum bracket + embedding bracket", np.allclose(out["dE"], want_w, atol=1e-9))
    check("point-charge check recorded as passed", str(out["pc_check"]) == "passed")

    # 4. refusals
    f, m, p = water_data()
    m["w3"]["n_pc"] = 29.0
    check("EMLE/B2 charge-count mismatch refused", raises(lambda: mk.build(f, m, p, CENTERS, KAPPA, "random"), "do not cancel"))
    f, m, p = water_data()
    del m["w2"]["n_pc"]
    check("missing n_pc refused", raises(lambda: mk.build(f, m, p, CENTERS, KAPPA, "random"), "n_pc missing"))
    f, m, p = water_data()
    del m["w2"]["n_pc"]
    o, w = mk.build(f, m, p, CENTERS, KAPPA, "random", skip_pc_check=True)
    check("skip flag works and is recorded and warned",
          str(o["pc_check"]) == "SKIPPED" and any("skipped" in x for x in w))
    check("empty windows are reported in a single warning", sum("without labelled frames" in x for x in w) == 1)
    f, m, p = water_data()
    check("water without sidecar refused", raises(lambda: mk.build(f, m, None, CENTERS, KAPPA, "random"), "sidecar"))
    f, m = gas_data()
    del m["g7"]
    check("labelled frame without ML prediction refused", raises(lambda: mk.build(f, m, None, CENTERS, KAPPA, "random"), "no ML prediction"))
    f, m = gas_data()
    f[3]["info"]["level"] = "r2SCAN-3c / ORCA 6.1.1"
    check("mixed reference levels refused", raises(lambda: mk.build(f, m, None, CENTERS, KAPPA, "random"), "mix reference levels"))
    f, m = gas_data()
    m["g4"]["rc"] = f[4]["info"]["rc"] + 0.05
    check("rc mismatch (different geometry) refused", raises(lambda: mk.build(f, m, None, CENTERS, KAPPA, "random"), "not the same geometry"))
    f, m = gas_data()
    f[0]["info"]["selected"] = 0
    check("selected = 0 frame refused", raises(lambda: mk.build(f, m, None, CENTERS, KAPPA, "random"), "selected = 0"))
    f, m = gas_data()
    f[0]["info"]["window_id"] = 99
    check("window_id outside the centres refused", raises(lambda: mk.build(f, m, None, CENTERS, KAPPA, "random"), "window_id outside"))
    f, m = gas_data()
    fw, mw, pw = water_data(2)
    check("mixed phases refused", raises(lambda: mk.build(f[:2] + fw, {**m, **mw}, pw, CENTERS, KAPPA, "random"), "mix phases"))
    f, m = gas_data()
    f[1]["info"]["frame_id"] = f[0]["info"]["frame_id"]
    check("duplicate frame_id refused", raises(lambda: mk.build(f, m, None, CENTERS, KAPPA, "random"), "duplicate"))

    # 5. warnings
    f, m = gas_data()
    _, w = mk.build(f, m, None, CENTERS, KAPPA)
    check("undeclared selection warns", any("not declared" in x for x in w))
    _, w = mk.build(f, m, None, CENTERS, KAPPA, "uncertainty")
    check("uncertainty selection warns", any("biased" in x for x in w))
    f, m = gas_data()
    for fr in f:
        fr["info"]["rc"] += 0.5  # window_id no longer the index into the centres
    _, w = mk.build(f, m, None, CENTERS, KAPPA, "random")
    check("window/rc inconsistency warns", any("index into --centers" in x for x in w))

    # 5b. stage C readers and the reference-energy (same frame) checks
    with tempfile.TemporaryDirectory() as tmp:
        f, m, p = water_data(4)
        with open(os.path.join(tmp, "mace_frames.csv"), "w") as fh:
            fh.write("frame_id,phase,rc_A,n_atoms,reference_energy_eV,predicted_energy_eV,energy_error_eV\n")
            for fid, r in m.items():
                ref = f[int(fid[1:])]["info"]["energy_vac"]
                fh.write(f"{fid},water,{f[int(fid[1:])]['info']['rc']},14,{ref},{r['e_vac_mace']},{r['e_vac_mace'] - ref}\n")
        import json
        frames_json = [{"frame_id": fid, "rc_A": f[int(fid[1:])]["info"]["rc"], "n_mm_sites": int(r["n_pc"]),
                        "reference_eV": f[int(fid[1:])]["info"]["e_int"], "predicted_eV": r["e_int_emle"]}
                       for fid, r in m.items()]
        with open(os.path.join(tmp, "emle.json"), "w") as fh:
            json.dump({"frames": frames_json}, fh)
        t1 = mk.read_mace_csv(os.path.join(tmp, "mace_frames.csv"))
        t2 = mk.read_emle_json(os.path.join(tmp, "emle.json"))
        merged = mk.merge_tables(t1, t2)
        out2, _ = mk.build(f, merged, p, CENTERS[:4], KAPPA, "random")
        out1, _ = mk.build(f, m, p, CENTERS[:4], KAPPA, "random")
        check("stage C readers give the same dE as the plain table", np.allclose(out2["dE"], out1["dE"], atol=1e-9))
        bad = {k: dict(v) for k, v in merged.items()}
        bad["w1"]["ref_e_vac"] += 0.001
        check("MACE table evaluated against another E_vac refused", raises(lambda: mk.build(f, bad, p, CENTERS[:4], KAPPA, "random"), "not the same frame"))
        bad = {k: dict(v) for k, v in merged.items()}
        bad["w2"]["ref_e_int"] -= 0.001
        check("EMLE report evaluated against another e_int refused", raises(lambda: mk.build(f, bad, p, CENTERS[:4], KAPPA, "random"), "not the same frame"))
        t3 = {k: dict(v) for k, v in t2.items()}
        t3["w0"]["rc"] += 0.3
        check("tables that disagree on rc refused", raises(lambda: mk.merge_tables(t1, t3), "differs between the tables"))
        b2_io.write_extxyz(os.path.join(tmp, "water.extxyz"), f)
        b2_io.save_pc(os.path.join(tmp, "water_pc.npz"), list(p), [p[k][0] for k in p], [p[k][1] for k in p])
        common = ["--out", os.path.join(tmp, "o.npz"), "--centers", "-2.0", "1.6", "37", "--kappa", "20",
                  "--selection", "random", "--ensemble", "diagnostic"]
        lab = os.path.join(tmp, "water.extxyz")
        rc_ok = mk.main([lab, "--mace-csv", os.path.join(tmp, "mace_frames.csv"),
                         "--emle-json", os.path.join(tmp, "emle.json")] + common)
        d2 = np.load(os.path.join(tmp, "o.npz"), allow_pickle=False)
        check("CLI with the stage C files exits 0 and matches the plain table",
              rc_ok == 0 and np.allclose(d2["dE"], out1["dE"], atol=1e-9))
        check("CLI without any ML table exits 1", mk.main([lab] + common) == 1)
        check("CLI with MACE csv only on water frames exits 1 (e_int_emle missing)",
              mk.main([lab, "--mace-csv", os.path.join(tmp, "mace_frames.csv")] + common) == 1)

    # 6. end to end: files -> CLI -> npz -> reweight.window_corrections
    with tempfile.TemporaryDirectory() as tmp:
        f, m, p = water_data()
        b2_io.write_extxyz(os.path.join(tmp, "water.extxyz"), f)
        b2_io.save_pc(os.path.join(tmp, "water_pc.npz"), list(p), [p[k][0] for k in p], [p[k][1] for k in p])
        with open(os.path.join(tmp, "ml.csv"), "w") as fh:
            fh.write("frame_id,e_vac_mace,e_int_emle,n_pc,rc\n")
            for fid, r in m.items():
                fh.write(f"{fid},{r['e_vac_mace']},{r['e_int_emle']},{int(r['n_pc'])},"
                         f"{f[int(fid[1:])]['info']['rc']}\n")
        rc_ = mk.main([os.path.join(tmp, "water.extxyz"), "--ml", os.path.join(tmp, "ml.csv"),
                       "--out", os.path.join(tmp, "in.npz"), "--centers", "-2.0", "1.6", "37",
                       "--kappa", "20", "--selection", "random", "--ensemble", "diagnostic"])
        check("CLI exits 0", rc_ == 0)
        d = np.load(os.path.join(tmp, "in.npz"), allow_pickle=False)
        check("npz loads without pickles and carries the metadata",
              str(d["phase"]) == "water" and str(d["level"]) == LEVEL and str(d["selection"]) == "random")
        corr = reweight.window_corrections(d["dE"], d["window"], len(d["centers"]), pmf.KB * 300.0, 5, 0)
        check("reweight.window_corrections accepts the npz (constant dE per frame -> dF = dE)",
              np.allclose(corr[:10, 0], d["dE"][:10], atol=1e-6))
        txt = ""
        for name in os.listdir(tmp):
            if name.endswith(".csv"):
                txt += open(os.path.join(tmp, name)).read()
        check("no absolute path in the written text files", tmp not in txt and "/Users/" not in txt)

    # 7. ensemble declaration and snapshot digest (review of PR #17)
    f, m, p = water_data(4)
    dig = {fid: mk.snapshot_digest([6], f[k]["pos"], *p[fid]) for k, fid in enumerate(p)}
    md = {fid: {**m[fid], "snapshot_sha256": dig[fid]} for fid in m}
    o, w = mk.build(f, md, p, CENTERS, KAPPA, "random", ensemble="production", run_id="stage-d-run-1",
                     mace_model_sha256=H1)
    check("production with run id and verified digests accepted",
          str(o["ensemble"]) == "production" and str(o["snapshot_check"]) == "passed (4/4)"
          and not any("DIAGNOSTIC" in x for x in w))
    check("production without a run id refused",
          raises(lambda: mk.build(f, md, p, CENTERS, KAPPA, "random", ensemble="production"), "--run-id"))
    check("production without digests refused",
          raises(lambda: mk.build(f, m, p, CENTERS, KAPPA, "random", ensemble="production", run_id="r", mace_model_sha256=H1),
                 "snapshot_sha256 for every frame"))
    fb1 = [dict(fr, info=dict(fr["info"])) for fr in f]
    fb1[1]["info"]["source_id"] = "B1_water_w12"
    check("B1-labelled frame offered as production refused (fixture)",
          raises(lambda: mk.build(fb1, md, p, CENTERS, KAPPA, "random", ensemble="production", run_id="r", mace_model_sha256=H1),
                 "stage B1"))
    o, w = mk.build(fb1, md, p, CENTERS, KAPPA, "random", ensemble="diagnostic")
    check("the same B1 frames are accepted as diagnostic, marked as such",
          str(o["ensemble"]) == "diagnostic" and any("DIAGNOSTIC" in x for x in w))
    # same frame id, rc and site count, but one MM charge changed on the B2 side
    p2 = {k: (v[0].copy(), v[1].copy()) for k, v in p.items()}
    p2["w2"][0][3] = 0.4
    check("changed MM charge with the same id/rc/site count refused (fixture)",
          raises(lambda: mk.build(f, md, p2, CENTERS, KAPPA, "random"), "snapshot digest differs"))
    # a solute atom moved (rc unchanged): digest computed from the original, labels now moved
    f2 = [dict(fr, pos=fr["pos"].copy()) for fr in f]
    f2[1]["pos"][0, 0] += 0.01
    check("moved solute atom with unchanged rc refused (fixture)",
          raises(lambda: mk.build(f2, md, p, CENTERS, KAPPA, "random"), "snapshot digest differs"))
    check("snapshot_digest pinned test vector (stage C depends on this serialisation)",
          mk.snapshot_digest([6, 8], [[0, 0, 0], [1.5, 0, 0.25]], [0.5, -0.5], [[2, 0, 0], [0, 2, 0]])
          == "314109d226f18d12c5948fb706b0a13dbac1b16a00a7ec9dd6a1e6f00aae98d2")
    check("digest depends on atom order/numbers",
          mk.snapshot_digest([6, 8], np.zeros((2, 3))) != mk.snapshot_digest([8, 6], np.zeros((2, 3))))
    bad = {k: dict(v) for k, v in m.items()}
    bad["w1"]["e_vac_mace"] = float("nan")
    check("non-finite prediction refused", raises(lambda: mk.build(f, bad, p, CENTERS, KAPPA, "random"), "not finite"))
    with tempfile.TemporaryDirectory() as tmp:
        np.savez(os.path.join(tmp, "dup.npz"), frame_id=np.array(["a", "a"]), e_vac_mace=np.array([1.0, 2.0]))
        check("duplicate IDs in an npz ML table refused",
              raises(lambda: mk.read_ml_table(os.path.join(tmp, "dup.npz")), "duplicate"))

    # one vacuum Hamiltonian per input (model digest = identity): v1 and v2 never meet
    H2 = "b" * 64
    md_mixed = {k: dict(v, mace_model_sha256=(H1 if i % 2 else H2)) for i, (k, v) in enumerate(md.items())}
    check("two MACE model digests in one input refused",
          raises(lambda: mk.build(f, md_mixed, p, CENTERS, KAPPA, "random", ensemble="diagnostic"),
                 "more than one MACE model digest"))
    md_stamped = {k: dict(v, mace_model_sha256=H1) for k, v in md.items()}
    check("a stamp that disagrees with the table digest refused",
          raises(lambda: mk.build(f, md_stamped, p, CENTERS, KAPPA, "random", ensemble="diagnostic",
                                  mace_model_sha256=H2), "more than one MACE model digest"))
    o, w = mk.build(f, md_stamped, p, CENTERS, KAPPA, "random", ensemble="production", run_id="r",
                    mace_model_sha256=H1)
    check("matching table digest and stamp accepted and recorded", str(o["mace_model_sha256"]) == H1)
    check("production without any model digest refused",
          raises(lambda: mk.build(f, md, p, CENTERS, KAPPA, "random", ensemble="production", run_id="r"),
                 "needs the MACE model digest"))
    check("malformed model digest refused",
          raises(lambda: mk.build(f, md, p, CENTERS, KAPPA, "random", ensemble="diagnostic",
                                  mace_model_sha256="deadbeef"), "64-digit"))
    # partial identification and malformed table digests (a single valid row must not identify the run)
    ks = list(md)
    md_one = {k: dict(v, mace_model_sha256=(H1 if i == 0 else None)) for i, (k, v) in enumerate(md.items())}
    check("production with one identified row and the rest blank refused",
          raises(lambda: mk.build(f, md_one, p, CENTERS, KAPPA, "random", ensemble="production", run_id="r"),
                 "must be identified"))
    md_blank = {k: dict(v, mace_model_sha256=(H1 if i == 0 else "")) for i, (k, v) in enumerate(md.items())}
    check("empty-string digests (csv/npz blanks) count as missing",
          raises(lambda: mk.build(f, md_blank, p, CENTERS, KAPPA, "random", ensemble="production", run_id="r"),
                 "must be identified"))
    o, w = mk.build(f, md_one, p, CENTERS, KAPPA, "random", ensemble="production", run_id="r",
                    mace_model_sha256=H1)
    check("a matching run-wide stamp fills the blank rows", str(o["mace_model_sha256"]) == H1)
    check("a stamp still rejects a conflicting row",
          raises(lambda: mk.build(f, md_one, p, CENTERS, KAPPA, "random", ensemble="production", run_id="r",
                                  mace_model_sha256=H2), "more than one MACE model digest"))
    md_bad = {k: dict(v, mace_model_sha256=("deadbeef" if i == 0 else H1)) for i, (k, v) in enumerate(md.items())}
    check("a malformed digest in the table is refused",
          raises(lambda: mk.build(f, md_bad, p, CENTERS, KAPPA, "random", ensemble="production", run_id="r"),
                 "64-digit"))
    o, w = mk.build(f, md_one, p, CENTERS, KAPPA, "random", ensemble="diagnostic")
    check("diagnostic with partial identification only warns",
          any("their model is not identified" in x for x in w))
    o, w = mk.build(f, md, p, CENTERS, KAPPA, "random", ensemble="diagnostic")
    check("diagnostic without a digest warns and records an empty digest",
          str(o["mace_model_sha256"]) == "" and any("vacuum Hamiltonian is not identified" in x for x in w))

    # 8. --rc-json (stage A schema, announced in #12) and the stored temperature
    import json
    def rc_doc(k_h=100.0, k_a=50.0, centers=None, temp=300.0, formula="E = 0.5 * k_harmonic * (RC - RC0)^2"):
        return {"umbrella": {"centers": list(CENTERS if centers is None else centers),
                             "spacing_angstrom": 0.1, "temperature_K": temp,
                             "force_constant": {"k_amber": k_a, "k_harmonic": k_h,
                                                "units": "kcal/(mol*A^2)", "harmonic_formula": formula}}}
    with tempfile.TemporaryDirectory() as tmp:
        def wr(doc, name="rc.json"):
            path = os.path.join(tmp, name)
            with open(path, "w") as fh:
                json.dump(doc, fh)
            return path
        c, k, t = mk.read_rc_json(wr(rc_doc()))
        check("rc.json: centres, k_harmonic and temperature read", np.allclose(c, CENTERS) and k == 100.0 and t == 300.0)
        check("rc.json: k_amber != k_harmonic/2 refused", raises(lambda: mk.read_rc_json(wr(rc_doc(k_a=100.0))), "inconsistent"))
        check("rc.json: missing umbrella key refused", raises(lambda: mk.read_rc_json(wr({"umbrella": {"centers": [0, 1]}})), "cannot read"))
        check("rc.json: harmonic formula without 0.5 refused",
              raises(lambda: mk.read_rc_json(wr(rc_doc(formula="E = k (RC - RC0)^2"))), "0.5"))
        check("rc.json: non-positive k refused", raises(lambda: mk.read_rc_json(wr(rc_doc(k_h=-1.0, k_a=-0.5))), "positive"))
        f, m, p = water_data()
        b2_io.write_extxyz(os.path.join(tmp, "w.extxyz"), f)
        b2_io.save_pc(os.path.join(tmp, "w_pc.npz"), list(p), [p[k_][0] for k_ in p], [p[k_][1] for k_ in p])
        with open(os.path.join(tmp, "ml.csv"), "w") as fh:
            fh.write("frame_id,e_vac_mace,e_int_emle,n_pc\n")
            for fid, r in m.items():
                fh.write(f"{fid},{r['e_vac_mace']},{r['e_int_emle']},{int(r['n_pc'])}\n")
        base = [os.path.join(tmp, "w.extxyz"), "--ml", os.path.join(tmp, "ml.csv"), "--out", os.path.join(tmp, "r.npz"),
                "--selection", "random", "--ensemble", "diagnostic"]
        rc_ok = mk.main(base + ["--rc-json", wr(rc_doc(temp=310.0))])
        d3 = np.load(os.path.join(tmp, "r.npz"), allow_pickle=False)
        check("CLI with --rc-json: exits 0, kappas = k_harmonic, temperature stored",
              rc_ok == 0 and np.all(d3["kappas"] == 100.0) and float(d3["temperature"]) == 310.0)
        def refuses(fn):
            try:
                fn()
            except (ValueError, SystemExit):
                return True
            return False
        check("temperature: stored value used, explicit equal value ok, older files default/explicit",
              pmf.resolve_temperature(None, {"temperature": np.array(310.0)}) == 310.0
              and pmf.resolve_temperature(310.0, {"temperature": np.array(310.0)}) == 310.0
              and pmf.resolve_temperature(None, {}) == 300.0 and pmf.resolve_temperature(280.0, {}) == 280.0)
        check("temperature: a file sampled at 310 K refuses --temperature 280 (resolve)",
              refuses(lambda: pmf.resolve_temperature(280.0, {"temperature": np.array(310.0)})))
        check("temperature: non-finite or non-positive refused",
              all(refuses(lambda t=t: pmf.resolve_temperature(t, {})) for t in (0.0, -5.0, float("nan"), float("inf")))
              and refuses(lambda: pmf.resolve_temperature(None, {"temperature": np.array(float("nan"))})))
        # both entry points, on a production-like file recorded at 310 K
        d310 = dict(np.load(os.path.join(tmp, "r.npz"), allow_pickle=False))
        np.savez(os.path.join(tmp, "t310.npz"), **d310)
        def fails_with(fn, text):
            try:
                fn()
            except (ValueError, SystemExit) as exc:
                return text in str(exc)
            return False
        t310 = os.path.join(tmp, "t310.npz")
        conflict = "conflicts with the sampling temperature"
        check("pmf.py: 310 K file with --temperature 280 fails with the temperature error",
              fails_with(lambda: pmf.main([t310, "--temperature", "280"]), conflict))
        check("reweight.py: 310 K file with --temperature 280 fails with the temperature error",
              fails_with(lambda: reweight.main([t310, "--temperature", "280"]), conflict))
        check("control: --temperature 310 does not raise the temperature error",
              not fails_with(lambda: pmf.main([t310, "--temperature", "310", "--bootstrap", "2"]), conflict)
              and not fails_with(lambda: reweight.main([t310, "--temperature", "310", "--bootstrap", "2"]), conflict))
        check("rc.json: wrong force-constant units refused",
              raises(lambda: mk.read_rc_json(wr({**rc_doc(), "umbrella": {**rc_doc()["umbrella"], "force_constant": {**rc_doc()["umbrella"]["force_constant"], "units": "kJ/(mol*nm^2)"}}})), "units"))
        check("rc.json: coordinate units other than Angstrom refused",
              raises(lambda: mk.read_rc_json(wr({**rc_doc(), "units": "nm"})), "Angstrom"))
        check("rc.json: Angstrom and kcal/(mol*A^2) declarations accepted",
              mk.read_rc_json(wr({**rc_doc(), "units": "Angstrom", "rc_definition": {"units": "Angstrom"}}))[1] == 100.0)
        check("rc.json: non-positive temperature refused", raises(lambda: mk.read_rc_json(wr(rc_doc(temp=0.0))), "positive"))
        check("--rc-json together with --centers refused",
              mk.main(base + ["--rc-json", wr(rc_doc()), "--centers", "-2", "2", "5", "--kappa", "20"]) == 1)
        check("neither --rc-json nor --centers/--kappa refused", mk.main(base) == 1)

    # 9. the real stage A file, when present in the repository (guards against schema drift)
    real = os.path.join(HERE, "..", "system", "rc.json")
    if os.path.exists(real):
        import json
        with open(real) as fh:
            doc = json.load(fh)["umbrella"]
        c, k, t = mk.read_rc_json(real)
        check("real system/rc.json: window count, spacing, k_harmonic and temperature agree with the file",
              len(c) == int(doc["n_windows"]) and abs(float(np.diff(c).mean()) - doc["spacing_angstrom"]) < 1e-9
              and k == float(doc["force_constant"]["k_harmonic"]) and t == float(doc["temperature_K"]))
        check("real system/rc.json: range matches range_angstrom",
              abs(c[0] - doc["range_angstrom"][0]) < 1e-9 and abs(c[-1] - doc["range_angstrom"][1]) < 1e-9)
    else:
        print("SKIP real system/rc.json not present")

    ok = all(RESULTS)
    print(f"{sum(RESULTS)}/{len(RESULTS)} checks passed")
    print("ALL PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
