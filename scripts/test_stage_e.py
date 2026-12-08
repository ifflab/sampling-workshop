#!/usr/bin/env python3
"""Synthetic checks for pmf.py and reweight.py (no real data needed).

Run: python3 scripts/test_stage_e.py

Model: double well V(x) = B (1 - (x/a)^2)^2, 37 umbrella windows on [-2.0, 1.6] A,
frames drawn exactly (independent samples) from each biased density on a fine
grid. The "DFT/MM" potential is V + dE(x) with a Gaussian bump dE at the barrier.
The WHAM / reweighted barriers must match the analytic ones from the grid.
"""

import contextlib
import io
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pmf  # noqa: E402
import reweight  # noqa: E402

KT = pmf.KB * 300.0
B, A_WELL = 12.0, 1.3
TS_WINDOW = (-0.5, 0.5)
TS_WINDOW_DEFAULT = pmf.DEFAULT_TS_WINDOW
CENTERS = np.linspace(-2.0, 1.6, 37)
KAPPA = 20.0
N_PER_WINDOW = 600


def V(x):
    return B * (1 - (x / A_WELL) ** 2) ** 2


def dE_of(x):
    return 3.0 * np.exp(-x ** 2 / (2 * 0.4 ** 2))


def sample(rng, extra=None):
    grid = np.linspace(-2.8, 2.4, 6001)
    dx = grid[1] - grid[0]
    rc, win = [], []
    for i, c in enumerate(CENTERS):
        u = V(grid) + 0.5 * KAPPA * (grid - c) ** 2
        p = np.exp(-(u - u.min()) / KT)
        p /= p.sum()
        x = rng.choice(grid, N_PER_WINDOW, p=p) + rng.uniform(-dx / 2, dx / 2, N_PER_WINDOW)
        rc.append(x)
        win.append(np.full(N_PER_WINDOW, i))
    return np.concatenate(rc), np.concatenate(win)


def analytic_barrier(potential):
    x = np.linspace(-2.2, 1.8, 4001)
    F = potential(x)
    m = (x >= TS_WINDOW[0]) & (x <= TS_WINDOW[1])
    i = np.flatnonzero(m)[np.argmax(F[m])]
    return F[i] - F[x < x[i]].min()


def check(name, got, want, tol):
    ok = abs(got - want) <= tol
    print(f"{'PASS' if ok else 'FAIL'} {name}: got {got:.3f}, expected {want:.3f} (tol {tol})")
    return ok


def main():
    rng = np.random.default_rng(1)
    rc, win = sample(rng)
    edges = pmf.make_edges(-2.2, 1.8, 80)
    ok = True

    # 1. plain WHAM recovers the barrier of V
    x, F, _ = pmf.wham(rc, win, CENTERS, KAPPA, KT, edges)
    bar = pmf.barrier(x, F, TS_WINDOW)[0]
    ok &= check("WHAM barrier", bar, analytic_barrier(V), 0.4)
    bs = pmf.bootstrap(rc, win, CENTERS, KAPPA, KT, edges, None, 30, 0, TS_WINDOW)
    ok &= check("bootstrap error is positive and small", float(0 < bs["barrier_err"] < 0.5), 1.0, 0)

    # 2. constant dE: window corrections equal the constant, PMF unchanged
    c = 1.7
    corr = reweight.window_corrections(np.full(len(rc), c), win, len(CENTERS), KT, 20, 0)
    ok &= check("constant dE -> dF_i", float(np.abs(corr[:, 0] - c).max()), 0.0, 1e-9)
    ok &= check("constant dE -> ESS = N", float(np.abs(corr[:, 2] - N_PER_WINDOW).max()), 0.0, 1e-6)
    ok &= check("constant dE -> n90 = 0.9 N", float(np.abs(corr[:, 3] - 0.9 * N_PER_WINDOW).max()), 0.0, 1.0)
    one = np.zeros(100); one[0] = -50.0  # one frame carries essentially all the weight
    ok &= check("one dominant frame -> n90 = 1", float(reweight.exp_average(one, KT)[2]), 1.0, 0)
    w = reweight.frame_weights(np.full(len(rc), c), KT)
    _, F_c, _ = pmf.wham(rc, win, CENTERS, KAPPA, KT, edges, weights=w)
    fin = np.isfinite(F)
    ok &= check("constant dE -> PMF unchanged", float(np.abs(F_c[fin] - F[fin]).max()), 0.0, 1e-6)

    # 3. x-dependent dE: reweighted barrier matches the analytic V + dE barrier
    r = reweight.reweighted_pmf(rc, win, CENTERS, KAPPA, dE_of(rc), KT, edges, 30, 0, TS_WINDOW)
    ok &= check("ML/MM barrier", r["barrier_ml"], analytic_barrier(V), 0.4)
    ok &= check("DFT/MM barrier (reweighted)", r["barrier_dft"],
                analytic_barrier(lambda t: V(t) + dE_of(t)), 0.5)

    # Single resamples can leave a bin at the barrier top empty (F ~ 12 kcal/mol is rarely
    # visited); those are reported as invalid, never dropped silently.
    frac = bs["n_valid"] / bs["n_boot"]
    print(f"     valid bootstrap barriers: {bs['n_valid']}/{bs['n_boot']}")
    ok &= check("well-sampled data: >= 80% of bootstrap barriers valid", float(frac >= 0.8), 1.0, 0)

    # 4. gapped profiles must NOT give a finite barrier
    xg = np.array([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0])
    Fg = np.array([0.0, 1.0, 2.0, np.inf, 1.0, 0.0])
    ok &= check("gapped TS bin -> barrier NaN", float(np.isnan(pmf.barrier(xg, Fg, (-1.0, 0.5))[0])), 1.0, 0)
    Fg2 = np.array([0.0, np.inf, 2.0, 3.0, 1.0, 0.0])  # gap between reactant min and top
    ok &= check("gap on reactant->TS path -> barrier NaN",
                float(np.isnan(pmf.barrier(xg, Fg2, (-0.5, 0.5))[0])), 1.0, 0)
    ok &= check("complete profile -> finite barrier",
                pmf.barrier(xg, np.array([0.0, 1.0, 2.0, 3.0, 1.0, 0.0]), (-1.0, 0.5))[0], 3.0, 1e-12)
    keep = np.abs(rc) > 0.3  # sampled data with the TS region (|rc| < 0.3) removed
    x2, F2, _ = pmf.wham(rc[keep], win[keep], CENTERS, KAPPA, KT, edges)
    ok &= check("sampled data with empty TS bins -> barrier NaN",
                float(np.isnan(pmf.barrier(x2, F2, TS_WINDOW)[0])), 1.0, 0)
    bs2 = pmf.bootstrap(rc[keep], win[keep], CENTERS, KAPPA, KT, edges, None, 10, 0, TS_WINDOW)
    ok &= check("bootstrap reports 0 valid barriers for gapped data", float(bs2["n_valid"]), 0.0, 0)

    # 5. a window without labelled frames must not crash (failed jobs) and is dropped
    dE = dE_of(rc)
    has = win != 5
    corr5 = reweight.window_corrections(dE[has], win[has], len(CENTERS), KT, 10, 0)
    ok &= check("empty window -> N = 0 and NaN dF", float(corr5[5, 4] == 0 and np.isnan(corr5[5, 0])), 1.0, 0)
    r5 = reweight.reweighted_pmf(rc[has], win[has], CENTERS, KAPPA, dE[has], KT, edges, 10, 0, TS_WINDOW)
    ok &= check("PMF still works without window 5", r5["barrier_dft"], analytic_barrier(lambda t: V(t) + dE_of(t)), 0.7)

    # 8. issue #30: an empty window in ONE bootstrap resample must not abort the run
    with tempfile.TemporaryDirectory() as tmp:
        fx = os.path.join(tmp, "fixture.npz")
        np.savez(fx, rc=[0., 2., -1., -1., 1.], window=[0, 0, 1, 1, 1], centers=[0., -0.5],
                 kappas=[1., 1.], dE=np.zeros(5), temperature=300.)
        args = ["--range", "-1.5", "1.5", "--bins", "3", "--ts-window", "-.25", ".25", "--seed"]
        outs = {}
        for tool, mod in (("pmf", pmf), ("reweight", reweight)):
            for seed in ("0", "1"):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    mod.main([fx, "--bootstrap", "1"] + args + [seed])  # must not raise
                outs[(tool, seed)] = buf.getvalue()
        for tool in ("pmf", "reweight"):
            o0, o1 = outs[(tool, "0")], outs[(tool, "1")]
            ok &= check(f"{tool}.py seed 0 (draw loses a window): central barrier 0.51 kept, replicate counted invalid",
                        float("0.51" in o0 and "0/1" in o0 and "without samples in the histogram" in o0 and "1/1" in o0), 1.0, 0)
            ok &= check(f"{tool}.py seed 1 (all windows kept): 0.51 and 1/1 valid, no failure line",
                        float("0.51" in o1 and "valid bootstrap barriers" in o1 and "1/1" in o1
                              and "without samples" not in o1), 1.0, 0)
        # the central fit stays strict: a window with no sample in the range is still an error
        try:
            pmf.main([fx, "--range", "0.5", "1.5", "--bins", "3", "--bootstrap", "1"])
            central_raises = False
        except ValueError:
            central_raises = True
        ok &= check("a central fit with an empty window still raises", float(central_raises), 1.0, 0)
        bsf = pmf.bootstrap(np.array([0., 2., -1., -1., 1.]), np.array([0, 0, 1, 1, 1]), np.array([0., -0.5]),
                            np.array([1., 1.]), KT, pmf.make_edges(-1.5, 1.5, 3), None, 20, 0, (-.25, .25))
        ok &= check("bootstrap bookkeeping: failed + resolved never exceeds attempted",
                    float(bsf["n_failed"] >= 1 and bsf["n_valid"] + bsf["n_failed"] <= bsf["n_boot"]), 1.0, 0)

    # 9. only the empty-window condition is swallowed in a resample; other errors stay visible
    ok &= check("EmptyWindowError is a ValueError (old callers keep working)", float(issubclass(pmf.EmptyWindowError, ValueError)), 1.0, 0)
    real_wham = pmf.wham
    def broken(*a, **k):
        raise ValueError("malformed input")
    pmf.wham = broken
    try:
        pmf.bootstrap(np.array([0., 2., -1., -1., 1.]), np.array([0, 0, 1, 1, 1]), np.array([0., -0.5]),
                      np.array([1., 1.]), KT, pmf.make_edges(-1.5, 1.5, 3), None, 3, 0, (-.25, .25))
        other_visible = False
    except ValueError as exc:
        other_visible = "malformed input" in str(exc)
    finally:
        pmf.wham = real_wham
    ok &= check("a non-empty-window ValueError inside a resample is not swallowed", float(other_visible), 1.0, 0)
    # 6. the real stage A grid (46 windows, -2.5..2.0 A) with the CLI defaults (regression for the
    #    fixed -2.2..1.8 range that dropped 13% of the frames and crashed WHAM)
    centers46 = np.linspace(-2.5, 2.0, 46)
    rng46 = np.random.default_rng(3)
    rc46 = np.concatenate([rng46.normal(c, np.sqrt(KT / 100.0), 60) for c in centers46])
    win46 = np.repeat(np.arange(46), 60)
    edges46 = pmf.edges_for(rc46)
    ok &= check("default edges cover every observed rc", float(edges46[0] <= rc46.min() and rc46.max() < edges46[-1]), 1.0, 0)
    ok &= check("default bin width is about 0.05 A", float(abs((edges46[1] - edges46[0]) - 0.05) < 0.005), 1.0, 0)
    pmf.wham(rc46, win46, centers46, 100.0, KT, edges46)
    print("PASS WHAM runs on the 46-window grid with default edges")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "g46.npz")
        np.savez(path, rc=rc46, window=win46, centers=centers46, kappas=np.full(46, 100.0))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            pmf.main([path, "--bootstrap", "3"])
        out = buf.getvalue()
        ok &= check("pmf.py CLI defaults run on the 46-window grid and give a finite barrier",
                    float("# barrier = " in out and "UNAVAILABLE" not in out and "valid bootstrap barriers: 3/3" in out), 1.0, 0)
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            try:
                pmf.main([path, "--range", "-2.2", "1.8", "--bootstrap", "2"])
            except ValueError:
                pass  # an end window may have no sample inside a too-narrow range
        ok &= check("an explicit too-narrow range warns about the frames it drops",
                    float("lie outside the histogram range" in err.getvalue()), 1.0, 0)

    # 7. truncated profile (PR #29): observations only from -2.0 to -0.8 A, TS window -1.0..0.5.
    #    The rising edge must not be reported as a barrier; a full control must still give a finite value.
    centers_t = np.linspace(-2.0, -0.8, 13)
    rng_t = np.random.default_rng(5)
    rc_t = np.concatenate([rng_t.normal(c, np.sqrt(KT / 100.0), 200) for c in centers_t])
    win_t = np.repeat(np.arange(13), 200)
    edges_t = pmf.edges_for(rc_t)
    x_t, F_t, _ = pmf.wham(rc_t, win_t, centers_t, 100.0, KT, edges_t)
    ok &= check("truncated profile (ends at -0.8 A) -> barrier NaN", float(np.isnan(pmf.barrier(x_t, F_t, TS_WINDOW_DEFAULT)[0])), 1.0, 0)
    bs_t = pmf.bootstrap(rc_t, win_t, centers_t, 100.0, KT, edges_t, None, 5, 0, TS_WINDOW_DEFAULT)
    ok &= check("truncated profile -> 0 valid bootstraps", float(bs_t["n_valid"]), 0.0, 0)
    x_c, F_c2, _ = pmf.wham(rc, win, CENTERS, KAPPA, KT, pmf.edges_for(rc))
    ok &= check("full control with data-following edges -> finite barrier",
                float(np.isfinite(pmf.barrier(x_c, F_c2, TS_WINDOW)[0])), 1.0, 0)
    with tempfile.TemporaryDirectory() as tmp:
        for tag, extra in (("auto range", []), ("explicit range", ["--range", "-2.0", "-0.8"])):
            path = os.path.join(tmp, "trunc.npz")
            np.savez(path, rc=rc_t, window=win_t, centers=centers_t, kappas=np.full(13, 100.0))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                pmf.main([path, "--bootstrap", "4"] + extra)
            ok &= check(f"pmf.py CLI, truncated data, {tag}: UNAVAILABLE and 0 valid bootstraps",
                        float("UNAVAILABLE" in buf.getvalue() and "valid bootstrap barriers: 0/4" in buf.getvalue()), 1.0, 0)
            path2 = os.path.join(tmp, "trunc2.npz")
            np.savez(path2, rc=rc_t, window=win_t, centers=centers_t, kappas=np.full(13, 100.0),
                     dE=np.zeros(len(rc_t)))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                reweight.main([path2, "--bootstrap", "4"] + extra)
            out = buf.getvalue()
            ok &= check(f"reweight.py CLI, truncated data, {tag}: both barriers UNAVAILABLE",
                        float(out.count("UNAVAILABLE") == 2 and "valid bootstrap barriers ML/MM : 0/4" in out), 1.0, 0)
        path3 = os.path.join(tmp, "full.npz")
        np.savez(path3, rc=rc46, window=win46, centers=centers46, kappas=np.full(46, 100.0))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            pmf.main([path3, "--bootstrap", "3"])
        ok &= check("pmf.py CLI, full 46-window data: finite barrier, all 3 bootstraps valid (control)",
                    float("# barrier = " in buf.getvalue() and "UNAVAILABLE" not in buf.getvalue()
                          and "valid bootstrap barriers: 3/3" in buf.getvalue()), 1.0, 0)

        # --bootstrap 0: no error bars, but the central fit and the barrier must still print
        for cli, tag in ((pmf.main, "pmf.py"), (reweight.main, "reweight.py")):
            pz = os.path.join(tmp, "zero.npz")
            np.savez(pz, rc=rc46, window=win46, centers=centers46, kappas=np.full(46, 100.0),
                     dE=np.zeros(len(rc46)))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cli([pz, "--bootstrap", "0"])
            ok &= check(f"{tag} CLI with --bootstrap 0 runs and reports a barrier",
                        float("# barrier" in buf.getvalue() and "UNAVAILABLE" not in buf.getvalue()
                              and "nan" in buf.getvalue()), 1.0, 0)  # errors are NaN, not a crash

        # basin-truncation screen (proposal #42): a plateau running to the first centre is UNRESOLVED,
        # a basin with a wall inside the grid passes, and missing information is never a pass
        xs = np.arange(-2.5, 0.0, 0.05)
        kt = pmf.KB * 300.0
        wall = 0.5 * 40.0 * (xs + 1.8) ** 2   # minimum at -1.8: 0.7 A inside the first centre, steep wall
        flat = np.zeros_like(xs)               # plateau to the edge, like the B1 gas PMF
        d_wall, d_flat = pmf.edge_diagnostic(xs, wall, -2.5, kT=kt), pmf.edge_diagnostic(xs, flat, -2.5, kT=kt)
        ok &= check("edge rise of a walled basin is large", float(d_wall["rise"] > 3 * kt), 1.0, 0)
        ok &= check("walled basin passes the screen with resolved bootstrap bounds",
                    float(pmf.coverage_verdict(d_wall, np.full(50, d_wall["rise"]), kt)[0]), 1.0, 0)
        ok &= check("plateau to the first centre is UNRESOLVED",
                    float(not pmf.coverage_verdict(d_flat, np.full(50, d_flat["rise"]), kt)[0]), 1.0, 0)
        ok &= check("no bootstrap replicates is UNRESOLVED, not a pass",
                    float(not pmf.coverage_verdict(d_wall, [], kt)[0]), 1.0, 0)
        ok &= check("unsampled reactant region is UNRESOLVED",
                    float(not pmf.coverage_verdict(pmf.edge_diagnostic(xs, np.where(xs < -2.2, np.nan, wall), -2.5, kT=kt), [1.0] * 50, kt)[0]), 1.0, 0)
        near = pmf.edge_diagnostic(xs, 0.5 * 40.0 * (xs + 2.4) ** 2, -2.5, kT=kt)  # minimum 0.1 A from the edge
        ok &= check("minimum within 0.3 A of the first centre is UNRESOLVED even with a wall",
                    float(not pmf.coverage_verdict(near, np.full(50, 99.0), kt)[0]), 1.0, 0)
        # histogram cropped at the left (narrow --range): one surviving bin must not stand in for the band
        xc = np.arange(-2.325, 0.0, 0.05)  # first bin edge at -2.35, first centre at -2.50
        wallc = 20.0 * (xc + 1.825) ** 2
        ok &= check("cropped histogram (edge band partly outside) is UNRESOLVED, not a false pass",
                    float(pmf.edge_diagnostic(xc, wallc, -2.5, kT=kt) is None
                          and not pmf.coverage_verdict(pmf.edge_diagnostic(xc, wallc, -2.5, kT=kt), [50.0] * 50, kt)[0]), 1.0, 0)
        ok &= check("control: the same wall with bins that reach the first centre passes",
                    float(pmf.coverage_verdict(pmf.edge_diagnostic(np.arange(-2.475, 0.0, 0.05), 20.0 * (np.arange(-2.475, 0.0, 0.05) + 1.825) ** 2, -2.5, kT=kt),
                                               [50.0] * 50, kt)[0]), 1.0, 0)
        # lowest planned window without frames: judged against the planned grid, never passes
        keep = win46 != 0
        r_low = reweight.reweighted_pmf(rc46[keep], win46[keep], centers46, np.full(46, 100.0),
                                        np.zeros(int(keep.sum())), kt, pmf.edges_for(rc46[keep]), 25, 0)
        okl, why, _ = r_low["coverage_ml"]
        ok &= check("empty lowest planned window: coverage UNRESOLVED and names the window",
                    float((not okl) and any("planned lowest window" in x for x in why)
                          and (not r_low["coverage_dft"][0])), 1.0, 0)
        # the CLI states the verdict; the full-basin synthetic grid must print one of the two lines
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            pmf.main([path3, "--bootstrap", "25"])
        ok &= check("pmf.py CLI prints a reactant-basin coverage line",
                    float("# reactant-basin coverage" in buf.getvalue()), 1.0, 0)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            pmf.main([path3, "--bootstrap", "0"])
        ok &= check("CLI reports the edge resolved count out of the resamples (0/0 here)",
                    float("# edge resolved in 0/0 resamples" in buf.getvalue()), 1.0, 0)
        ok &= check("--bootstrap 0 gives UNRESOLVED coverage (no resamples), not a pass",
                    float("UNRESOLVED" in buf.getvalue()), 1.0, 0)

        # provenance banner: a PMF from a bypassed stage D extraction must not read as production
        for flags, want, tag in (({"integrity_gate_bypassed": np.array(True), "integrity_gate_passed": np.array(False),
                                   "ensemble": np.array("diagnostic")}, "integrity gate bypassed", "bypassed"),
                                 ({"integrity_gate_passed": np.array(False)}, "did not pass", "failed gate"),
                                 ({"ensemble": np.array("diagnostic")}, "not a production input", "diagnostic ensemble")):
            pb = os.path.join(tmp, "banner.npz")
            np.savez(pb, rc=rc46, window=win46, centers=centers46, kappas=np.full(46, 100.0),
                     dE=np.zeros(len(rc46)), **flags)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                pmf.main([pb, "--bootstrap", "0"])
            ok &= check(f"pmf.py prints a banner for {tag}", float(want in buf.getvalue().split("\n")[0]), 1.0, 0)
        pb = os.path.join(tmp, "clean.npz")
        np.savez(pb, rc=rc46, window=win46, centers=centers46, kappas=np.full(46, 100.0),
                 integrity_gate_bypassed=np.array(False), integrity_gate_passed=np.array(True),
                 ensemble=np.array("production"))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            pmf.main([pb, "--bootstrap", "0"])
        ok &= check("no banner for a production input that passed the gate",
                    float("DIAGNOSTIC" not in buf.getvalue() and "not a production input" not in buf.getvalue()), 1.0, 0)
        pb = os.path.join(tmp, "bypassed_rw.npz")
        np.savez(pb, rc=rc46, window=win46, centers=centers46, kappas=np.full(46, 100.0), dE=np.zeros(len(rc46)),
                 integrity_gate_bypassed=np.array(True), ensemble=np.array("diagnostic"), run_id=np.array("x"))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            reweight.main([pb, "--bootstrap", "0"])
        ok &= check("reweight.py prints the bypass banner too", float("integrity gate bypassed" in buf.getvalue()), 1.0, 0)

    print("ALL PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
