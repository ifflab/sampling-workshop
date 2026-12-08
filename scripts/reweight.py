#!/usr/bin/env python3
"""Reweight ML/MM umbrella windows to DFT/MM (exponential averaging + weighted WHAM).

Per frame, dE = E(DFT/MM) - E(ML/MM) in kcal/mol, evaluated on frames that were
sampled with ML/MM in umbrella window i. Two outputs:

1. Per window: dF_i = -kT ln < exp(-dE/kT) >_i with a bootstrap error, the
   effective sample size ESS = (sum a)^2 / sum a^2, a = exp(-dE/kT), and n90 (frames
   carrying 90% of the weight). A small ESS/N means the DFT/MM and ML/MM ensembles
   barely overlap there. Windows without labelled frames are flagged EMPTY and
   dropped from the PMF.
2. The DFT/MM PMF: weighted WHAM with frame weights a = exp(-(dE - min dE)/kT)
   (one global constant, so windows keep their relative normalisation), then the
   barrier with a bootstrap error, next to the ML/MM barrier.

Input .npz: same arrays as pmf.py plus
    dE  (N,)  E(DFT/MM) - E(ML/MM), kcal/mol (1 Eh = 627.5094740631 kcal/mol)
Frames are assumed decorrelated.

Requires numpy and scipy only.
"""

import argparse
import sys

import numpy as np
from scipy.special import logsumexp

import pmf

HARTREE_TO_KCAL = 627.5094740631


def exp_average(dE, kT):
    """-kT ln < exp(-dE/kT) >, the effective sample size and n90.

    n90 = smallest number of frames that carry 90% of the total weight (a small n90
    means the estimate rests on a few frames). Returns NaNs for an empty window.
    """
    dE = np.asarray(dE, float)
    if dE.size == 0:
        return np.nan, np.nan, np.nan
    log_a = -dE / kT
    dF = -kT * (logsumexp(log_a) - np.log(len(dE)))
    ess = np.exp(2 * logsumexp(log_a) - logsumexp(2 * log_a))
    a = np.sort(np.exp(log_a - log_a.max()))[::-1]
    n90 = int(np.searchsorted(np.cumsum(a) / a.sum(), 0.9) + 1)
    return dF, ess, n90


def window_corrections(dE, window, nwin, kT, n_boot=100, seed=0):
    """Per-window dF, bootstrap error, ESS, n90 and N. Returns an (nwin, 5) array.

    Windows without labelled frames (e.g. failed jobs) give NaN rows with N = 0.
    """
    rng = np.random.default_rng(seed)
    dE = np.asarray(dE, float)
    window = np.asarray(window, int)
    out = np.full((nwin, 5), np.nan)
    out[:, 4] = 0
    for i in range(nwin):
        e = dE[window == i]
        if e.size == 0:
            continue
        dF, ess, n90 = exp_average(e, kT)
        boots = [exp_average(rng.choice(e, len(e)), kT)[0] for _ in range(n_boot)]
        out[i] = (dF, np.std(boots, ddof=1) if len(e) > 1 else np.nan, ess, n90, len(e))
    return out


def drop_empty_windows(window, centers, kappas):
    """Remove windows without frames and renumber, so pmf.wham can run. Returns
    (new window ids, centers, kappas, indices of the windows kept)."""
    window = np.asarray(window, int)
    centers = np.asarray(centers, float)
    kappas = np.broadcast_to(np.asarray(kappas, float), centers.shape)
    keep = np.flatnonzero(np.bincount(window, minlength=len(centers)) > 0)
    remap = np.full(len(centers), -1)
    remap[keep] = np.arange(len(keep))
    return remap[window], centers[keep], kappas[keep], keep


def frame_weights(dE, kT):
    dE = np.asarray(dE, float)
    return np.exp(-(dE - dE.min()) / kT)


def _with_missing(verdict, lowest_missing, planned_lower):
    """A planned lowest window without labelled frames makes the coverage screen UNRESOLVED."""
    ok, reasons, n_res = verdict
    if lowest_missing:
        return False, [f"the planned lowest window (centre {planned_lower:.2f} A) has no labelled frames"] + reasons, n_res
    return ok, reasons, n_res


def reweighted_pmf(rc, window, centers, kappas, dE, kT, edges, n_boot=100, seed=0,
                   ts_window=pmf.DEFAULT_TS_WINDOW):
    """ML/MM and DFT/MM PMFs and barriers. Returns a dict."""
    planned_lower = float(np.min(centers))  # the grid's lowest centre, before empty windows are dropped
    window, centers, kappas, _ = drop_empty_windows(window, centers, kappas)
    w = frame_weights(dE, kT)
    x, F_ml, _ = pmf.wham(rc, window, centers, kappas, kT, edges)
    _, F_dft, _ = pmf.wham(rc, window, centers, kappas, kT, edges, weights=w)
    lower = planned_lower  # judged against the planned grid, not the first populated window
    lowest_missing = float(np.min(centers)) > planned_lower + 1e-9
    bs_ml = pmf.bootstrap(rc, window, centers, kappas, kT, edges, None, n_boot, seed, ts_window, lower)
    bs_dft = pmf.bootstrap(rc, window, centers, kappas, kT, edges, w, n_boot, seed, ts_window, lower)
    return {
        "x": x, "F_ml": F_ml, "F_dft": F_dft,
        "F_ml_err": bs_ml["F_err"], "F_dft_err": bs_dft["F_err"],
        "barrier_ml": pmf.barrier(x, F_ml, ts_window)[0], "barrier_ml_err": bs_ml["barrier_err"],
        "barrier_dft": pmf.barrier(x, F_dft, ts_window)[0], "barrier_dft_err": bs_dft["barrier_err"],
        "n_valid_ml": bs_ml["n_valid"], "n_valid_dft": bs_dft["n_valid"], "n_boot": n_boot,
        "n_failed_ml": bs_ml["n_failed"], "n_failed_dft": bs_dft["n_failed"],
        "coverage_ml": _with_missing(pmf.coverage_verdict(pmf.edge_diagnostic(x, F_ml, lower, kT=kT), bs_ml["edge_rises"], kT),
                                     lowest_missing, planned_lower),
        "coverage_dft": _with_missing(pmf.coverage_verdict(pmf.edge_diagnostic(x, F_dft, lower, kT=kT), bs_dft["edge_rises"], kT),
                                      lowest_missing, planned_lower),
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Reweight ML/MM umbrella windows to DFT/MM.")
    p.add_argument("npz")
    p.add_argument("--temperature", type=float, default=None,
                   help="K (default: the value stored in the input, else 300)")
    p.add_argument("--range", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                   help="histogram range in A (default: cover all observed rc)")
    p.add_argument("--bins", type=int, default=None, help="number of bins (default: 0.05 A wide)")
    p.add_argument("--bootstrap", type=int, default=100)
    p.add_argument("--ts-window", type=float, nargs=2, default=pmf.DEFAULT_TS_WINDOW)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-ess-fraction", type=float, default=0.1,
                   help="flag windows with ESS/N below this (default 0.1)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    d = pmf.load_npz(args.npz)
    try:
        kT = pmf.KB * pmf.resolve_temperature(args.temperature, d)
    except ValueError as exc:
        sys.exit(f"ERROR: {exc}")
    nwin = len(d["centers"])
    edges = pmf.edges_for(d["rc"], args.range, args.bins)
    pmf.warn_outside(d["rc"], edges)

    if "ensemble" in d:
        print(f"# ensemble: {d['ensemble']} (run {d['run_id'] or 'none'})"
              + ("  -- DIAGNOSTIC, NOT A PRODUCTION BARRIER" if str(d["ensemble"]) != "production" else ""))
    for line in pmf.provenance_banner(d, include_ensemble=False):
        print(line)
    print("# window  center[A]  dF[kcal/mol]  err   ESS   n90   N   flag")
    for i, (dF, err, ess, n90, n) in enumerate(window_corrections(
            d["dE"], d["window"], nwin, kT, args.bootstrap, args.seed)):
        if n == 0:
            print(f"{i:4d} {d['centers'][i]:9.3f}   no labelled frames  EMPTY")
            continue
        flag = "LOW-OVERLAP" if ess / n < args.min_ess_fraction else ""
        print(f"{i:4d} {d['centers'][i]:9.3f} {dF:10.3f} {err:7.3f} {ess:7.1f} {int(n90):5d} {int(n):5d}  {flag}")

    r = reweighted_pmf(d["rc"], d["window"], d["centers"], d["kappas"], d["dE"], kT, edges,
                       args.bootstrap, args.seed, tuple(args.ts_window))
    print("\n# rc[A]  F_ML/MM  err  F_DFT/MM  err   (kcal/mol)")
    for row in zip(r["x"], r["F_ml"], r["F_ml_err"], r["F_dft"], r["F_dft_err"]):
        print("{:8.3f} {:9.3f} {:6.3f} {:9.3f} {:6.3f}".format(*row))
    for tag, key in (("ML/MM ", "ml"), ("DFT/MM", "dft")):
        b = r[f"barrier_{key}"]
        if np.isnan(b):
            print(f"\n# barrier {tag} = UNAVAILABLE: reactant -> TS region has unsampled bins")
        else:
            print(f"\n# barrier {tag} = {b:.2f} +/- {r[f'barrier_{key}_err']:.2f} kcal/mol")
        print(f"# valid bootstrap barriers {tag}: {r[f'n_valid_{key}']}/{r['n_boot']}")
        if r[f"n_failed_{key}"]:
            print(f"# resamples that left a window without samples in the histogram {tag}: "
                  f"{r[f'n_failed_{key}']}/{r['n_boot']}")
        pmf.print_coverage(f" {tag}", r[f"coverage_{key}"], r["n_boot"])


if __name__ == "__main__":
    sys.exit(main())
