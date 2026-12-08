#!/usr/bin/env python3
"""Reweight ML/MM umbrella windows to DFT/MM (exponential averaging + weighted WHAM).

Per frame, dE = E(DFT/MM) - E(ML/MM) in kcal/mol, evaluated on frames that were
sampled with ML/MM in umbrella window i. Two outputs:

1. Per window: dF_i = -kT ln < exp(-dE/kT) >_i with a bootstrap error and the
   effective sample size ESS = (sum a)^2 / sum a^2, a = exp(-dE/kT).
   A small ESS/N means the DFT/MM and ML/MM ensembles barely overlap there.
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
    """-kT ln < exp(-dE/kT) > and the effective sample size."""
    dE = np.asarray(dE, float)
    log_a = -dE / kT
    dF = -kT * (logsumexp(log_a) - np.log(len(dE)))
    ess = np.exp(2 * logsumexp(log_a) - logsumexp(2 * log_a))
    return dF, ess


def window_corrections(dE, window, nwin, kT, n_boot=100, seed=0):
    """Per-window dF, bootstrap error, ESS and N. Returns an (nwin, 4) array."""
    rng = np.random.default_rng(seed)
    dE = np.asarray(dE, float)
    window = np.asarray(window, int)
    out = np.zeros((nwin, 4))
    for i in range(nwin):
        e = dE[window == i]
        dF, ess = exp_average(e, kT)
        boots = [exp_average(rng.choice(e, len(e)), kT)[0] for _ in range(n_boot)]
        out[i] = (dF, np.std(boots, ddof=1), ess, len(e))
    return out


def frame_weights(dE, kT):
    dE = np.asarray(dE, float)
    return np.exp(-(dE - dE.min()) / kT)


def reweighted_pmf(rc, window, centers, kappas, dE, kT, edges, n_boot=100, seed=0,
                   ts_window=pmf.DEFAULT_TS_WINDOW):
    """ML/MM and DFT/MM PMFs and barriers. Returns a dict."""
    w = frame_weights(dE, kT)
    x, F_ml, _ = pmf.wham(rc, window, centers, kappas, kT, edges)
    _, F_dft, _ = pmf.wham(rc, window, centers, kappas, kT, edges, weights=w)
    bs_ml = pmf.bootstrap(rc, window, centers, kappas, kT, edges, None, n_boot, seed, ts_window)
    bs_dft = pmf.bootstrap(rc, window, centers, kappas, kT, edges, w, n_boot, seed, ts_window)
    return {
        "x": x, "F_ml": F_ml, "F_dft": F_dft,
        "F_ml_err": bs_ml["F_err"], "F_dft_err": bs_dft["F_err"],
        "barrier_ml": pmf.barrier(x, F_ml, ts_window)[0], "barrier_ml_err": bs_ml["barrier_err"],
        "barrier_dft": pmf.barrier(x, F_dft, ts_window)[0], "barrier_dft_err": bs_dft["barrier_err"],
        "n_valid_ml": bs_ml["n_valid"], "n_valid_dft": bs_dft["n_valid"], "n_boot": n_boot,
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Reweight ML/MM umbrella windows to DFT/MM.")
    p.add_argument("npz")
    p.add_argument("--temperature", type=float, default=300.0, help="K (default 300)")
    p.add_argument("--range", type=float, nargs=2, default=(-2.2, 1.8), metavar=("LO", "HI"))
    p.add_argument("--bins", type=int, default=80)
    p.add_argument("--bootstrap", type=int, default=100)
    p.add_argument("--ts-window", type=float, nargs=2, default=pmf.DEFAULT_TS_WINDOW)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-ess-fraction", type=float, default=0.1,
                   help="flag windows with ESS/N below this (default 0.1)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    d = pmf.load_npz(args.npz)
    kT = pmf.KB * args.temperature
    nwin = len(d["centers"])
    edges = pmf.make_edges(*args.range, args.bins)

    print("# window  center[A]  dF[kcal/mol]  err   ESS   N   flag")
    for i, (dF, err, ess, n) in enumerate(window_corrections(
            d["dE"], d["window"], nwin, kT, args.bootstrap, args.seed)):
        flag = "LOW-OVERLAP" if ess / n < args.min_ess_fraction else ""
        print(f"{i:4d} {d['centers'][i]:9.3f} {dF:10.3f} {err:7.3f} {ess:7.1f} {int(n):5d}  {flag}")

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


if __name__ == "__main__":
    sys.exit(main())
