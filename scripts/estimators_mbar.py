#!/usr/bin/env python3
"""Per-bin DFT/MM corrections on the 2D-MBAR ensemble (#166).

Input 1: scripts/mbar_inputs.py output .npz. Input 2: labels .npz with
window (the exact mbar_inputs.labels string), time (global MD step), and dE
(DFT/MM - ML/MM, kcal/mol). Optional rc and phi are checked against matched
MBAR frames. Bootstrap errors are whole-window and conditional on the fitted
full-data MBAR weights; MBAR is not refitted in each label bootstrap.
"""
import argparse
import sys
import numpy as np
from scipy.special import logsumexp
import pmf
import pmf_mbar


def align_labels(mbar_data, label_data):
    """Match each label by its unique window-name and global-step key."""
    for key in ("window", "time", "dE"):
        if key not in label_data:
            raise KeyError(f"label input is missing {key!r}")
    states = np.asarray(mbar_data["window"], int)
    times = np.asarray(mbar_data["time"], np.int64)
    names = np.asarray(mbar_data["labels"]).astype(str)[states]
    lookup = {}
    for i, key in enumerate(zip(names, times)):
        if key in lookup:
            raise ValueError(f"duplicate MBAR frame key {key}")
        lookup[key] = i
    keys = list(zip(np.asarray(label_data["window"]).astype(str),
                    np.asarray(label_data["time"], np.int64)))
    if len(set(keys)) != len(keys):
        raise ValueError("label input contains duplicate (window, time) keys")
    missing = [key for key in keys if key not in lookup]
    if missing:
        raise ValueError(f"{len(missing)} labelled frames do not match MBAR input; first is {missing[0]}")
    ix = np.array([lookup[key] for key in keys], int)
    for key in ("rc", "phi"):
        if key in label_data and not np.allclose(np.asarray(label_data[key], float),
                np.asarray(mbar_data[key], float)[ix], atol=1e-6, rtol=0):
            raise ValueError(f"label {key} does not match its MBAR frame")
    dE = np.asarray(label_data["dE"], float)
    if dE.shape != ix.shape or not np.all(np.isfinite(dE)):
        raise ValueError("dE must be one finite value per matched frame")
    return ix


def statistical_inefficiency(values):
    """Initial-positive-sequence g estimate for one time-ordered dE series."""
    x = np.asarray(values, float)
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("time series must be a finite 1D array")
    n = len(x)
    if n < 3:
        return 1.0
    x = x - x.mean()
    var = np.dot(x, x) / n
    if var <= np.finfo(float).eps:
        return 1.0
    acov = np.correlate(x, x, mode="full")[n - 1:] / np.arange(n, 0, -1)
    rho = acov / acov[0]
    g = 1.0
    for lag in range(1, n):
        if rho[lag] <= 0:
            break
        g += 2.0 * rho[lag] * (1.0 - lag / n)
    return max(1.0, float(g))


def _one_estimate(dE, logw, g, kT):
    """Exponential/cumulant corrections and correlation-adjusted Kish ESS."""
    beta = 1.0 / kT
    dE, logw, g = np.asarray(dE, float), np.asarray(logw, float), np.asarray(g, float)
    if not len(dE):
        return (np.nan,) * 6
    log_den = logsumexp(logw)
    exp_corr = -kT * (logsumexp(logw - beta * dE) - log_den)
    p = np.exp(logw - log_den)
    mean = float(np.dot(p, dE))
    var = float(np.dot(p, (dE - mean) ** 2))
    cumulant = mean - 0.5 * beta * var
    log_count = -np.log(g)
    log_importance = logw - beta * dE
    ess = float(np.exp(2 * logsumexp(log_importance + log_count)
                       - logsumexp(2 * log_importance + log_count)))
    return exp_corr, cumulant, ess, mean, var, float(len(dE))


def per_bin(rc, dE, log_mbar, window, time, edges, kT, n_boot=200, seed=0):
    """Compare label-only and MBAR-weighted corrections; bootstrap whole windows."""
    rc, dE = np.asarray(rc, float), np.asarray(dE, float)
    log_mbar, window = np.asarray(log_mbar, float), np.asarray(window).astype(str)
    time, edges = np.asarray(time, np.int64), np.asarray(edges, float)
    if not (rc.shape == dE.shape == log_mbar.shape == window.shape == time.shape):
        raise ValueError("per-label arrays must have identical 1D shapes")
    if not np.all(np.isfinite(rc)) or not np.all(np.isfinite(log_mbar)):
        raise ValueError("rc and MBAR log weights must be finite")
    g_by_window = {}
    for name in np.unique(window):
        ix = np.flatnonzero(window == name)
        ix = ix[np.argsort(time[ix], kind="stable")]
        g_by_window[name] = statistical_inefficiency(dE[ix])
    g = np.array([g_by_window[name] for name in window])
    bins = np.digitize(rc, edges) - 1
    rng = np.random.default_rng(seed)
    unique = np.unique(window)
    rows = []
    for b in range(len(edges) - 1):
        ix = np.flatnonzero(bins == b)
        if not len(ix):
            continue
        raw = _one_estimate(dE[ix], np.zeros(len(ix)), g[ix], kT)
        mb = _one_estimate(dE[ix], log_mbar[ix], g[ix], kT)
        diffs = []
        for _ in range(int(n_boot)):
            draw = rng.choice(unique, size=len(unique), replace=True)
            mult = {name: int(np.sum(draw == name)) for name in unique}
            pick = np.array([j for j in ix if mult[window[j]] > 0], int)
            if not len(pick):
                continue
            extra = np.log(np.array([mult[window[j]] for j in pick], float))
            r = _one_estimate(dE[pick], extra, g[pick], kT)[0]
            m = _one_estimate(dE[pick], log_mbar[pick] + extra, g[pick], kT)[0]
            if np.isfinite(r) and np.isfinite(m):
                diffs.append(m - r)
        sd = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else np.nan
        rows.append({"rc": 0.5 * (edges[b] + edges[b + 1]), "n": len(ix),
                     "g_max": float(max(g[ix])), "raw_exp": raw[0], "raw_cumulant": raw[1],
                     "raw_ess": raw[2], "mbar_exp": mb[0], "mbar_cumulant": mb[1],
                     "mbar_ess": mb[2], "difference": mb[0] - raw[0], "sd": sd,
                     "bootstrap_valid": len(diffs)})
    return rows, g_by_window


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mbar_input", help="scripts/mbar_inputs.py output .npz")
    ap.add_argument("labels", help="matched label .npz with window, time, and dE")
    ap.add_argument("--phi-form", choices=sorted(pmf_mbar.PHI_FORMS), default="full")
    ap.add_argument("--bin-width", type=float, default=0.1)
    ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    md, ld = pmf.load_npz(args.mbar_input), pmf.load_npz(args.labels)
    ix = align_labels(md, ld)
    temperature = pmf.resolve_temperature(None, md)
    kT = pmf.KB * temperature
    states = pmf_mbar.load_states([md])
    u = pmf_mbar.reduced_bias(states, kT, pmf_mbar.PHI_FORMS[args.phi_form])
    _, logw = pmf_mbar.mbar(u, states["state"])
    edges = pmf.edges_for(md["rc"], width=args.bin_width)
    all_names = np.asarray(md["labels"]).astype(str)
    names = all_names[np.asarray(md["window"], int)[ix]]
    rows, gs = per_bin(np.asarray(md["rc"])[ix], ld["dE"], logw[ix], names,
                       np.asarray(md["time"])[ix], edges, kT, args.bootstrap, args.seed)
    print(f"# T={temperature:g} K; phi form={args.phi_form}; labels={len(ix)}; "
          "whole-window bootstrap conditional on the fitted MBAR weights")
    for name in sorted(gs):
        print(f"# g {name}: {gs[name]:.3f}")
    print("# rc[A] n gmax exp_raw cum_raw ESS_raw exp_MBAR cum_MBAR ESS_MBAR "
          "MBAR-minus-raw +/- bootstrap_SD valid")
    for r in rows:
        print(f"{r['rc']:7.3f} {r['n']:4d} {r['g_max']:5.2f} {r['raw_exp']:9.3f} "
              f"{r['raw_cumulant']:8.3f} {r['raw_ess']:7.1f} {r['mbar_exp']:9.3f} "
              f"{r['mbar_cumulant']:9.3f} {r['mbar_ess']:7.1f} {r['difference']:+9.3f} "
              f"{r['sd']:9.3f} {r['bootstrap_valid']:5d}")
    if not rows:
        sys.exit("ERROR: no labelled frames fall inside the rc histogram bins")


if __name__ == "__main__":
    main()
