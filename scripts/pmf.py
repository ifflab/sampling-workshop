#!/usr/bin/env python3
"""PMF along the reaction coordinate from harmonic umbrella windows (WHAM).

RC = d(O3-C4) - d(C1-C6) in Angstrom (see README section 1 and issue #4).
Bias in window i: w_i(x) = 0.5 * kappa_i * (x - center_i)^2, with kappa in
kcal/mol/A^2 and energies in kcal/mol.

Optional per-frame weights allow the same solver to be used for reweighted
(e.g. ML/MM -> DFT/MM) ensembles, see reweight.py.

Input: .npz with arrays
    rc       (N,)  RC of every frame, A
    window   (N,)  integer window index of every frame (0..W-1)
    centers  (W,)  window centres, A
    kappas   (W,)  force constants, kcal/mol/A^2 (scalar is broadcast)
Frames are assumed decorrelated; bootstrap errors are underestimated otherwise.

Requires numpy and scipy only.
"""

import argparse
import math
import sys
import warnings

import numpy as np
from scipy.special import logsumexp

KB = 0.0019872041  # kcal / (mol K)
DEFAULT_TS_WINDOW = (-1.0, 0.5)  # A, where the barrier top is searched


class EmptyWindowError(ValueError):
    """A window has no (weighted) sample inside the histogram range."""

def edges_for(rc, rng=None, bins=None, width=0.05):
    """Histogram edges. Without an explicit range, cover every observed rc (the umbrella grid
    comes from rc.json, so a fixed default range would silently drop windows at the ends)."""
    rc = np.asarray(rc, float)
    lo, hi = (float(rc.min()), float(rc.max()) + 1e-6) if rng is None else (float(rng[0]), float(rng[1]))
    n = int(bins) if bins else max(4, int(math.ceil((hi - lo) / width)))
    return make_edges(lo, hi, n)


def warn_outside(rc, edges):
    """Samples outside the histogram are ignored by wham; say so."""
    rc = np.asarray(rc, float)
    n_out = int(np.sum((rc < edges[0]) | (rc >= edges[-1])))
    if n_out:
        sys.stderr.write(f"WARNING: {n_out} of {len(rc)} frames ({100.0 * n_out / len(rc):.1f}%) lie outside "
                         f"the histogram range [{edges[0]:.2f}, {edges[-1]:.2f}] A and are ignored\n")
    return n_out


def make_edges(lo, hi, nbins):
    return np.linspace(lo, hi, nbins + 1)


def wham(rc, window, centers, kappas, kT, edges, weights=None, tol=1e-9, max_iter=200000):
    """Weighted WHAM. Returns (bin centres, F in kcal/mol with min 0, f_i in kT).

    Bins without samples get F = inf. Samples outside `edges` are ignored.
    """
    rc = np.asarray(rc, float)
    window = np.asarray(window, int)
    centers = np.asarray(centers, float)
    nwin = len(centers)
    kappas = np.broadcast_to(np.asarray(kappas, float), (nwin,))
    a = np.ones_like(rc) if weights is None else np.asarray(weights, float)

    xb = 0.5 * (edges[:-1] + edges[1:])
    idx = np.digitize(rc, edges) - 1
    ok = (idx >= 0) & (idx < len(xb))
    n_b = np.bincount(idx[ok], weights=a[ok], minlength=len(xb))
    n_i = np.bincount(window[ok], weights=a[ok], minlength=nwin)
    if np.any(n_i <= 0):
        raise EmptyWindowError("a window has no (weighted) samples inside the histogram range")

    bias = 0.5 * kappas[:, None] * (xb[None, :] - centers[:, None]) ** 2 / kT  # (W, B), in kT
    log_n_i = np.log(n_i)
    with np.errstate(divide="ignore"):
        log_n_b = np.log(n_b)

    f = np.zeros(nwin)
    for _ in range(max_iter):
        log_den = logsumexp(log_n_i[:, None] + f[:, None] - bias, axis=0)
        log_p = log_n_b - log_den
        f_new = -logsumexp(log_p[None, :] - bias, axis=1)
        f_new -= f_new[0]
        if np.max(np.abs(f_new - f)) < tol:
            f = f_new
            break
        f = f_new
    else:
        raise RuntimeError("WHAM did not converge")

    log_den = logsumexp(log_n_i[:, None] + f[:, None] - bias, axis=0)
    log_p = log_n_b - log_den
    log_p -= logsumexp(log_p)
    F = -kT * log_p
    F -= F[np.isfinite(F)].min()
    return xb, F, f


def barrier(x, F, ts_window=DEFAULT_TS_WINDOW):
    """Barrier = F(top inside ts_window) - lowest F to the left of the top.

    Returns (barrier, rc of the top, reaction free energy). The reaction free
    energy is F(lowest to the right of the top) - F(lowest to the left).
    NaN when the profile is not defined there, or when the bins do not span the whole `ts_window`.
    """
    x = np.asarray(x)
    F = np.asarray(F, float)
    fin = np.isfinite(F)
    nan3 = (np.nan, np.nan, np.nan)
    # The histogram must cover the whole TS search interval: with data-following (or explicit)
    # edges, a profile that stops inside the interval would show its last rising bin as the top.
    half = 0.5 * float(np.median(np.diff(x))) if len(x) > 1 else 0.0
    if len(x) < 2 or x[0] - half > ts_window[0] + 1e-9 or x[-1] + half < ts_window[1] - 1e-9:
        return nan3
    m = (x >= ts_window[0]) & (x <= ts_window[1])
    # An unsampled (non-finite) bin inside the TS window means the top is unresolved.
    if not m.any() or not fin[m].all():
        return nan3
    i_ts = np.flatnonzero(m)[np.argmax(F[m])]
    left = np.flatnonzero(fin & (np.arange(len(x)) < i_ts))
    if not left.size:
        return nan3
    i_left = left[np.argmin(F[left])]
    # The path reactant minimum -> top must be fully sampled.
    if not fin[i_left:i_ts + 1].all():
        return nan3
    bar = F[i_ts] - F[i_left]
    right = np.flatnonzero(fin & (np.arange(len(x)) > i_ts))
    dg = np.nan
    if right.size:
        i_right = right[np.argmin(F[right])]
        if fin[i_ts:i_right + 1].all():  # top -> product minimum fully sampled
            dg = F[i_right] - F[i_left]
    return bar, x[i_ts], dg


EDGE_BAND = 0.2      # A, lower edge band [first centre, first centre + band)
EDGE_UPPER = -1.0    # A, the reactant region examined ends here (before the TS)
EDGE_MIN_MARGIN = 0.3  # A, the reactant minimum must be at least this far inside the first centre
EDGE_MIN_VALID = 20  # bootstrap replicates needed before a percentile bound is quoted


def edge_diagnostic(x, F, lower, upper=EDGE_UPPER, band=EDGE_BAND, kT=KB * 300.0):
    """Truncated-basin screen (proposal #42, validation/reactant_coverage): how much higher is the
    density-averaged F of the lowest edge band than the reactant minimum?  Descriptive, not proof
    of conformational coverage. Returns None when the reactant region is not fully sampled."""
    x = np.asarray(x)
    F = np.asarray(F, float)
    # The histogram itself must span the edge band and the reactant interval: bins cropped out by a
    # narrow --range are invisible to the finite-bin check below, and a lone surviving bin would
    # stand in for the whole band.
    half = 0.5 * float(np.median(np.diff(x))) if len(x) > 1 else 0.0
    if len(x) < 2 or x[0] - half > lower + 1e-9 or x[-1] + half < upper - 1e-9:
        return None
    r = (x >= lower) & (x <= upper)
    e = r & (x < lower + band)
    if not r.any() or not e.any() or not np.isfinite(F[r]).all():
        return None
    i = np.flatnonzero(r)[np.argmin(F[r])]
    edge_F = -kT * (logsumexp(-F[e] / kT) - math.log(e.sum()))
    return {"minimum_rc": float(x[i]), "margin": float(x[i] - lower), "rise": float(edge_F - F[i])}


def coverage_verdict(central, rises, kT, min_valid=EDGE_MIN_VALID):
    """Returns (ok, reasons). The screen passes only if the reactant region is sampled, the minimum
    is >= 0.3 A inside the first centre, and the lower end (2.5%) of the 95% bootstrap interval of the edge rise
    exceeds 3 kT. Missing information is unresolved, never a pass."""
    if central is None:
        return False, ["the histogram does not span the lower edge band and the reactant region, "
                       "or that region is not fully sampled"], 0
    reasons = []
    if central["margin"] < EDGE_MIN_MARGIN:
        reasons.append(f"reactant minimum at {central['minimum_rc']:.2f} A is only {central['margin']:.2f} A "
                       f"inside the first centre (need >= {EDGE_MIN_MARGIN})")
    rises = np.asarray(rises, float)
    rises = rises[np.isfinite(rises)]
    n_res = int(len(rises))
    if len(rises) < min_valid:
        reasons.append(f"only {len(rises)} bootstrap replicates resolved the edge (need >= {min_valid})")
    else:
        lo = float(np.percentile(rises, 2.5))
        if lo <= 3.0 * kT:
            reasons.append(f"edge rise {central['rise']:.2f} kcal/mol, lower bound of the 2.5-97.5% interval {lo:.2f} <= 3 kT = {3.0 * kT:.2f}")
    return not reasons, reasons, n_res


def bootstrap(rc, window, centers, kappas, kT, edges, weights=None, n_boot=100,
              seed=0, ts_window=DEFAULT_TS_WINDOW, lower=None):
    """Resample frames within each window. Returns dict with F and barrier errors."""
    rng = np.random.default_rng(seed)
    rc = np.asarray(rc, float)
    window = np.asarray(window, int)
    w = None if weights is None else np.asarray(weights, float)
    per_window = [np.flatnonzero(window == i) for i in range(len(centers))]
    Fs, bars, n_failed, rises = [], [], 0, []
    for _ in range(n_boot):
        pick = np.concatenate([rng.choice(ix, len(ix)) for ix in per_window])
        try:
            x, F, _ = wham(rc[pick], window[pick], centers, kappas, kT, edges,
                           None if w is None else w[pick])
        except EmptyWindowError:
            # A resample can leave a window without any (weighted) sample inside the histogram.
            # It is one invalid replicate (counted), not a failure of the central fit.
            n_failed += 1
            Fs.append(np.full(len(edges) - 1, np.nan))
            bars.append(np.nan)
            rises.append(np.nan)
            continue
        Fs.append(F)
        bars.append(barrier(x, F, ts_window)[0])
        diag = None if lower is None else edge_diagnostic(x, F, lower, kT=kT)
        rises.append(np.nan if diag is None else diag["rise"])
    Fs = np.array(Fs).reshape(int(n_boot), len(edges) - 1)  # (0, nbins) when n_boot == 0
    Fs[~np.isfinite(Fs)] = np.nan
    bars = np.array(bars)
    valid = bars[np.isfinite(bars)]
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # bins hit by < 2 resamples
        F_err = np.nanstd(Fs, axis=0, ddof=1)
    # Resamples with an unresolved barrier are not hidden: n_valid / n_boot is reported.
    barrier_err = float(np.std(valid, ddof=1)) if len(valid) > 1 else np.nan
    return {"F_err": F_err, "barrier_err": barrier_err, "barriers": bars,
            "n_valid": int(len(valid)), "n_boot": int(n_boot), "n_failed": int(n_failed),
            "edge_rises": np.array(rises, float)}


def resolve_temperature(arg, data):
    """Analysis temperature in K.

    The frames keep the distribution they were sampled with, and the files hold no full potential
    energies to reweight in temperature, so a file that records its sampling temperature can only be
    analysed at that temperature: a different --temperature is refused. Files without a stored
    temperature (older inputs) need an explicit --temperature or default to 300 K.
    """
    stored = float(data["temperature"]) if "temperature" in data else None
    if stored is not None and not (math.isfinite(stored) and stored > 0):
        raise ValueError(f"stored sampling temperature {stored} K is not finite and positive")
    if arg is None:
        t = stored if stored is not None else 300.0
    else:
        t = float(arg)
        if not (math.isfinite(t) and t > 0):
            raise ValueError(f"--temperature {arg} is not finite and positive")
        if stored is not None and abs(t - stored) > 1e-9:
            raise ValueError(f"--temperature {t:g} K conflicts with the sampling temperature stored in the "
                             f"input ({stored:g} K); the frames cannot be re-analysed at another temperature")
    return t


def load_npz(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def provenance_banner(d, include_ensemble=True):
    """Lines to print first when the input says it is not a production PMF input: an extraction that
    bypassed the stage D integrity gate (dissociated frames), a failed gate, or a non-production ensemble."""
    lines = []
    if "integrity_gate_bypassed" in d and bool(d["integrity_gate_bypassed"]):
        lines.append("# DIAGNOSTIC, NOT A PRODUCTION RESULT: this input was extracted with the stage D integrity "
                     "gate bypassed (dissociated frames may be present)")
    elif "integrity_gate_passed" in d and not bool(d["integrity_gate_passed"]):
        lines.append("# DIAGNOSTIC, NOT A PRODUCTION RESULT: the stage D integrity gate did not pass for this input")
    if include_ensemble and "ensemble" in d and str(d["ensemble"]) not in ("production",) and not lines:
        lines.append(f"# ensemble: {str(d['ensemble'])} (not a production input)")
    return lines


def print_coverage(tag, verdict, n_boot=None):
    ok, reasons, n_res = verdict
    if ok:
        print(f"# reactant-basin coverage{tag}: screen passed (descriptive; not proof of conformational coverage)")
    else:
        print(f"# reactant-basin coverage{tag}: UNRESOLVED - the barrier may be a lower bound: " + "; ".join(reasons))
    if n_boot is not None:
        print(f"# edge resolved in {n_res}/{n_boot} resamples{tag} (the percentile bound is conditional on these)")


def report(x, F, F_err, bar, ts_rc, dg, bar_err, n_valid=None, n_boot=None, n_failed=0, coverage=None):
    print("# rc[A]  F[kcal/mol]  err[kcal/mol]")
    for xi, fi, ei in zip(x, F, F_err):
        print(f"{xi:8.3f} {fi:10.3f} {ei:10.3f}")
    if np.isnan(bar):
        print("# barrier = UNAVAILABLE: reactant -> TS region has unsampled bins")
    else:
        print(f"# barrier = {bar:.2f} +/- {bar_err:.2f} kcal/mol (top at rc = {ts_rc:.2f} A)")
    if n_valid is not None:
        print(f"# valid bootstrap barriers: {n_valid}/{n_boot}")
        if n_failed:
            print(f"# resamples that left a window without samples in the histogram: {n_failed}/{n_boot}")
    if coverage is not None:
        print_coverage("", coverage, n_boot)
    print(f"# reaction free energy = {dg:.2f} kcal/mol")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="WHAM PMF with bootstrap errors.")
    p.add_argument("npz")
    p.add_argument("--temperature", type=float, default=None,
                   help="K (default: the value stored in the input, else 300)")
    p.add_argument("--range", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                   help="histogram range in A (default: cover all observed rc)")
    p.add_argument("--bins", type=int, default=None, help="number of bins (default: 0.05 A wide)")
    p.add_argument("--bootstrap", type=int, default=100)
    p.add_argument("--ts-window", type=float, nargs=2, default=DEFAULT_TS_WINDOW)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    d = load_npz(args.npz)
    try:
        kT = KB * resolve_temperature(args.temperature, d)
    except ValueError as exc:
        sys.exit(f"ERROR: {exc}")
    for line in provenance_banner(d):
        print(line)
    edges = edges_for(d["rc"], args.range, args.bins)
    warn_outside(d["rc"], edges)
    x, F, _ = wham(d["rc"], d["window"], d["centers"], d["kappas"], kT, edges)
    bar, ts_rc, dg = barrier(x, F, tuple(args.ts_window))
    bs = bootstrap(d["rc"], d["window"], d["centers"], d["kappas"], kT, edges,
                   n_boot=args.bootstrap, seed=args.seed, ts_window=tuple(args.ts_window),
                   lower=float(np.min(d["centers"])))
    verdict = coverage_verdict(edge_diagnostic(x, F, float(np.min(d["centers"])), kT=kT), bs["edge_rises"], kT)
    report(x, F, bs["F_err"], bar, ts_rc, dg, bs["barrier_err"], bs["n_valid"], bs["n_boot"],
           bs["n_failed"], verdict)


if __name__ == "__main__":
    sys.exit(main())
