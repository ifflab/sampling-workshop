#!/usr/bin/env python3
"""PMF along the reaction coordinate from 1D (rc) and 2D (rc x phi) umbrella windows, by MBAR (#157).

Why: in w15-w18 the C1-C2-O3-C4 torsion phi has its own barrier (#156), so 1D windows in rc do
not equilibrate between the planar (P) and chair (G) branches. #157 adds windows restrained in
both rc and phi. This script pools every window, 1D and 2D, and returns F(rc) with phi
integrated out, plus F(rc, phi) for inspection.

Bias of state k, in kcal/mol:
    u_k(rc, phi) = 0.5 * kappa_k * (rc - c_k)^2 + phi_term_k(phi)
    phi_term_k   = 0                                    for a 1D window (phi centre NaN)
                 = PHI_PREF * k_phi_k * dphi(phi, p_k)^2 otherwise
dphi is the periodic difference in degrees, in [-180, 180). PHI_PREF is 1.0 for the form
k_phi * dphi^2 written in #157 and 0.5 for 0.5 * k_phi * dphi^2 (--phi-form). It must match
the restraint used in the MD. The rc term uses the same convention as pmf.py.

Input: one or more .npz files, each with
    rc          (N,)  A
    phi         (N,)  C1-C2-O3-C4 in degrees (required in every file; 1D runs log it too)
    window      (N,)  window index within the file (0..W-1)
    centers     (W,)  rc centres, A
    kappas      (W,)  kcal/mol/A^2 (scalar is broadcast), as in pmf.py
    phi_centers (W,)  degrees; NaN (or the array absent) for a 1D window
    k_phi       (W,)  kcal/mol/deg^2 (scalar is broadcast; ignored for 1D windows)
optional:
    time        (N,)  time order within a window (for block bootstrap); file order otherwise
    log_weight  (N,)  extra per-frame log weights, e.g. -beta*(E_DFT - E_ML) for stage E
    temperature ()    K, as in pmf.py
Windows of different files are distinct states even with equal centres.

Mirror symmetry (--mirror, default on): allyl vinyl ether in an achiral solvent has
F(rc, phi) = F(rc, -phi). Every frame is therefore also a sample of the mirrored window
(c_k, -p_k) at (rc, -phi). The mirrored copies are added as their own states (1D windows mirror
onto themselves, which only adds the copy). This is exact under the symmetry and makes +80 and
-80 degree chairs equivalent. A copy always moves with its original in the bootstrap.

Requires numpy and scipy only (no pymbar), like pmf.py.
"""

import argparse
import math
import sys

import numpy as np
from scipy.special import logsumexp

import pmf

KB = pmf.KB
PHI_FORMS = {"full": 1.0, "half": 0.5}


# ---------------------------------------------------------------------------------------- inputs

def periodic_dphi(phi, centre):
    """phi - centre wrapped into [-180, 180) degrees."""
    return (np.asarray(phi, float) - centre + 180.0) % 360.0 - 180.0


def _broadcast(d, key, nwin, default=None):
    if key not in d:
        if default is None:
            raise KeyError(f"input is missing '{key}'")
        return np.full(nwin, default, float)
    return np.broadcast_to(np.asarray(d[key], float), (nwin,)).copy()


def load_states(datasets):
    """Concatenate datasets into one sample list and one state table.

    Returns dict with per-sample arrays rc, phi, state, origin (sample id before mirroring),
    order (time key), log_weight, and per-state arrays c, kappa, p (NaN = 1D), k_phi.
    """
    rc, phi, state, order, logw = [], [], [], [], []
    c, kappa, p, kphi = [], [], [], []
    temps = set()
    for d in datasets:
        n = len(np.asarray(d["rc"]))
        nwin = len(np.atleast_1d(d["centers"]))
        win = np.asarray(d["window"], int)
        if win.min() < 0 or win.max() >= nwin:
            raise ValueError("window index outside 0..W-1")
        if "phi" not in d:
            raise KeyError("input is missing 'phi' (log it for 1D windows too)")
        off = sum(len(x) for x in c)
        rc.append(np.asarray(d["rc"], float))
        phi.append(np.asarray(d["phi"], float))
        state.append(win + off)
        order.append(np.asarray(d["time"], float) if "time" in d else np.arange(n, dtype=float))
        logw.append(np.asarray(d["log_weight"], float) if "log_weight" in d else np.zeros(n))
        c.append(np.atleast_1d(np.asarray(d["centers"], float)))
        kappa.append(_broadcast(d, "kappas", nwin))
        p.append(_broadcast(d, "phi_centers", nwin, default=np.nan))
        kphi.append(_broadcast(d, "k_phi", nwin, default=0.0))
        if "temperature" in d:
            temps.add(float(d["temperature"]))
    if len(temps) > 1:
        raise ValueError(f"inputs were sampled at different temperatures: {sorted(temps)}")
    out = {"rc": np.concatenate(rc), "phi": np.concatenate(phi), "state": np.concatenate(state),
           "order": np.concatenate(order), "log_weight": np.concatenate(logw),
           "c": np.concatenate(c), "kappa": np.concatenate(kappa), "p": np.concatenate(p),
           "k_phi": np.concatenate(kphi), "temperature": temps.pop() if temps else None}
    out["origin"] = np.arange(len(out["rc"]))
    for key in ("rc", "phi", "log_weight"):
        if not np.all(np.isfinite(out[key])):
            raise ValueError(f"non-finite values in '{key}'")
    return out


def mirror(s):
    """Add the phi -> -phi copy of every sample, and a mirrored state for each 2D window with p != 0."""
    nstate = len(s["c"])
    is2d = np.isfinite(s["p"])
    # Mirror state of k: itself for 1D windows and for p in {0, 180}; a new state otherwise.
    self_mirror = np.ones(nstate, bool)
    self_mirror[is2d] = np.isclose(np.abs(periodic_dphi(s["p"][is2d], 0.0)) % 180.0, 0.0)
    new = np.flatnonzero(~self_mirror)
    target = np.arange(nstate)
    target[new] = nstate + np.arange(len(new))
    out = dict(s)
    out["c"] = np.concatenate([s["c"], s["c"][new]])
    out["kappa"] = np.concatenate([s["kappa"], s["kappa"][new]])
    out["p"] = np.concatenate([s["p"], -s["p"][new]])
    out["k_phi"] = np.concatenate([s["k_phi"], s["k_phi"][new]])
    for key in ("rc", "order", "log_weight", "origin"):
        out[key] = np.concatenate([s[key], s[key]])
    out["phi"] = np.concatenate([s["phi"], -s["phi"]])
    out["state"] = np.concatenate([s["state"], target[s["state"]]])
    out["mirrored"] = np.concatenate([np.zeros(len(s["rc"]), bool), np.ones(len(s["rc"]), bool)])
    return out


# ------------------------------------------------------------------------------------------ MBAR

def reduced_bias(s, kT, phi_pref):
    """(K, N) matrix of u_k(x_n) / kT."""
    rc, phi = s["rc"], s["phi"]
    u = 0.5 * s["kappa"][:, None] * (rc[None, :] - s["c"][:, None]) ** 2
    is2d = np.isfinite(s["p"])
    if is2d.any():
        d = periodic_dphi(phi[None, :], s["p"][is2d][:, None])
        u[is2d] += phi_pref * s["k_phi"][is2d][:, None] * d ** 2
    return u / kT


def mbar(u, state, log_weight=None, tol=1e-10, max_iter=10000):
    """MBAR free energies by minimising the convex MBAR objective (L-BFGS), then polishing with
    self-consistent iterations.

    u: (K, N) reduced bias; state: (N,) state that sampled each frame.
    Returns (f (K,) in kT with f[0] = 0, log_w (N,) normalised log weights of the unbiased state
    including log_weight).
    """
    from scipy.optimize import minimize

    K, N = u.shape
    n_k = np.bincount(state, minlength=K).astype(float)
    if np.any(n_k == 0):
        raise pmf.EmptyWindowError("a state has no samples")
    log_n = np.log(n_k)

    def objective(g):
        f = np.concatenate([[0.0], g])
        a = log_n[:, None] + f[:, None] - u
        log_den = logsumexp(a, axis=0)
        val = log_den.sum() - n_k @ f
        grad = np.exp(a - log_den[None, :]).sum(axis=1) - n_k
        return val / N, grad[1:] / N

    # Start from the per-state mean bias (exact for non-overlapping states up to a constant).
    g0 = np.array([logsumexp(-u[k, state == k]) - log_n[k] for k in range(K)])
    g0 = -(g0 - g0[0])
    res = minimize(objective, g0[1:], jac=True, method="L-BFGS-B",
                   options={"maxiter": 20000, "gtol": 1e-12, "ftol": 1e-15})
    f = np.concatenate([[0.0], res.x])
    for _ in range(max_iter):
        log_den = logsumexp(log_n[:, None] + f[:, None] - u, axis=0)
        f_new = -logsumexp(-u - log_den[None, :], axis=1)
        f_new -= f_new[0]
        if np.max(np.abs(f_new - f)) < tol:
            f = f_new
            break
        f = f_new
    else:
        raise RuntimeError("MBAR did not converge")
    log_den = logsumexp(log_n[:, None] + f[:, None] - u, axis=0)
    log_w = -log_den + (0.0 if log_weight is None else np.asarray(log_weight, float))
    log_w -= logsumexp(log_w)
    return f, log_w


def overlap_matrix(u, state, f):
    """MBAR overlap O_ij = sum_n W_ni W_nj N_j; rows sum to 1."""
    K = u.shape[0]
    n_k = np.bincount(state, minlength=K).astype(float)
    log_den = logsumexp(np.log(n_k)[:, None] + f[:, None] - u, axis=0)
    W = np.exp(f[:, None] - u - log_den[None, :])                          # (K, N), columns: W_n.
    return W @ (W.T * n_k[None, :])


def phi_neighbour_overlap(O, s):
    """Smallest overlap between adjacent distinct phi centres at each rc centre.

    Duplicate phi centres (for example, replicas from separate datasets) are
    grouped together. Report the weakest pairwise overlap between adjacent
    groups so that duplicate centres cannot hide a poorly connected pair.
    """
    is2d = np.flatnonzero(np.isfinite(s["p"]))
    worst = {}
    for c in np.unique(np.round(s["c"][is2d], 6)):
        ks = is2d[np.isclose(s["c"][is2d], c, atol=1e-6, rtol=0.0)]
        phi_centres = np.unique(np.round(s["p"][ks], 6))
        groups = [ks[np.isclose(s["p"][ks], p, atol=1e-6, rtol=0.0)] for p in phi_centres]
        for pa, pb, left, right in zip(phi_centres[:-1], phi_centres[1:], groups[:-1], groups[1:]):
            value = min(min(O[a, b], O[b, a]) for a in left for b in right)
            worst[(float(c), float(pa), float(pb))] = float(value)
    return worst

# ------------------------------------------------------------------------------------- profiles

def profile_1d(rc, log_w, kT, edges):
    """F(rc) in kcal/mol (min 0; empty bins inf) from normalised log weights."""
    idx = np.digitize(rc, edges) - 1
    nb = len(edges) - 1
    ok = (idx >= 0) & (idx < nb)
    logp = np.full(nb, -np.inf)
    for b in np.unique(idx[ok]):
        logp[b] = logsumexp(log_w[ok & (idx == b)])
    F = -kT * logp
    fin = np.isfinite(F)
    if fin.any():
        F[fin] -= F[fin].min()
    return 0.5 * (edges[:-1] + edges[1:]), F


def profile_2d(rc, phi, log_w, kT, rc_edges, phi_edges):
    """F(rc, phi) in kcal/mol, (n_rc, n_phi), min 0, empty bins inf."""
    i = np.digitize(rc, rc_edges) - 1
    j = np.digitize(phi, phi_edges) - 1
    ni, nj = len(rc_edges) - 1, len(phi_edges) - 1
    ok = (i >= 0) & (i < ni) & (j >= 0) & (j < nj)
    p = np.zeros((ni, nj))
    np.add.at(p, (i[ok], j[ok]), np.exp(log_w[ok] - log_w[ok].max()))
    with np.errstate(divide="ignore"):
        F = -kT * np.log(p)
    fin = np.isfinite(F)
    if fin.any():
        F[fin] -= F[fin].min()
    return F


def solve(s, kT, phi_pref, edges, ts_window):
    u = reduced_bias(s, kT, phi_pref)
    f, log_w = mbar(u, s["state"], s["log_weight"])
    x, F = profile_1d(s["rc"], log_w, kT, edges)
    bar, ts_rc, dg = pmf.barrier(x, F, ts_window)
    return {"u": u, "f": f, "log_w": log_w, "x": x, "F": F, "barrier": bar, "ts_rc": ts_rc, "dg": dg}


# ------------------------------------------------------------------------------------ bootstrap

def block_bootstrap_indices(s, block, rng):
    """Resample contiguous time blocks of original samples within each window; mirrored copies follow.

    Returns indices into s (original + mirrored) arrays.
    """
    orig = ~s.get("mirrored", np.zeros(len(s["rc"]), bool))
    o_idx = np.flatnonzero(orig)
    picks = []
    for k in np.unique(s["state"][o_idx]):
        ix = o_idx[s["state"][o_idx] == k]
        ix = ix[np.argsort(s["order"][ix], kind="stable")]
        n = len(ix)
        L = max(1, min(int(block), n))
        nblk = int(math.ceil(n / L))
        starts = rng.integers(0, n - L + 1, size=nblk)
        picks.append(np.concatenate([ix[a:a + L] for a in starts])[:n])
    pick = np.concatenate(picks)
    if "mirrored" not in s:
        return pick
    # The mirrored copy of original i sits at i + n_orig.
    n_orig = int(orig.sum())
    return np.concatenate([pick, pick + n_orig])


def bootstrap(s, kT, phi_pref, edges, ts_window, n_boot, block, seed):
    rng = np.random.default_rng(seed)
    Fs, bars, n_failed = [], [], 0
    keys = ("rc", "phi", "state", "order", "log_weight", "origin")
    for _ in range(n_boot):
        ix = block_bootstrap_indices(s, block, rng)
        r = {k: s[k][ix] for k in keys}
        r.update({k: s[k] for k in ("c", "kappa", "p", "k_phi")})
        try:
            res = solve(r, kT, phi_pref, edges, ts_window)
        except pmf.EmptyWindowError:
            n_failed += 1
            continue
        Fs.append(res["F"])
        bars.append(res["barrier"])
    Fs = np.array(Fs) if Fs else np.full((0, len(edges) - 1), np.nan)
    Fs[~np.isfinite(Fs)] = np.nan
    bars = np.array(bars, float)
    valid = bars[np.isfinite(bars)]
    with np.errstate(all="ignore"):
        F_err = np.nanstd(Fs, axis=0, ddof=1) if len(Fs) > 1 else np.full(len(edges) - 1, np.nan)
    return {"F_err": F_err, "barrier_err": float(np.std(valid, ddof=1)) if len(valid) > 1 else np.nan,
            "n_valid": int(len(valid)), "n_boot": int(n_boot), "n_failed": n_failed}


# ------------------------------------------------------------------------------------------ CLI

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="MBAR PMF over 1D (rc) and 2D (rc x phi) umbrella windows (#157).")
    p.add_argument("npz", nargs="+")
    p.add_argument("--phi-form", choices=sorted(PHI_FORMS), required=True,
                   help="'full': k_phi*dphi^2 (as written in #157); 'half': 0.5*k_phi*dphi^2. Must match the MD")
    p.add_argument("--no-mirror", action="store_true", help="do not add phi -> -phi copies")
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--range", type=float, nargs=2, default=None, metavar=("LO", "HI"))
    p.add_argument("--bins", type=int, default=None)
    p.add_argument("--phi-bin", type=float, default=10.0, help="degrees, for the F(rc, phi) map")
    p.add_argument("--map", default=None, help="write F(rc, phi) to this .npz")
    p.add_argument("--bootstrap", type=int, default=100)
    p.add_argument("--block", type=int, default=20,
                   help="block length in samples for the bootstrap (cover the slow phi mode)")
    p.add_argument("--min-overlap", type=float, default=0.03,
                   help="acceptance: smallest phi-neighbour MBAR overlap at each rc centre (#157)")
    p.add_argument("--ts-window", type=float, nargs=2, default=pmf.DEFAULT_TS_WINDOW)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    datasets = [pmf.load_npz(path) for path in args.npz]
    s = load_states(datasets)
    try:
        kT = KB * pmf.resolve_temperature(args.temperature,
                                          {} if s["temperature"] is None else {"temperature": s["temperature"]})
    except ValueError as exc:
        sys.exit(f"ERROR: {exc}")
    for d in datasets:
        for line in pmf.provenance_banner(d):
            print(line)
    if not args.no_mirror:
        s = mirror(s)
    phi_pref = PHI_FORMS[args.phi_form]
    edges = pmf.edges_for(s["rc"], args.range, args.bins)
    pmf.warn_outside(s["rc"], edges)
    ts_window = tuple(args.ts_window)
    res = solve(s, kT, phi_pref, edges, ts_window)
    bs = bootstrap(s, kT, phi_pref, edges, ts_window, args.bootstrap, args.block, args.seed)
    print(f"# MBAR over {len(s['c'])} states, {len(s['rc'])} samples "
          f"({'with' if not args.no_mirror else 'without'} phi mirror), phi form '{args.phi_form}'")
    pmf.report(res["x"], res["F"], bs["F_err"], res["barrier"], res["ts_rc"], res["dg"], bs["barrier_err"],
               bs["n_valid"], bs["n_boot"], bs["n_failed"])
    O = overlap_matrix(res["u"], s["state"], res["f"])
    worst = phi_neighbour_overlap(O, s)
    if worst:
        low = {k: v for k, v in worst.items() if v < args.min_overlap}
        print(f"# smallest phi-neighbour overlap: {min(worst.values()):.3f} (acceptance >= {args.min_overlap})")
        for (c, a, b), v in sorted(low.items()):
            print(f"#   LOW overlap {v:.3f} at rc {c:.2f} A between phi {a:.0f} and {b:.0f} deg")
        if low:
            print("# ACCEPTANCE FAILED: phi windows do not overlap; F(rc) links P and G through rc only")
    if args.map:
        phi_edges = np.arange(-180.0, 180.0 + 1e-9, args.phi_bin)
        Fmap = profile_2d(s["rc"], s["phi"], res["log_w"], kT, edges, phi_edges)
        np.savez(args.map, rc_edges=edges, phi_edges=phi_edges, F=Fmap, overlap=O)
    return 0


if __name__ == "__main__":
    sys.exit(main())
