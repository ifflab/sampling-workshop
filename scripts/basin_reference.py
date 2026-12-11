#!/usr/bin/env python3
"""Normalized reactant-basin references for piecewise-constant PMF densities (#162).

Energies are kcal/mol and coordinates/reference lengths are Angstrom. Missing
support is an error, never a zero-probability interpolation. No sampling or
production Hamiltonian is changed. The public integration functions also accept
future MBAR profiles with explicit histogram edges.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.special import logsumexp

import pmf
import reweight

METHODS = ("ML", "cumulant2", "bin_exp", "weighted_wham")
PRIMARY = (-4.3, -1.5)
TS = (-0.8, 0.5)
INTERVALS = [(lo, hi) for lo in (-4.4, -4.3, -4.1, -3.9)
             for hi in (-2.0, -1.8, -1.5)]


def interval_widths(edges, bounds):
    edges = np.asarray(edges, float)
    lo, hi = bounds
    if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
            or np.any(np.diff(edges) <= 0) or not lo < hi
            or edges[0] > lo + 1e-10 or edges[-1] < hi - 1e-10):
        raise ValueError("interval outside valid histogram support")
    return np.maximum(0., np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo))


def basin_free_energy(edges, F, bounds, kT, reference_length=1.):
    if kT <= 0 or reference_length <= 0:
        raise ValueError("positive temperature and reference length required")
    F = np.asarray(F, float)
    widths = interval_widths(edges, bounds)
    use = widths > 1e-12
    if F.shape != widths.shape or not np.isfinite(F[use]).all():
        raise ValueError("reactant interval has missing bins")
    return float(-kT * logsumexp(-F[use] / kT + np.log(widths[use] / reference_length)))


def reference_metrics(edges, F, bounds=PRIMARY, kT=pmf.KB * 300,
                      reference_length=1., ts_bounds=TS):
    """B_min, B_basin, their difference, F_R, effective width, TS coordinate.

Require every bin between the basin lower bound and TS search upper bound to
be finite. The TS maximum uses bin centres, matching pmf.barrier's convention.
"""
    F = np.asarray(F, float)
    x = (edges[:-1] + edges[1:]) / 2
    path = interval_widths(edges, (bounds[0], ts_bounds[1])) > 1e-12
    if bounds[1] >= ts_bounds[0] or not np.isfinite(F[path]).all():
        raise ValueError("missing path bins or overlapping reactant/TS ranges")
    use = interval_widths(edges, bounds) > 1e-12
    ts = (x >= ts_bounds[0]) & (x <= ts_bounds[1])
    if not ts.any():
        raise ValueError("empty TS search")
    top = np.flatnonzero(ts)[np.argmax(F[ts])]
    fmin = float(F[use].min())
    fr = basin_free_energy(edges, F, bounds, kT, reference_length)
    bmin, bbasin = float(F[top] - fmin), float(F[top] - fr)
    return np.array([bmin, bbasin, bbasin - bmin, fr,
                     reference_length * np.exp((fmin - fr) / kT), x[top]])


class HistogramWham:
    """Newton solution of the same histogram WHAM likelihood as pmf.wham.

Counts can be weighted exactly as in the repository's historical estimator.
This accelerates replay; it does not validate that estimator as physical FEP.
The gradient and histogram fixed-point residual must both converge.
"""
    def __init__(self, centers, kappas, edges, kT):
        self.x = (edges[:-1] + edges[1:]) / 2
        self.bias = .5 * np.asarray(kappas)[:, None] * (self.x - np.asarray(centers)[:, None])**2 / kT
        self.kT = kT

    def fit(self, nb, ni, initial=None):
        if np.any(ni <= 0) or nb.sum() <= 0:
            raise ValueError("empty WHAM state")
        counts, totals = nb / nb.sum(), ni / ni.sum()
        log_ni = np.log(totals)
        f = np.zeros(len(ni)) if initial is None else initial.copy()
        f -= f[0]

        def evaluate(z, hessian=False):
            loga = log_ni[:, None] + z[:, None] - self.bias
            den = logsumexp(loga, axis=0)
            p = np.exp(loga - den)
            mass = p @ counts
            g = mass - totals
            obj = float(counts @ den - totals @ z)
            h = np.diag(mass) - (p * counts) @ p.T if hessian else None
            return obj, g, h, den

        for _ in range(150):
            obj, g, h, den = evaluate(f, True)
            with np.errstate(divide="ignore"):
                logp = np.log(counts) - den
            fixed = -logsumexp(logp[None, :] - self.bias, axis=1)
            fixed -= fixed[0]
            residual = float(np.max(np.abs(fixed - f)))
            if residual < 2e-9:
                logp -= logsumexp(logp)
                F = -self.kT * logp
                F -= F[np.isfinite(F)].min()
                return F, f, residual
            direction = solve(h[1:, 1:], -g[1:], assume_a="sym")
            if not np.isfinite(direction).all():
                raise RuntimeError("nonfinite Newton step")
            step = min(1., 20. / max(20., float(np.max(np.abs(direction)))))
            descent = float(g[1:] @ direction)
            for _ in range(40):
                trial = f.copy()
                trial[1:] += step * direction
                new_obj = evaluate(trial)[0]
                if new_obj <= obj + 1e-4 * step * descent + 2e-14:
                    f = trial
                    break
                step *= .5
            else:
                raise RuntimeError("WHAM line search failed")
        raise RuntimeError(f"WHAM failed to converge; residual={residual}")


def load_inputs(root, paths):
    datasets = [dict(np.load(root / p, allow_pickle=False)) for p in paths]
    temperatures = [float(d["temperature"]) for d in datasets]
    if not np.allclose(temperatures, temperatures[0]):
        raise ValueError("mixed temperatures")
    for key in ("phase", "mace_model_sha256", "level", "ensemble"):
        values = {str(d[key]) for d in datasets if key in d}
        if len(values) > 1:
            raise ValueError(f"mixed {key}")
    states, rc, de, windows, groups = [], [], [], [], []
    offset = 0
    for d in datasets:
        local = []
        for c, k in zip(d["centers"], np.broadcast_to(d["kappas"], d["centers"].shape)):
            key = (float(c), float(k))
            if key not in states:
                states.append(key)
            local.append(states.index(key))
        n = len(d["rc"])
        rc.append(d["rc"]); de.append(d["dE"])
        windows.append(np.asarray(local)[d["window"]])
        # Preserve replica, source trajectory and window strata in pooled draws.
        source = d.get("source_id", np.full(n, "unknown"))
        keys = np.array([f"{s}|{w}" for s, w in zip(source, d["window"])])
        groups.extend(offset + np.flatnonzero(keys == key) for key in np.unique(keys))
        offset += n
    rc, de, window = np.concatenate(rc), np.concatenate(de), np.concatenate(windows)
    centers, kappas = np.array(states).T
    window, centers, kappas, _ = reweight.drop_empty_windows(window, centers, kappas)
    return rc, de, window, centers, kappas, groups, pmf.KB * temperatures[0]


def make_profiles(rc, de, window, solver, edges, pick, initials=None, per_bin=True):
    bins = np.searchsorted(edges, rc[pick], side="right") - 1
    if np.any((bins < 0) | (bins >= len(edges) - 1)):
        raise ValueError("samples outside histogram")
    w, e = window[pick], de[pick]
    n = np.bincount(bins, minlength=len(edges) - 1)
    ni = np.bincount(w, minlength=len(solver.bias))
    ml, fi, residual1 = solver.fit(n, ni, None if initials is None else initials[0])
    weights = reweight.frame_weights(e, solver.kT)
    weighted, fw, residual2 = solver.fit(np.bincount(bins, weights=weights, minlength=len(n)),
                                        np.bincount(w, weights=weights, minlength=len(ni)),
                                        None if initials is None else initials[1])
    out = {"ML": ml, "weighted_wham": weighted}
    if per_bin:
        cu, ex = np.full(len(n), np.inf), np.full(len(n), np.inf)
        for j in np.flatnonzero(n >= 2):
            values = e[bins == j]
            cu[j] = ml[j] + values.mean() - values.var(ddof=1) / (2 * solver.kT)
            ex[j] = ml[j] - solver.kT * (logsumexp(-values / solver.kT) - np.log(len(values)))
        out.update(cumulant2=cu, bin_exp=ex)
    return out, (fi, fw), max(residual1, residual2)


def finite_stats(values):
    values = np.asarray(values)
    valid = np.isfinite(values)
    v = values[valid]
    return {"valid": int(valid.sum()), "total": len(values),
            "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
            "ci95": np.percentile(v, [2.5, 97.5]).tolist() if len(v) > 1 else None}


def safe_metrics(edges, F, interval, kT):
    try:
        return reference_metrics(edges, F, interval, kT)
    except ValueError:
        return np.full(6, np.nan)


def read_profile_text(path):
    """Read pmf.py / pmf_mbar.py's '# rc[A] F[...] err[...]' table.

    Their printed coordinates are rounded, and do not carry exact edges. Infer
    midpoint edges only on an approximately uniform grid. For exact integration
    pass the original edges to reference_metrics instead. Marginal per-bin SDs
    do not specify covariance and cannot yield a basin-barrier uncertainty.
    """
    rows, active = [], False
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("# rc[") and "F[" in line:
            active = True
            continue
        if active:
            if not line.strip() or line.lstrip().startswith("#"):
                if rows:
                    break
                continue
            fields = line.split()
            if len(fields) != 3:
                raise ValueError("expected rc F err columns")
            rows.append([float(v) for v in fields])
    if len(rows) < 2:
        raise ValueError("no pmf.py/pmf_mbar.py profile table")
    x, F, _ = np.asarray(rows).T
    spacing = np.diff(x)
    if np.any(spacing <= 0) or not np.allclose(spacing, np.median(spacing), rtol=.025, atol=.0011):
        raise ValueError("text profile needs explicit edges for a nonuniform grid")
    edges = np.r_[x[0]-spacing[0]/2, (x[:-1]+x[1:])/2, x[-1]+spacing[-1]/2]
    return edges, F


def analyse(root, paths, outdir, tag, width, nboot, seed, per_bin=True, verify=False, bins=None):
    started = time.perf_counter()
    rc, de, window, centers, kappas, groups, kT = load_inputs(root, paths)
    edges = pmf.edges_for(rc, width=width, bins=bins)
    solver = HistogramWham(centers, kappas, edges, kT)
    Fs, initials, residual = make_profiles(rc, de, window, solver, edges, np.arange(len(rc)), per_bin=per_bin)
    methods = [m for m in METHODS if m in Fs]
    parity = {}
    if verify:
        for name, weights in (("ML", None), ("weighted_wham", reweight.frame_weights(de, kT))):
            _, reference, _ = pmf.wham(rc, window, centers, kappas, kT, edges, weights=weights)
            finite = np.isfinite(reference)
            if not np.array_equal(finite, np.isfinite(Fs[name])):
                raise AssertionError("solver support differs")
            error = float(np.max(np.abs(reference[finite] - Fs[name][finite])))
            if error > 2e-5:
                raise AssertionError((tag, name, error))
            parity[name] = error
    rng = np.random.default_rng(seed)
    boot = np.full((nboot, len(methods), len(INTERVALS), 6), np.nan)
    failures = []
    for b in range(nboot):
        pick = np.concatenate([rng.choice(g, len(g)) for g in groups])
        try:
            profiles, _, err = make_profiles(rc, de, window, solver, edges, pick, initials, per_bin)
            residual = max(residual, err)
            for m, name in enumerate(methods):
                for j, bounds in enumerate(INTERVALS):
                    boot[b, m, j] = safe_metrics(edges, profiles[name], bounds, kT)
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            failures.append({"bootstrap": b, "reason": str(exc)})
    suffix = f"{tag}_b{width:.2f}"
    outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(outdir / f"{suffix}.npz", edges=edges, methods=methods,
                        profiles=np.stack([Fs[m] for m in methods]), bootstrap_metrics=boot,
                        intervals=INTERVALS, metric_names=["B_min", "B_basin", "shift", "F_R", "effective_width_A", "TS_A"])
    result = {"dataset": tag, "inputs": [{"path": p, "sha256": hashlib.sha256((root / p).read_bytes()).hexdigest()} for p in paths],
              "requested_width_A": width, "n_bins":len(edges)-1, "actual_width_A": float(np.diff(edges)[0]), "frames": len(rc),
              "resampling_strata": len(groups), "temperature_K": kT / pmf.KB, "seed": seed,
              "methods": methods, "n_bootstrap": nboot, "solver_failures": failures,
              "max_solver_residual_kT": residual, "solver_parity_max_kcal_mol": parity, "metrics": []}
    x = (edges[:-1] + edges[1:]) / 2
    for m, name in enumerate(methods):
        legacy = pmf.barrier(x, Fs[name])[0]
        for j, bounds in enumerate(INTERVALS):
            central = safe_metrics(edges, Fs[name], bounds, kT)
            item = {"method": name, "R_A": bounds, "central": central.tolist(), "legacy_barrier": legacy,
                    "bootstrap": [finite_stats(boot[:, m, j, k]) for k in (0, 1, 2)]}
            if name != "ML":
                item["paired_DFT_minus_ML"] = [finite_stats(boot[:, m, j, k] - boot[:, 0, j, k]) for k in (0, 1)]
            result["metrics"].append(item)
    result["elapsed_seconds"] = time.perf_counter() - started
    # JSON null expresses unavailable numerical results without nonstandard NaN.
    def clean(value):
        if isinstance(value, float) and not np.isfinite(value):
            return None
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        return value
    (outdir / f"{suffix}.json").write_text(json.dumps(clean(result), separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"{tag} {width}: {len(rc)} frames, {nboot} bootstraps, {len(failures)} solver failures, {result['elapsed_seconds']:.1f}s", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*")
    parser.add_argument("--tag")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--profile-text", type=Path, help="integrate a pmf.py/pmf_mbar.py rc F err table")
    parser.add_argument("--temperature", type=float, default=300.)
    parser.add_argument("--reactant-bounds", type=float, nargs=2, default=PRIMARY,
                        help="R limits for text-profile integration, A")
    parser.add_argument("--ts-bounds", type=float, nargs=2, default=TS,
                        help="TS search limits for text-profile integration, A")
    parser.add_argument("--reference-length", type=float, default=1., help="text-profile reference length, A")
    parser.add_argument("--width", type=float, default=.1)
    parser.add_argument("--bins", type=int, help="replay a published explicit bin count")
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--seed", type=int, default=162)
    parser.add_argument("--baseline", action="store_true", help="ML and historical weighted WHAM only")
    parser.add_argument("--verify", action="store_true", help="compare central profiles with pmf.wham")
    args = parser.parse_args()
    if args.profile_text:
        edges, F = read_profile_text(args.profile_text)
        reason=None
        try:
            values = reference_metrics(edges,F,args.reactant_bounds,pmf.KB*args.temperature,
                                       args.reference_length,args.ts_bounds)
        except ValueError as exc:
            values=np.full(6,np.nan);reason=str(exc)
        warnings=[line for line in args.profile_text.read_text(encoding="utf-8").splitlines()
                  if any(flag in line for flag in ("UNRESOLVED","ACCEPTANCE FAILED","LOW overlap","LOW-OVERLAP"))]
        print(json.dumps({"R_A": args.reactant_bounds, "reference_length_A": args.reference_length,
                          "temperature_K":args.temperature,"TS_search_A":args.ts_bounds,
                          "B_min_kcal_mol": float(values[0]) if np.isfinite(values[0]) else None,
                          "B_basin_kcal_mol": float(values[1]) if np.isfinite(values[1]) else None,
                          "shift_kcal_mol": float(values[2]) if np.isfinite(values[2]) else None,
                          "unavailable_reason":reason,"input_warnings":warnings,
                          "uncertainty": None,
                          "note": "Edges inferred from rounded printed coordinates; per-bin SDs lack covariance. Historical or sampling-limited status is inherited from the input."}, indent=2))
        return
    if not args.inputs or not args.tag or not args.output:
        parser.error("NPZ analysis needs inputs, --tag and --output")
    analyse(args.root, args.inputs, args.output, args.tag, args.width,
            args.bootstrap, args.seed, not args.baseline, args.verify, args.bins)


if __name__ == "__main__":
    main()
