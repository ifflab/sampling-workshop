# Reactant coverage and barrier references (proposal #42)

The existing gas data resolve a folded-side plateau, not the complete reactant
basin. An interior minimum does not establish coverage: the lowest bin is at
-2.217 Å, but the plateau continues to the first umbrella centre at -2.5 Å.
Extending sampling is necessary before interpreting this as a full-reactant
barrier. A basin integral over the truncated interval cannot supply missing
conformer populations.

## Action for stages B1/D

Use these **initial pilot bounds**, retaining the +2.0 Å upper centre:

| Phase | First centre (Å) | Spacing (Å) | k_harmonic (kcal/mol/Å²) | k_Amber (kcal/mol/Å²) | Extra windows | Total windows |
|---|---:|---:|---:|---:|---:|---:|
| Gas | -4.5 | 0.1 | 100 | 50 | 20 | 66 |
| Water | -4.8 | 0.1 | 100 | 50 | 23 | 69 |

These bounds cover the known extended reactant at -3.6517 Å and the surveyed
conformer at -4.3616 Å. The gas bound leaves only 0.14 Å beyond the latter;
an occupied edge requires further extension. The wider water bound is a
conservative pilot choice, **not inferred from water data**. Neither number
guarantees that the physical free-energy minimum is interior. No water PMF was
available for this analysis. Both phases need the convergence checks below.
The additional windows increase combined count from 92 to 135 (+46.7%) at
equal effort per window; no production run was launched by this analysis.

**Sequence the extension through B1/B2/C before D.** The Stage C owner reports
that the 2,285 gas geometries being labelled span only -2.6864 to +2.1910 Å
(discussion in #42). The first gas model is therefore unvalidated in the added
negative interval. Seed it with an independent method such as B1 DFTB2,
label representative extended conformers and intervening configurations, and
validate model energy/force errors there before running ML/MM production.
Preserve existing `source_id`/window identities: append stable new identifiers
or publish an explicit versioned mapping, rather than renumbering old data
when prepending centres. Use one fixed Hamiltonian per production trajectory.

The B1 owner confirmed in #42 that `load_rc` currently requires strictly
increasing centres and chains by index. Therefore **do not append negative
centres to the existing `umbrella.centers` array**. A separate extension table
is the preferred coordinated follow-up: keep base IDs 0–45 intact; assign
extension IDs 46 onward, with an explicit phase and centre for each ID. For
example, IDs 46–65 can map to -2.6,-2.7,...,-4.5 Å in both phases, and IDs
66–68 to -4.6,-4.7,-4.8 Å in water. B1 must chain by physical RC order and
Stage E must load the same global-ID-to-centre/kappa mapping. This schema is
a proposal for the stage owners, not an implemented interface in this PR.

Prefer the existing 0.1 Å / k_harmonic=100 convention initially. A lower-cost
alternative worth a pilot is **0.2 Å / k_harmonic=50 (k_Amber=25)** for the
extension: gas -4.5 Å adds 10 centres; water -4.9 Å adds 12 centres (rounded
outward to meet the 0.2 Å spacing from -2.5). This is not a tested production
protocol. Combining new softer windows with old windows requires recording
each actual bias in a versioned window manifest and passing the corresponding
per-window kappas to WHAM. The present scalar `rc.json` force-constant field
must not be silently reinterpreted. Coordinate that interface with B1/D/E
before adopting this alternative.

At 300 K, a flat PMF gives sigma=sqrt(kBT/k_harmonic). The predicted overlap
coefficient of equal-width Gaussian neighbours is 2 Phi[-spacing/(2 sigma)]:

| Spacing (Å) | k_harmonic (kcal/mol/Å²) | sigma (Å) | Predicted overlap |
|---:|---:|---:|---:|
| 0.10 | 100 | 0.0772 | 0.517 |
| 0.20 | 100 | 0.0772 | 0.195 |
| 0.25 | 100 | 0.0772 | 0.105 |
| 0.20 | 50 | 0.1092 | 0.360 |
| 0.25 | 50 | 0.1092 | 0.252 |

Thus 0.25 Å spacing at the current force constant markedly reduces overlap.
These estimates assume a flat PMF; actual curvature, drift and hidden slow
modes require measured histograms. In the measured B1 gas first pair, the
reported overlap is 0.488, consistent with the scale of the flat-PMF estimate.
The full neighbouring-overlap network must remain connected. For this pilot,
target at least 0.2 overlap for each new neighbour (same normalized histogram
definition as `scripts/b1/check_coverage.py`), adding an intermediate window
where it fails. This is a proposed operational target, not a replacement for
the existing code's 0.03 warning threshold or a guarantee of convergence.

## Independent real B1 gas check

`results.json` and `b1_gas_pmf.csv` contain the reproducible numerical result.
The calculation uses all 8,894 committed, decorrelated candidate frames,
including `selected=0`; the label-selection subset is not the PMF ensemble.
It uses the current main-branch `pmf.wham` and its default approximately
0.05 Å bins. Sampled candidate RCs span -2.689 to +2.230 Å. The -2.737 Å
minimum in `gas_coverage.json` refers to the full production RC logs and is
not present in the capped candidate set.

The point estimate is **20.766 ± 0.323 kcal/mol** (bootstrap SD), with the top at -0.378 Å and
reactant minimum at -2.217 Å. Bootstrap uncertainty and the edge diagnostic
are in `results.json` (100 within-window resamples, seed 142; all 100 barriers
and edge diagnostics resolved). The 95% percentile interval on edge rise is
0.066–0.274 kcal/mol. This agrees
with the Stage E owner's approximately 20.8 kcal/mol result. It is a
**DFTB2 diagnostic barrier from the sampled reactant portion**, not an ML/MM
or DFT/MM barrier, nor a converged full-reactant result. It would underestimate
the full PMF minimum-reference barrier if an unsampled lower minimum exists;
the data alone do not determine that correction.

## Proposed Stage E coverage screen

Define the lower edge band as `[first centre, first centre + 0.2 Å)`, avoiding
the sparse extreme sample tail. Within the contiguous sampled reactant region
up to -1.0 Å, compute

    edge_rise = -kBT ln(mean_edge exp[-F/kBT]) - min_reactant F.

The -1.0 Å cutoff is a diagnostic pre-TS region, not a prescribed physical
basin boundary. For this system it lies before the observed top near -0.38 Å.
Calculate the edge-rise difference separately in each bootstrap replicate;
subtracting independent per-bin errors would discard covariance. The minimum
is reselected in each replicate. A nonzero edge rise on a noisy plateau can
come from selection of its lowest bin, so statistical significance above zero
is insufficient.

Flag coverage as unresolved unless all of these hold:

1. Reactant-to-TS bins are finite; the neighbour-overlap network is connected;
   the reactant minimum is at least 0.3 Å inside the first centre.
2. The **lower 95% bootstrap percentile bound** on edge rise exceeds
   **3 kBT = 1.788 kcal/mol** at 300 K. Treat absent/poorly sampled edge bins
   as unresolved, never as an infinite wall. The present gas point estimate
   is only **0.090 kcal/mol** and fails decisively.
3. Extend the grid a further 0.3 Å and compare on a common PMF normalization
   and fixed basin/TS definition. Require changes in both minimum-reference
   and basin-reference barriers below **0.1 kcal/mol**, with uncertainty small
   enough to resolve that tolerance. A noisy comparison is unresolved.
4. Seed inward and outward paths from folded and extended conformers; examine
   relevant torsions and agreement between independent starts. An RC histogram
   can overlap while conformational populations remain trapped. Include known
   lower-RC conformers before declaring coverage, and repeat for each phase
   and for the target reweighted ensemble, with adequate target ESS.

These are conservative proposed workflow criteria, not a mathematical proof
that no remote basin exists. A rise of 3 kBT alone does not bound the total
missing mass without assumptions about the unobserved tail. This analysis
provides the diagnostic helper; it deliberately leaves production `barrier()`
and the live `rc.json` unchanged for the Stage E/D owners to integrate.

## What the synthetic controls establish

The two toy PMFs are negative logarithms of two Gaussian well contributions.
They use extended/folded positions -3.6517/-2.1105 Å, a folded well offset of
0.703 kcal/mol, folded width 0.25 Å, and extended widths 0.30 or 0.55 Å.
Positions and offset are illustrative anchors from the stationary-point
table; **the widths and resulting populations are invented controls**, not
gas/water predictions or a fit to static conformer free energies. The full
synthetic reactant interval is [-8,-1] Å.

| Lower analysis boundary (Å) | Missing probability, narrow (%) | Missing probability, broad (%) | Basin-reference barrier deficit, narrow (kcal/mol) | Deficit, broad (kcal/mol) |
|---:|---:|---:|---:|---:|
| -2.5 | 80.812 | 86.877 | 0.9842 | 1.2107 |
| -4.0 | 9.777 | 23.099 | 0.0613 | 0.1566 |
| -4.5 | 0.187 | 5.395 | 0.0011 | 0.0331 |
| -4.8 | 0.005 | 1.615 | 0.00003 | 0.0097 |

At -2.5 Å the apparent minimum is interior near -2.11 Å despite missing most
of the toy reactant probability. At -4.0 Å the true toy minimum is included,
yet the broad case still misses 23.1% of reactant population. Even at -4.8 Å
the broad case fails the conservative 3 kBT edge-rise screen: the pilot bound
must remain conditional.

Exact Gaussian-CDF integrals agree with independent quadrature to <1e-10 Å.
Four independent-draw umbrella tests recover the known truncated PMFs with
RMSE 0.037–0.075 kcal/mol and basin free-energy errors at most 0.073 kcal/mol
(3,000 samples/window, seed 42; fixed folded anchor). The implementation
requires errors <0.15 kcal/mol. These are ideal equilibrium draws, not evidence
of MD mixing. An umbrella centre is not a hard sampling boundary; the table
uses explicit *analysis boundaries* to isolate truncation, while the real
calculation retains all observed candidate RCs in its histogram.

## Define the reported quantity before comparing phases

Keep the usual PMF height as an explicitly named diagnostic:

    B_min = F(q_TS) - min_{q in R} F(q).

For a basin reference, specify the region R and reference length L (e.g. 1 Å):

    F_R(L) = -kBT ln[(1/L) integral_R exp(-F(q)/kBT) dq]
    B_R(L) = F(q_TS) - F_R(L).

In a histogram sum include bin widths; omitting them makes the result change
with bin count. The additive PMF zero cancels. The length convention must be
stated and used consistently in gas/water and ML/MM/DFT/MM comparisons.
The synthetic deficit in the table is kBT ln(Z_full/Z_truncated), holding
the TS ordinate fixed; it does not need an invented physical TS height.

A dimensionless alternative is the probability ratio between explicitly
defined finite TS and reactant bands, `-kBT ln(P_TSband/P_R)`. It depends on
the declared TS band width and is not automatically a transition-state-theory
activation free energy or a rate. Rates additionally require the appropriate
dividing-surface flux/metric and dynamical treatment. See [Truhlar, Transition
state theory for enzyme kinetics (2015)](https://doi.org/10.1016/j.abb.2015.05.004)
for the distinction between a dividing surface and a populated thermodynamic
region. A stationary-point energy or RRHO conformer free energy is likewise
not a sampled PMF and cannot determine a solvent basin width.

Missing populations need not cancel between ML/MM and DFT/MM merely because
the same windows are used: the two Hamiltonians may assign different weights
to the omitted conformers. If only folded-side coverage is available, label
both results conditional on that sampled region. The product basin also
extends beyond +2 Å in the stationary-point survey; do not infer a full
reaction free energy from the unchanged product-side grid.

## Reproduce and inspect

```text
python scripts/test_reactant_coverage.py
python scripts/reactant_coverage.py --bootstrap 100
```

Requires NumPy, SciPy and Matplotlib. Use one BLAS/OpenMP worker as in the
proposal. Provenance hashes and base commit are recorded in `results.json`.
The figure's real-data shading is one bootstrap standard deviation after
anchoring every replicate to the same [-2.4,-2.1] Å band. Per-bin SD is
conservatively unavailable (CSV NaN, no shading) if any bootstrap replicate
leaves that bin empty; the 100 barrier and edge-rise replicates remain valid.
Bootstrap errors
assume the supplied candidates are sufficiently decorrelated; they exclude
force-field bias, hidden slow modes and missing conformers. Seven independent
unit checks cover quadrature, missed population with an interior minimum,
unresolved gaps/plateaus, and energy-zero/coordinate-unit conventions.

![Synthetic and real-data coverage diagnostics](coverage.png)
