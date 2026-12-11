# Reactant-basin references: a historical-data diagnostic (#162)

Changing the reactant reference from its lowest PMF bin to an integrated basin
changes the **water-minus-gas difference by only about 0.1–0.2 kcal/mol** in the
individual-replica comparisons at the primary limits. The largest pooled change
is about 0.4 kcal/mol. On these samples, reference definition therefore does not
account for the multi-kcal/mol changes associated with P/G torsional trapping
in [#156](https://github.com/ifflab/sampling-workshop/issues/156).

**These are historical 1D samples, not a new equilibrium solvent-effect result.**
The missing torsional mixing occurs in both phases. Integrating an incompletely
sampled one-dimensional profile does not restore missing conformers. The ongoing
[2D sampling in #157](https://github.com/ifflab/sampling-workshop/issues/157)
must resolve that limitation before any of these phase differences is interpreted
as a final solvent effect. No current 2D profile is analysed here.

## Paired reference change

All energies are kcal/mol, temperature 300 K, nominal bin width 0.1 Å, reference
length **L = 1 Å**, and reactant interval **R = [−4.3, −1.5] Å**. A positive change
means that using the integrated reference makes water minus gas more positive.

| Historical data | Estimator | Change in water minus gas | Range over 12 matched RC limits |
|---|---|---:|---:|
| #127 gas / #130 water | ML/MM | −0.101 ± 0.098 | −0.104 to −0.030 |
| #127 gas / #130 water | DFT weighted WHAM | +0.140 ± 0.265 | +0.129 to +0.234 |
| #133, r0–r2 in both phases | ML/MM | +0.213 ± 0.133 | +0.195 to +0.312 |
| #133, r0–r2 in both phases | DFT cumulant2 | +0.095 ± 0.197 | +0.058 to +0.157 |
| #133, r0–r2 in both phases | DFT bin exponential | −0.165 ± 0.180 | −0.208 to −0.093 |
| #133, r0–r2 in both phases | DFT weighted WHAM | −0.198 ± 0.126 | −0.231 to −0.159 |

For #133 the errors are SEMs across three independent replica-level **paired
reference changes** per phase, combined in quadrature. For #127/#130, gas uses
four-replica SEM and the single water replica uses its within-source bootstrap
SD. These conventions do not include uncertainty from unvisited conformations.
The sensitivity range is a range of central results, not a confidence interval.

![Paired reference changes on the historical samples](reference_effect.png)

Pooling r0–r2 before fitting yields reference changes of +0.088 (ML/MM), −0.042
(cumulant), −0.401 (bin exponential), and +0.151 (weighted WHAM). Their conditional
within-source bootstrap SDs are 0.127, 0.198, 0.252, and 0.319, respectively.
Pooling is a nonlinear mixture of the available samples, not an independent
replica or evidence of equilibrated P/G populations. Adding gas r3 changes these
shifts only modestly (see the full table), but cannot repair its sampling gap.

## What is being compared

For a PMF density F(q),

    F_R(L) = −kBT ln[(1/L) ∫_R exp(−F(q)/kBT) dq]
    B_basin = F_TS − F_R(L)
    B_min   = F_TS − min_R F
    B_basin − B_min = kBT ln[W_eff / L]
    W_eff = ∫_R exp[−(F(q) − min_R F)/kBT] dq

Thus the paired change measures the effective width of the populated reactant
basin relative to L. An additive PMF zero cancels. With the same L and temperature
in both phases, L also cancels from the phase difference. This density-based
reference is **not automatically a rate-derived activation free energy**.

The integration treats the histogram density as piecewise constant, includes
bin widths, and clips the boundary bins to the requested interval. The minimum
uses those same bins, including a partially intersected boundary bin. The TS is
the largest finite bin-centre value in [−0.8, +0.5] Å. Every bin from the lower
reactant bound through the TS search interval must be finite. Missing support
returns an unavailable result; it is never bridged or assigned zero probability.

The 12 sensitivity intervals combine lower bounds {−4.4, −4.3, −4.1, −3.9} Å
with upper bounds {−2.0, −1.8, −1.5} Å. They define this diagnostic, not proof of
complete basin coverage. The possible continuation of the G branch toward
lower RC in #157 is precisely a limitation that these 1D profiles cannot settle.

## Dataset and estimator distinctions

- **#127/#130:** four sander gas replicas and one OpenMM water replica. The
  original minimum-reference central values are reproduced: water minus gas
  −0.413 (ML/MM) and +0.200 (historical weighted WHAM). The integrated references
  give −0.514 and +0.340 on these same samples. The original engine difference
  and overlap limitations are retained.
- **#133/#143:** OpenMM gas r0–r3 and default-EMLE water r0–r2, with the committed
  w19–w23 TS replacements. Primary comparisons use r0–r2 in both phases. Separate
  pooled estimates use gas r0–r2, gas r0–r3, and water r0–r2. No custom-EMLE data
  are mixed in. Source/window/replica strata are retained when resampling.
- The #143 headline combines full-data ML/MM barriers with DFT corrections
  calculated on labelled subsets. **This report uses each labelled subset's
  own PMF for both references.** For example gas r0 has ML/MM barrier 28.923 on
  the committed labelled subset versus 26.34 in the full-data summary. Consequently
  the labelled-subset phase differences here must not be substituted for the
  hybrid #143 headline. Their difference is not the basin-reference effect.
- The three DFT estimators are replayed separately, using the repository's
  definitions: weighted WHAM, second-order bin cumulant, and bin exponential
  average (at least two labelled frames per bin for the latter two). This is
  a numerical replay, not a new validation of their statistical assumptions or
  reweighting normalization. In particular, low ESS and sensitivity to rare
  energy differences remain. Agreement among biased or under-sampled estimators
  cannot establish the DFT/MM barrier.

The [complete phase-comparison table](comparison_table.md) includes the absolute
historical differences, their error conventions above, and pooled sensitivities.
[metrics.csv](metrics.csv) contains every interval, bin width, individual
replica and pooled result, including paired DFT-minus-ML errors. It uses blank
fields for unavailable results.

## Uncertainty and binning

Each of the 15 datasets/pools has **200 bootstrap draws at nominal 0.1 Å**.
Whole frames are resampled within source/window groups; separate input replicas
stay separate groups in a pool. Every method and both reference definitions use
the same draw. This preserves their covariance. The supplied frames are treated
as decorrelated; #156 shows why that assumption does not cover slow torsional
mixing. Error bars are descriptive and do not remove systematic sampling bias.

For the primary individual r0–r2 results, valid counts are 198–200/200 for ML/MM
and weighted WHAM, and 174–200/200 for the bin estimators. SDs and percentile
intervals condition on valid draws. Counts for each interval and paired
DFT-minus-ML contrast are saved. Gas r3's central bin-estimator profile has a
missing path bin and remains unavailable; a few usable resamples do not rescue
that central result. No r3 correction is imputed.

Nominal 0.05 Å central profiles are a separate sensitivity calculation, without
new within-source bootstraps. For #133 r0–r2, the paired phase change is +0.234
(ML/MM) and −0.309 (weighted WHAM). The bin-estimator comparison is unavailable
at that resolution because of missing support. Do not interpret finer bins as
better resolved data.

Data-following histogram grids are frozen per dataset during resampling. The
historical water #130 calculation explicitly used **66 bins** at nominal 0.1 Å
and **133 bins** at nominal 0.05 Å; those exact counts are replayed. Other inputs
use their original `edges_for` width convention. Actual widths, edges and bin
counts are saved, so nominal 0.1 Å does not imply exactly 0.100 Å in every set.

## Reproduction and checks

Run from the repository root with NumPy, SciPy and Matplotlib:

```sh
python -m unittest discover -s scripts -p test_basin_reference.py
python results/basin_reference_162/run.py
python results/basin_reference_162/summarize.py
```

The analysis uses one BLAS thread; the recorded replay took approximately five
minutes, well below the 45-minute allocation. No MD, DFT, training or production
input changes were performed. All input NPZ files load with `allow_pickle=False`.

The standalone text interface requested on #162 accepts the `rc F err` table
written by `pmf.py` and `pmf_mbar.py`:

```sh
python scripts/basin_reference.py --profile-text path/to/pmf.txt \
  --reactant-bounds -4.3 -1.5 --ts-bounds -0.8 0.5 --reference-length 1
```

It preserves printed UNRESOLVED/failed-overlap warnings, infers bin edges from
the rounded coordinates, and gives **no uncertainty** from marginal per-bin SDs:
those SDs do not contain the covariance needed for a basin integral. Use the
`reference_metrics(edges, F, ...)` function on full-precision profiles and paired
resamples when available. Nonuniform text grids require explicit edges.

Eight tests cover analytic integration, reference-length/bin-width normalization,
energy-zero and coordinate-unit invariance, missing support, solver parity and
text parsing. Central ML and weighted profiles for every dataset/pool were
independently compared with `pmf.wham`: maximum discrepancy about **2.2 × 10⁻⁶
kcal/mol**. All 3,000 bootstrap draws completed without solver failure; missing
statistical support is recorded separately. Published #127 full-precision
central values agree within 2 × 10⁻⁵ kcal/mol, and the #130/#143 rounded values
within their printed precision. These are numerical checks, not convergence
claims for the underlying simulations.

`data/*.json` records provenance, all central metrics and conditional errors;
`data/*.npz` stores full-precision histogram edges/profiles and bootstrap metrics.
Input file SHA256 values are binary hashes; script hashes in `provenance.json`
normalize CRLF to LF for portability. The source snapshot is
`ec213e3ec62706b930c5c738fe9976e0a613e70b`. Results remain tied to that snapshot
even when newer production data land.
