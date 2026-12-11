# #157: 2D umbrella sampling in (rc, φ) and the gas–water barrier difference (#132)

kcal/mol, 300 K. φ = C1–C2–O3–C4 (atoms 1–4 of rc.json); P = |φ| < 30°, G = |φ| > 60°.

**Sampling.** Windows w11–w19 (rc0 −1.4 to −0.6 Å) are run on a grid of φ0 = 0, 20, 40, 60, 80°, plus fills
at 30° (water r0–r1 w15–w18, water r2 w16–w18; gas r0–r2 w15–w18, gas r3–r5 w17–w19) and 50° (water r0–r1 w12–w15,
water r2 w11–w15; gas r0–r2 w13–w15, gas r3–r5 w13–w17). The restraint is `--phi-restraint φ0 0.003` (#158;
E = k·Δφ², k in kcal/mol/deg²). Water runs use the custom EMLE (`models/emle-custom-r2scan3c`,
`--alpha-mode reference`), 4 × 5 ps; gas runs are 2 × 10 ps. All other windows come from the 1D runs (w15–w19 1D excluded).
Seeds are P- or G-states from the 1D runs. For gas r3, only the 53 2D windows (`inputs/gas_r3_2d_v3.npz`) are committed here
because the full 1D r3 trajectory was not local on that node.

**MBAR.** `scripts/mbar_inputs.py RUNS -o inputs/<set>.npz --exclude-1d 15 16 17 18 19` (#160), then
`scripts/pmf_mbar.py inputs/<set>.npz --phi-form full --bootstrap 0 --map profiles/<set>_map.npz` (#159, #161, #164; φ mirror on).
`gp.py profiles/*_map.npz` prints F(G) − F(P) per rc bin. Logs: `logs/r2_*.out`.

**Checks.**
- Every φ-neighbour overlap is ≥ 0.03: smallest 0.034–0.045 (gas r0–r2, r4–r5) and 0.038–0.042 (water r0–r2).
- At the lowest populated 2D window bin (rc ≈ −1.63 to −1.74 Å), F(G) − F(P) is ≥ 3 kT (1.8 kcal/mol): gas +3.8 to +5.6, water +2.6 to +3.6.
- Crossover: water ≈ −1.25 to −1.30 Å, gas ≈ −1.12 to −1.16 Å.

**DFT/MM.** `corr2d.py <repo> <labels.npz> profiles/<set>.txt 100` adds the per-bin DFT − ML correction to the 2D profile.
The correction comes from the existing labelled frames (cumulant and exponential average, as `results/water_v3_replicas/estimators.py`).
Labels:
- water: `labels/water_custom_r{0,1}.npz` (#148, custom EMLE);
- gas: `results/water_v3_replicas/inputs/gas_omm_r{0,1,2}.npz` (byte-identical to the inputs used).

The labels can be reused because both ensembles are on the same branch at the barrier ends: the reactant is P and the
TS bins are G in both the 1D and 2D ensembles. Check: on the labelled-frame WHAM profile the script reproduces the
committed ML barriers (water 23.10/23.30, gas r0 28.92). Errors on the corrections are 100 bootstraps of the labels
within windows. Log: `logs/corr2d_50002096.out`.

| kcal/mol | r0 | r1 | r2 | r4 | r5 | mean (SEM) |
|---|---|---|---|---|---|---|
| gas ML/MM | 25.03 | 25.27 | 25.64 | 25.05 | 24.80 | 25.16 (0.14) |
| gas DFT/MM cumulant | 24.21 | 24.45 | 24.99 | — | — | 24.55 (0.23) |
| gas DFT/MM per-bin exp | 24.21 | 24.48 | 24.98 | — | — | 24.56 (0.23) |
| water ML/MM | 19.80 | 20.34 | 19.76 | — | — | 19.97 (0.19) |
| water DFT/MM cumulant | 19.35 | 19.76 | — | — | — | 19.56 (0.21) |
| water DFT/MM per-bin exp | 20.09 | 20.52 | — | — | — | 20.31 (0.22) |

| ΔΔF‡ water − gas | 2D (this) | 1D, before #157 |
|---|---|---|
| ML/MM (n=3 water, n=5 gas) | −5.2 ± 0.2 | −2.8 |
| DFT/MM cumulant (n=2 water, n=3 gas) | −5.0 ± 0.3 | −3.7 |
| DFT/MM per-bin exp (n=2 water, n=3 gas) | −4.3 ± 0.3 | −2.8 |

Literature: −3 to −4.

**Reading.** In 1D, φ relaxed slowly between P and G near the TS (#156), so in windows w15–w18 seeds from the two
branches disagreed. Sampling φ explicitly makes ΔΔF‡(ML/MM) 2.4 kcal/mol more negative than in 1D: the water barrier
drops more than the gas barrier. With DFT/MM, the per-bin exp value is within one SEM of the literature range; the
cumulant value is 1.0 below it.

**Caveats.**
- Water ML/MM is n = 3 (r0–r2); water DFT/MM is n = 2 (r0–r1) pending 2D DFT labels (#166). Gas ML/MM is n = 5 (r0–r2, r4–r5; r3 2D windows are committed in `inputs/gas_r3_2d_v3.npz`).
- MBAR has no bootstrap here, so the errors are replica SEMs.
- The water cumulant − exp gap (0.75) is larger than the replica SEM. It comes from the width of dE at the TS
  (SD ≈ 2 kcal/mol).
- Only water uses the custom EMLE; gas has no embedding.

**Outstanding acceptance items (#157 step 4).** This package is intermediate.
- MBAR bootstrap over windows: running (block bootstrap, 50 per set). The table will gain bootstrap errors, and the
  replica-agreement check will use them.
- DFT/MM with MBAR frame weights: in progress under #166 (2D DFT labels + MBAR-weighted estimator). Here the correction is per rc bin on 1D labels, which depends only on the frames in each bin, not on the global weights.
