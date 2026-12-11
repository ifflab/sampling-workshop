# #157: 2D umbrella sampling in (rc, φ) and the gas–water barrier difference (#132)

kcal/mol, 300 K. φ = C1–C2–O3–C4 (atoms 1–4 of rc.json); P = |φ| < 30°, G = |φ| > 60°.

**Sampling.** Windows w11–w19 (rc0 −1.4 to −0.6 Å) are run on a grid of φ0 = 0, 20, 40, 60, 80°, plus fills
at 30° (w15–w18) and 50° (water w12–w15, gas w13–w15). The restraint is `--phi-restraint φ0 0.003` (#158;
E = k·Δφ², k in kcal/mol/deg²). Water runs use the custom EMLE (`models/emle-custom-r2scan3c`,
`--alpha-mode reference`), 4 × 5 ps; gas runs are 2 × 10 ps. All other windows come from the 1D runs (w15–w19 1D excluded).
Seeds are P- or G-states from the 1D runs.

**MBAR.** `scripts/mbar_inputs.py RUNS -o inputs/<set>.npz --exclude-1d 15 16 17 18 19` (#160), then
`scripts/pmf_mbar.py inputs/<set>.npz --phi-form full --bootstrap 0 --map profiles/<set>_map.npz` (#159, #161, #164; φ mirror on).
`gp.py profiles/*_map.npz` prints F(G) − F(P) per rc bin. Logs: `logs/r2_*.out`.

**Checks.**
- Every φ-neighbour overlap is ≥ 0.03: smallest 0.043–0.045 (gas) and 0.038–0.042 (water).
- At the lowest 2D window (rc ≈ −1.7 Å), F(G) − F(P) is ≥ 3 kT: gas +5.1 to +5.6, water +2.9 to +3.6.
- Crossover: water ≈ −1.25 Å, gas ≈ −1.12 Å.

**DFT/MM.** `corr2d.py <repo> <labels.npz> profiles/<set>.txt 100` adds the per-bin DFT − ML correction to the 2D profile.
The correction comes from the existing labelled frames (cumulant and exponential average, as `results/water_v3_replicas/estimators.py`).
Labels:
- water: `labels/water_custom_r{0,1}.npz` (#148, custom EMLE);
- gas: `results/water_v3_replicas/inputs/gas_omm_r{0,1,2}.npz` (byte-identical to the inputs used).

The labels can be reused because both ensembles are on the same branch at the barrier ends: the reactant is P and the
TS bins are G in both the 1D and 2D ensembles. Check: on the labelled-frame WHAM profile the script reproduces the
committed ML barriers (water 23.10/23.30, gas r0 28.92). Errors on the corrections are 100 bootstraps of the labels
within windows. Log: `logs/corr2d_50002096.out`.

| kcal/mol | r0 | r1 | r2 | mean (SEM) |
|---|---|---|---|---|
| gas ML/MM | 25.03 | 25.27 | 25.64 | 25.31 (0.18) |
| gas DFT/MM cumulant | 24.21 | 24.45 | 24.99 | 24.55 (0.23) |
| gas DFT/MM per-bin exp | 24.21 | 24.48 | 24.98 | 24.56 (0.23) |
| water ML/MM | 19.80 | 20.34 | — | 20.07 (0.27) |
| water DFT/MM cumulant | 19.35 | 19.76 | — | 19.56 (0.21) |
| water DFT/MM per-bin exp | 20.09 | 20.52 | — | 20.31 (0.22) |

| ΔΔF‡ water − gas | 2D (this) | 1D, before #157 |
|---|---|---|
| ML/MM | −5.2 ± 0.3 | −2.8 |
| DFT/MM cumulant | −5.0 ± 0.3 | −3.7 |
| DFT/MM per-bin exp | −4.3 ± 0.3 | −2.8 |

Literature: −3 to −4.

**Reading.** In 1D, φ relaxed slowly between P and G near the TS (#156), so in windows w15–w18 seeds from the two
branches disagreed. Sampling φ explicitly makes ΔΔF‡(ML/MM) 2.4 kcal/mol more negative than in 1D: the water barrier
drops more than the gas barrier. With DFT/MM, the per-bin exp value is within one SEM of the literature range; the
cumulant value is 1.0 below it.

**Caveats.**
- Water is n = 2; r2 (custom EMLE, w11–w19) is being run separately and will be added.
- MBAR has no bootstrap here, so the errors are replica SEMs.
- The water cumulant − exp gap (0.75) is larger than the replica SEM. It comes from the width of dE at the TS
  (SD ≈ 2 kcal/mol).
- Only water uses the custom EMLE; gas has no embedding.

**Outstanding acceptance items (#157 step 4).** This package is intermediate.
- MBAR bootstrap over windows: running (block bootstrap, 50 per set). The table will gain bootstrap errors, and the
  replica-agreement check will use them.
- DFT/MM with MBAR frame weights: not done. The labelled frames are 1D snapshots without logged φ, so they cannot get
  MBAR weights directly. Here the correction is per rc bin, which depends only on the frames in each bin, not on the
  global weights.
- Gas r3–r5 (@ElliotWChan; r4 25.12, r5 25.21 posted on #157) and water r2 are held for a follow-up PR.
