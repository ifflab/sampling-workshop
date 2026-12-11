# #157: 2D umbrella sampling in (rc, φ) and the gas–water barrier difference (#132)

kcal/mol, 300 K. φ = C1–C2–O3–C4 (atoms 1–4 of rc.json); P = |φ| < 30°, G = |φ| > 60°.

**Sampling.** Windows w11–w19 (rc0 −1.4 to −0.6 Å) are run on a grid of φ0 = 0, 20, 40, 60, 80°, plus fills at 30° (water r0–r1 w15–w18, water r2 w16–w18; gas r0–r2 w15–w18, gas r3–r5 w17–w19) and 50° (water r0–r1 w12–w15, water r2 w11–w15; gas r0–r2 w13–w15, gas r3–r5 w13–w17). The restraint is `--phi-restraint φ0 0.003` (#158; E = k·Δφ², k in kcal/mol/deg²). Water runs use the custom EMLE (`models/emle-custom-r2scan3c`, `--alpha-mode reference`), 4 × 5 ps; gas runs are 2 × 10 ps. All other windows come from the 1D runs (w15–w19 1D excluded). Seeds are P- or G-states from the 1D runs. For gas r3, only the 53 2D windows (`inputs/gas_r3_2d_v3.npz`) are committed here because the full 1D r3 trajectory was not local on that node.

**MBAR.** `scripts/mbar_inputs.py RUNS -o inputs/<set>.npz --exclude-1d 15 16 17 18 19` (#160), then `scripts/pmf_mbar.py inputs/<set>.npz --phi-form full --bootstrap 0 --map profiles/<set>_map.npz` (#159, #161, #164; φ mirror on). `gp.py profiles/*_map.npz` prints F(G) − F(P) per rc bin. Logs: `logs/r2_*.out`. The committed `*_v3.npz` inputs and profiles use the baseline exclusion above. The filtered sensitivity below is a separate reanalysis that removes only the 1D w11–w14 samples; the 2D windows are retained.

**Checks.**
- Every φ-neighbour overlap is ≥ 0.03. In the final filtered set, the smallest overlaps are 0.035–0.046 (gas) and 0.038–0.041 (water).
- At the lowest populated 2D window bin (rc ≈ −1.63 to −1.74 Å), F(G) − F(P) is ≥ 3 kT (1.8 kcal/mol): gas +3.8 to +5.6, water +2.6 to +3.6.
- Crossover: water ≈ −1.25 to −1.30 Å, gas ≈ −1.12 to −1.16 Å.

**1D exclusion sensitivity.** The all-eight-replica comparison uses the same committed `inputs/*_v3.npz` files, `--phi-form full`, `--bootstrap 0` and mirror setting; the filtered run excludes 1D windows w11–w19. Values are ML/MM barriers in kcal/mol.

| System | Replica | Baseline (exclude w15–w19) | Filtered (exclude w11–w19) | Shift | Minimum φ-neighbour overlap (filtered) |
|---|---:|---:|---:|---:|---:|
| Water | r0 | 19.80 | 19.70 | −0.10 | 0.038 |
| Water | r1 | 20.34 | 20.29 | −0.05 | 0.041 |
| Water | r2 | 19.76 | 19.66 | −0.10 | 0.038 |
| Gas | r0 | 25.03 | 25.02 | −0.01 | 0.046 |
| Gas | r1 | 25.27 | 25.28 | +0.01 | 0.045 |
| Gas | r2 | 25.64 | 25.65 | +0.01 | 0.046 |
| Gas | r4 | 25.05 | 25.05 | 0.00 | 0.035 |
| Gas | r5 | 24.80 | 24.80 | 0.00 | 0.035 |

Water mean changes from 19.97 ± 0.19 to 19.88 ± 0.20; gas remains 25.16 ± 0.14. Thus ML/MM ΔΔF‡ (water − gas) changes from −5.19 ± 0.23 to −5.28 ± 0.25. The water shifts round to −0.10 for r0 and r2; the reported precision does not establish that either strictly exceeds 0.10 kcal/mol. The stricter w11–w19 exclusion is retained as a conservative choice, and all filtered overlaps pass the ≥0.03 criterion.

**DFT/MM status.** `corr2d.py <repo> <labels.npz> profiles/<set>.txt 100` computes the per-bin DFT − ML correction from existing labelled frames (cumulant and exponential averages, as in `results/water_v3_replicas/estimators.py`). Labels are water `labels/water_custom_r{0,1}.npz` (#148, custom EMLE) and gas `results/water_v3_replicas/inputs/gas_omm_r{0,1,2}.npz` (byte-identical to the inputs used). These labels can be reused because the reactant is P and the TS bins are G in both 1D and 2D ensembles.

The earlier per-bin correction table below was calculated before the final exclusion and is retained only as historical context; it is not the final filtered-set DFT/MM result. #166's first pooled MBAR-weighted estimates also used the #165 state set, which retains 1D w11–w14: ΔΔF‡ was −3.9 ± 0.5 (exponential) and −4.7 ± 0.4 (cumulant), with water TS-bin Kish ESS of 1.6–7.1. Those values are provisional for this analysis and fall below #166's stated ESS target of 50.

Final DFT/MM acceptance remains pending. Recompute the #166 MBAR-weighted corrections and per-bin Kish ESS using the filtered `--exclude-1d 11..19` state set, reusing the existing labels. Keep the 2D w11/w12 labels and exclude only the 1D w11–w19 states. Use that same filtered state set for the ≥50-sample whole-window bootstrap and report the window-level bootstrap SD and per-replica, per-TS-bin ESS. #157 remains open until these filtered-set checks and the matching DFT/MM ΔΔF‡ are reported.

**Caveats.** The profile uncertainties shown here are replica SEMs; the MBAR profile itself has no bootstrap until the pending whole-window analysis completes. The historical DFT/MM per-bin table has n = 2 water and n = 3 gas replicas. Only water uses the custom EMLE; gas has no embedding. The historical water cumulant–exponential gap (0.75 kcal/mol) exceeds the replica SEM and reflects the broad TS dE distribution (SD ≈ 2 kcal/mol).

**Historical pre-filter per-bin results (not final).** The correction was bootstrapped over labels within windows; log: `logs/corr2d_50002096.out`.

| kcal/mol | r0 | r1 | r2 | r4 | r5 | mean (SEM) |
|---|---:|---:|---:|---:|---:|---:|
| Gas ML/MM | 25.03 | 25.27 | 25.64 | 25.05 | 24.80 | 25.16 (0.14) |
| Gas DFT/MM cumulant | 24.21 | 24.45 | 24.99 | — | — | 24.55 (0.23) |
| Gas DFT/MM per-bin exp | 24.21 | 24.48 | 24.98 | — | — | 24.56 (0.23) |
| Water ML/MM | 19.80 | 20.34 | 19.76 | — | — | 19.97 (0.19) |
| Water DFT/MM cumulant | 19.35 | 19.76 | — | — | — | 19.56 (0.21) |
| Water DFT/MM per-bin exp | 20.09 | 20.52 | — | — | — | 20.31 (0.22) |

| ΔΔF‡ water − gas | 2D, pre-filter | 1D, before #157 |
|---|---:|---:|
| ML/MM (n=3 water, n=5 gas) | −5.2 ± 0.2 | −2.8 |
| DFT/MM cumulant (n=2 water, n=3 gas) | −5.0 ± 0.3 | −3.7 |
| DFT/MM per-bin exp (n=2 water, n=3 gas) | −4.3 ± 0.3 | −2.8 |

Literature: −3 to −4.

**Reading.** In 1D, φ relaxed slowly between P and G near the TS (#156), so windows w15–w18 seeded from the two branches disagreed. Sampling φ explicitly makes the pre-filter ΔΔF‡(ML/MM) 2.4 kcal/mol more negative than in 1D: the water barrier drops more than the gas barrier. The all-eight sensitivity results show that stricter exclusion changes this result by only −0.09 kcal/mol. Final DFT/MM interpretation awaits the filtered-set reweighting and bootstrap above.
