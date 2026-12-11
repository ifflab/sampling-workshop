# #144: 300 labels per window where the barrier is set (water r0–r2) and gas r4/r5

kcal/mol, 300 K, 0.1 Å bins, default EMLE (as `results/water_v3_replicas`, #143).

**Water.** Windows w17, w18, w24, w25 (TS flanks) and w54–w62 (reactant minimum) were extended to 20 ps (parts 2–4).
r0 and r1 ran on MN5. For r0, w54–w62 needed their own outdir (the base outdir refuses extended-grid windows). r2 is
`data/d_water_omm_v3_r2_144` (#149). They were extracted at 300 per window and B2-labelled (r2SCAN-3c, all checks passed:
r0 3,900, r1 3,606, r2 3,800 frames). `merge144.py` replaces those 13 windows in each replica's #143 input
(`results/water_v3_replicas/inputs/water_r*_merged.npz`). A window keeps its old frames if the new set has fewer:
r1 w18 had only 6 decorrelated snapshots over 20 ps (slow mode). r2 w62 has 200. Inputs: `inputs/water_r*_144.npz`
(merged) and `inputs/water_r*_144set.npz` (13-window set alone). `join_pc.py` joined r2's split point-charge files.

**Gas.** OpenMM gas r4/r5 (`data/d_gas_omm_v3/r4,r5`, #151), B2 labels (20 per window, as r0–r3) and stage E as r0–r3.
Inputs: `inputs/gas_omm_r{4,5}.npz`.

| DFT − ML barrier | r0 | r1 | r2 | mean ± SEM | #143 |
|---|---|---|---|---|---|
| water, cumulant | −3.25 | −2.45 | −2.64 | −2.78 ± 0.24 | −2.68 ± 0.09 |
| water, per-bin exp | −2.43 | −1.45 | −2.10 | −1.99 ± 0.29 | −1.91 ± 0.20 |
| estimator gap | 0.82 | 1.00 | 0.54 | 0.79 | 0.77 |

Gas, r0/r1/r2/r4/r5: cumulant −0.82/−0.81/−0.81/−0.36/−0.51 (mean −0.66 ± 0.10); per-bin exp −0.82/−0.67/−0.68/−0.32/−0.49 (−0.60 ± 0.09).

ML/MM (full data): water 26.09 ± 0.32 (n = 3), gas OpenMM r0–r2, r4, r5 26.46 ± 0.39 (n = 5), ΔΔF‡ −0.37 ± 0.50.
**DFT/MM ΔΔF‡ = −2.49 ± 0.56 (cumulant), −1.77 ± 0.58 (per-bin exp)** (`summary.py` → `summary.txt`).
Weighted WHAM (+0.01 ± 0.70) is shown for completeness only and is not recommended here (#143).

**Reading.** Tripling the labels in the windows that set the barrier leaves the estimator gap at 0.79 (was 0.77). So the
gap comes from the shape of the dE distribution with the default EMLE (TS dE SD ≈ 1.7), not from sample size. #144's
stopping rule (gap ≤ 0.3) is not met; #148 (MD with the custom EMLE, TS dE SD ≈ 1.25) addresses the cause. The gas
correction varies more between replicas than r0–r2 suggested (−0.36 to −0.82).

Caveats: the water ML/MM full-data barriers are the #143 values (they do not include the new 20 ps in the 13 windows).
Gas r3 is excluded: its per-bin corrections are undefined. B2 labels for the 13-window sets go in a separate data PR.
Reproduce: `python <results/water_v3_replicas>/estimators.py <repo> inputs/<set>.npz 200 0`, then `python summary.py`.
