# Claisen rearrangement, 300 K: ML/MM vs DFT/MM barriers in gas and water (#116 summary)

This file collects the final numbers of proposal #116. It adds no new computation. Every number here is copied
from the results directories listed below, and the methods are described there.

- **ML/MM:** MACE gas v3 (#115, ZBL + Huber, seed 2026), with EMLE electrostatic embedding in water.
- **DFT/MM:** r2SCAN-3c / ORCA 6.1.0 energies on the stage D frames, applied by exponential reweighting of the ML/MM ensemble.
- **Sampling:** umbrella sampling on the 66-window base + extension grid.
- **Analysis:** WHAM with 200 bootstrap resamples at 300 K.

| source | phase | frames | replicas |
|---|---|---|---|
| `results/gas_v3/` (#127; frames #124, labels #126) | gas | 4 × 1320 (20 per window) | 4 |
| `results/water_v3/` (#130; frames #120, labels #123) | water (sire/OpenMM + EMLE) | 6506 (100 per window, w18: 6) | 1 |
| `results/gas_v3_seed2027/` (#125), `results/water_v3_seed2027/` (#121) | both | same frames | |

## Barriers, kcal/mol (0.1 Å bins, extended reactant minimum)

Gas values are the mean ± SD over 4 replicas. Water values are ± bootstrap SD for 1 replica.

| | gas | water | water − gas |
|---|---|---|---|
| ΔF‡ ML/MM | 26.51 ± 0.87 | 26.10 ± 0.50 | −0.41 ± 0.66 |
| ΔF‡ DFT/MM | **26.12 ± 1.01** | **26.32 ± 1.71** (overlap-limited) | +0.20 ± 1.78 |
| ΔF‡ DFT/MM − ML/MM | −0.39 ± 0.23 | +0.22 | |
| ΔF‡ ML/MM, base-grid minimum (RC ≥ −2.5 Å) | 25.32 ± 0.81 | 24.72 ± 0.36 | |
| ΔF‡ DFT/MM, base-grid minimum | 24.99 ± 0.86 | 26.32 ± 1.30 | |
| ΔF_rxn ML/MM | −16.58 ± 1.07 | −19.46 ± 0.67 | |
| ΔF_rxn DFT/MM | −16.99 ± 0.94 | −16.26 ± 2.15 | |
| ΔF‡ change, seed 2026 → 2027 (0.05 Å) | −1.66 ± 0.66 | −1.86 | |

- The water − gas error combines the water bootstrap SD with the gas SEM. With the gas replica SD instead, it is ±1.00 (ML/MM) and ±1.99 (DFT/MM).
- 0.05 Å bins give the same picture within one SD: gas DFT/MM 27.21 ± 1.30, water DFT/MM 27.45 ± 1.68. Both results directories tabulate them.
- **The 0.1 Å values are the headline** because in gas only 47–147 of 200 resamples are valid at 0.05 Å. At 0.1 Å, 198–200 are valid in both phases.

## What the numbers support

1. **No solvent effect on ΔF‡ is resolved** at either level of theory: water − gas is −0.4 ± 0.7 (ML/MM) and +0.2 ± 1.8 (DFT/MM).
   - The water ML/MM barrier (26.1 ± 0.5) is the well-sampled number.
   - The water DFT/MM barrier (26.3 ± 1.7) is overlap-limited: 42 of 66 windows, including w20 and w22 next to the TS, are below the ESS/N ≥ 0.1 criterion proposed on #119. It is a consistency check on ML/MM, not a converged DFT/MM free energy (review of #130).
2. **DFT/MM and ML/MM v3 barriers agree within about 0.4 kcal/mol** in both phases. In v2 the gas gap was +2.1 (#112).
3. **The model's own uncertainty is larger than the DFT correction.** Swapping the MACE seed moves ΔF‡ by −1.7 to −1.9. The model error bar on ML/MM ΔF‡ is therefore about 2 kcal/mol, and DFT/MM reweighting is what removes it.

## Caveats

- **Water reweighting is weak:** 42 of 66 windows are LOW-OVERLAP (ESS/N < 0.1). The worst is w20, next to the TS top, with ESS 1.1 of 100. It sets the DFT/MM SD of 1.7.
- **Water has one replica,** so its error leaves out the replica spread, which is about 1 kcal/mol in gas.
- **EMLE e_int** has an MAE of 1.29 kcal/mol against r2SCAN-3c, above the 1.0 threshold.
- **Reactant-basin screen** prints UNRESOLVED in most profiles:
  - In water, the lowest planned window (−4.8 Å) has no frames. The lowest sampled bin is still 7.5–10.8 kcal/mol above the minimum.
  - In gas, with 20 frames per window, the 2.0–2.5 kcal/mol edge rise is not significant at 3 kT. #124's screen on all decorrelated frames passed.
- **The DFT/MM reactant basin in water is flat** from about −3.9 to −2.0 Å, so its minimum position depends on bin width.
- **Gas ΔF_rxn is limited by the grid edge:** the product minimum is in the last bin.
- **Two gas windows (r1 w64, r3 w65) have ESS < 5 of 20.** Their effect was not tested separately.

## Open items

- **Solvent effect disagrees with the literature.** As raised in the review of #130, the experimental and QM/MM literature on allyl vinyl ether puts the barrier in water about 3–4 kcal/mol below gas. The ML/MM ΔΔF‡ here is −0.4 ± 0.7. That literature value is quoted from the review; this repository has no reference for it yet. The causes listed there have not been tested:
  1. EMLE under-polarising the TS relative to the reactant (e_int MAE 1.29). Reweighting cannot recover a solvation structure that ML/MM does not sample.
  2. The MM water model and point-charge convention.
  3. Reactant-basin sampling in water (one replica, flat basin).
  4. A systematic sander (gas) vs OpenMM (water) offset.
  
  A cheap first check is ⟨e_int⟩ (EMLE and DFT) at the reactant-minimum windows vs the TS windows (w19–w21), from #123 data.

- A second water replica, to put a replica spread on water.
- More frames near the TS in water (w19–w23), to raise the ESS where it limits DFT/MM.
- Water windows w66–68.
