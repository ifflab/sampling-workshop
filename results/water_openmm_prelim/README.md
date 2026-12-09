# Preliminary water ML/MM umbrella-sampling PMF (sire + OpenMM + EMLE), issue #96

**Preliminary.** Protocol #94, run on the GPU route of #96: 46 base windows, 0.5 ps equilibration + 5 ps
production per window. ML/MM only: no DFT/MM reweighting, and #54(a) is still open.

## Result
| quantity | value |
|---|---|
| ΔF‡ vs the lowest point on the base grid (decorrelated frames, 200 bootstrap) | **23.7 ± 0.2 kcal/mol**, top at RC −0.53 Å |
| ΔF‡, all 5,000 frames per window | 23.4 kcal/mol, top at −0.49 Å |
| Block check (first vs second 2.5 ps, all frames) | 23.27 vs 23.66 → ±0.19 kcal/mol |
| ΔF_rxn (product minimum − reactant minimum) | −19.1 (decorr) / −19.4 (all frames); halves −19.47 / −19.23 |
| Reactant minimum | RC −2.2 to −2.3 Å, only 0.2–0.3 Å inside the first centre (−2.5 Å) |
| Wall contacts (s > r3) | 0 in eq, 0 in prod; max s − r3 = −0.93 Å |
| Topology (`d_extract.py` #105 gate, 4,600 captured frames) | passed, 0 broken windows; no H moves, min heavy-atom pair 1.15 Å (`integrity_crosscheck.json`) |
| Bond integrity (#62) | passed; max min(d1, d2) 2.38 Å |

`pmf.py` reports the reactant basin as **UNRESOLVED**. From −2.57 to −2.0 Å the PMF is flat within
0.5 kcal/mol, so the reactant minimum lies at or beyond the grid edge. The extended reactant
(RC −3.65 Å, windows 46–68) is not sampled, and ΔF‡ may move once those windows run.

Neighbour overlap (`d_extract.py`, centre-sorted), w20–w30:
w20–21 0.43, w21–22 0.44, w22–23 0.32, w23–24 0.36, w24–25 0.42, w25–26 0.51, w26–27 0.57,
w27–28 0.46, w28–29 0.78, w29–30 0.59.

**Low overlap at w18–w19: 0.012** (below the 0.03 flag). With k = 100 kcal/mol/Å² against the barrier
slope, window means sit up to 0.37 Å off centre. w18 (centre −0.70) stays at −1.07, behind w17
(−0.96), and w19 sits at −0.71, which leaves a thin gap on the reactant side of the TS. The next
lowest overlap is w16–w17 at 0.13. Adding a window or using a stiffer k between −0.9 and −0.6 Å
would close the gap.

Statistics: the RC autocorrelation time is 7–14 fs, which gives 179–334 "decorrelated" frames per
window. That count only reflects the fast RC vibration, so the ±0.2 kcal/mol bootstrap error is a
lower bound. The half-vs-half block difference is similar in size.

## Protocol
- Runner: `scripts/d_openmm.py` at main 7bdcb25 (PR #99 plus the #104 keyword fix), unmodified.
  MACE gas v2 core (`models/stage-c-gas-v2/weights.json`, sha256 91a7d541…), emle-engine 2d51459
  default model, electrostatic embedding.
- Embedding cutoff: 12 Å atom-wise (`sire_atomwise_12A`), 1,041–1,165 MM sites per frame.
- Software and checks: sire 2025.2.0 has **no charge switching function**. **0 constraints on the
  solute**, 6,129 on the rigid OPC3 waters.
- MM: PME with a 10 Å cutoff.
- MD: NVT at 300 K, LangevinMiddle γ = 2 ps⁻¹, dt = 1 fs. Seeds: `data/b1/water_seeds` (coordinates +
  velocities).
- Bias: umbrella k_amber·(RC − RC0)² with k_amber = 50. #65 sum wall with r3 = |RC0| + 5.6 Å,
  r4 = r3 + 1 Å, k = 50, including Amber's linear part.
- Engine version: sire 2026.2 cannot be used with this runner. It passes an extra `cell` callback
  argument, switches MM charges by default, and puts h_bonds constraints on the solute.
- Checks before production (w21, 0.5 + 0.5 ps, from main):
  - 35.7 ms/step with one process on an H100.
  - Max s 5.04 Å vs r3 6.0 Å, RC −0.33 ± 0.07 Å; no H moves.
  - MACE vacuum energy inside the callback vs `c_mace_weights.py` (float64, E − ΣE0): |dE| = 7.4e-7 eV.
  - No separate NVE test was run.
- Throughput: 8 runner processes on one H100 at 162 ms/step each in production (≈20 ms/step in
  total). All 46 windows finished in one 1 h 30 min acc_debug job (`scripts/water_openmm/job.sbatch`).

## Files
| file | content |
|---|---|
| `pmf_decorr.txt` | `pmf.py` on `water_ml_decorr.npz`: PMF table with bootstrap errors |
| `pmf_full.txt` | `pmf.py` on all post-equilibration frames (no bootstrap) |
| `block_halves.json` | WHAM barrier from each production half (`scripts/water_openmm/block_halves.py`) |
| `rc_timeseries.npz` | RC and s every step, windows × 5,001 steps (float32) |
| `water_ml_decorr.npz` | decorrelated WHAM input from `d_extract.py` |
| `extraction_manifest.json` | `d_extract.py` (main e832baf, production) manifest: gates, τ, overlap, wall counts |
| `integrity_crosscheck.json` | H topology vs stage A and heavy-atom pairs per window (`scripts/water_openmm/check_integrity.py`) |
| `provenance.json` | versions, digests and settings |
