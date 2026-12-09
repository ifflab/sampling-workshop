# Gas-phase ML/MM PMF and DFT/MM-reweighted PMF, MACE gas v2: PRELIMINARY

Steps 4 and 5 of the gas pipeline in #55. Frames: stage D gas v2 replicas r2 and r3 (#103). Labels:
r2SCAN-3c / ORCA 6.1.0 (#107). Model: `models/stage-c-gas-v2` (descriptor sha256 `91a7d541…`).

**This is not a final result.**
- v2 showed short- and long-range failures in three of the four D replicas: r0 w18 fell into an energy hole
  (#102), r1 w00 lost the C6 H atoms (#103), and r3 w32 lost the carbonyl O (below). Only r2 and r3 are used here.
- Only the base grid (46 windows, centres -2.5 to 2.0 A) is included. The extended reactant (RC < -2.5 A) is not
  sampled. In every run the reactant-basin screen prints UNRESOLVED. The basin is flat from -2.6 to -2.0 A, and
  the DFT/MM minimum sits in the first bin (-2.60 A, below the first centre). Read every barrier as a lower bound.
- The product minimum also sits near the top of the grid (1.8 to 2.1 A). The relaxed product has RC = +3.74 A,
  so ΔF_rxn is limited by the grid edge too.
- v3 is pending (#98).

## Results (300 K, 200 bootstrap resamples, 0.05 A bins, TS search window -1.0 to 0.5 A)

| input | frames | ΔF‡ ML/MM | ΔF‡ DFT/MM | valid bootstrap barriers (ML / DFT) | ΔF_rxn ML/MM | ΔF_rxn DFT/MM |
|---|---|---|---|---|---|---|
| r2 + r3 | 1820 | 24.79 ± 0.53 | 26.92 ± 0.72 | 199 / 199 of 200 | -17.28 | -16.56 |
| r2 | 920 | 24.12 ± 0.71 | 25.82 ± 0.86 | 129 / 130 of 200 | -18.29 | -18.38 |
| r3 (no w32) | 900 | 25.85 ± 0.70 | 29.03 ± 1.03 | 105 / 101 of 200 | -16.11 | -13.42 |

All values are in kcal/mol. ΔF‡ is the barrier from the scripts (top inside the TS window minus the lowest F to
its left). The TS top is at RC -0.40 to -0.43 A (r2 ML/MM: -0.56 A). ΔF_rxn is `pmf.barrier()` on the same profiles. The
scripts give no bootstrap error for it; the per-bin F error at the product minimum is 0.2 to 0.3 kcal/mol, and at
the reactant minimum 0.8 to 1.6 kcal/mol. The single-replica error bars are conditional on 50 to 65% of the
resamples. In the rest, a resample left a bin between the reactant minimum and the TS top empty.

r2 vs r3: the DFT/MM barriers differ by 3.2 kcal/mol (ML/MM: 1.7), while the stated errors are 0.9 and 1.0
kcal/mol. Most of the gap comes from the reactant basin. With each profile zeroed at its product minimum, the
mean F over RC < -2 A is 18.9 (r2) vs 14.2 (r3) kcal/mol for DFT/MM (ML/MM 18.7 vs 16.4). The TS tops are 44.2 vs
42.5 (ML/MM 42.4 vs 42.0). The bootstrap errors assume uncorrelated frames, so they underestimate
the real spread.

## Reweighting diagnostics (`windows_*.csv`)
ΔE = E(r2SCAN-3c) - E(MACE v2) per frame. Without r3 w32 it ranges from -2.7 to +6.2 kcal/mol, with an overall
SD of 1.0 kcal/mol. In the combined input, the per-window mean ΔE runs from -1.24 (w0) to +1.22 (w21) kcal/mol,
and the per-window SD from 0.29 to 1.36 (w16) kcal/mol. ESS/N is at least 0.21 (w40) and the largest single-frame
weight fraction is at most 0.30 (w17). No window is flagged LOW-OVERLAP (threshold ESS/N < 0.1). Single replicas:
ESS/N at least 0.17 (r2 w40) and 0.23 (r3 w23); largest weight fraction 0.46 (r2 w40) and 0.40 (r3 w43). The
stage C energies match the energies stage D recorded for the same frames (`server_energy_Eh`) to < 1e-9 kcal/mol.

## Exclusions
- r0, r1: not in the data (#102, #103).
- **r3 window 32 (20 frames)**: C2-O3 is broken in all 20 frames (2.9 to 7.0 A, against 1.21 A in the product).
  r2SCAN-3c minus MACE is +181 to +210 kcal/mol there. `filter_windows.py` removes these frames from the label
  file before `make_stage_e_input.py`. `make_stage_e_input.py` has no exclude option, so this filter is the only
  extra step. The stage C table keeps the 20 frames. r2 w32 (20 frames) covers the window in the combined input.
- Topology screen (`topology_check.txt`). First, the `d_extract.py` whole-molecule gate (H partners, X-H ≤ 1.6 A,
  heavy pairs ≥ 1.0 A): 0 broken frames in r2 and r3. That gate does not catch the r3 w32 break. Second, a
  heavy-atom bond check. C1-C2, C2-O3, C4-C5 and C5-C6 must each stay below 1.3× the reference length, from
  `system/reactant.xyz` for centres < 0 and `system/product.xyz` for centres ≥ 0. The reactive bonds O3-C4 and
  C1-C6 are not checked. Only r3 w32 fails. The largest ratio in r2 is 1.15 (C5-C6, w24). No other window is
  excluded.

## Files
| file | content |
|---|---|
| `run.sh` | exact commands, from the repository root |
| `provenance.json` | main commit, input/output sha256, software, exclusions |
| `stage_c_r2/`, `stage_c_r3/` | `c_mace_eval.py` output (`mace_frames.csv`, `mace_metrics.json`), all 920 frames each |
| `input_{r2,r3,r2r3}.npz` | `make_stage_e_input.py` output (production, random selection); `r2r3` = `merge_npz.py` of the two |
| `reweight_*.txt`, `pmf_mlmm_*.txt` | raw `reweight.py` / `pmf.py` output |
| `pmf_*.csv`, `windows_*.csv`, `pmf.svg/png` | tables and plot (`tabulate.py`) |
| `topology_check.py`, `filter_windows.py`, `merge_npz.py`, `tabulate.py` | the small helper steps |

Notes:
- `pmf.py` on r3 alone stops with `EmptyWindowError: a window has no (weighted) samples inside the histogram
  range` (`pmf_mlmm_r3.txt`), because w32 is empty. The r3 ML/MM numbers come from `reweight.py`, which drops
  empty windows. For r2 and r2+r3, `pmf.py` and `reweight.py` give the same ML/MM barrier.
- `make_stage_e_input.py` warns that the mean RC of windows 14-18 and 23-33 lies 0.22 to 0.38 A from the window
  centre (`make_input_*.log`). With k = 100 kcal/mol/A² on the steep flanks of the barrier this is expected; the
  window ids were checked against the frame IDs.
- `c_mace_eval.py` evaluates in float32, as stage D did.
- The rc.json `umbrella.extension` windows are not used (no `--phase`), so the coverage screen is judged at the
  base grid's first centre, -2.5 A.
