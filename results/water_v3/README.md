# Water v3 ML/MM PMF and DFT/MM-reweighted PMF, MACE gas v3 + EMLE (OpenMM route)

#116 step 5, water branch. Frames: 6506 stage D v3 frames (100 per window in 65 windows, 6 in w18) of the
sire/OpenMM ML/MM run with base + extension windows (#120). Labels: r2SCAN-3c / ORCA in the stage D point
charges (#123). ML/MM: MACE gas v3 (`models/stage-c-gas-v3`, sha256 `51942e80…`) + default EMLE embedding.
Model check: MACE gas v3 seed 2027 on the same frames (#121). Same scripts and layout as
`results/water_v2_prelim_reweighted` (#119), plus the water extension grid (`--phase water`, 69 centres,
-4.8 to 2.0 A; w66-68 were not run and have no frames). 300 K, 200 bootstrap resamples (seed 0), no exclusions.

## Results (kcal/mol, ± bootstrap SD, 1 replica)

| quantity | 0.05 A bins (133) | 0.1 A bins (66) |
|---|---|---|
| ΔF‡ ML/MM, extended minimum | 25.74 ± 0.48 | **26.10 ± 0.50** |
| ΔF‡ DFT/MM, extended minimum | 27.45 ± 1.68 | **26.32 ± 1.71** |
| ΔF‡ ML/MM, base-grid minimum (RC ≥ -2.5 A) | 24.50 ± 0.36 | 24.72 ± 0.36 |
| ΔF‡ DFT/MM, base-grid minimum | 26.85 ± 1.31 | 26.32 ± 1.30 |
| ΔF‡ DFT/MM − ML/MM, extended | +1.71 | +0.22 |
| ΔF_rxn ML/MM | -20.09 ± 0.66 | -19.46 ± 0.67 |
| ΔF_rxn DFT/MM | -16.01 ± 2.06 | -16.26 ± 2.15 |
| reactant minimum ML / DFT (A) | -3.754 / -3.207 | -3.774 / -2.270 |
| TS top ML / DFT (A) | -0.470 / -0.321 | -0.466 / -0.466 |
| valid bootstrap resamples (barrier, base barrier, ΔF_rxn) | 200 / 200 / 200 of 200 | 200 / 200 / 200 of 200 |
| seed-2027 reweighted ΔF‡, extended (ML/MM seed 2026 → 2027) | 23.88 ± 0.61 | not run |

The 0.1 A bins are the headline, as in gas v3 (#127). **The 0.05 and 0.1 A bins now agree within one
bootstrap SD**: ML/MM 25.74 vs 26.10 (Δ 0.36, SD ~0.5), DFT/MM 27.45 vs 26.32 (Δ 1.13, SD ~1.7). In #119 they
differed by 3.8 kcal/mol for DFT/MM, with only 58-59 of 200 resamples valid at 0.05 A. Here every resample is valid
at both widths. The two widths are not independent tests (same frames). The DFT − ML differences have no
paired error bar.

The DFT/MM reactant basin is flat from about -3.9 to -2.0 A (`pmf.png`), so its minimum moves between widths
(-3.21 vs -2.27 A), while the barrier changes by only 1.1. At 0.1 A the DFT/MM extended and base-grid minima are the
same bin. The ML/MM reactant minimum is at -3.75 A, 1.4 below the base-grid minimum.

Sources: `barriers.txt`, `barriers_bins0p1.txt`, `barriers_seed2027.txt` (`barriers_bootstrap.py`, which asserts
that its barrier SD equals `reweight.py`'s), `rxn_bootstrap.txt` (#119 helper, same ΔF_rxn as `barriers.txt`),
`reweight_*.txt`. ML/MM check: `pmf.py` on these 6506 frames gives 25.74 ± 0.48 (`pmf_mlmm_water.txt`); #120 got
25.75 ± 0.31 from all decorrelated frames.

## Model uncertainty: seed 2027 (#121)

`input_seed2027.npz` replaces ΔE by E_vac(seed 2027) − E_vac(seed 2026); EMLE is the same and cancels. The
per-frame shift is +1.54 ± 0.82 kcal/mol (mean ± SD, n = 6506). Reweighted to seed 2027, the extended barrier
drops from 25.74 ± 0.48 to 23.88 ± 0.61 (**−1.86**), the base-grid barrier from 24.50 to 23.39, and ΔF_rxn moves
from -20.09 to -19.95 (0.05 A). The seed change in ΔF‡ is larger than the DFT/MM − ML/MM change at 0.1 A (+0.22)
and similar to it at 0.05 A (+1.71). Gas v3 (#127) found −1.66 ± 0.66 (n = 4).

## Comparison

| | ΔF‡ ML/MM | ΔF‡ DFT/MM | notes |
|---|---|---|---|
| water v3, 0.1 A, extended (this) | 26.10 ± 0.50 | 26.32 ± 1.71 | 1 replica, bootstrap SD |
| water v3, 0.05 A, extended (this) | 25.74 ± 0.48 | 27.45 ± 1.68 | |
| water v3 ML/MM, #120 | 25.75 ± 0.31 | – | all decorrelated frames, 0.05 A |
| water v2, #119, 0.05 A | 23.42 ± 0.80 | 28.62 ± 1.46 | base grid only, 58-59/200 valid |
| water v2, #119, 0.1 A | 22.31 ± 0.71 | 24.81 ± 1.45 | base grid only |
| gas v3, #127, 0.1 A, extended | 26.51 ± 0.87 | 26.12 ± 1.01 | mean ± SD over 4 replicas |
| gas v3, #127, 0.05 A, extended | 27.20 ± 0.85 | 27.21 ± 1.30 | 47-147/200 valid per replica |
| gas v3 ML/MM, #124 | 27.32 ± 0.80 | – | n = 4 |
| gas v2, #112, 0.05 A | 24.79 ± 0.53 | 26.92 ± 0.72 | base grid only |

Solvent effect ΔΔF‡ = water − gas (v3, extended minimum). Error = water bootstrap SD ⊕ gas SEM (SD/√4); in
brackets, with the gas replica SD instead.

| bins | ΔΔF‡ ML/MM | ΔΔF‡ DFT/MM |
|---|---|---|
| 0.1 A | -0.41 ± 0.66 (± 1.00) | +0.20 ± 1.78 (± 1.99) |
| 0.05 A | -1.46 ± 0.64 (± 0.98) | +0.24 ± 1.80 (± 2.13) |
| 0.1 A, base-grid minimum | -0.60 ± 0.54 (± 0.89) | +1.33 ± 1.37 (± 1.56) |

At 0.1 A neither level of theory shows a solvent effect beyond the error: |ΔΔF‡| ≤ 0.4 with SD 0.7-1.8. The water
error is one replica; gas shows a replica SD of 0.9-1.0, which the water bootstrap SD does not include.

## UNRESOLVED flag

`reweight.py` and `pmf.py` print UNRESOLVED for every profile (edge resolved in 0/200 resamples). The reason is
the planned grid: the lowest planned window (w68, -4.8 A) has no frames, and the histogram ends at -4.42 A
(w65, centre -4.5 A), so it does not span the lower edge band. The profile itself encloses the reactant
minimum: the lowest populated bin lies above the reactant minimum by

| | ML/MM | DFT/MM |
|---|---|---|
| 0.05 A (lowest bin -4.401 A) | 8.92 | 10.75 |
| 0.1 A (lowest bin -4.376 A) | 7.47 | 8.43 |

all well above 3 kT = 1.79 (v2, #119: 0.68 / 1.74). So the flag reflects the missing w66-68, not an open
reactant basin. I have not patched the screen. Read the barriers as resolved by this edge-rise evidence, not
by the screen.

## Reweighting diagnostics (`windows_water.csv`, `reweight_water.txt`)

ΔE = [E_vac(r2SCAN-3c) − E_vac(MACE)] + [e_int(r2SCAN-3c) − e_int(EMLE)] per frame. Per-window mean ΔE runs from
-1.42 to +2.77 and per-window SD from 0.93 to 2.06 kcal/mol (v2: SD 0.86-2.41). ESS runs from 1.1 (w20) to 23.1
(w44) per 100 frames, median 7.7. **42 of 66 windows are flagged LOW-OVERLAP** (ESS/N < 0.1): w1-8, 10, 11, 14-17,
19-23, 25, 26, 28, 36-39, 41, 43, 45, 46, 48, 50-53, 55, 57-60, 62, 63. The flag uses ESS/N, so it fires more at
N = 100 than at v2's N = 20 (12 of 46). Absolute ESS is 1.1-23.1 here against 1-9.5 in v2. The worst windows:

| w | centre (A) | ESS | max w | | w | centre (A) | ESS | max w |
|---|---|---|---|---|---|---|---|---|
| 20 | -0.5 | 1.1 | 0.94 | | 22 | -0.3 | 1.7 | 0.75 |
| 53 | -3.3 | 1.3 | 0.87 | | 60 | -4.0 | 1.8 | 0.75 |
| 58 | -3.8 | 1.6 | 0.80 | | 57 | -3.7 | 2.0 | 0.70 |

"max w" is the largest single-frame share of the window's DFT/MM weight. w20 and w22 sit next to the TS top
(-0.47 A); one frame carries 0.94 of w20's weight. That limits the DFT/MM barrier and drives its SD (1.7 vs 0.5
for ML/MM). Neighbour overlap in the stage D ML/MM run: min 0.13 (w16-w17), w18-w19 0.44 (#120).

**w18 (n = 6)**: ESS 3.2 (ESS/N 0.53, not flagged), max w 0.43, mean RC -0.97 A (centre -0.7). Dropping it changes
the central barriers by at most 0.12 (`drop_w18_check.txt`: 0.1 A ML/MM 26.10 → 25.99, DFT/MM 26.32 → 26.30;
0.05 A 25.74 → 25.62, 27.45 → 27.42). This check is central values only, without bootstrap.

## Inputs and checks
- Stage C: `c_mace_eval.py --charges` (float32, as stage D) and `c_emle.py` (float64) on the #123 labels.
  `check_server.txt`: for all 6506 frames, MACE + EMLE − `server_energy_Eh` is the constant ΣE0 (-7357.8296 eV).
  The max deviation is 0.0105 kcal/mol (SD 0.0037), and MM site counts equal the stage D manifest. c_emle ran
  emle-engine 2d51459, the stage D version (#119 used 4925a37 locally). MACE vacuum energy MAE vs r2SCAN-3c is 0.058 eV
  (1.33 kcal/mol, `stage_c/mace_metrics.json`). The EMLE vs r2SCAN-3c e_int MAE is 1.29 kcal/mol, above c_emle's
  1.0 threshold (`stage_c/emle.json`; v2: 1.23).
- `make_stage_e_input.py` (production, `--run-id d1_water_omm_v3`, `--phase water`): the warnings are the 3 empty
  windows (66-68) and mean RC 0.21-0.41 A from the centre in w13-16, 18, 23-32 and 65 (`make_input.log`). That is
  the k = 100 kcal/mol/A² flank effect seen in #112, #113 and #119.
- Topology (`topology_check.txt`, #112 helper via `topo_ext.py` for the extended grid): 0 problem windows; largest
  bond ratio 1.155 (C5-C6, w24).

## Provenance
`run.sh` holds the exact commands, run from the repository root at main a7e7427. They were executed across three
MN5 jobs with the same commands. Their batch files are in `jobs/` (account and environment path replaced by
placeholders):
- `jobs/stageE.sbatch`, job 49929802: steps 0-2 and the 0.05 A reweight. Cancelled during the 0.1 A reweight:
  `reweight.py` is single-threaded, at about 70 min per pass.
- `jobs/stageE_par.sbatch`, job 49930997: the 0.1 A reweight and the seed-2027 input and reweight, written to a
  side directory and copied unchanged (same sha256).
- `jobs/stageE_par2.sbatch`, job 49932468: the rest of steps 3-5 (pmf.py, rxn_bootstrap, barriers x3, tabulate,
  plot), with independent steps run concurrently.

An earlier job (49929630) stopped before stage C because `c_mace_eval.py` needs the git ref `origin/main`. The run
directory was then made a git checkout of a7e7427, with no file changes. `drop_w18_check.py` was run separately.
Software (stage D water env): mace-torch 0.3.17, e3nn 0.4.4, torch 2.6.0, emle-engine 1.0.0+660.g2d51459. Hashes
are in `provenance.json`.

## Files
| file | content |
|---|---|
| `run.sh`, `jobs/` | exact commands; batch files of the three jobs |
| `provenance.json` | main commit, input/helper/output sha256, software |
| `stage_c/` | `c_mace_eval.py` and `c_emle.py` output |
| `check_server.txt`, `topology_check.txt`, `make_input.log` | checks |
| `input_water.npz`, `input_seed2027.npz`, `seed2027_input.txt` | stage E inputs (`seed2027_input.py`) |
| `reweight_water.txt`, `reweight_water_bins0p1.txt`, `reweight_seed2027.txt`, `pmf_mlmm_water.txt` | raw `reweight.py` / `pmf.py` output |
| `barriers*.txt`, `rxn_bootstrap.txt` | `barriers_bootstrap.py` and #119 `rxn_bootstrap.py` output |
| `pmf_water*.csv`, `windows_water*.csv` | tables (`results/gas_v2_prelim/tabulate.py`); the two windows files are identical |
| `drop_w18_check.py`, `drop_w18_check.txt` | barriers without w18 |
| `topo_ext.py`, `drop_empty.py` | topology screen on the extended grid; pmf.py input without empty windows |
| `plot.py`, `pmf.svg/png` | water v3 vs water v2 (#119) and gas v2 (#112), 0.05 A |
