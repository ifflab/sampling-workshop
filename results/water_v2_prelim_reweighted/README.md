# Water ML/MM PMF and DFT/MM-reweighted PMF, MACE gas v2 + EMLE (OpenMM route): PRELIMINARY

Water analogue of `results/gas_v2_prelim` (#112). Frames: the 920 stage D frames (20 per window, random,
decorrelated) of the sire/OpenMM ML/MM run (#113), extracted in #114. Labels: r2SCAN-3c / ORCA 6.1.0 in
the stage D point charges (#117). ML/MM: MACE gas v2 (`models/stage-c-gas-v2`, sha256 `91a7d541…`) +
default EMLE electrostatic embedding (`emle_qm7_aev.mat`, sha256 `0dcfdfa5…`).

**This is not a final result.**
- v2 model. It is superseded by #116.
- Base grid only (46 windows, centres -2.5 to 2.0 A). The extended reactant windows (46-68) were not run.
  The reactant-basin screen prints UNRESOLVED in every run. Read every barrier as a lower bound.
- w18-w19 neighbour overlap in the stage D run is 0.012 (#113, below the 0.03 flag).
- 20 frames per window. At 0.05 A bins only 58-59 of 200 resamples give a barrier (see below).

## Results (300 K, 200 bootstrap resamples, TS search window -1.0 to 0.5 A)

| bins | ΔF‡ ML/MM | ΔF‡ DFT/MM | valid barriers (ML / DFT) | ΔF_rxn ML/MM | ΔF_rxn DFT/MM | valid ΔF_rxn (ML / DFT) | TS top ML / DFT |
|---|---|---|---|---|---|---|---|
| 0.05 A (default, as #112) | 23.42 ± 0.80 | 28.62 ± 1.46 | 58 / 59 of 200 | -19.16 ± 1.11 | -18.35 ± 2.97 | 53 / 58 of 200 | -0.55 / -0.55 A |
| 0.1 A (`--bins 48`) | 22.31 ± 0.71 | 24.81 ± 1.45 | 199 / 199 of 200 | -18.98 | -18.03 | not run | -0.58 / -0.48 A |

kcal/mol. ΔF‡ and its error are from `reweight.py`. ΔF_rxn is `pmf.barrier()[2]` (lowest F right of the
top minus lowest F left of it). Its error comes from `rxn_bootstrap.py`, which repeats `pmf.bootstrap`'s
resamples (seed 0) and asserts that its barrier SD equals `reweight.py`'s. On the #112 gas input it reproduces
24.79 ± 0.53 / 26.92 ± 0.72 and gives ΔF_rxn -17.28 ± 0.81 (ML/MM) and -16.56 ± 0.96 (DFT/MM). The 0.05 A errors
are conditional on the ~29% of resamples that give a value.

**The 0.05 A DFT/MM barrier depends on one sparse bin.** The TS top sits in the bin at RC -0.554 A, which
holds 1 of the 920 frames. There F_DFT/MM = 46.97, against 41.16 and 44.32 in the two neighbouring bins. In
w20 (centre -0.5 A) one frame (RC -0.42 A) carries 0.99 of the window's DFT/MM weight. The bins at -0.55 and
-0.01 A each hold one frame, so most resamples leave a bin on the reactant-to-TS path empty. That is why only
58-59 of 200 resamples are valid. With 0.1 A bins, 199 of 200 resamples are valid and the DFT/MM barrier is
3.8 kcal/mol lower (the ML/MM barrier is 1.1 lower). The bin width changes ΔF_rxn by less than 0.4 kcal/mol.

ML/MM check against #113: 23.7 ± 0.2 kcal/mol from 179-334 decorrelated frames per window (top at -0.53 A),
ΔF_rxn -19.1. The 20-frame subset gives 23.42 ± 0.80 and -19.16.

## Comparison with gas (#112, r2 + r3, 0.05 A bins)

| | ΔF‡ ML/MM | ΔF‡ DFT/MM | DFT − ML | ΔF_rxn ML/MM | ΔF_rxn DFT/MM |
|---|---|---|---|---|---|
| gas (#112) | 24.79 ± 0.53 | 26.92 ± 0.72 | +2.1 | -17.28 ± 0.81 | -16.56 ± 0.96 |
| water, 0.05 A | 23.42 ± 0.80 | 28.62 ± 1.46 | +5.2 | -19.16 ± 1.11 | -18.35 ± 2.97 |
| water, 0.1 A | 22.31 ± 0.71 | 24.81 ± 1.45 | +2.5 | -18.98 | -18.03 |

With each profile zeroed at its global minimum (product basin), water lies above gas for RC < -1.2 A by 1.1-2.7 kcal/mol (ML/MM) and
1.1-4.8 kcal/mol (DFT/MM, 0.05 A bins) (`pmf.png`). The reactant minimum is not resolved in either phase, so the water − gas difference of the
barriers is not yet meaningful.

## Reweighting diagnostics (`windows_water.csv`, `reweight_water.txt`)

ΔE = [E_vac(r2SCAN-3c) − E_vac(MACE)] + [e_int(r2SCAN-3c) − e_int(EMLE)] per frame (`make_stage_e_input.py`).
It ranges from -6.95 to +6.61 kcal/mol, with an overall SD of 1.82 (gas #112: 1.0). The per-window mean runs from
-2.84 (w5) to +1.87 (w33), and the per-window SD from 0.86 (w0) to 2.41 (w16). ESS/N runs from 0.05 (w20, w42) to
0.47 (w0). The largest single-frame weight fraction is 0.19 (w0) to 0.99 (w20). **12 of 46 windows are flagged
LOW-OVERLAP** (ESS/N < 0.1): w5, 7, 10, 14, 17, 18, 20, 23, 35, 39, 41, 42. In #112 no gas window was flagged.
The stage C EMLE vs B2 e_int MAE is 1.23 kcal/mol (`stage_c/emle.json`, above c_emle's 1.0 threshold).

| w | centre | ⟨ΔE⟩ | SD | ESS/N | max w | flag | | w | centre | ⟨ΔE⟩ | SD | ESS/N | max w | flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | -2.5 | -1.58 | 0.86 | 0.47 | 0.19 |  || 23 | -0.2 | -0.77 | 1.60 | 0.07 | 0.80 | LOW |
| 1 | -2.4 | -1.54 | 1.47 | 0.26 | 0.33 |  || 24 | -0.1 | +0.08 | 1.18 | 0.18 | 0.43 |  |
| 2 | -2.3 | -2.40 | 1.08 | 0.35 | 0.25 |  || 25 | +0.0 | -0.12 | 1.02 | 0.23 | 0.38 |  |
| 3 | -2.2 | -2.54 | 1.52 | 0.14 | 0.44 |  || 26 | +0.1 | +0.14 | 1.33 | 0.36 | 0.22 |  |
| 4 | -2.1 | -1.49 | 1.22 | 0.27 | 0.36 |  || 27 | +0.2 | +0.20 | 1.03 | 0.33 | 0.27 |  |
| 5 | -2.0 | -2.84 | 1.62 | 0.06 | 0.90 | LOW || 28 | +0.3 | +1.51 | 1.20 | 0.29 | 0.32 |  |
| 6 | -1.9 | -2.67 | 1.41 | 0.23 | 0.32 |  || 29 | +0.4 | +0.62 | 1.31 | 0.17 | 0.46 |  |
| 7 | -1.8 | -1.97 | 1.37 | 0.09 | 0.76 | LOW || 30 | +0.5 | +0.84 | 1.38 | 0.20 | 0.46 |  |
| 8 | -1.7 | -1.25 | 1.32 | 0.13 | 0.59 |  || 31 | +0.6 | +0.35 | 1.05 | 0.11 | 0.65 |  |
| 9 | -1.6 | -1.85 | 1.24 | 0.25 | 0.36 |  || 32 | +0.7 | -0.44 | 1.27 | 0.27 | 0.37 |  |
| 10 | -1.5 | -0.60 | 1.64 | 0.06 | 0.95 | LOW || 33 | +0.8 | +1.87 | 1.60 | 0.30 | 0.26 |  |
| 11 | -1.4 | -1.05 | 1.49 | 0.15 | 0.40 |  || 34 | +0.9 | +0.60 | 1.20 | 0.21 | 0.42 |  |
| 12 | -1.3 | -1.25 | 1.23 | 0.27 | 0.31 |  || 35 | +1.0 | +0.20 | 1.08 | 0.10 | 0.71 | LOW |
| 13 | -1.2 | -0.86 | 1.41 | 0.12 | 0.64 |  || 36 | +1.1 | +1.23 | 1.12 | 0.34 | 0.29 |  |
| 14 | -1.1 | -0.41 | 1.33 | 0.06 | 0.91 | LOW || 37 | +1.2 | +0.07 | 1.41 | 0.12 | 0.58 |  |
| 15 | -1.0 | +1.14 | 1.98 | 0.21 | 0.42 |  || 38 | +1.3 | +0.57 | 1.58 | 0.10 | 0.69 |  |
| 16 | -0.9 | +1.33 | 2.41 | 0.24 | 0.36 |  || 39 | +1.4 | +0.16 | 1.76 | 0.09 | 0.75 | LOW |
| 17 | -0.8 | -1.06 | 1.74 | 0.09 | 0.74 | LOW || 40 | +1.5 | +0.01 | 1.34 | 0.23 | 0.36 |  |
| 18 | -0.7 | -0.76 | 1.47 | 0.10 | 0.68 | LOW || 41 | +1.6 | -0.10 | 1.39 | 0.08 | 0.77 | LOW |
| 19 | -0.6 | -0.37 | 1.39 | 0.15 | 0.53 |  || 42 | +1.7 | +0.20 | 1.53 | 0.05 | 0.98 | LOW |
| 20 | -0.5 | -0.63 | 1.96 | 0.05 | 0.99 | LOW || 43 | +1.8 | +1.00 | 1.21 | 0.32 | 0.25 |  |
| 21 | -0.4 | +0.57 | 1.88 | 0.11 | 0.59 |  || 44 | +1.9 | +0.39 | 1.20 | 0.16 | 0.48 |  |
| 22 | -0.3 | +0.10 | 1.77 | 0.24 | 0.30 |  || 45 | +2.0 | +0.73 | 1.58 | 0.20 | 0.37 |  |

ΔE in kcal/mol. "max w" is the largest single-frame share of the window's weight. Only one global shift enters the
weights, so the absolute level of ΔE does not matter.

UNRESOLVED (all four runs): at 0.05 A the reactant minimum is at RC -2.19 A (ML/MM) and -2.04 A (DFT/MM). The
edge rise is 0.68 / 1.74 kcal/mol, with a 2.5% bound of 0.32 / 0.76, all below 3 kT = 1.79.

## Inputs and checks
- ML/MM energy source. The scripts take stage C evaluations, not the stage D `server_energy_Eh`. MACE vacuum comes
  from `c_mace_eval.py --charges` (float32, as stage D) and EMLE static + induced from `c_emle.py` (float64), both
  on the B2 labels and the B2 point-charge sidecar. `check_server.txt`: for all 920 frames, MACE + EMLE −
  `server_energy_Eh` equals the constant ΣE0 of the solute (-7358.0981 eV; stage D stores E − ΣE0). The max deviation
  is 0.012 kcal/mol (SD 0.004), and the MM site counts equal the stage D manifest. So the stage C energies are the
  ML/MM energies sampled in stage D, although c_emle ran emle-engine 4925a37 rather than 2d51459 (same model file).
- `make_stage_e_input.py` (production, `--run-id d1_water_omm_prelim`, `--extraction-manifest`). The pc check,
  snapshot check (920/920) and wall guard pass. The warning that the mean RC of w14-16, 18, 23-32 lies 0.21-0.38 A
  from the centre is the k = 100 kcal/mol/A² flank effect seen in #112 and #113.
- Topology (`topology_check.txt`, #112 helper). 0 frames fail the `d_extract.py` gate or the heavy-atom bond
  stretch check. The largest ratio is 1.13 (C1-C2, w23). No exclusions.

## Files
| file | content |
|---|---|
| `run.sh` | exact commands, from the repository root |
| `provenance.json` | main commit, input/output sha256, software |
| `stage_c/` | `c_mace_eval.py` (`mace_frames.csv`, `mace_metrics.json`) and `c_emle.py` (`emle.json`) output |
| `check_server.py`, `check_server.txt` | stage C vs stage D ML/MM energies |
| `input_water.npz`, `make_input.log` | `make_stage_e_input.py` output |
| `reweight_water.txt`, `reweight_water_bins48.txt`, `pmf_mlmm_water.txt` | raw `reweight.py` (0.05 / 0.1 A) and `pmf.py` output |
| `rxn_bootstrap.py`, `rxn_bootstrap.txt` | ΔF_rxn bootstrap errors (0.05 A) |
| `pmf_water.csv`, `windows_water.csv` | tables (`results/gas_v2_prelim/tabulate.py`) |
| `plot.py`, `pmf.svg/png` | water vs gas (#112) profiles |
| `topology_check.txt` | `results/gas_v2_prelim/topology_check.py` output |
