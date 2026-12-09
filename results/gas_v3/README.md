# Gas-phase ML/MM and DFT/MM-reweighted PMF, MACE gas v3 (#116 step 5)

Frames: stage D gas v3, replicas r0–r3, base + extension grid (66 windows, centres −4.5 to 2.0 Å, 20 frames
per window, #124). Labels: r2SCAN-3c / ORCA 6.1.0 (#126). Model: `models/stage-c-gas-v3` (#115). Model
check: MACE gas v3 seed 2027 on the same frames (#125). All main scripts are unmodified; exact commands are in
`run.sh`, and hashes in `provenance.json`. 300 K, 200 bootstrap resamples (seed 0), no exclusions.

## Barriers (kcal/mol; per replica ± bootstrap SD (valid resamples of 200); last column mean ± SD over replicas, n = 4)

`summary.md` holds the full tables (also the TS top and minimum positions). Short version:

| quantity | 0.05 Å bins | 0.1 Å bins |
|---|---|---|
| ΔF‡ ML/MM, extended minimum | 27.20 ± 0.85 | 26.51 ± 0.87 |
| ΔF‡ DFT/MM, extended minimum | 27.21 ± 1.30 | 26.12 ± 1.01 |
| ΔF‡ ML/MM, base-grid minimum (RC ≥ −2.5 Å) | 25.90 ± 1.00 | 25.32 ± 0.81 |
| ΔF‡ DFT/MM, base-grid minimum | 25.85 ± 1.02 | 24.99 ± 0.86 |
| ΔF‡ DFT/MM − ML/MM, extended | +0.01 ± 0.83 | −0.39 ± 0.23 |
| ΔF_rxn ML/MM | −16.42 ± 1.40 | −16.58 ± 1.07 |
| ΔF_rxn DFT/MM | −16.78 ± 1.47 | −16.99 ± 0.94 |
| valid bootstrap barriers per replica | 47, 147, 86, 97 | 199, 200, 200, 198 |
| per-replica bootstrap SD of ΔF‡ | 0.85–1.22 | 0.90–1.22 |

- **0.05 Å bins leave only 47–147 of 200 resamples valid** (a bin between the reactant minimum and the TS top
  goes empty). Their bootstrap SDs are conditional on those resamples. With 0.1 Å bins 198–200 are valid. The
  extended barriers are 0.1–2.5 kcal/mol lower with 0.1 Å bins than with 0.05 Å (largest: r3 DFT/MM, 27.89 → 25.40).
- The per-replica bootstrap SDs (~1 kcal/mol) are about as large as the spread between replicas.
- ML/MM vs DFT/MM: the reweighting changes ΔF‡ by −0.9 to +1.1 per replica at 0.05 Å and by −0.7 to −0.2 at
  0.1 Å. ΔF_rxn changes by −0.8 to +0.1. Both changes are smaller than the replica spread.
- ΔF‡ ML/MM from 20 frames per window (27.20 ± 0.85) agrees with #124's `pmf.py` on all decorrelated frames
  (27.32 ± 0.80).
- The reactant minimum is at −3.71 to −3.89 Å, 0.6–0.8 Å inside the first centre. The base-grid minimum lies
  0.9–1.8 kcal/mol (0.05 Å) above it. The product minimum is the last bin (2.1 Å), so ΔF_rxn is limited by the
  grid edge, as in #112.
- **Reactant-basin screen** (`reweight.py`): with 20 frames per window it prints UNRESOLVED for 13 of 20
  profiles (4 replicas × 0.05/0.1 Å × ML/DFT, plus the 4 seed-2027 profiles). The edge rise is 2.0–2.5 kcal/mol, and the lower end of
  its bootstrap interval is 1.1–1.8 kcal/mol, at or below 3 kT = 1.79. #124's screen on all decorrelated frames
  passed in all four replicas. The basin is broad and shallow (F within ~2 kcal/mol from −4.5 to −2 Å, `pmf.png`),
  so "UNRESOLVED" reflects a rise that is not significant at this frame count, not a minimum at the grid edge.

## Model-uncertainty check: seed 2026 → seed 2027 (#125), 0.05 Å bins

ML/MM reweighted with dE = E(seed 2027) − E(seed 2026) on the same frames (`seed_npz.py`; dE SD 0.80–0.84
kcal/mol, matching #125). In `reweight_seed2027_*.txt` the "DFT/MM" lines are the seed-2027 profile.

| | r0 | r1 | r2 | r3 | mean ± SD |
|---|---|---|---|---|---|
| ΔF‡ extended, seed 2027 − 2026 | −1.46 | −1.87 | −0.88 | −2.44 | −1.66 ± 0.66 |
| ΔF‡ base grid, seed 2027 − 2026 | −0.48 | −1.06 | −0.63 | −1.32 | −0.87 ± 0.38 |
| ΔF_rxn, seed 2027 − 2026 | +0.15 | −0.15 | −0.03 | −0.75 | −0.20 ± 0.39 |

The seed-to-seed change in ΔF‡ (−1.7) is larger than the DFT/MM − ML/MM change (0 to −0.4).

## Reweighting diagnostics (`windows_*.csv`)
ΔE = E(r2SCAN-3c) − E(MACE v3), per-window SD 0.13–1.13 kcal/mol (overall 0.55–0.58 per replica, #126). No
window is LOW-OVERLAP at `reweight.py`'s threshold (ESS/N < 0.1). Over the other 262 windows ESS/N ≥ 0.28 and the
largest single-frame weight ≤ 0.35. **Two windows have ESS < 5:**

| window | centre, Å | N | ESS | ESS/N | max weight fraction | ΔE SD |
|---|---|---|---|---|---|---|
| r1 w64 | −4.40 | 20 | 2.9 | 0.145 | 0.57 | 0.60 |
| r3 w65 | −4.50 | 20 | 4.8 | 0.240 | 0.42 | 0.67 |

Both sit at the outer end of the extension, 0.6–0.7 Å beyond the reactant minimum. They set the DFT/MM profile
there and enter the barrier only through the WHAM normalisation. They were kept, and their effect was not tested
separately. Neighbour-window overlap of the ML/MM sampling: min 0.057–0.099 per replica (#124 manifests).

## Checks
- Stage C MACE v3 vs the energy stage D recorded (`check_server_*.txt`): max deviation 3e-10 kcal/mol, except one
  r3 frame (w64) at 0.011 kcal/mol, one float32 step at −7358 eV.
- `make_stage_e_input.py`: snapshot check 1320/1320 per replica, wall guard passed. The windows 13–17 and 23–33
  mean-RC warnings (0.20–0.38 Å from the centre, steep flanks) are as in #112.
- `e_summary.py` asserts that its extended barrier and SD equal `reweight.py`'s. On #112's input it reproduces
  24.79 ± 0.53 / 26.92 ± 0.72, and the ΔF_rxn errors 0.81 / 0.96 of #119. `rxn_bootstrap_*.txt` (#119's script)
  gives the same 0.05 Å ΔF_rxn errors.

## Comparison
- Gas v2 (#112, r2 + r3 pooled, base grid only, reactant UNRESOLVED): ML/MM 24.79 ± 0.53, DFT/MM 26.92 ± 0.72.
  The closest v3 numbers are the base-grid barriers, 25.90 ± 1.00 (ML/MM) and 25.85 ± 1.02 (DFT/MM). The v2
  DFT − ML gap of +2.1 is gone in v3 (0.0 to −0.3 at the base grid).
- Water v3 stage E: no PR open at the time of writing.

## Files
| file | content |
|---|---|
| `run.sh` | exact commands (steps 1–4 per replica, step 5 over all) |
| `provenance.json` | main commit, input/output sha256, software, run |
| `stage_c_r*/` | `c_mace_eval.py` output on the labels |
| `input_r*.npz`, `input_seed2027_r*.npz` | `make_stage_e_input.py --phase gas` output; seed-2027 variant |
| `reweight_r*.txt`, `reweight_r*_bin01.txt`, `reweight_seed2027_r*.txt`, `pmf_mlmm_r*.txt` | raw outputs |
| `summary_*.json`, `summary.md`, `summary.csv` | `e_summary.py` / `e_table.py` |
| `pmf_r*.csv`, `windows_r*.csv` (`_bin01` = 0.1 Å) | #112's `tabulate.py` |
| `pmf.svg/png` | profiles, 0.05 Å |
| `check_server.py`, `seed_npz.py`, `e_summary.py`, `e_table.py` | helpers |
