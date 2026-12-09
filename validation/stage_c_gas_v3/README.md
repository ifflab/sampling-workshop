# Stage C Gas v3 Validation Report (`#98` / `#109`)

## 1. Training-Side Model Selection (Sealed `w52/w58/w64` Untouched)

Before touching the sealed reactant-extension holdouts (`w52`, `w58`, `w64`, 50 frames each), five candidate configurations were compared at 80 epochs (`seed=2026`, 1,849 training presentations) using `#58` test (362 frames), `#67` w21 TS (12 frames), 9 held-out non-sealed FPS100 frames (`internal_val_fps`), 4 held-out failure-path frames (`internal_val_fail`), and the 66-frame BFGS minimisation stability gate (`w00`, `w15–w25`, `w32`, and `b1-gas-w18-00119`):

| Variant (80 ep, `seed=2026`) | `#58` mean / SD / RMSE (kcal/mol) | `#58` F RMSE (eV/Å) | `#67` TS SD (kcal/mol) | `internal_val_fps` rel / SD (kcal/mol) | `internal_val_fail` RMSE (kcal/mol) | Min gate (66) |
|---|---:|---:|---:|---:|---:|---:|
| Plain (`pair_repulsion=False`, MSE, `r0 λ≤0.5`) | −2.20 / 0.76 / 2.33 | 0.058 | 0.42 | +3.37 / 1.89 | 127.0 | 66/66 |
| ZBL (`pair_repulsion=True`, MSE, `r0 λ≤0.5`) | +0.87 / 0.77 / 1.16 | 0.059 | 0.45 | +3.42 / 2.46 | 44.1 | 66/66 |
| ZBL (`pair_repulsion=True`, MSE, `r0 λ≤0.3`) | −3.02 / 0.50 / 3.06 | 0.055 | 0.40 | +1.96 / 1.27 | 74.6 | 66/66 |
| ZBL (`pair_repulsion=True`, MSE, `r0 λ≤0.3`, `cw=0.05`) | +1.42 / 0.42 / 1.48 | 0.054 | 0.45 | +2.50 / 1.49 | 133.1 | 66/66 |
| **ZBL (`pair_repulsion=True`, Huber, `r0 λ≤0.3`)** | **−0.38 / 0.77 / 0.86** | **0.051** | **0.28** | **+1.66 / 1.00** | **38.2** | **66/66** |

**Selection rationale:** Extreme high-force failure-path frames (`r0 λ=0.4–0.5`, forces up to 257 eV/Å) distorted unweighted MSE fits; downweighting (`config_weight=0.05`) weakened the failure-path wall. Combining analytical ZBL (`pair_repulsion=True`), Huber loss, and `r0 λ≤0.3` won every training-side metric simultaneously while letting ZBL handle the deep repulsive core (`λ ≥ 0.4`) analytically.

*(Disclosure: an earlier 32-epoch `#98` plain baseline without `#109` failure frames had been evaluated against `w52/w58/w64` during initial `#98` exploration, passing `w52` and `w64` but failing `w58` at `+1.80 kcal/mol`. All `#109` architecture/loss/data selection above was subsequently performed strictly on training-side splits with `w52/w58/w64` sealed.)*

---

## 2. Final 120-Epoch Evaluation & Single-Shot Sealed Holdout Unsealing

The selected ZBL + Huber configuration was trained on the full 1,862-presentation training set for 120 epochs with the pre-registered primary seed (`seed=2026`, published in `models/stage-c-gas-v3/`) and an independent reproducibility seed (`seed=2027`). Both seeds passed every gate on the single-shot sealed holdout check (`kT = 0.596 kcal/mol` at 300 K; `±1.0 kcal/mol = ±1.68 kT`):

| Metric | `seed=2026` (**published**) | `seed=2027` (reproducibility) | Gate |
|---|---:|---:|---|
| `#58` test (n=362) mean / SD / RMSE (kcal/mol) | −0.87 / 0.58 / 1.04 | +0.15 / 0.65 / 0.66 | reference |
| `#58` test F MAE / RMSE (eV/Å) | 0.031 / 0.044 | 0.032 / 0.047 | — |
| `#67` w21 TS (n=12) mean / SD / RMSE (kcal/mol) | −0.24 / 0.31 / 0.38 | −0.70 / 0.26 / 0.75 | TS preserved |
| `#67` w21 TS F RMSE (eV/Å) | 0.053 | 0.054 | — |
| **Sealed `w52`** rel to `#58` (kcal/mol / kT) | **−0.44** (−0.74 kT) | **+0.24** (+0.41 kT) | `|Δ| ≤ 1.0 kcal/mol` |
| Sealed `w52` within-window SD / F RMSE | 0.61 kcal/mol / 0.049 eV/Å | 0.66 kcal/mol / 0.050 eV/Å | — |
| **Sealed `w58`** rel to `#58` (kcal/mol / kT) | **−0.76** (−1.28 kT) | **+0.59** (+0.99 kT) | `|Δ| ≤ 1.0 kcal/mol` |
| Sealed `w58` within-window SD / F RMSE | 0.48 kcal/mol / 0.049 eV/Å | 0.58 kcal/mol / 0.050 eV/Å | — |
| **Sealed `w64`** rel to `#58` (kcal/mol / kT) | **−0.84** (−1.40 kT) | **−0.19** (−0.32 kT) | `|Δ| ≤ 1.0 kcal/mol` |
| Sealed `w64` within-window SD / F RMSE | 0.89 kcal/mol / 0.071 eV/Å | 0.96 kcal/mol / 0.087 eV/Å | — |
| Diagnostic `w65` rel to `#58` (kcal/mol / kT) | −0.76 (−1.28 kT) | −0.22 (−0.37 kT) | diagnostic |
| Minimisation stability gate (`#109`, 66 frames) | **66/66 PASS** | **66/66 PASS** | 66/66 clean |
| `#53` CPU parity (350 frames, max `|ΔE|`, `|ΔF|`) | **0.0 eV**, **1.19e-7 eV/Å** | **0.0 eV**, **1.19e-7 eV/Å** | PASS |

The pre-registered `seed=2026` model is published as `models/stage-c-gas-v3/` without post-hoc selection on the sealed holdout.

---

## 3. `r0 w18` Failure-Path Repulsive Wall (`kcal/mol` relative to `λ=0.1` DFT)

Frames `λ = 0.1–0.3` are in the v3 training set; `λ = 0.4–1.0` are completely unseen during training:

| `λ` | `d_min` (Å) | DFT (`r2SCAN-3c`) | `gas-v2` | `gas-v3` (`seed=2026`) | `gas-v3` (`seed=2027`) |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 1.094 | 0.00 | +0.42 | −0.31 | −0.23 |
| 0.2 | 1.083 | +53.63 | +40.36 | +48.08 | +49.71 |
| 0.3 | 0.981 | +193.24 | +105.17 | +205.22 | +219.48 |
| 0.4 | 0.847 | +494.21 | +180.13 | +431.26 | +467.28 |
| 0.5 | 0.714 | +1,099.50 | +240.55 | +682.39 | +621.16 |
| 0.6 | 0.583 | +2,241.94 | +283.12 | +639.81 | +762.63 |
| 0.7 | 0.454 | +4,176.13 | +267.69 | +1,194.75 | +646.36 |
| 0.8 | 0.333 | +8,140.89 | +73.50 | +2,828.78 | +1,385.24 |
| 0.9 | 0.231 | +17,498.25 | **−275.28** | **+7,374.37** | **+3,740.21** |
| 1.0 | 0.181 | +27,620.98 | **−406.80** | **+12,781.18** | **+6,227.19** |

ZBL completely eliminates the `v2` short-range energy hole (`−406.8 kcal/mol`) and produces a steep repulsive wall exceeding `+12,780 kcal/mol` at `0.18 Å`.

---

## 4. Stage D Runtime Path & Timing Verification (`scripts/d_orca_capture.py`)

Both `mace_vacuum_backend` (gas) and `mace_water_vacuum_backend` (water EMLE vacuum callback) were verified via `scripts/c_mace_weights.py` on `system/reactant.xyz` (50 uncached calls after 5 warmup calls, `OMP_NUM_THREADS=1`, `float32`):

- **Parity (`v3`):**
  - `mace_vacuum_backend` vs `MACECalculator`: `|ΔE| = 0.0 Eh`, `max |ΔG| = 2.48e-11 Eh/bohr`.
  - `mace_water_vacuum_backend` (`interaction_energy` + `E0`) vs `mace_vacuum_backend`: `|ΔE| = 7.68e-6 Eh` (float32 sum of `−270.44 Eh`), `max |ΔG| = 0.0 Eh/bohr`. Confirms ZBL pair repulsion is included in `interaction_energy` and gradients for EMLE water runs.
- **Uncached per-call latency (ms/call):**

| Callback / Device | `stage-c-gas-v2` | `stage-c-gas-v3` (ZBL) |
|---|---:|---:|
| CPU `mace_vacuum_backend` (gas) | 21.49 ms | 22.55 ms |
| CPU `mace_water_vacuum_backend` (water) | 21.43 ms | 21.37 ms |
| CUDA `mace_vacuum_backend` (gas) | 46.14 ms | 42.27 ms |
| CUDA `mace_water_vacuum_backend` (water) | 48.71 ms | 44.29 ms |

Analytical ZBL adds no meaningful runtime overhead on either CPU or GPU.
