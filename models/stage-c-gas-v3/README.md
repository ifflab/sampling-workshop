# Stage C Gas-Phase MACE Model (`stage-c-gas-v3`)

Weights-only numeric release for proposals **#98** and **#109**, replacing `stage-c-gas-v2` as the in-vacuo MACE backend for Stage D gas and water ML/MM umbrella sampling.

## Key Changes from `stage-c-gas-v2`
- **Training data (1,862 presentations):**
  - Full `stage-c-gas-v2` training set (1,738 presentations)
  - All 81 non-sealed reactant-extension frames from `data/gas_reactant_extension_fps100.extxyz` (`#90`; sealed windows `w52`, `w58`, `w64` strictly excluded)
  - 43 Stage D failure-path frames (`#109`, `#111`, `#107`):
    - `r0 w18` short-range wall onset (`λ = 0.1, 0.2, 0.3` from `data/v2_failure_paths.extxyz`, 3 frames)
    - `r1 w00` reactant-side excursion (`data/v2_failure_paths.extxyz`, 20 frames)
    - `r3 w32` product-side excursion (`data/d_gas_v2_labels/r3.extxyz`, 20 frames)
- **Architecture & loss (`#109`):**
  - Identical `ScaleShiftMACE` backbone (`num_interactions=2`, `hidden_irreps=32x0e+32x1o`, `correlation=2`, `r_max=5.0`, `float32`) with analytical ZBL short-range pair repulsion enabled (`pair_repulsion=True`).
  - Huber loss (`--loss huber`), `energy_weight=100.0`, `forces_weight=100.0`, 120 epochs, pre-registered primary seed `2026`.
  - Selected strictly on training-side splits (`#58` test, `#67` TS, and held-out internal FPS/failure splits) before evaluating the sealed `w52/w58/w64` holdouts once.

## Verification Summary (Published `seed=2026`)
- **`#53` numeric parity (350 frames, CPU `float32`):** PASS (`max |ΔE_total| = 0.0 eV`, `max |ΔE_inter| = 0.0 eV`, `max |ΔF| = 1.19e-7 eV/Å`).
- **Sealed reactant-extension holdouts (relative to `#58` test mean; gate `±1.0 kcal/mol = ±1.68 kT`):**
  - `w52`: **−0.44 kcal/mol** (`−0.74 kT`, SD `0.61 kcal/mol`, F RMSE `0.049 eV/Å`) — **PASS**
  - `w58`: **−0.76 kcal/mol** (`−1.28 kT`, SD `0.48 kcal/mol`, F RMSE `0.049 eV/Å`) — **PASS**
  - `w64`: **−0.84 kcal/mol** (`−1.40 kT`, SD `0.89 kcal/mol`, F RMSE `0.071 eV/Å`) — **PASS**
  - `w65` (diagnostic): **−0.76 kcal/mol** (`−1.28 kT`, SD `0.82 kcal/mol`, F RMSE `0.061 eV/Å`)
- **`#58` test (362 frames):** mean `−0.87 kcal/mol`, SD `0.58 kcal/mol`, RMSE `1.04 kcal/mol`, F RMSE `0.044 eV/Å`.
- **`#67` w21 TS (12 frames):** mean `−0.24 kcal/mol`, SD `0.31 kcal/mol`, RMSE `0.38 kcal/mol`, F RMSE `0.053 eV/Å`.
- **Minimisation stability gate (`#109`, 66 frames):** **66/66 PASS** (`min_heavy_pair = 1.207 Å`, `b1-gas-w18-00119` clean).
- **`r0 w18` short-range wall (`λ = 1.0`, `d_min = 0.181 Å`, unseen in training):** `+12,781 kcal/mol` (vs `v2` energy hole `−406.8 kcal/mol`).
- **Independent second seed (`seed=2027`):** also passes every gate (`w52 = +0.24`, `w58 = +0.59`, `w64 = −0.19`, `w65 = −0.22 kcal/mol`, `66/66` minimisations clean).

See `validation/stage_c_gas_v3/README.md` and `validation/stage_c_gas_v3/summary.json` for full tables, training-side selection ablations, failure-path curves, and Stage D callback benchmarks.

## Loading
```python
from scripts.c_mace_weights import load_calculator
calc = load_calculator("models/stage-c-gas-v3/weights.json", device="cpu", dtype="float32")
```
- Format: `stage-c-gas-v3-mace-npz-v1`
- Pinned versions: `mace-torch==0.3.17`, `e3nn==0.4.4`
- Descriptor SHA-256: `51942e808bd4e702ee126a789cb1cdcb0ebb551f8fd0d8c4a7c994aa6e2a96ec`
- Weights SHA-256: `1c2d4f9a0282ef5ddf6919882ae0d76f276f42ae1321b6ad6c13f1f3caf8a001`
