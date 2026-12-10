# Custom `r2SCAN-3c` EMLE Model for Allyl Vinyl Ether (#145)

System-specific electrostatic embedding model (`emle_r2scan3c.mat`) fitted with `EMLETrainer.train` on the 320-frame `r2SCAN-3c` MBIS + analytic dipole polarizability training set from #145 / PR #146.

> **Scope warning:** This model reproduces **r2SCAN-3c/MM** (def2-mTZVPP, no diffuse functions) electrostatic embedding specifically along the allyl vinyl ether Claisen rearrangement path. It is **not** a general-purpose EMLE model and should not be reused outside this system/level of theory.

## Model & Hyperparameters

- **Model file:** `models/emle-custom-r2scan3c/emle_r2scan3c.mat` (`1.9 MB`, SHA-256 `1670fa75b1926b2631b2680fc014e20ff4014b747194aae4fce6508bfdcfc58d`)
- **Inference mode:** `EMLE(model="models/emle-custom-r2scan3c/emle_r2scan3c.mat", alpha_mode="reference")`
- **Training script:** `models/emle-custom-r2scan3c/train_emle.py`
- **Hyperparameters** (selected strictly on the 80-frame hold-out set from `emle145_qm.npz`; see `metrics.json` for the full 7-point IVM/regularization sweep):
  - `ivm_thr = 0.005` → `n_ref = [387, 197, 106]` (H, C, O)
  - `sigma = 0.001`, `l2_reg_thole = 20.0`, `epochs = 250`, `alpha_mode = "reference"`, `dtype = float64`

## Hold-Out Fit Quality (80 Geometries, Stratified)

| Metric | Train (320) | Hold-out (80) |
|---|---|---|
| Atomic charge `q` RMSE | `0.0114 e` | `0.0132 e` (`max 0.0717 e`) |
| Valence width `s` RMSE | `0.0014 bohr` | `0.0015 bohr` |
| Polarizability `α` RMSE (`reference`) | `1.833 bohr³` | `1.904 bohr³` |

## Local Evaluation (Pending Full 200-Frame MN5 `emb_test`)

1. **Exact `E_emb(ORCA) − E_emb(EMLE)` on the 56 locally available `r0` frames of `emb_test` (kcal/mol):**

| Region | n | Default mean | Default SD | Custom mean | Custom SD |
|---|---:|---:|---:|---:|---:|
| R (`w57–60`) | 19 | −1.058 | 1.264 | −0.925 | **0.754** |
| TS (`w19–23`) | 5 | −0.779 | 1.109 | −1.076 | **0.662** |
| P (`w40–43`) | 14 | +0.570 | 1.218 | −0.169 | **0.739** |
| other | 18 | −0.996 | 1.401 | −0.785 | **0.914** |
| ALL | 56 | −0.606 | 1.430 | −0.704 | **0.842** |

   `TS − R` mean `E_emb` error on this 56-frame subset: **`−0.151 kcal/mol`** (`|err| ≤ 0.3`). Full 200-frame `emb_test` (`n = 50` per region) to be reported from MN5 (`emb_test.py`) before any production adoption.

2. **Total `dE = E_DFT − E_ML` (MACE + EMLE) on 3,053 held-out `r0 + r2` water frames (kcal/mol):**

| Region | n | Default mean | Default SD | Custom mean | Custom SD |
|---|---:|---:|---:|---:|---:|
| R (`w57–60`) | 791 | +1.031 | 1.475 | +1.018 | **1.037** |
| TS (`w19–23`) | 1486 | −0.703 | 1.712 | +0.109 | **1.295** |
| P (`w40–43`) | 776 | +2.157 | 1.358 | +1.306 | **1.120** |

   `TS − R` mean total `dE` shifts from **`−1.735`** to **`−0.909 kcal/mol`** (`+0.83 kcal/mol` reduction in TS under-stabilization).

## Adoption Status

This PR adds the candidate model file only and does **not** alter any production script or default EMLE setting. Per #145, replacing the default EMLE requires the full 200-frame `emb_test` pass-criteria report and unanimous 3/3 approval.
