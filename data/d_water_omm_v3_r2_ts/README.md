# Stage D water ML/MM TS densification — replica r2, w19–w23 parts 1–4 (+15 ps each, #133 step 2)

Run id `d1_water_omm_v3_r2_ts`. Extends replica `r2` (`data/d_water_omm_v3_r2/`, merged in PR #137) across the 5 transition-state windows **`w19–w23`** (`rc0 = −0.74, −0.64, −0.54, −0.44, −0.34 Å`) by **+15 ps each** (`part02`–`part04`, 3 × 5 ps continuing from `prod_part01.rst7`), for **20.0 ps total production per window** (`400` captured snapshots/window, `20,000` raw RC samples/window).

- **Protocol:** identical to `data/d_water_omm_v3_r2/` (`scripts/d_openmm.py`, main `2151620`, `models/stage-c-gas-v3/weights.json` SHA-256 `51942e80…`, EMLE `emle_qm7_aev.mat` `0dcfdfa5…`, `system/rc.json`, `system/water.prmtop`, `k_harmonic = 100 kcal/(mol·Å²)`, sum wall `5.6 / 50 / 1.0`, 300 K, 1 fs step, `--seed 2028 --part 2 --parts-to-run 3`, CUDA float32 on 2× RTX A5000 GPUs).
- **Extraction (`scripts/d_extract.py`, main `2151620`):**
  ```bash
  python scripts/d_extract.py <r2_w19_w23_dir> --phase water --grid extended \
    --outdir data/d_water_omm_v3_r2_ts --n-per-window 300 --seed 2028 \
    --allow-missing-windows --run-id d1_water_omm_v3_r2_ts
  ```
- **Integrity & frame summary:**
  - **5/5 windows (`w19–w23`)** complete through `part04` (`0–20 ps`), **1,500 snapshots** extracted (**300/window**; `τ = 0.0126–0.0136 ps`).
  - `integrity_gate_passed = True`, `topology_gate_passed = True` (`0` broken windows), `0` wall contacts.
  - **Overlap with `data/d_water_omm_v3_r2/` (`part01`):** by-part breakdown of the 1,500 selected frames is `part01: 372`, `part02: 367`, `part03: 382`, `part04: 379`. All 372 `part01` frames are exact `snapshot_sha256` duplicates of frames already present in `data/d_water_omm_v3_r2/`; the **1,128 `part02–04` frames** are 100% new. Stage B2 can skip the 372 `part01` frames (reusing their `r2` ORCA labels by `(window_id, step)` or `snapshot_sha256`), and Stage E can replace `r2`'s `w19–w23` with this full 20 ps dataset (`water_ml_full.npz` + 300 frames/window).

## Files
| file | content |
|---|---|
| `frames.extxyz` | 1,500 frames (300/window across `w19–w23`, parts 1–4), all `selected=1`, atom order of `system/reactant.xyz` |
| `frames_pc.npz` | single point-charge sidecar (51 MB, `b2_io.load_pc` format, `< 100 MB` limit — no split needed) |
| `extraction_manifest.json` | gates, tau, wall counts, per-frame `part`, `step`, `snapshot_sha256`, `server_energy_Eh`, `n_mm_sites` |
| `water_ml_full.npz`, `water_ml_decorr.npz` | all (`20,000`/window) and decorrelated RC samples for `w19–w23` (parts 1–4) |
| `part_done/w{19..23}_part{02..04}.json` | Stage D completion markers for all 15 new production parts |
