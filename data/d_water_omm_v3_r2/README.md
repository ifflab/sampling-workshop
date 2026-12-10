# Stage D water ML/MM production frames — replica r2, MACE gas v3 + EMLE, sire/OpenMM (#133)

Run id `d1_water_omm_v3_r2`. All **69 windows (`w00–w68`)** run on 2× RTX A5000 GPUs using the verified `#113`/`#116` `sire/OpenMM + EMLE` stack (main commit `a490990`).

- **Seeding:**
  - Base windows `w00–w45`: seeded from `data/b1/water_seeds/w00.rst7`–`w45.rst7`.
  - Extension windows `w46–w68`: chain-seeded (`w46` ← `w00.rst7`, `w(N+1)` ← `wN/eq.rst7`; the exact starting restarts are submitted in PR #136 under `data/b1/water_seeds/w46.rst7`–`w68.rst7` so `r1` and `r2` share identical seeds).
- **Protocol:** 0.5 ps eq (`500 × 1 fs`) + 5.0 ps prod (`5000 × 1 fs`), capture every 50 steps (100 captures/window), `--seed 2028 --reset-velocities`, `models/stage-c-gas-v3/weights.json` (SHA-256 `51942e80…`), EMLE `emle_qm7_aev.mat` (`0dcfdfa5…`), `system/rc.json`, `system/water.prmtop`, `k_harmonic = 100 kcal/(mol·Å²)`, sum wall `5.6 / 50 / 1.0`, CUDA float32.
- **Extraction (`scripts/d_extract.py`, main `32c264f`):**
  ```bash
  python scripts/d_extract.py <merged_run_dir> --phase water --outdir <out> \
    --ensemble production --grid auto --selection random --n-per-window 100 \
    --seed 2028 --equil-ps 0
  ```
- **Integrity & WHAM summary:**
  - **69/69 windows** present (0 missing, 0 empty), **6,531 snapshots** extracted (`100/window` for 65 windows including `w18–w23`; `7/7/10/7` for outer-extension windows `w62/w65/w67/w68` due to slow `τ ≈ 0.27–0.40 ps` on the outer reactant wall `0.4–1.1 Å` beyond the `−3.73 Å` minimum — an accepted outer-wall sample-count deviation under `d_extract.py`'s no-padding rule, with all `2,500` raw samples/window retained in `water_ml_full.npz`).
  - `topology_gate_passed = True` (`0` broken windows), `integrity_gate_passed = True`, `0` wall contacts.
  - Neighbor overlap: `w46–w00 = 0.555`, min neighbor overlap `0.053` (`w18–w19`).
  - `d_extract.py` built-in WHAM check (80 bins, all 69 windows; single-replica point estimate pending Stage E replica-level uncertainty across `r0–r2`): **ΔF‡ = 26.62 kcal/mol** (vs `r0` ML/MM `25.75 ± 0.31 kcal/mol`; `TS = −0.492 Å`, `reactant_min = −3.734 Å`, `edge_margin = 1.066 Å`, `reactant_edge_warning = null`), **ΔF_rxn = −18.30 kcal/mol** (vs `r0` `−20.23 kcal/mol`).

## Files
| file | content |
|---|---|
| `frames.extxyz` | 6,531 frames, all `selected=1`, atom order of `system/reactant.xyz` |
| `frames_pc_w00-w22.npz`, `frames_pc_w23-w45.npz`, `frames_pc_w46-w68.npz` | point charges (`frame_id`, `offset`, `q`, `pos`) in `b2_io.load_pc` format, split by window range (< 80 MB each, bit-identical) |
| `extraction_manifest.json` | gates, tau, overlap, wall counts, per-frame `snapshot_sha256`, `server_energy_Eh`, `n_mm_sites` |
| `water_ml_full.npz`, `water_ml_decorr.npz` | all / decorrelated RC samples (all 69 centres populated) |
| `part01_done/w00.json`–`w68.json` | per-window Stage D `part01_done.json` markers |
| `split_pc.py`, `join_pc.py` | split/join helpers for the point-charge sidecar |

Join the sidecar parts before passing `--pc` to `b2_make_inputs.py` or `make_stage_e_input.py`:
```bash
python data/d_water_omm_v3_r2/join_pc.py frames_pc.npz data/d_water_omm_v3_r2/frames_pc_w*.npz
```
