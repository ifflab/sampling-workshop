# Stage C `gas-v3` (`seed=2027`) Model-Uncertainty Check on Gas v3 Frames (`#116`, `#124`)

Vacuum MACE predictions from the independent reproducibility seed (`seed=2027`, ZBL + Huber, 120 epochs, `#53` CPU parity passed, descriptor SHA-256 `dad2fad6…5b66`) evaluated on all **5,280** extracted Stage D gas v3 frames (`data/d_gas_v3/r{0,1,2,3}/frames.extxyz`, 1,320 frames per replica, merged in `#124` at `59f5b48`), as agreed on **#116** step 4.

## Files
- `r0/mace_frames.csv`, `r1/mace_frames.csv`, `r2/mace_frames.csv`, `r3/mace_frames.csv`: Stage C format (`frame_id, ..., predicted_energy_eV, ..., solute_sha256, snapshot_sha256, mace_model_sha256`, `float32`). All 5,280 `snapshot_sha256` digests verified exact against each replica's `extraction_manifest.json` (`0` mismatches). `reference_energy_eV` and force-error columns are blank because B2 gas v3 labels are not yet merged.
- `summary.json`: model provenance hashes and per-window `E(seed=2027) − E(seed=2026)` statistics across all 4 replicas × 66 windows.

## Model-Uncertainty Summary (`seed=2027` vs published `seed=2026`)
- Global SD across replicas: `0.812` (`r0`), `0.802` (`r1`), `0.810` (`r2`), `0.843 kcal/mol` (`r3`).
- Mean per-window shift relative to global mean across the 4 replicas:
  - Extended reactant minimum (`w58`): **`+1.390 kcal/mol`** (`+1.447, +1.303, +1.402, +1.407`)
  - Base reactant edge (`w00`): **`+0.024 kcal/mol`** (`+0.001, +0.007, +0.016, +0.071`)
  - TS region (`w20–w22`): **`−1.19` to `−1.34 kcal/mol`** (`w20`: `−1.319`, `w21`: `−1.192`, `w22`: `−1.343`)
  - Product (`w45`): **`+0.577 kcal/mol`**

Consistent with the water v3 check (`#121`), `seed=2027` shifts the TS region down by ~2.6 kcal/mol relative to the extended reactant minimum (`w58`) and ~1.3 kcal/mol relative to `w00`, ready for `reweight.py` in gas Stage E.
