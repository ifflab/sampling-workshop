# Stage C `gas-v3` (`seed=2027`) Model-Uncertainty Check on Water v3 Frames (`#116`, `#120`)

Vacuum MACE predictions from the independent reproducibility seed (`seed=2027`, ZBL + Huber, 120 epochs, `#53` CPU parity passed) evaluated on all **6,506** extracted Stage D water v3 frames (`data/d_water_omm_v3/frames.extxyz`, merged in `#120` at `2527cb7`), as agreed on **#116** step 4.

## Files
- `mace_frames.csv` (2.0 MB, SHA-256 `ece226181830b961e85a1f37fa7f5966fa491bb2660c0116956d64c50c8214e5`): Stage C format (`frame_id, ..., predicted_energy_eV, ..., solute_sha256, snapshot_sha256, mace_model_sha256`). All 6,506 `snapshot_sha256` digests verified exact against `data/d_water_omm_v3/extraction_manifest.json` (`0` mismatches). `reference_energy_eV` and force-error columns are blank because B2 water v3 labels are not yet merged.
- `summary.json`: model provenance hashes and per-window `E(seed=2027) − E(seed=2026)` statistics across all 66 windows (`w00–w65`).

## Model-Uncertainty Summary (`seed=2027` vs published `seed=2026`)
- Global offset `⟨E(2027) − E(2026)⟩ = +1.539 kcal/mol` (arbitrary energy zero), global SD `= 0.819 kcal/mol`.
- Per-window mean shift relative to global mean spans `−1.499` (`w22`, TS) to `+1.353 kcal/mol` (`w57–w58`, extended reactant basin):

| Window | Mean RC (Å) | n | `Δ(2027 − 2026)` rel. global mean (kcal/mol) | Within-window SD (kcal/mol) |
|---|---:|---:|---:|---:|
| `w58` (ext. reactant min) | −3.791 | 100 | +1.334 | 0.342 |
| `w46` (ext. join) | −2.579 | 100 | +0.020 | 0.304 |
| `w00` (base reactant edge) | −2.490 | 100 | −0.048 | 0.227 |
| `w18` | −0.973 | 6 | −1.455 | 0.236 |
| `w20` (TS) | −0.541 | 100 | −1.379 | 0.474 |
| `w21` (TS) | −0.333 | 100 | −1.390 | 0.568 |
| `w22` (TS) | −0.127 | 100 | −1.499 | 0.459 |
| `w32` | +0.919 | 100 | −0.321 | 0.240 |
| `w45` (product) | +2.007 | 100 | +0.242 | 0.253 |

Relative to the extended reactant basin (`w58`), `seed=2027` shifts the TS region (`w20–w22`) down by ~2.7 kcal/mol compared to `seed=2026` (~1.3 kcal/mol relative to `w00`), quantifying the ML/MM seed spread that DFT/MM reweighting removes in Stage E.
