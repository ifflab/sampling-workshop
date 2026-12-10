# #145: EMLE training data at r2SCAN-3c (allyl vinyl ether, Claisen TS path)

Reference data for a system-specific EMLE model. The model must reproduce **r2SCAN-3c/MM** embedding, the level of the
B2 labels. r2SCAN-3c (def2-mTZVPP) has no diffuse functions, so absolute polarizabilities are low; this is intended.
Do not reuse the model as a general one.

- `select_geoms.py`: 400 solute geometries from the 24,342 B2-labelled water frames (r0–r2 main sets plus 20 ps TS sets),
  by farthest-point sampling on inverse interatomic distances. 100 (25%) are forced from w17–w25 (TS region). The 20%
  hold-out is stratified by region. Also picks 200 water frames not used in training for the embedding test
  (50 each R w57–60, TS w19–23, P w40–43, other). Frame IDs are `<b2 work dir>/<frame>`. Output: `selection.json`,
  `train.xyz` (320), `holdout.xyz` (80). Seed 145.
- `mkinp.py`, `qm.sbatch`: ORCA 6.1.0 `! r2SCAN-3c TightSCF MBIS` with `%elprop Polar 1` (gas phase) for train and hold-out.
  The embedding-test frames get a plain gas SP (E_vac), to pair with the existing point-charge SP (E_pc).
- `parse.py` writes `emle145_qm.npz`. Keys `train_*` / `holdout_*`: `z`, `xyz` (Å), `s` (MBIS valence width, bohr),
  `q_core`, `q_val`, `alpha` (3×3, bohr³), `E` (Eh), `id`, `window`. Keys `emb_test_*`: `Evac`, `id`, `region`, `window`.
  The charges follow emle's ORCAParser convention: q_val = −(MBIS valence population), q_core = q − q_val.
  ORCA's built-in MBIS gives the widths directly, so HORTON is not needed.

Checks: all 600 ORCA runs terminated normally. Σq per molecule |max| 1.8e-4. α is symmetric, isotropic mean 63.7 ± 4.2 bohr³.
s ranges from 0.35 to 0.55 bohr.

Pass criteria for the fitted model (fixed in #145 before fitting), on the 200 embedding-test frames:
TS − R mean embedding error ≤ 0.3 kcal/mol (default model: +0.95, #141), and dE SD ≤ 1.0 kcal/mol in the TS windows.
