# Stage C training and evaluation

This workflow fits a vacuum MACE potential to the isolated solute labels from both gas- and water-sampled geometries. It evaluates electrostatic embedding separately on water frames. The training and embedding checks answer different parts of [proposal #8](https://github.com/ifflab/sampling-workshop/issues/8).

## Inputs

Use the B2 labelled solute EXTXYZ files from a recorded commit on `main`. Positions and the reaction coordinate are in Å, energies are in eV, and forces are in eV/Å. Each frame carries `frame_id`, `source_id`, `phase`, `window_id`, `rc`, `level`, `energy_vac` and per-atom `forces_vac`. Water frames also have `energy_emb` for the same geometry in the ORCA point-charge field. The original water sidecars map `frame_id` to charge slices with `offset`, `q` (elementary charges) and `pos` (Å).

## Prepare and train

Run these commands from the repository root. Replace the example filenames and Git revision with the actual B2 inputs. Preparation needs Python, NumPy and ASE. Training also needs PyTorch and `mace-torch`. Use a CUDA build of PyTorch for the laptop GPU.

```sh
python scripts/c_prepare.py data/gas.extxyz data/water.extxyz --out prepared --seed 2026 --reference-xyz system/reactant.xyz
python scripts/c_train.py --prepared prepared --run-dir c-run --data-commit B2_COMMIT --device cuda --minutes 90
```

By default, `c_prepare.py` requires `r2SCAN-3c / ORCA 6.1.0` on every frame. For an all-6.1.1 batch, pass `--level "r2SCAN-3c / ORCA 6.1.1"`. For a mixed batch, pass `--allow-benchmarked-orca-versions` to accept exactly those two r2SCAN-3c levels. Each frame keeps its original `level`, and the split report counts frames by level in each split. The cross-cluster comparison covered eight single points. [ORCA benchmark in #4](https://github.com/ifflab/sampling-workshop/issues/4#issuecomment-7516615895)

Preparation warns when a phase within a split has no frames in a reaction-coordinate region. It writes all splits and reports their counts in `coverage.json`. Training defaults to `--dtype float32`. Use `--dtype float64` for double precision. The selected precision is recorded in `training.json` under `settings.default_dtype`.

Keep each source trajectory or independent block in one split. Inspect `prepared/split_manifest.csv` and `prepared/coverage.json` for the phase and reaction-coordinate coverage of each split before fitting. The coverage record includes SHA-256 hashes for the original B2 input files and the optional stage A geometry. The geometry check verifies the ordered element sequence. Verify the identities of same-element atoms against the agreed mapping upstream. The runner reads only the training and validation files. It uses the training-set average to set the energy offset for this fixed composition. Atom-specific offsets cannot be identified from a single stoichiometry.

Set `--minutes` to the remaining allowance for this invocation. The workshop budget is under two GPU-hours in total, including smoke tests, retries and evaluation. Record each run's time before starting another. Use a new run directory each time. Start with the default batch size of four and reduce it if needed. For a synthetic interface check, use `--smoke --epochs 1` in place of `--data-commit B2_COMMIT`.

`training.json` records the code and data revisions, SHA-256 of the actual training and validation files, MACE settings, package versions, wall time and completion status. Keep the split manifest with the model. Inspect publication-bound records for local paths. Open a PR with the trained model and its provenance before loading its checkpoint for held-out evaluation.

## Held-out checks

```sh
git fetch origin main
python scripts/c_mace_eval.py --test prepared/test.extxyz --model models/stage-c.model --out evaluated
python scripts/c_emle.py prepared/test.extxyz --charges data/water_pc.npz --output evaluated/emle_metrics.json
```

The MACE evaluator reads the model from the fetched `origin/main` revision. It writes `mace_frames.csv` and `mace_metrics.json` with total-energy errors per configuration and force-component errors, pooled and broken down by phase.

The embedding command requires `emle-engine` with its default model resources. It evaluates the static plus induced electrostatic energy for the neutral solute using the same MM charges as each reference calculation. The reference is `energy_emb - energy_vac`; GAFF2 Lennard–Jones energy is added on the MM side of the simulation. The JSON includes per-frame predictions and the held-out MAE in eV and kcal/mol. An MAE above 1 kcal/mol calls for assessing the inputs for an embedding refit and reserving independent evaluation data. The free-energy barrier is evaluated separately in stage E.

## Evaluate stage D frames for a production PMF

Use equilibrated frames sampled by the stage D ML/MM umbrella run, selected independently of prediction error within each window. Have B2 label those frames and retain their frame IDs, source IDs, and water point-charge sidecar. Verify the MACE model revision and EMLE parameters against the sampling run. The B1 DFTB/MM holdout serves model validation and diagnostic comparisons.

Stage E requires one common reference `level` per phase analysis. Use the same ORCA version for all production labels within each phase.

The commands below take the original B2 outputs directly. Replace `data/water.extxyz` and its sidecar with the files for the stage D run. Both predictors read the same solute geometries. MACE evaluates the solute in vacuum and uses the sidecar to identify the water snapshot. EMLE evaluates the electrostatic interaction with those sites.

```sh
git fetch origin main
python scripts/c_mace_eval.py --test data/water.extxyz --charges data/water_pc.npz --model models/stage-c.model --out evaluated/water
python scripts/c_emle.py data/water.extxyz --charges data/water_pc.npz --output evaluated/water/emle_metrics.json
```

In `mace_frames.csv`, `predicted_energy_eV` and `reference_energy_eV` are the vacuum energies. In `emle_metrics.json`, `predicted_eV` and `reference_eV` are the embedding energies. Both reports use stage E's `make_stage_e_input.snapshot_digest` for `snapshot_sha256`, covering the ordered solute atoms and coordinates plus the ordered water charges and site coordinates. Stage E joins on `frame_id` and verifies the snapshot against the original B2 inputs.

For a random subset of decorrelated frames in each window, replace `STAGE_D_RUN_ID` with the production run ID. Pass the `rc.json` that records the actual stage D window centres, harmonic force constant and sampling temperature. The example uses `system/rc.json` when all three settings match that run.

```sh
python scripts/make_stage_e_input.py data/water.extxyz --mace-csv evaluated/water/mace_frames.csv \
  --emle-json evaluated/water/emle_metrics.json --pc data/water_pc.npz --out evaluated/water/stage_e.npz \
  --ensemble production --run-id STAGE_D_RUN_ID --selection random --rc-json system/rc.json
```

For gas-phase production, run the MACE evaluator on the gas EXTXYZ with its own output directory. Pass that EXTXYZ and `--mace-csv` to stage E with the gas run's `rc.json`. Gas frames use the solute-only snapshot and vacuum energy difference. Use `--ensemble diagnostic` for checks on B1 seed frames. For either phase, choose PMF histogram bounds that cover the observed reaction coordinates in all retained windows. [Stage E analysis guide](../scripts/stage_e_README.md)
