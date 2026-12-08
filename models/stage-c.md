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
