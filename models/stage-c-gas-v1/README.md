# Stage C gas-only vacuum MACE, version 1

This checkpoint predicts the total vacuum energy (eV) and Cartesian forces (eV/Å) of a 14-atom allyl vinyl ether configuration. It was fitted to B2 r2SCAN-3c / ORCA 6.1.0 vacuum labels on B1 gas-phase configurations. The fitted geometries span RC -2.686 to +2.094 Å. Water embedding and the proposed extended reactant grid require separate validation. [Stage C proposal](https://github.com/ifflab/sampling-workshop/issues/8)

## Known gas dynamics limitation

The v1 model has no validated chair-path production trajectory or gas-phase PMF. In the three-window pilot, w21 stayed near its target difference RC while d(O3,C4) and d(C1,C6) reached 12–13 Å. The fragments had separated by the end of equilibration. An independent 10 ps w21 run in #57 confirmed the same failure, reaching 28.95 and 29.32 Å respectively. [Pilot geometry checks](../../validation/stage_d_gas_pilot/README.md) · [Independent w21 run](https://github.com/ifflab/sampling-workshop/issues/55#issuecomment-7520398463)

## Data and validation

The grouped split assigns each source trajectory to one partition. Each original frame and its assignment are listed in [split_manifest.csv](split_manifest.csv).

| Partition | Frames | Source trajectories | Frames within 0.10 Å of the chair TS |
|---|---:|---:|---:|
| train | 1585 | 32 | 21 |
| valid | 350 | 7 | 0 |
| test | 350 | 7 | 4 |

The chair TS has RC −0.43289 Å. The 350 grouped test frames and 12 independently sampled chair-TS frames were reserved for evaluation after this checkpoint merges into `main`. Checkpoint and model selection used the validation partition, which has no frames within 0.10 Å of the chair TS. [Independent TS validation set](../../validation/stage_c_ts/README.md)

## Candidate selection

Both candidates started from the same seed and used the same split. We tried a higher energy weight after the baseline fit. Before the second fit, we set the selection rule to require a lower total-energy validation RMSE than baseline and a validation force-component RMSE of at most 0.10 eV/Å. The selected candidate was **energy100**.

| Candidate | Energy / force weights | Epoch selected / epochs run | Energy RMSE (eV/configuration) | Energy RMSE (meV/atom) | Force-component RMSE (eV/Å) | Elapsed (s) |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 1 / 100 | 13 / 20 | 0.24470 | 17.479 | 0.08186 | 288.95 |
| energy100 | 100 / 100 | 31 / 32 | 0.06830 | 4.879 | 0.06299 | 456.55 |

The published checkpoint has a validation MAE of 0.06056 eV per configuration and 0.04661 eV/Å per Cartesian force component. Each configuration has 14 atoms. The table counts epochs from 1. MACE logs count from 0. Both fits took 745.497 s on one RTX 4070 Laptop GPU. Including 62.85 s of earlier smoke tests, Stage C used 808.35 GPU-seconds before held-out evaluation.

## Reproduce the fits

Use a Linux checkout of training and data commit `6ac583cec161a8e976a0923bb3173611fd6c0eee` with the MACE, PyTorch and ASE versions in the provenance record. The environment’s `bin` directory supplied the CUDA assembler. Run each candidate in a new output directory. The published file is the native `stage_c.model` from the selected fit. [Source hashes, full settings and one-line runner diff](provenance.json)

```sh
export PATH="$CONDA_PREFIX/bin:$PATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
revision=6ac583cec161a8e976a0923bb3173611fd6c0eee
python -B scripts/c_prepare.py data/gas.extxyz --reference-xyz system/reactant.xyz \
  --out prepared --seed 2026
python -B scripts/c_train.py --prepared prepared --run-dir baseline-fit \
  --data-commit "$revision" --device cuda --dtype float32 \
  --seed 2026 --batch-size 16 --epochs 20 --minutes 14.5
sed 's/"energy_weight": 1[.]0,/"energy_weight": 100.0,/' scripts/c_train.py > scripts/c_train_energy100.py
echo '6fb4a61935690e37980a2bbe23115e1357319c1142836bb606f539a8070de0b2  scripts/c_train_energy100.py' | sha256sum -c -
python -B scripts/c_train_energy100.py --prepared prepared --run-dir energy100-fit \
  --data-commit "$revision" --device cuda --dtype float32 \
  --seed 2026 --batch-size 16 --epochs 32 --minutes 9.75
```

The distributed model SHA-256 is `67df93eb8482866f33b1dd16baa4ebf29c138e79555235e215d68fbd4f6e9869`. The prepared EXTXYZ files and split assignments were independently reproduced from the pinned Git blobs. The published split CSV uses LF line endings. Both assignment-file hashes are in the provenance record. [Model file](../stage-c-gas-v1.model)
