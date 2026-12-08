# Gas-phase held-out errors for Stage C MACE v1

The model was fixed before either cohort was evaluated. The original test contains 350 B1 gas geometries from seven source trajectories held out by the seed-2026 split. The independent chair transition-state (TS) check contains 12 geometries targeted by RC from one additional trajectory. Its source and all 12 frame IDs are absent from training, validation and the original test. Both cohorts use vacuum r2SCAN-3c / ORCA 6.1.0 references. [Model and split](../../models/stage-c-gas-v1/README.md) · [Independent trajectory and selection](../stage_c_ts/README.md)

| Cohort or original-test region | Frames | Sources | Energy MAE / RMSE (eV per frame) | Force MAE / RMSE (eV/Å per component) | Mean / sample SD of ORCA − MACE (kcal/mol) |
|---|---:|---:|---:|---:|---:|
| Original test | 350 | 7 | 0.06422 / 0.07021 | 0.04682 / 0.06347 | −1.478 / 0.662 |
| Reactant side, RC < −1.00 Å | 100 | 2 | 0.04826 / 0.05244 | 0.04027 / 0.05275 | −1.111 / 0.479 |
| Transition region, −1.00 ≤ RC < 0.45 Å | 98 | 2 | 0.07255 / 0.07544 | 0.05011 / 0.06972 | −1.673 / 0.479 |
| Product side, RC ≥ 0.45 Å | 152 | 4 | 0.06934 / 0.07664 | 0.04902 / 0.06567 | −1.594 / 0.766 |
| Original test within 0.10 Å of chair TS | 4 | 1 | 0.05749 / 0.05899 | 0.05501 / 0.07663 | −1.326 / 0.352 |
| Independent TS trajectory | 12 | 1 | 0.06774 / 0.06922 | 0.05405 / 0.07676 | −1.562 / 0.343 |

The RC bands follow Stage C preparation. The chair TS coordinate from the Stage A structure is −0.43289447 Å. The 12 targeted frames span −0.52623 to −0.34556 Å. The narrower ±0.05 Å band contains two original-test frames and six targeted frames. Each frame contributes 42 Cartesian force components. Errors use the published model's absolute energy zero.

## Distribution of energy residuals

Each original held-out window contributes 50 configurations. A negative mean of ΔE = E(ORCA) − E(MACE) means MACE predicts higher energy. The last column shows how strongly single-window importance weights concentrate on these B1/DFTB2 configurations.

| Source window | Mean ΔE (kcal/mol) | SD ΔE (kcal/mol) | Kish effective count / frame count |
|---|---:|---:|---:|
| w06 | −1.159 | 0.483 | 30.30 / 50 |
| w07 | −1.064 | 0.475 | 29.59 / 50 |
| w20 | −1.877 | 0.366 | 34.61 / 50 |
| w23 | −1.457 | 0.497 | 26.15 / 50 |
| w32 | −1.259 | 0.612 | 19.98 / 50 |
| w41 | −1.724 | 0.691 | 18.17 / 50 |
| w43 | −1.806 | 0.875 | 11.16 / 50 |
| Independent TS (w21) | −1.562 | 0.343 | 9.59 / 12 |

At 300 K the calculation uses log weights ℓᵢ = −ΔEᵢ/(kBT), scaled weights wᵢ = exp(ℓᵢ − max ℓ), and N_eff = (Σwᵢ)²/Σwᵢ². It gives equal weight to the input frames before reweighting and includes no time-correlation correction. Window 43 has the widest residual spread and the lowest effective fraction (0.223). This diagnostic describes the B1 geometries only. Production overlap and barrier estimates require equilibrated Stage D trajectories with matched reference labels.

The two CSVs retain native per-frame predictions, errors and snapshot hashes, and add the signed ΔE and RC bands. The JSON contains full-precision pooled, per-source and per-band results, including sample standard deviations in eV and kcal/mol. [Original test](original_heldout.csv) · [Independent TS](independent_ts.csv) · [Metrics](metrics.json) · [Provenance](provenance.json)

## Linux CPU replay

Run from the repository root with the versions in the provenance record. The original evaluations used two CPU threads and float32. The runner copies the tracked model from the fetched `origin/main`. This checkpoint contains nested e3nn TorchScript modules tagged with the original CUDA device. The small launcher maps their unspecified load location to CPU. The evaluator, model bytes and predictions then follow the standard Stage C path.

```sh
git fetch origin main
model=models/stage-c-gas-v1.model
v=validation/stage_c_gas_v1
out=stage-c-v1-replay
mkdir -p "$out"
test "$(git cat-file blob "origin/main:$model" | sha256sum | cut -d' ' -f1)" = 67df93eb8482866f33b1dd16baa4ebf29c138e79555235e215d68fbd4f6e9869 || exit 1
data=6ac583cec161a8e976a0923bb3173611fd6c0eee
git cat-file blob "$data:data/gas.extxyz" > "$out/gas.extxyz"
git cat-file blob "$data:data/stage_c_ts_gas.extxyz" > "$out/stage_c_ts_gas.extxyz"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
python scripts/c_prepare.py "$out/gas.extxyz" --reference-xyz system/reactant.xyz --seed 2026 --out "$out/prepared"
python "$v/run_mace_cpu.py" scripts/c_mace_eval.py --device cpu --model "$model" --test "$out/prepared/test.extxyz" --out "$out/test"
python "$v/run_mace_cpu.py" scripts/c_mace_eval.py --device cpu --model "$model" --test "$out/stage_c_ts_gas.extxyz" --out "$out/ts"
python "$v/heldout_report.py" --repo . --prepared "$out/prepared" --heldout-dir "$out/test" --challenge-file "$out/stage_c_ts_gas.extxyz" --challenge-dir "$out/ts" --out "$out/results"
```
