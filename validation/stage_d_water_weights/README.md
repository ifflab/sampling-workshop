# Water parity for the numeric Stage C model

The numeric callback reproduces EMLE’s native MACEEMLE water energy origin. Its vacuum term is the direct MACE interaction energy in eV converted to Hartree. EMLE supplies the static and induced embedding energy and the gradients of both with respect to QM atoms and MM sites. The ORCA-compatible outputs contain energy in Hartree and gradients in Hartree/bohr. The reference model, descriptor, numeric weights, EMLE parameters and snapshot hashes are recorded in [results.json](results.json).

| Test on identical input | Ordered MM sites | Largest energy difference (eV) | Largest QM gradient difference (eV/Å) | Largest MM gradient difference (eV/Å) |
|---|---:|---:|---:|---:|
| #54 TS, sander atomwise 12 Å | 1,081 | 1.12 × 10⁻⁶ | 2.76 × 10⁻⁶ | 0 |
| #54 TS, whole-water 12 Å | 1,206 | 1.12 × 10⁻⁶ | 2.67 × 10⁻⁶ | 0 |
| Six sander captures, saved output vs the other backend | 1,125–1,127 | 8.11 × 10⁻⁷ | 2.49 × 10⁻⁶ | 2.58 × 10⁻¹¹ |

The preset maximum was 10⁻⁵ eV for energy and 10⁻⁵ eV/Å for every QM and MM gradient component. On each TS field the two backends agreed exactly on the static and induced energies. The atomwise and whole-water fields are distinct inputs with different total charge and embedding energy.

The local CPU check used AmberTools 24 sander, the server, client and Python modules from EMLE commit `2d51459ec948a178ad8e99596b288bc8d509f952` (1.0.0+660), NNPOps, MACE 0.3.17, e3nn 0.4.4, torch 2.6.0 and float32. CUDA was hidden. The native reference used the previously published CPU remapping adapter solely for its SHA-pinned checkpoint. In the recorded run each backend used three 1 fs NVT steps under the w21 restraint, initialized from the same intact 18 Å Stage A water restart, without minimization or equilibration. The Stage D base seed was 7101. The sum-wall restraint was disabled. Native and numeric launches took 12.86 s and 7.18 s respectively, including server startup. This exercises the interface on the Stage A start structure and does not measure w21 sampling stability.

## Reproduce the checks

From the repository root, use an environment containing the pinned EMLE source, its matching model resources and both `emle-server` and its ORCA client on `PATH`. The native reference requires a compatible NNPOps build. The two stored TS fixtures can be checked directly.

```sh
export CUDA_VISIBLE_DEVICES=-1 EMLE_NO_RESOURCE_CHECK=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python -B validation/stage_d_water_weights/compare.py --out water-ts-parity.json
```

To repeat the two three-step checks, run the commands below in Bash. The full native module is used only by the reference process. Use a fresh output directory for each run.

```sh
for mode in native numeric; do
    model=models/stage-c-gas-v1/weights.json
    if [ "$mode" = native ]; then model=models/stage-c-gas-v1.model; fi
    run="$PWD/water-parity-$mode"
    python -B scripts/d_prepare.py --phase water --windows 21 --device cpu --no-sum-wall \
        --run-id "w71$mode" --mace-model "$PWD/$model" --outdir "$run" \
        --min-steps 0 --eq-steps 0 --prod-steps 3 --seed 7101 \
        --capture-stride 1 --dumpave-stride 1 --ntwx 1 --ntwr 1 --ntpr 1
    if [ "$mode" = native ]; then
        D_VERIFIED_MODEL="$PWD/$model" D_CPU_REMAP_AUDIT="$run/native-audit.jsonl" \
        PYTHONPATH="$PWD/validation/stage_d_gas_pilot/cpu_native${PYTHONPATH:+:$PYTHONPATH}" \
        bash "$run/run_window.sh" water 21 --skip-min --skip-eq
    else
        bash "$run/run_window.sh" water 21 --skip-min --skip-eq
    fi
done
python -B validation/stage_d_water_weights/compare.py --out water-parity.json \
    --native-captures water-parity-native/water/w21/snapshots \
    --numeric-captures water-parity-numeric/water/w21/snapshots
```

The comparator reads the ordered point charges and coordinates from each capture, evaluates both backends, and compares the opposite backend to the recorded `.engrad` and `.pcgrad`. It starts a fresh calculator pair for each trajectory. EMLE pads point-charge arrays to the largest field seen by that server, which can affect float32 reduction order. The six capture hashes and individual errors are in the report.
