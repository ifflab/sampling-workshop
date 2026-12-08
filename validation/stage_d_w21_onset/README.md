# Onset of gas-phase w21 dissociation

The replay of the w21 equilibration from [pilot #56](https://github.com/ifflab/sampling-workshop/issues/56) first sampled both reactive distances above 2.5 Å at 120 fs and above 4.0 Å at 185 fs. No configuration in the 8,894-frame B1 gas pool had both distances above 2.5 Å. At 235 fs the solute formed two disconnected components in the MACE 5 Å neighbor graph. The difference between the two distances remained near the restraint center throughout this departure. The independent w21 run in [#57](https://github.com/ifflab/sampling-workshop/issues/57#issuecomment-7520399068) also reported dissociation between 100 and 200 fs.

| First saved condition | Preceding and crossing times (fs) | O3–C4 (Å) | C1–C6 (Å) | Nearest interfragment atom pair (Å) |
|---|---:|---:|---:|---:|
| Both distances >2.5 Å | 115–120 | 2.5793 | 3.0249 | 2.5793 |
| Both distances >3.0 Å | 135–140 | 3.0179 | 3.3835 | 3.0179 |
| Both distances >4.0 Å | 180–185 | 4.0386 | 4.4769 | 4.0386 |
| Both distances >5.0 Å | 225–230 | 5.0425 | 5.4634 | 4.9622 |
| MACE graph disconnected | 230–235 | 5.1462 | 5.6061 | 5.0317 |

The native float32 model, two-thread CPU setup, minimized input, restraint, 1 fs timestep, thermostat and RNG seed 2047 were retained from the original w21 pilot. The equilibration ran for 1,000 steps in 140.74 s. Its `ntwx` setting changed from 0 to 5. The existing capture callback also retained the same-step EXTERN coordinates, energies and gradients at that cadence. The 101 printed reaction-coordinate samples match the original file byte for byte. The largest difference in the final restart was 0.0000047 Å in positions and 0.0000734 Amber units in stored velocities. Crossing times describe this replay, with 5 fs time resolution.

[Seven ordered configurations](onset_frames.extxyz) contain native vacuum-model energies in eV, force components in eV/Å and geometry hashes. The complete geometry-based selection was set before dynamics. Steps 115, 120 and 140 carry `selected=1` for early-stretch B2 review. Steps 0, 185, 230 and 235 carry `selected=0` as compact or late-separation diagnostic references. Electronic-state suitability at large separation requires separate review. This run performed no electronic-structure calculations.

Every frame has `window_id=-1` and `source_window_id=21`. They share one replay source derived from B1 frame `b1-gas-w21-00502`, in the original `b1-gas-w21` training group. Preserve that lineage when assigning splits. [Replay settings, selection rules, coordinate and energy checks](report.json)

## Reproduction and B2 intake

The source run is `d_gas_native_pilot_0a70020_r01`, the replay is `d_gas_w21_equil_onset_native_0a70020_r01`, and its unique frame source is `d_gas_w21_equil_onset_native_0a70020_r01_w21`. The replay used revision `0a700201da5dfdd5c2833703ad86e19c2264fae2`, [the native model](../../models/stage-c-gas-v1.model), [gas topology](../../system/gas.prmtop), [canonical restraint](../../system/rc.json) and the minimized w21 restart from #56. The model SHA-256 is `67df93eb8482866f33b1dd16baa4ebf29c138e79555235e215d68fbd4f6e9869`. The report records the original and replay input digests.

The diagnostic uses ordered, full-precision coordinates from the EXTERN input in Å. Energies and gradients come from the associated `orc_job.engrad`. Energy is converted from Eh to eV with 27.211386245988, and force is the negative gradient multiplied by 27.211386245988 / 0.529177210903. The trajectory and EXTERN positions agreed within 4.77 × 10⁻⁷ Å. The repository snapshot digest hashes little-endian int64 atomic numbers followed by ordered float64 coordinates rounded to eight decimal places. The full-file SHA-256 values use Git's LF line endings. [Reduced geometry series, one row per 5 fs](trace.csv)

From the repository root, verify the file hashes, selected coordinates and threshold crossings with

```bash
python validation/stage_d_w21_onset/verify.py
```

For [#63](https://github.com/ifflab/sampling-workshop/issues/63), the input file is `validation/stage_d_w21_onset/onset_frames.extxyz`. The merged B2 generator produces three input folders from the `selected=1` rows and lists the other four in its manifest as `not_selected`.

```bash
python scripts/b2_make_inputs.py validation/stage_d_w21_onset/onset_frames.extxyz \
  --keywords-from system/orca/reactant.inp --outdir runs/b2_w21_onset
```

Any accepted RKS labels from these related structures belong on the fit side of a subsequent Stage C split. The model supplied the energies and forces in this diagnostic file. B2 electronic-structure labels require their own calculation and checks. Ordered coordinate file SHA-256 is `6ffb09e9bff86eca7ffe96505582c1e1f3b7c779170ef547b4a0d9ce07497e0c`.
