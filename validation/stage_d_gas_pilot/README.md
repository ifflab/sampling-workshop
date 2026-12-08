# Stage D gas pilot in three umbrella windows

**The trajectory targeting the chair transition region fragmented during equilibration. Exclude all w21 captures from routine B2 labelling, model validation and PMF analysis.** The two endpoint trajectories retained their expected reactive-bond geometry. Each simulation completed 1 ps of equilibration and two 1 ps production parts using the native Stage C gas model at commit `0a700201da5dfdd5c2833703ad86e19c2264fae2`. All three jobs ran concurrently on one CPU host, with two library threads per job and CUDA hidden. The longest job took 699 s against a 2,700 s per-window cap. [Proposal #56](https://github.com/ifflab/sampling-workshop/issues/56)

| Window | Centre (Å) | Production RC mean [min, max] (Å) | Mean T, parts 1 / 2 (K) | Mean T, both parts (K) | Wall time, parts 1 / 2 (s) |
|---|---:|---|---:|---:|---:|
| w04 | −2.1 | −2.134 [−2.311, −1.962] | 289.28 / 246.77 | 268.03 | 227.83 / 220.49 |
| w21 | −0.4 | −0.397 [−0.605, −0.213] | 429.77 / 357.02 | 393.40 | 222.67 / 221.11 |
| w43 | +1.8 | +1.831 [+1.609, +2.043] | 257.84 / 320.64 | 289.24 | 227.41 / 220.26 |

The temperatures above are Amber's averages over all 1,000 integration steps in each part. The target was 300 K. The fragmented window cooled during the second part and remained hot. These short trajectories establish restart and capture continuity. They cannot establish thermal equilibrium. The three RC ranges are disconnected and 43 of 46 grid windows have no samples, so the extractor skipped WHAM. Each energy recorded in the manifest is the Stage C gas model's vacuum prediction, in hartree. ORCA reference labels would require separate calculations.

## Molecular geometry and disposition

For w21 the reactive distances d(O3,C4) and d(C1,C6) were 1.725/2.130 Å in the B1 seed and 1.956/2.288 Å after minimization. By the end of equilibration they were 12.507/12.901 Å. Across all 40 w21 production captures the respective ranges were 11.532–13.098 and 11.996–13.377 Å. The shortest distance between any heavy atoms of the C1–C2–O3 and C4–C5–C6 fragments was 9.983 Å. Their distance **difference** could remain near the umbrella target while the fragments separated. The Stage A chair TS has the same ordered atoms and reactive distances of 1.894/2.327 Å.

Across all 8,894 original B1 gas configurations the shorter of the two reactive distances never exceeded 2.195 Å. All 2,285 labelled original frames and the 12 independent targeted TS frames are below that threshold as well. The w21 excursion leaves the observed gas training geometries. Its cause cannot be isolated by this single trajectory. In w04 all 40 captures retained d(O3,C4) between 1.367 and 1.517 Å; in w43 all retained d(C1,C6) between 1.468 and 1.623 Å.

**Selected data.** Each trajectory supplied 40 captured configurations at 50-step intervals. The extractor estimated RC autocorrelation times of 0.01078, 0.00975 and 0.01160 ps for w04, w21 and w43. Every capture satisfied its window's spacing criterion. Using NumPy seed 2026, the extractor drew 20 of the 40 without replacement per source. Geometric quality control then separated the complete w21 source. The endpoint file contains the 40 plausible w04/w43 geometries for diagnostic B2 intake. The 20 failed w21 records retain their original IDs, times, coordinates and hashes, with `selected=0` for B2 and `extractor_selected=1` to record the original random draw. The complete extractor manifest records all 60 original draws. Keep `ensemble=diagnostic`, `selection=random` and the distinct source IDs on downstream handoff. Full time series and the intermediate files named in the original extraction manifest are omitted. [Endpoint candidates](endpoint_candidates.extxyz) · [Failed w21 diagnostic records](failed_w21/diagnostic_only.extxyz) · [Original extraction manifest](extraction_manifest.json) · [Checks and provenance](pilot.json)

**Clocks and checks.** The timestep was 1 fs. Within each window the production-relative steps span 0–2,000. Part 1 starts from the 1 ps Amber equilibrium restart and part 2 starts from the 2 ps part-1 restart. The capture tagged production step 1,000 belongs to part 2 at local step 0 and absolute Amber time 2 ps. The final 3 ps restart is outside the capture series. Across all 120 captures, ordered coordinates agreed with the restart or same-step NetCDF frame to at most 1.34×10⁻⁷ Å translation-centred component RMS, and RC agreed with DUMPAVE to 0.000497 Å. All model energies and 5,040 force components were finite. Independent checks reproduced all 60 sampled identifiers and coordinate hashes. File, seed and per-part restart hashes are in `pilot.json`.

## Linux replay

Run from a clone containing the merged model and the archive below. Activate compatible Amber 24 `sander`, `emle-server` and Python on PATH. Set `AMBERHOME` for that installation. The recorded package versions and force constants are in `pilot.json`. Use a short absolute working-directory path for Amber. The three pinned inputs are regenerated from their original B1 IDs and verified by SHA-256 before preparation.

```bash
set -euo pipefail
v="$(pwd)/validation/stage_d_gas_pilot"
rev=0a700201da5dfdd5c2833703ad86e19c2264fae2
work="$(mktemp -d)"
mkdir "$work/pinned"
git archive "$rev" scripts system data/b1/gas.extxyz models/stage-c-gas-v1.model | tar -x -C "$work/pinned"
cd "$work/pinned"
python "$v/write_seeds.py" . "$work/seeds"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export D_VERIFIED_MODEL="$PWD/models/stage-c-gas-v1.model" D_CPU_REMAP_AUDIT="$work/cpu-loads.jsonl"
export PYTHONPATH="$v/cpu_native" EMLE_NO_RESOURCE_CHECK=1
python scripts/d_prepare.py --run-id d_gas_native_pilot_0a70020_r01 --phase gas --windows 4,21,43 \
  --outdir "$work/run" --mace-model "$D_VERIFIED_MODEL" --mace-commit "$rev" --init-dir "$work/seeds" \
  --device cpu --dtype float32 --min-steps 50 --eq-steps 1000 --prod-steps 1000 --dt 0.001 \
  --seed 2026 --dumpave-stride 10 --capture-stride 50 --ntwx 50 --ntpr 20 --ntwr 200
pids=()
for w in w04 w21 w43; do
  timeout --kill-after=2s 2696s bash "$work/run/run_window.sh" gas "$w" --parts-to-run 2 \
    --sander "$(command -v sander)" --emle-server "$(command -v emle-server)" --python "$(command -v python)" &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
python scripts/d_extract.py "$work/run" --phase gas --outdir "$work/extract" \
  --ensemble diagnostic --selection random --allow-missing-windows --n-per-window 20 --equil-ps 0 --seed 2026
```

The recorded run and the public replay adapter use the same native checkpoint and map nested e3nn TorchScript loads to CPU in the EMLE server. The replay adapter checks device and digest even under optimized Python and loads the verified bytes from memory. These changes apply only to replay. `pilot.json` records separate SHA-256 values for the adapter used for the trajectories and the version supplied here. The restart and capture checks support comparisons across installations, where stochastic dynamics can diverge numerically. [Native CPU adapter](cpu_native/sitecustomize.py)
