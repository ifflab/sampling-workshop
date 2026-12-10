# Stage D: ML/MM Umbrella Sampling & Unbiased Snapshot Extraction

End-to-end Stage D workflow (Proposal #33) for running restartable Amber `sander` + `emle-server` (MACE + EMLE) umbrella sampling in gas and OPC3 water, losslessly capturing the exact `sander`/`emle-server` QM geometries and MM point-charge fields, computing ML/MM PMF inputs (`pmf.py`), and exporting unbiased decorrelated frames with verified `snapshot_sha256` digests for Stage B2, Stage C, and Stage E.

## Scripts

- [`d_prepare.py`](d_prepare.py) — validates `system/rc.json` (same strict unit, temperature, and `k_amber == 0.5 * k_harmonic` checks as Stage E), enforces the periodic water box `QM_CHECK_PERIODIC` check by default (`--allow-small-box` opt-out for legacy 12 Å boxes), resolves Stage B1 `--init-dir` per-window restarts with fail-fast on missing windows, enforces NVT-only water MD, copies `rc.json` and `d_orca_capture.py` into `<outdir>/`, generates per-window inputs (`disang.rst`, `orc_job.tpl`, `min.in`, `eq.in`, `prod.in`, `prod_restart.in`, `emle_config.yaml`, `window_meta.json`), and writes the restartable runner `run_window.sh` and `run_manifest.json`.
- [`d_orca_capture.py`](d_orca_capture.py) — minimal stdlib-only `orca` shim invoked by `sander`. On non-captured steps it increments an integer counter and `execv`s straight into `emle`'s real `orca` client. On selected production steps it atomically stages `orc_job.inp`, `inpfile.xyz`, `ptchrg.xyz` (water), `orc_job.engrad`, `orc_job.pcgrad`, and `meta.json` (`"status": "ok"`) in `step_NNNNNN.tmp` and renames to `step_NNNNNN` only after the client exits 0 with a finite energy in `orc_job.engrad`. Also provides `mace_vacuum_backend(atoms)` as an `emle-server` `external_backend` callback for gas phase (see runtime notes below).
- [`d_extract.py`](d_extract.py) — reads `<run_dir>` (`rc.json`, `run_manifest.json`, multi-part `rc_prod_partNN.dat` `DUMPAVE` logs, `partNN_done.json` completion/provenance markers, `snapshots/`, boundary restarts `eq.rst7`/`prod_partNN.rst7`, and optional `prod_partNN.nc` trajectories), enforces contiguous completed parts, per-part Hamiltonian & `rc.json` SHA-256 consistency, the reactive-bond & fragment-integrity gate (`min(d(O3-C4), d(C1-C6)) <= 3.0 Å`), pre-selection `(part, local_step)` + `|ΔRC| <= rc_tol` matching, and complete window coverage in `--ensemble production` (unless `--allow-missing-windows` is passed), computes Sokal/Geyer IPS integrated autocorrelation times `tau` per window, writes `<phase>_ml_full.npz` and `<phase>_ml_decorr.npz` for `pmf.py`, runs a quick WHAM check with reactant-minimum edge detection, and performs unbiased uniform random subsampling (`spacing >= ceil(2 * tau)`, never padding sparse windows) to emit Stage B2/C/E-compatible `frames.extxyz`, `frames_pc.npz` (water), and `extraction_manifest.json`.
- [`test_stage_d.py`](test_stage_d.py) — offline unit & integration test suite (numpy + scipy + stdlib only), including full round-trip verification against `b2_make_inputs.py`, `pmf.py`, and `make_stage_e_input.py --ensemble production --selection random`.

---

## 1. Prepare Umbrella Sampling Inputs

Gas and water windows can load the published Stage C numeric weights. Use
`--phase gas`, `--phase water` or `--phase both` with
`--mace-model models/stage-c-gas-v1/weights.json --mace-commit <model-commit>`
with `d_prepare.py`. Keep `weights.json` and `state_dict.npz` together in the source directory.
Preparation validates the archive digest and stages both files under the run directory
with the callbacks and their loader. The gas server reconstructs MACE from those files
and returns total vacuum energy and its gradient. The run manifest records the descriptor
SHA-256 as `mace_model_sha256` and the archive SHA-256 as `mace_weights_sha256`.
Each restart marker carries the descriptor digest, which also binds the expected archive
digest. The runner verifies the adjacent archive before accepting a restart.
For water, the numeric callback returns MACE's direct vacuum interaction energy (elemental
offsets excluded) and its QM gradient. EMLE evaluates the static and induced energy and
all QM and MM gradients using the ordered point charges passed by sander. The default field
convention is `sander_atomwise_12A`. A native water model uses EMLE's `backend: mace`
with the same energy origin. See the [fixed-input water comparisons](../validation/stage_d_water_weights/README.md).

In a CPU check with AmberTools 24, EMLE engine 2.2.0.dev7, MACE 0.3.17 and float32,
the gas callback completed two four-step parts at 1 fs in window w04. On all eight
captured geometries, the largest differences from an independent ASE evaluation
were 1.28 × 10⁻¹¹ eV in total energy and 3.60 × 10⁻⁷ eV/Å in any force component.
The run used the staged descriptor and archive with CUDA hidden and the native
`.model` absent. These values describe interface agreement on the eight frames.

```bash
python3 scripts/d_prepare.py \
  --rc-json system/rc.json \
  --outdir runs/d1_prod \
  --phase both \
  --run-id d1_prod \
  --mace-model models/stage-c.model \
  --mace-commit <STAGE_C_MODEL_COMMIT> \
  --device cuda \
  --ensemble-md nvt \
  --min-steps 200 \
  --eq-steps 5000 \
  --prod-steps 20000 \
  --dumpave-stride 10 \
  --capture-stride 50 \
  --cut 10.0 \
  --qmcut 12.0 \
  --strict-box
```

Key defaults and options:
- **Water MD ensemble (NVT-only)**: water ML/MM umbrella sampling strictly uses NVT (`ntb=1, ntp=0`), `ntc=2, ntf=2, noshakemask=':AVE'`, and `&qmmm qmshake=0, qmmm_int=1, adjust_q=0, qm_ewald=0 /`. Passing `--ensemble-md npt` is explicitly rejected because Amber `sander`'s Monte Carlo barostat (`barostat=2`) issues extra `EXTERN` energy calls per volume trial (different `ptchrg.xyz` shells at the same MD step), breaking call-index-to-step alignment and overcounting trials in `DUMPAVE`.
- **Gas MD**: `ntb=0, igb=0, cut=999.0, ntc=1, ntf=1`, `&qmmm qmcut=999.0, qm_ewald=0 /`.
- **Per-phase umbrella window grids & extension windows (Proposal #76)**: `d_prepare.py` strictly validates the optional `umbrella.extension` block in `system/rc.json` (contiguous IDs starting at `len(umbrella.centers)` = `46`, unique non-repeating centers, identical force constants `k_harmonic == 2 * k_amber`, and valid per-phase ID lists: gas `46..65` to `-4.5 Å` [66 windows], water `46..68` to `-4.8 Å` [69 windows]). `--windows` accepts:
  - `all` (default) — full per-phase grid (base + phase extension: `0..65` for gas, `0..68` for water; `0..45` if `rc.json` has no `extension`);
  - `base` — base grid only (`0..45`, 46 windows);
  - `extension` — phase extension IDs only (`46..65` gas / `46..68` water; errors if absent);
  - explicit IDs/ranges such as `0-45`, `46-65`, `0,46`, or `46-68` (water-only IDs `66..68` are rejected for `--phase gas`, and out-of-range IDs such as `69` are rejected for `--phase water`).
  Per-phase grid metadata (`grid_mode_by_phase`, `n_windows_by_phase`, `windows_prepared_by_phase`, `sum_wall_r3_by_phase`) is recorded in `run_manifest.json` alongside the single-phase/shared fields.
- **Stage B1 seeding**: pass `--init-dir <dir>` to seed each window from Stage B1 restarts (searches `<phase>/wXX/{prod,eq,seed}.rst7`, `win_<phase>/wXX/{prod,eq,seed}.rst7`, `wXX/{prod,eq,seed}.rst7`, and legacy `init.rst7` / `wXX.rst7`, supporting both Amber NetCDF `CDF\x01`/`CDF\x02` and ASCII `.rst7` files). Fails fast listing all missing window IDs if any requested window has no seed (never silently falls back to the shared reactant).
- **Periodic-box pre-flight check (strict by default)**: `d_prepare.py` computes the general triclinic minimum perpendicular height `min_height` (equal to `a * sqrt(2/3)` for a truncated octahedron) and fails fast if `max_solute_span + 2 * qmcut >= min_height` (matching `sander`'s `QM_CHECK_PERIODIC`). Use `--allow-small-box` only for explicit testing against the legacy 12 Å box.
- **Flat-bottom upper wall on `s = d(O3-C4) + d(C1-C6)` (Proposal #65, enabled by default)**: `d_prepare.py` appends a second Amber `&rst` block to each window's `disang.rst` using the 1-based reactive-bond indices `(O3, C4, C1, C6)` from `rc.json` with `rstwt=1.0,1.0`, `r1=0.0, r2=0.0`, `r3 = |RC0| + sum_wall_margin`, `r4 = r3 + sum_wall_width`, `rk2=0.0`, and `rk3 = sum_wall_k` (`U_wall(s) = k * (s - r3)^2` for `r3 < s < r4`, linear beyond `r4`, and identically `0` for `s <= r3`).
  - Defaults: `--sum-wall-margin 5.6` Å, `--sum-wall-k 50.0` kcal/(mol·Å²), `--sum-wall-width 1.0` Å. Across all Stage B1 gas windows, the measured maximum excess is `s - |RC0| = 4.238 Å` (at `b1-gas-w23-00680`), so the `5.6 Å` margin provides `1.36 Å` of slack above B1 (`r3 = 5.6 Å` at `RC0 = 0.0`, `6.0 Å` at `w21` `RC0 = -0.4`, `8.1 Å` at `w00` `RC0 = -2.5`).
  - Pass `--no-sum-wall` to omit the second `&rst` block (e.g., for unrestrained intrinsic stability tests). Because the wall potential is identically zero for `s <= r3`, it modifies the Hamiltonian **only where active (`s > r3`)**; all own-window and cross-window contacts are tracked by `d_extract.py` so Stage E can verify zero-contact equivalence or apply exact wall reweighting if ever needed.
  - `run_manifest.json` records `sum_wall_enabled`, `sum_wall_margin_A`, `sum_wall_k_amber`, `sum_wall_width_A`, and `sum_wall_r3_per_window`; each window's `window_meta.json` records `sum_wall_enabled`, `sum_wall_r3_A`, `sum_wall_r4_A`, and `sum_wall_k_amber`; per-part `disang_sha256` digests automatically guard against restart mismatches.
  - **Re-prepare provenance guard**: re-preparing an existing run directory that already contains completed `eq_done.json` or `part*_done.json` markers with modified restraint or wall parameters (e.g., toggling `--no-sum-wall` or changing `--sum-wall-margin`, `--sum-wall-k`, `--sum-wall-width`, or `rc.json`) is refused before modifying any files — use a fresh `--outdir` and `--run-id` when changing the sampling Hamiltonian or restraints. Re-preparing with identical `disang.rst` remains allowed.
- **Collision-free RNG seeds**: `ig = base_seed + 10000 * part + window_id` (`part=0` for equilibration, `part >= 1` for production), avoiding seed collisions across all windows and hundreds of restart parts.

---

## 2. Run & Restart Windows (2-Hour HPC Slots)

Each window can be launched and cleanly resumed across multiple short scheduler slots:

```bash
# Slot 1: runs min + eq (writes eq_done.json after Amber normal exit) + prod_part01
runs/d1_prod/run_window.sh water w04 --parts-to-run 1

# Slot 2: verifies part01_done.json + prod_part01.rst7, skips min/eq, runs prod_part02 with distinct ig seed
runs/d1_prod/run_window.sh water w04 --parts-to-run 1

# Or invoke directly from inside the window directory:
cd runs/d1_prod/water/w04 && ./run_window.sh --parts-to-run 2
```

Each production part `NN` writes isolated outputs (`prod_partNN.in`, `prod_partNN.out`, `prod_partNN.rst7`, `prod_partNN.nc`, `rc_prod_partNN.dat`, `snapshots/partNN/step_NNNNNN/`, and `partNN_done.json`). `run_window.sh` only marks `min`, `eq`, or `partNN` completed after validating a non-empty finite `.rst7` (ASCII or NetCDF) and Amber's normal-termination log markers (`FINAL RESULTS` + `5.  TIMINGS`/`Run   done at`/`Total wall time` for minimization; `Final Performance Info:`/`Run   done at`/`5.  TIMINGS`/`Total wall time` plus final `NSTEP == expected_nsteps` for MD, with zero `SANDER BOMB`, `QM_CHECK_PERIODIC`, or `NaN` final energy), and records runtime SHA-256 digests of the effective `rc.json`, MACE model, EMLE parameter file, topology (`prmtop`), and restraint file (`disang.rst`) into `min_done.json`, `eq_done.json`, and `partNN_done.json`. Interrupted parts lacking a valid `partNN_done.json` are cleanly purged and rerun from the previous completed part rather than advancing, while explicit `--part N` refuses to overwrite a part if any later `partMM_done.json` (`MM > N`) already exists. `run_window.sh` also refuses to fall back to `PATH`'s `orca` and verifies that the target client contains `emle._socket` / `EMLE client` so real ORCA can never be invoked accidentally.

### Runtime Health Guards (#102 guards 1–3)

In D gas v2 r0 w18 the model fell into an energy hole during minimisation, equilibration blew up (53,258 K), emle-server then failed on every call, and `sander` kept integrating on the last `orc_job.engrad` for 16,596 steps while the part was still marked completed. `run_window.sh` and `d_orca_capture.py` now stop such a window as it happens:
- **Stale forces (guard 2):** on every QM call (min, eq and production; captured or not) the shim deletes `orc_job.engrad`/`orc_job.pcgrad` before calling the emle client and exits 1 unless the client wrote a fresh, finite engrad (and a pcgrad when point charges are referenced). `sander` then stops instead of reusing old forces. `EMLE_STRICT_ENGRAD=0` restores the old `execv` passthrough.
- **Energy hole (guard 3):** the first QM energy of a window is stored in `qm_energy_ref.txt` (reset when minimisation, or equilibration without minimisation, reruns). Any later call more than `--max-qm-drop` kcal/mol below it (default `100`; `0` disables) exits 1. The r0 w18 hole was ~350 kcal/mol below the sampled range; thermal QM-energy fluctuations are a few tens of kcal/mol at most.
- **Server failures (guard 1):** after each `sander` stage the runner refuses to write `min_done.json`, `eq_done.json` or `partNN_done.json` if emle-server is no longer running or `emle_server.log` contains any `Failed!` line. The markers record `emle_server_failures` (`0`) and `qm_max_drop_kcal`.
- **Temperature blow-up:** eq and production parts whose `TEMP(K)` exceeds `--max-temp` (default `1000` K) are not marked completed; the markers record `max_temp_K`.
- **Extraction:** `d_extract.py --ensemble production` refuses a window whose `eq_done.json` or accepted part markers record `emle_server_failures > 0` (diagnostic mode warns). Markers from runs prepared before #102 lack the field; those windows are listed in `server_health_unverified_windows` and a warning, but not refused.

- **Minimisation end point (#122).** Sander's CG line search tries an uphill point every ~50 cycles, and `maxcyc` can stop *on* it: two gas v3 windows started equilibration 70–100 kcal/mol high and hit the temperature guard. `d_prepare.py` now writes `min_sd.in`, a steepest-descent-only polish (`ntmin=2`; `--min-polish-steps`, default 50, 0 = off). `run_window.sh` runs it from `min.rst7` after the CG stage. `min_done.json` is refused if the final printed energy is more than `--min-uphill-tol` (env `D_MIN_UPHILL_TOL_KCAL`, default 5 kcal/mol) above the lowest energy printed in `min.out`/`min_sd.out`. The marker records `min_polished`, `min_final_energy_kcal`, `min_lowest_energy_kcal`, `min_uphill_kcal`, the tolerance and `min_energies_parsed`; if no energy rows can be parsed the check is not applied, a warning is printed and `min_energies_parsed` is 0. The OpenMM route uses OpenMM's minimiser and is unaffected.

### Runtime Compatibility Notes (Empirically Verified on AmberTools 24 + `emle-engine 1.0.0`)

1. **Short-path `orca` shim**: `sander`'s Fortran `qm2_extern_util_module` truncates `which orca` at ~80 characters. `run_window.sh` creates a temporary `/tmp/emle_orca_XXXXXX/orca` wrapper (cleaned up via `trap EXIT`) so deeply nested run directories never trigger truncation.
2. **Server TCP port via `EMLE_PORT`**: `emle-server`'s `--port` CLI flag is string-typed in `argparse`, which causes `sock.bind()` to fail inside a bare `except:`. `run_window.sh` picks a free localhost port via `connect_ex` and passes it strictly through the `EMLE_PORT` environment variable (which `emle-server` casts to `int`).
3. **Offline HPC nodes**: `run_window.sh` exports `EMLE_NO_RESOURCE_CHECK=1` so `emle` does not attempt a `git pull` on compute nodes without internet access, and `PYTHONUNBUFFERED=1` for reliable server readiness detection.
4. **Gas phase (`len(xyz_mm) == 0`)**: `emle-engine 1.0.0+660` has an upstream bug at `emle/calculator.py:1378` (`xyz_mm.cpu().numpy()` missing `.detach()` when `dE_dxyz_mm is None` in the built-in `MACEEMLE` branch). Gas windows use `emle-server`'s official `external_backend: d_orca_capture.mace_vacuum_backend` callback (evaluated via Stage C's `MACECalculator`), which cleanly takes the `len(xyz_mm) == 0` vacuum path with zero embedding and works on both CPU and CUDA. Water windows use the corresponding numeric water callback or native MACEEMLE, as described above.

---

## 3. Extract ML/MM PMFs & Unbiased Snapshots for Stage B2 / C / E

```bash
# Unbiased random subset for production Stage E reweighting:
python3 scripts/d_extract.py runs/d1_prod \
  --phase water \
  --outdir extracted/d1_water \
  --ensemble production \
  --selection random \
  --equil-ps 2.0 \
  --n-per-window 20 \
  --seed 2026

# Separate active-learning export (strictly isolated as active_frames.* / active_manifest.json):
python3 scripts/d_extract.py runs/d1_prod \
  --phase water \
  --outdir extracted/d1_water \
  --ensemble production \
  --selection active \
  --equil-ps 2.0 \
  --n-per-window 10
```

Outputs in `--outdir`:
- **Umbrella grid selection (`--grid auto|base|extended`, Proposal #76)**: `d_extract.py` validates `umbrella.extension` and indexes `centers` by global `window_id` (`0..45` base, `0..65` extended gas, `0..68` extended water) while sorting neighbor overlap checks and reactant/product edge diagnostics strictly by ascending RC center (`window_order_by_center = np.argsort(centers)`, so `w46` at `-2.6 Å` is paired with `w00` at `-2.5 Å`, never with `w45` at `+2.0 Å`, and the reactant edge is `min(centers)` rather than `centers[0]`).
  - `--grid auto` (default): stays on the 46-window base grid for existing 46-window runs (zero false missing-window errors for `46..65` even when `rc.json` defines `umbrella.extension`), and automatically switches to the phase's extended grid whenever any `w >= 46` window exists on disk or is declared in `run_manifest.json`.
  - `--grid base`: forces the 46-window base grid (`0..45`) and refuses if any `w >= 46` window directory is present.
  - `--grid extended`: forces the phase's full extended grid (`66` gas / `69` water) and errors if `rc.json` lacks `umbrella.extension` for that phase.
  - Unexpected or wrong-phase window directories (e.g., water-only `w66..w68` under `gas/`) are always refused.
- `<phase>_ml_full.npz` — all post-equilibration `DUMPAVE` frames (`pmf.py` central WHAM). Always writes `rc`, `window`, `centers`, `kappas`, `temperature`, `grid_mode`, `window_order_by_center`, `integrity_gate_passed`, `integrity_gate_bypassed`, plus Stage E sum-wall metadata: `wall_enabled` (bool), `wall_affected` (bool), `wall_r3_per_window` (`(n_windows,)` float64; `NaN` when disabled), `wall_k_amber` (float64; `0.0` when disabled), `wall_width_A` (float64; `0.0` when disabled), `wall_contacts_per_window` (`(n_windows,)` int64, all post-equilibration `DUMPAVE` rows with `s > r3` in own window), `wall_retained_contacts_per_window` (`(n_windows,)` int64), `wall_contact_fraction_per_window` (`(n_windows,)` float64), and — whenever 3-column `DUMPAVE` (`step rc s`) is present — the aligned per-frame float64 sum-coordinate arrays `s` and `d_sum_A` (identical arrays, 1-to-1 with `rc` and `window`).
- `<phase>_ml_decorr.npz` — decorrelated (`>= ceil(2 * tau)`) `DUMPAVE` subset (`pmf.py` bootstrap), carrying the exact same Stage E sum-wall metadata (`wall_enabled`, `wall_affected`, `wall_*`) plus `grid_mode`, `window_order_by_center`, and aligned `s` and `d_sum_A` arrays.
- `frames.extxyz` (+ `frames_pc.npz` for water) — Stage B2-compatible frames with non-numeric `frame_id` (`<run_id>_<phase>_w<WW>_s<STEP>`), non-`b1*` `source_id`, reactive-bond diagnostics (`d_break_A`, `d_form_A`, `d_sum_A`, `min_reactive_bond_A`) in per-frame `info`, and exact captured geometries/charges.
- `extraction_manifest.json` — full provenance (`run_id`, `ensemble`, `ensemble_status`, `selection`, `rc_json`, verified per-part `hamiltonian_provenance` including per-window `disang.rst` SHA-256 verification and 3-column `DUMPAVE` vs `sum_wall_enabled=False` guards, reactive-bond integrity gate summary `max_min_bond_A`, `warn_min_bond_A`, `integrity_gate_passed`, `integrity_gate_bypassed`, `dissociated_windows`, sum-wall summary `wall_enabled`, `wall_affected`, `wall_margin_A`, `wall_k_amber`, `wall_width_A`, `wall_r3_per_window`, `wall_contacts_per_window`, `wall_retained_contacts_per_window`, `wall_contact_fraction_per_window`, `wall_contacts_total_eq`, `wall_contacts_total_discarded_dumpave`, `wall_contacts_total_discarded_geometries`, `wall_contacts_total_dumpave`, `wall_contacts_total_retained`, `wall_contacts_total_geometries`, and `wall_cross_window_contacts` reporting Boltzmann-weight significance, `< 50 kcal/mol` diagnostic counts, and raw unfiltered counts, `missing_windows`, `empty_windows`, `incomplete_parts`, `incomplete_captures`, model commit/hashes, software versions, per-window `tau_ps`, `n_total`, `n_discarded`, `n_available`, `n_kept`, `unmatched_snapshot_steps`, per-window reactive-bond bounds/warning/dissociation/wall-contact counts and `first_dissociation`, `wham_check`, `reactant_edge_warning`, and per-frame `snapshot_sha256` computed strictly on the serialized disk files). In `--ensemble production`, missing/empty windows are refused unless `--allow-missing-windows` is explicitly passed.

### Reactive-Bond & Fragment-Integrity Gate

Because the 1D reaction coordinate `RC = d(O3-C4) - d(C1-C6)` is a bond-length difference, a dissociated two-fragment geometry (for example `d(O3-C4) = 13.15 Å`, `d(C1-C6) = 13.58 Å`, `RC = -0.43 Å`) can satisfy a transition-state umbrella restraint while no covalent bond connects the two fragments. Note that legacy 2-column Amber `DUMPAVE` logs record only the scalar `RC` value and therefore cannot detect fragment dissociation on their own; with the Proposal #65 sum wall enabled, Amber 24 `sander` writes 3-column `DUMPAVE` (`step rc s`), which `d_extract.py` parses alongside legacy 2-column logs and cross-checks against captured 3D geometries (`|s_capture - s_DUMPAVE| <= rc_tol`).

Before writing any WHAM `.npz` or Stage B2 `frames.extxyz` files, `d_extract.py` evaluates `d_break_A = d(O3-C4)`, `d_form_A = d(C1-C6)`, `d_sum_A = d_break_A + d_form_A`, and `min_reactive_bond_A = min(d(O3-C4), d(C1-C6))` (using 1-based atom indices from `rc.json`) across all available 3D coordinate sources for every window:
- **Every production captured snapshot** (`snapshots/partNN/step_*/`),
- **Boundary restarts** (`eq.rst7` and `prod_partNN.rst7`, supporting both ASCII and Amber NetCDF `CDF\x01`/`CDF\x02` restarts with finite-coordinate validation), and
- **NetCDF trajectories** (`prod_partNN.nc`, when present; skipped cleanly if absent or empty, rejected if corrupt or non-finite).

Gate thresholds and behavior:
- `--max-min-bond` (default `3.0` Å): every inspected geometry must satisfy `min(d(O3-C4), d(C1-C6)) <= 3.0 Å`. Intact extended reactants (`1.43, 5.90 Å`), transition states (`1.97, 2.31 Å`), and products pass cleanly, whereas dissociated fragments fail.
- `--warn-min-bond` (default `2.5` Å): non-failing early-warning threshold that counts geometries drifting above `2.5 Å` per window (`n_warn_above_threshold`).
- **Fail-fast across all windows**: `d_extract.py` evaluates every window first, lists **all** offending windows (with each window's first offending source/part/step or frame index and maximum `min(d1, d2)`) in the error message, and exits non-zero **before** creating `<phase>_ml_*.npz` or `frames.extxyz`.
- `--allow-dissociated`: explicit diagnostic bypass only — **refused before writing if combined with `--ensemble production`**. Must be paired with `--ensemble diagnostic`, stamps `ensemble="diagnostic"` (plus `integrity_gate_passed`/`integrity_gate_bypassed`) into `<phase>_ml_*.npz`, writes `selected=0` on every frame in `frames.extxyz` (so `make_stage_e_input.py` refuses bypassed frames), skips ordinary WHAM (`wham_check.status="skipped_dissociated_bypass"`) when dissociated windows are present, and records `integrity_gate_bypassed: true`, `integrity_gate_passed: false`, `ensemble_status: "diagnostic_bypassed"`, `dissociated_windows`, and per-window dissociation counts / `first_dissociation` metadata in `extraction_manifest.json`.
- **Periodic-imaging note (water)**: in the canonical `system/water.prmtop`, all 14 solute atoms belong to a single Amber molecule (`ATOMS_PER_MOLECULE[0] == 14`), so Amber `iwrap=1` wraps by whole molecule without splitting the solute across periodic boundaries; raw Euclidean distances on `inpfile.xyz`, `.rst7`, and `.nc` coordinates therefore match minimum-image intramolecular distances.

### Whole-Molecule Topology Gate (#102 guard 4)

The reactive-bond gate only sees `d(O3-C4)` and `d(C1-C6)`, and the wall gate only sees `s`. The D gas v2 run (#103) showed two model failures they miss: H atoms leaving the molecule while the heavy-atom frame stays intact (r1 w00: H13/H14 drift 33–130 Å away), and a heavy-atom collapse inside an energy hole (r0 w18: C5–C6 = 0.18 Å). So `d_extract.py` also checks **every accepted capture** of every window against the stage A reactant (`--topology-ref`, default `system/reactant.xyz`):
- the element order matches the reference;
- each H's nearest heavy atom is the same as in the reference (catches detachment and H migration such as H9 C2→C6);
- each H lies within `--max-xh` (default `1.6` Å) of that heavy atom;
- every heavy-atom pair is at least `--min-heavy-pair` (default `1.0` Å) apart.
- every heavy-atom bond of the reference other than the two reactive bonds (pairs closer than 1.75 Å in the reference: C1–C2, C2–O3, C4–C5, C5–C6) stays below `--max-bond-ratio` (default `1.35`) times its reference length. This catches the D gas v2 r3 w32 failure (#107), where the C2–O3 bond broke while every heavy pair stayed above 1.0 Å and the H topology was intact. On the v2 r1–r3 frames, clean windows reach at most 1.23×; r3 w32 reaches 5.2× and r1 w00 1.75×. The bonds used are listed in the manifest as `topology_reference_bonds` (1-based) with `max_bond_ratio`.

In `--ensemble production` a window with any broken capture fails the extraction before any output is written, and the error lists every such window with its first offending part/step and the violations (for example `H13:C6->O3 (32.11 A)` or `C5-C6 0.18 A < 1.00 A`). There is no bypass flag: drop or rerun the window. In `--ensemble diagnostic` the failure is a warning. The manifest records `topology_gate_passed`, `topology_broken_windows`, `topology_reference` (file name and SHA-256), `max_xh_A` and `min_heavy_pair_A`, and each window's `n_topology_checked`, `n_topology_broken` and `first_topology_break`. Restarts and NetCDF frames are not part of this check; the captures are the frames that get labelled.

### Sum-Wall Contact Gate & Sampling Caveats

- **Exact Amber flat-bottom upper wall functional form**: for window $j$ with onset $r_{3,j} = |\text{RC}_{0,j}| + m$, switch width $w = r_{4,j} - r_{3,j}$ (`wall_width_A`, default `1.0 Å`), and Amber restraint constant $k_{\text{amber}}$ (`wall_k_amber`, default `50.0 kcal/(mol·Å²)`, `rk3 = k_amber`, `rk2 = 0.0`):
  - $s \le r_{3,j}$: $U_{\text{wall},j}(s) = 0$
  - $r_{3,j} < s \le r_{4,j}$: $U_{\text{wall},j}(s) = k_{\text{amber}} (s - r_{3,j})^2$
  - $s > r_{4,j}$: $U_{\text{wall},j}(s) = k_{\text{amber}} w \bigl(2 (s - r_{3,j}) - w\bigr)$ ($C^1$-continuous linear tail, slope $2 k_{\text{amber}} w$)
  - Aligned per-frame `s` (`d_sum_A`) and per-window `wall_r3_per_window`, `wall_k_amber`, and `wall_width_A` are stored in both `.npz` files so wall-aware WHAM/MBAR solvers can evaluate the full bias $u_j(x) = \tfrac{1}{2} k_{\text{harmonic}} (\text{RC} - \text{RC}_{0,j})^2 + U_{\text{wall},j}(s)$ directly.
- **Equilibration, discarded, and retained contacts tracked separately**:
  - Full `#62` reactive-bond dissociation scanning still checks `eq.rst7`, discarded pre-equilibration production frames, and retained production frames.
  - Sum-wall contacts (`s > r3`) are tracked separately for:
    1. equilibration boundary restart (`wall_contacts_eq_restarts` / `wall_contacts_total_eq`),
    2. discarded pre-equilibration production rows and 3D geometries (`wall_contacts_discarded_dumpave`, `wall_contacts_discarded_geometries_total` / `wall_contacts_total_discarded_*`), and
    3. retained post-equilibration production rows and 3D geometries (`wall_contacts_dumpave`, `wall_contacts_retained`, `wall_contacts_geometries_total` / `wall_contacts_total_dumpave`, `wall_contacts_total_retained`, `wall_contacts_total_geometries`).
  - Only **retained post-equilibration** contacts and Boltzmann-significant cross-window contacts gate production extraction; an equilibration-only or discarded pre-equilibration contact does **not** trigger `wall_affected`.
- **Wall-contact refusal in production & quarantine in diagnostic**: plain 1D WHAM does not model $U_{\text{wall},j}(s)$. When `wall_enabled` is `True`, `d_extract.py` sets `wall_affected = True` if any window records retained post-equilibration own-window contacts (`wall_contacts_dumpave > 0`, `wall_contacts_retained > 0`, or retained 3D geometry contacts `wall_contacts_geometries_total > 0`, with NetCDF frame timestamps resolved from the stored NetCDF `time` variable or Amber `ntwx` output stride) **or** any cross-window contact against an active/sampled target window ($N_j > 0$) with harmonic bias $U_{\text{harm},j} < 50\text{ kcal/mol}$ (`n_cross_window_pairs_full > 0`) or raw Boltzmann perturbation $\Delta w_{ij} = \exp(-U_{\text{harm},j}/k_B T)\,(1 - \exp(-U_{\text{wall},j}/k_B T)) > 10^{-8}$ (`n_significant_cross_window_pairs_full > 0`). Retaining the conservative `< 50 kcal/mol` cutoff prevents normalized WHAM denominator errors across large free-energy offsets (such as the Claisen barrier), while distant pairs (e.g., reactant-edge or `#76` extension frames against TS-window walls with $U_{\text{harm},j} \ge 300\text{ kcal/mol}$) remain unflagged (`0` pairs) and unsampled target windows ($N_j = 0$ under `--allow-missing-windows`) are excluded.
  - Under `--ensemble production`, any wall-affected run is **refused before creating `--outdir` or writing any files**, reporting the offending windows and contact counts.
  - Under `--ensemble diagnostic`, extraction proceeds so aligned `s`, `d_sum_A`, `wall_r3_per_window`, `wall_k_amber`, and `wall_width_A` arrays are preserved cleanly in `<phase>_ml_full.npz` and `<phase>_ml_decorr.npz` for inspection or future wall-aware reweighting, while stamping `wall_affected = True`, `ensemble_status = "diagnostic_wall_affected"`, `selected = 0` on all exported frames in `frames.extxyz` (refused by `make_stage_e_input.py`), and skipping plain 1D WHAM (`wham_check.status = "skipped_wall_contacts"`).
- **Strided `DUMPAVE` sampling**: Amber writes `DUMPAVE` rows every `dumpave_stride` MD steps, so "zero contacts" means zero contacts among sampled post-equilibration `DUMPAVE` rows (plus all inspected post-equilibration snapshots, boundary restarts, and NetCDF trajectory frames), rather than a guarantee about unobserved intermediate integration steps.
- **Re-prepare provenance guard (`d_prepare.py`)**: preflight scans `min_done.json`, `eq_done.json`, and `part*_done.json` in existing window directories, refusing any restraint/wall modification or missing `disang_sha256` (unknown provenance) before writing any file. New `disang.rst` files are always written as canonical LF bytes matching their SHA-256 on all platforms; when resuming an existing semantically identical CRLF `disang.rst` (e.g. from Windows), its original on-disk bytes and SHA-256 are preserved verbatim.

Handoff to Stage B2, Stage C, and Stage E:
```bash
# 1. Stage B2 ORCA single points
python3 scripts/b2_make_inputs.py extracted/d1_water/frames.extxyz \
  --pc extracted/d1_water/frames_pc.npz \
  --keywords-from system/orca/reactant.inp \
  --outdir b2_jobs/d1_water

# 2. Stage C evaluations on parsed B2 labels (data/d1_water.extxyz)
python3 scripts/c_mace_eval.py --test data/d1_water.extxyz --charges extracted/d1_water/frames_pc.npz \
  --model models/stage-c.model --out eval/d1_water
python3 scripts/c_emle.py data/d1_water.extxyz --charges extracted/d1_water/frames_pc.npz \
  --output eval/d1_water/emle_metrics.json

# 3. Stage E production reweighting input
python3 scripts/make_stage_e_input.py data/d1_water.extxyz \
  --mace-csv eval/d1_water/mace_frames.csv \
  --emle-json eval/d1_water/emle_metrics.json \
  --pc extracted/d1_water/frames_pc.npz \
  --rc-json runs/d1_prod/rc.json \
  --ensemble production --run-id d1_prod --selection random \
  --out eval/d1_water/stage_e_water.npz
```

---

## 4. Local Smoke-Test & Verification Results

Executed in an external scratch directory using a 5-epoch synthetic smoke `MACE` model (`32x0e + 32x1o`, `float32`) trained with `scripts/c_train.py --smoke`, AmberTools 24 `sander`, and `emle-engine 1.0.0` on a laptop 8-core CPU and laptop CUDA GPU (`dt = 1 fs`, window `w04`, `RC0 = -2.10 Å`, `k_amber = 50.0 kcal/(mol*Å^2)`).

### Periodic Box vs `qmcut=12.0 Å` Pre-Flight Finding
- Original 12 Å-buffer box (`758` waters, `a = 31.013 Å` truncated octahedron): inscribed diameter `min_height = a * sqrt(2/3) = 25.322 Å` (`R_sphere = 12.661 Å`). `sander` aborts with `QM_CHECK_PERIODIC` at `qmcut=12.0 Å` (`QM span 5.084 + 24.0 = 29.084 Å > 25.322 Å`; max safe `qmcut ~ 9.0–9.4 Å` across extended conformers).
- Resized 18 Å-buffer OPC3 box (`2,043` waters, `6,143` atoms, `a = 44.086 Å`): inscribed diameter `min_height = 35.996 Å` (`R_sphere = 17.998 Å`), passing `QM_CHECK_PERIODIC` at `qmcut=12.0 Å` with `> 5.5 Å` margin.

### Throughput Benchmarks (`w04`, `dt = 1 fs`, `qmcut = 12.0 Å`)

| Phase | System Size | Device | Parts x Steps | Wall Time (s) | ms/step | Throughput (ps/day) |
|---|---:|---|---|---:|---:|---:|
| Gas | 14 atoms | Laptop GPU | Part 1 (`50`) | `4.85` | `96.97` | `891.0` |
| Gas | 14 atoms | Laptop GPU | Part 2 restart (`50`) | `4.02` | `80.45` | `1,073.9` |
| Gas | 14 atoms | Laptop CPU | Part 1 (`50`) | `4.08` | `81.59` | `1,059.0` |
| Water (NVT, `qmcut=12 Å`) | 6,143 atoms | Laptop GPU | Part 1 (`50`) | `6.88` | `137.61` | `627.9` |
| Water (NVT, `qmcut=12 Å`) | 6,143 atoms | Laptop GPU | Part 2 restart (`50`) | `6.98` | `139.54` | `619.2` |
| Water (NVT, `qmcut=12 Å`) | 6,143 atoms | Laptop CPU | Part 1 (`50`) | `7.57` | `151.35` | `570.9` |

*(For a 14-atom QM region, ~70–80 ms/step is `sander` + per-step Python socket client fork/exec overhead, so CPU and GPU throughputs are closely matched; 20 ps/window takes ~46 min on laptop GPU or ~50 min on laptop CPU, fitting comfortably inside a 2-hour HPC slot.)*

### `sander` `ptchrg.xyz` Shell Audit vs Stage X1 Whole-Water Extraction

Frame-by-frame audit of the 10 captured `qmcut = 12.0 Å` water snapshots (`step_000000`..`step_000090`):
- **`sander` selects MM point charges atom-by-atom (`min_{j in QM} |r_i - r_j| <= 12.0 Å`), NOT whole water molecules.**
- On `step_000000` (compared directly against `eq.rst7` after removing `sander`'s QM centering shift, residual `1.8e-15 Å`):
  - `sander` `ptchrg.xyz`: **1,124 sites** (`333` intact 3-site waters + `80` partial boundary waters, `net_q = -3.133 e`).
  - Wigner-Seitz atom-by-atom (`<= 12.0 Å`): **1,124 sites** (**1,124/1,124 exact match, 0 sander-only, 0 WS-atom-only**).
  - Stage X1 Wigner-Seitz whole-water (`<= 12.0 Å`): **1,239 sites** (`413` intact waters, `net_q = 0.000 e`, 115 extra boundary sites).
- Across the 10 captured steps, `sander`'s `ptchrg.xyz` net charge fluctuated between `-8.95 e` and `+6.71 e` (`1,111–1,129` sites).
- **Implication**: Reconstructing whole-water shells offline from `.nc` trajectories would NOT match the point-charge field that `sander` + `emle-server` actually sampled. Lossless capture via `d_orca_capture.py` is mandatory so Stage B2, Stage C, and Stage E evaluate on the exact same `ptchrg.xyz` sites for exact embedding cancellation.

### Offline MACE + EMLE Replay Verification

Evaluated across 4 captured geometries each (`step_000000`, `step_000020`, `step_000050`, `step_000090`) against offline Stage C `MACECalculator` (`float32`) and `c_emle.default_emle` (`float64`, plus `float32` matching `emle-server`):
- **Gas phase**:
  - `max |E_tot - E_vac| = 0.000e+00 Eh` across all 110 `emle_energy.txt` steps (exact zero embedding).
  - Offline MACE matches `orc_job.engrad` to `|dE| <= 9.1e-12 eV` and `max |dF| <= 3.9e-8 eV/Å`.
- **Water phase (`MACEEMLE` TorchScript backend)**:
  - `MACEEMLE` returns MACE's `"interaction_energy"` (omitting `Σ atomic_E0(C5H8O1) = -7358.92773438 eV`).
  - `E_vac(server) + Σ atomic_E0(C5H8O1) - E_vac(offline MACE) = +4.883e-4 eV` (exact 1 float32 ULP at `-7359 eV`) with **`0.000e+00 eV` spread** across all 4 geometries.
  - Embedding energy `E_tot(server) - E_vac(server)` matches offline EMLE within `8.4e-5 eV` (`0.0019 kcal/mol`) in `float32` and `1.6e-4 eV` (`0.0037 kcal/mol`) vs `c_emle.py` `float64`.
  - Total QM forces (`orc_job.engrad` vs offline `MACE + EMLE` forces) match to `max |dF_QM| <= 9.1e-6 eV/Å`.

### 3-Way Step Alignment (`DUMPAVE` ↔ `d_orca_capture.py` ↔ NetCDF) & Stage E Handoff
- `DUMPAVE` and `d_orca_capture.py` align on local steps `0, stride, ..., nstlim - stride` (`0..49` in part 1, `50..99` in part 2 with `irest=1` restart): `max |RC(captured QM) - RC(DUMPAVE)| = 0.000415 Å` (gas) and `0.000432 Å` (water), within `DUMPAVE`'s 3-decimal rounding (`<= 0.002 Å`).
- NetCDF (`prod_part01.nc`, `ntwx=10, nstlim=50`) writes frames at steps `10, 20, 30, 40, 50` (frame 4 = step 50 = first step of `part02`), matching the corresponding captured `inpfile.xyz` geometries to `9.1e-8 – 1.7e-6 Å` centered RMSD when joined by explicit MD step number.
- `d_extract.py` (tagged `--run-id smoke_diag --ensemble diagnostic --selection random`) produced `frames.extxyz` and `frames_pc.npz` that passed both `b2_make_inputs.py` and `make_stage_e_input.py` (`rc=0`, `pc_check=passed`, `snapshot_check=passed (5/5)`).

---

## 5. OpenMM + `sire.qm.emle` Water Runner (`scripts/d_openmm.py`, Proposal #96)

`scripts/d_openmm.py` implements an in-process GPU-accelerated NVT water ML/MM umbrella-sampling runner using OpenMM + `sire.qm.emle` + direct GPU Stage C MACE (`ScaleShiftMACE` loaded strictly via `scripts/c_mace_weights.py`) to eliminate Amber `sander`'s per-step fork/exec + TCP socket overhead while preserving the exact Stage D Hamiltonian and `d_extract.py` output contract.

### Verified Hamiltonian & Field-Convention Parity (`system/water.prmtop` + `data/b1/water_seeds/w21.rst7`)
- **Embedding field convention (`sire_atomwise_12A` ≡ `sander_atomwise_12A`)**: with `cutoff='12A'` and `neighbour_list_frequency=0` (default), `sire.qm.emle` selects MM point charges atom-by-atom via Wigner-Seitz minimum image (`min_{j in QM} |r_i - r_j| <= 12.0 Å`) with unmodified OPC3 charges (`-0.89517`, `+0.447585` e) — **1,088 / 1,088 exact match** against Amber `sander`'s `ptchrg.xyz` shell (`0` Sire-only, `0` WS-only, max coordinate diff `<= 4.2e-6 Å`).
- **QM-MM LJ & exclusions**: QM charges are zeroed in `NonbondedForce`, QM-QM pairs excluded, and GAFF2 QM-MM LJ forces match a direct Amber-prmtop OpenMM reference to `max |dF_QM| = 1.5e-5 kJ/(mol·nm)` (`~1e-7` relative).
- **Rigid water / flexible solute**: `constraint='h_bonds', perturbable_constraint='none'` yields `0` QM constraints and `6,129` rigid OPC3 water constraints (`3 × 2,043`), matching Amber `ntc=2, ntf=2, noshakemask=':AVE'`.
- **Vacuum MACE parity**: direct GPU `ScaleShiftMACE` (`interaction_energy`, elemental offsets excluded) matches ASE `MACECalculator` to `|dE| = 0.0`, `max |dF| = 2.2e-8 eV/Å`.
- **Restraints & wall**: exact `openmm.CustomCompoundBondForce` for the 1D RC umbrella and Proposal `#65` flat-bottom upper wall (`s = d(O3-C4) + d(C1-C6)`, C1 quadratic + linear tail), with canonical `disang.rst` + `disang_sha256` provenance guards matching `d_prepare.py`.
- **Upstream library caveats handled automatically**:
  1. Passes `atomic_numbers=None` to `EMLECalculator` (avoiding the upstream `SpeciesConverter` duplicate-species bug when explicit atomic numbers are supplied).
  2. Calls `torch.serialization.add_safe_globals([slice])` on PyTorch `>= 2.6` before importing `e3nn==0.4.4`.
- **Throughput (local RTX 3050 Ti laptop GPU, 6,143 atoms, `v2`-sized MACE + real `EMLE`, `dt = 1 fs`)**:
  - `cuda/cuda`, `neighbour_list_frequency=0` (exact per-step shell): **`30.6 ms/step`** (`2,824 ps/day`, `2.81 min` per 5.5 ps window — **4.5× faster** than `sander + emle-server` at `138 ms/step` on the same GPU).
  - `cuda/cuda`, `neighbour_list_frequency=10`: `28.7 ms/step` (`2.63 min` per 5.5 ps window).

### Example Usage (`0.5 ps eq + 5 ps prod`, B1 water seeds, Proposal #96)

```bash
python3 scripts/d_openmm.py \
  --outdir runs/d1_water_omm \
  --run-id d1_water_omm \
  --windows base \
  --mace-model models/stage-c-gas-v2/weights.json \
  --mace-commit <commit_sha> \
  --init-dir data/b1/water_seeds \
  --eq-steps 500 --prod-steps 5000 \
  --device cuda --openmm-platform CUDA --dtype float32
```

Downstream extraction uses the exact same `scripts/d_extract.py --phase water` and `scripts/make_stage_e_input.py` commands as Section 3 above.


### Gas phase (`--phase gas`, #134)
`--phase gas` runs the same route on `system/gas.prmtop` (default; `--gas-rst7` fallback, or per-window seeds via `--init-dir` with `gas/wXX/...` or `wXX.rst7`): vacuum, `NoCutoff`, no MM particles, all GAFF2 solute terms zeroed by `sire.qm.emle`, so the solute energy is MACE alone (total energy with E0, as `d_orca_capture.mace_vacuum_backend` in the sander gas route; EMLE is not called with 0 MM sites). Thermostat, time step, RC umbrella, sum wall and seeds per window are as in water; windows follow the gas grid (`all` = 0–65). Output goes to `<outdir>/gas/wXX/` without box or point charges, ready for `d_extract.py --phase gas`.
The context gets a 100 nm box that no force uses: sire's `QMForce` minimum-images the QM atoms in the context box even without PBC, and the default box (the solute's bounding box) splits the molecule.
One `data/d_gas_v3` frame reproduces the sander gas callback to 8e-10 eV / 6e-9 eV/Å (float64) and the captured sander energy to 1.7e-6 eV (`test_d_openmm.py`).
