# Stage B2 gas-phase labels (proposal #9; validation frames #39)

| File | Source frames | Frames written | Failed |
|---|---|---|---|
| `gas.extxyz` | `data/b1/gas.extxyz`, frames with `selected=1` (2285 of 8894) | 2285 | 0 |
| `stage_c_ts_gas.extxyz` | `validation/stage_c_ts/gas.extxyz` | 12 | 0 |

- Inputs: `scripts/b2_make_inputs.py` and `scripts/b2_parse.py` at main commit 1e2e458.
- Level: `r2SCAN-3c TightSCF EnGrad` (keywords from `system/orca/reactant.inp`, Opt/Freq dropped), ORCA 6.1.0.
- Run: MareNostrum 5, SLURM job 49883437 (qos gp_debug), one core per single point; all 2297 jobs
  terminated normally.
- Units eV, eV/A, A; forces are minus the ORCA gradient. Format as in `scripts/b2_README.md`.
- No failed-frame file was written (0 failures). Counts read from the files.
- Date: 2026-12-08.

## Stretched-bond wall labels (proposal #70, row 6; frames from #74)

| File | Source frames | Frames written | Failed |
|---|---|---|---|
| `gasstretch.extxyz` | `data/b1/gasstretch.extxyz`, frames with `selected=1` (300 of 5500) | 300 | 0 |

- Inputs: `scripts/b2_make_inputs.py --keywords-from system/orca/reactant.inp` and `scripts/b2_parse.py
  --phase gas --orca-versions 6.1.0` at main commit 7919aae. Level `r2SCAN-3c TightSCF EnGrad`, RKS, ORCA 6.1.0.
- Run: MareNostrum 5, SLURM job 49886579 (qos gp_debug), one core per single point; all 300 jobs
  terminated normally with converged SCF.
- `b2_parse.py` keeps only the standard B2 fields; the stretch provenance (`sibling_group`,
  `parent_frame_id`, `min_bond_target`, ...) stays in `data/b1/gasstretch.extxyz`: join on `frame_id`.
- Frame IDs and geometries match the 300 `selected=1` records of `data/b1/gasstretch.extxyz` exactly.
- Fragments (heavy-atom/H distance cut-offs): 122 frames are allyl + vinyloxy pairs; 178 have an H atom moved
  from C2 to C6 and are propene + ketene. All are closed-shell RKS single points (see the RKS note in
  `data/b1/README.md`).
- Date: 2026-12-08.

## Gas extension windows 46–65 (proposal #76, frames from PR #86)

| File | Source frames | Frames written | Failed |
|---|---|---|---|
| `gasext.extxyz` | `data/b1/gasext.extxyz`, frames with `selected=1` (1000 of 3884, 50 per window) | 1000 | 0 |

- Inputs: `scripts/b2_make_inputs.py --keywords-from system/orca/reactant.inp` and `scripts/b2_parse.py
  --phase gas --orca-versions 6.1.0` at main commit 55398fc. Level `r2SCAN-3c TightSCF EnGrad`, RKS, ORCA 6.1.0.
- Run: MareNostrum 5, SLURM job 49887247 (qos gp_debug), one core per single point; all 1000 jobs
  terminated normally with converged SCF.
- Frame IDs and geometries match the 1000 `selected=1` records of `data/b1/gasext.extxyz` exactly.
- Energies relative to the folded gas reactant (`system/energies.json`, `reactant`): +5.7 to +26.1 kcal/mol.
  Per-window means are 12.6–15.1 kcal/mol: lowest near the extended anti reactant (windows 56–59,
  RC ≈ −3.6 to −3.9 Å), about 1.4 kcal/mol higher at window 46 (RC −2.6 Å) and 2.5 kcal/mol higher at
  windows 63–65 (RC −4.3 to −4.5 Å).
- Date: 2026-12-08.

## Stage D gas v2 production frames, replicas r2 and r3 (#55 step 3, #70 row 1, frames from PR #103)

| File | Source frames | Frames written | Failed |
|---|---|---|---|
| `d_gas_v2_labels/r2.extxyz` | `d_gas_v2/r2/frames.extxyz` (920, 20 per window, windows 0–45) | 920 | 0 |
| `d_gas_v2_labels/r3.extxyz` | `d_gas_v2/r3/frames.extxyz` (920, 20 per window, windows 0–45) | 920 | 0 |

- Inputs: `scripts/b2_make_inputs.py --keywords-from system/orca/reactant.inp` and `scripts/b2_parse.py
  --phase gas --orca-versions 6.1.0` at main commit 167ca89. Level `r2SCAN-3c TightSCF EnGrad`, RKS, ORCA 6.1.0.
- Run: MareNostrum 5, SLURM job 49915256 (qos gp_resa, array of 2 × 36 cores), one core per single point; all
  1840 jobs terminated normally with converged SCF.
- Frame IDs and geometries match `d_gas_v2/r{2,3}/frames.extxyz` exactly, and the stage E `snapshot_digest`
  of every label equals `snapshot_sha256` in `d_gas_v2/r{2,3}/extraction_manifest.json`.
- Replicas r0 and r1 are not labelled: r0 w18 fell into a v2 energy hole and r1 w00 lost its C6 methylene
  H atoms (both left out of PR #103).
- **r3 window 32 is broken: do not use it.** In all 20 frames the O atom is 2.0–2.3 Å from every other atom
  (C=O bond broken; all other frames of r2/r3: ≤ 1.47 Å). The labels there are +208.8 to +243.5 kcal/mol above the
  folded reactant, while the MACE v2 energy stored in the extraction manifest is +25.7 to +36.3 kcal/mol. The labels
  are correct for those geometries; the trajectory is not a valid sample.
- Energies relative to the folded gas reactant (`system/energies.json`, `reactant`): r2 −12.0 to +42.2
  kcal/mol; r3 −11.9 to +43.6 kcal/mol without window 32.

## v2 gas failure paths (#98; failures reported in #103, #107, #102)

| File | Source frames | Frames written | Failed |
|---|---|---|---|
| `v2_failure_paths.extxyz` | 10 r0 w18 path points + 20 r1 w00 stage D frames | 30 | 0 |

- **r0 w18 energy-hole path** (`v2fail-r0w18-lam0.1` … `lam1.0`, `source_id=v2fail-r0w18`). Start: B1 frame
  `b1-gas-w18-00119` (`data/b1/gas.extxyz`). End: the v2 minimisation endpoint posted on #98
  (E_MACE −271.022267 Eh, C5–C6 0.181 Å). The end was Kabsch-aligned onto the start (rigid translation and
  rotation removed), then x(λ) = (1 − λ) x_start + λ x_end for λ = 0.1 … 1.0. C5–C6 (= shortest heavy-atom
  pair at every λ): 1.251, 1.116, 0.981, 0.847, 0.714, 0.583, 0.454, 0.333, 0.231, 0.181 Å.
  Script: `scripts/b2/make_v2_failure_paths.py` (one-off).
- **r1 w00 detached-H frames** (`d-gas-v2wall-r1_gas_w00_*`): all 20 window-0 frames of the stage D extraction of
  run `d-gas-v2wall-r1` (v2 model; this replica's data are not on main). H13 and H14 (the C6 methylene H) are
  33–136 Å from the nearest heavy atom; H12 is 2.0–2.7 Å from the nearest heavy atom.
- Inputs: `scripts/b2_make_inputs.py --keywords-from system/orca/reactant.inp` and `scripts/b2_parse.py
  --phase gas --orca-versions 6.1.0` at main commit 73e234d. Level `r2SCAN-3c TightSCF EnGrad`, RKS singlet,
  charge 0, ORCA 6.1.0. Run: MareNostrum 5, SLURM jobs 49916486 (all 30) and 49916844 (retry, see below),
  qos gp_resa, one core per single point. All jobs terminated normally with converged SCF.
- **SCF solutions.** In the first pass, 5 r1 frames (s000200, s001200, s008300, s010400, s010700) converged to an
  ionic, non-aufbau RKS solution: H⁺ and H⁻ on the two far H atoms (Mulliken ±1.00, LUMO 20 eV below the HOMO),
  282–284 kcal/mol above the neutral solution. These were rerun with `r2SCAN-3c TightSCF SlowConv EnGrad`
  (inputs again from `b2_make_inputs.py`; a larger MaxIter cannot be passed through its `!` line and was not
  needed). All 5 then reached the neutral solution (both far H at charge 0.00) like the other 15 frames; the
  file holds the SlowConv results for these 5. r0 λ = 0.8 has HOMO 0.19 eV above LUMO; the SlowConv rerun gave the
  same energy (to 1e-8 Eh), so the first-pass result is kept.
- r1 energies are RKS for a closed-shell singlet with two separated H atoms, so they include the RKS
  bond-breaking error (no `<S**2>`: restricted). Use them as "very high" labels, not as dissociation energies.
- Energies relative to the folded gas reactant (`system/energies.json`, `reactant`): r0 path +40 (λ 0.1) to
  +27 661 kcal/mol (λ 1.0), monotonic; r1 +382 to +417 kcal/mol (mean 398). Max |force| reaches 11 130 eV/Å at
  λ 1.0. MACE v2 on the same geometries: r0 path +41 to +323 kcal/mol, then falls to −367 at λ 1.0; r1 +26 to
  +36 kcal/mol.
- Fields: standard B2 fields only. λ is in the frame ID; the parent B1 frame is `b1-gas-w18-00119`.
- Date: 2026-12-09.

## Stage D gas v3 production frames, replicas r0–r3 (#116 step 3, frames from PR #124)

| File | Source frames | Frames written | Failed |
|---|---|---|---|
| `d_gas_v3_labels/r0.extxyz` | `d_gas_v3/r0/frames.extxyz` (1320, 20 per window, windows 0–65) | 1320 | 0 |
| `d_gas_v3_labels/r1.extxyz` | `d_gas_v3/r1/frames.extxyz` (1320, 20 per window, windows 0–65) | 1320 | 0 |
| `d_gas_v3_labels/r2.extxyz` | `d_gas_v3/r2/frames.extxyz` (1320, 20 per window, windows 0–65) | 1320 | 0 |
| `d_gas_v3_labels/r3.extxyz` | `d_gas_v3/r3/frames.extxyz` (1320, 20 per window, windows 0–65) | 1320 | 0 |

- Inputs: `scripts/b2_make_inputs.py --keywords-from system/orca/reactant.inp` and `scripts/b2_parse.py
  --phase gas --orca-versions 6.1.0` at main commit 59f5b48 (the #124 merge), as for v2 (#107). Level
  `r2SCAN-3c TightSCF EnGrad`, RKS, charge 0, singlet, vacuum only.
- Run: MareNostrum 5, SLURM job 49930689 (qos gp_resa, array of 4 × 36 cores), one core per single point,
  OMP_NUM_THREADS=1. 11–13 min per replica, no resubmits. All 5280 jobs terminated normally with converged SCF
  and `Program Version 6.1.0`.
- Frame IDs and `%.6f` geometry hashes match `d_gas_v3/r{0..3}/frames.extxyz` exactly, and the stage E
  `snapshot_digest` of every label equals `snapshot_sha256` in `d_gas_v3/r{0..3}/extraction_manifest.json`.
- No H atom changed its nearest heavy atom (vs `system/orca/reactant.inp`). The largest nearest-neighbour
  distance of any atom in any frame is 1.47 Å (v2 r3 w32 had 2.0–2.3 Å).
- Small HOMO/LUMO gap warnings (printed during SCF iterations): 11 / 10 / 16 / 15 frames in r0–r3, min gap
  0.062 Eh, mostly windows 20–22 (near the TS).
- Energies relative to the folded gas reactant (`system/energies.json`, `reactant`): −12.5 to +45.9 kcal/mol.
  Max |force| 6.6 eV/Å.
- DFT − MACE v3 (`energy_vac` − `server_energy_Eh` of the extraction manifest), minus each replica's mean:
  overall SD 0.55 / 0.57 / 0.56 / 0.58 kcal/mol in r0–r3. Per-window mean shift −0.79 (w18) to +0.86 (w62),
  per-window SD 0.13–1.13 kcal/mol. No window has |shift| > 5 or SD > 3.
- Date: 2026-12-09.
