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
- Date: 2026-12-09.
