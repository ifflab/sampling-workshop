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
