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
