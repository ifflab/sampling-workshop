# #144 B2 labels: water r0–r2, 20 ps windows w17, w18, w24, w25, w54–w62

r2SCAN-3c TightSCF EnGrad (ORCA 6.1.0), in vacuum and with MM point-charge embedding. Inputs come from `scripts/b2_make_inputs.py --pc`
and are parsed with `scripts/b2_parse.py`, as `d_water_omm_v3_labels`. All checks passed (`b2check`: 0 failed frames, 0 moved H).
r0 has 15 frames with a small HOMO/LUMO gap (min 0.088 Eh), mostly in w24/25. They are kept, as in earlier sets.

| replica | frames | source MD |
|---|---|---|
| r0 | 3,900 | `d1_water_omm_v3` (+ `_ext` outdir for w54–62), parts 1–4 |
| r1 | 3,606 (w18: 6; old frames used in stage E) | `d1_water_omm_v3_r1`, parts 1–4 |
| r2 | 3,800 (w62: 200) | `data/d_water_omm_v3_r2_144` (#149) |

Files: `water_rR.extxyz` (labels), `water_rR_pc_part{1,2}of2.npz` (point charges, CSR, split by frame order to stay under
100 MB; rejoin in order with `data/d_water_omm_v3/join_pc.py out.npz part1 part2`), `extraction_manifest_rR.json`.
`split_pc.py` made the parts; the round trip was checked bit-exact. Stage E inputs and results: `results/water_v3_144` (#152).
