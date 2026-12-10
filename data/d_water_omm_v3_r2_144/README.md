# Stage D Water OpenMM ML/MM (`v3`, `r2` — #144 13-Window 20 ps Extensions)

Parts 1–4 (`0–20 ps` production, `+15 ps` extension per window) for the 13 #144 target windows (`w17, w18, w24, w25` flanking the TS and `w54–w62` at the reactant minimum) of water replica `r2` (`seed = 2028`, MACE `v3` `a4909902...`, default EMLE, OpenMM CUDA `float32`).

## Summary

- **Run ID:** `d1_water_omm_v3_r2_144`
- **Windows:** 13 (`w17, w18, w24, w25, w54–w62`), 20 ps total (`part01`–`part04`, 5 ps each)
- **Extracted frames:** `3,800` (`300/window` for 12 windows; `200` for `w62` where 200 decorrelated snapshots were available without padding)
  - Part breakdown: `part01: 935`, `part02: 937`, `part03: 961`, `part04: 967`
  - Overlap with `data/d_water_omm_v3_r2/frames.extxyz` (`part01` only): `892` frames (by `(window_id, part, step)`), leaving `2,908` new `part02–04` frames needing fresh B2 labels
- **Gates (`extraction_manifest.json`):** `integrity_gate_passed = true`, `topology_gate_passed = true`
- **Point charges:** Split cleanly into two `< 50 MB` CSR archives (`frames_pc_w17-w56.npz`: 2,100 frames, 42.94 MB; `frames_pc_w57-w62.npz`: 1,700 frames, 36.51 MB), verified bit-identical to the unsplit `frames_pc.npz`.
