# Stage B2 water QM/MM labels (proposal #70 row 4; frames from PR #101)

| File | Source frames | Frames written | Failed |
|---|---|---|---|
| `water.extxyz` | `data/b1/water.extxyz`, frames with `selected=1` (2254 of 8797) | 2254 | 0 |
| `water_pc.npz` | point charges as given to ORCA, read back from each `emb.pc` | 2254 | 0 |

- Inputs: `scripts/b2_make_inputs.py --pc data/b1/water_pc.npz --keywords-from system/orca/reactant.inp` and
  `scripts/b2_parse.py --phase water --orca-versions 6.1.0` at main commit 7bdcb25. Level `r2SCAN-3c TightSCF EnGrad`,
  RKS, charge 0, singlet, ORCA 6.1.0. Each frame has a vacuum (`vac`) and an in-field (`emb`) single point.
- Field: atom-wise 12 Å point charges from B1 (`embedding_field_convention=sander_atomwise_12A`, #100), 1041–1164
  sites per frame. No `DoEQ`: `energy_emb` holds no charge-charge term. `e_int = energy_emb - energy_vac`.
- Run: MareNostrum 5, SLURM job 49914625 (qos gp_debug, 36 cores, one core per single point, 41 min); timing job
  49914518 (33 s per frame for vac + emb on one core). All 4508 jobs terminated normally with converged SCF.
- Frame IDs and geometries match the 2254 `selected=1` records of `data/b1/water.extxyz` exactly; charges and
  positions in `water_pc.npz` are bit-identical to `data/b1/water_pc.npz` for every frame.
- H topology (`b1common.h_moves` vs `system/orca/reactant.inp`, #83): no frame has a moved H.
- 298 frames print ORCA's `Small HOMO/LUMO gap` warning in at least one job (212 vac, 286 emb outputs; smallest
  gap 0.059 Eh).
- Windows 16 and 17 have 18 and 36 frames (long tau_int in B1, see `data/b1/README.md`), not 50. Their
  per-window means have larger errors than the other windows.
- Energies relative to the folded gas reactant (`system/energies.json`, `reactant`): ΔE_vac −10.9 to +45.8,
  ΔE_emb −40.1 to +42.6, e_int −38.8 to +3.7 kcal/mol. Per-window means: ΔE_emb peaks at window 20 (RC −0.65 Å,
  +26.3) and e_int becomes more negative from about −6 (reactant side) to about −13 (product side).
- Date: 2026-12-09.

# Stage B2 water labels for the stage D sire/OpenMM frames (`d_water_openmm_labels/`; frames from PR #114)

| File | Source frames | Frames written | Failed |
|---|---|---|---|
| `d_water_openmm_labels/water.extxyz` | `data/d_water_openmm/frames.extxyz`, all `selected=1` (920 = 20 × 46 windows) | 920 | 0 |
| `d_water_openmm_labels/water_pc.npz` | point charges as given to ORCA, read back from each `emb.pc` | 920 | 0 |

- Inputs: `scripts/b2_make_inputs.py data/d_water_openmm/frames.extxyz --pc data/d_water_openmm/frames_pc.npz
  --keywords-from system/orca/reactant.inp` and `scripts/b2_parse.py --phase water --name water --orca-versions 6.1.0`
  at main commit d1eb40f. Level `r2SCAN-3c TightSCF EnGrad`, RKS, charge 0, singlet, ORCA 6.1.0 (in all 1840 outputs).
- Field: the charges EMLE saw in the #113 run (`embedding_field_convention=sire_atomwise_12A`, sire 2025.2.0, no
  charge switch), 1042–1165 sites per frame. No `DoEQ`. `e_int = energy_emb - energy_vac`.
- Run: MareNostrum 5, SLURM job 49921522 (qos gp_debug, 36 cores, one core per single point, 17 min). All 1840 jobs
  terminated normally with converged SCF.
- Frame IDs and `%.6f` geometry hashes match the 920 frames of `data/d_water_openmm/frames.extxyz` exactly. Charges
  and positions in `water_pc.npz` are bit-identical to `data/d_water_openmm/frames_pc.npz` for every frame.
- H topology (`b1common.h_moves` vs `system/orca/reactant.inp`, #83): no frame has a moved H.
- 25 frames print ORCA's `Small HOMO/LUMO gap` warning in at least one job (14 vac, 23 emb outputs; smallest gap
  0.072 Eh). They are mostly in windows 20–22 and 28.
- Energies relative to the folded gas reactant (`system/energies.json`, `reactant`): ΔE_vac −12.3 to +44.4,
  ΔE_emb −43.1 to +34.5, e_int −38.1 to −0.6 kcal/mol. Max |F| is 7.4 eV/Å. Per-window mean ΔE_emb peaks at
  window 19 (RC −0.72 Å, +21.6 kcal/mol).
- DFT/MM vs ML/MM (`energy_emb` − `server_energy_Eh` in `d_water_openmm/extraction_manifest.json`, after subtracting
  the global mean): the per-window mean is −2.5 to +2.2 kcal/mol and the per-window SD is 0.9 to 2.4 kcal/mol (n = 20
  each). No window has a mean shift above 5 or an SD above 3. The shift is negative on the reactant side (w00–w09,
  −0.9 to −2.5) and positive on the product side (w28–w45, −0.1 to +2.2).
- Date: 2026-12-09.
