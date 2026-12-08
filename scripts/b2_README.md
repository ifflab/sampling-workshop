# Stage B2: labelling pipeline (proposal #9)

Frames from stage B1 -> ORCA r2SCAN-3c single points -> labelled data in `data/`.
No QM code is run by these scripts; they write inputs and read results.

## Steps
1. `b2_make_inputs.py frames.extxyz --pc frames_pc.npz --outdir work --keywords-from system/orca/<stage A input>.inp`
   writes `work/<frame_id>/vac.inp` (and `emb.inp` + `emb.pc` for water frames), `work/manifest.json`
   and `work/jobs.txt` (inputs still to run). `--keywords-from` takes the `!` line of the stage A
   optimisation input, drops Opt/Freq-type keywords and adds `EnGrad`, so labels share the reference level.
2. Run every input from its own folder, e.g. `cd work/<frame_id> && orca vac.inp > vac.out`
   (ORCA 6.1.0 writes `vac.engrad` next to it).
3. `b2_parse.py work --frames frames.extxyz --phase gas --name gas --outdir data`, then the same with
   `--phase water --name water`. Failed frames are listed in `data/<name>_failed.json` and marked in the
   manifest; re-running step 1 queues them again and leaves finished frames alone.

## Input from B1
`frames.extxyz`: solute only, atoms in the order of `system/rc.json`, positions in A. Per-frame fields
`frame_id` (letters, digits, `_-.`, max 64), `source_id` (trajectory or independent block), `window_id`,
`rc` (A), `phase` (`gas` or `water`), optional `selected` (0/1, default 1; frames with 0 get no input but stay
in the manifest). `frames_pc.npz` (water only): `frame_id`, `offset`, `q` (e), `pos` (A), CSR layout.

## Output (`data/<name>.extxyz`, units eV, eV/A, A)
Per frame: `frame_id source_id window_id rc phase selected level hartree_to_ev bohr_to_ang energy_vac`,
column `forces_vac`; water frames also `energy_emb`, `e_int = energy_emb - energy_vac`, column `forces_emb`,
and `data/<name>_pc.npz` with the point charges exactly as given to ORCA (`b2_io.load_pc` -> `{frame_id: (q, pos)}`).
Forces are minus the ORCA gradient. GAFF2 Lennard-Jones is in no label; it is counted once on the MM side.

## Not covered
The `.engrad` layout, the `%pointcharges` file (`q x y z`, A) and the `* xyz 0 1` input are written from
ORCA's documented formats and are tested against mock files only (`python3 scripts/test_b2.py`). The first real
test is the stage X cross-check with a local ORCA 6.1.0.

## Forces in the field
For water frames `forces_emb` is minus the ORCA gradient on the **QM atoms** of the in-field single point.
The gradient on the point charges (`.pcgrad`) is not read; it is not a label for the solute.

## To check on real ORCA output before production (stage X)
`e_int = energy_emb - energy_vac` is only the QM-embedding interaction if ORCA's final single-point energy
with point charges leaves out the point charge - point charge self-energy. Check one water frame: compute
`emb - vac` with the full charge set and again with all charges scaled by 0.5. A pure QM-charge interaction is
close to linear in the charges (plus a small polarisation term), so the scaled value is about half; a
charge-charge term would scale by 4. If a charge-charge term is present, subtract sum_i<j q_i q_j / r_ij
(computed from `emb.pc`) in `b2_parse.py` before writing `energy_emb`; that change would follow in a separate
pull request together with the result of the check.
