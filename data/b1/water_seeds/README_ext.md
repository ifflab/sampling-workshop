# Water Extension Window Seeds (`w46.rst7`–`w68.rst7`, Proposal #133)

Per-window starting `.rst7` restarts for water reactant-extension windows `w46–w68` (`RC0 = −2.60` to `−4.80 Å`, 0.10 Å spacing) in `system/water.prmtop` (6,143 atoms, cubic box `43.148 Å`).

## Provenance
- **Starting point:** `w46.rst7` is an exact copy of `data/b1/water_seeds/w00.rst7` (SHA-256 `a39d837a…`).
- **Chain generation:** For each window `w = 46..67`, `w(w+1).rst7` is the `eq.rst7` output after 0.5 ps (500 × 1 fs) NVT equilibration at 300 K under `scripts/d_openmm.py` (main `a490990`, `models/stage-c-gas-v3/weights.json` + EMLE `emle_qm7_aev.mat` `0dcfdfa5…`, `k_harmonic = 100 kcal/(mol·Å²)`, sum wall `5.6 / 50 / 1.0`, `--seed 2028 --reset-velocities`, OpenMM CUDA float32).
- **Usage:** Replicas `r1` (`--seed 2027 --reset-velocities`) and `r2` (`--seed 2028 --reset-velocities`) share these exact starting structures with independent Maxwell-Boltzmann velocity redraws and RNG streams.
- **Verification:** All 69 files (`w00.rst7–w68.rst7`) pass `sha256sum -c SHA256SUMS`; all 23 extension restarts are valid NetCDF restarts with 6,143 finite atoms and exact `43.148 Å` box vectors.
