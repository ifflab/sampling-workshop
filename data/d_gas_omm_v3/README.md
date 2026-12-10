# Stage D gas phase run in OpenMM (#134 (c))

Gas-phase umbrella sampling run with the same engine as the water ML/MM runs (sire/OpenMM via `scripts/d_openmm.py --phase gas`, main 32c264f, #135), to test whether the gas (sander) vs water (OpenMM) engine difference explains the solvent-effect discrepancy in #132.

- Protocol identical to `data/d_gas_v3` (sander): same `r0` seeds, min 200 + eq 5000 + prod 12500 steps at 1 fs, sum wall 5.6/50/1.0, k = 100 kcal/(mol·Å²), 66 windows (w00–w65, extended grid), CPU float32, `models/stage-c-gas-v3/weights.json`.
- Extraction: `d_extract.py --phase gas --ensemble production --selection random --grid auto --equil-ps 0 --n-per-window 20 --seed 2026` → 66 windows, 1,308 frames; integrity and topology gates pass; min neighbour overlap 0.09 (w62–w63).
- PMF: `pmf.py r0/gas_ml_decorr.npz --bootstrap 100 --seed 2026` → `r0/pmf.txt`.

| gas run | ΔF‡ (kcal/mol) | ΔF_rxn | reactant min rc (Å) |
|---|---|---|---|
| OpenMM r0 (this) | 26.34 ± 0.19 | −16.96 | −3.81 |
| sander v3 r0–r3 mean ± SD (n=4) | 27.32 ± 0.80 | −15.9 ± 1.4 | −3.78 … −3.89 |

OpenMM r0 lies within the sander replica spread (sander r1: 26.36). The replica SD (0.8) is ~4× the per-run bootstrap error (0.2), so use replica spread for error bars.
