# Stage D gas phase run in OpenMM (#134 (c))

Gas-phase umbrella sampling runs (r0–r3) with the same engine as the water ML/MM runs (sire/OpenMM via `scripts/d_openmm.py --phase gas`, main 32c264f, #135), to test whether the gas (sander) vs water (OpenMM) engine difference explains the solvent-effect discrepancy in #132.

- Protocol identical to `data/d_gas_v3` (sander): same `r0` seeds, min 200 + eq 5000 + prod 12500 steps at 1 fs, sum wall 5.6/50/1.0, k = 100 kcal/(mol·Å²), 66 windows (w00–w65, extended grid), CPU float32, `models/stage-c-gas-v3/weights.json`.
- Extraction: `d_extract.py --phase gas --ensemble production --selection random --grid auto --equil-ps 0 --n-per-window 20 --seed 2026` → 66 windows, 1,308 frames; integrity and topology gates pass; min neighbour overlap 0.09 (w62–w63).
- PMF: `pmf.py r0/gas_ml_decorr.npz --bootstrap 100 --seed 2026` → `r0/pmf.txt`.

Replicas r1–r3 use the sander v3 r1–r3 starting structures and `--seed 2026+R`; otherwise identical. Same extraction and PMF options per replica (`rR/pmf.txt`).

| replica | OpenMM ΔF‡ | sander v3 ΔF‡ | OpenMM − sander | OpenMM ΔF_rxn |
|---|---|---|---|---|
| r0 | 26.34 ± 0.19 | 28.30 ± 0.21 | −1.96 | −16.96 |
| r1 | 25.91 ± 0.19 | 26.36 ± 0.25 | −0.45 | −17.55 |
| r2 | 26.58 ± 0.21 | 27.42 ± 0.22 | −0.84 | −16.95 |
| r3 | 28.39 ± 0.22 | 27.20 ± 0.21 | +1.19 | −15.08 |
| r4 (#144, seed 2030) | 27.85 ± 0.20 | — | — | −15.70 |
| r5 (#144, seed 2031) | 25.62 ± 0.17 | — | — | −17.27 |
| mean ± SD (r0–r3 paired) | 26.81 ± 1.09 | 27.32 ± 0.80 | −0.52 ± 0.65 (SEM; 95% CI −2.6 to +1.6) | |
| mean ± SD (OpenMM r0–r5, n = 6) | 26.78 ± 1.10 (SEM 0.45) | — | — | |

No detectable engine offset (n = 4 pairs; equivalence within ±1 is not established). Per-run errors are bootstrap SDs; the
replica SD (0.8–1.1) is ~5× larger, so use replica spread for error bars. Pooled gas reference over all 10 runs (6 OpenMM + 4 sander): 27.00 ± 0.31 (SEM).
