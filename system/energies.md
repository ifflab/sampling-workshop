# Gas-Phase Reference Energies (r2SCAN-3c, ORCA 6.1.0, 300.0 K)

All stationary points were optimized with ORCA 6.1.0 at the `r2SCAN-3c TightSCF` level and verified by analytical harmonic frequency calculations at `T = 300.0 K`, `P = 1.0 atm`. All geometries share the canonical 14-atom ordering (`C1, C2, O3, C4, C5, C6, H7–H14`; see `rc.json`).

## Key Stationary Points (300.0 K)

| Structure | File | $E$ (Eh) | ZPE (Eh) | $G_{300}$ (Eh) | $\Delta E$ (kcal/mol) | $\Delta G_{300}$ (kcal/mol) | $\nu_{\mathrm{imag}}$ (cm$^{-1}$) | $d(\mathrm{O3\text{-}C4})$ (Å) | $d(\mathrm{C1\text{-}C6})$ (Å) | RC (Å) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Global minimum reactant (s-cis, anti, cis) | `reactant_extended.xyz` | -270.43925755 | 0.117732 | -270.35190823 | +0.00 | +0.00 | none (0) | 1.4223 | 5.0740 | -3.6517 |
| Folded pre-reactive reactant (s-cis, gauche, cis; chair-precursor) | `reactant.xyz` | -270.43816392 | 0.117734 | -270.35078820 | +0.69 | +0.70 | none (0) | 1.4267 | 3.5371 | -2.1105 |
| Folded skew reactant (s-cis, gauche, skew) | — | -270.43785570 | 0.117731 | -270.35067871 | +0.88 | +0.77 | none (0) | 1.4343 | 3.7615 | -2.3271 |
| Chair Claisen transition state | `ts.xyz` | -270.39991389 | 0.115920 | -270.31328400 | +24.69 | +24.24 | -437.52 | 1.8938 | 2.3266 | -0.4329 |
| Boat Claisen transition state (comparison) | — | -270.39315920 | 0.115476 | -270.30731707 | +28.93 | +27.98 | -409.18 | 1.9694 | 2.4098 | -0.4405 |
| Folded pent-4-enal product | `product_folded.xyz` | -270.46644275 | 0.117114 | -270.38018880 | -17.06 | -17.75 | none (0) | 3.4681 | 1.5319 | +1.9362 |
| Global minimum pent-4-enal product (extended) | `product.xyz` | -270.46766300 | 0.117022 | -270.38163279 | -17.82 | -18.65 | none (0) | 5.2680 | 1.5287 | +3.7393 |

*Relative energies $\Delta E$ and $\Delta G_{300}$ above are referenced to the global-minimum extended reactant (`reactant_extended.xyz`, `s-cis, anti, cis`, RC = −3.6517 Å).*

## Barrier & Reaction Energy Summary (kcal/mol)

| Quantity | $\Delta E$ | $\Delta(E+\mathrm{ZPE})$ | $\Delta H_{300}$ | $\Delta G_{300}$ |
|---|---:|---:|---:|---:|
| Chair TS vs. global-min reactant (`reactant_extended.xyz`) | +24.69 | +23.55 | +23.07 | +24.24 |
| Chair TS vs. folded pre-reactive reactant (`reactant.xyz`) | +24.00 | +22.86 | +22.42 | +23.53 |
| Boat TS minus Chair TS | +4.24 | — | — | +3.74 |
| Product (global min) vs. Reactant (global min) | -17.82 | -18.27 | -18.11 | -18.65 |
| Product (folded) vs. Reactant (folded) | -17.75 | -18.13 | -17.98 | -18.45 |

## Chair TS Verification

- **Imaginary frequency**: `-437.52 cm^-1` (exactly 1 imaginary mode).
- **Normal-mode displacement**: Moving ±0.1 along the imaginary mode changes `(d(O3-C4), d(C1-C6), RC)` from `(1.8105, 2.4013, -0.5908 Å)` through `(1.8938, 2.3266, -0.4329 Å)` to `(1.9770, 2.2520, -0.2750 Å)`, confirming concerted O3–C4 cleavage and C1–C6 bond formation.
- **Chair conformation**: Alternating 6-membered ring dihedrals `[-79.05, 55.89, -70.46, 70.73, -56.62, 71.78]` deg, with C2 (−0.614 Å) and C5 (+0.652 Å) on opposite sides of the `(O3, C4, C6, C1)` plane (max plane deviation 0.019 Å). The boat TS lies +4.24 kcal/mol higher in $E$ (+3.74 kcal/mol in $G_300$).

## Conformer Survey (Initial Screening at 298.15 K)

| Conformer | $E$ (Eh) | $\Delta E$ vs. global min (kcal/mol) | $n_{\mathrm{imag}}$ | $d(\mathrm{O3\text{-}C4})$ (Å) | $d(\mathrm{C1\text{-}C6})$ (Å) | RC (Å) |
|---|---:|---:|---:|---:|---:|---:|
| `product_p2_extended` | -270.46766301 | -17.82 | 0 | 5.2680 | 1.5287 | +3.7393 |
| `product_p4_extended_cis` | -270.46745972 | -17.70 | 0 | 5.1685 | 1.5190 | +3.6495 |
| `product_p1_folded` | -270.46644276 | -17.06 | 0 | 3.4681 | 1.5319 | +1.9362 |
| `product_p3_gauche` | -270.46544595 | -16.43 | 0 | 5.6798 | 1.5419 | +4.1379 |
| `reactant_c7_scis_anti_cis` | -270.43925755 | +0.00 | 0 | 1.4223 | 5.0740 | -3.6517 |
| `reactant_c2_scis_anti` | -270.43879521 | +0.29 | 0 | 1.4350 | 5.2401 | -3.8051 |
| `reactant_c8_scis_gauche_cis` | -270.43816392 | +0.69 | 0 | 1.4267 | 3.5371 | -2.1105 |
| `reactant_c6_gauche_chair` | -270.43785570 | +0.88 | 0 | 1.4343 | 3.7615 | -2.3271 |
| `reactant_c1_scis_chair` | -270.43784136 | +0.89 | 0 | 1.4345 | 3.7554 | -2.3209 |
| `reactant_c9_scis_chair_tight` | -270.43783206 | +0.89 | 0 | 1.4344 | 3.7590 | -2.3246 |
| `reactant_c3_scis_gauche` | -270.43730785 | +1.22 | 0 | 1.4399 | 4.6557 | -3.2158 |
| `reactant_c5_strans_gauche` | -270.43626702 | +1.88 | 0 | 1.4385 | 4.9849 | -3.5465 |
| `reactant_c4_strans_anti` | -270.43485671 | +2.76 | 0 | 1.4365 | 5.7982 | -4.3616 |
| `ts_true_chair` | -270.39991389 | +24.69 | 1 | 1.8938 | 2.3266 | -0.4329 |
| `ts_chair_v2` | -270.39315921 | +28.93 | 1 | 1.9694 | 2.4098 | -0.4405 |
