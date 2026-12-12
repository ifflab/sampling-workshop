# #157: 2D umbrella sampling in (rc, φ) and the gas–water barrier difference (#132)

kcal/mol, 300 K. φ = C1–C2–O3–C4 (atoms 1–4 of rc.json); P = |φ| < 30°, G = |φ| > 60°.

**Sampling.** Windows w11–w19 (rc0 −1.4 to −0.6 Å) are run on a grid of φ0 = 0, 20, 40, 60, 80°, plus fills at 30° (water r0–r1 w15–w18, water r2 w16–w18; gas r0–r2 w15–w18, gas r3–r5 w17–w19) and 50° (water r0–r1 w12–w15, water r2 w11–w15; gas r0–r2 w13–w15, gas r3–r5 w13–w17). The restraint is `--phi-restraint φ0 0.003` (#158; E = k·Δφ², k in kcal/mol/deg²). Water runs use the custom EMLE (`models/emle-custom-r2scan3c`, `--alpha-mode reference`), 4 × 5 ps; gas runs are 2 × 10 ps. All other windows come from the 1D runs. Seeds are P- or G-states from the 1D runs. For gas r3, only the 53 2D windows (`inputs/gas_r3_2d_v3.npz`) are committed here because the full 1D r3 trajectory was not local on that node.

**MBAR.** Two state sets:
- `*_v3` (#165, baseline): `scripts/mbar_inputs.py RUNS -o inputs/<set>.npz --exclude-1d 15 16 17 18 19` (#160).
- `*_v3x` (**final**, agreed on #157): 1D w11–w19 excluded; 2D windows kept. Built from the committed v3 files with `scripts/exclude1d.py inputs/<set>_v3.npz inputs/<set>_v3x.npz`, which drops the k_phi = 0 windows w11–w14. For gas r1 and water r0 (the two checked) this is identical, array for array, to `mbar_inputs.py --exclude-1d 11 … 19` on the raw runs.

Then `scripts/pmf_mbar.py inputs/<set>.npz --phi-form full --bootstrap 0 --map profiles/<set>_map.npz` (#159, #161, #164; φ mirror on). `gp.py profiles/*_map.npz` prints F(G) − F(P) per rc bin. Logs: `logs/r2_*.out`.

**Checks (v3x).**
- Every φ-neighbour overlap is ≥ 0.03: smallest 0.035–0.046 (gas), 0.038–0.041 (water).
- At the lowest populated 2D window bin (rc ≈ −1.63 to −1.74 Å), F(G) − F(P) is ≥ 3 kT (1.8 kcal/mol): gas +3.8 to +5.6, water +2.6 to +3.6.
- Crossover: water ≈ −1.25 to −1.30 Å, gas ≈ −1.12 to −1.16 Å.

**ML/MM barriers.**

| | r0 | r1 | r2 | r4 | r5 | mean (SEM) |
|---|---:|---:|---:|---:|---:|---:|
| water v3 | 19.80 | 20.34 | 19.76 | — | — | 19.97 (0.19) |
| water v3x | 19.70 | 20.29 | 19.66 | — | — | 19.88 (0.20) |
| gas v3 | 25.03 | 25.27 | 25.64 | 25.05 | 24.80 | 25.16 (0.14) |
| gas v3x | 25.02 | 25.28 | 25.65 | 25.05 | 24.80 | 25.16 (0.14) |

The 1D w11–w14 exclusion moves water by −0.05 to −0.10 in every replica and gas by ≤ 0.01.

**Window bootstrap (v3x, gas).** `pmf_mbar.py inputs/<set>_v3x.npz --phi-form full --bootstrap 10 --seed S`, seeds 1–5 (gas r1: seed 3 still running, so 40 samples), outputs `bootstrap/`. All bootstrap barriers are valid. Pooled SD over seeds:

| | gas r0 | gas r1 | gas r2 |
|---|---:|---:|---:|
| barrier | 25.02 | 25.28 | 25.65 |
| window-bootstrap SD | 0.20 | 0.19 | 0.19 |

The five gas replicas spread more than this (SD 0.32; χ² ≈ 10 on 4 dof against a bootstrap SD of 0.20). Replica-to-replica variation exceeds the window bootstrap, so **the replica SEMs are the reported errors**. The water bootstrap was cancelled: one water fit takes about 50 min, and the result could not change a conclusion (#170).

**DFT/MM (#166, MBAR-weighted).** `scripts/estimators_mbar.py inputs/<set>_v3x.npz labels/<set>_v3x_labels.npz --bootstrap 200 --seed 0 > estimators/est_<set>_v3x.txt` (#168). It computes the per-bin DFT − ML correction (exp and 2nd-order cumulant) with each labelled frame weighted by its MBAR weight. Then `scripts/bar166.py profiles/<set>_v3x.txt estimators/est_<set>_v3x.txt` adds the correction to the profile and takes the barrier (TS window −1.0 to 0.5 Å; bins with ESS_MBAR < 1 are dropped). Labels:
- water r0/r1: 2D labels (#166, `scripts/labels166.py`) plus #148 1D part-1 labels (`scripts/labels1d.py`), all custom EMLE; 7,083 / 7,256 labels.
- water r2: #148 1D part-1 labels only (`scripts/r2x.py`), 5,580 labels; no 2D labels.
- gas r0–r2: #133/#144 1D labels (`scripts/labelsgas.py`), 1,140 each.
- gas r4/r5: the same kind of labels, matched to MBAR samples by window and rc (`scripts/labelsrc.py`) because the 1D run directories were not local. On gas r0/r1 this matching reproduces the snapshot-step labels exactly. 1,140 / 1,138 labels (2 exact rc ties dropped).

Every label is matched to an MBAR sample (unmatched = 0).

| | r0 | r1 | r2 | r4 | r5 | mean (SEM) |
|---|---:|---:|---:|---:|---:|---:|
| water exp | 20.17 | 21.16 | 20.87 | — | — | 20.73 (0.29) |
| water cumulant | 19.36 | 20.18 | 19.86 | — | — | 19.80 (0.24) |
| gas exp | 24.25 | 24.56 | 25.05 | 24.75 | 24.32 | 24.59 (0.15) |
| gas cumulant | 24.25 | 24.49 | 25.06 | 24.75 | 24.32 | 24.57 (0.15) |

| ΔΔF‡ water − gas | 2D, v3x (final) | 1D, before #157 |
|---|---:|---:|
| ML/MM (n = 3 water, n = 5 gas) | −5.28 ± 0.25 | −2.8 |
| DFT/MM exp | −3.85 ± 0.33 | −2.8 |
| DFT/MM cumulant | −4.77 ± 0.28 | −3.7 |

Literature: −3 to −4. Errors are replica SEMs.

**TS-bin sampling (#166 acceptance: ESS ≥ 50 per TS bin per replica: NOT met).** Per TS bin (rc −1.0 to 0.5 Å):

| | labels per bin | ESS_MBAR per bin |
|---|---|---|
| water r0 | 38–115 | 0.2–7.1 |
| water r1 | 28–116 | 1.1–5.2 |
| water r2 | 5–94 | 0.3–4.2 |
| gas r0 | 1–23 | 1.0–10.7 |
| gas r1 | 3–32 | 2.3–9.2 |
| gas r2 | 1–20 | 0.4–8.4 |
| gas r4 | 2–19 | 1.9–9.0 |
| gas r5 | 1–29 | 0.9–9.1 |

In water the dE distribution at the TS is broad: SD 1.6–2.1 and skew +0.75 to +1.0. In gas, few labels fall in the TS bins.

**Reading.** In 1D, φ relaxed slowly between P and G near the TS (#156), so windows w15–w18 seeded from the two branches disagreed. Sampling φ explicitly makes ΔΔF‡(ML/MM) 2.5 kcal/mol more negative than in 1D: the water barrier drops more than the gas barrier. With the DFT − ML correction, ΔΔF‡ is −3.85 (exp) or −4.77 (cumulant). The two estimators err in opposite directions:
- exp is biased toward too small a correction at low ESS;
- the 2nd-order cumulant is biased too negative, because dE is skewed (3rd-cumulant term ≈ +1.5).

So the value is likely between them. The exp − cumulant gap (0.9) is larger than either SEM. Narrowing it needs more independent TS frames, not more replicas of the same design.

**Caveats.**
- Only water uses the custom EMLE; gas has no embedding.
- Water r2 has no 2D labels, and its TS bins at rc −0.74 / −0.64 hold 5–8 labels.
- The #166 ESS target is not met in any replica (table above).

**Historical (superseded).** The per-bin correction on the v3 set (`corr2d.py`, `logs/corr2d_50002096.out`; water n = 2, gas n = 3) gave ΔΔF‡ −5.0 ± 0.3 (cumulant), −4.3 ± 0.3 (exp). It did not use MBAR weights.
