# Gas v2 validation on fixed reference geometries

The fixed v2 model recovers the rising restricted-reference energy on both held-out parent families. Across the primary interval its relative-energy RMSE falls from 0.8997 to 0.02145 eV and its projected-force RMSE from 2.1933 to 0.06099 eV/Å. These estimates cover four non-anchor energy differences and eight endpoint projections from two parents. Twelve eligible held-out structures have unmeasured RKS-to-UHF stability. All nine w21 structures checked in the reference-label study showed a stability warning.

| Held-out parent | RKS rise, eV | v1 rise, eV | v2 rise, eV |
| --- | ---: | ---: | ---: |
| b1-gas-w20-00447 | +0.74072 | −0.35352 | +0.71777 |
| b1-gas-w23-00456 | +0.96108 | −0.19092 | +0.93359 |

![Restricted-reference, v1 and v2 energy and outward-force curves for the two held-out parents](heldout_stretch.png)

Each top panel measures energy above its own 2.30 Å point. Shading marks the 2.50–3.00 Å primary interval. Negative outward force indicates a restoring force along that segment. Reproduce the figure with `python validation/stage_c_gas_v2/plot_curves.py`.

| Frozen benchmark | v2 total energy RMSE, eV | v2/v1 | v2 force RMSE, eV/Å | v2/v1 |
| --- | ---: | ---: | ---: | ---: |
| 350 original test frames | 0.04912 | 0.700 | 0.06581 | 1.037 |
| 12 independent near-TS frames | 0.02620 | 0.379 | 0.08108 | 1.056 |

All four ratios meet the 1.20 ceiling. The signed mean ORCA minus v2 energy is −0.728, −0.281 and −0.977 kcal/mol in the original reactant, transition and product bands, respectively. The independent near-TS mean is −0.136 kcal/mol.

The fixed-geometry TS−folded-reactant energy is 24.002 kcal/mol for RKS, 24.299 for v1 and 22.734 for v2. For extended−folded reactant the values are −0.686, +2.207 and +4.155 kcal/mol. Both models reverse the stationary reactant ordering. The separate w26 validation parent gives v2 relative-energy RMSE 0.01684 eV and projected-force RMSE 0.10196 eV/Å. Its results do not enter the held-out gate.

The three #61 onset configurations descend from train-side parent `b1-gas-w21-00502`. Each appeared three times per training pass and is scored once here. The RKS-to-UHF stability check flagged all three. The per-frame energies, Cartesian force errors and model and geometry hashes are in `fit_side_onset.csv`.

| Replay time, fs | ORCA−v1, eV | ORCA−v2, eV | v1 force RMSE, eV/Å | v2 force RMSE, eV/Å |
| ---: | ---: | ---: | ---: | ---: |
| 115 | +0.800 | +0.126 | 0.416 | 0.102 |
| 120 | +0.987 | +0.142 | 0.422 | 0.097 |
| 140 | +1.563 | +0.217 | 0.311 | 0.111 |

The candidate was frozen at the epoch selected on validation. Its CPU float32 numeric representation passed the comparison against the trainer's in-memory model with zero observed difference across 350 total energies, 350 interaction energies and 14,700 force components. `weights_parity.json` records the hashes and maxima. The two fresh independently seeded w21 dynamics checks are pending release of these numeric weights.

Use the original v1 prepared data from Stage C, the output of `c_prepare_v2.py`, and the canonical near-TS label file from Git. Run from the repository root on CPU. The output directory must be new.

```sh
mkdir -p score-inputs
git show HEAD:data/stage_c_ts_gas.extxyz > score-inputs/stage_c_ts_gas.extxyz
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  python scripts/c_score_gas_v2.py \
    --original-prepared "$V1_PREPARED" --prepared "$V2_PREPARED" \
    --challenge score-inputs/stage_c_ts_gas.extxyz \
    --v2 models/stage-c-gas-v2/weights.json --out "$SCORE_OUTPUT"
```

## Original and independent benchmarks

The scorer verifies the published input SHA-256 for all 350 source-held-out frames and 12 independent near-TS frames. It reruns both numeric models on CPU and reuses the Stage C v1 report's source-isolation checks, RC bands and units. Each model directory contains the per-frame ORCA minus MACE energies, signed mean and sample standard deviation in eV and kcal/mol for each band. The four fixed gates in `gates.json` use v2 RMSE divided by the corresponding published v1 RMSE. Each ratio must be ≤1.20. Cartesian forces use eV/Å per component.

The standard `c_mace_eval.py` CLI writes `mace_model_sha256` into every prediction row and its JSON provenance. For a native model this field hashes the exact Git model bytes. For the numeric representation it hashes the descriptor bytes, which in turn bind the adjacent `state_dict.npz`. The scorer records the same descriptor convention. Each benchmark-model CSV contains one identity.

## Early-stretch families

The numerical comparison uses the accepted neutral singlet restricted Kohn–Sham (RKS) references. Interpret the physical energy surface in light of the ORCA electronic-state checks. A converged RKS gradient alone does not establish stability with respect to an unrestricted solution. The lineage ledger retains each exclusion and its reason.

Every sibling inherits its original B1 parent's partition. The primary held-out score uses the nominal targets from the published grid that fall in the proposed 2.35–3.00 Å interval: 2.50, 2.75 and 3.00 Å. The endpoint sign test compares 2.50 and 3.00 Å when the absolute reference change exceeds 0.05 eV. All targets use a 10⁻⁶ Å numerical matching tolerance. A missing primary target is flagged. Results from validation families are reported separately.

`stretch_curves.csv` contains each primary frame's Cartesian force errors and total and relative energy in eV for v1 and v2. Each method subtracts its own energy at that parent's shortest primary point. The pooled relative-energy RMSE counts the two non-anchor differences in a complete family. The separate `full_stretch_curves.csv` includes all its eligible points, including 2.30 Å, with its own shortest-point reference.

For successive outward points, let Δxᵢ be the actual displacement of atom i, and Δs the magnitude of the change in the vector joining the two mass-weighted fragment centers. For each segment endpoint, the generalized outward force is Σᵢ Fᵢ · Δxᵢ / Δs in eV/Å. The 14-atom displacement includes any fragment tilt. The fragments use one-based atom indices (1, 2, 3, 7, 8, 9) and (4, 5, 6, 10, 11, 12, 13, 14). `stretch_projected_forces.csv` retains both endpoint projections of every adjacent segment. Each complete three-point family contributes four projected forces. `full_stretch_projected_forces.csv` extends the same calculation to the full eligible curve.

The numerical gate requires lower pooled relative-energy and projected-force RMSE than v1, and the correct sign for every resolvable parent. Missing target coverage or an unresolved electronic state limits the conclusion. `gates.json` also reports the electronic energies of the Stage A chair TS, folded reactant and extended reactant. Both TS−folded-reactant and extended−folded-reactant differences use each method's own folded-reactant energy. The independent trajectory test is reported separately for each thermostat seed.
