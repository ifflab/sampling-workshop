# Stage C gas vacuum MACE, version 2

This candidate predicts total vacuum energies in eV and Cartesian forces in eV/Å for the 14-atom allyl vinyl ether solute. It adds restricted-singlet ORCA references along the stretched geometries that preceded gas-phase fragmentation with v1. The model passed its training, conversion and two short gas-phase chair-region stability checks. Water-field validation and long-run sampling remain open. [Approved fit and gates](https://github.com/ifflab/sampling-workshop/issues/67) · [v1 dynamics limitation](../stage-c-gas-v1/README.md#known-gas-dynamics-limitation)

## Use the numeric model

Place [weights.json](weights.json) and [state_dict.npz](state_dict.npz) together. The descriptor SHA-256 identifies the Hamiltonian for each Stage D run and Stage E input. Keep v1 and v2 in separate runs and ensembles.

| Artifact | SHA-256 |
|---|---|
| v2 descriptor | 91a7d5417a78946fc3f10494a58a7ed1c18f2d08741b6cc12d19a03e960c0aa8 |
| Numeric archive | 7e4bc4b9450b4f65dc45d56e42663119cd744021b79160fd3e3d41ef1465fa14 |
| Source model saved by MACE | 2e6c3ebce5511f5e3eb01264d97c8c4734142c013c36d9056dcdb0cf13ee2f88 |

With the release's `scripts` on `PYTHONPATH` and the recorded environment installed, attach the calculator to an ASE configuration. The loader uses the installed MACE architecture and the numerical tensors.

```python
from c_mace_weights import load_calculator

atoms.calc = load_calculator("models/stage-c-gas-v2/weights.json", device="cpu", dtype="float32")
energy_eV = atoms.get_potential_energy()
forces_eV_per_A = atoms.get_forces()
```

## Parent assignments and fit

Each original B1 trajectory kept its published v1 assignment. Each augmented geometry inherited the assignment of its original B1 parent trajectory, including the three #61 frames whose previously unlabelled parent is `b1-gas-w21-00502`. The distinct-frame ledger records both parent IDs, the new series, the geometry digest, the measured and target distances, stability evidence and per-pass presentations. The separate 12 independently sampled near-TS configurations remained reserved. [Split and provenance ledger](split_manifest.csv) · [Merged reference summary](../../data/gas_stretch_al1_summary.json)

| Partition | Original trajectories | Original frames | Added unique frames | Total unique | Presentations per pass |
|---|---:|---:|---:|---:|---:|
| Train | 32 | 1,585 | 51 | 1,636 | 1,738 |
| Validation | 7 | 350 | 6 | 356 | 356 |
| Test | 7 | 350 | 12 | 362 | 362 |

All 69 added labels passed the frozen intake rules, including the 3.50 Å upper limit on the shorter reactive distance. Sixty-six are rigid scans from 11 parent geometries. Three are trajectory snapshots at 115, 120 and 140 fs. The intake reconstructed each rigid geometry from its named parent and matched the three replay geometries to #61. The validation scan inherits w26. The two held-out test scans inherit w20 and w23.

The target is the converged, neutral, restricted-singlet r2SCAN-3c surface of ORCA 6.1.0. All nine measured w21 restricted solutions were unstable towards an unrestricted solution. This stability test was unmeasured for the other 60 geometries, including the validation and test parents. The scans provide reference labels for the prescribed Hamiltonian and do not establish a physical homolytic dissociation curve. [ORCA reference evidence](../../data/gas_stretch_al1_summary.json)

One fresh float32 fit used the v1 architecture (two interactions, 32 scalar and 32 vector channels, correlation order 2, 5 Å cutoff), seed 2026, batches of 16 and energy/force weights 100/100. Each augmented train frame had three presentations per pass. MACE selected epoch 32 of 32 (index 31), the lowest combined loss on the 356-frame validation partition. The single process finished in 433.171 s (0.120 h), including CPU conversion parity. Counting that entire duration gives 1,241.521 s (0.345 h) of cumulative Stage C local GPU allocation, within the two-hour budget. [All 32 validation epochs](validation_curve.csv) · [Machine-readable settings, counts, digests and timings](provenance.json)

| Selected-epoch validation statistic | Value |
|---|---:|
| Combined loss | 0.02637475 |
| Total energy MAE / RMSE (eV per configuration) | 0.03457 / 0.04578 |
| Cartesian force-component MAE / RMSE (eV/Å) | 0.04697 / 0.06332 |

The export captured MACE's selected model in memory. On all 350 original validation frames, the CPU float32 in-memory and reconstructed models agreed exactly on the total and interaction energies and all 14,700 force components. Bounds were 0.0005 eV for total energy, 0.00001 eV for interaction energy and 0.00001 eV/Å per force component. This test checks numerical conversion. The independent extrapolation and dynamics gates are separate. [Parity report](weights_parity.json) · [Per-frame check](weights_parity_frames.csv)

## Frozen-candidate results

On the 350 original test frames, v2 energy and force-component RMSE were 0.04912 eV and 0.06581 eV/Å (0.700× and 1.037× v1). On the 12 independent near-TS configurations they were 0.02620 eV and 0.08108 eV/Å (0.379× and 1.056× v1). All four passed the 1.20× bounds.

For the two held-out RKS early-stretch families, pooled relative-energy RMSE fell from 0.8997 to 0.02145 eV and projected-force RMSE from 2.1933 to 0.06099 eV/Å. Both families had the correct sign for the resolvable energy rise. On fixed Stage A geometries, v2 gave 22.734 kcal/mol for chair TS minus folded reactant, against 24.002 from r2SCAN-3c and 24.299 from v1. It still reversed the extended/folded reactant ordering (+4.155 kcal/mol for v2 versus −0.686 for ORCA). These stationary-point differences are electronic energies. The extended reactant at RC −3.65 Å lies outside the −2.686 to +2.094 Å range of the 1,636 unique training geometries. [Held-out metrics and scoring details](../../validation/stage_c_gas_v2/scoring.md)

## Reproduce the fit

Use Linux with the recorded versions of mace-torch (0.3.17), e3nn (0.4.4), torch (2.14.1), NumPy (2.5.5) and ASE (3.30.0). Start from a clone whose fetched `origin/main` includes the label commit. The fit used one RTX 4070 Laptop GPU, two CPU threads, and the environment's CUDA assembler on `PATH`. The following commands use fresh output directories and the exact code and dataset revisions.

```sh
git worktree add --detach ../workshop-v2-fit b51019bb7efb10adf217f1a4672bd62cb7205751
cd ../workshop-v2-fit
data_commit=3b45386ec3ee2907fd0087108573d19db63af81d
export PATH="$CONDA_PREFIX/bin:$PATH"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
python -B scripts/c_prepare_v2.py --data-commit "$data_commit" --out prepared
CUDA_VISIBLE_DEVICES=0 timeout --signal=KILL 599.5s python -B scripts/c_train.py \
  --prepared prepared --run-dir fit-v2 --data-commit "$data_commit" \
  --device cuda --dtype float32 --seed 2026 --batch-size 16 --epochs 32 \
  --energy-weight 100 --minutes 10 --export-weights v2-numeric \
  --parity-validation prepared/original_valid.extxyz
```

The preparation command checks the exact frozen original manifest, reference energies and units, every parent assignment, and distinct IDs and geometries across the inputs and the reserved TS set. The timeout applies once to fit and export together. Compare the split hashes, recorded validation curve and numerical parity before comparing artifacts from another software or hardware environment.

## Predeclared dynamics checks

The two fresh w21 starts are 96.6 ps apart on the same B1 trajectory. Both start from previously unlabelled, compact geometries. The table gives the two reactive distances in the order O3–C4 and C1–C6. [Public seed declaration](https://github.com/ifflab/sampling-workshop/issues/67)

| B1 frame | Time (ps) | Distances (Å) | Stage D base seed | Effective Amber `ig` |
|---|---:|---|---:|---:|
| b1-gas-w21-00006 | 56.7 | 1.76352, 2.17657 | 70,990 | 71,011 |
| b1-gas-w21-00972 | 153.3 | 1.80253, 2.16226 | 71,008 | 71,029 |

Both model-specific runs used the ordinary difference umbrella at −0.4 Å with the sum wall disabled and a 300 K thermostat. Each completed 1 ps. All 201 saved geometries per start retained a connected 5 Å graph and at least one reactive distance ≤3.0 Å. The maximum shorter distances were 2.258 and 2.175 Å. H9 stayed nearest C2 throughout both runs. The mean temperatures were 367.74 and 300.62 K. [Native run checks, traces and replay](../../validation/stage_d_gas_v2_w21/README.md) The original trajectory, coordinate-only Amber restart hashes and effective thermostat seeds are in [provenance.json](provenance.json). These are fresh dynamical trials sharing one B1 parent trajectory.
