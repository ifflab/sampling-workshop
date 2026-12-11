# #148 Water ML/MM Replica `r2` with Custom `r2SCAN-3c` EMLE (`d1_water_omm_v3c_r2`)

OpenMM/Sire + MACE (`models/stage-c-gas-v3/weights.json`) + custom `r2SCAN-3c` EMLE (`models/emle-custom-r2scan3c/emle_r2scan3c.mat`, SHA-256 `1670fa75b1926b2631b2680fc014e20ff4014b747194aae4fce6508bfdcfc58d`) in `--alpha-mode reference` (`seed 2028`, `--sum-wall-margin 5.6 --sum-wall-k 50 --sum-wall-width 1.0`, `float32` MD, `emle_alpha_mode: reference` verified in `run_manifest.json`).

## Datasets Included

Extracted with `scripts/d_extract.py` (`--phase water --grid extended --ensemble production --selection random --equil-ps 0.0 --seed 2028`), matching `kzinovjev`'s `r0`/`r1` settings:

| Subset | Directory | Windows | Parts | `n_per_window` | Extracted frames | Gates |
|---|---|---|---|---:|---:|---|
| Part 1 (5 ps) | `p1/` | `w00–w68` (69) | `part01` | 100 | 6,386 | `integrity_gate_passed: true`, `topology_gate_passed: true`, `dissociated_windows: []` |
| Long (20 ps) | `long/` | `w17–w25, w54–w62` (18) | `part01–04` | 300 | 5,109 | `integrity_gate_passed: true`, `topology_gate_passed: true`, `dissociated_windows: []` |

- **Direct ML(custom)/MM 5 ps water barrier (`pmf.py --bootstrap 0` on `p1/water_ml_decorr.npz`):** `25.82 kcal/mol` (TS at `rc = -0.57 Å`, `ΔF = -16.19 kcal/mol`).
- **Point-charge archives:** `frames_pc.npz` is split by frame order using `data/d_water_omm_v3_144_labels/split_pc.py` into 4 parts (`56–59 MB`) for `p1/` and 3 parts (`60–63 MB`) for `long/`. Rejoin in order with `data/d_water_omm_v3/join_pc.py out.npz part1 ... partN`; bit-exact round-trip verified for both subsets.

## Protocol Deviation & Crash/Retry Log (Option (c), agreed on #148)

All 69 windows used the exact same sampling Hamiltonian (`stage-c-gas-v3` + `emle_r2scan3c.mat`, `--alpha-mode reference`, `seed 2028`) and NVT production settings. During the initial `--min-steps 200` run, pre-production L-BFGS minimization pushed a few windows off the intact starting geometry (`data/b1/water_seeds`):

- **`w22` (`RC0 = -0.30 Å`):** `--min-steps 200` slid `min.rst7` from `d_sum = 4.209 Å` to `5.724 Å` (pinned against the `5.6 Å` sum wall in the dissociated two-fragment channel), causing `_LinAlgError: torch.linalg.solve: singular` inside `EMLE._get_q` (part 1: 4 crashes on CUDA; part 2: 4 crashes on CUDA/CPU/float64 at steps ~5750–6700). Rerunning fresh from `w22.rst7` with `--min-steps 20` (`seed 2028`, CUDA) kept `w22` on the concerted TS (`min.rst7: d_sum = 4.209 Å`) and completed parts 1–4 (20 ps) with 0 errors.
- **`w11` (`RC0 = -1.40 Å`):** Initial `--min-steps 200` run hit `_LinAlgError` 3× and dissociated during part 1 (`mean d_sum = 6.54 Å`). Rerun fresh with `--min-steps 20` (`seed 2028`) stayed intact (`mean d_sum = 4.55 Å`) with 0 errors.
- **`w04, w29, w38, w50`:** Initial `--min-steps 200` runs failed `d_extract.py`'s topology gate at `part=1 step=0` (`w04`: H10:C4→O3; `w29`: C1–C2 stretch; `w38`: H11–C4 stretch, plus 1 prior `_LinAlgError`; `w50`: H10:C4→O3). Rerunning fresh from `data/b1/water_seeds` with `seed 2028` and `--min-steps 20` (`w04, w29, w38`) or `--min-steps 0` (`w50`, where 20 min steps still detached H10) passed all integrity and topology gates cleanly.

## Per-Window `⟨d_sum⟩ / max(d_sum)` Comparison vs MN5 `r0`/`r1` (Part 1, Å)

`d_sum = d(O3-C4) + d(C1-C6)`. Across all `w < 46`, only reactant-end `w00` (`5.61 Å`) and `w01` (`5.73 Å`) exceed `5.6 Å`.

| Window | `r0` (MN5) | `r1` (MN5) | `r2` (this PR) | `r2` `<RC>` (Å) |
|---|---:|---:|---:|---:|
| `w11` (`--min-steps 20`) | 4.54 / 4.73 | 4.54 / 4.79 | **4.55 / 4.85** | `-1.561` |
| `w19` | 4.31 / 4.94 | 4.29 / 4.91 | **4.33 / 5.12** | `-0.695` |
| `w20` | 4.56 / 5.13 | 4.66 / 5.24 | **4.71 / 5.38** | `-0.458` |
| `w21` | 4.66 / 5.09 | 4.65 / 5.27 | **4.60 / 5.19** | `-0.332` |
| `w22` (`--min-steps 20`) | 4.73 / 5.28 | 4.63 / 5.12 | **4.70 / 5.23** | `-0.178` |
| `w23` | 4.37 / 5.14 | 4.46 / 5.03 | **4.49 / 5.32** | `-0.008` |
| `w24` | 4.30 / 4.87 | 4.26 / 4.87 | **4.29 / 5.05** | `+0.175` |
