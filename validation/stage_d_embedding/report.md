# Stage D Water Embedding-Field Validation Report (Proposal #48)

Quantitative comparison of the two 12.0 Å electrostatic-embedding point-charge conventions on the merged 18 Å OPC3 solvated Claisen box (`system/water.{prmtop,rst7}`):

- **`"sander_atomwise_12A"`** — exact AmberTools 24 `sander` `EXTERN` (`qmcut=12.0, qm_ewald=0`) point-charge list (`ptchrg.xyz`), which selects MM atoms individually (`min_{j in QM} ||r_mm - r_qm_j|| <= 12.0 Å`) in a QM bounding-box-midpoint centered frame, splitting boundary water molecules and producing a fluctuating nonzero net MM charge (`net_q != 0`).
- **`"whole_water_12A"`** — Stage B1 intact-molecule Wigner-Seitz shell (`scripts/b1/select_frames.py`), which retains all 3 sites of every OPC3 water molecule with any atom within `12.0 Å` of any solute atom (`net_q == 0.0 e`).

All energies and QM forces are evaluated on 3 solvated 18 Å OPC3 configurations spanning the Claisen reaction coordinate (`reactant`, `ts`, `product`) using both **ORCA 6.1.0 RELEASE** (`r2SCAN-3c TightSCF EnGrad` via `scripts/b2_make_inputs.py` and `scripts/b2_parse.py`) and **default EMLE** (`emle.models.EMLE`, `float64`, via `scripts/c_emle.py` plus autograd QM forces).

---

## Executive Verdict

1. **100% Exact Deterministic Reconstruction (`"whole_water_12A"` -> `"sander_atomwise_12A"`)**: Across all 3 geometries (`reactant`, `ts`, `product`), applying QM bounding-box-midpoint centering (`origin = 0.5 * (qm.min(0) + qm.max(0))`) followed by `min_{j in QM} ||r_mm - r_qm_j||^2 <= 12.0^2` to Stage B1's `"whole_water_12A"` sidecar reproduces `sander`'s exact `inpfile.xyz` and `ptchrg.xyz` with **0 missing atoms**, **exact site count and ordering**, `max |Δpos| <= 1.42 × 10⁻¹⁴ Å`, `max |Δq| = 0.0 e`, and **3/3 identical `make_stage_e_input.snapshot_digest` hashes**.
2. **Large Single-Snapshot Embedding Sensitivity**: Splitting 61–75 boundary waters at `12.0 Å` creates large fluctuating boundary net charges (`+1.343 e`, `+9.847 e`, `-0.895 e`), shifting single-frame interaction energies `E_int` by **`-1.332`, `-6.056`, and `+2.067 kcal/mol`** in ORCA (`-0.923`, `-3.885`, and `+2.992 kcal/mol` in EMLE) and QM embedding forces by up to **`0.308 eV/Å`** per component (`0.420 eV/Å` per atom norm) on `ts`.
3. **Single-Snapshot Barrier & Reaction-Energy Shift (`N = 1` per state)**: On this single-snapshot family (`3` configurations total from the same 18 Å OPC3 box — a first single-snapshot estimate along the RC, **not** a thermal ensemble average or statistical error bar), the convention difference shifts the relative embedding barrier by **`ΔΔE_int‡(sander_atomwise_12A - whole_water_12A) = -4.724 kcal/mol`** in ORCA (`-2.962 kcal/mol` in EMLE) and the reaction energy by **`+3.399 kcal/mol`** in ORCA (`+3.915 kcal/mol` in EMLE).
4. **Mandatory Stage E Matching & `snapshot_sha256` Scope**: Mixing `"whole_water_12A"` in Stage B2 with `"sander_atomwise_12A"` in Stage D breaks Stage E embedding cancellation by **`+4.724 kcal/mol`** on `TS - R` (`-3.399 kcal/mol` on `P - R`) on these snapshots. `snapshot_sha256` MUST hash the exact ordered point-charge set passed to `sander`/ORCA/EMLE (`"sander_atomwise_12A"` in Stage D), and every stage manifest should record the machine-comparable `embedding_field_convention` string (`"sander_atomwise_12A"` or `"whole_water_12A"`).

---

## 1. Solvated 18 Å OPC3 Geometries (`reactant`, `ts`, `product`)

All 3 configurations share the merged Stage A topology (`system/water.prmtop`, 6,143 atoms = 14 solute `AVE` + 2,043 OPC3 waters, truncated octahedron `a = b = c = 43.148382 Å`, `α = β = γ = 109.471219°`):

- `reactant`: taken directly from equilibrated `system/water.rst7`.
- `ts`: restrained `sander` DFTB2/mio-1-1 NVT equilibration from `system/water.rst7` via `-1.25 Å` (200 min + 0.3 ps NVT) to `RC0 = -0.40 Å` (200 min + 1.0 ps NVT, `T = 300 K`, `rk2 = rk3 = 50.0 kcal/(mol·Å²)`, `qmcut = 10.0 Å`, `qm_ewald = 1`, `ntc = 2, ntf = 2, ntb = 1, ntp = 0`).
- `product`: restrained `sander` DFTB2/mio-1-1 NVT equilibration from `ts` via `+0.55 Å` (200 min + 0.3 ps NVT) to `RC0 = +1.50 Å` (200 min + 1.0 ps NVT, same settings).

| State | `RC` (Å) | `d(O3–C4)` (Å) | `d(C1–C6)` (Å) | `d(C1–C2)` (Å) | `d(C2–O3)` (Å) | `d(C4–C5)` (Å) | `d(C5–C6)` (Å) | `C–H` range (Å) | Water `O–H` (Å) | Finite |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `reactant` | `-2.1459` | `1.4274` | `3.5733` | `1.3345` | `1.3782` | `1.4810` | `1.3376` | `[1.057, 1.140]` | `[0.9789, 0.9789]` | yes |
| `ts` | `-0.0914` | `2.1324` | `2.2238` | `1.4150` | `1.2115` | `1.3677` | `1.4230` | `[1.021, 1.143]` | `[0.9789, 0.9789]` | yes |
| `product` | `+1.3854` | `2.9282` | `1.5427` | `1.5559` | `1.2183` | `1.3557` | `1.4686` | `[1.029, 1.154]` | `[0.9789, 0.9789]` | yes |

> **Sampling scope note**: `reactant`, `ts`, and `product` belong to the same 18 Å boxed snapshot family (`N = 1` configuration per state; `3` configurations total). Relative energies `ΔE(TS - R)`, `ΔE(P - R)`, and `ΔΔE_int` reported below are first single-snapshot estimates along the reaction coordinate, **not** thermal ensemble averages or statistical error bars.

---

## 2. `sander` EXTERN Capture & Exact B1 Reconstruction Verification

For each `.rst7`, 1-step `sander` (`imin=0, nstlim=0, ifqnt=1, qm_theory='EXTERN', qmcut=12.0, qm_ewald=0, qmmask=':AVE', qmcharge=0, spin=1, qmmm_int=1, adjust_q=0, qmshake=0, ntb=1, ntp=0, cut=10.0`) was run with a temporary short-path `/tmp/emle_cap_XXXXXX/orca` shim (1 call per geometry) to capture exact `inpfile.xyz` and `ptchrg.xyz`.

### Deterministic Reconstruction Rule (`whole_water_12A` -> `sander_atomwise_12A`)

Given Stage B1's `whole_water_12A` sidecar (`solute_pos`, `mm_q`, `mm_pos` extracted by `scripts/b1/select_frames.py`'s `lattice` + `image_near_solute` with `dmol <= 12.0 Å`):

1. **Center at the QM bounding-box midpoint** (exact `sander` `qm2_extern` translation frame):
   `origin = 0.5 * (solute_pos.min(axis=0) + solute_pos.max(axis=0))`
   `qm_s = solute_pos - origin`, `mm_s = mm_pos - origin`
2. **Filter MM sites atom-by-atom** preserving original `prmtop` order:
   `keep = min_{j in QM} ||mm_s[i] - qm_s[j]||^2 <= 12.0^2`

| State | `whole_water_12A` Sites (`Waters`, `net_q`) | `sander_atomwise_12A` Sites (`Intact / 1-at / 2-at`) | `sander` `net_q` (e) | `N_rec` vs `N_sander` | Missing in B1 | QM Centering Err (Å) | `max |Δpos|` (Å) | `max |Δq|` (e) | Exact Order | `snapshot_digest` Match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| `reactant` | `1218` (`406`, `0.000 e`) | `1125` (`345 / 32 / 29`) | `+1.342755` | `1125 / 1125` | `0` | `9.77 × 10⁻¹⁵` | `1.42 × 10⁻¹⁴` | `0.0` | **yes** | **yes** |
| `ts` | `1206` (`402`, `0.000 e`) | `1081` (`327 / 50 / 25`) | `+9.846870` | `1081 / 1081` | `0` | `7.33 × 10⁻¹⁵` | `1.42 × 10⁻¹⁴` | `0.0` | **yes** | **yes** |
| `product` | `1209` (`403`, `0.000 e`) | `1102` (`333 / 37 / 33`) | `-0.895170` | `1102 / 1102` | `0` | `1.37 × 10⁻¹⁴` | `1.24 × 10⁻¹⁴` | `0.0` | **yes** | **yes** |

- Every touched water in `sander` (`406`, `402`, `403`) equals the exact intact water count in B1's `whole_water_12A` (`406`, `402`, `403`), confirming `whole_water_12A` is a **strict lossless superset** of `sander_atomwise_12A` (`0` missing atoms across all 3 geometries).
- Boundary distance margins: `max_included_d = 11.981–11.998 Å` vs `min_excluded_d = 12.007–12.009 Å`. In an arbitrary trajectory, a boundary atom within `~10⁻¹⁴ Å` of `12.0000000000000 Å` could theoretically flip due to floating-point rounding, which is negligible for B1/B2/C training while reinforcing lossless capture (`scripts/d_orca_capture.py`) for Stage D -> Stage E reweighting.

---

## 3. Paired ORCA 6.1.0 & Default EMLE Energies

- **ORCA build**: `Program Version 6.1.0  -  RELEASE   -`
- **Keywords**: `! r2SCAN-3c TightSCF EnGrad` (from `scripts/b2_make_inputs.py --keywords-from system/orca/reactant.inp --nprocs 1`)
- **Parser status**: `scripts/b2_parse.py` -> `water: 6 frames written, 0 failed` (9 unique ORCA single points: 3 `vac` + 6 `emb`; `vac.inp` verified byte-identical per geometry).
- **EMLE runtime**: `emle-engine 1.0.0+660.g2d51459`, `torch 2.6.0`, `float64`, CPU (`scripts/c_emle.py`).

### Per-Frame Energies (ORCA `r2SCAN-3c` vs Default EMLE)

| State | `embedding_field_convention` | `N_sites` | `net_q` (e) | ORCA `E_vac` (Eh) | ORCA `E_emb` (Eh) | ORCA `E_int` (Eh / eV / kcal/mol) | EMLE `E_static` (kcal/mol) | EMLE `E_ind` (kcal/mol) | EMLE `E_int` (Eh / eV / kcal/mol) | `EMLE - ORCA` (eV / kcal/mol) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `reactant` | `"sander_atomwise_12A"` | `1125` | `+1.343` | `-270.42494308` | `-270.44102444` | `-0.016081` / `-0.4376` / `-10.091` | `-5.776` | `-2.231` | `-0.012759` / `-0.3472` / `-8.007` | `+0.0904` / `+2.085` |
| `reactant` | `"whole_water_12A"` | `1218` | `0.000` | `-270.42494308` | `-270.43890123` | `-0.013958` / `-0.3798` / `-8.759` | `-5.410` | `-1.673` | `-0.011288` / `-0.3072` / `-7.083` | `+0.0727` / `+1.675` |
| `ts` | `"sander_atomwise_12A"` | `1081` | `+9.847` | `-270.37799474` | `-270.39935064` | `-0.021356` / `-0.5811` / `-13.401` | `-5.278` | `-3.912` | `-0.014645` / `-0.3985` / `-9.190` | `+0.1826` / `+4.211` |
| `ts` | `"whole_water_12A"` | `1206` | `0.000` | `-270.37799474` | `-270.38969965` | `-0.011705` / `-0.3185` / `-7.345` | `-4.343` | `-0.962` | `-0.008454` / `-0.2300` / `-5.305` | `+0.0885` / `+2.040` |
| `product` | `"sander_atomwise_12A"` | `1102` | `-0.895` | `-270.43588070` | `-270.44284921` | `-0.006969` / `-0.1896` / `-4.373` | `-3.315` | `-1.196` | `-0.007190` / `-0.1956` / `-4.512` | `-0.0060` / `-0.139` |
| `product` | `"whole_water_12A"` | `1209` | `0.000` | `-270.43588070` | `-270.44614271` | `-0.010262` / `-0.2792` / `-6.440` | `-6.487` | `-1.016` | `-0.011957` / `-0.3254` / `-7.503` | `-0.0461` / `-1.064` |

### Per-Geometry Convention Shift (`sander_atomwise_12A` minus `whole_water_12A`)

| State | `net_q` (e) | ORCA `ΔE_int` (Eh) | ORCA `ΔE_int` (eV) | ORCA `ΔE_int` (kcal/mol) | EMLE `ΔE_int` (eV / kcal/mol) | EMLE `ΔE_static` (kcal/mol) | EMLE `ΔE_ind` (kcal/mol) | Residual `EMLE - ORCA` of Shift (kcal/mol) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `reactant` | `+1.343` | `-0.002123` | `-0.0578` | **`-1.332`** | `-0.0400` / **`-0.923`** | `-0.366` | `-0.557` | `+0.409` |
| `ts` | `+9.847` | `-0.009651` | `-0.2626` | **`-6.056`** | `-0.1685` / **`-3.885`** | `-0.935` | `-2.951` | `+2.171` |
| `product` | `-0.895` | `+0.003294` | `+0.0896` | **`+2.067`** | `+0.1297` / **`+2.992`** | `+3.172` | `-0.180` | `+0.925` |

**Physical mechanism**: On `ts`, the 75 split boundary waters leave an unscreened `+9.85 e` monopole/dipole layer at `12 Å`, generating a large spurious electric field at the solute. In EMLE, `E_induced` quadruples (`-0.962` -> `-3.912 kcal/mol`, a `-2.951 kcal/mol` jump), while in ORCA `r2SCAN-3c` the total embedding energy shifts by `-6.056 kcal/mol`. Because default EMLE underestimates the polarization response to this spurious boundary field, `EMLE - ORCA` error on `ts` doubles from `+2.040 kcal/mol` (`whole_water_12A`) to `+4.211 kcal/mol` (`sander_atomwise_12A`). Across the 3 frames, 3-frame `|EMLE - ORCA|` MAE is **`1.593 kcal/mol`** (`0.0691 eV`) under `"whole_water_12A"` vs **`2.145 kcal/mol`** (`0.0930 eV`) under `"sander_atomwise_12A"`.

---

## 4. QM Embedding Force Comparison (`F_int = F_emb - F_vac`, eV/Å)

EMLE QM embedding forces `F_int = -∂E_int/∂R_QM` were computed via PyTorch `float64` autograd and verified against central finite differences on `reactant_atomwise_12A` (atom `0`, `x`, `h = 10⁻⁴ Å`): `F_autograd = +0.0734123414 eV/Å` vs `F_FD = +0.0734123400 eV/Å` (`|Δ| = 1.42 × 10⁻⁹ eV/Å`).

### Convention Difference on `F_int`: `sander_atomwise_12A` vs `whole_water_12A`

| State | Method | Component MAE (eV/Å) | Component RMSE (eV/Å) | Component Max `|ΔF|` (eV/Å) | Atom-Norm MAE (eV/Å) | Atom-Norm RMSE (eV/Å) | Atom-Norm Max `||ΔF||` (eV/Å) |
|---|---|---:|---:|---:|---:|---:|---:|
| `reactant` | ORCA | `0.0184` | `0.0319` | `0.1159` | `0.0369` | `0.0553` | `0.1416` |
| `reactant` | EMLE | `0.0177` | `0.0242` | `0.0595` | `0.0349` | `0.0420` | `0.0752` |
| `ts` | ORCA | `0.0573` | `0.0941` | **`0.3076`** | `0.1177` | `0.1630` | **`0.4201`** |
| `ts` | EMLE | `0.0500` | `0.0671` | `0.2223` | `0.1035` | `0.1161` | `0.2358` |
| `product` | ORCA | `0.0322` | `0.0594` | `0.2759` | `0.0722` | `0.1028` | `0.2824` |
| `product` | EMLE | `0.0271` | `0.0364` | `0.0902` | `0.0521` | `0.0631` | `0.1203` |

### Default EMLE vs ORCA `F_int` Accuracy by Convention

| State | `embedding_field_convention` | Component MAE (eV/Å) | Component RMSE (eV/Å) | Component Max `|ΔF|` (eV/Å) | Atom-Norm Max `||ΔF||` (eV/Å) |
|---|---|---:|---:|---:|---:|
| `reactant` | `"sander_atomwise_12A"` | `0.0549` | `0.0728` | `0.2128` | `0.2497` |
| `reactant` | `"whole_water_12A"` | `0.0616` | `0.0939` | `0.3053` | `0.3749` |
| `ts` | `"sander_atomwise_12A"` | `0.0803` | `0.1098` | `0.3318` | `0.4283` |
| `ts` | `"whole_water_12A"` | `0.0444` | `0.0727` | `0.2697` | `0.3809` |
| `product` | `"sander_atomwise_12A"` | `0.0369` | `0.0619` | `0.2899` | `0.2968` |
| `product` | `"whole_water_12A"` | `0.0479` | `0.0811` | `0.2503` | `0.3782` |
| **3-frame aggregate** | **`"sander_atomwise_12A"`** | **`0.0573`** | **`0.0841`** | **`0.3318`** | — |
| **3-frame aggregate** | **`"whole_water_12A"`** | **`0.0513`** | **`0.0830`** | **`0.3053`** | — |

---

## 5. Relative Energetics Along RC (`TS - R`, `P - R`) & Stage E Reweighting Mismatch

All values below are for the single-snapshot family (`N = 1` configuration per state; `3` configurations total from the 18 Å OPC3 box — a first single-snapshot estimate along the RC, not a thermal ensemble average or error bar).

### Relative Energies (`TS - R` and `P - R`)

| Quantity | Convention | Eh | eV | kcal/mol |
|---|---|---:|---:|---:|
| `ΔE_vac(TS - R)` (ORCA) | vacuum | `+0.046948` | `+1.2775` | `+29.461` |
| `ΔE_vac(P - R)` (ORCA) | vacuum | `-0.010938` | `-0.2976` | `-6.863` |
| `ΔE_int(TS - R)` (ORCA) | `"sander_atomwise_12A"` | `-0.005275` | `-0.1435` | `-3.310` |
| `ΔE_int(TS - R)` (ORCA) | `"whole_water_12A"` | `+0.002253` | `+0.0613` | `+1.414` |
| `ΔE_tot(TS - R)` (ORCA) | `"sander_atomwise_12A"` | `+0.041674` | `+1.1340` | `+26.151` |
| `ΔE_tot(TS - R)` (ORCA) | `"whole_water_12A"` | `+0.049202` | `+1.3388` | `+30.874` |
| **`ΔΔE_int‡(sander_atomwise_12A - whole_water_12A)` (ORCA)** | **difference** | **`-0.007528`** | **`-0.2048`** | **`-4.724`** |
| `ΔE_int(TS - R)` (EMLE) | `"sander_atomwise_12A"` | `-0.001886` | `-0.0513` | `-1.183` |
| `ΔE_int(TS - R)` (EMLE) | `"whole_water_12A"` | `+0.002834` | `+0.0771` | `+1.779` |
| **`ΔΔE_int‡(sander_atomwise_12A - whole_water_12A)` (EMLE)** | **difference** | **`-0.004720`** | **`-0.1284`** | **`-2.962`** |
| `ΔE_int(P - R)` (ORCA) | `"sander_atomwise_12A"` | `+0.009113` | `+0.2480` | `+5.718` |
| `ΔE_int(P - R)` (ORCA) | `"whole_water_12A"` | `+0.003696` | `+0.1006` | `+2.319` |
| `ΔE_tot(P - R)` (ORCA) | `"sander_atomwise_12A"` | `-0.001825` | `-0.0497` | `-1.145` |
| `ΔE_tot(P - R)` (ORCA) | `"whole_water_12A"` | `-0.007241` | `-0.1971` | `-4.544` |
| **`ΔΔE_int(P - R; sander_atomwise_12A - whole_water_12A)` (ORCA)** | **difference** | **`+0.005417`** | **`+0.1474`** | **`+3.399`** |
| `ΔE_int(P - R)` (EMLE) | `"sander_atomwise_12A"` | `+0.005570` | `+0.1516` | `+3.495` |
| `ΔE_int(P - R)` (EMLE) | `"whole_water_12A"` | `-0.000669` | `-0.0182` | `-0.420` |
| **`ΔΔE_int(P - R; sander_atomwise_12A - whole_water_12A)` (EMLE)** | **difference** | **`+0.006238`** | **`+0.1698`** | **`+3.915`** |

### Stage E Reweighting Mismatch Penalty (ORCA `whole_water_12A` vs EMLE `sander_atomwise_12A`)

In Stage E (`scripts/make_stage_e_input.py`), the embedding reweighting bracket is `d_int = E_int(ORCA) - E_int(EMLE)`. Comparing exact convention matching against mixing ORCA `"whole_water_12A"` with Stage D's EMLE `"sander_atomwise_12A"`:

| Term | Matched (`ORCA atomwise - EMLE atomwise`) (kcal/mol) | Mismatched (`ORCA whole - EMLE atomwise`) (kcal/mol) | Mismatch Bias (kcal/mol) |
|---|---:|---:|---:|
| `reactant` `d_int` | `-2.085` | `-0.752` | `+1.332` |
| `ts` `d_int` | `-4.211` | `+1.845` | **`+6.056`** |
| `product` `d_int` | `+0.139` | `-1.928` | `-2.067` |
| **Barrier correction `d_int(TS) - d_int(R)`** | **`-2.126`** | **`+2.597`** | **`+4.724`** |
| **Reaction correction `d_int(P) - d_int(R)`** | **`+2.223`** | **`-1.176`** | **`-3.399`** |

---

## 6. Recommendation & Provenance Contract (`embedding_field_convention`)

### Explicit Machine-Comparable Provenance Field

Every water dataset, manifest, and evaluation JSON across Stages B1, B2, C, D, and E should record an explicit machine-comparable string key:

- **`"embedding_field_convention": "whole_water_12A"`** — intact 3-site OPC3 molecules within `12.0 Å` (`net_q == 0.0 e`), as stored by Stage B1 (`scripts/b1/select_frames.py`).
- **`"embedding_field_convention": "sander_atomwise_12A"`** — exact AmberTools 24 `sander` EXTERN (`qmcut=12.0, qm_ewald=0`) atom-wise point-charge field (`ptchrg.xyz`), as executed by Stage D (`sander` + `emle-server`).

### Per-Stage Recommendation

1. **Stage B1 (`scripts/b1/select_frames.py`)**: Keep storing **`"whole_water_12A"`** in `water_pc.npz` (and record `"embedding_field_convention": "whole_water_12A"` in `water_select.json`). Because `"whole_water_12A"` is proven here to be a strict lossless superset of `"sander_atomwise_12A"` (`0` missing atoms, `3/3` exact `snapshot_digest` match), no B1 trajectories need to be re-run or re-extracted.
2. **Stage D (`scripts/d_prepare.py`, `d_orca_capture.py`, `d_extract.py`)**: AmberTools 24 `sander` (`qm_theory='EXTERN', qmcut=12.0, qm_ewald=0`) natively runs **`"sander_atomwise_12A"`**. Retain mandatory lossless capture via `d_orca_capture.py` and stamp `"embedding_field_convention": "sander_atomwise_12A"` in `extraction_manifest.json`.
3. **Stage B2 & Stage C**:
   - For **Stage D production reweighting (D -> B2 -> C -> E)**: Stage B2 and Stage C MUST evaluate ORCA and EMLE on the exact captured **`"sander_atomwise_12A"`** point-charge set from Stage D so the embedding Hamiltonian matches identically.
   - For **Stage B1 -> B2 -> C EMLE gate & fine-tuning**: Because default EMLE shows larger errors under `"sander_atomwise_12A"` (`2.14` vs `1.59 kcal/mol` MAE on these 3 frames; `+4.21` vs `+2.04 kcal/mol` on `ts`) due to unscreened boundary electric fields, Stage C should evaluate (and, if retraining is triggered, train/validate) on `"sander_atomwise_12A"` reconstructed deterministically from B1's `"whole_water_12A"` sidecar (or report both conventions explicitly tagged with `embedding_field_convention`).
4. **Stage E (`scripts/make_stage_e_input.py`) & `snapshot_sha256` Scope**:
   - `snapshot_sha256` (computed by `make_stage_e_input.snapshot_digest(numbers, pos, q, site_pos)`) **explicitly covers the exact ordered solute atoms/coordinates and the exact ordered MM point-charge set as passed to `sander`/ORCA/EMLE** — i.e., `"sander_atomwise_12A"` in Stage D.
   - Hashing the as-used point-charge set guarantees that Stage E catches any convention mismatch between Stage B2 and Stage D immediately via **both** `n_pc` (`1125` vs `1218`, `1081` vs `1206`, `1102` vs `1209`) and `snapshot_sha256` (`8841a0ff...` vs `5cfc4b1e...`, etc.), making silent cross-convention reweighting impossible.
5. **Physical Caveat for Production PMFs**: While exact `"sander_atomwise_12A"` matching guarantees unbiased Stage E reweighting from `H_ML/MM(sander_atomwise_12A)` to `H_DFT/MM(sander_atomwise_12A)`, the large single-frame split-water boundary shifts (`-6.06 kcal/mol` at `net_q = +9.85 e`) show that `sander`'s atom-wise 12 Å cutoff adds substantial electrostatic noise per snapshot. Once multi-frame B1/D water ensembles are available, checking the thermally averaged difference `<E_int(sander_atomwise_12A) - E_int(whole_water_12A)>` across `N >> 1` decorrelated snapshots per window (and verifying whether `sander_atomwise_12A` introduces any mean free-energy bias relative to neutral `whole_water_12A`) is strongly recommended.

---

## 7. Portable Benchmark Inputs & Reproduction

All 9 portable ORCA inputs (`nprocs=1`, local relative `%pointcharges` filenames) and 6 point-charge files are stored in `validation/stage_d_embedding/inputs/`:

- `reactant_vac.inp`, `reactant_emb_atomwise_12A.{inp,pc}`, `reactant_emb_whole_water_12A.{inp,pc}`
- `ts_vac.inp`, `ts_emb_atomwise_12A.{inp,pc}`, `ts_emb_whole_water_12A.{inp,pc}`
- `product_vac.inp`, `product_emb_atomwise_12A.{inp,pc}`, `product_emb_whole_water_12A.{inp,pc}`

### Reproduction Command

```bash
python3 validation/stage_d_embedding/run_embedding_check.py \
  --workdir /tmp/stage_d_embedding_work \
  --output-dir validation/stage_d_embedding \
  --sander "$(which sander)" \
  --orca "$(which orca)" \
  --emle-python /path/to/emle/bin/python \
  --workers 9
```
