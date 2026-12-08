# Stage X1 Validation Report (Proposal #26)

End-to-end verification of the merged Stage B2 labelling pipeline (`scripts/b2_make_inputs.py`, `scripts/b2_parse.py`), ORCA 6.1.0 `r2SCAN-3c` point-charge electrostatic embedding semantics, gradient/force sign and unit conventions, and Stage C EMLE compatibility (`scripts/c_emle.py`) on merged Stage A structures (`system/`).

## Verdict

**All Stage X1 checks PASS.**

- **ORCA build header**: `Program Version 6.1.0  -  RELEASE   -`
- **Echoed B2 input line**: `|  1> ! r2SCAN-3c TightSCF EnGrad` (derived automatically via `--keywords-from system/orca/reactant.inp`)
- **B2 parser status**: `gas: 3 frames written, 0 failed`; `water: 3 frames written, 0 failed` (0 failures across all 6 frames / 9 B2 ORCA single points)
- **Stage A gas consistency**: all 3 stationary points match `system/energies.json` to `< 3 × 10⁻⁹ Eh` (`< 2 × 10⁻⁶ kcal/mol`)
- **Embedding PC-PC exclusion**: conclusively verified by both the matched `! DoEQ` control (matches analytic `E_pcpc = -159.271875 Eh` to `7.83 × 10⁻⁷ Eh` with CODATA 2018 Bohr radius and `-3.47 × 10⁻¹² Eh` with ORCA's CODATA 1998 Bohr radius) and λ-scaling (`e_int(q=0) = +1.02 × 10⁻¹² Eh`, `e_int(0.5q)/e_int(1.0q) = 0.4427`)
- **Force sign & units**: central finite difference on non-equilibrium `x1_water_q100` atom 0 (`C1`, `x`) matches `b2_parse.py` `forces_vac[0, 0] = +0.904718 eV/A` to `0.134%` at `h = 0.005 A` (`0.0076%` at `h = 0.001 A`)
- **EMLE interface (`scripts/c_emle.py`)**: `n_mm_sites = 1242`, reproduces `-0.347320 eV` (`-8.00938 kcal/mol`) identically; `EMLE - ORCA = +0.103145 eV` (`+2.3786 kcal/mol`) on this single solvated frame

---

## 1. Gas-Phase Stationary Points vs Stage A (`system/energies.json`)

Generated from `system/reactant.xyz`, `system/ts.xyz`, and `system/product.xyz` (`phase="gas"`, `source_id="x1_stage_a"`, `window_id=0`, `selected=1`).

| Frame ID | RC (Å) | `E_vac` (Eh) | `E_vac` (eV) | Stage A Ref (Eh) | `ΔE` vs Stage A (Eh) | Max `|F_vac|` (eV/Å) |
|---|---:|---:|---:|---:|---:|---:|
| `x1_gas_reactant` | `-2.1105` | `-270.438163919` | `-7358.997334` | `-270.43816392` | `+1.26 × 10⁻⁹` | `0.00122` |
| `x1_gas_ts` | `-0.4329` | `-270.399913893` | `-7357.956498` | `-270.39991389` | `-2.84 × 10⁻⁹` | `0.00108` |
| `x1_gas_product` | `+3.7393` | `-270.467663003` | `-7359.800045` | `-270.46766300` | `-2.79 × 10⁻⁹` | `0.00072` |

- Electronic barrier (`TS - folded reactant`): `0.03825003 Eh` (`24.002 kcal/mol`, matching Stage A `24.002 kcal/mol`).
- Electronic reaction energy (`extended product - folded reactant`): `-0.02949908 Eh` (`-18.511 kcal/mol`, matching Stage A `-18.511 kcal/mol`).

---

## 2. Solvated Shell Extraction (`system/water.prmtop` + `system/water.rst7`)

- Periodic box: truncated octahedron (`a = b = c = 31.0131491 Å`, `α = β = γ = 109.471219°`, `V = 22962.32 Å³`, 758 OPC3 waters total).
- Wrapping convention: exact Wigner-Seitz triclinic minimum-image reduction (searching all 27 adjacent integer lattice shifts) per intact 3-site water molecule relative to the solute centroid; inclusion criterion `min_{i in water, j in solute} |r_i - r_j| <= 12.0 Å`.
  *(Note: naive fractional-coordinate rounding misses the BCC Wigner-Seitz boundary of a truncated octahedron and yields only 390 waters instead of 414.)*
- Selected embedding shell: **414 intact OPC3 waters** (**1,242 charge sites**), `RC = -2.0642 Å`, min solute–water distance `1.8622 Å`, max selected water min-distance `11.9888 Å`, max `O–H` bond length `0.9789 Å`.
- Total MM charge: `0.0000000000 e` in float64 (`-4.14 × 10⁻⁸ e` after 10-decimal `emb.pc` serialization of Amber `CHARGE / 18.2223` for `q100`; exact `0.0 e` for `q050` and `q000`).
- Digests (`x1_water_q100`):
  - `solute_sha256`: `4be7ecacb2fa555494c7aef6ea6c8346a6617802785c35741c5265648046a2f4`
  - `snapshot_sha256`: `7aef69b414133458f78a3ae613300112efbfb6c7edcb635dd81f582193e437a0`

---

## 3. Matched `! DoEQ` Control vs Analytic Point-Charge Self-Energy (`E_pcpc`)

Single point on `x1_water_q100` with identical solute geometry and byte-identical `emb.pc` (1,242 sites), differing only in adding `DoEQ` to the keyword line (`! r2SCAN-3c TightSCF DoEQ EnGrad`).

| Quantity | Value (Eh) | Value (eV) | Notes |
|---|---:|---:|---|
| `E_emb` (default, no `DoEQ`) | `-270.438177918438` | `-7358.997715` | ORCA logs `(+Point charges) done`, `ENN = +224.155592016705 Eh` |
| `E_emb` (`! DoEQ`) | `-429.710052848337` | `-11693.006222` | ORCA logs `(+Point charges) (+E_Q) done`, `ENN = +64.883717086807 Eh` |
| `E(DoEQ) - E(default)` | `-159.271874929899` | `-4334.008507` | Purely in nuclear/PC repulsion `ENN` |
| Analytic `E_pcpc` (CODATA 2018 `0.529177210903`) | `-159.271875713347` | `-4334.008528` | `-151.886021 Eh` intra-water + `-7.385854 Eh` inter-water |
| Residual `(DoEQ - default) - E_pcpc` (CODATA 2018) | `+7.834 × 10⁻⁷` | `+2.132 × 10⁻⁵` | Relative difference `4.92 × 10⁻⁹` (Bohr constant convention) |
| Analytic `E_pcpc` (ORCA CODATA 1998 `0.5291772083`) | `-159.271874929896` | `-4334.008507` | Matches ORCA internal `Ang -> Bohr` factor |
| Residual `(DoEQ - default) - E_pcpc` (CODATA 1998) | `-3.467 × 10⁻¹²` | `-9.434 × 10⁻¹¹` | **Exact to 12 significant digits** |
| Max `|grad_QM(DoEQ) - grad_QM(default)|` | `0.0` Eh/bohr | — | `One Electron`, `Two Electron`, and QM gradient are bit-identical |

**Conclusion**: Default ORCA 6.1.0 point-charge embedding (`%pointcharges` without `DoEQ`) strictly omits `E_pcpc` (both intra-water and inter-water point-charge self-interactions), confirming that `e_int = E_emb - E_vac` is pure QM–MM electrostatic interaction (static + QM electronic polarization) and validating `b2_make_inputs.py` / `b2_parse.py`'s hard rejection of `DoEQ`.

---

## 4. Charge λ-Scaling Diagnostic (`q = 0.0, 0.5, 1.0`)

All three frames share the exact `x1_water_q100` solute geometry (`E_vac = -270.421623657322 Eh`, `-7358.547251 eV`) and water site positions, with MM charges scaled by `λ`.

| Frame ID | `λ` | `E_emb` (Eh) | `e_int` (Eh) | `e_int` (eV) | `e_int` (kcal/mol) | Max `|F_emb - F_vac|` (eV/Å) |
|---|---:|---:|---:|---:|---:|---:|
| `x1_water_q000` | `0.0` | `-270.421623657321` | `+1.02 × 10⁻¹²` | `+2.82 × 10⁻¹¹` | `+6.50 × 10⁻¹⁰` | `0.000000` |
| `x1_water_q050` | `0.5` | `-270.428951473645` | `-0.0073278163` | `-0.199400` | `-4.5983` | `0.181394` |
| `x1_water_q100` | `1.0` | `-270.438177918438` | `-0.0165542611` | `-0.450464` | `-10.3880` | `0.406291` |

Fitting `e_int(λ) = aλ + bλ²`:
- `e_int(0.5q) / e_int(1.0q) = 0.442654` (`< 0.5`, confirming stabilizing quadratic induction `b < 0` with same sign as `a`).
- Static permanent electrostatic term `a = 4 e_int(0.5) - e_int(1.0) = -0.0127570042 Eh` (`-0.347136 eV` / `-8.0051 kcal/mol`).
- Quadratic polarization term `b = 2 e_int(1.0) - 4 e_int(0.5) = -0.0037972569 Eh` (`-0.103329 eV` / `-2.3828 kcal/mol`).
- Ratio `b / E_pcpc = +2.384 × 10⁻⁵` (polarization is physical and 4+ orders of magnitude smaller than the `-159.27 Eh` PC-PC self-energy).

---

## 5. Central Finite-Difference Force Verification

Non-equilibrium solute geometry from `x1_water_q100` (vacuum single points `! r2SCAN-3c TightSCF`), displacing atom 0 (`C1`) along `x` by `±h`.

| Check | `E(+h)` (Eh) | `E(-h)` (Eh) | `F_x` FD (eV/Å) | `F_x` `b2_parse.py` (eV/Å) | `F_ana - F_FD` (eV/Å) | Relative Error |
|---|---:|---:|---:|---:|---:|---:|
| `h = 0.005 Å` (primary) | `-270.421754524322` | `-270.421422491419` | `+0.90350756` | `+0.90471814` | `+1.2106 × 10⁻³` | `0.134%` |
| `h = 0.001 Å` (step check) | — | — | `+0.90464966` | `+0.90471814` | `+6.8474 × 10⁻⁵` | `0.0076%` |

- Analytic `.engrad` force: `-grad[0, 0] = +0.0175939666 Eh/bohr`; converted by `HARTREE_TO_EV / BOHR_TO_ANG = 51.4220674763` gives `+0.9047181386 eV/Å`.
- Sign convention (`F = -∂E/∂x`) and CODATA 2018 unit conversion in `b2_parse.py` are verified.

---

## 6. Default EMLE Cross-Check (`scripts/c_emle.py`)

Evaluated directly on the `b2_parse.py` outputs for `x1_water_q100` (`water.extxyz` + `water_pc.npz`) using `scripts/c_emle.py --device cpu`.

| Quantity | ORCA 6.1.0 `r2SCAN-3c` | Default EMLE (`emle.models.EMLE`) | `EMLE - ORCA` |
|---|---:|---:|---:|
| `n_mm_sites` | `1242` | `1242` | exact match |
| Total `e_int` (eV) | `-0.450464` | `-0.347320` | `+0.103145` |
| Total `e_int` (kcal/mol) | `-10.3880` | `-8.0094` | `+2.3786` |
| Static component (kcal/mol) | `-8.0051` (`a` from λ-fit) | `-6.5098` | `+1.4953` |
| Induced/polarization component (kcal/mol) | `-2.3828` (`b` from λ-fit) | `-1.4996` | `+0.8833` |

- Default EMLE reproduces the independent Issue #8 value (`-0.347320 eV` / `-8.00938 kcal/mol`) to all 6 decimal places, confirming identical water-shell extraction and `snapshot_sha256` alignment.
- Both methods agree in sign and physical scale (~`-8` to `-10 kcal/mol`, ruling out any unit or `E_pcpc` mismatch). The `+2.38 kcal/mol` offset on this single frame exceeds the `1.0 kcal/mol` Stage C retraining gate, illustrating why `scripts/c_emle.py` must be evaluated on the held-out Stage B2 water dataset before deciding whether EMLE fine-tuning is required.

---

## 7. Portable Benchmark Inputs (`validation/stage_x1/inputs/`)

Clean, directly runnable ORCA inputs and point-charge files are committed in `validation/stage_x1/inputs/` for cross-machine ORCA 6.1.0 vs ORCA 6.1.1 comparison (all point-charge paths are local relative filenames):

- Gas: `x1_gas_reactant.inp`, `x1_gas_ts.inp`, `x1_gas_product.inp`
- Water (`λ = 1.0, 0.5, 0.0`): `x1_water_q100_vac.inp`, `x1_water_q100_emb.inp`, `x1_water_q100_emb.pc`, `x1_water_q050_emb.inp`, `x1_water_q050_emb.pc`, `x1_water_q000_emb.inp`, `x1_water_q000_emb.pc`
- Control: `x1_water_q100_doeq.inp` (uses `x1_water_q100_emb.pc`)

### Reproduction

```bash
python3 validation/stage_x1/run_stage_x1.py \
  --workdir /tmp/stage_x1_work \
  --orca "$(which orca)" \
  --workers 6 \
  --output-dir validation/stage_x1
```
(Optionally pass `--emle-python /path/to/emle/python` to also execute the `scripts/c_emle.py` cross-check.)
