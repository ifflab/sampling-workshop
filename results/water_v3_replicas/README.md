# #133: water v3 replicas r0–r2, TS densification, and DFT/MM ΔΔF‡ with three reweighting estimators

kcal/mol, 300 K, 0.1 Å bins. Water: sire/OpenMM ML/MM (MACE gas v3 + EMLE), replicas r0 (`data/d_water_omm_v3`), r1 (MN5,
seed 2027) and r2 (`data/d_water_omm_v3_r2`), each with w19–23 extended to 20 ps (r2: `data/d_water_omm_v3_r2_ts`;
r0/r1: MN5). Gas reference: OpenMM gas r0–r3 (`data/d_gas_omm_v3`, #134 (c)), so engines match.
Labels: r2SCAN-3c B2 for every frame here (water r1, r2 and all TS sets new; gas OpenMM new; b2_v3 setup).

**1. TS densification** (`ts_check/`). ML/MM `pmf.py` ΔF‡, w19–23 at 5 ps → 20 ps: r0 25.75 → 25.59,
r1 26.23 → 25.99, r2 27.07 → 26.68 (Δ = −0.26 ± 0.07; paired 95% CI −0.55 to +0.03). Small and consistent.

**2. ML/MM ΔΔF‡, same engine:** water 26.09 ± 0.32 (n = 3) − gas 26.80 ± 0.55 (n = 4) = **−0.72 ± 0.63** (SEM over replicas).

**3. DFT/MM correction** (`estimators.py`, `estimators/`): on each replica's stage E input (`inputs/`, dE = E_DFT − E_ML per frame),
ML/MM and three DFT/MM profiles, 200 bootstraps (frames resampled within windows):
- *weighted WHAM* (`reweight.py`, as `results/water_v3`);
- *per-bin exponential average* F_ML(x) − kT ln⟨e^(−βdE)⟩_x;
- *2nd-order cumulant* F_ML(x) + ⟨dE⟩_x − β var_x(dE)/2.

| barrier, DFT − ML | water r0 / r1 / r2 (20 ps TS) | gas OpenMM r0 / r1 / r2 / r3 | **DFT/MM ΔΔF‡** |
|---|---|---|---|
| cumulant | −2.80 / −2.51 / −2.74 → −2.68 ± 0.09 | −0.82 / −0.81 / −0.81 / n.a. → −0.81 | **−2.59 ± 0.64** |
| per-bin exp | −2.19 / −1.52 / −2.02 → −1.91 ± 0.20 | −0.82 / −0.67 / −0.68 / n.a. → −0.72 ± 0.05 | **−1.91 ± 0.67** |
| weighted WHAM | −1.01 / +1.78 / +1.45 → +0.74 ± 0.88 | −0.65 / −0.29 / +0.11 / −1.40 | +0.58 ± 1.13 |

(`summary.py` → `summary.txt`. DFT/MM ΔΔF‡ = ML/MM ΔΔF‡ + water correction − gas correction; replica SEMs in quadrature.)

**Why the estimators differ.** In gas, dE has SD ≈ 0.56 and ESS is high, and the three estimators agree within ~0.4.
In water, dE has SD 1.5–2.0: windows near the TS keep 1–7 effective frames out of 100 (`reweight.py` flags them
LOW-OVERLAP), so a few frames set the weighted-WHAM profile there. Its water corrections scatter from −1.0 to +4.6 across
replicas and sets (5 ps sets: +0.66, +2.55, +4.61), while the two per-bin estimators agree across replicas within ~0.3.
The per-bin estimators bracket the answer: exponential averaging is biased high when the low-dE tail is undersampled,
and the cumulant is exact for Gaussian dE (skew −0.1 to −0.5 here). Gas r3 has a bin on the path with < 2 labelled frames,
so the per-bin estimators give no central value; it is excluded there.

**Result.** DFT/MM ΔΔF‡ = **−1.9 to −2.6 (± 0.65)**, against −0.4 ± 0.7 from the weighted-WHAM reweighting in #132.
This is consistent with DFT linear response with LJ (−2.8 ± 0.5, `results/a_prime_134`). It is 0.5–2 kcal/mol short of the
literature's −3 to −4, which is 1–3 SEM. The remaining gap is within the method (r2SCAN-3c/EMLE embedding, fixed MM LJ).

Caveats: n = 3 water replicas; the per-bin estimators use the labelled subsets (100 or 300 frames per window), with ML/MM
barriers from the full decorrelated data. The weighted-WHAM column is shown for comparison and is not recommended for this system.
Reproduce: `python estimators.py <repo> inputs/<set>.npz 200 0` (needs `scripts/pmf.py`, `scripts/reweight.py`), then `python summary.py`.
Inputs were built with main aea146b scripts (`make_stage_e_input.py`, `c_mace_eval.py`, `c_emle.py`) and `merge_inputs.py`
(the TS set replaces w19–23). B2 labels for r1, r2 and the TS sets are on MN5 and go in a follow-up data PR (the point-charge files need splitting).
