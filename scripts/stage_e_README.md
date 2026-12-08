# Stage E: PMF and DFT/MM reweighting (proposals #6, #14)

Goal (README section 1): the free-energy barrier of the Claisen rearrangement at the DFT/MM level
(r2SCAN-3c / ORCA 6.1.0), in the gas phase and in OPC3 water, obtained by reweighting the ML/MM
umbrella windows (stage D) to DFT/MM. RC = d(O3-C4) - d(C1-C6) in A.

## Scripts
| script | what it does |
|---|---|
| `pmf.py` | weighted WHAM along RC (harmonic windows, E = 0.5 k (x - x0)^2, kcal/mol/A^2), bootstrap errors, barrier |
| `reweight.py` | per-window exponential averaging (dF, ESS, n90), DFT/MM PMF by weighted WHAM, ML/MM vs DFT/MM barriers |
| `make_stage_e_input.py` | B2 labels + stage C predictions -> the `.npz` that the two scripts read |
| `test_stage_e.py`, `test_make_stage_e_input.py` | synthetic checks, no real data needed |

## What is reweighted
For a frame sampled by ML/MM, everything identical on both sides cancels (MM-MM, GAFF2 Lennard-Jones,
same solute geometry and MM charges), so

    dE = [E_vac(r2SCAN-3c) - E_vac(MACE)] + [e_int(r2SCAN-3c) - e_int(EMLE)]       (water; gas: first bracket)

with `e_int = energy_emb - energy_vac` (B2) and `e_int(EMLE)` = static + induced EMLE energy (stage C).
Frame weights are `exp(-(dE - min dE)/kT)`; one global shift only, so the window normalisations stay
consistent. Window `i` is reweighted with `n_i = sum of its weights`.

## Pipeline
1. Stage D: ML/MM umbrella windows. "Frames drawn at random" means: keep frames at least 2 tau apart
   (decorrelated), then subsample those at random. Frames picked by MACE uncertainty belong to active
   learning (training data), not to the reweighting set.
2. Stage B2 labels these frames (`b2_make_inputs.py`, ORCA, `b2_parse.py`) -> `data/<name>.extxyz` + `_pc.npz`.
3. Stage C evaluators run on the same labelled frames (**dependency:** the stage C follow-up that adds
   `snapshot_sha256` and direct evaluation of raw B2 labels, PR #22, must be on `main`; without it only
   `--ensemble diagnostic` works and no production barrier can be produced). Production water frames use the
   original B2 charge sidecar for both the label and the prediction: `c_mace_eval.py` -> `mace_frames.csv`,
   `c_emle.py` -> EMLE report JSON. Both carry the reference energies they were evaluated against.
4. `make_stage_e_input.py data/water.extxyz --mace-csv mace_frames.csv --emle-json emle.json --out water.npz
   --rc-json system/rc.json --selection random --ensemble production --run-id <stage D run>`
   (`--rc-json` reads `umbrella.centers`, `umbrella.force_constant.k_harmonic` and `umbrella.temperature_K`
   from stage A; `--centers LO HI N --kappa K` is the alternative. The temperature is stored in the `.npz`
   and used by `pmf.py`/`reweight.py`.)
5. `reweight.py water.npz` (ML/MM and DFT/MM PMFs, barriers, per-window table), `pmf.py water.npz` for the ML/MM PMF only.
   Do the same for the gas phase (first bracket only, no `--emle-json`).

## `.npz` read by `pmf.py` / `reweight.py`
`rc` (N, A), `window` (N, int, index into `centers`), `centers` (W, A), `kappas` (W, kcal/mol/A^2),
`dE` (N, kcal/mol; `reweight.py` only). `make_stage_e_input.py` adds `frame_id, source_id, phase, level,
selection, ensemble, run_id, pc_check, snapshot_check, n_per_window`. Pickles are never loaded.

## What the glue script refuses (so a wrong dE cannot be built silently)
mixed phase or reference level; a frame without ML prediction; `selected = 0`; `window_id` outside the
centres; `rc` or the reference energies in the ML table differing from the labels (not the same frame);
EMLE and B2 using a different number of MM charges; a `snapshot_sha256` that does not match the ordered
atoms/coordinates (and MM charges/positions) of the label; non-finite energies; duplicate IDs; **more than
one MACE model digest in the input** (`mace_model_sha256` column of the stage C table and/or
`--mace-model-sha256`; two different models, e.g. v1 and v2, must never be mixed in one reweighting).
`--ensemble production` additionally needs `--run-id`, refuses `b1*` source IDs and requires
`snapshot_sha256` for every frame (use `make_stage_e_input.snapshot_digest`, serialisation in its
docstring) and the MACE model digest (column in the stage C table, or `--mace-model-sha256` from the stage D
manifest); it is stored as `mace_model_sha256` in the output. Everything else is `--ensemble diagnostic`: marked in the output and by a banner in `reweight.py`.

## Reading the output
* `barrier` is NaN ("UNAVAILABLE") unless every bin in the TS window and from the reactant minimum up to
  the top has samples. The line `valid bootstrap barriers: n/N` shows how many resamples were resolved;
  with few frames per window this can be well below N (a resample leaves a TS-top bin empty).
* `# reactant-basin coverage` (from proposal #42, `validation/reactant_coverage/`): a screen for a reactant
  basin cut off by the lower end of the grid. It passes only if the reactant region below -1 A is sampled, the
  minimum lies >= 0.3 A inside the first centre, the histogram reaches the first centre (a narrow --range that crops
  the edge band is UNRESOLVED), and the lower end (2.5%) of the 95% bootstrap interval of the edge rise exceeds
  3 kT (the same interval as validation/reactant_coverage). In `reweight.py` the lower bound is the planned
  lowest centre: if that window has no labelled frames the screen is UNRESOLVED. Otherwise it prints `UNRESOLVED` and the barrier must be read as a lower bound. With `--bootstrap 0`
  it is always UNRESOLVED. It is descriptive, not proof of conformational coverage; it does not replace
  seeding from the extended conformers. The real B1 gas PMF (46 windows from -2.5 A) prints UNRESOLVED.
* A first line `# DIAGNOSTIC, NOT A PRODUCTION RESULT` means the `.npz` says its stage D extraction bypassed or failed
  the integrity gate (`integrity_gate_bypassed` / `integrity_gate_passed`); `# ensemble: ... (not a production
  input)` means a non-production ensemble. Do not quote a barrier from such a file.
* `ESS`, `n90`, `LOW-OVERLAP` per window: a window whose DFT/MM estimate rests on a few frames is flagged;
  its dF and the PMF there are unreliable. Increase labelled frames there rather than trusting the error bar.
* Bootstrap errors assume decorrelated frames; correlated frames make them too small.
* WHAM evaluates the bias at the bin centre: use bins narrow compared with the window width
  (default 0.05 A bins, k = 20-100 kcal/mol/A^2 is fine; check if k is raised).
* The estimate is unbiased only for a random subset of each window; uncertainty-selected frames bias it.
* Temperature: a file that records its sampling temperature (from `--rc-json`) can only be analysed at that
  temperature; `pmf.py`/`reweight.py` refuse a different `--temperature`, because the frames keep their
  sampling distribution and no full potential energies are stored to reweight in temperature. Files without
  a stored temperature need `--temperature` (default 300 K). `--rc-json` also refuses declared units other
  than Angstrom and kcal/(mol*A^2), and a `k_amber` that is not `k_harmonic`/2.

## Not covered
No real data yet. `--rc-json` follows the `system/rc.json` schema announced by stage A in #12; it is tested
on a mock file only and must be re-checked once the real file is on `main`. The tests are synthetic: a double
well with known barrier, mock B2/stage C files.

## Stage D sum-wall guard (`--extraction-manifest`)

WHAM does not model the flat-bottom wall bias, so a **production** input may contain no own-window wall contact.
`make_stage_e_input.py --extraction-manifest extraction_manifest.json` (required for production; the run manifest is
not accepted) is checked as follows:

- `wall_enabled` must be present and boolean. A missing key is refused, never read as "wall off".
- The manifest must belong to the input: same `run_id`, `phase`, `ensemble` (production) and MACE model digest,
  and every `frame_id` must be `<run_id>_<phase>_w<WW>_s<step>` with `WW` equal to its window id.
- With the wall enabled: `wall_contacts_total_dumpave` and `wall_contacts_total_retained` (production parts only)
  must be present and zero, `wall_r3_per_window` must be present, and `s = d(O3-C4) + d(C1-C6)`, recomputed from
  each labelled frame's coordinates (solute atoms 2,3,0,5, 0-based), must not exceed `r3` of its own window. The
  B2 labels do not carry `d_sum_A`, so nothing is taken from the frame metadata.
- A diagnostic input only warns.

Cross-window pairs (s > r3 of another window, with the harmonic bias already huge) are not gated. The exact
treatment is the wall term in the bias matrix, u_j = harmonic_j + wall_j(s), a separate Stage E change.

## Extension windows (`--phase`, proposal #76)

`read_rc_json(path, phase=None)` returns the base grid for `phase=None`. With `--phase gas|water` and an
`umbrella.extension` block in `rc.json`, centres are indexed by **global window id**: the base grid followed by the
extension ids listed for that phase (gas 46-65, water 46-68). The block is validated: ids contiguous from the base
size, one finite centre per id, `k_harmonic == 2 * k_amber` and equal to the base force constant, no repeated
centre, phase ids dense from the base size. A label with `window_id >= 46` without `--phase` is refused with a hint,
and `--phase` must equal the phase of the labels. WHAM itself is unchanged: it uses the `centers` array of the `.npz`.
