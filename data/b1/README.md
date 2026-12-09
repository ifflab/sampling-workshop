# Stage B1 output: DFTB2/MM umbrella seed frames (proposal #12)

| file | content |
|---|---|
| `gas.extxyz` | 8,894 decorrelated candidates, 2,285 flagged `selected=1`: 200/50 per window, except w17 (35/35, tau_int 1.44 ps) and w18 (59/50, tau_int 0.81 ps) |
| `gas_select.json` | per-window frames, tau_int, stride, candidates, selected, RC mean/std |
| `gas_coverage.json` | `check_coverage.py` output: per-window RC statistics and neighbour overlap |
| `gas_windows.json` | `make_windows.py` record: centres, k_amber/k_harmonic, MD settings, seeding chain |

Provenance (gas): scripts from `main` 0e22e39 (`scripts/b1/`, PR #35), `system/rc.json` from stage A (46 windows,
−2.5…2.0 Å, k_amber = 50 kcal/mol/Å²). Amber 24 sander, DFTB2/mio-1-1, `igb=6`, 300 K Langevin (γ = 5 ps⁻¹), 1 fs.
Per window: 2 ps seed (serial chain from `system/gas.rst7`, RC −2.110 Å) + 20 ps eq + 100 ps prod, `ntwx=100`.
All 46 windows ended normally (`prod.done`). `select_frames.py` defaults: `--max-per-window 200 --n-select 50
--min-spacing 2 --seed 12`. Run 2026-12-08 on a CentOS 7 / Skylake cluster node, 36 cores, 9 min wall.

Water: pending the rebuilt box (proposal #36). Water point charges (`water_pc.npz`) follow the
stage D field by default: `select_frames.py --pc-selection atomwise` keeps every MM site within
12 Å of any solute atom ("sander_atomwise_12A", the field of sander `qmcut` and of
`sire.qm.emle`; on the w21 water seed both give the same 1,088 sites, net +6.27 e). B2 labels made
from B1 water frames then share D's and E's convention. `--pc-selection molecule` gives the
earlier whole-water shell ("whole_water_12A", neutral; 1,212 sites at w21), for comparison
(#54). The choice is recorded in `water_select.json` (`pc_selection`,
`embedding_field_convention`).

## Stretched-bond wall (proposal #70, row 6): `gasstretch.extxyz`

DFTB2/mio-1-1 gas windows that add a second harmonic restraint on s = d(O3-C4) + d(C1-C6)
(k_amber = 50, E = k (s − s0)²) to the usual RC umbrella, so that the thermal ensemble on the
wall where the v1 MACE model dissociates (#55, #61, #69) can be labelled by B2 and used in
training. **Not an umbrella grid for a PMF**: training and labelling geometries only.

- Windows: RC centres of rc.json windows 19–23 (−0.6 … −0.2 Å) × s0 = |RC0| + 2m with
  m = 2.3, 2.5, 2.75, 3.0, 3.5, 4.0 Å. Window id = 10 × (rc.json id) + k, so 190–235. One
  seeding chain per RC centre (s ascending), started from the first selected B1 gas frame of
  that window. 1 ps seed, 5 ps eq, 20 ps prod, save every 0.1 ps. All 30 windows ended
  normally.
- Frames: 5,500 decorrelated candidates (`--max-per-window 200`, τ_int 0.05–0.09 ps), of
  which **300 have `selected=1`** (10 per window, `--n-select 10 --seed 12`). Frame IDs are
  `b1-gasstretch-w<id>-<frame>`, source IDs `b1-gasstretch-w<id>` (one trajectory per window).
- B2 handoff (`stretch_windows.py --handoff`): `phase=gas` (read by `b2_make_inputs.py`, which
  gives exactly these 300 pending jobs), `window_id=-1` (not a PMF window, so E excludes it),
  `ensemble=diagnostic`. Provenance per frame: `source_window_id`, `rc_window_id`, `rc_center`,
  `s_center`, `min_bond_target`, `parent_frame_id`/`parent_source_id` (the B1 start frame of the
  chain) and `sibling_group` (`b1-gasstretch-rc<id>`: the six windows of one seeding chain; keep a
  group in one C split). 78 of the 300 selected frames have the shorter reactive bond above 3.5 Å,
  so check the RKS state applicability there separately.
- Coverage: the shorter reactive bond spans 1.92–4.17 Å (inside MACE's 5 Å cut-off), with
  each window's RC mean within 0.1 Å of its centre (the lowest-s windows sit up to 0.2 Å
  off-centre, where the two restraints compete).
- Made with `scripts/b1/stretch_windows.py` (this PR), `run_windows.sh`, `select_frames.py`
  from `main`, on a local machine (AmberTools 24.8, 10 cores, about 3 min wall).
  `gasstretch_select.json` holds each run's `windows.json` and the per-window selection summary.
- **H migration (#81): use only `h_topology_ok=1` frames for training.** In many windows the
  s-restraint drove an H transfer off the Claisen path: H9 moves from C2 to C6, giving
  propene + ketene (+5.8 … +26.2 kcal/mol in the #81 labels) instead of a stretched allyl vinyl
  ether. Every frame now carries `h_topology_ok` (1: each H has the same nearest heavy atom as
  in the chain's start structure) and `h_moved` (e.g. `H9:C2->C6`, or `none`). Of the 300
  selected frames, 122 are intact and 178 are migrated; of all 5,500 candidates, 1,931 are
  intact. By restraint target: every intact selected frame has target m ≤ 2.75 Å (m = 2.3 and
  2.5 Å are intact in every RC window, m = 2.75 Å only in windows 22–23 and 2 of 10 in window 21,
  m ≥ 3.0 Å is migrated everywhere). Measured, the shorter reactive bond of the 122 intact
  selected frames spans 2.050–2.803 Å (4 above 2.75 Å). None reaches the #65 sum-wall onset
  s = |RC0| + 5.6 Å of its own window (closest: 0.070 Å below; KunYang0615's check on #83).
  The wall is a finite harmonic penalty, so D can still make excursions above the onset that
  these frames do not cover. This file keeps `selected=1` on all 300 so it still matches the #81 labels. Re-running
  `stretch_windows.py --handoff` now sets `selected=0` on migrated frames, unless
  `--keep-h-migration` is given. This file was rewritten with that flag; positions and all
  earlier keys are unchanged.

## Reactant-side extension of the umbrella grid (#76)

`system/rc.json` gained an additive `umbrella.extension` block: ids 46–68, centres −2.6 … −4.8 Å
(0.1 Å spacing, same k_amber 50 / k_harmonic 100 as the base grid). `umbrella.centers` (ids 0–45) is
unchanged. A phase uses the base grid plus the ids in `extension.phases.<phase>`: gas 46–65 (to −4.5 Å),
water 46–68 (to −4.8 Å). Neighbours come from sorting by centre: the RC-neighbour of w00 (−2.5 Å) is
w46 (−2.6 Å), not w45. `make_windows.py --phase P` writes the base grid plus the extension of P
(`--windows 46,...` for the extension only), stores the phase with every window id, and its
`windows.json` "grid" covers the whole grid of P. `b1common.load_rc` validates the block (ids unique
and contiguous from 46, no id or centre shared with the base grid, phase lists inside `window_ids`,
same force constants).

**Digest of rc.json.** The file bytes change, so any tool that recorded a whole-file hash of
`rc.json` (e.g. `rc_json_sha256` in stage D `partNN_done.json`) sees a different digest for runs
prepared before this change, although their centres, k and temperature are identical. For those runs
use the previous file, `git show 7919aae:system/rc.json` (the last `main` commit before the
extension), or a Hamiltonian-only digest if stage D adopts one.

## Gas extension windows 46–65 (#76): `gasext.extxyz`

DFTB2/mio-1-1 gas umbrella windows on the reactant-side extension of `rc.json` (ids 46–65,
RC centres −2.6 … −4.5 Å). Same Hamiltonian, restraint, MD settings and selection settings as
`gas.extxyz` (2 ps seed, 20 ps eq, 100 ps prod, `ntwx=100`; `select_frames.py --max-per-window
200 --n-select 50 --min-spacing 2 --seed 12`). Together with ids 0–45 in `gas.extxyz` they form
the 66-window gas grid of `rc.json`; neighbours by centre, so w46 sits next to w00.

| file | content |
|---|---|
| `gasext.extxyz` | 3,884 decorrelated candidates, 1,000 flagged `selected=1` (50 per window). Frame IDs `b1-gas-w46-…` to `b1-gas-w65-…`, `phase=gas`, `window_id` 46–65 |
| `gasext_select.json` | per-window frames, tau_int, stride, candidates, selected |
| `gasext_coverage.json` | `check_coverage.py` output for windows 46–65 |
| `gasext_windows.json` | `make_windows.py --phase gas --windows 46,…,65` record (phase stored per window, gas grid of 66 windows) |

- Seeding: one serial chain downward (w46 → w65) from the last w00 production frame of
  `gas.extxyz` (`b1-gas-w00-00998`, RC −2.447 Å).
- All 20 windows ended normally (`prod.done`). Every window's RC mean is within 0.04 Å of its
  centre, except w60–w62 (+0.06, +0.09, +0.13 Å, pulled towards the extended anti conformer basin
  near −3.65 … −4.0 Å). Neighbour overlap is 0.45–0.64, except w63/w62 at 0.11, which is low but
  non-zero; no empty bins in −4.5 … −2.6 Å.
- w53 has τ_int 0.57 ps (84 candidates); all others 0.05–0.08 ps (200 candidates).
- Geometry: O3–C4 stays bonded (1.36–1.59 Å), C1–C6 spans 3.85–6.13 Å. No H changes its
  nearest heavy atom (the #83 check), so these are intact extended reactant conformers.
- Run on a local machine, AmberTools 24.8, 10 cores, ~8 min wall (seed chain ~1 min).

## Diverse 100-frame subset of the gas extension (`gasext_diverse100.json`)

100 of the 1,000 labelled `gasext.extxyz` frames, picked to be conformationally diverse and far
apart, for use where 1,000 correlated frames of one basin would over-weight it (training) or are
more than needed (the #87 benchmark). `gasext.extxyz` is unchanged; the JSON lists frame ids,
each with the reason it was picked, and coverage statistics.

- Method (`scripts/b1/select_diverse.py`): farthest-point sampling on a standardized
  descriptor: the 15 sorted inverse heavy-atom distances plus sin/cos of the dihedrals
  C1-C2-O3-C4, C2-O3-C4-C5 and O3-C4-C5-C6. Every window (46–65) gets at least 3 frames (each
  the window's candidate farthest from all frames picked so far), then the remaining 40 slots
  go to global FPS. Frames that fail the #83 H-topology check are excluded (none here).
- Coverage, against the mean of 20 random 100-frame subsets: smallest distance between two
  picked frames 4.24 (random 1.80); largest distance from any of the 1,000 frames to its nearest
  picked frame 4.31 (random 5.80); occupied cells of the joint 30° grid of the three dihedrals
  78 of 201 (random 63); RC −4.58 … −2.52 Å (all 1,000: −4.61 … −2.39 Å); 3–11 frames per
  window. FPS favours spread over density, so the share of descriptor variance captured is
  0.52 versus 0.58 for random subsets: the subset covers the conformations, not their
  Boltzmann weights.

## Water seeds, windows 0–45: `water_seeds/` (#12, #44, #55)

The 46 seed structures of the base water grid (`rc.json` ids 0–45, RC −2.5 … +2.0 Å), the starting
points of B1 water equilibration and production. Shared ahead of production so a preliminary water
ML/MM run (#55) can start from them. Production frames and coverage follow in a separate PR.

- `wNN.rst7`: the `seed.rst7` of window NN, Amber NetCDF restart (coordinates, velocities, box),
  atom order of `system/water.prmtop`. 46 files, 13.6 MB, not compressed. `SHA256SUMS` lists them.
- Made with `scripts/b1/make_windows.py --phase water --rc-json system/rc.json --start
  system/water.rst7` and `run_windows.sh seed`, both from `main` 20ec57b, unmodified, with the
  18 Å box of #44 (`system/water.prmtop`, `system/water.rst7`).
- One serial chain, 2 ps per window: w04 (the window nearest the start RC, −2.146 Å) starts from
  `system/water.rst7` with new velocities; then up w05 → w45, each seeded from the previous
  window; then down w03 → w00, starting from the w04 seed.
- DFTB2/mio-1-1 solute (`:1`), OPC3 water with electrostatic embedding, PME with `qm_ewald=1`,
  `qmcut=8`, NVT, 300 K Langevin (γ = 2 ps⁻¹), 1 fs, SHAKE on the water only. Restraint
  k_amber = 50 kcal/mol/Å² on RC = d(O3-C4) − d(C1-C6).
- Amber 24 sander (GCC 11.1 build), on one CentOS 7 / Skylake core (Vives job 4114951), 150–155 s per seed,
  1 h 56 min for the chain.
- Base grid only: the water extension windows 46–68 of #76 are not included.

## Water production frames, windows 0–45: `water.extxyz` (#12, #44)

DFTB2/MM umbrella production on the base water grid (`rc.json` ids 0–45, RC −2.5 … +2.0 Å),
started from the 46 seeds in `water_seeds/`. Same settings as those seeds: DFTB2/mio-1-1 solute,
OPC3 water with electrostatic embedding, PME with `qm_ewald=1`, `qmcut=8`, NVT, 300 K Langevin
(γ = 2 ps⁻¹), 1 fs, k_amber = 50 kcal/mol/Å². Per window: 20 ps eq + 100 ps prod, `ntwx=100`
(1,000 frames).

| file | content |
|---|---|
| `water.extxyz` | 8,797 decorrelated candidates, 2,254 flagged `selected=1`: 200/50 per window, except w16 (18/18, tau_int 2.81 ps), w17 (36/36, tau_int 1.36 ps) and w23 (143/50, tau_int 0.31 ps) |
| `water_pc.npz` | point charges and positions of the MM sites around the solute, for the 2,254 selected frames: **atom-wise** 12 Å field (`--pc-selection atomwise`, "sander_atomwise_12A"), 1,041–1,164 sites per frame, not neutral (net −13.0 … +13.9 e) |
| `water_select.json` | per-window frames, tau_int, stride, candidates, selected, RC mean/std; `pc_selection` and `embedding_field_convention` |
| `water_coverage.json` | `check_coverage.py` output: per-window RC statistics and neighbour overlap |
| `water_windows.json` | `make_windows.py` record: centres, k_amber/k_harmonic, MD settings, seeding chain |

- Two commits. The MD (make_windows, seeding, eq, prod) used `main` 20ec57b. `check_coverage.py` and
  `select_frames.py` came from `main` 564dd24, which includes #100 (atom-wise point charges by
  default). `select_frames.py` defaults otherwise: `--max-per-window 200 --n-select 50 --min-spacing 2
  --seed 12 --cutoff 12`.
- Two clusters, one seeding chain. All 46 seeds come from one serial chain (see the seeds section).
  Windows 0–5 ran eq + prod on a CentOS 7 / Skylake cluster (Amber 24 sander, GCC 11.1 build,
  2.5–2.7 h per window on one core). Windows 6–45 ran on MareNostrum 5 GPP (Amber 24 sander,
  Intel/IMPI build, 1.8–2.8 h per window, one core each). On both machines the input files differ
  only in the DFTB parameter directory path, and the 63 mio-1-1 files have identical checksums.
- All 46 windows ended normally (`prod.done`). Coverage has 0 empty bins from −2.77 to +2.29 Å; the
  minimum neighbour overlap is 0.25 (w20→w21), then 0.27 (w23→w24). No windows are missing.
- Near the TS the RC means sit well off their centres: −0.11 … −0.21 Å in w12–w20 (reactant side) and
  +0.12 … +0.49 Å in w22–w34 (largest w24, centre −0.10 Å, mean +0.39 Å). The k = 50 restraint does
  not hold the RC on the steep part of the water free-energy profile, but neighbouring windows still
  overlap.
- Base grid only: the water extension windows 46–68 of #76 are not included.
