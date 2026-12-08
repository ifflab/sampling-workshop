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

Water: pending the rebuilt box (proposal #36).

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
  intact. All intact selected frames have m ≤ 2.75 Å: m = 2.3 and 2.5 Å are intact in every RC
  window, m = 2.75 Å only in windows 22–23 (2 of 10 in window 21), and m ≥ 3.0 Å is migrated
  everywhere. The #65 wall starts at m = 2.8 Å, so the intact frames cover what stage D can
  reach. This file keeps `selected=1` on all 300 so it still matches the #81 labels. Re-running
  `stretch_windows.py --handoff` now sets `selected=0` on migrated frames, unless
  `--keep-h-migration` is given. This file was rewritten with that flag; positions and all
  earlier keys are unchanged.
