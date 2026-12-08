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
