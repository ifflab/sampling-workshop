# Stage D water ML/MM production frames, MACE gas v3 + EMLE, sire/OpenMM (#116)

Run id `d1_water_omm_v3`. Base windows w00-w45 on MareNostrum 5. Extension windows w46-w65 on an
identical stack (#116 thread), seeded as a chain (w46 from `data/b1/water_seeds/w00.rst7`, w(N+1) from wN's
equilibrated restart), then copied into the same run directory. Every window: 0.5 ps eq + 5 ps prod, capture
every 50 steps (100 captures), `models/stage-c-gas-v3` (sha256 `51942e80…`), EMLE `emle_qm7_aev.mat`
(`0dcfdfa5…`), `system/rc.json` `12b449d1…`, `system/water.prmtop` `41aba06c…`, seed 2026, sum wall 5.6/50/1.0.

Extraction (`scripts/d_extract.py`, main aeabf51, with the #105 topology and #118 heavy-bond gates):
```
python scripts/d_extract.py <run_dir> --phase water --outdir <out> --ensemble production --grid auto \
  --selection random --n-per-window 100 --seed 2026 --equil-ps 0 --allow-missing-windows
```

**Missing windows w66-w68 (-4.6 to -4.8 A).** `rc.json` lists water extension ids 46-68; #116 ran 46-65 on
purpose (as gas). `--allow-missing-windows` is used for these three only; no other window is missing or empty.
The reactant basin is bounded without them: the w65 (centre -4.5 A) mean RC is -4.28 A, pulled 0.22 A
toward the TS, and the mean-RC offset changes sign near -3.8 A (w58 mean -3.79 A). Because of the missing
windows, d_extract skips its own WHAM check (`wham_check.status = skipped`).

ML/MM check instead (`pmf.py` on `water_ml_decorr.npz` with w66-68 dropped, 0.05 A bins, 100 bootstrap
resamples): ΔF‡ 25.75 ± 0.31 kcal/mol (top at -0.47 A), ΔF_rxn -20.23. The reactant minimum is at -3.75 A;
F rises from there by 9.2 kcal/mol to the lowest sampled bin (-4.44 A) and by 1.4 to the base-grid minimum
(-2.31 A). `pmf.py`'s reactant-basin screen still prints UNRESOLVED, for a technical reason: it needs the
histogram to reach the first centre (-4.5 A), and the restoring force keeps w65 above -4.42 A.

## Files
| file | content |
|---|---|
| `frames.extxyz` | 6,506 frames, all `selected=1`, atom order of `system/reactant.xyz` |
| `frames_pc_w00-w21.npz`, `frames_pc_w22-w43.npz`, `frames_pc_w44-w65.npz` | point charges (`frame_id`, `offset`, `q`, `pos`), the `b2_io.load_pc` format, split by window id |
| `extraction_manifest.json` | gates, tau, overlap, wall counts, per-frame `snapshot_sha256`, `server_energy_Eh`, `n_mm_sites` |
| `water_ml_full.npz`, `water_ml_decorr.npz` | all / decorrelated RC samples (69 centres, w66-68 empty: `pmf.py` stops with `EmptyWindowError` unless the empty windows are dropped first, as `reweight.drop_empty_windows` does) |
| `split_pc.py`, `join_pc.py` | split the sidecar by window range (with the self-check) / join the parts |

The d_extract sidecar (234 MB) is split by window range so each file stays under 100 MB. The three parts
hold every frame exactly once, with charges and positions bit-identical to the d_extract output
(`split_pc.py` asserts this). Tools that take one `--pc` file (`b2_make_inputs.py`, `make_stage_e_input.py`) need them joined first:
```
python data/d_water_omm_v3/join_pc.py frames_pc.npz data/d_water_omm_v3/frames_pc_w*.npz
```

**Weak window: w18** (centre -0.7 A). Its RC autocorrelation time is 0.44 ps (other windows 0.007-0.020 ps),
so only 6 of its 100 captures are decorrelated and kept. Expect a low ESS there in the reweighting.
