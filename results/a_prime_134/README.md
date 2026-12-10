# #134 (a′): decomposition of the water − gas barrier difference (analysis only)

Inputs (all on main): `data/d_water_omm_v3_labels` (water r0, r2SCAN-3c, 100 frames/window),
`data/d_gas_v3_labels/r0..r3` (80 frames/window), `results/water_v3/stage_c/{mace_frames.csv,emle.json}`,
`results/gas_v3/stage_c_r{0..3}/mace_frames.csv`. Reproduce: `./run.sh` (numpy + ase). R = w57–60, TS = w20–21. kcal/mol.

**1. DFT linear response** (`endpoints.txt`): ⟨e_int⟩ R −10.27 ± 0.20, TS −19.17 ± 0.40; ⟨E_vac⟩ water − gas R +0.49 ± 0.21,
TS +0.96 ± 0.32. Δ⟨E_vac⟩ + ½Δ⟨e_int⟩ = +0.47 − 4.45 ≈ −4.0. Adding the O3–water LJ rise R→TS (+1.0 to +1.4, #132,
not in e_int) gives ≈ −2.8 ± 0.5.

**2. ML vs DFT** (`cumulant.txt`). MACE errors (ML − DFT, TS − R) cancel between phases: +0.84 water, +0.91 gas.
EMLE e_int error TS − R = +0.95 (TS under-stabilised). Endpoint ML→DFT correction to ΔΔF‡:
−0.88 (1st order, ⟨ΔU⟩), −1.96 (2nd-order cumulant; var ΔU grows from 2.2 at R to 3.2–4.2 at TS).
With ML/MM ΔΔF‡ = −1.1 to −1.6, DFT/MM ΔΔF‡ ≈ −2.0 to −3.6. Literature: −3 to −4.

**3. Structure** (`bonds.txt`): water − gas differences are small: ≤ 0.004 Å and ≤ 0.7° at R; at TS O3–C4 +0.023 Å,
C2–O3 −0.006 Å, C2–O3–C4 −2.2°. The solute geometry does not explain the gap (Δ⟨E_vac⟩ TS − R = +0.47).

**4. Sampling** (`endpoints.txt`, `per_window.txt`): in w00–16, neighbouring windows' ⟨e_int⟩ differ with SD 1.68,
against 0.46 from the per-window SE. So per-window frame SEs understate e_int noise by ~3.6×.
r2 TS windows extended to 20 ps show no drift (−0.28 in ΔF‡; #134). One replica; r0/r1 are pending.

Caveats: endpoint estimates, not full reweighted PMFs; cumulant assumes Gaussian ΔU; water is one replica (r0).
The replica-level, full-path version belongs to #133 stage E.
