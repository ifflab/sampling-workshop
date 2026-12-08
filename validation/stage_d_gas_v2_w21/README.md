# Gas v2 stability at the w21 chair-region umbrella

The fixed gas-v2 candidate passed both preregistered 1 ps trials using the difference restraint alone. At every saved geometry, the 14-atom graph was connected at the model's 5 Å cutoff and at least one of O3–C4 or C1–C6 was ≤3 Å. The two runs used distinct, previously unlabelled starting geometries 96.6 ps apart on the same B1 trajectory. [Predeclared test and seeds](https://github.com/ifflab/sampling-workshop/issues/67) · [Gas v2 model and training limits](../../models/stage-c-gas-v2/README.md)

| B1 start and effective Amber seed | O3–C4 (Å) | C1–C6 (Å) | Connected | Shorter bond ≤3 Å | Full-step mean / final T (K) | Elapsed (s) |
|---|---:|---:|---:|---:|---:|---:|
| 00006, 71011 | 1.775–2.258 | 2.160–2.642 | 201/201 | 201/201 | 367.74 / 235.50 | 142.978 |
| 00972, 71029 | 1.738–2.175 | 2.211–2.603 | 201/201 | 201/201 | 300.62 / 408.76 | 142.472 |

Start 00006 sampled RC values −0.567 to −0.150 Å and start 00972 sampled −0.646 to −0.209 Å. The first run's elevated mean temperature limits any equilibrium interpretation. These short gas trajectories check for the rapid separation previously seen with v1. A 300 K ensemble, a reaction free energy, and transfer to water each require separate evidence. [Previous v1 onset trajectory](../stage_d_w21_onset/README.md)

![Shorter reactive distance throughout each 1 ps trial. The v1 replay crosses 3 Å at 0.140 ps. Both v2 runs stay below 2.26 Å.](w21_stability.png)

[Plotting script](plot_w21.py)

### Hydrogen geometry

H9's nearest heavy atom remained C2 in 201/201 states for each start, with zero changes of identity. In run 1, H9–C2 ranged from 1.032 to 1.190 Å and H9–C6 from 2.908 to 3.751 Å. In run 2, the respective ranges were 1.020–1.215 and 2.859–3.573 Å. This supplementary geometric observation addresses the H9 relocation seen in the separate thermally stretched B1 data. [Thermally stretched structures](https://github.com/ifflab/sampling-workshop/pull/81)

### Sampling and checks

The serial Amber 24 sander processes used the Stage D gas external backend and float32 numeric MACE. Each ran on a separate pair of CPU threads. Stage A supplied the gas topology and w21 difference umbrella centred at −0.4 Å, with Amber force constant 50 kcal mol⁻¹ Å⁻² and the sum wall disabled. Fifty minimization steps preceded 1,000 steps of Langevin equilibration with a 1 fs timestep, 300 K target and collision frequency 2 ps⁻¹.

Each trace begins at the minimized step-0 anchor, followed by one accepted geometry every 5 fs through 1.000 ps. Steps 0–995 use the exact ordered coordinates passed to the external calculator, with 200 finite energy/gradient captures per run. The terminal coordinates come from the final Amber restart. All 200 NetCDF frames and the anchor agreed with the corresponding coordinates to within 2.4×10⁻⁷ Å. Graph connectivity uses all atom pairs strictly closer than 5 Å. H9 is atom 9 in Stage A's one-based ordering. Its nearest heavy atom is measured over C1, C2, O3, C4, C5 and C6.

The traces include the coordinates' snapshot digest, the reactive distances, signed RC, both gate decisions and the H9 distances/nearest heavy atom. Independent checks recomputed the gate counts from the native captures and inspected the NetCDF times, temperature records and final restart. The last NetCDF coordinates agreed with the restart within 1.2×10⁻⁷ Å for each trial. [Run 1 trace](d_gas_v2_w21_gate_r01_trace.csv) · [Run 2 trace](d_gas_v2_w21_gate_r02_trace.csv) · [Machine-readable outcomes, input identities and raw-file digests](results.json)

### Reproduction

The model and Stage D code were read from merged commit `d96898b69151d65a2db3edf0263ed3f61fc90637`. The descriptor SHA-256 is `91a7d5417a78946fc3f10494a58a7ed1c18f2d08741b6cc12d19a03e960c0aa8`, binding tensor archive `7e4bc4b9450b4f65dc45d56e42663119cd744021b79160fd3e3d41ef1465fa14`. The replay helper selects the original B1 records, verifies the coordinate-only restart digests, calls the released Stage D preparer and enables passive 5-fs output during equilibration. The run exits after Stage D verifies its final equilibration clock and restart.

On Linux use a clean worktree at that commit, the gas-v2 inference environment from the model card, the EMLE server and its matching ORCA-protocol client, Amber 24 sander, NumPy and SciPy. From this repository's root, the following reproduces the first input. Repeat with `r=2` for the second. Concurrent replicas require disjoint CPU pairs and distinct unused local ports.

```sh
git worktree add --detach ../workshop-v2-gate-source d96898b69151d65a2db3edf0263ed3f61fc90637
gate=validation/stage_d_gas_v2_w21
r=1
python "$gate/prepare_eq.py" --repo ../workshop-v2-gate-source --replica "$r" --out "gate-$r"
run=$(realpath "gate-$r")
port=$((51000+r))  # verify this local port is free for this replica
cpus=0,1  # choose two allowed CPUs; choose another pair for the concurrent replica
export CUDA_VISIBLE_DEVICES="" EMLE_NO_RESOURCE_CHECK=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
(cd ../workshop-v2-gate-source && timeout --signal=KILL 899s taskset -c "$cpus" bash "$run/run_eq_only.sh" gas w21 \
  --sander "$AMBERHOME/bin/sander" --emle-server "$CONDA_PREFIX/bin/emle-server" \
  --python "$CONDA_PREFIX/bin/python" --port "$port")
python "$gate/analyze.py" --window "gate-$r/gas/w21" --out "replica-$r-trace.csv"
```

For a replay on a different numerical stack, compare the completed physical clocks, the per-run gate counts and geometry ranges. Exact hashes document the artifacts of the reported runs.
