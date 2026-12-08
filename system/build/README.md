# Reproducing Stage A System Setup

All reference geometries, topologies, and equilibrated coordinates in `system/`
can be reproduced from the committed inputs without any site-specific paths.

## 1. QM Stationary Points (ORCA 6.1.0, `r2SCAN-3c`)

Run the reference inputs in `system/orca/` with ORCA 6.1.0:

```bash
orca system/orca/reactant.inp > reactant.out
orca system/orca/ts.inp       > ts.out
orca system/orca/product.inp  > product.out
```

Each `.inp` file uses a single `! r2SCAN-3c TightSCF ...` keyword line and
`%freq Temp 300.0 end` for thermochemistry at 300.0 K.

## 2. GAFF2 Parameters and Topologies (AmberTools 24)

With `antechamber`, `parmchk2`, and `tleap` on `PATH`:

```bash
python3 system/build/build_topologies.py --xyz system/reactant.xyz --outdir system --buffer 12.0
```

This generates `system/ave.mol2`, `system/ave.frcmod`, `system/gas.prmtop`,
`system/gas.rst7`, `system/water.prmtop`, and an un-equilibrated
`system/water_init.rst7` (758 OPC3 waters in a 12.0 A truncated octahedron,
2288 atoms total) while strictly preserving the canonical 14-atom ordering
(`C1, C2, O3, C4, C5, C6, H7–H14`).

## 3. Classical NPT Equilibration and `sander` Validation (300 K, 1 bar)

With OpenMM >= 8.0 and AmberTools `sander` on `PATH`:

```bash
python3 system/build/equilibrate_water.py \
  --prmtop system/water.prmtop \
  --inpcrd system/water_init.rst7 \
  --out-rst7 system/water.rst7
```

This runs minimization, 50 ps NVT heating (10 -> 300 K), 1 ns NPT equilibration
(300 K, 1 bar) in OpenMM, followed by a 20 ps `sander` NPT validation run
(SHAKE on water only via `noshakemask=':1'`, NMR generalized-distance RC
restraint `iat=3,4,1,6`, `rstwt=1.0,-1.0`, `rk2=rk3=50.0 kcal/(mol*A^2)`) to
produce the native Amber ASCII restart `system/water.rst7`.
