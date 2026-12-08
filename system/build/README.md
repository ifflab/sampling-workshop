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
python3 system/build/build_topologies.py --xyz system/reactant.xyz --outdir system --buffer 18.0
```

This generates `system/ave.mol2`, `system/ave.frcmod`, `system/gas.prmtop`,
`system/gas.rst7`, `system/water.prmtop`, and an un-equilibrated
`system/water_init.rst7` (2043 OPC3 waters in an 18.0 A truncated octahedron,
6143 atoms total) while strictly preserving the canonical 14-atom ordering
(`C1, C2, O3, C4, C5, C6, H7–H14`). The 18.0 A buffer gives an equilibrated
inscribed diameter of 35.23 A (`a * sqrt(2/3)`), comfortably accommodating both
Stage B1 DFTB2/MM (`qmcut = 10.0 A`) and Stage C/D QM/MM/EMLE (`qmcut = 12.0 A`)
across all solute conformations up to the extended conformer (`7.17 A` span).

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

## 4. Verification

```bash
python3 system/build/test_rc_box_update.py
```
