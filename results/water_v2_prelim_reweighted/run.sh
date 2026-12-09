#!/usr/bin/env bash
# Exact commands for results/water_v2_prelim_reweighted. Run from the repository root at the main commit in
# provenance.json. PY_MACE: mace-torch 0.3.17 / e3nn 0.4.4 / torch 2.12.0 / numpy / scipy / matplotlib.
# PY_EMLE: emle-engine 1.0.0+700.g4925a37 (default model emle_qm7_aev.mat, sha256 0dcfdfa5..., the stage D one).
set -euo pipefail
PY_MACE=${PY_MACE:-python}
PY_EMLE=${PY_EMLE:-python}
O=results/water_v2_prelim_reweighted
L=data/d_water_openmm_labels
D=data/d_water_openmm

# 0. Topology screen (#112 helper: d_extract whole-molecule gate + heavy-atom bond stretch < 1.3x reference)
$PY_MACE results/gas_v2_prelim/topology_check.py . $D/frames.extxyz > $O/topology_check.txt

# 1. Stage C on all 920 labelled frames: MACE v2 vacuum (float32, as in stage D) and EMLE embedding (float64)
(cd scripts && OMP_NUM_THREADS=8 $PY_MACE c_mace_eval.py --test ../$L/water.extxyz --charges ../$L/water_pc.npz \
   --model models/stage-c-gas-v2/weights.json --out ../$O/stage_c --device cpu)
(cd scripts && OMP_NUM_THREADS=8 $PY_EMLE c_emle.py ../$L/water.extxyz --charges ../$L/water_pc.npz \
   --output ../$O/stage_c/emle.json --device cpu)
# Stage C MACE + EMLE vs the ML/MM energy stage D recorded for the same frames
$PY_MACE $O/check_server.py $O/stage_c/mace_frames.csv $O/stage_c/emle.json $D/extraction_manifest.json \
  > $O/check_server.txt

# 2. Stage E input (no exclusions)
$PY_MACE scripts/make_stage_e_input.py $L/water.extxyz --mace-csv $O/stage_c/mace_frames.csv \
  --emle-json $O/stage_c/emle.json --pc $L/water_pc.npz --out $O/input_water.npz --rc-json system/rc.json \
  --selection random --ensemble production --run-id d1_water_omm_prelim \
  --extraction-manifest $D/extraction_manifest.json 2> $O/make_input.log

# 3. ML/MM and DFT/MM-reweighted PMFs, 200 bootstrap resamples, base grid, 300 K (stored)
OMP_NUM_THREADS=4 $PY_MACE scripts/reweight.py $O/input_water.npz --bootstrap 200 > $O/reweight_water.txt 2>&1
OMP_NUM_THREADS=4 $PY_MACE scripts/pmf.py $O/input_water.npz --bootstrap 200 > $O/pmf_mlmm_water.txt 2>&1
# Bin-width check: 0.1 A bins (48 over the observed RC range)
OMP_NUM_THREADS=4 $PY_MACE scripts/reweight.py $O/input_water.npz --bootstrap 200 --bins 48 > $O/reweight_water_bins48.txt 2>&1
# dF_rxn bootstrap error (same resamples as reweight.py; asserts the barrier SD matches it)
OMP_NUM_THREADS=4 $PY_MACE $O/rxn_bootstrap.py . $O/input_water.npz $O/reweight_water.txt 200 0 > $O/rxn_bootstrap.txt

# 4. Tables (#112 helper) and plot
$PY_MACE results/gas_v2_prelim/tabulate.py $O water $O/reweight_water.txt $O/input_water.npz
$PY_MACE $O/plot.py $O $O/pmf_water.csv results/gas_v2_prelim/pmf_r2r3.csv
