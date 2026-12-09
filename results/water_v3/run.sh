#!/usr/bin/env bash
# Exact commands for results/water_v3. Run from the repository root at the main commit in provenance.json, with
# PY = the stage D water environment (mace-torch 0.3.17, e3nn 0.4.4, torch 2.6.0, emle-engine 1.0.0+660.g2d51459,
# numpy, scipy, matplotlib). Same steps as results/water_v2_prelim_reweighted/run.sh (#119), plus the extension
# grid (--phase water), the seed-2027 check (#121) and barriers from both reactant minima.
set -euo pipefail
PY=${PY:-python}
O=results/water_v3
L=data/d_water_omm_v3_labels
D=data/d_water_omm_v3
V2=results/water_v2_prelim_reweighted
PC=${TMPDIR:-/tmp}/water_v3_pc.npz   # joined point charges (234 MB), not committed

# 0. Topology screen (#112 helper, run with the water extended grid) and the joined point-charge sidecar
$PY $O/topo_ext.py . $D/frames.extxyz > $O/topology_check.txt
$PY $D/join_pc.py $PC $L/water_pc_w00-w21.npz $L/water_pc_w22-w43.npz $L/water_pc_w44-w65.npz

# 1. Stage C on all 6506 labelled frames: MACE v3 vacuum (float32, as stage D) and EMLE embedding (float64)
(cd scripts && OMP_NUM_THREADS=16 $PY c_mace_eval.py --test ../$L/water.extxyz --charges ../$L/water_pc_w*.npz \
   --model models/stage-c-gas-v3/weights.json --out ../$O/stage_c --device cpu)
(cd scripts && OMP_NUM_THREADS=16 $PY c_emle.py ../$L/water.extxyz --charges ../$L/water_pc_w*.npz \
   --output ../$O/stage_c/emle.json --device cpu)
$PY $V2/check_server.py $O/stage_c/mace_frames.csv $O/stage_c/emle.json $D/extraction_manifest.json \
  > $O/check_server.txt

# 2. Stage E input (extended grid: 69 centres, w66-68 have no frames; no exclusions)
$PY scripts/make_stage_e_input.py $L/water.extxyz --mace-csv $O/stage_c/mace_frames.csv \
  --emle-json $O/stage_c/emle.json --pc $PC --out $O/input_water.npz --rc-json system/rc.json --phase water \
  --selection random --ensemble production --run-id d1_water_omm_v3 \
  --extraction-manifest $D/extraction_manifest.json 2> $O/make_input.log
NB=$($PY -c "import numpy as np; r = np.load('$O/input_water.npz')['rc']; print(round((r.max() - r.min()) / 0.1))")

# 3. ML/MM and DFT/MM PMFs, 200 bootstrap resamples, 300 K; 0.05 A (default) and 0.1 A bins
export OMP_NUM_THREADS=16
$PY scripts/reweight.py $O/input_water.npz --bootstrap 200 > $O/reweight_water.txt 2>&1
$PY scripts/reweight.py $O/input_water.npz --bootstrap 200 --bins $NB > $O/reweight_water_bins0p1.txt 2>&1
$PY $O/drop_empty.py . $O/input_water.npz $PC.mlmm.npz
$PY scripts/pmf.py $PC.mlmm.npz --bootstrap 200 > $O/pmf_mlmm_water.txt 2>&1
# dF_rxn bootstrap (#119 helper, unchanged), and barriers from both reactant minima for both bin widths
$PY $V2/rxn_bootstrap.py . $O/input_water.npz $O/reweight_water.txt 200 0 > $O/rxn_bootstrap.txt
$PY $O/barriers_bootstrap.py . $O/input_water.npz $O/reweight_water.txt 200 0 > $O/barriers.txt
$PY $O/barriers_bootstrap.py . $O/input_water.npz $O/reweight_water_bins0p1.txt 200 0 $NB > $O/barriers_bins0p1.txt

# 4. Model check (#121): seed-2026 ML/MM PMF reweighted to MACE v3 seed 2027 (same EMLE term)
$PY $O/seed2027_input.py $O/input_water.npz $O/stage_c/mace_frames.csv results/water_v3_seed2027/mace_frames.csv \
  $O/input_seed2027.npz > $O/seed2027_input.txt
$PY scripts/reweight.py $O/input_seed2027.npz --bootstrap 200 > $O/reweight_seed2027.txt 2>&1
$PY $O/barriers_bootstrap.py . $O/input_seed2027.npz $O/reweight_seed2027.txt 200 0 > $O/barriers_seed2027.txt

# 5. Tables (#112 helper) and plot
$PY results/gas_v2_prelim/tabulate.py $O water $O/reweight_water.txt $O/input_water.npz
$PY results/gas_v2_prelim/tabulate.py $O water_bins0p1 $O/reweight_water_bins0p1.txt $O/input_water.npz
$PY $O/plot.py $O $O/pmf_water.csv $V2/pmf_water.csv results/gas_v2_prelim/pmf_r2r3.csv
rm -f $PC $PC.mlmm.npz
