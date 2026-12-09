#!/usr/bin/env bash
# Exact commands for results/gas_v3. Run from the repository root at the main commit in provenance.json,
# with mace-torch 0.3.17 / e3nn 0.4.4 / torch 2.6.0 / numpy / scipy / matplotlib on PATH as `python`.
set -euo pipefail
O=results/gas_v3
L=data/d_gas_v3_labels
D=data/d_gas_v3
R="${R:-r0 r1 r2 r3}"   # replicas; on MN5 one array element per replica (R=rN STEPS=1234), then STEPS=5
STEPS="${STEPS:-12345}"

if [[ $STEPS == *1* ]]; then
# 1. Stage C v3 predictions on all labelled frames (float32, as in stage D; CPU), checked against stage D
for r in $R; do
  (cd scripts && OMP_NUM_THREADS=8 python c_mace_eval.py --test ../$L/$r.extxyz \
     --model models/stage-c-gas-v3/weights.json --out ../$O/stage_c_$r --device cpu)
  python $O/check_server.py $O/stage_c_$r/mace_frames.csv $D/$r/extraction_manifest.json > $O/check_server_$r.txt
done
fi

if [[ $STEPS == *2* ]]; then
# 2. Stage E input per replica, base + extension grid (--phase gas), no exclusions
for r in $R; do
  python scripts/make_stage_e_input.py $L/$r.extxyz --mace-csv $O/stage_c_$r/mace_frames.csv \
    --out $O/input_$r.npz --rc-json system/rc.json --phase gas --selection random --ensemble production \
    --run-id d-gas-v3-$r --extraction-manifest $D/$r/extraction_manifest.json 2> $O/make_input_$r.log
  # model-uncertainty input: dE = E(seed 2027, #125) - E(seed 2026) on the same frames
  python $O/seed_npz.py . $O/input_$r.npz $O/stage_c_$r/mace_frames.csv results/gas_v3_seed2027/$r/mace_frames.csv \
    $O/input_seed2027_$r.npz > $O/seed_npz_$r.txt
done
fi

if [[ $STEPS == *3* ]]; then
# 3. ML/MM and DFT/MM-reweighted PMFs, 200 bootstrap resamples, 300 K (stored); 0.05 A bins (default)
#    and 0.1 A bins (--bins = ceil(RC range / 0.1), as pmf.edges_for with width 0.1)
for r in $R; do
  NB=$(python -c "import numpy as n; d=n.load('$O/input_$r.npz'); import math; print(math.ceil((d['rc'].max()+1e-6-d['rc'].min())/0.1))")
  OMP_NUM_THREADS=2 python scripts/reweight.py $O/input_$r.npz --bootstrap 200 > $O/reweight_$r.txt 2>&1 &
  OMP_NUM_THREADS=2 python scripts/reweight.py $O/input_$r.npz --bootstrap 200 --bins $NB > $O/reweight_${r}_bin01.txt 2>&1 &
  OMP_NUM_THREADS=2 python scripts/pmf.py $O/input_$r.npz --bootstrap 200 > $O/pmf_mlmm_$r.txt 2>&1 &
  OMP_NUM_THREADS=2 python scripts/reweight.py $O/input_seed2027_$r.npz --bootstrap 200 > $O/reweight_seed2027_$r.txt 2>&1 &
done
wait
fi

if [[ $STEPS == *4* ]]; then
# 4. dF_rxn and base-grid barrier with bootstrap errors (same resamples as reweight.py; asserts its barrier
#    and SD), plus #119's rxn_bootstrap.py at 0.05 A for continuity
for r in $R; do
  OMP_NUM_THREADS=2 python $O/e_summary.py . $O/input_$r.npz $O/reweight_$r.txt 0.05 200 0 > $O/summary_${r}_b005.json &
  OMP_NUM_THREADS=2 python $O/e_summary.py . $O/input_$r.npz $O/reweight_${r}_bin01.txt 0.1 200 0 > $O/summary_${r}_b010.json &
  OMP_NUM_THREADS=2 python results/water_v2_prelim_reweighted/rxn_bootstrap.py . $O/input_$r.npz $O/reweight_$r.txt 200 0 \
    > $O/rxn_bootstrap_$r.txt &
  OMP_NUM_THREADS=2 python $O/e_summary.py . $O/input_seed2027_$r.npz $O/reweight_seed2027_$r.txt 0.05 200 0 \
    > $O/summary_seed2027_${r}_b005.json &
done
wait
fi

if [[ $STEPS == *5* ]]; then
# 5. Tables (#112 helper, one tag per call) and summary/plot (all four replicas)
for r in $R; do
  python results/gas_v2_prelim/tabulate.py $O $r $O/reweight_$r.txt $O/input_$r.npz
  python results/gas_v2_prelim/tabulate.py $O ${r}_bin01 $O/reweight_${r}_bin01.txt $O/input_$r.npz
done
python $O/e_table.py $O > /dev/null
fi
