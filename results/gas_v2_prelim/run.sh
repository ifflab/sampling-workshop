#!/usr/bin/env bash
# Exact commands for results/gas_v2_prelim. Run from the repository root at the main commit in
# provenance.json, with mace-torch 0.3.17 / e3nn 0.4.4 / numpy / scipy / matplotlib on PATH as `python`.
set -euo pipefail
O=results/gas_v2_prelim
L=data/d_gas_v2_labels
D=data/d_gas_v2

# 0. Topology screen (d_extract whole-molecule gate + heavy-atom bond stretch < 1.3x reference)
python $O/topology_check.py . $D/r2/frames.extxyz $D/r3/frames.extxyz > $O/topology_check.txt

# 1. Stage C v2 predictions on all labelled frames (float32, as in stage D; CPU)
for r in r2 r3; do
  (cd scripts && OMP_NUM_THREADS=8 python c_mace_eval.py --test ../$L/$r.extxyz \
     --model models/stage-c-gas-v2/weights.json --out ../$O/stage_c_$r --device cpu)
done

# 2. Exclusion: r3 window 32 (C2-O3 broken in all 20 frames), then make_stage_e_input per replica
python $O/filter_windows.py $L/r3.extxyz $O/r3_labels_no_w32.extxyz 32
for r in r2 r3; do
  lab=$L/$r.extxyz; [ $r = r3 ] && lab=$O/r3_labels_no_w32.extxyz
  python scripts/make_stage_e_input.py $lab --mace-csv $O/stage_c_$r/mace_frames.csv \
    --out $O/input_$r.npz --rc-json system/rc.json --selection random --ensemble production \
    --run-id d-gas-v2wall-$r --extraction-manifest $D/$r/extraction_manifest.json 2> $O/make_input_$r.log
done
rm $O/r3_labels_no_w32.extxyz
python $O/merge_npz.py $O/input_r2r3.npz $O/input_r2.npz $O/input_r3.npz

# 3. ML/MM and DFT/MM-reweighted PMFs, 200 bootstrap resamples, base grid, 300 K (stored)
for t in r2r3 r2 r3; do
  python scripts/reweight.py $O/input_$t.npz --bootstrap 200 > $O/reweight_$t.txt 2>&1 &
done
# pmf.py on r3 alone stops with EmptyWindowError (w32 has no frames); reweight.py drops empty windows.
for t in r2r3 r2 r3; do
  python scripts/pmf.py $O/input_$t.npz --bootstrap 200 > $O/pmf_mlmm_$t.txt 2>&1 &
done
wait
python $O/tabulate.py $O r2r3 $O/reweight_r2r3.txt $O/input_r2r3.npz r2 $O/reweight_r2.txt $O/input_r2.npz \
  r3 $O/reweight_r3.txt $O/input_r3.npz
