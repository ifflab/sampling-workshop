#!/bin/bash
#SBATCH --job-name=wv3par2
#SBATCH --account=<account>
#SBATCH --qos=gp_resa
#SBATCH --partition=gpp
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=04:00:00
#SBATCH --output=stageE_par2-%j.out
# Finish results/water_v3/run.sh after 49929802 was cancelled: its step 3b and 4 reweights were done by 49930997 (par/).
# Same commands as run.sh steps 3-5, independent ones run concurrently. Single-threaded python, so OMP=1.
set -euo pipefail
module load miniforge && source activate $ENV  # stage D water env (see provenance.json software)
cd repo-stageE-a7e7427; export OMP_NUM_THREADS=1
O=results/water_v3; L=data/d_water_omm_v3_labels; D=data/d_water_omm_v3; V2=results/water_v2_prelim_reweighted
PC=$TMPDIR/water_v3_pc.npz
cp $O/par/reweight_water_bins0p1.txt $O/par/reweight_seed2027.txt $O/par/input_seed2027.npz $O/par/seed2027_input.txt $O/
python $D/join_pc.py $PC $L/water_pc_w00-w21.npz $L/water_pc_w22-w43.npz $L/water_pc_w44-w65.npz
NB=$(python -c "import numpy as np; r = np.load(\"$O/input_water.npz\")[\"rc\"]; print(round((r.max() - r.min()) / 0.1))")
python $O/drop_empty.py . $O/input_water.npz $PC.mlmm.npz
python scripts/pmf.py $PC.mlmm.npz --bootstrap 200 > $O/pmf_mlmm_water.txt 2>&1 &
python $V2/rxn_bootstrap.py . $O/input_water.npz $O/reweight_water.txt 200 0 > $O/rxn_bootstrap.txt &
python $O/barriers_bootstrap.py . $O/input_water.npz $O/reweight_water.txt 200 0 > $O/barriers.txt &
python $O/barriers_bootstrap.py . $O/input_water.npz $O/reweight_water_bins0p1.txt 200 0 $NB > $O/barriers_bins0p1.txt &
python $O/barriers_bootstrap.py . $O/input_seed2027.npz $O/reweight_seed2027.txt 200 0 > $O/barriers_seed2027.txt &
python results/gas_v2_prelim/tabulate.py $O water $O/reweight_water.txt $O/input_water.npz
python results/gas_v2_prelim/tabulate.py $O water_bins0p1 $O/reweight_water_bins0p1.txt $O/input_water.npz
wait
python $O/plot.py $O $O/pmf_water.csv $V2/pmf_water.csv results/gas_v2_prelim/pmf_r2r3.csv
echo PAR2_EXIT=0
