#!/bin/bash
#SBATCH --job-name=wv3par
#SBATCH --account=<account>
#SBATCH --qos=gp_resa
#SBATCH --partition=gpp
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --time=04:00:00
#SBATCH --output=stageE_par-%j.out
# Insurance copy of run.sh steps 3b and 4 (0.1 A bins, seed-2027) in parallel, in case 49929802 hits its 4 h limit.
# Same commands as run.sh; outputs go to results/water_v3/par/, not over run.sh outputs.
module load miniforge && source activate $ENV  # stage D water env (see provenance.json software)
cd repo-stageE-a7e7427; O=results/water_v3; P=$O/par; mkdir -p $P; export OMP_NUM_THREADS=1
NB=$(python -c "import numpy as np; r = np.load(\"$O/input_water.npz\")[\"rc\"]; print(round((r.max() - r.min()) / 0.1))")
python scripts/reweight.py $O/input_water.npz --bootstrap 200 --bins $NB > $P/reweight_water_bins0p1.txt 2>&1 &
( python $O/seed2027_input.py $O/input_water.npz $O/stage_c/mace_frames.csv results/water_v3_seed2027/mace_frames.csv $P/input_seed2027.npz > $P/seed2027_input.txt && \
  python scripts/reweight.py $P/input_seed2027.npz --bootstrap 200 > $P/reweight_seed2027.txt 2>&1 ) &
wait; echo PAR_EXIT=$?
