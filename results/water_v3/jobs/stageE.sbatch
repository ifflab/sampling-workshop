#!/bin/bash
#SBATCH --job-name=wv3stE
#SBATCH --account=<account>
#SBATCH --qos=gp_resa
#SBATCH --partition=gpp
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=04:00:00
#SBATCH --output=stageE-%j.out
# #116 water v3: stage C + stage E, results/water_v3/run.sh from main a7e7427
module load miniforge && source activate $ENV  # stage D water env (see provenance.json software)
export TORCHANI_NO_WARN_EXTENSIONS=1
cd repo-stageE-a7e7427 && PY=python bash -x results/water_v3/run.sh
echo RUN_SH_EXIT=$?
