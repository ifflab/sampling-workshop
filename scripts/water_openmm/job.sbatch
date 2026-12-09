#!/bin/bash
# NP d_openmm.py workers share one H100, one window per call; windows are claimed with mkdir, so a
# resubmitted job continues where the previous one stopped (acc_debug allows 1 submitted job, no chaining).
# Submit from the work dir (holding repo/ = a checkout of main) with ENV_PREFIX and RUN set.
#SBATCH --job-name=wat-omm
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=02:00:00
#SBATCH --output=logs/%j.out
set -u
module load miniforge
source activate "$ENV_PREFIX"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
NP=${NP:-6}
WINDOWS=${WINDOWS:-$(seq 0 45)}
COMMIT=$(cat repo/COMMIT)
rm -rf claims && mkdir -p claims logs
worker() {
  for w in $WINDOWS; do
    t=$(printf w%02d "$w")
    [ -f "$RUN/water/$t/part01_done.json" ] && continue
    mkdir "claims/$t" 2>/dev/null || continue
    (cd repo && python -W ignore scripts/d_openmm.py --outdir "../$RUN" --run-id "$RUN" --windows "$w" \
      --mace-model models/stage-c-gas-v2/weights.json --mace-commit "$COMMIT" \
      --init-dir data/b1/water_seeds --eq-steps 500 --prod-steps 5000 --part 1 \
      --dumpave-stride 1 --capture-stride 50 --sum-wall-margin 5.6 --sum-wall-k 50 --sum-wall-width 1.0 \
      --device cuda --openmm-platform CUDA --dtype float32) >> "logs/$SLURM_JOB_ID.$t.log" 2>&1
  done
}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for i in $(seq 1 "$NP"); do worker "$i" & done
wait
ls "$RUN"/water/*/part01_done.json 2>/dev/null | wc -l
