#!/bin/bash
# #145: 600 ORCA 6.1.0 r2SCAN-3c gas SPs (400 MBIS+polar, 200 E_vac for the embedding test). 4 cores each, 7 concurrent per task.
#SBATCH --job-name=emle-qm
#SBATCH --account=<your-account>
#SBATCH --qos=gp_resa
#SBATCH --partition=gpp
#SBATCH --ntasks=28
#SBATCH --array=0-9
#SBATCH --time=02:00:00
#SBATCH --output=logs/qm_%a.out
module purge; module load intel openmpi orca/6.1.0
export ORCA=$(which orca) OMP_NUM_THREADS=1
run() { d=$1; grep -q "TERMINATED NORMALLY" $d/vac.out 2>/dev/null && return 0
  t=$TMPDIR/$(basename $d); mkdir -p $t; cp $d/vac.inp $t/; (cd $t && $ORCA vac.inp > vac.out 2>&1); cp $t/vac.out $d/; rm -rf $t; }
export -f run
L=$(awk -v k=$SLURM_ARRAY_TASK_ID 'NR%10==k' qm_list.txt)
echo "$L" | xargs -P 7 -I{} bash -c 'run {}'
for d in $L; do grep -q "TERMINATED NORMALLY" $d/vac.out || echo "FAIL $d"; done
