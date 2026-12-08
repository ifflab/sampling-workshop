#!/bin/bash
# Stage B1: run the DFTB2/MM umbrella windows written by make_windows.py (proposal #12).
# Plain bash + sander; no Python inside the job.
#
# Usage:
#   run_windows.sh seed <windows_dir> <prmtop> <start.rst7> [<start2.rst7>]
#       Runs the seeding chains listed in <windows_dir>/chains.txt, serially.
#   run_windows.sh prod <windows_dir> <prmtop> <window_index>
#       Equilibration + production of one window from its seed. Windows are independent,
#       so this fits a job array (index = $SLURM_ARRAY_TASK_ID).
#
# Environment: SANDER (default: sander on PATH).
# Wall time of every step is appended to <window>/timings.txt. A finished production run
# leaves <window>/prod.done; select_frames.py and check_coverage.py require it.
#
# SLURM template for production (fill in the placeholders for your cluster):
#   #!/bin/bash
#   #SBATCH --job-name=b1-prod
#   #SBATCH --array=0-45        # one task per window of system/rc.json (46 windows)
#   #SBATCH --ntasks=1 --cpus-per-task=1
#   #SBATCH --time=<hh:mm:ss>
#   #SBATCH --partition=<partition> --qos=<qos>
#   module load <amber module>
#   scripts/b1/run_windows.sh prod <windows_dir> <prmtop> $SLURM_ARRAY_TASK_ID
set -euo pipefail
ulimit -s unlimited 2>/dev/null || true   # DFTB in sander can segfault with a small stack
SANDER=${SANDER:-sander}

abspath() { echo "$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"; }
mode=$1; wdir=$(cd "$2" && pwd); top=$(abspath "$3")
wd() { printf "%s/w%02d" "$wdir" "$1"; }

run() {  # run <window dir> <input> <start rst7> <tag>
    local d=$1 inp=$2 crd=$3 tag=$4
    local extra=()
    if [ "$tag" = prod ]; then extra=(-x prod.nc); fi
    ( cd "$d"
      local t0; t0=$(date +%s)
      "$SANDER" -O -i "$inp" -p "$top" -c "$crd" -o "$tag.out" -r "$tag.rst7" -inf "$tag.mdinfo" ${extra[@]+"${extra[@]}"}
      echo "$tag $(( $(date +%s) - t0 ))" >> timings.txt )
}

case $mode in
seed)
    starts=("$(abspath "$4")")
    if [ $# -ge 5 ]; then starts+=("$(abspath "$5")"); fi
    # chains.txt: one line per chain: "<start index> up <i i ...> down <i i ...>"
    while read -r s _ rest; do
        up=${rest%% down*}; down=${rest#*down}
        prev=""
        for i in $up; do
            if [ -z "$prev" ]; then run "$(wd "$i")" seed_first.in "${starts[$s]}" seed
            else run "$(wd "$i")" seed.in "$prev" seed; fi
            prev=$(wd "$i")/seed.rst7
        done
        first=${up%% *}
        prev=$(wd "$first")/seed.rst7
        for i in $down; do
            run "$(wd "$i")" seed.in "$prev" seed
            prev=$(wd "$i")/seed.rst7
        done
    done < "$wdir/chains.txt" ;;
prod)
    d=$(wd "$4")
    [ -f "$d/seed.rst7" ] || { echo "window $4 has no seed: run the seed step first" >&2; exit 1; }
    rm -f "$d/prod.done"                  # cleared at the start of every (re)run
    run "$d" eq.in seed.rst7 eq
    run "$d" prod.in eq.rst7 prod
    grep -q "Final Performance Info" "$d/prod.out" && touch "$d/prod.done" ;;
*)
    echo "usage: $0 seed|prod <windows_dir> <prmtop> ..." >&2; exit 2 ;;
esac
