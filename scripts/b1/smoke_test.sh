#!/bin/bash
# Stage B1 smoke test (proposal #12): a few windows of the real grid, gas phase and water,
# on stage A's files (system/rc.json, gas/water prmtop + rst7). Default: the 2 windows of
# rc.json nearest to RC = -2.1 and -2.0 A (the folded reactant), 0.5 ps seed, 0.5 ps
# equilibration, 2 ps production per window.
#
#   scripts/b1/smoke_test.sh <workdir>
#   SMOKE_CENTERS=-0.5,-0.4 PROD_PS=5 scripts/b1/smoke_test.sh <workdir>
#
# Needs AmberTools (sander with DFTB parameters, $AMBERHOME set) and python3 with numpy +
# scipy (+ matplotlib for the coverage plot). Writes everything under <workdir>; the wall
# time of every step goes to <workdir>/timings.txt. Nothing is committed.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
SYSTEM_DIR=$(cd "${SYSTEM_DIR:-$here/../../system}" && pwd)
work=${1:?usage: smoke_test.sh <workdir>}
mkdir -p "$work"; cd "$work"
: "${AMBERHOME:?set AMBERHOME (source amber.sh or load the module)}"
SEED_PS=${SEED_PS:-0.5}; EQ_PS=${EQ_PS:-0.5}; PROD_PS=${PROD_PS:-2.0}

# window indices of rc.json nearest to SMOKE_CENTERS
windows=$(python3 - "$SYSTEM_DIR/rc.json" "${SMOKE_CENTERS:--2.1,-2.0}" "$here" <<'PYEOF'
import sys
sys.path.insert(0, sys.argv[3])
import b1common as bc
c = bc.load_rc(sys.argv[1])["centers"]
want = [float(x) for x in sys.argv[2].split(",")]
print(",".join(str(min(range(len(c)), key=lambda i: abs(c[i] - w))) for w in want))
PYEOF
)
echo "smoke-test windows: $windows"

for phase in gas water; do
    echo "== $phase"
    python3 "$here/make_windows.py" --phase $phase --rc-json "$SYSTEM_DIR/rc.json" --windows "$windows" \
        --start "$SYSTEM_DIR/$phase.rst7" --out "win_$phase" \
        --seed-ps "$SEED_PS" --eq-ps "$EQ_PS" --prod-ps "$PROD_PS"
    "$here/run_windows.sh" seed "win_$phase" "$SYSTEM_DIR/$phase.prmtop" "$SYSTEM_DIR/$phase.rst7"
    for i in ${windows//,/ }; do
        "$here/run_windows.sh" prod "win_$phase" "$SYSTEM_DIR/$phase.prmtop" "$i"
    done
    python3 "$here/select_frames.py" "win_$phase" --prmtop "$SYSTEM_DIR/$phase.prmtop" --outdir frames \
        --max-per-window 200 --n-select 5
    python3 "$here/check_coverage.py" "win_$phase"
done

echo "== timings: window step seconds"
for f in win_*/w*/timings.txt; do sed "s|^|$(dirname "$f") |" "$f"; done | tee timings.txt
echo "== sander performance (production)"
grep -H "ns/day" win_*/w*/prod.out | tail -n 4
