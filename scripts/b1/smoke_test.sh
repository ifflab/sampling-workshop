#!/bin/bash
# Stage B1 smoke test (proposal #12): 2 windows x 2 ps production, gas phase and water,
# on a provisional system (rough reactant geometry + GAFF2/AM1-BCC + OPC3 box) until stage A's
# system/ files are on main. With stage A on main, pass its files instead:
#   SYSTEM_DIR=system scripts/b1/smoke_test.sh <workdir>
# (expects gas.prmtop/.rst7, water.prmtop/.rst7 and rc.json in SYSTEM_DIR).
#
# Needs AmberTools (antechamber, parmchk2, tleap, sander) and python3 with numpy + scipy.
# Writes everything under <workdir>; timings in <workdir>/timings.txt. Nothing is committed.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=${1:?usage: smoke_test.sh <workdir>}
mkdir -p "$work"; cd "$work"
: "${AMBERHOME:?set AMBERHOME (source amber.sh or load the module)}"
SEED_PS=${SEED_PS:-0.5}; EQ_PS=${EQ_PS:-0.5}; PROD_PS=${PROD_PS:-2.0}

if [ -z "${SYSTEM_DIR:-}" ]; then
    echo "== provisional system"
    python3 "$here/provisional_ave.py" --out ave.pdb
    antechamber -i ave.pdb -fi pdb -o ave.mol2 -fo mol2 -c bcc -at gaff2 -nc 0 -rn AVE -pf y > antechamber.log 2>&1
    parmchk2 -i ave.mol2 -f mol2 -o ave.frcmod -s gaff2
    cat > tleap.in <<'EOF'
source leaprc.gaff2
source leaprc.water.opc3
loadamberparams ave.frcmod
AVE = loadmol2 ave.mol2
saveamberparm AVE gas.prmtop gas.rst7
solvateOct AVE OPC3BOX 12.0
saveamberparm AVE water_raw.prmtop water_raw.rst7
quit
EOF
    tleap -f tleap.in > tleap.log 2>&1
    mv water_raw.prmtop water.prmtop
    echo "== classical relaxation of the water box (solute restrained)"
    cat > min.in <<'EOF'
min
 &cntrl imin=1, maxcyc=1000, ncyc=500, ntb=1, cut=10.0, ntr=1, restraint_wt=10.0, restraintmask=':1', /
EOF
    cat > heat.in <<'EOF'
heat NVT 10 ps
 &cntrl imin=0, nstlim=10000, dt=0.001, ntb=1, cut=10.0, ntc=2, ntf=2, ntt=3, gamma_ln=2.0,
  tempi=50.0, temp0=300.0, ntr=1, restraint_wt=10.0, restraintmask=':1', ntpr=1000, ntwr=10000, ig=11, /
EOF
    cat > npt.in <<'EOF'
NPT 20 ps
 &cntrl imin=0, irest=1, ntx=5, nstlim=20000, dt=0.001, ntb=2, ntp=1, barostat=2, cut=10.0,
  ntc=2, ntf=2, ntt=3, gamma_ln=2.0, temp0=300.0, ntr=1, restraint_wt=10.0, restraintmask=':1',
  ntpr=1000, ntwr=20000, ig=12, /
EOF
    sander -O -i min.in -p water.prmtop -c water_raw.rst7 -ref water_raw.rst7 -o min.out -r min.rst7
    sander -O -i heat.in -p water.prmtop -c min.rst7 -ref min.rst7 -o heat.out -r heat.rst7
    sander -O -i npt.in -p water.prmtop -c heat.rst7 -ref heat.rst7 -o npt.out -r water.rst7
    # two windows next to the provisional reactant (RC ~ -1.78 A)
    cat > rc.json <<'EOF'
{"note": "provisional, smoke test only",
 "atoms_1based": {"C1": 1, "C2": 2, "O3": 3, "C4": 4, "C5": 5, "C6": 6},
 "window_centers": [-1.8, -1.7], "k_amber": 100.0}
EOF
    SYSTEM_DIR=.
fi

for phase in gas water; do
    echo "== $phase"
    python3 "$here/make_windows.py" --phase $phase --rc-json "$SYSTEM_DIR/rc.json" \
        --start "$SYSTEM_DIR/$phase.rst7" --out "win_$phase" \
        --seed-ps "$SEED_PS" --eq-ps "$EQ_PS" --prod-ps "$PROD_PS"
    "$here/run_windows.sh" seed "win_$phase" "$SYSTEM_DIR/$phase.prmtop" "$SYSTEM_DIR/$phase.rst7"
    n=$(grep -c '"window_id"' "win_$phase/windows.json")
    for ((i = 0; i < n; i++)); do
        "$here/run_windows.sh" prod "win_$phase" "$SYSTEM_DIR/$phase.prmtop" $i
    done
    python3 "$here/select_frames.py" "win_$phase" --prmtop "$SYSTEM_DIR/$phase.prmtop" --outdir frames \
        --max-per-window 200 --n-select 5
    python3 "$here/check_coverage.py" "win_$phase"
done

echo "== timings (s): window step seconds"
for f in win_*/w*/timings.txt; do sed "s|^|$(dirname "$f") |" "$f"; done | tee timings.txt
