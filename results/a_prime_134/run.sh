#!/bin/bash
# #134 (a'): reproduce all outputs here from merged data. Needs numpy + ase. Run from this directory.
set -e
SRC=aea146b  # source commit of all inputs (main after #139); sha256s in inputs.sha256
T=$(mktemp -d); trap 'rm -rf $T' EXIT
git show $SRC:data/d_water_omm_v3_labels/water.extxyz > $T/water.extxyz
for r in 0 1 2 3; do git show $SRC:data/d_gas_v3_labels/r$r.extxyz > $T/gas_r$r.extxyz; done
python per_window.py $T/water.extxyz $T/gas_r{0,1,2,3}.extxyz > per_window.txt
(cd $T && python $OLDPWD/endpoints.py) > endpoints.txt
(cd $T && python $OLDPWD/bonds.py) > bonds.txt
(cd ../.. && python results/a_prime_134/cumulant.py) > cumulant.txt
