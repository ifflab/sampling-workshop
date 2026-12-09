"""Runs results/gas_v2_prelim/topology_check.py with the water extended grid (base + umbrella.extension
water ids), so windows >= 46 get the reactant reference. Usage: python topo_ext.py REPO frames.extxyz"""
import runpy
import sys

sys.path.insert(0, f"{sys.argv[1]}/scripts")
import make_stage_e_input as mse  # noqa: E402

_read = mse.read_rc_json
mse.read_rc_json = lambda path, phase=None: _read(path, "water")
runpy.run_path(f"{sys.argv[1]}/results/gas_v2_prelim/topology_check.py", run_name="__main__")
