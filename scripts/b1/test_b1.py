#!/usr/bin/env python3
"""Checks for the stage B1 helpers (no sander needed). Run: python3 scripts/b1/test_b1.py"""

import json
import os
import sys
import tempfile

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import b1common as bc  # noqa: E402
import make_windows as mw  # noqa: E402
import select_frames as sf  # noqa: E402

ROOT = os.path.join(here, "..", "..")
ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok &= bool(cond)


# 1. stage A rc.json is read exactly, no defaults
rc = bc.load_rc(os.path.join(ROOT, "system", "rc.json"))
check("rc.json atoms O3=3 C4=4 C1=1 C6=6", rc["atoms"] == {"C1": 1, "O3": 3, "C4": 4, "C6": 6})
check("rc.json 46 centres -2.5..2.0", len(rc["centers"]) == 46 and rc["centers"][0] == -2.5 and rc["centers"][-1] == 2.0)
check("rc.json k_amber 50, k_harmonic 100", rc["k_amber"] == 50.0 and rc["k_harmonic"] == 100.0)
check("rc.json temperature 300 K", rc["temperature_K"] == 300.0)

with tempfile.TemporaryDirectory() as d:
    src = json.load(open(os.path.join(ROOT, "system", "rc.json")))
    for mutate, label in ((lambda r: r["umbrella"].pop("centers"), "missing centres"),
                          (lambda r: r["umbrella"]["force_constant"].pop("k_amber"), "missing k_amber"),
                          (lambda r: r["umbrella"]["force_constant"].__setitem__("k_harmonic", 50.0), "k_harmonic != 2 k_amber"),
                          (lambda r: r["amber_disang"].__setitem__("iat", [4, 3, 1, 6]), "wrong iat")):
        r = json.loads(json.dumps(src))
        mutate(r)
        p = os.path.join(d, "rc.json")
        json.dump(r, open(p, "w"))
        try:
            bc.load_rc(p)
            check(f"{label} -> error", False)
        except (KeyError, ValueError):
            check(f"{label} -> error", True)

# 2. RC from the stage A start structures matches rc.json
xyz = bc.read_rst7(os.path.join(ROOT, "system", "gas.rst7"))
check("gas.rst7 RC = -2.110 (rc.json reactant -2.1105)", abs(bc.rc_value(xyz, rc["atoms"]) + 2.1105) < 2e-3)

# 3. restraint text: generalised distance, E = k (RC - RC0)^2
txt = mw.restraint(rc["atoms"], -0.4, 50.0)
check("restraint iat/rstwt/r2/rk2", "iat=3,4,1,6" in txt and "rstwt=1.0,-1.0" in txt
      and "r2=-0.4000" in txt and "rk2=50.0" in txt)

# 4. seeding chains cover every window once, neighbour to neighbour
ch = mw.chains(rc["centers"], -2.11)
seen = [i for c in ch for i in c["up"] + c["down"]]
check("one chain covers all 46 windows once", sorted(seen) == list(range(46)))
check("chain starts at the window nearest the reactant", ch[0]["up"][0] == 4)
ch2 = mw.chains(rc["centers"], -2.11, -0.43)
seen2 = sorted(i for c in ch2 for i in c["up"] + c["down"])
check("two chains (reactant + TS) cover all windows once", seen2 == list(range(46)))

# 5. autocorrelation time of an AR(1) series with known tau
rng = np.random.default_rng(1)
phi, n = 0.9, 200000
x = np.zeros(n)
for i in range(1, n):
    x[i] = phi * x[i - 1] + rng.normal()
tau_exact = 0.5 * (1 + phi) / (1 - phi)  # integrated autocorrelation time, in steps
tau = sf.autocorr_time(x, 1.0)
check(f"AR(1) tau {tau:.2f} vs exact {tau_exact:.2f} (10%)", abs(tau - tau_exact) / tau_exact < 0.1)

# 6. minimum imaging in a truncated octahedron (triclinic 109.47 deg cell)
L = sf.lattice([31.0, 31.0, 31.0], [109.4712206, 109.4712206, 109.4712206])
pts = rng.uniform(-40, 40, size=(500, 3))
shift = sf.image_molecules(pts, np.arange(500), np.arange(500), np.zeros(3), L)
img = pts + shift
frac = shift @ np.linalg.inv(L)
check("imaging shifts are lattice vectors", np.allclose(frac, np.round(frac), atol=1e-8))
brute = np.array([min(np.linalg.norm(p + np.array([i, j, k]) @ L) for i in range(-3, 4)
                      for j in range(-3, 4) for k in range(-3, 4)) for p in pts])
check("imaged distance = true minimum-image distance", np.allclose(np.linalg.norm(img, axis=1), brute, atol=1e-8))

print("ALL PASSED" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
