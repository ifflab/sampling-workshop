#!/usr/bin/env python3
"""Provisional allyl vinyl ether geometry for the B1 smoke test only (proposal #12).

Stage A (#10) provides the real r2SCAN-3c reactant. Until it is on main, this builds a
rough reactant from a z-matrix in the atom order of #4/#10 (C1=C2-O3-C4-C5=C6, H 7-14),
scanning the two backbone dihedrals for a clash-free, folded conformer with RC close to
the target (default -1.7 A, the reactant estimate in #4). Writes a PDB (residue AVE).
Standard library only.
"""

import argparse
import itertools
import math

NAMES = ["C1", "C2", "O3", "C4", "C5", "C6", "H7", "H8", "H9", "H10", "H11", "H12", "H13", "H14"]


def place(a, b, c, r, theta, phi):
    """Atom at distance r from a, angle (b-a-new) theta, dihedral (c-b-a-new) phi (deg)."""
    t, p = math.radians(theta), math.radians(phi)
    bc = [c[i] - b[i] for i in range(3)]
    ab = [a[i] - b[i] for i in range(3)]
    nab = math.sqrt(sum(x * x for x in ab))
    u = [x / nab for x in ab]
    n = [bc[1] * u[2] - bc[2] * u[1], bc[2] * u[0] - bc[0] * u[2], bc[0] * u[1] - bc[1] * u[0]]
    nn = math.sqrt(sum(x * x for x in n))
    n = [x / nn for x in n]
    m = [n[1] * u[2] - n[2] * u[1], n[2] * u[0] - n[0] * u[2], n[0] * u[1] - n[1] * u[0]]
    d = [-r * math.cos(t), r * math.sin(t) * math.cos(p), r * math.sin(t) * math.sin(p)]
    return [a[i] + d[0] * u[i] + d[1] * m[i] + d[2] * n[i] for i in range(3)]


def build(d1, d2, d3):
    """d1 = C2-O3-C4-C5, d2 = O3-C4-C5-C6, d3 = C1-C2-O3-C4 (deg)."""
    C1 = [0.0, 0.0, 0.0]
    C2 = [1.34, 0.0, 0.0]
    O3 = place(C2, C1, [0.0, 1.0, 0.0], 1.36, 127.0, 0.0)
    C4 = place(O3, C2, C1, 1.43, 117.0, d3)
    C5 = place(C4, O3, C2, 1.50, 110.0, d1)
    C6 = place(C5, C4, O3, 1.34, 124.0, d2)
    H7 = place(C1, C2, O3, 1.08, 121.0, 0.0)
    H8 = place(C1, C2, O3, 1.08, 121.0, 180.0)
    H9 = place(C2, C1, H7, 1.08, 121.0, 180.0)
    H10 = place(C4, O3, C2, 1.09, 109.5, d1 + 120.0)
    H11 = place(C4, O3, C2, 1.09, 109.5, d1 - 120.0)
    H12 = place(C5, C4, O3, 1.08, 116.0, d2 + 180.0)
    H13 = place(C6, C5, C4, 1.08, 121.0, 0.0)
    H14 = place(C6, C5, C4, 1.08, 121.0, 180.0)
    return [C1, C2, O3, C4, C5, C6, H7, H8, H9, H10, H11, H12, H13, H14]


BONDED = {(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 6), (0, 7), (1, 8), (3, 9), (3, 10), (4, 11),
          (5, 12), (5, 13)}


def min_nonbonded(x):
    """Smallest distance between atoms more than two bonds apart (crude: not bonded, not 1-3)."""
    adj = {i: set() for i in range(14)}
    for i, j in BONDED:
        adj[i].add(j)
        adj[j].add(i)
    best = 9e9
    for i, j in itertools.combinations(range(14), 2):
        if j in adj[i] or adj[i] & adj[j]:
            continue
        best = min(best, math.dist(x[i], x[j]))
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--target-rc", type=float, default=-1.7)
    p.add_argument("--out", default="ave.pdb")
    a = p.parse_args()
    best = None
    for d1, d2, d3 in itertools.product(range(-180, 180, 10), range(-180, 180, 10), (180, 0)):
        x = build(d1, d2, d3)
        rc = math.dist(x[2], x[3]) - math.dist(x[0], x[5])
        clash = min_nonbonded(x)
        if clash < 2.2:
            continue
        score = abs(rc - a.target_rc)
        if best is None or score < best[0]:
            best = (score, rc, (d1, d2, d3), x)
    _, rc, dih, x = best
    with open(a.out, "w") as fh:
        for i, (n, (px, py, pz)) in enumerate(zip(NAMES, x), 1):
            el = n[0]
            fh.write(f"HETATM{i:5d} {n:<4s} AVE A   1    {px:8.3f}{py:8.3f}{pz:8.3f}  1.00  0.00          {el:>2s}\n")
        fh.write("END\n")
    print(f"dihedrals {dih}, RC = {rc:.3f} A, min non-bonded distance {min_nonbonded(x):.2f} A -> {a.out}")


if __name__ == "__main__":
    main()
