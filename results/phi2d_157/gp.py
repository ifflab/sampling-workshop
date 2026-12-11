"""F(G) - F(P) per rc bin from pmf_mbar --map npz: P |phi|<30, G |phi|>60 (kcal/mol, kT=0.596)."""
import numpy as np, sys
kT = 0.0019872041 * 300
for f in sys.argv[1:]:
    d = np.load(f); F = d["F"]; re = d["rc_edges"]; pe = d["phi_edges"]
    pc = 0.5 * (pe[1:] + pe[:-1]); rc = 0.5 * (re[1:] + re[:-1])
    P = np.abs(pc) < 30; G = np.abs(pc) > 60
    def m(mask, row):
        v = row[mask]; v = v[np.isfinite(v)]
        return -kT * np.log(np.sum(np.exp(-v / kT))) if len(v) else np.nan
    out = []
    for i, x in enumerate(rc):
        if -1.75 < x < -0.5:
            out.append(f"{x:.2f}:{m(G, F[i]) - m(P, F[i]):+.1f}")
    print(f.split("/")[-1], " ".join(out[::2]))
