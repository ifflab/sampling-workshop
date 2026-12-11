"""#144 pooled table: DFT - ML barrier corrections from estimators/*.txt (this dir and results/water_v3_replicas)
plus full-data ML/MM barriers. Usage: python summary.py  (run in this directory)"""
import re, statistics as st
def corr(path, k):
    m = re.search(rf"barrier DFT/MM {k}\s+\S+ \+/- \S+ \(valid \d+\)\s+minus ML ([-+\w.]+)", open(path).read()); return float(m.group(1))
def ms(v): return st.mean(v), st.stdev(v) / len(v) ** .5
# full-data ML/MM pmf.py barriers: water w/ 20 ps TS windows (results/water_v3_replicas), OpenMM gas (data/d_gas_omm_v3/rR/pmf.txt);
# gas r3 is excluded because its per-bin corrections are undefined (a path bin has < 2 labelled frames).
ml_w = [25.59, 25.99, 26.68]; ml_g = {0: 26.34, 1: 25.91, 2: 26.58, 4: 27.85, 5: 25.62}
G = {0: "../water_v3_replicas/estimators/gas_omm_r0.txt", 1: "../water_v3_replicas/estimators/gas_omm_r1.txt",
     2: "../water_v3_replicas/estimators/gas_omm_r2.txt", 4: "estimators/gas_omm_r4.txt", 5: "estimators/gas_omm_r5.txt"}
mw, sw = ms(ml_w); mg, sg = ms(list(ml_g.values())); d, sd = mw - mg, (sw ** 2 + sg ** 2) ** .5
print(f"ML/MM: water {mw:.2f} +/- {sw:.2f} (n=3), gas {mg:.2f} +/- {sg:.2f} (n=5), ddF {d:+.2f} +/- {sd:.2f}")
for k in ("cumulant2", "per-bin exp", "weighted WHAM"):
    w = [corr(f"estimators/water_r{r}_144.txt", k) for r in range(3)]; g = [corr(G[r], k) for r in G]
    (cw, ew), (cg, eg) = ms(w), ms(g)
    print(f"{k:13s}: water {[round(x, 2) for x in w]} -> {cw:+.2f} +/- {ew:.2f}; gas {[round(x, 2) for x in g]} -> {cg:+.2f} +/- {eg:.2f}; "
          f"DFT/MM ddF = {d + cw - cg:+.2f} +/- {(sd ** 2 + ew ** 2 + eg ** 2) ** .5:.2f}")
