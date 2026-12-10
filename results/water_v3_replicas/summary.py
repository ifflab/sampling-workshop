"""#133 final table from estimators/*.txt (DFT - ML barrier corrections) and the full-data ML/MM barriers (pmf.py).
Usage: python summary.py  (run in this directory)"""
import re, statistics as st
def corr(name, k):
    t = open(f"estimators/{name}.txt").read()
    m = re.search(rf"barrier DFT/MM {k}\s+\S+ \+/- \S+ \(valid \d+\)\s+minus ML ([-+\w.]+)", t)
    return float(m.group(1))
def ms(v): v = [x for x in v if x == x]; return st.mean(v), (st.stdev(v) / len(v) ** .5 if len(v) > 1 else float("nan")), len(v)
# full-data ML/MM pmf.py barriers (kcal/mol): water 20 ps TS windows (ts_check/), OpenMM gas (data/d_gas_omm_v3/rR/pmf.txt)
ml_w = [25.59, 25.99, 26.68]; ml_g = [26.34, 25.91, 26.58, 28.39]
mw, sw, _ = ms(ml_w); mg, sg, _ = ms(ml_g); dml = mw - mg; sdml = (sw ** 2 + sg ** 2) ** .5
print(f"ML/MM full data: water {mw:.2f} +/- {sw:.2f} (n=3), gas OpenMM {mg:.2f} +/- {sg:.2f} (n=4), ddF {dml:+.2f} +/- {sdml:.2f}")
for k in ("cumulant2", "per-bin exp", "weighted WHAM"):
    cw = ms([corr(f"water_r{r}_merged", k) for r in range(3)]); cg = ms([corr(f"gas_omm_r{r}", k) for r in range(4)])
    d = cw[0] - cg[0]; sd = (cw[1] ** 2 + cg[1] ** 2) ** .5
    print(f"{k:13s}: DFT-ML water {cw[0]:+.2f} +/- {cw[1]:.2f} (n={cw[2]}), gas {cg[0]:+.2f} +/- {cg[1]:.2f} (n={cg[2]}); "
          f"DFT/MM ddF = {dml + d:+.2f} +/- {(sdml ** 2 + sd ** 2) ** .5:.2f}")
