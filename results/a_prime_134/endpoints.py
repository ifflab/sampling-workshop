# #134 (a') R (w57-60) / TS (w20-21) means + window-to-window e_int roughness. Run in a dir with water.extxyz, gas_r{0..3}.extxyz
import numpy as np, sys
from ase.io import read
H=627.509474/27.211386245988
def grab(fn,wins,key):
    return np.array([a.info[key]*H for a in read(fn,':') if a.info['window_id'] in wins])
R=[57,58,59,60]; T=[20,21]
for name,wins in (("R w57-60",R),("TS w20-21",T)):
    ei=grab('water.extxyz',wins,'e_int'); ew=grab('water.extxyz',wins,'energy_vac')
    eg=np.concatenate([grab(f'gas_r{r}.extxyz',wins,'energy_vac') for r in range(4)])
    print(name, f"e_int {ei.mean():.2f}±{ei.std(ddof=1)/len(ei)**.5:.2f}  Evac w-g {ew.mean()-eg.mean():.2f}±{np.hypot(ew.std(ddof=1)/len(ew)**.5, eg.std(ddof=1)/len(eg)**.5):.2f}  n {len(ei)} {len(eg)}")
# window-to-window roughness of e_int in base windows (w00-w16): sd of first differences vs expected from SE
import collections
d=collections.defaultdict(list)
for a in read('water.extxyz',':'): d[a.info['window_id']].append(a.info['e_int']*H)
w=list(range(0,17)); m=np.array([np.mean(d[i]) for i in w]); se=np.array([np.std(d[i],ddof=1)/len(d[i])**.5 for i in w])
diff=np.diff(m); print("w00-16 e_int neighbour diffs sd", diff.std(ddof=1).round(2), "expected from SE", np.sqrt((se[1:]**2+se[:-1]**2).mean()).round(2))
