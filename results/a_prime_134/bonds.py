# #134 (a') solute bond/angle means (SD), water vs gas, at R (w57-60) and TS (w20-21). Same inputs as endpoints.py
import numpy as np
from ase.io import read
# atom order (1-based) C1 C2 O3 C4 C5 C6; 0-based below
B={'C1=C2':(0,1),'C2-O3':(1,2),'O3-C4':(2,3),'C4-C5':(3,4),'C5=C6':(4,5),'C1..C6':(0,5)}
A={'C1-C2-O3':(0,1,2),'C2-O3-C4':(1,2,3),'O3-C4-C5':(2,3,4),'C4-C5-C6':(3,4,5)}
def stats(files,wins):
    v={k:[] for k in list(B)+list(A)}
    for fn in files:
        for a in read(fn,':'):
            if a.info['window_id'] not in wins: continue
            p=a.positions[:6]
            for k,(i,j) in B.items(): v[k].append(np.linalg.norm(p[i]-p[j]))
            for k,(i,j,l) in A.items(): v[k].append(a.get_angle(i,j,l))
    return {k:(np.mean(x),np.std(x)) for k,x in v.items()}
for nm,w in (('R',[57,58,59,60]),('TS',[20,21])):
    sw=stats(['water.extxyz'],w); sg=stats([f'gas_r{r}.extxyz' for r in range(4)],w)
    print(nm)
    for k in sw: print(f"  {k:10s} water {sw[k][0]:7.3f} ({sw[k][1]:.3f})  gas {sg[k][0]:7.3f} ({sg[k][1]:.3f})  d {sw[k][0]-sg[k][0]:+.3f}")
