# #134 (a') per-window DFT <E_vac> water - gas and <e_int> (r2SCAN-3c labels). Args: water.extxyz gas_r*.extxyz
import sys, numpy as np
from collections import defaultdict
from ase.io import read
H=627.509474/27.211386245988  # eV -> kcal/mol
def load(fn):
    out=defaultdict(list)
    for a in read(fn, ':'):
        i=a.info; e=i['energy_vac']*H
        ei=i.get('e_int'); ei=None if ei is None else ei*H
        out[i['window_id']].append((i['rc'],e,ei))
    return out
W=load(sys.argv[1]); G=defaultdict(list)
for f in sys.argv[2:]:
    for k,v in load(f).items(): G[k]+=v
def ms(x): x=np.array(x); return x.mean(), x.std(ddof=1)/np.sqrt(len(x)), len(x)
print("win  rc_w   rc_g   n_w n_g  <Evac>w-<Evac>g (kcal)    <e_int>w")
for w in sorted(set(W)&set(G)):
    ew=ms([e for _,e,_ in W[w]]); eg=ms([e for _,e,_ in G[w]]); ei=ms([x for *_,x in W[w]])
    print(f"w{w:02d} {np.mean([r for r,*_ in W[w]]):6.2f} {np.mean([r for r,*_ in G[w]]):6.2f} {ew[2]:4d} {eg[2]:4d}  {ew[0]-eg[0]:7.2f} ± {np.hypot(ew[1],eg[1]):.2f}   {ei[0]:8.2f} ± {ei[1]:.2f}")
