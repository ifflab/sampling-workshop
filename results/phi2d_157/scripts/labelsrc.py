"""#157: gas 1D labels (b2e) -> estimators_mbar labels npz when the 1D run directories are not local (gas r4/r5, #167).
window = the 1D (k_phi = 0) MBAR window wNN; the MBAR sample is found by |rc - rc_label| < 6e-7 (rc is stored to 6 decimals) within that window;
part/step come from its time key (part * 1e7 + local step); exact rc ties are dropped. Usage: labelsrc.py GAS_OPENMM_DIR REPLICA MBAR_INPUT.npz OUT.npz"""
import sys, numpy as np
W, r, mb, out = sys.argv[1:5]
m = np.load(mb); lab = m["labels"].astype(str)
d1 = {int(l.rsplit("/w", 1)[1]): i for i, l in enumerate(lab) if m["k_phi"][i] == 0}
e = np.load(f"{W}/b2e/e_r{r}/input.npz"); hdr = {}
for line in open(f"{W}/extract/r{r}/frames.extxyz"):
    if "frame_id=" in line:
        kv = dict(t.split("=", 1) for t in line.split() if "=" in t and not t.startswith("Properties"))
        hdr[kv["frame_id"]] = int(kv["window_id"])
L = {k: [] for k in ("window", "part", "step", "dE", "rc")}; skip = amb = 0
for i, f in enumerate(e["frame_id"].astype(str)):
    w = hdr[f]
    if w not in d1: skip += 1; continue
    j = np.flatnonzero((m["window"] == d1[w]) & (np.abs(m["rc"] - e["rc"][i]) < 6e-7))
    if len(j) != 1: amb += 1; continue
    t = int(m["time"][j[0]])
    L["window"].append(lab[d1[w]]); L["part"].append(t // 10**7); L["step"].append(t % 10**7)
    L["dE"].append(float(e["dE"][i])); L["rc"].append(float(e["rc"][i]))
np.savez(out, **{k: np.array(v) for k, v in L.items()})
print(f"{out}: kept {len(L['dE'])}, skipped {skip} (window not in input), unmatched/ambiguous {amb}")
