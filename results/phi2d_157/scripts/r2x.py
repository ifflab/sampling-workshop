"""#157 water r2 (inputs from #167): (1) drop 1D w11-w14 samples from water_r2_v3.npz -> water_r2_v3x.npz (windows reindexed);
(2) #148 r2 part-1 labels -> estimators_mbar labels npz (1D base/ext windows only; part 1 so local step = global step).
Usage: r2x.py MBAR157_DIR B2_148_E_R2_DIR EXTRACT_148_R2_P1_DIR"""
import sys, numpy as np
M, E, X = sys.argv[1:4]
d = dict(np.load(f"{M}/water_r2_v3.npz")); lab = d["labels"].astype(str)
drop = {i for i, l in enumerate(lab) if l.split("/")[0].endswith("_base") and int(l.rsplit("/w", 1)[1]) in (11, 12, 13, 14)}
keepw = np.array([i for i in range(len(lab)) if i not in drop]); new = -np.ones(len(lab), int); new[keepw] = np.arange(len(keepw))
s = np.isin(d["window"], keepw)
out = {k: d[k][s] for k in ("rc", "phi", "time")}; out["window"] = new[d["window"][s]]
for k in ("centers", "kappas", "phi_centers", "k_phi", "labels"): out[k] = d[k][keepw]
out["temperature"] = d["temperature"]
assert all(np.ndim(d[k]) == 1 and len(d[k]) == len(lab) for k in ("centers", "kappas", "phi_centers", "k_phi"))
np.savez(f"{M}/water_r2_v3x.npz", **out)
print(f"dropped windows {[lab[i] for i in sorted(drop)]}; samples {len(d['rc'])} -> {s.sum()}")
d1 = {int(l.rsplit("/w", 1)[1]): l for l in out["labels"].astype(str) if l.split("/")[0].endswith(("_base", "_ext"))}
e = np.load(f"{E}/input_p1.npz"); hdr = {}
for line in open(f"{X}/frames.extxyz"):
    if "frame_id=" in line:
        kv = dict(t.split("=", 1) for t in line.split() if "=" in t and not t.startswith("Properties"))
        hdr[kv["frame_id"]] = (int(kv["window_id"]), int(kv["part"]), int(kv["step"]))
L = {k: [] for k in ("window", "part", "step", "dE", "rc")}; skip = 0
for i, f in enumerate(e["frame_id"].astype(str)):
    w, p, g = hdr[f]; assert p == 1
    if w not in d1: skip += 1; continue
    L["window"].append(d1[w]); L["part"].append(p); L["step"].append(g); L["dE"].append(float(e["dE"][i])); L["rc"].append(float(e["rc"][i]))
np.savez(f"{M}/../mbar166/labelsx_r2.npz", **{k: np.array(v) for k, v in L.items()})
print(f"labels kept {len(L['dE'])}, skipped {skip} (windows not in v3x)")
