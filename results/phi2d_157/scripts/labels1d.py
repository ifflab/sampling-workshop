"""#166: #148 1D labels (custom water, part-1 set) -> estimators_mbar labels npz, restricted to windows present in the MBAR
input; window = the MBAR label of the 1D run that holds wNN; step = local rc step. Optionally concatenates a 2D labels npz.
Usage: labels1d.py WATER_OPENMM_DIR REPLICA MBAR_INPUT.npz OUT.npz [labels_2d.npz]"""
import glob, os, sys, numpy as np
W, r, mb, out = sys.argv[1:5]
lab = np.load(mb)["labels"].astype(str)
d1 = {int(l.rsplit("/w", 1)[1]): l for l in lab if l.startswith("d1_")}
e = np.load(f"{W}/b2_148/e_r{r}/input_p1.npz")
hdr = {}
for line in open(f"{W}/extract_148/r{r}_p1/frames.extxyz"):
    if "frame_id=" in line:
        kv = dict(t.split("=", 1) for t in line.split() if "=" in t and not t.startswith("Properties"))
        hdr[kv["frame_id"]] = (int(kv["window_id"]), int(kv["part"]), int(kv["step"]))
win, part, step, dE, rc, skip = [], [], [], [], [], 0
for i, f in enumerate(e["frame_id"].astype(str)):
    w, p, g = hdr[f]
    if w not in d1: skip += 1; continue
    run = d1[w].split("/")[0]
    snaps = sorted(glob.glob(f"{W}/{run}/water/w{w:02d}/snapshots/part{p:02d}/step_*"))
    win.append(d1[w]); part.append(p); step.append(g - int(os.path.basename(snaps[0])[5:]))
    dE.append(float(e["dE"][i])); rc.append(float(e["rc"][i]))
print(f"1D: {len(dE)} labels kept, {skip} in windows not in MBAR input")
D = dict(window=np.array(win), part=np.array(part), step=np.array(step), dE=np.array(dE), rc=np.array(rc))
if len(sys.argv) > 5:
    t = np.load(sys.argv[5]); D = {k: np.concatenate([D[k], t[k]]) for k in D}
np.savez(out, **D); print(out, len(D["dE"]), "labels,", len(set(D["window"])), "windows")
