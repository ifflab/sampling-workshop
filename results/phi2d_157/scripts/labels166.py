"""#166: stage E inputs of the 2D water frames -> labels npz for scripts/estimators_mbar.py.
window = mbar_inputs label (<run_id>/water/wNN), part, step = LOCAL rc step (global snapshot step - first snapshot
step of that part, as mbar_inputs), dE, rc. Usage: labels166.py WATER_OPENMM_DIR REPLICA OUT.npz"""
import glob, os, re, sys, numpy as np
W, r, out = sys.argv[1], sys.argv[2], sys.argv[3]
win, part, step, dE, rc, fid = [], [], [], [], [], []
for e in sorted(glob.glob(f"{W}/b2_166/e/d2_water_omm_v3c_r{r}_phi*/input.npz")):
    run = os.path.basename(os.path.dirname(e)); d = np.load(e)
    hdr = {}
    for line in open(f"{W}/extract_166/{run}/frames.extxyz"):
        if "frame_id=" in line:
            kv = dict(t.split("=", 1) for t in line.split() if "=" in t and not t.startswith("Properties"))
            hdr[kv["frame_id"]] = (int(kv["window_id"]), int(kv["part"]), int(kv["step"]))
    for i, f in enumerate(d["frame_id"].astype(str)):
        w, p, g = hdr[f]
        snaps = sorted(glob.glob(f"{W}/{run}/water/w{w:02d}/snapshots/part{p:02d}/step_*"))
        start = int(os.path.basename(snaps[0])[5:])
        win.append(f"{run}/water/w{w:02d}"); part.append(p); step.append(g - start)
        dE.append(float(d["dE"][i])); rc.append(float(d["rc"][i])); fid.append(f)
np.savez(out, window=np.array(win), part=np.array(part), step=np.array(step), dE=np.array(dE), rc=np.array(rc), frame_id=np.array(fid))
print(out, len(dE), "labels;", len(set(win)), "windows; local step range", min(step), max(step))
