"""#145: pick EMLE training geometries (solute only) and embedding-test frames from labelled water frames (B2 emb.inp).
Training: 400 by farthest-point sampling on inverse interatomic distances, >=100 from w17-w25; 20% hold-out stratified by region.
Test: 200 water frames (with point charges) not used in training, 50 each from R (w57-60), TS (w19-23), P (w40-43), other.
Usage: select_geoms.py OUT_DIR WORKDIR... ; frame id = <workdir tag>/<frame dir>."""
import sys, os, re, glob, json, numpy as np
out, dirs = sys.argv[1], sys.argv[2:]
rng = np.random.default_rng(145)
ids, wins, X, Z = [], [], [], None
for wd in dirs:
    tag = "/".join(wd.rstrip("/").split("/")[-2:])
    for f in sorted(glob.glob(f"{wd}/*/*/emb.inp")):
        fr = f.split("/")[-3]
        m = re.search(r"_w(\d+)_s\d+$", fr)
        if not m or not os.path.exists(f.replace("emb.inp", "emb.engrad")): continue
        L = open(f).read().split("* xyz 0 1\n")[1].split("\n*")[0].split("\n")
        el = [l.split()[0] for l in L]; xyz = np.array([[float(v) for v in l.split()[1:4]] for l in L])
        if Z is None: Z = el
        assert el == Z, f
        ids.append(f"{tag}/{fr}"); wins.append(int(m.group(1))); X.append(xyz)
X = np.array(X); wins = np.array(wins); n = len(ids)
iu = np.triu_indices(len(Z), 1)
D = np.array([1 / np.linalg.norm(x[:, None] - x[None], axis=-1)[iu] for x in X])
def fps(cand, k, seed_set):
    sel = list(seed_set); d = np.full(len(D), np.inf)
    for s in sel: d = np.minimum(d, np.linalg.norm(D - D[s], axis=1))
    if not sel:
        s = int(rng.choice(cand)); sel.append(s); d = np.minimum(d, np.linalg.norm(D - D[s], axis=1))
    mask = np.zeros(len(D), bool); mask[cand] = True
    while len(sel) < len(seed_set) + k:
        s = int(np.argmax(np.where(mask, d, -1))); sel.append(s); d = np.minimum(d, np.linalg.norm(D - D[s], axis=1))
    return sel
ts = np.flatnonzero((wins >= 17) & (wins <= 25)); rest = np.flatnonzero((wins < 17) | (wins > 25))
sel = fps(ts, 100, []); sel = fps(rest, 300, sel)
assert len(set(sel)) == 400
region = lambda w: "TS" if 17 <= w <= 25 else ("R" if w >= 46 else ("P" if w >= 26 else "mid"))
train, hold = [], []
for r in ("TS", "R", "P", "mid"):
    g = [s for s in sel if region(wins[s]) == r]; rng.shuffle(g); k = round(0.2 * len(g)); hold += g[:k]; train += g[k:]
used = set(sel); test = []
for name, lo, hi in (("R", 57, 60), ("TS", 19, 23), ("P", 40, 43)):
    c = [i for i in range(n) if lo <= wins[i] <= hi and i not in used]; test += [(name, i) for i in rng.choice(c, 50, replace=False)]
c = [i for i in range(n) if i not in used and not (57 <= wins[i] <= 60 or 19 <= wins[i] <= 23 or 40 <= wins[i] <= 43)]
test += [("other", i) for i in rng.choice(c, 50, replace=False)]
os.makedirs(out, exist_ok=True)
json.dump({"elements": Z, "n_pool": n,
           "train": [{"id": ids[i], "window": int(wins[i])} for i in sorted(train)],
           "holdout": [{"id": ids[i], "window": int(wins[i])} for i in sorted(hold)],
           "emb_test": [{"id": ids[i], "window": int(wins[i]), "region": r} for r, i in test]}, open(f"{out}/selection.json", "w"), indent=0)
for nm, S in (("train", train), ("holdout", hold)):
    with open(f"{out}/{nm}.xyz", "w") as fh:
        for i in sorted(S):
            fh.write(f"{len(Z)}\nid={ids[i]} window={wins[i]}\n" + "".join(f"{e} {a:.6f} {b:.6f} {c_:.6f}\n" for e, (a, b, c_) in zip(Z, X[i])))
print(f"pool {n}; train {len(train)} holdout {len(hold)}; TS share {sum(17 <= wins[s] <= 25 for s in sel)}/400; emb_test {len(test)}")
