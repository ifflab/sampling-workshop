"""#145: parse ORCA vac.out -> training npz (train/holdout: z, xyz [A], s [bohr], q_core, q_val, alpha [bohr^3], E_vac [Eh])
and emb-test E_vac. q_val = -(MBIS valence population), q_core = q - q_val (same convention as emle ORCAParser)."""
import json, re, numpy as np
Z = {"H": 1, "C": 6, "N": 7, "O": 8}
sel = json.load(open("sel/selection.json"))
def parse(path, mbis):
    t = open(path).read(); assert "ORCA TERMINATED NORMALLY" in t, path
    E = float(re.findall(r"FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)", t)[-1])
    if not mbis: return dict(E=E)
    g = t.split("CARTESIAN COORDINATES (ANGSTROEM)")[1].split("\n\n")[0].strip().split("\n")[1:]
    el = [l.split()[0] for l in g]; xyz = [[float(v) for v in l.split()[1:4]] for l in g]
    b = t.split("MBIS ANALYSIS")[1]
    q = [float(l.split()[2]) for l in re.split(r"CHARGE\s+POPULATION\s+SPIN", b)[1].split("TOTAL")[0].strip().split("\n")]
    vs = [l.split() for l in b.split("WIDTH(A.U.)")[1].strip().split("\n\n")[0].split("\n")]
    pv = np.array([float(v[2]) for v in vs]); s = np.array([float(v[3]) for v in vs])
    rows = t.split("STATIC POLARIZABILITY TENSOR")[1].split("The raw cartesian tensor (atomic units):\n")[1].split("\n")[:3]
    alpha = np.array([[float(x) for x in r.split()] for r in rows])
    q = np.array(q); return dict(E=E, z=[Z[e] for e in el], xyz=xyz, s=s, q_core=q + pv, q_val=-pv, alpha=alpha)
d = lambda kind, e: "qm/%s/%s__%s/vac.out" % (kind, e["id"].rsplit("/", 1)[0].replace("/", "__"), e["id"].rsplit("/", 1)[1])
out = {}
for kind in ("train", "holdout"):
    P = [parse(d(kind, e), True) for e in sel[kind]]
    for k in ("z", "xyz", "s", "q_core", "q_val", "alpha", "E"):
        out[f"{kind}_{k}"] = np.array([p[k] for p in P])
    out[f"{kind}_id"] = np.array([e["id"] for e in sel[kind]]); out[f"{kind}_window"] = np.array([e["window"] for e in sel[kind]])
P = [parse(d("emb_test", e), False) for e in sel["emb_test"]]
out["emb_test_Evac"] = np.array([p["E"] for p in P]); out["emb_test_id"] = np.array([e["id"] for e in sel["emb_test"]])
out["emb_test_region"] = np.array([e["region"] for e in sel["emb_test"]]); out["emb_test_window"] = np.array([e["window"] for e in sel["emb_test"]])
np.savez_compressed("emle145_qm.npz", **out)
a = out["train_alpha"]; iso = np.trace(a, axis1=1, axis2=2) / 3
print("train", out["train_z"].shape, "holdout", out["holdout_z"].shape, "emb_test", len(P))
print("q total |max|", np.abs((out["train_q_core"] + out["train_q_val"]).sum(1)).max(), "alpha_iso mean/sd", iso.mean().round(2), iso.std().round(2),
      "s range", out["train_s"].min().round(3), out["train_s"].max().round(3), "asym alpha max", np.abs(a - a.transpose(0, 2, 1)).max())
