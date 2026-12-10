"""#134 (a') item 2: ML->DFT endpoint free-energy correction to the barrier (TS - R), water vs gas.
dU = E_DFT - E_ML per frame (MACE error on E_vac, plus EMLE error on e_int in water). Run from the repo root."""
import json, csv, subprocess, io, numpy as np
K = 23.06054783061903; beta = 1 / (0.0019872041 * 300)
show = lambda p: subprocess.run(["git", "show", f"aea146b:{p}"], capture_output=True, text=True, check=True).stdout
mw = {r["frame_id"]: float(r["energy_error_eV"]) * K for r in csv.DictReader(io.StringIO(show("results/water_v3/stage_c/mace_frames.csv")))}
W = {}
for x in json.loads(show("results/water_v3/stage_c/emle.json"))["frames"]:
    W.setdefault(int(x["window_id"]), []).append(-(mw[x["frame_id"]] + x["error_eV"] * K))
G = {}
for r in range(4):
    for x in csv.DictReader(io.StringIO(show(f"results/gas_v3/stage_c_r{r}/mace_frames.csv"))):
        G.setdefault((r, int(x["window_id"])), []).append(-float(x["energy_error_eV"]) * K)
c1 = lambda x: np.mean(x)
c2 = lambda x: np.mean(x) - beta / 2 * np.var(x, ddof=1)
corr = lambda D, R, T, f: f(np.concatenate([D[k] for k in T])) - f(np.concatenate([D[k] for k in R]))
Rw, Tw = [57, 58, 59, 60], [20, 21]
rng = np.random.default_rng(0)
for nm, f in (("1st order", c1), ("2nd-order cumulant", c2)):
    cw = corr(W, Rw, Tw, f)
    bw = [corr({k: rng.choice(v, len(v)) for k, v in W.items() if k in Rw + Tw}, Rw, Tw, f) for _ in range(300)]
    gr = [corr(G, [(r, w) for w in Rw], [(r, w) for w in Tw], f) for r in range(4)]
    print(f"{nm}: water dF_corr(TS-R) {cw:+.2f} +/- {np.std(bw):.2f} | gas r0-r3 {np.round(gr, 2).tolist()} "
          f"mean {np.mean(gr):+.2f} +/- {np.std(gr, ddof=1) / 2:.2f} | correction to ddF {cw - np.mean(gr):+.2f}")
