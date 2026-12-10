"""#145: ORCA inputs. train/holdout: gas SP + MBIS + polarizability. emb_test: gas SP (E_vac) at the geometry of the existing emb.inp."""
import json, os, sys, glob
B = sys.argv[1]; sel = json.load(open("sel/selection.json")); n = 0
for kind in ("train", "holdout", "emb_test"):
    for e in sel[kind]:
        tag, fr = e["id"].rsplit("/", 1)
        src = glob.glob(f"{B}/{tag}/{fr}/*/emb.inp")[0]
        geo = open(src).read().split("* xyz 0 1\n")[1].split("\n*")[0]
        key, polar = ("MBIS", "%elprop Polar 1 end\n") if kind != "emb_test" else ("", "")
        d = f"qm/{kind}/{tag.replace('/', '__')}__{fr}"; os.makedirs(d, exist_ok=True)
        open(f"{d}/vac.inp", "w").write(f"! r2SCAN-3c TightSCF {key}\n%pal nprocs 4 end\n{polar}* xyz 0 1\n{geo}\n*\n")
        open(f"{d}/src", "w").write(os.path.dirname(src) + "\n"); n += 1
print(n)
