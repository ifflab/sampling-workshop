"""Join split CSR point-charge archives (frame_id, offset, q, pos) into one, in the given order. Usage: join_pc.py out.npz in1.npz in2.npz ..."""
import sys, numpy as np
ids, offs, qs, ps, base = [], [0], [], [], 0
for f in sys.argv[2:]:
    d = np.load(f, allow_pickle=False)
    ids.append(d["frame_id"]); qs.append(d["q"]); ps.append(d["pos"])
    offs.extend((d["offset"][1:] + base).tolist()); base += len(d["q"])
np.savez(sys.argv[1], frame_id=np.concatenate(ids), offset=np.array(offs, dtype=np.int64), q=np.concatenate(qs), pos=np.concatenate(ps))
print(len(np.concatenate(ids)), "frames", base, "sites")
