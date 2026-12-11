"""Split a CSR point-charge archive (frame_id, offset, q, pos) into N parts by frame order (rejoin with join_pc.py in order).
Usage: split_pc.py in.npz N out_prefix"""
import sys, numpy as np
d = np.load(sys.argv[1], allow_pickle=False); n = int(sys.argv[2]); F = len(d["frame_id"]); o = d["offset"]
for i in range(n):
    a, b = i * F // n, (i + 1) * F // n
    np.savez(f"{sys.argv[3]}_part{i + 1}of{n}.npz", frame_id=d["frame_id"][a:b], offset=o[a:b + 1] - o[a], q=d["q"][o[a]:o[b]], pos=d["pos"][o[a]:o[b]])
    print(sys.argv[3], i + 1, b - a, "frames", o[b] - o[a], "sites")
