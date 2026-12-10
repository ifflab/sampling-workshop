"""Split a b2_io point-charge sidecar (frame_id, offset, q, pos) by window range into several files of
the same format. Usage: python split_pc.py in.npz OUTPREFIX LO1-HI1 LO2-HI2 ...  (window ids, inclusive)
Self-check: the parts together hold every frame exactly once, with bit-identical q and pos."""
import re
import sys

import numpy as np

d = np.load(sys.argv[1], allow_pickle=False)
ids, off, q, pos = d["frame_id"], d["offset"], d["q"], d["pos"]
win = np.array([int(re.search(r"_w(\d+)_s", str(f)).group(1)) for f in ids])
seen = 0
for rng in sys.argv[3:]:
    lo, hi = map(int, rng.split("-"))
    k = np.flatnonzero((win >= lo) & (win <= hi))
    qs = [q[off[i]:off[i + 1]] for i in k]
    ps = [pos[off[i]:off[i + 1]] for i in k]
    o = np.concatenate([[0], np.cumsum([len(x) for x in qs])]).astype(off.dtype)
    out = f"{sys.argv[2]}_w{lo:02d}-w{hi:02d}.npz"
    np.savez(out, frame_id=ids[k], offset=o, q=np.concatenate(qs), pos=np.concatenate(ps))
    r = np.load(out, allow_pickle=False)
    for j, i in enumerate(k):
        assert r["frame_id"][j] == ids[i]
        assert np.array_equal(r["q"][r["offset"][j]:r["offset"][j + 1]], q[off[i]:off[i + 1]])
        assert np.array_equal(r["pos"][r["offset"][j]:r["offset"][j + 1]], pos[off[i]:off[i + 1]])
    seen += len(k)
    print(out, len(k), "frames")
assert seen == len(ids), (seen, len(ids))
print("all", len(ids), "frames in exactly one part; q/pos bit-identical")
