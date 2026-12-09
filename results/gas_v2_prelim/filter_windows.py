"""Copy an extxyz, dropping every frame whose window_id is in EXCLUDE (frames kept byte-for-byte).
Usage: python filter_windows.py IN.extxyz OUT.extxyz W [W ...]"""
import re
import sys

src, dst, exclude = sys.argv[1], sys.argv[2], {int(w) for w in sys.argv[3:]}
lines = open(src).read().splitlines(keepends=True)
kept = dropped = i = 0
with open(dst, "w") as out:
    while i < len(lines):
        n = int(lines[i])
        block = lines[i:i + n + 2]
        w = int(re.search(r"\bwindow_id=(\d+)", block[1]).group(1))
        if w in exclude:
            dropped += 1
        else:
            out.writelines(block)
            kept += 1
        i += n + 2
assert i == len(lines)
print(f"{src}: kept {kept}, dropped {dropped} (windows {sorted(exclude)})")
