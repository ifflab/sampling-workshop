#!/usr/bin/env python3
"""Stage B2: write ORCA r2SCAN-3c single-point inputs for sampled frames (proposal #9).

Input
    frames.extxyz   solute frames from stage B1. Per-frame fields: frame_id, source_id,
                    window_id, rc (A), phase (gas|water); optional selected (0/1, default 1).
    frames_pc.npz   (water frames only, optional) point charges per frame, see b2_io.save_pc.

Output (in --outdir)
    <frame_id>/<version>/vac.inp       vacuum single point (energy + gradient)
    <frame_id>/<version>/emb.inp, emb.pc   water frames: same, in the field of the point charges
                                       <version> = first 12 hex digits of a hash of all inputs of the
                                       frame. If any input changes (e.g. other charges), the frame gets
                                       a NEW folder, so results of earlier inputs can never be paired
                                       with the new ones. Old folders are left in place.
    manifest.json                      frame_id, source_id, window_id, rc, phase, selected,
                                       sha256 of every input file, status
    jobs.txt                           inputs still to run (relative paths), one per line

Run each input from its own directory, e.g.  cd <frame_id>/<version> && orca vac.inp > vac.out
The ORCA keyword line should be the one used for the stage A optimisations, so the labels
share the reference level: pass --keywords-from system/orca/<file>.inp. Opt/Freq-type
keywords are dropped and EnGrad is added. The keywords must contain r2SCAN-3c and must not
contain DoEQ (point-charge self-interaction would change the embedding energy); anything
else is rejected, because the data are stamped with the r2SCAN-3c reference level.

Re-running is safe: frames already marked "done" in an existing manifest with unchanged
inputs, the same job folder and all outputs present are kept and left out of jobs.txt; anything
else (including jobs made by an older layout) is queued again. Only relative paths are written.
Requires numpy only.
"""

import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b2_io  # noqa: E402

DEFAULT_KEYWORDS = "r2SCAN-3c EnGrad"
DROP = {"opt", "tightopt", "verytightopt", "looseopt", "optts", "freq", "numfreq", "anfreq",
        "engrad", "sp"}


def strip_comment(line):
    """ORCA treats everything after '#' on a line as a comment."""
    return line.split("#", 1)[0]


def engrad_keywords(bang_lines):
    """Turn the '!' line(s) of an optimisation input into single-point-with-gradient keywords.
    Comments are removed first, so EnGrad is never appended inside one."""
    toks = []
    for line in bang_lines:
        toks += strip_comment(line).lstrip().lstrip("!").split()
    keep = [t for t in toks if t.lower() not in DROP]
    return " ".join(keep + ["EnGrad"])


def validate_keywords(keywords):
    """Reject settings that would not give the r2SCAN-3c reference labels. Only the active
    tokens count (comments after '#' are ignored). Returns the keywords without comments."""
    clean = strip_comment(keywords).strip()
    toks = {t.lower() for t in clean.split()}
    if "r2scan-3c" not in toks:
        raise ValueError(f"keywords must contain r2SCAN-3c (outside comments), got: {keywords!r}")
    if "engrad" not in toks:
        raise ValueError("keywords must contain EnGrad: the labels need the gradient")
    if "doeq" in toks:
        raise ValueError("DoEQ (charge-charge interaction) is not allowed: the embedding labels "
                         "are QM-charge interaction only")
    return clean


def keywords_from_file(path):
    with open(path) as fh:
        bangs = [ln.strip() for ln in fh if ln.strip().startswith("!")]
    if not bangs:
        raise ValueError(f"no '!' keyword line in {path}")
    return engrad_keywords(bangs)


def orca_input(keywords, symbols, pos, nprocs=1, charge=0, mult=1, pc_name=None):
    lines = [f"! {keywords}"]
    if nprocs > 1:
        lines.append(f"%pal nprocs {nprocs} end")
    if pc_name:
        lines.append(f'%pointcharges "{pc_name}"')
    lines.append(f"* xyz {charge} {mult}")
    for symbol, (x, y, z) in zip(symbols, pos):
        lines.append(symbol + " " + " ".join(map(b2_io.format_float, (x, y, z))))
    lines.append("*")
    return "\n".join(lines) + "\n"


def pc_file_text(q, pos):
    """ORCA point-charge file: number of charges, then 'q x y z' (A) per line."""
    lines = [str(len(q))]
    for charge, (x, y, z) in zip(q, pos):
        lines.append(" ".join(map(b2_io.format_float, (charge, x, y, z))))
    return "\n".join(lines) + "\n"


def sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def outputs_present(jobdir, phase):
    names = ["vac.out", "vac.engrad"] + (["emb.out", "emb.engrad"] if phase == "water" else [])
    return all(os.path.exists(os.path.join(jobdir, n)) for n in names)


def build(frames, pcs, outdir, keywords, nprocs=1, charge=0, mult=1):
    """Write inputs, manifest and jobs list. Returns the manifest dict."""
    keywords = validate_keywords(keywords)
    manifest_path = os.path.join(outdir, "manifest.json")
    previous = {}
    if os.path.exists(manifest_path):
        with open(manifest_path) as fh:
            previous = {e["frame_id"]: e for e in json.load(fh)["frames"]}

    entries, jobs, seen = [], [], set()
    for fr in frames:
        info = fr["info"]
        for key in ("frame_id", "source_id", "window_id", "rc", "phase"):
            if key not in info:
                raise ValueError(f"frame without '{key}' (frame_id={info.get('frame_id')})")
        fid = b2_io.check_id(info["frame_id"])
        b2_io.check_label(info["source_id"], "source_id")
        if fid in seen:
            raise ValueError(f"duplicate frame_id {fid}")
        seen.add(fid)
        phase = str(info["phase"])
        if phase not in ("gas", "water"):
            raise ValueError(f"{fid}: phase must be 'gas' or 'water', got {phase!r}")
        entry = {"frame_id": fid, "source_id": str(info["source_id"]),
                 "window_id": int(info["window_id"]), "rc": float(info["rc"]),
                 "phase": phase, "selected": int(info.get("selected", 1)), "inputs": {}}
        if not entry["selected"]:
            entry["status"] = "not_selected"
            entries.append(entry)
            continue

        texts = {"vac.inp": orca_input(keywords, fr["symbols"], fr["pos"], nprocs, charge, mult)}
        if phase == "water":
            if fid not in pcs:
                raise ValueError(f"{fid}: water frame without point charges in the sidecar")
            q, pos = pcs[fid]
            texts["emb.pc"] = pc_file_text(q, pos)
            texts["emb.inp"] = orca_input(keywords, fr["symbols"], fr["pos"], nprocs, charge, mult,
                                          pc_name="emb.pc")
        hashes = {name: sha256(text) for name, text in texts.items()}
        version = sha256(json.dumps(hashes, sort_keys=True))[:12]
        entry["jobdir"] = f"{fid}/{version}"
        jobdir = os.path.join(outdir, fid, version)
        os.makedirs(jobdir, exist_ok=True)
        for name, text in texts.items():
            path = os.path.join(jobdir, name)
            if os.path.exists(path):
                with open(path) as fh:
                    if fh.read() != text:   # never restore a hand-edited input over its results
                        raise ValueError(f"{fid}/{version}/{name} was changed by hand; "
                                         "move that folder away before regenerating")
                continue
            with open(path, "w") as fh:
                fh.write(text)
        entry["inputs"] = hashes

        old = previous.get(fid)
        # "done" is kept only for the same versioned folder with its outputs on disk; a job from
        # an older layout (no jobdir) or with missing outputs is queued again.
        if (old and old.get("status") == "done" and old.get("inputs") == entry["inputs"]
                and old.get("jobdir") == entry["jobdir"] and outputs_present(jobdir, phase)):
            entry["status"] = "done"
        else:
            entry["status"] = "pending"
            jobs += [f"{entry['jobdir']}/{n}" for n in sorted(texts) if n.endswith(".inp")]
        entries.append(entry)

    manifest = {"level": b2_io.LEVEL, "keywords": keywords, "frames": entries}
    with open(manifest_path, "w") as fh:
        json.dump(manifest, fh, indent=1, sort_keys=True)
    with open(os.path.join(outdir, "jobs.txt"), "w") as fh:
        fh.write("".join(j + "\n" for j in jobs))
    return manifest


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Write ORCA single-point inputs for sampled frames.")
    p.add_argument("frames", help="frames.extxyz from stage B1")
    p.add_argument("--pc", help="point-charge sidecar (.npz) for water frames")
    p.add_argument("--outdir", required=True)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--keywords", default=DEFAULT_KEYWORDS, help=f"default: {DEFAULT_KEYWORDS}")
    g.add_argument("--keywords-from", help="stage A ORCA input to take the '!' line from")
    p.add_argument("--nprocs", type=int, default=1)
    p.add_argument("--charge", type=int, default=0)
    p.add_argument("--mult", type=int, default=1)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    keywords = keywords_from_file(a.keywords_from) if a.keywords_from else a.keywords
    keywords = validate_keywords(keywords)
    frames = b2_io.read_extxyz(a.frames)
    pcs = b2_io.load_pc(a.pc) if a.pc else {}
    os.makedirs(a.outdir, exist_ok=True)
    m = build(frames, pcs, a.outdir, keywords, a.nprocs, a.charge, a.mult)
    n_pend = sum(e["status"] == "pending" for e in m["frames"])
    print(f"{len(m['frames'])} frames, {n_pend} pending; keywords: {keywords}")


if __name__ == "__main__":
    sys.exit(main())
