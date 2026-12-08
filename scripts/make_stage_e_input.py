#!/usr/bin/env python3
"""Build the input .npz of pmf.py / reweight.py from B2 labels and ML/MM predictions.

For frames sampled by ML/MM in umbrella window i, everything identical on the DFT/MM
and ML/MM side cancels (MM-MM, GAFF2 Lennard-Jones, same solute geometry), so

    dE = [E_vac(r2SCAN-3c) - E_vac(MACE)] + [e_int(r2SCAN-3c) - e_int(EMLE)]

Gas phase: only the first bracket. Water: both brackets, with e_int = energy_emb -
energy_vac from B2 and e_int(EMLE) the EMLE embedding energy of the same frame.
The second bracket only cancels if both sides used the same MM point charges, so the
number of charges in the B2 sidecar must equal the one EMLE used (column n_pc).

Inputs
  labels   B2 output data/<name>.extxyz (eV; one phase per file)
  --mace-csv / --emle-json  the stage C outputs (c_mace_eval.py, c_emle.py) read directly; they
           carry the reference energies they were evaluated against, which are compared with the
           labels (same frame, 1e-5 eV).
  --ml     CSV (or .npz) with columns  frame_id, e_vac_mace [, e_int_emle, n_pc, rc]  in eV.
           e_int_emle and n_pc are required for water frames. rc, if given, is compared
           with the label's rc (must agree to 1e-3 A).
  --pc     B2 point-charge sidecar (default: <labels without .extxyz>_pc.npz), water only
Window centres/force constant: --rc-json system/rc.json (stage A: umbrella.centers,
umbrella.force_constant.k_harmonic, umbrella.temperature_K; the temperature is stored in the .npz and
used by pmf.py/reweight.py unless --temperature is given), or --centers LO HI N and --kappa K
(kcal/mol/A^2, E = 0.5 k (x - x0)^2). window_id of the labels must be the index into the centres.

Output .npz (numpy only, no pickles): rc, window, centers, kappas, dE (kcal/mol), frame_id,
phase, level, selection, pc_check, n_per_window.

--ensemble production --run-id ID declares that the frames were sampled by the stage D ML/MM
run ID; it is refused for a stage B1 source_id (DFTB2/MM, a different Hamiltonian) and when a
frame lacks snapshot_sha256 (see snapshot_digest(): ordered atoms/coordinates and, for water,
MM charges/coordinates). Anything else must be --ensemble diagnostic and is marked as such.
A snapshot_sha256 column, when present, is verified in both modes.

The reweighting is unbiased only if the labelled frames are a random subset of each window;
declare it with --selection random|uncertainty|unknown (default unknown, with a warning).
"""

import argparse
import csv
import hashlib
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b2_io  # noqa: E402

HARTREE_TO_EV = b2_io.HARTREE_TO_EV
EV_TO_KCAL = 23.06054801  # 96.485332123 kJ/mol per eV / 4.184 kJ/kcal (CODATA 2018)
RC_TOL = 1e-3  # A
REF_TOL = 1e-5  # eV, reference energies in the ML table vs the labels
WINDOW_DRIFT_WARN = 0.2  # A between a window's mean rc and its centre


PRODUCTION_REJECT_PREFIXES = ("b1",)  # source_id prefixes of stage B1 (DFTB2/MM seed) sampling
DIGEST_DECIMALS = 8


class InputError(ValueError):
    pass


def snapshot_digest(numbers, pos, q=None, site_pos=None):
    """sha256 of one frame: ordered solute atomic numbers and coordinates (A) and, for water
    frames, the ordered MM site charges (e) and coordinates (A).

    Serialisation (so stage C and B2 can reproduce it): little-endian int64 atomic numbers, then
    float64 values rounded to 8 decimals in C order for pos, q, site_pos, concatenated.
    """
    h = hashlib.sha256()
    h.update(np.asarray(numbers, "<i8").tobytes())
    for a in (pos, q, site_pos):
        if a is not None:
            h.update(np.round(np.asarray(a, float), DIGEST_DECIMALS).astype("<f8").tobytes())
    return h.hexdigest()


ANGSTROM = {"a", "angstrom", "angstroms", "ang"}
KCAL_PER_MOL_A2 = {"kcal/(mol*a^2)", "kcal/mol/a^2", "kcal/(mol*angstrom^2)", "kcal/mol/angstrom^2",
                   "kcal*mol^-1*a^-2", "kcal/(mol*a**2)", "kcal/mol/a**2"}


def _norm_unit(u):
    return "".join(str(u).lower().split()).replace("å", "a").replace("\u00c5", "a")


def read_rc_json(path, phase=None):
    """Window centres, force constant and temperature from stage A's system/rc.json.

    Reads umbrella.centers (A), umbrella.force_constant.k_harmonic (kcal/mol/A^2, E = 0.5 k (x - x0)^2)
    and umbrella.temperature_K. k_amber (E = k (x - x0)^2) must equal k_harmonic / 2 if given, so the
    two conventions cannot be mixed up silently. Returns (centers, k_harmonic, temperature_K).

    phase=None returns the base grid (window ids 0..n-1). With phase="gas" or "water" and an
    umbrella.extension block (proposal #76) the centres are indexed by GLOBAL window id: the base grid
    followed by the extension ids listed for that phase (contiguous from n, same force constant,
    k_harmonic == 2 * k_amber, no repeated centre).
    """
    import json
    with open(path) as fh:
        d = json.load(fh)
    try:
        um = d["umbrella"]
        centers = np.asarray(um["centers"], float)
        fc = um["force_constant"]
        k = float(fc["k_harmonic"])
        temperature = float(um["temperature_K"])
    except (KeyError, TypeError, ValueError) as exc:
        raise InputError(f"{os.path.basename(path)}: cannot read umbrella.centers / force_constant.k_harmonic /"
                         f" temperature_K ({exc!r})")
    if not (np.isfinite(temperature) and temperature > 0):
        raise InputError(f"rc.json: umbrella.temperature_K = {temperature} is not finite and positive")
    rcd = d.get("rc_definition")
    unit_decl = [d.get("units"), d.get("rc_units"), rcd.get("units") if isinstance(rcd, dict) else None,
                 um.get("units"), um.get("centers_units")]
    for u in unit_decl:
        if u is not None and _norm_unit(u) not in ANGSTROM:
            raise InputError(f"rc.json: coordinate units {u!r} are not Angstrom")
    if fc.get("units") is not None and _norm_unit(fc["units"]) not in KCAL_PER_MOL_A2:
        raise InputError(f"rc.json: force-constant units {fc['units']!r} are not kcal/(mol*A^2)")
    if centers.ndim != 1 or len(centers) < 2 or not np.isfinite(centers).all():
        raise InputError("rc.json: umbrella.centers must be a finite list of at least two values")
    if not np.isfinite(k) or k <= 0:
        raise InputError("rc.json: k_harmonic must be positive")
    if fc.get("k_amber") is not None and abs(float(fc["k_amber"]) - 0.5 * k) > 1e-9 * max(1.0, k):
        raise InputError(f"rc.json: k_amber ({fc['k_amber']}) is not k_harmonic/2 ({0.5 * k}): "
                         "conventions are inconsistent")
    if "0.5" not in str(fc.get("harmonic_formula", "0.5")):
        raise InputError("rc.json: harmonic_formula does not contain the factor 0.5")
    if phase is not None:
        if phase not in ("gas", "water"):
            raise InputError(f"unknown phase {phase!r}")
        centers = _extend_centers(um.get("extension"), centers, k, phase)
    return centers, k, temperature


def _extend_centers(ext, base, k, phase):
    """Base centres plus the umbrella.extension centres of `phase`, indexed by global window id."""
    if ext is None:
        return base
    nb = len(base)
    try:
        ids = [int(i) for i in ext["window_ids"]]
        cen = [float(c) for c in ext["centers"]]
        ka, kh = float(ext["k_amber"]), float(ext["k_harmonic"])
        phase_ids = ext["phases"].get(phase)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise InputError(f"rc.json: umbrella.extension is malformed ({exc!r})")
    if len(ids) != len(cen) or not np.isfinite(cen).all() or ids != list(range(nb, nb + len(ids))):
        raise InputError(f"rc.json: umbrella.extension needs window_ids contiguous from {nb} and one finite "
                         "centre per id")
    if not (np.isfinite(ka) and np.isfinite(kh) and ka > 0) or abs(kh - 2.0 * ka) > 1e-9 * kh:
        raise InputError("rc.json: umbrella.extension needs k_harmonic == 2 * k_amber")
    if abs(kh - k) > 1e-9 * k:
        raise InputError(f"rc.json: umbrella.extension k_harmonic {kh} differs from the base grid ({k}); "
                         "one force constant per input is required")
    if len(set(np.round(np.concatenate([base, cen]), 9))) != nb + len(cen):
        raise InputError("rc.json: umbrella.extension repeats a base or extension centre")
    if phase_ids is None:
        return base
    phase_ids = sorted(int(i) for i in phase_ids)
    if phase_ids != list(range(nb, nb + len(phase_ids))) or any(i not in ids for i in phase_ids):
        raise InputError(f"rc.json: umbrella.extension.phases.{phase} must be a dense id range starting at {nb}")
    return np.concatenate([base, np.asarray(cen)[: len(phase_ids)]])


def read_ml_table(path):
    """Returns {frame_id: {column: value}} from a CSV or .npz table."""
    if path.endswith(".npz"):
        d = np.load(path, allow_pickle=False)
        cols = {k: d[k] for k in d.files}
        ids = [str(f) for f in cols["frame_id"]]
        if len(set(ids)) != len(ids):
            raise InputError("duplicate frame_id in the ML table")
        return {f: {k: (v[i].item() if hasattr(v[i], "item") else v[i])
                    for k, v in cols.items() if k != "frame_id"} for i, f in enumerate(ids)}
    table = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            fid = row.pop("frame_id")
            if fid in table:
                raise InputError(f"duplicate frame_id {fid} in the ML table")
            table[fid] = {k: ((v if k in ("snapshot_sha256", "mace_model_sha256") else float(v)) if v not in ("", None) else None)
                          for k, v in row.items()}
    return table


def read_mace_csv(path):
    """Stage C `mace_frames.csv` (c_mace_eval.py) -> ML-table rows.

    predicted_energy_eV -> e_vac_mace; reference_energy_eV -> ref_e_vac (same-frame check);
    rc_A -> rc.
    """
    table = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            fid = row["frame_id"]
            if fid in table:
                raise InputError(f"duplicate frame_id {fid} in {os.path.basename(path)}")
            table[fid] = {"e_vac_mace": float(row["predicted_energy_eV"]),
                          "ref_e_vac": float(row["reference_energy_eV"]),
                          "rc": float(row["rc_A"])}
            if row.get("snapshot_sha256"):
                table[fid]["snapshot_sha256"] = row["snapshot_sha256"]
            if row.get("mace_model_sha256"):
                table[fid]["mace_model_sha256"] = row["mace_model_sha256"]
    return table


def read_emle_json(path):
    """Stage C EMLE report (c_emle.py) -> ML-table rows for water frames.

    predicted_eV (static + induced) -> e_int_emle; reference_eV -> ref_e_int (same-frame check);
    n_mm_sites -> n_pc; rc_A -> rc.
    """
    import json
    with open(path) as fh:
        report = json.load(fh)
    table = {}
    for row in report["frames"]:
        fid = str(row["frame_id"])
        if fid in table:
            raise InputError(f"duplicate frame_id {fid} in {os.path.basename(path)}")
        table[fid] = {"e_int_emle": float(row["predicted_eV"]), "ref_e_int": float(row["reference_eV"]),
                      "n_pc": float(row["n_mm_sites"]), "rc": float(row["rc_A"])}
        if row.get("snapshot_sha256"):
            table[fid]["snapshot_sha256"] = row["snapshot_sha256"]
    return table


def merge_tables(*tables):
    """Merge per-frame rows from several tables; a key given twice must agree."""
    merged = {}
    for table in tables:
        for fid, row in table.items():
            dst = merged.setdefault(fid, {})
            for k, v in row.items():
                same = (v == dst.get(k)) if isinstance(v, str) else (
                    k not in dst or v is None or dst[k] is None or abs(v - dst[k]) <= 1e-9)
                if k in dst and v is not None and dst[k] is not None and not same:
                    raise InputError(f"{fid}: {k} differs between the tables ({dst[k]} vs {v})")
                if dst.get(k) is None:
                    dst[k] = v
    return merged


# 0-based solute atom indices of O3, C4, C1, C6 (rc.json atom_order_0based): s = d(O3-C4) + d(C1-C6)
_SUM_ATOMS = (2, 3, 0, 5)


def sum_coordinate(pos):
    """s = d(O3-C4) + d(C1-C6) in A from the ordered solute coordinates (first 14 atoms)."""
    pos = np.asarray(pos, float)
    if pos.ndim != 2 or len(pos) < 14:
        raise InputError("cannot recompute the sum coordinate: fewer than 14 solute atoms")
    o3, c4, c1, c6 = (pos[i] for i in _SUM_ATOMS)
    return float(np.linalg.norm(o3 - c4) + np.linalg.norm(c1 - c6))


def check_wall(manifest, frames, window, ensemble, run_id=None, phase=None, model_digest=None):
    """Stage D sum-wall guard. `manifest` is the d_extract extraction_manifest.json (dict) or None.

    WHAM does not model the wall bias, so a production input may contain no own-window wall contact.
    Production needs the extraction manifest and refuses an unknown wall state (a missing `wall_enabled`
    is never read as "off"). The manifest must belong to this input: same run_id, phase, ensemble and
    MACE model digest, and every frame_id must be <run_id>_<phase>_w<window>_s<step>. With the wall
    enabled, the contact totals must be present and zero, and s recomputed from each labelled frame's
    coordinates must not exceed r3 of its own window. Returns warnings; diagnostic only warns."""
    prod = ensemble == "production"
    problems = []
    if manifest is None:
        if prod:
            raise InputError("a production ensemble needs --extraction-manifest (the stage D "
                             "extraction_manifest.json that produced the frames) to check the sum wall")
        return []
    if not isinstance(manifest.get("wall_enabled"), bool):
        problems.append("wall_enabled is missing or not a boolean in the manifest (is this the "
                        "extraction_manifest.json, not the run manifest?)")
    for key, want in (("run_id", run_id), ("phase", phase), ("ensemble", ensemble)):
        if prod and want is not None and manifest.get(key) != want:
            problems.append(f"manifest {key} {manifest.get(key)!r} != {want!r}")
    if prod and model_digest and manifest.get("mace_model_sha256") not in (None, model_digest):
        problems.append("manifest mace_model_sha256 differs from the input model digest")
    if prod and run_id:
        for f in frames:
            fid, w = str(f["info"].get("frame_id", "")), int(f["info"]["window_id"])
            if not fid.startswith(f"{run_id}_{phase}_w{w:02d}_s"):
                problems.append(f"frame_id {fid!r} is not <run_id>_<phase>_w{w:02d}_s<step>")
                break
    if manifest.get("wall_enabled") is True:
        r3 = manifest.get("wall_r3_per_window")
        for key in ("wall_contacts_total_dumpave", "wall_contacts_total_retained"):
            v = manifest.get(key)
            if v is None:
                problems.append(f"{key} is missing from the manifest")
            elif int(v) != 0:
                problems.append(f"{key} = {int(v)} (frames beyond the wall carry an unmodelled bias)")
        if not isinstance(r3, list) or not r3:
            problems.append("wall_r3_per_window is missing from the manifest")
        else:
            for k, (f, w) in enumerate(zip(frames, window)):
                if w < len(r3) and sum_coordinate(f["pos"]) > float(r3[w]) + 1e-6:
                    problems.append(f"frame {k} (window {w}): s {sum_coordinate(f['pos']):.3f} > r3 {float(r3[w]):.3f}")
                    break
    if problems and prod:
        raise InputError("production ensemble, stage D wall check: " + "; ".join(problems))
    return ["wall check failed (diagnostic ensemble): " + "; ".join(problems)] if problems else []


def build(frames, ml, pc=None, centers=None, kappa=None, selection="unknown", skip_pc_check=False,
          ensemble="diagnostic", run_id=None, temperature=None, mace_model_sha256=None,
          wall_manifest=None):
    """frames: list from b2_io.read_extxyz. Returns (dict of arrays, list of warnings).

    ensemble: "production" = frames sampled by the stage D ML/MM run `run_id` (requires a run id,
    no stage B1 source_id, and a snapshot_sha256 for every frame); "diagnostic" = anything else
    (e.g. interface tests on B1 or held-out frames), marked as such in the output.
    """
    warnings = []
    if ensemble not in ("production", "diagnostic"):
        raise InputError(f"ensemble must be production or diagnostic, got {ensemble!r}")
    if ensemble == "production" and not run_id:
        raise InputError("a production ensemble needs --run-id (the stage D ML/MM run that sampled the frames)")
    if not frames:
        raise InputError("no labelled frames")
    infos = [fr["info"] for fr in frames]
    ids = [str(i["frame_id"]) for i in infos]
    if len(set(ids)) != len(ids):
        raise InputError("duplicate frame_id in the labels")
    phases = {str(i["phase"]) for i in infos}
    if len(phases) != 1:
        raise InputError(f"labels mix phases {sorted(phases)}; build one input per phase")
    phase = phases.pop()
    if phase not in ("gas", "water"):
        raise InputError(f"unknown phase {phase!r}")
    levels = {str(i["level"]) for i in infos}
    if len(levels) != 1:
        raise InputError(f"labels mix reference levels {sorted(levels)}")
    level = levels.pop()
    sources = [str(i.get("source_id", "")) for i in infos]
    if ensemble == "production":
        bad = [x for x in sources if x.lower().startswith(PRODUCTION_REJECT_PREFIXES)]
        if bad:
            raise InputError(f"production ensemble, but source_id {bad[0]!r} is from stage B1 "
                             "(different Hamiltonian); use --ensemble diagnostic")
    if any(int(i.get("selected", 1)) == 0 for i in infos):
        raise InputError("a frame with selected = 0 is in the labels")
    centers = np.asarray(centers, float)

    window = np.array([int(i["window_id"]) for i in infos])
    if window.min() < 0 or window.max() >= len(centers):
        raise InputError(f"window_id outside 0..{len(centers) - 1}: window_id must index the centres "
                         "(extension windows need --rc-json with umbrella.extension and --phase)")
    rc = np.array([float(i["rc"]) for i in infos])

    missing = [f for f in ids if f not in ml]
    if missing:
        raise InputError(f"{len(missing)} labelled frame(s) have no ML prediction, e.g. {missing[:3]}")

    d_vac, d_int = np.zeros(len(ids)), np.zeros(len(ids))
    for k, (fid, info) in enumerate(zip(ids, infos)):
        row = ml[fid]
        if row.get("e_vac_mace") is None:
            raise InputError(f"{fid}: e_vac_mace missing")
        if row.get("rc") is not None and abs(row["rc"] - rc[k]) > RC_TOL:
            raise InputError(f"{fid}: rc differs between labels ({rc[k]:.4f}) and ML table ({row['rc']:.4f}):"
                             " not the same geometry")
        if row.get("ref_e_vac") is not None and abs(row["ref_e_vac"] - float(info["energy_vac"])) > REF_TOL:
            raise InputError(f"{fid}: the ML table was evaluated against a different E_vac "
                             f"({row['ref_e_vac']:.8f} vs {float(info['energy_vac']):.8f} eV): not the same frame")
        for name, val in (("energy_vac", info["energy_vac"]), ("e_vac_mace", row["e_vac_mace"])):
            if not np.isfinite(float(val)):
                raise InputError(f"{fid}: {name} is not finite")
        d_vac[k] = float(info["energy_vac"]) - row["e_vac_mace"]
        if phase == "water":
            if row.get("e_int_emle") is None:
                raise InputError(f"{fid}: e_int_emle missing (required for water)")
            if row.get("ref_e_int") is not None and abs(row["ref_e_int"] - float(info["e_int"])) > REF_TOL:
                raise InputError(f"{fid}: the EMLE report was evaluated against a different e_int "
                                 f"({row['ref_e_int']:.8f} vs {float(info['e_int']):.8f} eV): not the same frame")
            if not np.isfinite([float(info["e_int"]), row["e_int_emle"]]).all():
                raise InputError(f"{fid}: e_int or e_int_emle is not finite")
            d_int[k] = float(info["e_int"]) - row["e_int_emle"]

    pc_check = "not applicable (gas)"
    if phase == "water":
        if skip_pc_check:
            pc_check = "SKIPPED"
            warnings.append("point-charge count check skipped: the second bracket may not cancel")
        else:
            if pc is None:
                raise InputError("water frames need the B2 point-charge sidecar (--pc)")
            for fid in ids:
                n_ml = ml[fid].get("n_pc")
                if n_ml is None:
                    raise InputError(f"{fid}: n_pc missing in the ML table (use --skip-pc-check to override)")
                if fid not in pc:
                    raise InputError(f"{fid}: not in the point-charge sidecar")
                n_b2 = len(pc[fid][0])
                if int(round(n_ml)) != n_b2:
                    raise InputError(f"{fid}: EMLE saw {int(round(n_ml))} point charges, B2 used {n_b2}:"
                                     " the embedding terms do not cancel")
            pc_check = "passed"

    # One vacuum Hamiltonian for the whole input: the model digest is its identity (stage D records it
    # as mace_model_sha256). Two models in one reweighting would make dE meaningless.
    models = {ml[fid].get("mace_model_sha256") for fid in ids} - {None}
    if mace_model_sha256:
        if not re.fullmatch("[a-f0-9]{64}", mace_model_sha256):
            raise InputError("--mace-model-sha256 must be a 64-digit lowercase hex SHA-256")
        models.add(mace_model_sha256)
    if len(models) > 1:
        raise InputError("more than one MACE model digest in the input "
                         f"({', '.join(sorted(m[:12] for m in models))}...): v1 and v2 (or any two models) "
                         "must never be mixed in one reweighting")
    if ensemble == "production" and not models:
        raise InputError("a production ensemble needs the MACE model digest (a mace_model_sha256 column in "
                         "the stage C table, or --mace-model-sha256 from the stage D manifest)")
    mace_digest = next(iter(models)) if models else ""
    if not models:
        warnings.append("no MACE model digest given: the vacuum Hamiltonian is not identified")

    n_digest = 0
    for fr, fid in zip(frames, ids):
        want = ml[fid].get("snapshot_sha256")
        if want is None:
            continue
        site = pc.get(fid) if (phase == "water" and pc is not None) else None
        if phase == "water" and site is None:
            raise InputError(f"{fid}: a snapshot digest is given but the B2 charge record is missing")
        got = snapshot_digest([b2_io.Z_OF[x] for x in fr["symbols"]], fr["pos"],
                              *(site if site is not None else (None, None)))
        if got != want:
            raise InputError(f"{fid}: snapshot digest differs: the ML table was not evaluated on this "
                             "solute geometry and MM charge set (moved atom or changed charge)")
        n_digest += 1
    if ensemble == "production" and n_digest != len(ids):
        raise InputError("a production ensemble needs snapshot_sha256 for every frame "
                         f"({n_digest}/{len(ids)} given); stage C must provide it, see snapshot_digest()")
    snapshot_check = f"passed ({n_digest}/{len(ids)})" if n_digest else "absent"
    if ensemble == "diagnostic":
        warnings.append("DIAGNOSTIC ensemble: not for production barriers")
        if not n_digest:
            warnings.append("no snapshot digest in the ML table: same-frame check relies on "
                            "rc and the reference energies only")

    dE = (d_vac + d_int) * EV_TO_KCAL  # kcal/mol

    counts = np.bincount(window, minlength=len(centers))
    empty = np.flatnonzero(counts == 0)
    if empty.size:
        warnings.append(f"{empty.size} window(s) without labelled frames: {empty.tolist()}")
    for w in np.flatnonzero(counts > 0):
        drift = abs(rc[window == w].mean() - centers[w])
        if drift > WINDOW_DRIFT_WARN:
            warnings.append(f"window {w}: mean rc is {drift:.2f} A from the centre; "
                            "is window_id the index into --centers?")
    if selection == "unknown":
        warnings.append("selection of labelled frames not declared (--selection): reweighting is "
                        "unbiased only for a random subset of each window")
    elif selection == "uncertainty":
        warnings.append("frames were selected by uncertainty: the per-window weights are biased")

    out = {
        "rc": rc, "window": window, "centers": centers,
        "kappas": np.full(len(centers), float(kappa)), "dE": dE,
        "frame_id": np.array(ids), "phase": np.array(phase), "level": np.array(level),
        "selection": np.array(selection), "pc_check": np.array(pc_check), "n_per_window": counts,
        "source_id": np.array(sources), "ensemble": np.array(ensemble),
        **({"temperature": np.array(float(temperature))} if temperature is not None else {}),
        "run_id": np.array(run_id or ""), "snapshot_check": np.array(snapshot_check),
        "mace_model_sha256": np.array(mace_digest),
    }
    warnings.extend(check_wall(wall_manifest, frames, window, ensemble, run_id, phase, mace_digest))
    return out, warnings


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("labels")
    p.add_argument("--ml", default=None, help="CSV/npz table (see above)")
    p.add_argument("--mace-csv", default=None, help="stage C mace_frames.csv (c_mace_eval.py)")
    p.add_argument("--emle-json", default=None, help="stage C EMLE report (c_emle.py), water only")
    p.add_argument("--pc", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--rc-json", default=None,
                   help="stage A system/rc.json: centres, k_harmonic and temperature from one place")
    p.add_argument("--centers", type=float, nargs=3, metavar=("LO", "HI", "N"), default=None)
    p.add_argument("--kappa", type=float, default=None, help="kcal/mol/A^2, E = 0.5 k (x - x0)^2")
    p.add_argument("--ensemble", choices=("production", "diagnostic"), required=True,
                   help="production = frames sampled by the stage D ML/MM run given by --run-id")
    p.add_argument("--run-id", default=None, help="identifier of the stage D run/model (production)")
    p.add_argument("--selection", choices=("random", "uncertainty", "unknown"), default="unknown")
    p.add_argument("--skip-pc-check", action="store_true")
    p.add_argument("--mace-model-sha256", default=None,
                   help="digest of the MACE model (stage D manifest mace_model_sha256); required for production "
                        "unless the stage C table has a mace_model_sha256 column")
    p.add_argument("--phase", choices=("gas", "water"), default=None,
                   help="phase of the labels; selects the umbrella.extension windows of rc.json (global ids "
                        ">= 46). Required when a label has window_id >= the base grid size")
    p.add_argument("--extraction-manifest", default=None,
                   help="stage D extraction_manifest.json; with the sum wall enabled, production input is "
                        "refused when wall contacts are non-zero or missing, or a frame has d_sum_A > r3")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    temperature = None
    try:
        if args.rc_json:
            if args.centers is not None or args.kappa is not None:
                raise InputError("give --rc-json or --centers/--kappa, not both")
            centers, kappa, temperature = read_rc_json(args.rc_json, args.phase)
        elif args.centers is not None and args.kappa is not None:
            centers, kappa = np.linspace(args.centers[0], args.centers[1], int(args.centers[2])), args.kappa
        else:
            raise InputError("give --rc-json, or both --centers LO HI N and --kappa K")
    except InputError as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 1
    wall_manifest = None
    if args.extraction_manifest:
        try:
            with open(args.extraction_manifest) as fh:
                wall_manifest = json.load(fh)
        except (OSError, ValueError) as exc:
            sys.stderr.write(f"ERROR: cannot read --extraction-manifest: {exc}\n")
            return 1
    frames = b2_io.read_extxyz(args.labels)
    bad_phase = {str(f["info"].get("phase")) for f in frames} - {args.phase} if args.phase else set()
    if bad_phase:
        sys.stderr.write(f"ERROR: --phase {args.phase} but the labels have phase {sorted(bad_phase)}\n")
        return 1
    pc_path = args.pc or (args.labels[:-len(".extxyz")] if args.labels.endswith(".extxyz")
                          else args.labels) + "_pc.npz"
    pc = b2_io.load_pc(pc_path) if os.path.exists(pc_path) else None
    try:
        tables = [read_ml_table(args.ml)] if args.ml else []
        tables += [read_mace_csv(args.mace_csv)] if args.mace_csv else []
        tables += [read_emle_json(args.emle_json)] if args.emle_json else []
        if not tables:
            raise InputError("give --ml, or --mace-csv (and --emle-json for water)")
        out, warnings = build(frames, merge_tables(*tables), pc, centers, kappa,
                              args.selection, args.skip_pc_check, args.ensemble, args.run_id, temperature,
                              args.mace_model_sha256, wall_manifest)
    except InputError as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 1
    for w in warnings:
        sys.stderr.write(f"WARNING: {w}\n")
    np.savez(args.out, **out)
    print(f"wrote {args.out}: {len(out['rc'])} frames in {int((out['n_per_window'] > 0).sum())} windows, "
          f"phase {out['phase']}, level {out['level']}, "
          f"ensemble {out['ensemble']}, dE mean {out['dE'].mean():.3f} std {out['dE'].std():.3f} kcal/mol, "
          f"pc check {out['pc_check']}, snapshot check {out['snapshot_check']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
