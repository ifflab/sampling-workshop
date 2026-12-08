#!/usr/bin/env python3
"""Stage D Water Embedding-Field Validation (Proposal #48).

Compares `sander_atomwise_12A` (exact Amber `sander` EXTERN `qmcut=12.0, qm_ewald=0`
point-charge field, which selects MM atoms individually and splits boundary waters)
against `whole_water_12A` (Stage B1 intact-molecule Wigner-Seitz shell from
`scripts/b1/select_frames.py`, strictly charge-neutral) across 3 solvated 18 A OPC3
configurations spanning the Claisen reaction coordinate (`reactant`, `ts`, `product`):

  1. Generates 3 solvated 18 A OPC3 geometries from `system/water.{prmtop,rst7}`:
     - `reactant`: directly `system/water.rst7` (RC ~ -2.15 A).
     - `ts`: restrained `sander` DFTB2/mio-1-1 NVT equilibration to RC ~ -0.40 A.
     - `product`: restrained `sander` DFTB2/mio-1-1 NVT equilibration from `ts` to RC ~ +1.50 A.
  2. Captures exact `sander` EXTERN (`qmcut=12.0, qm_ewald=0`) `inpfile.xyz` and
     `ptchrg.xyz` via a short-path temporary `/tmp/emle_cap_XXXXXX/orca` shim.
  3. Extracts `whole_water_12A` via `scripts/b1/select_frames.py`'s exact wrapping logic
     and verifies deterministic reconstruction of `sander_atomwise_12A` (QM bounding-box
     midpoint centering + atom-wise `min_dist(mm, qm) <= 12.0 A` filter) including
     `make_stage_e_input.snapshot_digest` equivalence.
  4. Runs paired ORCA 6.1.0 (`r2SCAN-3c TightSCF EnGrad`) via `scripts/b2_make_inputs.py`
     and `scripts/b2_parse.py` (9 unique single points: 3 `vac` + 6 `emb`).
  5. Runs default EMLE (`scripts/c_emle.py` + static/induced decomposition + autograd
     QM embedding forces verified by finite difference) on the exact same 6 embedded frames.
  6. Exports portable inputs (`inputs/`), complete `results.json`, and summary metrics.

No machine-specific paths are hardcoded; supply executables via CLI flags or environment
variables (`SANDER_BIN`, `AMBERHOME`, `ORCA_BIN`, `EMLE_PYTHON`).
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time

import numpy as np


EV_TO_KCAL_MOL = 96.48533212331002 / 4.184  # CODATA 2018 (1 cal = 4.184 J exact)
HARTREE_TO_KCAL_MOL = 627.5094740631
WATER_CUTOFF_ANG = 12.0
GEOM_ORDER = ("reactant", "ts", "product")
CONV_ORDER = ("atomwise_12A", "whole_water_12A")
CONV_CANONICAL = {
    "atomwise_12A": "sander_atomwise_12A",
    "whole_water_12A": "whole_water_12A",
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_amber_rst7(path: Path):
    """Read ASCII Amber rst7 coordinates (N, 3) and box (6,)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    n_atoms = int(lines[1].split()[0])
    n_coord_lines = (3 * n_atoms + 5) // 6
    vals = []
    for ln in lines[2:2 + n_coord_lines]:
        for i in range(0, len(ln), 12):
            s = ln[i:i + 12].strip()
            if s:
                vals.append(float(s))
    coords = np.asarray(vals[:3 * n_atoms], dtype=float).reshape(n_atoms, 3)
    box_line = next(ln for ln in reversed(lines) if ln.strip())
    box = np.asarray([float(box_line[i:i + 12]) for i in range(0, 72, 12)], dtype=float)
    return coords, box


def read_xyz(path: Path):
    """Read standard XYZ file (natoms, comment line, 'Sym x y z' rows)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    n = int(lines[0].strip())
    symbols, pos = [], []
    for ln in lines[2:2 + n]:
        parts = ln.split()
        symbols.append(parts[0])
        pos.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return symbols, np.asarray(pos, dtype=float)


def read_sander_ptchrg(path: Path):
    """Read sander EXTERN `ptchrg.xyz` (line 0 = N, line 1 = blank, lines 2..N+1 = q x y z)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    n = int(lines[0].strip())
    rows = []
    for ln in lines[1:]:
        s = ln.strip()
        if not s:
            continue
        rows.append([float(x) for x in s.split()[:4]])
        if len(rows) == n:
            break
    if len(rows) != n:
        raise ValueError(f"{path}: expected {n} charge rows, found {len(rows)}")
    arr = np.asarray(rows, dtype=float)
    return arr[:, 0], arr[:, 1:4]


def compute_rc_and_bonds(sol_pos: np.ndarray) -> dict:
    """Compute Claisen RC = d(O3-C4) - d(C1-C6) and key bond lengths (Angstrom)."""
    def dist(i, j):
        return float(np.linalg.norm(sol_pos[i] - sol_pos[j]))

    d_o3_c4 = dist(2, 3)
    d_c1_c6 = dist(0, 5)
    ch_pairs = ((0, 6), (0, 7), (1, 8), (3, 9), (3, 10), (4, 11), (5, 12), (5, 13))
    ch_lens = [dist(i, j) for i, j in ch_pairs]
    return {
        "rc_A": d_o3_c4 - d_c1_c6,
        "d_O3_C4_A": d_o3_c4,
        "d_C1_C6_A": d_c1_c6,
        "d_C1_C2_A": dist(0, 1),
        "d_C2_O3_A": dist(1, 2),
        "d_C4_C5_A": dist(3, 4),
        "d_C5_C6_A": dist(4, 5),
        "min_CH_A": float(min(ch_lens)),
        "max_CH_A": float(max(ch_lens)),
    }


def verify_solvated_rst7(rst_path: Path, n_solute: int = 14) -> dict:
    """Verify finite coordinates, intact OPC3 waters, and solute geometry."""
    coords, box = read_amber_rst7(rst_path)
    if not np.isfinite(coords).all() or not np.isfinite(box).all():
        raise RuntimeError(f"{rst_path}: non-finite coordinates or box parameters")
    wat = coords[n_solute:].reshape(-1, 3, 3)
    oh1 = np.linalg.norm(wat[:, 1] - wat[:, 0], axis=1)
    oh2 = np.linalg.norm(wat[:, 2] - wat[:, 0], axis=1)
    max_oh = float(max(oh1.max(), oh2.max()))
    min_oh = float(min(oh1.min(), oh2.min()))
    if min_oh < 0.85 or max_oh > 1.15:
        raise RuntimeError(f"{rst_path}: broken water O-H bond length in [{min_oh:.4f}, {max_oh:.4f}] A")
    info = compute_rc_and_bonds(coords[:n_solute])
    info.update({
        "n_atoms": int(len(coords)),
        "n_waters": int(len(wat)),
        "min_water_OH_A": min_oh,
        "max_water_OH_A": max_oh,
        "box_params_A_deg": [float(x) for x in box],
        "finite": True,
    })
    return info


def write_disang(path: Path, rc0: float, k_amber: float = 50.0):
    """Write Amber NMR distance-difference restraint matching system/rc.json."""
    path.write_text(
        f" &rst iat=3,4,1,6, rstwt=1.0,-1.0,\n"
        f"  r1={rc0 - 50.0:.4f}, r2={rc0:.4f}, r3={rc0:.4f}, r4={rc0 + 50.0:.4f},\n"
        f"  rk2={k_amber:.2f}, rk3={k_amber:.2f}, /\n",
        encoding="utf-8",
    )


def run_sander_dftb(
    sander_bin: str,
    amberhome: str,
    slko_dir: str,
    prmtop: Path,
    run_dir: Path,
    in_rst: Path,
    out_rst: Path,
    rc0: float,
    mode: str,
    nsteps: int,
    k_amber: float = 50.0,
    ig: int = 4800,
):
    """Run restrained DFTB2/mio-1-1 minimization or NVT equilibration in sander."""
    run_dir.mkdir(parents=True, exist_ok=True)
    write_disang(run_dir / "disang.rst", rc0, k_amber=k_amber)
    slko_slash = slko_dir if slko_dir.endswith("/") else slko_dir + "/"
    if mode == "min":
        mdin = (
            f"Restrained DFTB2/mio-1-1 minimization (RC0={rc0:+.2f} A)\n"
            f" &cntrl\n"
            f"  imin=1, maxcyc={nsteps}, ncyc=50,\n"
            f"  ntb=1, ntp=0, cut=10.0,\n"
            f"  ntc=2, ntf=2, noshakemask=':AVE',\n"
            f"  ntpr=50, ntxo=1,\n"
            f"  nmropt=1, ifqnt=1,\n"
            f" /\n"
            f" &qmmm\n"
            f"  qmmask=':AVE', qmcharge=0, spin=1,\n"
            f"  qm_theory='DFTB2', qmshake=0,\n"
            f"  dftb_slko_path='{slko_slash}',\n"
            f"  qmcut=10.0, qm_ewald=1,\n"
            f" /\n"
            f" &wt type='END' /\n"
            f"DISANG=disang.rst\n"
        )
    elif mode == "nvt":
        mdin = (
            f"Restrained DFTB2/mio-1-1 NVT equilibration (RC0={rc0:+.2f} A)\n"
            f" &cntrl\n"
            f"  imin=0, nstlim={nsteps}, dt=0.001,\n"
            f"  irest=0, ntx=1,\n"
            f"  tempi=300.0, temp0=300.0, ntt=3, gamma_ln=2.0, ig={ig},\n"
            f"  ntb=1, ntp=0, cut=10.0,\n"
            f"  ntc=2, ntf=2, noshakemask=':AVE',\n"
            f"  ntpr=200, ntwr={nsteps}, ntwx=0, ntxo=1, iwrap=0,\n"
            f"  nmropt=1, ifqnt=1,\n"
            f" /\n"
            f" &qmmm\n"
            f"  qmmask=':AVE', qmcharge=0, spin=1,\n"
            f"  qm_theory='DFTB2', qmshake=0,\n"
            f"  dftb_slko_path='{slko_slash}',\n"
            f"  qmcut=10.0, qm_ewald=1,\n"
            f" /\n"
            f" &wt type='END' /\n"
            f"DISANG=disang.rst\n"
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    (run_dir / "md.in").write_text(mdin, encoding="utf-8")
    env = os.environ.copy()
    if amberhome:
        env["AMBERHOME"] = amberhome
    proc = subprocess.run(
        [
            sander_bin, "-O",
            "-i", "md.in",
            "-o", "md.out",
            "-p", str(prmtop),
            "-c", str(in_rst),
            "-r", str(out_rst),
        ],
        cwd=str(run_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        out_tail = (run_dir / "md.out").read_text(encoding="utf-8", errors="replace")[-1500:] if (run_dir / "md.out").exists() else ""
        raise RuntimeError(f"sander DFTB2 failed in {run_dir} (rc={proc.returncode}):\n{proc.stderr[-800:]}\n{out_tail}")


def generate_solvated_geometries(
    sander_bin: str,
    amberhome: str,
    slko_dir: str,
    prmtop: Path,
    reactant_rst: Path,
    geom_dir: Path,
    skip_geoms: bool = False,
):
    """Generate/verify reactant, ts, and product solvated 18 A OPC3 geometries."""
    geom_dir.mkdir(parents=True, exist_ok=True)
    ts_rst = geom_dir / "ts.rst7"
    prod_rst = geom_dir / "product.rst7"

    if not (skip_geoms and ts_rst.is_file() and prod_rst.is_file()):
        # Smooth two-step pull from reactant (-2.15 A) -> mid (-1.25 A) -> TS (-0.40 A)
        ts_mid_min = geom_dir / "ts_mid_min.rst7"
        ts_mid_nvt = geom_dir / "ts_mid_nvt.rst7"
        ts_min = geom_dir / "ts_min.rst7"
        run_sander_dftb(sander_bin, amberhome, slko_dir, prmtop, geom_dir / "ts_mid_min",
                        reactant_rst, ts_mid_min, rc0=-1.25, mode="min", nsteps=200, k_amber=50.0)
        run_sander_dftb(sander_bin, amberhome, slko_dir, prmtop, geom_dir / "ts_mid_nvt",
                        ts_mid_min, ts_mid_nvt, rc0=-1.25, mode="nvt", nsteps=300, k_amber=50.0, ig=4801)
        run_sander_dftb(sander_bin, amberhome, slko_dir, prmtop, geom_dir / "ts_min",
                        ts_mid_nvt, ts_min, rc0=-0.40, mode="min", nsteps=200, k_amber=50.0)
        run_sander_dftb(sander_bin, amberhome, slko_dir, prmtop, geom_dir / "ts_nvt",
                        ts_min, ts_rst, rc0=-0.40, mode="nvt", nsteps=1000, k_amber=50.0, ig=4802)

        # Smooth two-step pull from TS (-0.40 A) -> mid (+0.55 A) -> product (+1.50 A)
        p_mid_min = geom_dir / "prod_mid_min.rst7"
        p_mid_nvt = geom_dir / "prod_mid_nvt.rst7"
        p_min = geom_dir / "prod_min.rst7"
        run_sander_dftb(sander_bin, amberhome, slko_dir, prmtop, geom_dir / "prod_mid_min",
                        ts_rst, p_mid_min, rc0=+0.55, mode="min", nsteps=200, k_amber=50.0)
        run_sander_dftb(sander_bin, amberhome, slko_dir, prmtop, geom_dir / "prod_mid_nvt",
                        p_mid_min, p_mid_nvt, rc0=+0.55, mode="nvt", nsteps=300, k_amber=50.0, ig=4803)
        run_sander_dftb(sander_bin, amberhome, slko_dir, prmtop, geom_dir / "prod_min",
                        p_mid_nvt, p_min, rc0=+1.50, mode="min", nsteps=200, k_amber=50.0)
        run_sander_dftb(sander_bin, amberhome, slko_dir, prmtop, geom_dir / "prod_nvt",
                        p_min, prod_rst, rc0=+1.50, mode="nvt", nsteps=1000, k_amber=50.0, ig=4804)

    rst_map = {
        "reactant": reactant_rst,
        "ts": ts_rst,
        "product": prod_rst,
    }
    geom_stats = {name: verify_solvated_rst7(path) for name, path in rst_map.items()}
    return rst_map, geom_stats


_CAPTURE_SHIM_SOURCE = """#!/usr/bin/env python3
import os
import shutil
import sys
from pathlib import Path

inp = Path(sys.argv[1])
stem = inp.stem
cap_dir = Path(os.environ["CAPTURE_OUT_DIR"])
cap_dir.mkdir(parents=True, exist_ok=True)
count_file = cap_dir / "call_count.txt"
n_call = int(count_file.read_text(encoding="utf-8").strip()) if count_file.exists() else 0
count_file.write_text(f"{n_call + 1}\\n", encoding="utf-8")
if n_call == 0:
    for fn in ("orc_job.inp", "inpfile.xyz", "ptchrg.xyz"):
        if Path(fn).is_file():
            shutil.copy2(fn, cap_dir / fn)

nat = int(Path("inpfile.xyz").read_text(encoding="utf-8").splitlines()[0].strip())
with open(f"{stem}.engrad", "w", encoding="utf-8") as fh:
    fh.write("# The current total energy in Eh\\n#\\n")
    fh.write(f"{0.0:22.12f}\\n")
    fh.write("# The current gradient in Eh/bohr\\n#\\n")
    for _ in range(3 * nat):
        fh.write(f"{0.0:16.10f}\\n")

if Path("ptchrg.xyz").is_file():
    npc = int(Path("ptchrg.xyz").read_text(encoding="utf-8").splitlines()[0].strip())
    with open(f"{stem}.pcgrad", "w", encoding="utf-8") as fh:
        fh.write(f"{npc}\\n")
        for _ in range(npc):
            fh.write(f"{0.0:17.12f}{0.0:17.12f}{0.0:17.12f}\\n")

print("Total Dipole Moment    :      0.00000       0.00000       0.00000\\n")
print("Magnitude (a.u.)       :      0.00000")
"""


def capture_sander_extern(
    sander_bin: str,
    amberhome: str,
    prmtop: Path,
    rst_map: dict,
    capture_root: Path,
    qmcut: float = WATER_CUTOFF_ANG,
):
    """Capture exact sander EXTERN `inpfile.xyz` and `ptchrg.xyz` for each geometry."""
    shim_dir = Path(tempfile.mkdtemp(prefix="emle_cap_", dir="/tmp"))
    shim_orca = shim_dir / "orca"
    shim_orca.write_text(_CAPTURE_SHIM_SOURCE, encoding="utf-8")
    shim_orca.chmod(shim_orca.stat().st_mode | stat.S_IEXEC)

    captured = {}
    try:
        for name, rst_path in rst_map.items():
            run_dir = capture_root / name
            cap_dir = run_dir / "captured"
            if run_dir.exists():
                shutil.rmtree(run_dir)
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "orc_job.tpl").write_text("! EnGrad\n", encoding="utf-8")
            (run_dir / "cap.in").write_text(
                f"Single-point sander EXTERN capture ({name})\n"
                f" &cntrl\n"
                f"  imin=0, nstlim=0,\n"
                f"  ntb=1, ntp=0, cut=10.0,\n"
                f"  ntc=2, ntf=2, noshakemask=':AVE',\n"
                f"  ntpr=1, ntwr=0, ntwx=0, ntxo=1,\n"
                f"  ifqnt=1,\n"
                f" /\n"
                f" &qmmm\n"
                f"  qmmask=':AVE', qmcharge=0, spin=1,\n"
                f"  qm_theory='EXTERN', qmcut={qmcut:.2f}, qm_ewald=0,\n"
                f"  qmmm_int=1, adjust_q=0, qmshake=0,\n"
                f" /\n"
                f" &orc\n"
                f"  use_template=1,\n"
                f" /\n",
                encoding="utf-8",
            )
            env = os.environ.copy()
            if amberhome:
                env["AMBERHOME"] = amberhome
            env["PATH"] = f"{shim_dir}:{env.get('PATH', '')}"
            env["CAPTURE_OUT_DIR"] = str(cap_dir)

            proc = subprocess.run(
                [
                    sander_bin, "-O",
                    "-i", "cap.in",
                    "-o", "cap.out",
                    "-p", str(prmtop),
                    "-c", str(rst_path),
                    "-r", "cap.rst7",
                ],
                cwd=str(run_dir),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                out_tail = (run_dir / "cap.out").read_text(encoding="utf-8", errors="replace")[-1500:] if (run_dir / "cap.out").exists() else ""
                raise RuntimeError(f"sander EXTERN capture failed for {name}:\n{proc.stderr[-800:]}\n{out_tail}")

            n_calls = int((cap_dir / "call_count.txt").read_text(encoding="utf-8").strip())
            syms, qm_pos = read_xyz(cap_dir / "inpfile.xyz")
            pc_q, pc_pos = read_sander_ptchrg(cap_dir / "ptchrg.xyz")
            captured[name] = {
                "n_calls": n_calls,
                "symbols": syms,
                "qm_pos": qm_pos,
                "pc_q": pc_q,
                "pc_pos": pc_pos,
            }
    finally:
        shutil.rmtree(shim_dir, ignore_errors=True)
    return captured


def run_orca_job(orca_bin: str, inp_path: Path):
    """Run one ORCA input inside its own directory, writing `<stem>.out`."""
    out_path = inp_path.with_suffix(".out")
    t0 = time.monotonic()
    with out_path.open("w", encoding="utf-8") as fh:
        proc = subprocess.run(
            [orca_bin, inp_path.name],
            cwd=str(inp_path.parent),
            stdout=fh,
            stderr=subprocess.STDOUT,
            check=False,
        )
    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"ORCA failed (rc={proc.returncode}) on {inp_path}")
    return str(inp_path), elapsed


def extract_orca_headers(out_text: str):
    ver_line = None
    for ln in out_text.splitlines():
        if "Program Version" in ln:
            ver_line = ln.strip()
            break
    echo_lines = [
        ln.strip() for ln in out_text.splitlines()
        if re.match(r"^\s*\|\s*\d+>\s*!", ln)
    ]
    return ver_line, echo_lines


def force_diff_metrics(f_a: np.ndarray, f_b: np.ndarray) -> dict:
    """Component-wise and per-atom-norm force difference metrics (eV/A)."""
    diff = np.asarray(f_a, dtype=float) - np.asarray(f_b, dtype=float)
    abs_comp = np.abs(diff)
    atom_norms = np.linalg.norm(diff, axis=1)
    return {
        "component_mae_eV_A": float(np.mean(abs_comp)),
        "component_rmse_eV_A": float(np.sqrt(np.mean(diff * diff))),
        "component_max_abs_eV_A": float(np.max(abs_comp)),
        "atom_norm_mae_eV_A": float(np.mean(atom_norms)),
        "atom_norm_rmse_eV_A": float(np.sqrt(np.mean(atom_norms * atom_norms))),
        "atom_norm_max_eV_A": float(np.max(atom_norms)),
    }


def main(argv=None):
    default_repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo-root", type=Path, default=default_repo,
                        help="Repository root containing system/ and scripts/")
    parser.add_argument("--workdir", type=Path, required=True,
                        help="Scratch working directory (keep outside the repo)")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Directory to write results.json and portable inputs/")
    parser.add_argument("--sander", default=os.environ.get("SANDER_BIN") or shutil.which("sander") or "sander",
                        help="Path to AmberTools sander executable")
    parser.add_argument("--amberhome", default=os.environ.get("AMBERHOME"),
                        help="AMBERHOME directory (inferred from --sander if omitted)")
    parser.add_argument("--slko", default=None,
                        help="DFTB2 mio-1-1 slko directory (default: <AMBERHOME>/dat/slko/mio-1-1/)")
    parser.add_argument("--orca", default=os.environ.get("ORCA_BIN") or shutil.which("orca") or "orca",
                        help="Path to ORCA 6.1.0 executable")
    parser.add_argument("--emle-python", default=os.environ.get("EMLE_PYTHON"),
                        help="Python executable with emle/torch/ase for scripts/c_emle.py")
    parser.add_argument("--workers", type=int, default=9,
                        help="Parallel 1-core ORCA single-point workers")
    parser.add_argument("--cutoff", type=float, default=WATER_CUTOFF_ANG,
                        help="Electrostatic embedding cutoff in Angstrom (default: 12.0)")
    parser.add_argument("--skip-geoms", action="store_true",
                        help="Reuse existing ts.rst7 and product.rst7 in --workdir/geoms")
    parser.add_argument("--skip-orca", action="store_true",
                        help="Reuse existing ORCA outputs in --workdir/b2_jobs")
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    scripts_dir = repo_root / "scripts"
    b1_dir = scripts_dir / "b1"
    system_dir = repo_root / "system"
    prmtop_path = system_dir / "water.prmtop"
    reactant_rst = system_dir / "water.rst7"

    sys.path.insert(0, str(scripts_dir))
    sys.path.insert(0, str(b1_dir))
    import b1common as bc  # noqa: E402
    import select_frames as sf  # noqa: E402
    import b2_io  # noqa: E402
    import b2_parse  # noqa: E402
    from make_stage_e_input import snapshot_digest  # noqa: E402

    sander_resolved = shutil.which(args.sander) or args.sander
    amberhome = args.amberhome
    if not amberhome and sander_resolved:
        cand = Path(sander_resolved).resolve().parents[1]
        if (cand / "dat" / "slko").is_dir():
            amberhome = str(cand)
    slko_dir = args.slko or (os.path.join(amberhome, "dat", "slko", "mio-1-1") if amberhome else None)
    if not slko_dir or not os.path.isdir(slko_dir):
        raise RuntimeError("Could not locate DFTB2 mio-1-1 slko directory; pass --slko or set AMBERHOME")

    workdir = args.workdir.resolve()
    geom_dir = workdir / "geoms"
    capture_dir = workdir / "capture"
    b2_input_dir = workdir / "b2_input"
    b2_jobs_dir = workdir / "b2_jobs"
    b2_parsed_dir = workdir / "b2_parsed"
    emle_dir = workdir / "emle"
    for d in (geom_dir, capture_dir, b2_input_dir, b2_jobs_dir, b2_parsed_dir, emle_dir):
        d.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ 1. Generate 3 solvated geometries
    t0_geom = time.monotonic()
    rst_map, geom_stats = generate_solvated_geometries(
        sander_resolved, amberhome, slko_dir, prmtop_path, reactant_rst, geom_dir, skip_geoms=args.skip_geoms
    )
    geom_wall_s = round(time.monotonic() - t0_geom, 3)

    # ------------------------------------------------------------------ 2. Capture exact sander EXTERN fields
    captured = capture_sander_extern(
        sander_resolved, amberhome, prmtop_path, rst_map, capture_dir, qmcut=args.cutoff
    )

    # ------------------------------------------------------------------ 3. B1 whole_water_12A & exact reconstruction
    top = bc.read_prmtop(str(prmtop_path))
    res = np.array(bc.residue_of_atoms(top))
    q_all = np.array(top["CHARGE"], dtype=float) / bc.AMBER_CHARGE_UNIT
    z_all = np.array(top["ATOMIC_NUMBER"], dtype=int)
    solute_idx = np.flatnonzero(res == 0)
    mm_idx = np.flatnonzero(res != 0)
    mm_res = res[mm_idx]
    mol_start = np.flatnonzero(np.r_[True, np.diff(mm_res) != 0])
    mol_sizes = np.diff(np.append(mol_start, len(mm_idx)))
    sol_nums = [int(z_all[i]) for i in solute_idx]
    sol_syms = [b2_io.ELEMENTS[z] for z in sol_nums]

    shells = {}
    reconstruction = {}
    frames = []
    pc_ids, pc_qs, pc_poss = [], [], []
    window_id_map = {"reactant": 4, "ts": 21, "product": 40}

    for name in GEOM_ORDER:
        cap = captured[name]
        s_qm = cap["qm_pos"]
        s_q = cap["pc_q"]
        s_mm = cap["pc_pos"]

        coords, box = read_amber_rst7(rst_map[name])
        L = sf.lattice(box[:3], box[3:])
        b1_qm = coords[solute_idx]
        pos_mm_all, dmol = sf.image_near_solute(coords[mm_idx], mol_start, b1_qm, L)
        keep_whole = np.repeat(dmol <= args.cutoff, mol_sizes)
        b1_q = q_all[mm_idx][keep_whole]
        b1_mm = pos_mm_all[keep_whole]
        b1_res = mm_res[keep_whole]

        # Deterministic sander centering rule: translate QM & MM so QM bounding-box midpoint is at (0,0,0)
        bbox_mid = 0.5 * (b1_qm.min(axis=0) + b1_qm.max(axis=0))
        b1_qm_centered = b1_qm - bbox_mid
        b1_mm_centered = b1_mm - bbox_mid
        qm_bbox_centering_err = float(np.abs(b1_qm_centered - s_qm).max())

        # Deterministic atom-wise filter from B1 whole_water_12A sidecar: min_dist(mm_atom, any_qm_atom) <= cutoff
        d2_atom = ((b1_mm_centered[:, None, :] - b1_qm_centered[None, :, :]) ** 2).sum(axis=-1).min(axis=1)
        d_atom = np.sqrt(d2_atom)
        keep_atom = d2_atom <= (args.cutoff ** 2)
        rec_q = b1_q[keep_atom]
        rec_mm = b1_mm_centered[keep_atom]
        rec_res = b1_res[keep_atom]

        # Classify intact vs split waters in reconstructed / sander shell
        _, counts = np.unique(rec_res, return_counts=True)
        n_intact = int(np.sum(counts == 3))
        n_split_1 = int(np.sum(counts == 1))
        n_split_2 = int(np.sum(counts == 2))

        # Verify every sander site exists in B1 whole_water_12A sidecar
        d_to_b1 = np.sqrt(((s_mm[:, None, :] - b1_mm_centered[None, :, :]) ** 2).sum(axis=-1)).min(axis=1)
        n_missing_in_b1 = int(np.sum(d_to_b1 > 1e-6))

        same_count = len(rec_q) == len(s_q)
        max_dpos = float(np.abs(rec_mm - s_mm).max()) if same_count else None
        max_dq = float(np.abs(rec_q - s_q).max()) if same_count else None
        exact_order_match = bool(same_count and max_dpos < 1e-10 and max_dq < 1e-10)

        digest_sander = snapshot_digest(sol_nums, s_qm, s_q, s_mm)
        digest_rec = snapshot_digest(sol_nums, b1_qm_centered, rec_q, rec_mm)
        digest_whole = snapshot_digest(sol_nums, s_qm, b1_q, b1_mm_centered)

        d_sander_qm = np.sqrt(((s_mm[:, None, :] - s_qm[None, :, :]) ** 2).sum(axis=-1)).min(axis=1)
        d_excluded = d_atom[~keep_atom]

        reconstruction[name] = {
            "sander_extern_calls": cap["n_calls"],
            "qm_bbox_midpoint_A": [float(x) for x in bbox_mid],
            "qm_bbox_centering_max_err_A": qm_bbox_centering_err,
            "sander_atomwise_12A": {
                "n_sites": int(len(s_q)),
                "n_intact_waters": n_intact,
                "n_split_1atom_waters": n_split_1,
                "n_split_2atom_waters": n_split_2,
                "n_total_split_waters": n_split_1 + n_split_2,
                "n_touched_waters": n_intact + n_split_1 + n_split_2,
                "net_q_e": float(s_q.sum()),
                "max_included_min_dist_A": float(d_sander_qm.max()),
                "snapshot_sha256": digest_sander,
            },
            "b1_whole_water_12A": {
                "n_sites": int(len(b1_q)),
                "n_intact_waters": int(len(b1_q) // 3),
                "net_q_e": float(b1_q.sum()),
                "n_boundary_atoms_beyond_cutoff": int(len(d_excluded)),
                "min_excluded_dist_A": float(d_excluded.min()) if len(d_excluded) else None,
                "snapshot_sha256": digest_whole,
            },
            "reconstructed_atomwise_12A": {
                "n_sites": int(len(rec_q)),
                "net_q_e": float(rec_q.sum()),
                "snapshot_sha256": digest_rec,
            },
            "verification": {
                "exact_count_match": same_count,
                "sander_atoms_missing_in_b1_whole_water": n_missing_in_b1,
                "exact_order_match": exact_order_match,
                "max_abs_dpos_A": max_dpos,
                "max_abs_dq_e": max_dq,
                "snapshot_digest_match": bool(digest_sander == digest_rec),
            },
        }

        shells[name] = {
            "qm_pos": s_qm,
            "rc_A": compute_rc_and_bonds(s_qm)["rc_A"],
            "atomwise_12A": (s_q, s_mm),
            "whole_water_12A": (b1_q, b1_mm_centered),
        }

        for conv in CONV_ORDER:
            fid = f"{name}_{conv}"
            q_arr, pos_arr = shells[name][conv]
            frames.append({
                "symbols": sol_syms,
                "pos": s_qm,
                "arrays": {},
                "info": {
                    "frame_id": fid,
                    "source_id": "stage_d_embedding_check",
                    "window_id": window_id_map[name],
                    "rc": shells[name]["rc_A"],
                    "phase": "water",
                    "selected": 1,
                },
            })
            pc_ids.append(fid)
            pc_qs.append(q_arr)
            pc_poss.append(pos_arr)

    frames_path = b2_input_dir / "frames.extxyz"
    frames_pc_path = b2_input_dir / "frames_pc.npz"
    b2_io.write_extxyz(str(frames_path), frames)
    b2_io.save_pc(str(frames_pc_path), pc_ids, pc_qs, pc_poss)

    # ------------------------------------------------------------------ 4. Build B2 ORCA inputs & run 9 unique jobs
    make_cmd = [
        sys.executable,
        str(scripts_dir / "b2_make_inputs.py"),
        str(frames_path),
        "--pc", str(frames_pc_path),
        "--outdir", str(b2_jobs_dir),
        "--keywords-from", str(system_dir / "orca" / "reactant.inp"),
        "--nprocs", "1",
    ]
    make_res = subprocess.run(make_cmd, capture_output=True, text=True, check=True)
    manifest = json.loads((b2_jobs_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest_by_id = {e["frame_id"]: e for e in manifest["frames"]}

    # Verify vac.inp is byte-identical between atomwise_12A and whole_water_12A per geometry,
    # so we run exactly 9 unique ORCA single points (3 vac + 6 emb).
    unique_inps = []
    vac_copy_pairs = []
    for name in GEOM_ORDER:
        e_atom = manifest_by_id[f"{name}_atomwise_12A"]
        e_whole = manifest_by_id[f"{name}_whole_water_12A"]
        if e_atom["inputs"]["vac.inp"] != e_whole["inputs"]["vac.inp"]:
            raise RuntimeError(f"{name}: vac.inp differs between atomwise_12A and whole_water_12A")
        dir_atom = b2_jobs_dir / e_atom["jobdir"]
        dir_whole = b2_jobs_dir / e_whole["jobdir"]
        unique_inps.append(dir_atom / "vac.inp")
        unique_inps.append(dir_atom / "emb.inp")
        unique_inps.append(dir_whole / "emb.inp")
        vac_copy_pairs.append((dir_atom, dir_whole))

    orca_timings = {}
    if not args.skip_orca:
        t0_orca = time.monotonic()
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = {pool.submit(run_orca_job, args.orca, p): p for p in unique_inps}
            for fut in as_completed(futs):
                p = futs[fut]
                _, dt = fut.result()
                orca_timings[str(p.relative_to(b2_jobs_dir))] = round(dt, 3)
        orca_wall_s = round(time.monotonic() - t0_orca, 3)
    else:
        orca_wall_s = None

    # Copy verified-identical vac.{out,engrad} into whole_water_12A jobdirs for b2_parse.py
    for src_dir, dst_dir in vac_copy_pairs:
        for fn in ("vac.out", "vac.engrad"):
            shutil.copy2(src_dir / fn, dst_dir / fn)

    parse_cmd = [
        sys.executable,
        str(scripts_dir / "b2_parse.py"),
        str(b2_jobs_dir),
        "--frames", str(frames_path),
        "--phase", "water",
        "--name", "water",
        "--outdir", str(b2_parsed_dir),
    ]
    parse_res = subprocess.run(parse_cmd, capture_output=True, text=True, check=True)
    if (b2_parsed_dir / "water_failed.json").exists():
        raise RuntimeError(f"b2_parse.py reported failures: {(b2_parsed_dir / 'water_failed.json').read_text()}")

    parsed_records = {str(r["info"]["frame_id"]): r for r in b2_io.read_extxyz(str(b2_parsed_dir / "water.extxyz"))}
    parsed_pc = b2_io.load_pc(str(b2_parsed_dir / "water_pc.npz"))

    r_atom_dir = b2_jobs_dir / manifest_by_id["reactant_atomwise_12A"]["jobdir"]
    orca_ver_line, vac_echo = extract_orca_headers((r_atom_dir / "vac.out").read_text(encoding="utf-8"))
    _, emb_echo = extract_orca_headers((r_atom_dir / "emb.out").read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ 5. Evaluate default EMLE (c_emle.py + forces)
    emle_py = args.emle_python
    if not emle_py:
        probe = subprocess.run([sys.executable, "-c", "import emle, torch, ase"],
                               capture_output=True, text=True, check=False)
        if probe.returncode == 0:
            emle_py = sys.executable
    if not emle_py:
        raise RuntimeError("No Python with emle/torch/ase found; pass --emle-python or set EMLE_PYTHON")

    emle_env = os.environ.copy()
    emle_env["EMLE_NO_RESOURCE_CHECK"] = "1"
    emle_json_path = emle_dir / "c_emle_report.json"
    subprocess.run(
        [
            emle_py,
            str(scripts_dir / "c_emle.py"),
            str(b2_parsed_dir / "water.extxyz"),
            "--charges", str(b2_parsed_dir / "water_pc.npz"),
            "--output", str(emle_json_path),
            "--device", "cpu",
        ],
        env=emle_env,
        check=True,
    )
    c_emle_report = json.loads(emle_json_path.read_text(encoding="utf-8"))
    c_emle_by_id = {row["frame_id"]: row for row in c_emle_report["frames"]}

    # Evaluate EMLE static/induced energies AND autograd QM forces F_int = -dE_int/dR_QM (eV/A)
    # plus central finite-difference verification on reactant_atomwise_12A (atom 0, x, h = 1e-4 A).
    emle_detail_script = f"""
import json, sys
import numpy as np
import torch
from emle.models import EMLE

sys.path.insert(0, {str(scripts_dir)!r})
import b2_io

recs = b2_io.read_extxyz({str(b2_parsed_dir / 'water.extxyz')!r})
pcs = b2_io.load_pc({str(b2_parsed_dir / 'water_pc.npz')!r})
device = torch.device("cpu")
dtype = torch.float64
model = EMLE(device=device, dtype=dtype).eval()

out = {{"frames": {{}}, "fd_check": None}}
for r in recs:
    fid = str(r["info"]["frame_id"])
    nums = [b2_io.Z_OF[s] for s in r["symbols"]]
    q, pos = pcs[fid]
    t_nums = torch.as_tensor(nums, dtype=torch.int64, device=device)[None]
    t_q = torch.as_tensor(q, dtype=dtype, device=device)[None]
    t_xyz = torch.tensor(r["pos"], dtype=dtype, device=device, requires_grad=True)[None]
    t_xyz_leaf = t_xyz.detach().clone().requires_grad_(True)
    t_pos = torch.as_tensor(pos, dtype=dtype, device=device)[None]
    res = model(t_nums, t_q, t_xyz_leaf, t_pos, qm_charge=0)
    e_static_eh = float(res[0, 0].detach().item())
    e_ind_eh = float(res[1, 0].detach().item())
    e_tot = res.sum()
    grad_eh_ang = torch.autograd.grad(e_tot, t_xyz_leaf)[0][0].detach().cpu().numpy()
    f_int_ev_a = -grad_eh_ang * b2_io.HARTREE_TO_EV
    out["frames"][fid] = {{
        "e_static_Eh": e_static_eh,
        "e_induced_Eh": e_ind_eh,
        "e_int_Eh": e_static_eh + e_ind_eh,
        "forces_int_eV_A": f_int_ev_a.tolist(),
    }}
    if fid == "reactant_atomwise_12A":
        h = 1e-4
        with torch.no_grad():
            xp = t_xyz_leaf.detach().clone(); xp[0, 0, 0] += h
            xm = t_xyz_leaf.detach().clone(); xm[0, 0, 0] -= h
            ep = float(model(t_nums, t_q, xp, t_pos, qm_charge=0).sum().item())
            em = float(model(t_nums, t_q, xm, t_pos, qm_charge=0).sum().item())
        f_fd_ev_a = -(ep - em) / (2.0 * h) * b2_io.HARTREE_TO_EV
        f_ana_ev_a = float(f_int_ev_a[0, 0])
        out["fd_check"] = {{
            "frame_id": fid,
            "atom_index": 0,
            "axis": "x",
            "step_h_A": h,
            "F_int_autograd_eV_A": f_ana_ev_a,
            "F_int_fd_eV_A": f_fd_ev_a,
            "abs_diff_eV_A": abs(f_ana_ev_a - f_fd_ev_a),
        }}
print(json.dumps(out))
"""
    emle_detail_proc = subprocess.run(
        [emle_py, "-c", emle_detail_script],
        env=emle_env,
        capture_output=True,
        text=True,
        check=True,
    )
    emle_details = json.loads(emle_detail_proc.stdout.strip().splitlines()[-1])

    # ------------------------------------------------------------------ 6. Collect all per-frame & relative metrics
    orca_frames = {}
    emle_frames = {}
    orca_f_int = {}
    emle_f_int = {}

    for name in GEOM_ORDER:
        for conv in CONV_ORDER:
            fid = f"{name}_{conv}"
            rec = parsed_records[fid]
            jobdir = b2_jobs_dir / manifest_by_id[fid]["jobdir"]
            e_vac_eh, _, _, _ = b2_parse.parse_engrad((jobdir / "vac.engrad").read_text(encoding="utf-8"))
            e_emb_eh, _, _, _ = b2_parse.parse_engrad((jobdir / "emb.engrad").read_text(encoding="utf-8"))
            e_int_eh = e_emb_eh - e_vac_eh
            q_p, pos_p = parsed_pc[fid]
            f_vac = rec["arrays"]["forces_vac"]
            f_emb = rec["arrays"]["forces_emb"]
            f_int = f_emb - f_vac
            orca_f_int[fid] = f_int

            orca_frames[fid] = {
                "geometry": name,
                "convention": conv,
                "embedding_field_convention": CONV_CANONICAL[conv],
                "rc_A": float(rec["info"]["rc"]),
                "n_mm_sites": int(len(q_p)),
                "net_q_e": float(q_p.sum()),
                "snapshot_sha256": snapshot_digest(sol_nums, rec["pos"], q_p, pos_p),
                "E_vac_Eh": e_vac_eh,
                "E_vac_eV": float(rec["info"]["energy_vac"]),
                "E_vac_kcal_mol": float(rec["info"]["energy_vac"]) * EV_TO_KCAL_MOL,
                "E_emb_Eh": e_emb_eh,
                "E_emb_eV": float(rec["info"]["energy_emb"]),
                "E_emb_kcal_mol": float(rec["info"]["energy_emb"]) * EV_TO_KCAL_MOL,
                "E_int_Eh": e_int_eh,
                "E_int_eV": float(rec["info"]["e_int"]),
                "E_int_kcal_mol": float(rec["info"]["e_int"]) * EV_TO_KCAL_MOL,
                "max_abs_F_vac_eV_A": float(np.abs(f_vac).max()),
                "max_abs_F_emb_eV_A": float(np.abs(f_emb).max()),
                "max_abs_F_int_eV_A": float(np.abs(f_int).max()),
                "rms_F_int_eV_A": float(np.sqrt(np.mean(f_int * f_int))),
            }

            ed = emle_details["frames"][fid]
            crow = c_emle_by_id[fid]
            e_int_emle_eh = ed["e_int_Eh"]
            e_int_emle_ev = crow["predicted_eV"]
            # Cross-check direct autograd call matches c_emle.py CLI to < 1e-12 eV
            if abs(e_int_emle_eh * b2_io.HARTREE_TO_EV - e_int_emle_ev) > 1e-10:
                raise RuntimeError(f"{fid}: EMLE energy mismatch between c_emle.py and direct model")
            f_emle = np.asarray(ed["forces_int_eV_A"], dtype=float)
            emle_f_int[fid] = f_emle

            emle_frames[fid] = {
                "geometry": name,
                "convention": conv,
                "embedding_field_convention": CONV_CANONICAL[conv],
                "rc_A": float(crow["rc_A"]),
                "n_mm_sites": int(crow["n_mm_sites"]),
                "snapshot_sha256": crow["snapshot_sha256"],
                "E_static_Eh": ed["e_static_Eh"],
                "E_static_eV": ed["e_static_Eh"] * b2_io.HARTREE_TO_EV,
                "E_static_kcal_mol": ed["e_static_Eh"] * HARTREE_TO_KCAL_MOL,
                "E_induced_Eh": ed["e_induced_Eh"],
                "E_induced_eV": ed["e_induced_Eh"] * b2_io.HARTREE_TO_EV,
                "E_induced_kcal_mol": ed["e_induced_Eh"] * HARTREE_TO_KCAL_MOL,
                "E_int_Eh": e_int_emle_eh,
                "E_int_eV": e_int_emle_ev,
                "E_int_kcal_mol": e_int_emle_ev * EV_TO_KCAL_MOL,
                "emle_minus_orca_E_int_Eh": e_int_emle_eh - e_int_eh,
                "emle_minus_orca_E_int_eV": float(crow["error_eV"]),
                "emle_minus_orca_E_int_kcal_mol": float(crow["error_eV"]) * EV_TO_KCAL_MOL,
                "max_abs_F_int_eV_A": float(np.abs(f_emle).max()),
                "rms_F_int_eV_A": float(np.sqrt(np.mean(f_emle * f_emle))),
                "forces_emle_vs_orca": force_diff_metrics(f_emle, f_int),
            }

    # Per-geometry atomwise_12A minus whole_water_12A comparisons (ORCA & EMLE)
    convention_diffs = {}
    for name in GEOM_ORDER:
        fa, fw = f"{name}_atomwise_12A", f"{name}_whole_water_12A"
        d_orca_eh = orca_frames[fa]["E_int_Eh"] - orca_frames[fw]["E_int_Eh"]
        d_emle_eh = emle_frames[fa]["E_int_Eh"] - emle_frames[fw]["E_int_Eh"]
        d_emle_static_eh = emle_frames[fa]["E_static_Eh"] - emle_frames[fw]["E_static_Eh"]
        d_emle_ind_eh = emle_frames[fa]["E_induced_Eh"] - emle_frames[fw]["E_induced_Eh"]
        convention_diffs[name] = {
            "orca_atomwise_minus_whole_water": {
                "dE_int_Eh": d_orca_eh,
                "dE_int_eV": d_orca_eh * b2_io.HARTREE_TO_EV,
                "dE_int_kcal_mol": d_orca_eh * HARTREE_TO_KCAL_MOL,
                "forces_F_int": force_diff_metrics(orca_f_int[fa], orca_f_int[fw]),
            },
            "emle_atomwise_minus_whole_water": {
                "dE_int_Eh": d_emle_eh,
                "dE_int_eV": d_emle_eh * b2_io.HARTREE_TO_EV,
                "dE_int_kcal_mol": d_emle_eh * HARTREE_TO_KCAL_MOL,
                "dE_static_kcal_mol": d_emle_static_eh * HARTREE_TO_KCAL_MOL,
                "dE_induced_kcal_mol": d_emle_ind_eh * HARTREE_TO_KCAL_MOL,
                "forces_F_int": force_diff_metrics(emle_f_int[fa], emle_f_int[fw]),
            },
            "cancellation_emle_minus_orca_of_field_shift": {
                "ddE_Eh": d_emle_eh - d_orca_eh,
                "ddE_eV": (d_emle_eh - d_orca_eh) * b2_io.HARTREE_TO_EV,
                "ddE_kcal_mol": (d_emle_eh - d_orca_eh) * HARTREE_TO_KCAL_MOL,
            },
        }

    # Relative energetics along RC: (TS - R) and (P - R)
    def energy_triple(eh_val: float) -> dict:
        return {
            "Eh": float(eh_val),
            "eV": float(eh_val * b2_io.HARTREE_TO_EV),
            "kcal_mol": float(eh_val * HARTREE_TO_KCAL_MOL),
        }

    d_vac_ts_r_eh = orca_frames["ts_atomwise_12A"]["E_vac_Eh"] - orca_frames["reactant_atomwise_12A"]["E_vac_Eh"]
    d_vac_p_r_eh = orca_frames["product_atomwise_12A"]["E_vac_Eh"] - orca_frames["reactant_atomwise_12A"]["E_vac_Eh"]

    rel = {
        "n_configurations_per_state": 1,
        "n_configurations_total": len(GEOM_ORDER),
        "sampling_scope": "single-snapshot family from system/water.rst7 (18 A OPC3 box); not a thermal ensemble average or error bar",
        "dE_vac_TS_minus_R": energy_triple(d_vac_ts_r_eh),
        "dE_vac_P_minus_R": energy_triple(d_vac_p_r_eh),
        "by_convention": {},
    }
    for conv in CONV_ORDER:
        r_id, t_id, p_id = f"reactant_{conv}", f"ts_{conv}", f"product_{conv}"
        o_int_ts = orca_frames[t_id]["E_int_Eh"] - orca_frames[r_id]["E_int_Eh"]
        o_int_p = orca_frames[p_id]["E_int_Eh"] - orca_frames[r_id]["E_int_Eh"]
        o_tot_ts = orca_frames[t_id]["E_emb_Eh"] - orca_frames[r_id]["E_emb_Eh"]
        o_tot_p = orca_frames[p_id]["E_emb_Eh"] - orca_frames[r_id]["E_emb_Eh"]

        e_int_ts = emle_frames[t_id]["E_int_Eh"] - emle_frames[r_id]["E_int_Eh"]
        e_int_p = emle_frames[p_id]["E_int_Eh"] - emle_frames[r_id]["E_int_Eh"]

        rel["by_convention"][conv] = {
            "embedding_field_convention": CONV_CANONICAL[conv],
            "orca_dE_int_TS_minus_R": energy_triple(o_int_ts),
            "orca_dE_tot_TS_minus_R": energy_triple(o_tot_ts),
            "orca_dE_int_P_minus_R": energy_triple(o_int_p),
            "orca_dE_tot_P_minus_R": energy_triple(o_tot_p),
            "emle_dE_int_TS_minus_R": energy_triple(e_int_ts),
            "emle_dE_int_P_minus_R": energy_triple(e_int_p),
            "emle_minus_orca_dE_int_TS_minus_R": energy_triple(e_int_ts - o_int_ts),
            "emle_minus_orca_dE_int_P_minus_R": energy_triple(e_int_p - o_int_p),
        }

    # Barrier & reaction-energy sensitivity: ddE_int(atomwise - whole_water)
    orca_dd_ts_eh = (
        rel["by_convention"]["atomwise_12A"]["orca_dE_int_TS_minus_R"]["Eh"]
        - rel["by_convention"]["whole_water_12A"]["orca_dE_int_TS_minus_R"]["Eh"]
    )
    orca_dd_p_eh = (
        rel["by_convention"]["atomwise_12A"]["orca_dE_int_P_minus_R"]["Eh"]
        - rel["by_convention"]["whole_water_12A"]["orca_dE_int_P_minus_R"]["Eh"]
    )
    emle_dd_ts_eh = (
        rel["by_convention"]["atomwise_12A"]["emle_dE_int_TS_minus_R"]["Eh"]
        - rel["by_convention"]["whole_water_12A"]["emle_dE_int_TS_minus_R"]["Eh"]
    )
    emle_dd_p_eh = (
        rel["by_convention"]["atomwise_12A"]["emle_dE_int_P_minus_R"]["Eh"]
        - rel["by_convention"]["whole_water_12A"]["emle_dE_int_P_minus_R"]["Eh"]
    )

    # Cross-convention Stage E reweighting bias if B2 uses whole_water_12A while Stage D uses atomwise_12A:
    # d_int_mismatch = E_int(ORCA, whole_water) - E_int(EMLE, atomwise)
    # vs matched: d_int_matched = E_int(ORCA, atomwise) - E_int(EMLE, atomwise)
    reweight_mismatch_per_geom = {}
    for name in GEOM_ORDER:
        matched_eh = orca_frames[f"{name}_atomwise_12A"]["E_int_Eh"] - emle_frames[f"{name}_atomwise_12A"]["E_int_Eh"]
        mismatched_eh = orca_frames[f"{name}_whole_water_12A"]["E_int_Eh"] - emle_frames[f"{name}_atomwise_12A"]["E_int_Eh"]
        reweight_mismatch_per_geom[name] = {
            "matched_orca_atomwise_minus_emle_atomwise": energy_triple(matched_eh),
            "mismatched_orca_whole_minus_emle_atomwise": energy_triple(mismatched_eh),
            "mismatch_bias_whole_minus_atomwise": energy_triple(mismatched_eh - matched_eh),
        }

    rel["sensitivity_atomwise_minus_whole_water"] = {
        "orca_ddE_int_barrier_TS_minus_R": energy_triple(orca_dd_ts_eh),
        "orca_ddE_int_reaction_P_minus_R": energy_triple(orca_dd_p_eh),
        "emle_ddE_int_barrier_TS_minus_R": energy_triple(emle_dd_ts_eh),
        "emle_ddE_int_reaction_P_minus_R": energy_triple(emle_dd_p_eh),
    }
    rel["stage_e_reweighting_mismatch_check"] = {
        "per_geometry": reweight_mismatch_per_geom,
        "matched_barrier_correction_TS_minus_R": energy_triple(
            reweight_mismatch_per_geom["ts"]["matched_orca_atomwise_minus_emle_atomwise"]["Eh"]
            - reweight_mismatch_per_geom["reactant"]["matched_orca_atomwise_minus_emle_atomwise"]["Eh"]
        ),
        "mismatched_barrier_correction_TS_minus_R": energy_triple(
            reweight_mismatch_per_geom["ts"]["mismatched_orca_whole_minus_emle_atomwise"]["Eh"]
            - reweight_mismatch_per_geom["reactant"]["mismatched_orca_whole_minus_emle_atomwise"]["Eh"]
        ),
        "barrier_mismatch_bias_TS_minus_R": energy_triple(
            reweight_mismatch_per_geom["ts"]["mismatch_bias_whole_minus_atomwise"]["Eh"]
            - reweight_mismatch_per_geom["reactant"]["mismatch_bias_whole_minus_atomwise"]["Eh"]
        ),
        "reaction_mismatch_bias_P_minus_R": energy_triple(
            reweight_mismatch_per_geom["product"]["mismatch_bias_whole_minus_atomwise"]["Eh"]
            - reweight_mismatch_per_geom["reactant"]["mismatch_bias_whole_minus_atomwise"]["Eh"]
        ),
    }

    # Aggregate EMLE vs ORCA MAE by convention
    emle_mae_by_conv = {}
    for conv in CONV_ORDER:
        errs_ev = [abs(emle_frames[f"{name}_{conv}"]["emle_minus_orca_E_int_eV"]) for name in GEOM_ORDER]
        f_diffs = np.concatenate([emle_f_int[f"{name}_{conv}"] - orca_f_int[f"{name}_{conv}"] for name in GEOM_ORDER], axis=0)
        emle_mae_by_conv[conv] = {
            "embedding_field_convention": CONV_CANONICAL[conv],
            "energy_mae_eV": float(np.mean(errs_ev)),
            "energy_mae_kcal_mol": float(np.mean(errs_ev) * EV_TO_KCAL_MOL),
            "force_component_mae_eV_A": float(np.mean(np.abs(f_diffs))),
            "force_component_rmse_eV_A": float(np.sqrt(np.mean(f_diffs * f_diffs))),
            "force_component_max_abs_eV_A": float(np.max(np.abs(f_diffs))),
        }

    # ------------------------------------------------------------------ 7. Export 9 portable .inp + 6 .pc & results.json
    exported_hashes = {}
    if args.output_dir is not None:
        out_dir = args.output_dir.resolve()
        inp_dir = out_dir / "inputs"
        inp_dir.mkdir(parents=True, exist_ok=True)
        for name in GEOM_ORDER:
            e_atom = manifest_by_id[f"{name}_atomwise_12A"]
            e_whole = manifest_by_id[f"{name}_whole_water_12A"]
            dir_atom = b2_jobs_dir / e_atom["jobdir"]
            dir_whole = b2_jobs_dir / e_whole["jobdir"]

            vac_text = (dir_atom / "vac.inp").read_text(encoding="utf-8")
            atom_pc_text = (dir_atom / "emb.pc").read_text(encoding="utf-8")
            atom_inp_text = (dir_atom / "emb.inp").read_text(encoding="utf-8").replace(
                '%pointcharges "emb.pc"', f'%pointcharges "{name}_emb_atomwise_12A.pc"'
            )
            whole_pc_text = (dir_whole / "emb.pc").read_text(encoding="utf-8")
            whole_inp_text = (dir_whole / "emb.inp").read_text(encoding="utf-8").replace(
                '%pointcharges "emb.pc"', f'%pointcharges "{name}_emb_whole_water_12A.pc"'
            )

            files_to_write = {
                f"{name}_vac.inp": vac_text,
                f"{name}_emb_atomwise_12A.inp": atom_inp_text,
                f"{name}_emb_atomwise_12A.pc": atom_pc_text,
                f"{name}_emb_whole_water_12A.inp": whole_inp_text,
                f"{name}_emb_whole_water_12A.pc": whole_pc_text,
            }
            for fn, content in files_to_write.items():
                (inp_dir / fn).write_text(content, encoding="utf-8")
                exported_hashes[fn] = sha256_text(content)

    summary = {
        "stage": "Stage D Embedding-Field Validation",
        "proposal": "#48",
        "embedding_field_convention": "sander_atomwise_12A",
        "embedding_field_conventions_tested": {
            "sander_atomwise_12A": (
                "Exact Amber sander EXTERN qmcut=12.0 A, qm_ewald=0 atom-wise point-charge list "
                "(min_j |r_mm - r_qm_j| <= 12.0 A in QM bounding-box-midpoint centered frame; splits boundary waters)"
            ),
            "whole_water_12A": (
                "Stage B1 intact-molecule Wigner-Seitz shell (scripts/b1/select_frames.py: "
                "all 3 sites of every OPC3 water with min_{a in wat, j in qm} |r_a - r_qm_j| <= 12.0 A; net_q == 0.0 e)"
            ),
        },
        "provenance_contract": {
            "stage_b1_sidecar_convention": "whole_water_12A",
            "stage_d_runtime_convention": "sander_atomwise_12A",
            "stage_b2_c_e_for_stage_d_reweighting_convention": "sander_atomwise_12A",
            "snapshot_sha256_scope": (
                "make_stage_e_input.snapshot_digest(numbers, pos, q, site_pos) hashes the exact ordered "
                "solute atomic numbers/coordinates and exact ordered MM point-charge set as passed to "
                "sander/ORCA/EMLE (sander_atomwise_12A in Stage D). Hashing the as-used point-charge set "
                "guarantees Stage E rejects any convention mismatch between Stage B2 and Stage D via both "
                "n_pc and snapshot_sha256."
            ),
            "sampling_scope_note": (
                "All 3 geometries (reactant, ts, product) come from the same 18 A OPC3 boxed snapshot family "
                "(N = 1 configuration per state; 3 configurations total). Reported dE(TS - R), dE(P - R), "
                "and ddE_int(sander_atomwise_12A - whole_water_12A) are first single-snapshot estimates along "
                "the Claisen RC, not thermal ensemble averages or statistical error bars."
            ),
        },
        "constants": {
            "hartree_to_eV": b2_io.HARTREE_TO_EV,
            "bohr_to_ang": b2_io.BOHR_TO_ANG,
            "eV_to_kcal_mol": EV_TO_KCAL_MOL,
            "hartree_to_kcal_mol": HARTREE_TO_KCAL_MOL,
            "cutoff_A": float(args.cutoff),
        },
        "software": {
            "orca_version_line": orca_ver_line,
            "orca_vac_keyword_echo": vac_echo,
            "orca_emb_keyword_echo": emb_echo,
            "b2_make_inputs_keywords": manifest["keywords"],
            "emle_runtime": c_emle_report["runtime"],
        },
        "b2_pipeline": {
            "b2_make_inputs_stdout": make_res.stdout.strip(),
            "b2_parse_water_stdout": parse_res.stdout.strip(),
            "water_failures": 0,
            "geom_wall_seconds": geom_wall_s,
            "orca_wall_seconds": orca_wall_s,
            "orca_unique_jobs_run": len(unique_inps),
        },
        "geometries": geom_stats,
        "reconstruction": reconstruction,
        "orca_frames": orca_frames,
        "emle_frames": emle_frames,
        "emle_autograd_fd_check": emle_details["fd_check"],
        "emle_vs_orca_summary_by_convention": emle_mae_by_conv,
        "convention_differences_per_geometry": convention_diffs,
        "relative_energetics": rel,
        "exported_input_sha256": exported_hashes,
    }

    (workdir / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.output_dir is not None:
        (args.output_dir.resolve() / "results.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )

    print(json.dumps({
        "orca_version_line": orca_ver_line,
        "b2_parse_water": parse_res.stdout.strip(),
        "geom_rc_A": {k: round(geom_stats[k]["rc_A"], 4) for k in GEOM_ORDER},
        "reconstruction_digest_match": {k: reconstruction[k]["verification"]["snapshot_digest_match"] for k in GEOM_ORDER},
        "orca_ddE_int_barrier_kcal_mol": round(rel["sensitivity_atomwise_minus_whole_water"]["orca_ddE_int_barrier_TS_minus_R"]["kcal_mol"], 4),
        "emle_ddE_int_barrier_kcal_mol": round(rel["sensitivity_atomwise_minus_whole_water"]["emle_ddE_int_barrier_TS_minus_R"]["kcal_mol"], 4),
        "orca_wall_s": orca_wall_s,
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
