#!/usr/bin/env python3
"""Classically equilibrate the solvated AVE/OPC3 box at 300 K, 1 bar.

Protocol:
  1. OpenMM: energy minimization (heavy-atom restraint k = 5 kcal/(mol*A^2)).
  2. OpenMM: 50 ps NVT heating (10 -> 300 K, dt = 2 fs, LangevinMiddleIntegrator).
  3. OpenMM: 500 ps NPT (300 K, 1 bar, heavy-atom restraint k = 2 kcal/(mol*A^2)).
  4. OpenMM: 500 ps NPT (300 K, 1 bar, RC restraint k_amber = 50 kcal/(mol*A^2)).
  5. Amber sander: 20 ps NPT validation (300 K, 1 bar, dt = 1 fs, SHAKE on water
     only via noshakemask=':1', generalized distance NMR RC restraint
     iat=3,4,1,6, rstwt=1.0,-1.0, rk2=rk3=50.0 kcal/(mol*A^2)) producing native
     Amber ASCII restart water.rst7.

Requires OpenMM >= 8.0 and AmberTools sander on PATH.
"""

import argparse
import math
import pathlib
import subprocess
import tempfile

import numpy as np
import openmm
import openmm.app as app
import openmm.unit as unit

AMU_PER_A3_TO_G_CM3 = 1.66053906660
OCT_ANGLE_DEG = 109.4712190


def format_6f12_7(arr: np.ndarray) -> str:
    flat = arr.reshape(-1)
    return "\n".join(
        "".join(f"{x:12.7f}" for x in flat[i : i + 6]) for i in range(0, len(flat), 6)
    )


def write_amber_rst7(
    path: pathlib.Path,
    pos_a: np.ndarray,
    vel_nm_ps: np.ndarray,
    vol_a3: float,
    time_ps: float,
    title: str = "AVE in OPC3 water equilibrated 1 ns NPT (OpenMM)",
) -> None:
    vel_amber = vel_nm_ps * (10.0 / 20.455)  # A / (1/20.455 ps)
    L_oct = (vol_a3 * 3.0 * math.sqrt(3.0) / 4.0) ** (1.0 / 3.0)
    box_line = "".join(f"{x:12.7f}" for x in [L_oct, L_oct, L_oct, OCT_ANGLE_DEG, OCT_ANGLE_DEG, OCT_ANGLE_DEG])
    text = (
        f"{title}\n"
        f"{len(pos_a):5d}{time_ps:15.7e}\n"
        + format_6f12_7(pos_a) + "\n"
        + format_6f12_7(vel_amber) + "\n"
        + box_line + "\n"
    )
    path.write_text(text)


def main() -> None:
    p = argparse.ArgumentParser(description="Equilibrate solvated AVE/OPC3 box with OpenMM + sander.")
    p.add_argument("--prmtop", type=pathlib.Path, default=pathlib.Path("system/water.prmtop"))
    p.add_argument("--inpcrd", type=pathlib.Path, default=pathlib.Path("system/water_init.rst7"))
    p.add_argument("--out-rst7", type=pathlib.Path, default=pathlib.Path("system/water.rst7"))
    p.add_argument("--platform", type=str, default="CUDA", help="OpenMM platform (CUDA, OpenCL, CPU)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    prmtop = app.AmberPrmtopFile(str(args.prmtop))
    inpcrd = app.AmberInpcrdFile(str(args.inpcrd))
    pos0 = inpcrd.positions.value_in_unit(unit.nanometer)
    rc0 = (np.linalg.norm(np.array(pos0[2]) - np.array(pos0[3]))
           - np.linalg.norm(np.array(pos0[0]) - np.array(pos0[5]))) * 10.0

    system = prmtop.createSystem(
        nonbondedMethod=app.PME,
        nonbondedCutoff=0.9 * unit.nanometer,
        constraints=app.HBonds,
        rigidWater=True,
        ewaldErrorTolerance=1e-4,
    )

    pos_restraint = openmm.CustomExternalForce("k_pos * periodicdistance(x, y, z, x0, y0, z0)^2")
    pos_restraint.addGlobalParameter("k_pos", 5.0 * 4.184 * 100.0)
    pos_restraint.addPerParticleParameter("x0")
    pos_restraint.addPerParticleParameter("y0")
    pos_restraint.addPerParticleParameter("z0")
    for idx in range(6):
        pos_restraint.addParticle(idx, [pos0[idx][0], pos0[idx][1], pos0[idx][2]])
    system.addForce(pos_restraint)

    rc_restraint = openmm.CustomCompoundBondForce(
        4, "k_rc * ((distance(p1, p2) - distance(p3, p4)) - rc_target)^2"
    )
    rc_restraint.addGlobalParameter("k_rc", 0.0)
    rc_restraint.addGlobalParameter("rc_target", rc0 * 0.1)  # nm
    rc_restraint.addBond([2, 3, 0, 5], [])  # 0-based O3, C4, C1, C6
    system.addForce(rc_restraint)

    barostat = openmm.MonteCarloBarostat(1.0 * unit.bar, 300.0 * unit.kelvin, 0)
    system.addForce(barostat)

    integrator = openmm.LangevinMiddleIntegrator(
        10.0 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds
    )
    integrator.setRandomNumberSeed(args.seed)

    available = [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())]
    plat_name = args.platform if args.platform in available else "CPU"
    platform = openmm.Platform.getPlatformByName(plat_name)
    props = {"Precision": "mixed"} if plat_name in ("CUDA", "OpenCL") else {}
    sim = app.Simulation(prmtop.topology, system, integrator, platform, props)
    sim.context.setPositions(inpcrd.positions)
    sim.context.setPeriodicBoxVectors(*inpcrd.boxVectors)

    sim.minimizeEnergy(maxIterations=2000)

    # 50 ps NVT heating (10 -> 300 K)
    sim.context.setVelocitiesToTemperature(10.0 * unit.kelvin, args.seed)
    for i in range(25):
        integrator.setTemperature((10.0 + 290.0 * (i + 1) / 25.0) * unit.kelvin)
        sim.step(1000)

    # 500 ps NPT with heavy-atom restraint k = 2 kcal/(mol*A^2)
    sim.context.setParameter("k_pos", 2.0 * 4.184 * 100.0)
    barostat.setFrequency(25)
    sim.context.reinitialize(preserveState=True)
    sim.step(250000)

    # 500 ps NPT with RC restraint k_amber = 50 kcal/(mol*A^2)
    sim.context.setParameter("k_pos", 0.0)
    sim.context.setParameter("k_rc", 50.0 * 4.184 * 100.0)
    sim.step(250000)

    st = sim.context.getState(getPositions=True, getVelocities=True, enforcePeriodicBox=True)
    pos_a = st.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
    vel_nm_ps = st.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond)
    vol_a3 = st.getPeriodicBoxVolume().value_in_unit(unit.angstrom**3)

    with tempfile.TemporaryDirectory(prefix="ave_sander_") as tmp:
        tmp_dir = pathlib.Path(tmp)
        eq_rst = tmp_dir / "water_openmm_eq.rst7"
        write_amber_rst7(eq_rst, pos_a, vel_nm_ps, vol_a3, 1050.0)

        (tmp_dir / "npt_val.in").write_text(
            "20 ps NPT validation with SHAKE on water only and NMR RC restraint\n"
            " &cntrl\n"
            "   imin=0, irest=1, ntx=5,\n"
            "   nstlim=20000, dt=0.001,\n"
            "   ntc=2, ntf=1, noshakemask=':1',\n"
            "   ntb=2, ntp=1, barostat=2, pres0=1.0,\n"
            "   ntt=3, temp0=300.0, gamma_ln=2.0, ig=2026,\n"
            "   cut=9.0, iwrap=1,\n"
            "   ntpr=2000, ntwr=5000, ntwx=0, ntxo=1,\n"
            "   nmropt=1,\n"
            " /\n"
            " &wt type='DUMPFREQ', istep1=100 /\n"
            " &wt type='END' /\n"
            "DISANG=rc.rst\n"
            "DUMPAVE=rc_dump.dat\n"
        )
        (tmp_dir / "rc.rst").write_text(
            "&rst\n"
            "  iat=3,4,1,6,\n"
            "  rstwt=1.0,-1.0,\n"
            f"  r1=-99.0, r2={rc0:.4f}, r3={rc0:.4f}, r4=99.0,\n"
            "  rk2=50.0, rk3=50.0,\n"
            "/\n"
        )
        subprocess.run(
            [
                "sander", "-O",
                "-i", "npt_val.in",
                "-o", "npt_val.out",
                "-p", str(args.prmtop.resolve()),
                "-c", str(eq_rst),
                "-r", str(args.out_rst7.resolve()),
            ],
            cwd=tmp_dir,
            check=True,
        )

    print(f"Equilibrated and validated native Amber restart written to {args.out_rst7}")


if __name__ == "__main__":
    main()
