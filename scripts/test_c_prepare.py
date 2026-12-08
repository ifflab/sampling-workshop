"""Offline, synthetic ASE tests for grouped splits and vacuum label mapping."""

import csv
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read, write

import c_prepare
from make_stage_e_input import snapshot_digest


def fixture(group, step=0, phase="gas"):
    atoms = Atoms("CO", positions=[[0, 0, 0], [1.1, 0, 0]])
    atoms.info.update(frame_id=f"{phase}-{group}-{step}", source_id=f"{phase}-{group}",
                      window_id=group, rc=-1.5 + step, phase=phase, level=c_prepare.LEVEL,
                      energy_vac=-20 + 0.1 * step, energy_unit="eV", force_unit="eV/Angstrom")
    atoms.new_array("forces_vac", np.array([[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]]))
    if phase == "water":
        atoms.info.update(energy_emb=atoms.info["energy_vac"] - 0.5, e_int=-0.5)
        atoms.new_array("forces_emb", 2 * atoms.arrays["forces_vac"])
    return atoms


class PrepareTest(unittest.TestCase):
    def test_benchmarked_versions_require_opt_in_and_retain_each_frame_level(self):
        old = "r2SCAN-3c / ORCA 6.1.0"
        new = "r2SCAN-3c / ORCA 6.1.1"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "labels.extxyz"
            frames = []
            for phase, levels in (("gas", (old, new, old)), ("water", (new, old, new))):
                for group in range(3):
                    for step, level in enumerate(levels):
                        atoms = fixture(group, step, phase)
                        atoms.info["level"] = level
                        frames.append(atoms)
            expected = {atoms.info["frame_id"]: atoms.info["level"] for atoms in frames}
            write(source, frames)

            out = root / "prepared"
            with self.assertRaisesRegex(ValueError, "reference level"):
                c_prepare.prepare([source], out)
            self.assertFalse(out.exists())
            c_prepare.prepare([source], out, allow_benchmarked_orca_versions=True)

            with (out / "split_manifest.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), len(expected))
            self.assertEqual({row["frame_id"]: row["level"] for row in rows}, expected)
            summary = json.loads((out / "coverage.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["accepted_levels"], [old, new])
            self.assertEqual(summary["actual_levels"], [old, new])
            self.assertIsNone(summary["level"])
            for split in c_prepare.SPLITS:
                records = read(out / f"{split}.extxyz", index=":")
                by_id = {a.info["frame_id"]: a.info["level"] for a in records}
                self.assertEqual(by_id, {r["frame_id"]: expected[r["frame_id"]]
                                          for r in rows if r["split"] == split})
                self.assertEqual(summary["splits"][split]["gas"]["level_counts"], {old: 2, new: 1})
                self.assertEqual(summary["splits"][split]["water"]["level_counts"], {old: 1, new: 2})

    def test_benchmarked_versions_reject_other_methods_and_unbenchmarked_versions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, out = root / "labels.extxyz", root / "prepared"
            frames = [fixture(i) for i in range(3)]
            for invalid in ("PBE0 / ORCA 6.1.1", "r2SCAN-3c / ORCA 6.1.2",
                            "r2SCAN-3c / ORCA 6.1.10"):
                with self.subTest(level=invalid):
                    frames[-1].info["level"] = invalid
                    write(source, frames)
                    with self.assertRaises(ValueError):
                        c_prepare.prepare([source], out, allow_benchmarked_orca_versions=True)
                    self.assertFalse(out.exists())

    def test_grouped_reproducible_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            files = []
            for phase in ("gas", "water"):
                frames = [fixture(group, step, phase) for group in range(5) for step in range(3)]
                path = root / f"{phase}.extxyz"
                write(path, frames)
                files.append(path)
            out = root / "first"
            messages = io.StringIO()
            with redirect_stderr(messages):
                c_prepare.prepare(files, out, seed=12)
            self.assertEqual(messages.getvalue(), "")
            c_prepare.prepare(list(reversed(files)), root / "second", seed=12)
            first = out / "split_manifest.csv"
            self.assertEqual(first.read_bytes(), (root / "second" / first.name).read_bytes())
            with first.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len({row["frame_id"] for row in rows}), 30)
            assignments = {}
            for row in rows:
                assignments.setdefault(row["source_id"], set()).add(row["split"])
            self.assertTrue(all(len(splits) == 1 for splits in assignments.values()))
            summary = json.loads((out / "coverage.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["inputs"], [
                {"name": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                for path in files
            ])
            self.assertEqual(summary["ordered_atomic_numbers"], [6, 8])
            self.assertEqual(summary, json.loads((root / "second" / "coverage.json").read_text("utf-8")))
            for split in c_prepare.SPLITS:
                subset = read(out / f"{split}.extxyz", index=":")
                self.assertEqual({a.info["phase"] for a in subset}, {"water", "gas"})
                for a in subset:
                    self.assertEqual(a.info["REF_energy"], a.info["energy_vac"])
                    np.testing.assert_allclose(a.arrays["REF_forces"], a.arrays["forces_vac"])
                    if a.info["phase"] == "water":
                        self.assertEqual(a.info["e_int"], -0.5)
                        np.testing.assert_allclose(a.arrays["forces_emb"], 2 * a.arrays["REF_forces"])
                for phase, result in summary["splits"][split].items():
                    n = sum(a.info["phase"] == phase for a in subset)
                    self.assertEqual(result["frames"], n)
                    self.assertEqual(result["rc_region_counts"], [n // 3] * 3)

    def test_sparse_water_stays_in_test_and_coverage_shows_absence(self):
        frames = [fixture(i) for i in range(2)] + [fixture(1, phase="water")]
        mapping = c_prepare.split_sources({a.info["frame_id"]: a for a in frames}, 4)
        self.assertEqual(mapping["water-1"], "test")
        self.assertEqual(set(mapping.values()), set(c_prepare.SPLITS))
        self.assertEqual(c_prepare.coverage(frames[:2])["water"]["rc_range_A"], None)
        more = [fixture(i) for i in range(20)] + [fixture(i, phase="water") for i in range(2)]
        mapping = c_prepare.split_sources({a.info["frame_id"]: a for a in more}, 4)
        self.assertEqual({mapping["water-0"], mapping["water-1"]}, {"train", "test"})
        self.assertEqual([list(mapping.values()).count(s) for s in c_prepare.SPLITS], [16, 3, 3])

    def test_sparse_coverage_warns_and_writes_all_splits(self):
        with tempfile.TemporaryDirectory() as temp:
            path, out = Path(temp) / "gas.extxyz", Path(temp) / "split"
            write(path, [fixture(i) for i in range(3)])
            messages = io.StringIO()
            with redirect_stderr(messages):
                c_prepare.prepare([path], out)
            for split in c_prepare.SPLITS:
                self.assertIn(f"{split}/gas has no frames in RC regions transition-region, product-side.",
                              messages.getvalue())
                self.assertIn(f"{split}/water has no frames in RC regions reactant-side, transition-region, product-side.",
                              messages.getvalue())
                self.assertEqual(len(read(out / f"{split}.extxyz", index=":")), 1)

    def test_b2_precision_and_stage_e_snapshot_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            path, out = Path(temp) / "water.extxyz", Path(temp) / "prepared"
            frames = []
            for i in range(3):
                frames.append(
                    f'2\nProperties=species:S:1:pos:R:3:forces_vac:R:3:label:S:1:flag:L:1 '
                    f'frame_id=w{i} source_id=traj{i} window_id={i} rc=0.3 phase=water '
                    f'energy_vac=-10 level="{c_prepare.LEVEL}"\n'
                    'C 0.0000000050 -0.0000000050 -0.0000000000 0.0123456789 0 0 first T\n'
                    'O 1.2345678901 1.2345678912 1.2345678934 0.0000000000 -0.0000000000 0 last F\n'
                )
            path.write_text("".join(frames), encoding="utf-8")
            originals = {a.info["frame_id"]: a for a in read(path, index=":")}
            q, sites = np.array([-0.5]), np.array([[2.0, 0.1, 0.2]])
            with redirect_stderr(io.StringIO()):
                c_prepare.prepare([path], out)
            for split in c_prepare.SPLITS:
                new = read(out / f"{split}.extxyz")
                old = originals[new.info["frame_id"]]
                self.assertEqual(snapshot_digest(old.numbers, old.positions, q, sites),
                                 snapshot_digest(new.numbers, new.positions, q, sites))
                self.assertEqual(new.positions.tobytes(), old.positions.tobytes())
                self.assertEqual(new.arrays["REF_forces"].tobytes(), old.arrays["forces_vac"].tobytes())
                for key in ("label", "flag"):
                    np.testing.assert_array_equal(new.arrays[key], old.arrays[key])

    def test_ambiguous_identifiers_and_reference_geometry(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "labels.extxyz"
            reference = root / "reactant.xyz"
            frames = [fixture(i) for i in range(3)]
            write(path, frames)
            write(reference, Atoms("OC", positions=[[0, 0, 0], [1, 0, 0]]))
            with self.assertRaisesRegex(ValueError, "ordered solute atomic numbers"):
                c_prepare.prepare([path], root / "split", reference_xyz=reference)
            frames[0].info["source_id"] = "001"
            write(path, frames)
            with self.assertRaisesRegex(ValueError, "ambiguous source_id '001'"):
                c_prepare.prepare([path], root / "split")
            frames[0].info.update(source_id="1", frame_id="1e3")
            write(path, frames)
            with self.assertRaisesRegex(ValueError, "ambiguous frame_id '1e3'"):
                c_prepare.prepare([path], root / "split")
            frames[0].info["frame_id"] = "1"
            write(path, frames)
            write(reference, frames[0], format="xyz")
            report = c_prepare.prepare([path], root / "split", reference_xyz=reference)
            self.assertEqual(report["reference_xyz"]["sha256"], hashlib.sha256(reference.read_bytes()).hexdigest())

    def test_duplicate_ids_and_too_few_sources_fail_before_writing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "labels.extxyz"
            output = root / "result"
            write(source, [fixture(1), fixture(2)])
            with self.assertRaisesRegex(ValueError, "at least three independent"):
                c_prepare.prepare([source], output)
            with self.assertRaisesRegex(ValueError, "duplicate frame_id"):
                c_prepare.prepare([source, source], output)
            self.assertFalse(output.exists())

    def test_bad_units_labels_and_atom_order(self):
        for key, value in [("force_unit", "Eh/bohr"), ("energy_vac", np.nan),
                           ("energy_vac", [1, 2]), ("rc", np.inf), ("source_id", ""),
                           ("level", "unspecified"), ("e_int", 5.0)]:
            with self.subTest(field=key):
                a = fixture(1, phase="water")
                a.info[key] = value
                with self.assertRaises(ValueError):
                    c_prepare.validate(a, a.numbers, c_prepare.LEVEL)
        a = fixture(1)
        with self.assertRaisesRegex(ValueError, "atomic numbers"):
            c_prepare.validate(a, a.numbers[::-1], c_prepare.LEVEL)
        for invalid in (np.zeros((2, 1)), np.full((2, 3), np.inf), None):
            a.arrays.pop("forces_vac", None)
            if invalid is not None:
                a.new_array("forces_vac", invalid)
            with self.assertRaisesRegex(ValueError, "forces_vac"):
                c_prepare.validate(a, a.numbers, c_prepare.LEVEL)


if __name__ == "__main__":
    unittest.main()
