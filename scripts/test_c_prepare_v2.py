"""Parent inheritance and presentation-count regressions for the v2 gas fit."""

import unittest

import numpy as np
from ase import Atoms

from c_prepare import LEVEL, METADATA
from c_prepare_v2 import build_partitions
from make_stage_e_input import snapshot_digest


def frame(name, source, x, original=False):
    pos = np.array([[0, 0, 1], [1, 0, 1], [0, 0, 0],
                    [x, 0, 0], [x, 2, 0], [x + 0.5, 0, 1]])
    return Atoms("CCOCCC", positions=pos, info=dict(frame_id=name, source_id=source,
                 phase="gas", window_id=0 if original else -1, rc=-0.5, level=LEVEL))


class FrozenAugmentation(unittest.TestCase):
    def inputs(self):
        original, rows, parents, augmented, decisions = {}, [], {}, {}, {}
        for i, split in enumerate(("train", "valid", "test")):
            fid, source = f"b1-{i}", f"trajectory-{i}"
            atoms = frame(fid, source, 1.0 + i / 10, True)
            original[fid] = atoms
            parents[fid] = source
            # A valid parent may be among the unlabelled B1 records.
            parent = f"unsampled-label-{i}"
            parents[parent] = source
            rows.append(dict(split=split, **{k: str(atoms.info[k]) for k in METADATA}))
            for j in range(2):
                name, series = f"child-{i}-{j}", f"renamed-{i}"
                child = frame(name, source, 2.4 + i / 10 + j / 100)
                augmented[name] = child
                decisions[name] = dict(parent_frame_id=parent, parent_source_id=source,
                                       series_id=series, reason="eligible",
                                       snapshot_sha256=snapshot_digest(child.numbers, child.positions))
        return original, rows, augmented, parents, {}, decisions

    def test_original_assignments_siblings_and_repeats(self):
        args = self.inputs()
        pools, ledger = build_partitions(*args)
        self.assertEqual({k: len(v) for k, v in pools.items()}, {"train": 7, "valid": 3, "test": 3})
        self.assertEqual(len(ledger), 9)
        for row in ledger:
            self.assertEqual(row["split"], ("train", "valid", "test")[int(row["parent_source_id"][-1])])
            self.assertEqual(row["presentations"], 3 if row["origin"] == "augmentation"
                             and row["split"] == "train" else 1)

    def test_misassigned_parent_and_duplicate_geometry(self):
        args = self.inputs()
        args[-1]["child-0-0"]["parent_source_id"] = "trajectory-2"
        with self.assertRaisesRegex(ValueError, "inconsistent original B1 parent"):
            build_partitions(*args)
        args = self.inputs()
        args[2]["child-0-0"].positions = args[0]["b1-2"].positions
        with self.assertRaisesRegex(ValueError, "duplicate snapshot"):
            build_partitions(*args)

    def test_reject_state_and_long_distance(self):
        args = self.inputs()
        args[-1]["child-0-0"]["reason"] = "SCF failed"
        del args[2]["child-0-0"]
        long_bond = frame("child-1-0", "trajectory-1", 3.5001)
        args[2]["child-1-0"] = long_bond
        args[-1]["child-1-0"]["snapshot_sha256"] = snapshot_digest(long_bond.numbers, long_bond.positions)
        pools, ledger = build_partitions(*args)
        self.assertEqual(len(pools["train"]), 4)
        self.assertEqual(len(pools["valid"]), 2)
        self.assertEqual([r["reason"] for r in ledger if not r["presentations"]],
                         ["SCF failed", "shorter bond exceeds 3.5 A"])


if __name__ == "__main__":
    unittest.main()
