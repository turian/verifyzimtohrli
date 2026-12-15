"""Exercise the reader against the staged native trace without importing Torch."""

import argparse
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from challenge_walk import first_difference, read_case


class NativeWalkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not hasattr(cls, "raw"):
            raise unittest.SkipTest("run the standalone reader test with the native trace")

    def test_original_omissions_and_restoration(self):
        case = read_case(self.raw)
        lines = self.raw.splitlines()
        for i in range(len(lines)):
            with self.subTest(omitted=i), self.assertRaises(ValueError):
                read_case(b"\n".join(lines[:i] + lines[i + 1:]))
        for i, column, value in (
            (3, 3, 0),  # tiny A sample lost
            (6, 8, 0),  # zero instead of positive margin
            (6, 6, 2),  # wrong selected pair
            (13, 3, 1),  # NSIM consumes a different pair
        ):
            rows = [json.loads(line) for line in lines]
            rows[i][column] = value
            with self.subTest(row=i, column=column), self.assertRaises(ValueError):
                read_case(b"\n".join(json.dumps(row).encode() for row in rows))
        self.assertEqual(read_case(self.raw), case)

    def test_first_difference_requires_complete_route(self):
        _, _, path, _ = read_case(self.raw)
        self.assertIsNone(first_difference(path, path))
        self.assertEqual(first_difference(path, path[:2] + [[2, 1]]), (2, [1, 2], [2, 1]))
        for wrong in (path[:-1], path + [[2, 2]]):
            with self.assertRaisesRegex(ValueError, "path length"):
                first_difference(path, wrong)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    NativeWalkTest.raw = parser.parse_args().trace.read_bytes()
    unittest.main(argv=sys.argv[:1])
