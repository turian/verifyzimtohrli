"""Small receipt controls. The hosted job separately reruns both native processes."""

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import repeat


class RepeatTest(unittest.TestCase):
    def setUp(self):
        self.inputs = [
            {
                "id": name,
                "channel": channel,
                "samples": n,
                "reference_sha256": "a" * 64,
                "estimate_sha256": "b" * 64,
            }
            for name, channel, n in [("short", 0, 3948), ("long", 0, 4512), ("long", 1, 4512)]
        ]
        self.header = {"profiles": {name: {"exit_status": 0} for name in repeat.PROFILES}}
        self.first = copy.deepcopy(self.header)
        for profile in self.first["profiles"].values():
            profile["rows"] = [{**row, "distance": 0.5} for row in self.inputs]
        self.first["profiles"]["challenge_era"]["rows"][0] = {
            **self.inputs[0],
            "unsupported": "cannot ensure eight frames",
        }
        self.second = copy.deepcopy(self.first)

    def check(self):
        return repeat.compare(self.first, self.second, self.header, self.inputs)

    def test_repeat_change_and_restore(self):
        good = self.check()
        self.assertIsNone(good["first_difference"])
        self.assertEqual(good["profiles"]["challenge_era"]["unsupported"], 1)
        self.assertEqual(good["profiles"]["google_latest"]["scored"], 3)
        rows = self.second["profiles"]["google_latest"]["rows"]
        rows[1]["distance"] += 2**-24
        rows[2]["distance"] += 2**-23
        changed = self.check()
        self.assertEqual(
            changed["first_difference"], ["google_latest long channel 0", "3f000000", "3f000001"]
        )
        stats = changed["profiles"]["google_latest"]
        self.assertEqual((stats["changed"], stats["max_abs"], stats["max_ulp"]), (2, 2**-23, 2))
        self.assertEqual(stats["max_abs_at"], "google_latest long channel 1")
        rows[1]["distance"] = rows[2]["distance"] = 0.5
        self.assertEqual(self.check(), good)

    def test_common_corruption(self):
        for mutate in (
            lambda p: p.update(exit_status=False),
            lambda p: p.update(exit_status=1),
            lambda p: p["rows"].pop(),
            lambda p: p["rows"].reverse(),
            lambda p: p["rows"][0].update(distance=0.0),
            lambda p: p["rows"][0].update(unsupported="unknown"),
            lambda p: p["rows"][1].update(channel=True),
            lambda p: p["rows"][1].update(estimate_sha256="c" * 64),
            lambda p: p["rows"][1].update(unsupported="cannot ensure eight frames"),
            lambda p: p["rows"][1].pop("distance"),
            lambda p: p["rows"][1].update(distance=float("inf")),
            lambda p: p["rows"][1].update(distance=0.1),
        ):
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                invalid = copy.deepcopy(self.first)
                mutate(invalid["profiles"]["challenge_era"])
                repeat.compare(invalid, invalid, self.header, self.inputs)

    def test_signed_zero(self):
        self.first["profiles"]["google_latest"]["rows"][0]["distance"] = 0.0
        self.second["profiles"]["google_latest"]["rows"][0]["distance"] = -0.0
        self.assertEqual(self.check()["first_difference"][1:], ["00000000", "80000000"])


if __name__ == "__main__":
    unittest.main()
