"""Small receipt controls. The hosted job separately reruns both native processes."""

import contextlib
import copy
import hashlib
import io
import json
import os
import sys
import tempfile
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

    def test_missing_audio_is_distinct_from_silence(self):
        observed = {
            "shapes": {"0": [0, 128], "1": [1, 128], "564": [1, 128], "565": [2, 128]},
            "distances": {"0,0": 1.0, "0,1": 1.0, "1,0": 1.0, "1,1": 0.0},
        }
        repeat.check_clip_boundaries(observed)
        for group, key, wrong in (("shapes", "0", [1, 128]), ("distances", "0,0", 0.0)):
            changed = copy.deepcopy(observed)
            changed[group][key] = wrong
            with self.assertRaisesRegex(ValueError, "empty-clip"):
                repeat.check_clip_boundaries(changed)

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

    def test_private_channel_replay_after_unsupported_and_signed_zero(self):
        name = "challenge_era"
        for report in (self.first, self.second):
            report["profiles"][name]["rows"][2]["distance"] = 0.0
        good = self.check()
        changed = self.second["profiles"][name]["rows"]
        changed[1]["distance"] += 2**-24
        changed[2]["distance"] = -0.0
        result = self.check()
        result.update(result="FAIL", cross_run={"status": "SKIPPED"})
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as log:
            path = Path(tmp) / "repeat.json"
            self.assertEqual(repeat.write_result(path.parent, result), 1)
            if os.name == "posix":
                self.assertEqual(path.stat().st_mode & 0o077, 0)
            self.assertEqual(
                log.getvalue().splitlines(),
                [
                    "repeat.json SHA-256 " + repeat.digest(path),
                    "challenge_era 2 scored, 1 unsupported, 2 different",
                    "google_latest 3 scored, 0 unsupported, 0 different",
                    "First changed channel challenge_era long channel 0",
                    "Native baseline comparison SKIPPED",
                ],
            )
            saved = repeat.load(path)["channel_scores"]
        self.assertEqual(saved["google_latest"]["changes"], [])
        self.assertEqual(
            saved[name]["changes"],
            [
                {"row": 1, "second_word": "3f000001", "abs": 2**-24, "ulp": 1},
                {"row": 2, "second_word": "80000000", "abs": 0.0, "ulp": 0},
            ],
        )
        replay = saved[name]["first"]
        self.assertEqual(replay[3][0], ["short", 0, "unsupported", "cannot ensure eight frames"])
        for change in saved[name]["changes"]:
            replay[3][change["row"]][3] = change["second_word"]
        encoded = json.dumps(replay, separators=(",", ":")).encode("ascii")
        self.assertEqual(hashlib.sha256(encoded).hexdigest(), repeat.score_digest(name, changed))
        self.second = copy.deepcopy(self.first)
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

    def test_same_exported_bytes_require_the_frozen_layout(self):
        case = repeat.load(repeat.INVENTORY, repeat.INVENTORY_SHA256)[0]
        self.assertEqual(case["id"], "first-1")
        fixture = {"recipe": "synthetic-v1/first-1", "sample_rate": 48000, "units": "normalized"}
        for role, word in (("reference", "3f400000"), ("estimate", "00000000")):
            fixture[role] = {
                "dtype": "f32",
                "shape": [1, 1],
                "valid": [1, 1],
                "axes": ["channel", "sample"],
                "origin": [0, 0],
                "sha256": case[role + "_sha256"],
                "words": [word],
            }
        original = repeat.input_channels(case, fixture)
        for field, value in (("sample_rate", 44100), ("units", "pcm"), ("recipe", "other")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "input metadata"):
                repeat.input_channels(case, {**fixture, field: value})
        for field, value, reason in (
            ("axes", ["sample", "channel"], "layout"),
            ("origin", [0, 1], "layout"),
            ("valid", [1, 0], "layout"),
            ("shape", [True, 1], "layout"),
            ("dtype", "u32", "layout"),
            ("words", ["3F400000"], "words"),
            ("words", ["3f400001"], "bytes"),
        ):
            changed = {**fixture["reference"], field: value}
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, reason):
                repeat.input_channels(case, {**fixture, "reference": changed})
        self.assertEqual(repeat.input_channels(case, fixture), original)

    def test_inventory_and_coverage_pins(self):
        inventory = repeat.load(repeat.INVENTORY, repeat.INVENTORY_SHA256)
        with tempfile.TemporaryDirectory() as scratch:
            other = Path(scratch) / "changed.json"
            # A valid JSON document with identical contents but different bytes.
            other.write_bytes(repeat.INVENTORY.read_bytes() + b"\n")
            self.assertEqual(repeat.load(other), inventory)
            with self.assertRaisesRegex(ValueError, "inventory SHA-256"):
                repeat.load(other, repeat.INVENTORY_SHA256)
        profiles = {
            "google_latest": {"scored": 154, "unsupported": 0},
            "challenge_era": {"scored": 88, "unsupported": 66},
        }
        repeat.check_coverage(profiles)
        profiles["challenge_era"].update(scored=89, unsupported=65)
        with self.assertRaisesRegex(ValueError, "counts"):
            repeat.check_coverage(profiles)

    def test_common_score_change_survives_repeat_but_changes_fingerprint(self):
        # Independently encoded compact JSON known answers for the three-row control.
        expected = {
            "challenge_era": "957cd9eda7233d581a54034175ab31660fdd5379d4cd05e60d9a7bbbe37f09e4",
            "google_latest": "da446c6ba624c7b5f841a65ad47bc4a04f88bb08e921b4adb1de8a2f116d22bc",
        }

        def check_baseline():
            observed = {
                p: repeat.score_digest(p, self.first["profiles"][p]["rows"])
                for p in repeat.PROFILES
            }
            self.assertIsNone(self.check()["first_difference"])
            return repeat.cross_run(observed, True, expected)

        good = check_baseline()
        self.assertEqual(good["status"], "MATCH")
        for profile, digest in expected.items():
            rows = self.first["profiles"][profile]["rows"]
            retained = self.check()["channel_scores"][profile]["first"]
            encoded = json.dumps(retained, separators=(",", ":")).encode("ascii")
            self.assertEqual(hashlib.sha256(encoded).hexdigest(), digest)
            self.assertEqual(repeat.score_digest(profile, rows), digest)
            self.assertNotEqual(repeat.score_digest(profile, rows[::-1]), digest)
            for report in (self.first, self.second):
                report["profiles"][profile]["rows"][1]["distance"] += 2**-24
            self.assertEqual(
                check_baseline(), {"status": "MISMATCH", "changed_profiles": [profile]}
            )
            for report in (self.first, self.second):
                report["profiles"][profile]["rows"][1]["distance"] -= 2**-24
            self.assertEqual(check_baseline(), good)

    def test_historical_scope_and_unsupported_configuration(self):
        runner = {"GITHUB_ACTIONS": "true", "RUNNER_OS": "Linux", "RUNNER_ARCH": "X64"}
        report = {"os": "Linux-test"}
        path = repeat.HERE / "pins.json"
        pins, sha = repeat.load_hashed(path)
        self.assertTrue(repeat.baseline_scope(report, runner, sha))
        self.assertFalse(repeat.baseline_scope(report, {**runner, "RUNNER_ARCH": "ARM64"}, sha))
        self.assertFalse(repeat.baseline_scope(report, {}, sha))
        self.assertFalse(repeat.baseline_scope({"os": "Other"}, runner, sha))
        with tempfile.TemporaryDirectory() as scratch:
            changed = Path(scratch) / "pins.json"
            changed.write_bytes(path.read_bytes() + b"\n")
            parsed, changed_sha = repeat.load_hashed(changed)
            self.assertEqual(parsed, pins)
            self.assertFalse(repeat.baseline_scope(report, runner, changed_sha))
            self.assertTrue(repeat.baseline_scope(report, runner, sha))
        scores = repeat.BASELINE_SCORES.copy()
        self.assertEqual(repeat.cross_run(scores, True)["status"], "MATCH")
        self.assertEqual(repeat.cross_run(scores, False)["status"], "UNSUPPORTED")
        scores["google_latest"] = "0" * 64
        self.assertEqual(repeat.cross_run(scores, False)["status"], "UNSUPPORTED")
        self.assertEqual(repeat.cross_run(scores, True)["status"], "MISMATCH")
        del scores["challenge_era"]
        with self.assertRaisesRegex(ValueError, "cross-run profiles"):
            repeat.cross_run(scores, True)

    def test_signed_zero(self):
        self.first["profiles"]["google_latest"]["rows"][0]["distance"] = 0.0
        self.second["profiles"]["google_latest"]["rows"][0]["distance"] = -0.0
        self.assertEqual(self.check()["first_difference"][1:], ["00000000", "80000000"])


if __name__ == "__main__":
    unittest.main()
