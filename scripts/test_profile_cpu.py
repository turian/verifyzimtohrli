"""Small offline controls for the CPU evidence wrapper."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import profile_cpu as profile

VALID = "6000000000;;cycles:uk;2000000000;100.00;\n2000.000;msec;task-clock:uk;2000000000;100.00;\n"


class ProfileTest(unittest.TestCase):
    def test_only_complete_matched_perf_events_give_a_clock(self):
        expected = {"cycles": 6000000000, "task_clock_ms": 2000.0, "effective_ghz": 3.0}
        self.assertEqual(profile.counters(VALID), expected)
        for bad in (
            "",
            VALID + VALID,
            VALID.splitlines()[0],
            VALID.replace("msec", "sec"),
            VALID.replace("cycles:uk", "cycles:u"),
            VALID.replace("100.00", "50.00"),
            VALID.replace("6000000000", "<not supported>"),
            VALID.replace("2000.000", "0"),
            VALID.replace("2000.000", "nan"),
        ):
            self.assertIsNone(profile.counters(bad))
        self.assertEqual(profile.counters(VALID), expected)

    def test_affinity_filters_private_fields_and_nominal_clock(self):
        info = (
            "processor: 0\nmodel name: other\n\nprocessor: 3\nmodel name: CPU example\n"
            "cpu MHz: 2400\nSerial: private\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            freq = Path(directory) / "cpu3" / "cpufreq"
            freq.mkdir(parents=True)
            (freq / "base_frequency").write_text("2200000\n")
            result = profile.snapshot({3}, info, Path(directory))
        self.assertEqual(result["models"], ["CPU example"])
        self.assertEqual(result["nominal_base_khz"]["min"], 2200000)
        self.assertEqual(result["proc_mhz_snapshot"]["max"], 2400)
        self.assertIsNone(result["cpuinfo_cur_khz_snapshot"])
        self.assertNotIn("private", json.dumps(result))
        self.assertNotIn("effective_ghz", result)

    def test_runs_once_preserves_stdout_and_status_with_or_without_perf(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for mode, status in [("missing", 0), ("denied", 17), ("allowed", 0), ("allowed", 19)]:
                if mode == "denied":
                    perf = root / "perf"
                    perf.write_text("#!/bin/sh\necho private >&2\nexit 1\n")
                    perf.chmod(0o700)
                if mode == "allowed":
                    perf = root / "perf"
                    perf.write_text(
                        f"#!{sys.executable}\nimport os, sys\n"
                        "fd = int(sys.argv[sys.argv.index('--log-fd')+1])\n"
                        f"os.write(fd, {VALID.encode()!r})\n"
                        "cmd = sys.argv[sys.argv.index('--')+1:]\nos.execv(cmd[0], cmd)\n"
                    )
                    perf.chmod(0o700)
                child = (
                    "import sys; print('result'); print('private', file=sys.stderr); "
                    f"sys.exit({status})"
                )
                result = subprocess.run(
                    [
                        sys.executable,
                        "-I",
                        "-B",
                        HERE / "profile_cpu.py",
                        "--",
                        sys.executable,
                        "-I",
                        "-c",
                        child,
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                    env={**os.environ, "PATH": directory},
                )
                self.assertEqual(result.returncode, status)
                self.assertEqual(result.stdout, "result\n")
                receipt = json.loads(result.stderr)
                self.assertEqual(receipt["schema"], "CPU_PROFILE")
                if mode == "allowed" and status == 0:
                    self.assertEqual(receipt["effective_ghz"], 3.0)
                else:
                    self.assertEqual(receipt["effective_clock"], "UNMEASURED")
                    self.assertNotIn("effective_ghz", receipt)
                self.assertNotIn("private", result.stderr)
                self.assertNotIn(directory, result.stderr)


if __name__ == "__main__":
    unittest.main()
