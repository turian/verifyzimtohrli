"""Offline controls for the native build receipts and public diagnostics."""

import hashlib
import json
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dispatch
import observe
import ssse3
import stage


class DispatchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "stage"
        self.provenance = Path(tmp.name) / "source.json"
        self.library = self.root / "google_latest/_pyohrli.cpython-313-x86_64-linux-gnu.so"
        self.native = self.root / "native"
        obj = self.root / "source/build/temp.linux-x86_64-cpython-313/cpp/zimt/zimtohrli.o"
        self.paths = [
            self.library,
            self.native,
            self.root / "source/cpp/zimt/zimtohrli.cc",
            obj.with_suffix(".ii"),
            obj,
        ]
        hashes = {}
        for path in self.paths:
            path.parent.mkdir(exist_ok=True, parents=True)
            payload = path.name.encode()
            path.write_bytes(payload)
            hashes[path.name] = hashlib.sha256(payload).hexdigest()
        self.source = self.root / "source" / dispatch.SOURCE
        self.provenance.write_text(
            json.dumps({"google": {"files": {"cpp/zimt/zimtohrli.cc": hashes["zimtohrli.cc"]}}})
        )
        self.receipt = {
            "version": "highway-dispatch-v1",
            "extension": "SSE2",
            "probe": "SSE2",
            "sha256": hashes,
        }
        self.built = {
            "files": {"google_latest": {self.library.name: hashes[self.library.name]}},
            "native": hashes["native"],
            "google_dispatch": "Highway static SSE2",
        }
        self.check()

    def check(self):
        for name, values in (("built", self.built), ("dispatch", self.receipt)):
            (self.root / f"{name}.json").write_text(json.dumps(values))
        dispatch.check_sealed(self.root, provenance=self.provenance)

    def test_alternate_target_and_link_map(self):
        source = self.root / "source"
        obj = self.paths[-1]
        link_map = self.root / "extension.map"
        sites = list("abcdefgg")
        self.source.write_text(" ".join(f"HWY_DYNAMIC_DISPATCH({name})" for name in sites))

        def replay(target="SSSE3", linked=obj, output=self.library):
            link_map.write_text(f"LOAD {linked}\nOUTPUT({output} elf64-x86-64)\n")
            obj.with_suffix(".ii").write_text(
                " ".join(f"N_{target}::{name}()" for name in sites)
            )
            return ssse3.check_dispatch(source, link_map, self.library)

        self.assertEqual(replay(), obj)
        with self.assertRaisesRegex(ValueError, "static SSSE3"):
            replay(target="SSE2")
        with self.assertRaisesRegex(ValueError, "fresh scoring object"):
            replay(linked=self.root / "other/zimtohrli.o")
        with self.assertRaisesRegex(ValueError, "different extension"):
            replay(output=self.native)
        self.assertEqual(replay(), obj)

    def test_source_and_matching_receipt_substitution(self):
        original = self.source.read_bytes()
        self.source.write_bytes(original + b"// changed")
        hashes = self.receipt["sha256"]
        hashes[self.source.name] = hashlib.sha256(self.source.read_bytes()).hexdigest()
        # Even a matching inventory placed in the writable stage is not an authority.
        (self.root / "source.json").write_text(
            json.dumps({"google": {"files": {"cpp/zimt/zimtohrli.cc": hashes["zimtohrli.cc"]}}})
        )
        with self.assertRaisesRegex(
            ValueError, "google_latest: zimtohrli.cc differs from upstream"
        ):
            self.check()
        self.source.write_bytes(original)
        hashes[self.source.name] = hashlib.sha256(original).hexdigest()
        self.check()

    def test_replay_checks_checkout_pin_before_starting_container(self):
        # This tiny stage has internally consistent receipts but no upstream code.
        result = subprocess.run(
            [sys.executable, "-I", "-B", stage.__file__, self.root, "--replay"],
            cwd=self.root,
            check=False,
            env={"PATH": ""},
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Retained build check failed", result.stderr)
        self.assertIn("google_latest", result.stderr)
        self.assertNotIn(str(self.root), result.stderr)
        self.assertIn(
            "zimtohrli.cc differs from upstream pin", (self.root / "observe.log").read_text()
        )

    def test_one_field_substitutions_and_restoration(self):
        for path in self.paths:
            with self.subTest(path=path.name):
                hashes = self.receipt["sha256"]
                original = hashes[path.name]
                hashes[path.name] = "f" * 64
                with self.assertRaisesRegex(ValueError, path.name):
                    self.check()
                hashes[path.name] = original
                self.check()
                payload = path.read_bytes()
                path.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, path.name):
                    self.check()
                path.write_bytes(payload)
                self.check()

    def test_build_manifest_and_target(self):
        for record, key, message in (
            (self.built, "native", "native: compiled file"),
            (self.built["files"]["google_latest"], self.library.name, "compiled file"),
            (self.built, "google_dispatch", "dispatch target differs"),
            (self.receipt, "probe", "extension and probe targets differ"),
            (self.receipt, "version", "unexpected dispatch receipt version"),
        ):
            with self.subTest(key=key):
                original = record[key]
                record[key] = "0" * 64 if len(original) == 64 else "SSSE3"
                with self.assertRaisesRegex(ValueError, message):
                    self.check()
                record[key] = original
                self.check()


class DiagnosticTest(unittest.TestCase):
    def test_window_regressions(self):
        trace = Path(__file__).resolve().parents[2] / "fixtures/alignment/trace.py"
        check = runpy.run_path(str(trace))["check_windows"]
        baseline, shortened = [], []
        for i, values in enumerate(
            ((4, 0, 2, 0, 2, 0, 0), (0, 4, 2, 2, 4, 2, -2), (0, 0, 0, 2, 2, 4, -2))
        ):
            x, y = values[:2]
            terms = (1, 1) if not i else (-1, 0.632512629032135)
            baseline.extend(([0] * 6 + list(values), [0] * 5 + list(terms), []))
            shortened.extend(([0] * 6 + [x, y, x, y, 0, 0, 0], [], []))
        check(baseline, shortened, baseline)
        for row, index, field in (
            (baseline[0], 8, "mean_A"),
            (shortened[3], 12, "covariance"),
            (baseline[4], 5, "structure_ratio"),
            (baseline[4], 6, "structure_clamped"),
        ):
            original = row[index]
            row[index] = 99
            with self.assertRaisesRegex(ValueError, f"alignment trace: operand {field}:.*got 99"):
                check(baseline, shortened, baseline)
            row[index] = original
            check(baseline, shortened, baseline)

    def test_source_and_operand_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "build.log"
            for source, message, field in (
                ("alignment", "alignment trace: operand structure_clamped:", "structure_clamped"),
                ("filter", "filter trace: operand step_im:", "step_im"),
                ("filter", "delayed drive[313]:", "drive"),
                ("filter", "filter trace: operand frames:", "frames"),
                ("alignment", "alignment trace: operand unknown_field:", None),
            ):
                log.write_text(
                    f'  File "/{source}/trace.py", line 47, in check\n'
                    '  File "/hidden/trace.py", line 77, in observer\n'
                    f"ValueError: {message} expected 00000000, observed 80000000\n"
                )
                label = f", operand {field}" if field else ""
                self.assertEqual(
                    stage.diagnostic(log), f"{source}/trace.py line 47{label}, ValueError"
                )


class PreconditionGuardTest(unittest.TestCase):
    def test_waveform_preconditions_and_rlimit_guard(self):
        import math

        class _Mask:
            def __init__(self, vals):
                self._vals = vals

            def all(self):
                return all(self._vals)

            def max(self):
                return max(self._vals)

        class _Arr:
            def __init__(self, vals, *, ndim=1, dtype="<f4"):
                self.vals = list(vals)
                self.ndim = ndim
                self.dtype = dtype
                self.size = len(self.vals)

        class _FakeNp:
            float32 = "<f4"

            @staticmethod
            def dtype(x):
                return x

            @staticmethod
            def isfinite(arr):
                return _Mask([math.isfinite(v) for v in arr.vals])

            @staticmethod
            def abs(arr):
                return _Mask([abs(v) for v in arr.vals])

        observe.check_waveform_preconditions(_Arr([0.0, -0.0, 1.0, -1.0]), "ok", _FakeNp)
        observe.check_waveform_preconditions(_Arr([]), "empty", _FakeNp, allow_empty=True)
        for bad, pattern in (
            (_Arr([]), "empty waveform"),
            (_Arr([0.0], ndim=2), "1D waveform"),
            (_Arr([0.0], dtype="<f8"), "binary32 waveform"),
            (_Arr([float("nan")]), "nonfinite"),
            (_Arr([float("inf")]), "nonfinite"),
            (_Arr([float("-inf")]), "nonfinite"),
            (_Arr([1.0001]), r"outside \[-1, 1\]"),
            (_Arr([-1e20]), r"outside \[-1, 1\]"),
        ):
            with self.assertRaisesRegex(ValueError, pattern):
                observe.check_waveform_preconditions(bad, "bad", _FakeNp)
        with self.assertRaisesRegex(ValueError, "positive"):
            observe.rlimit_as_preexec(0)


if __name__ == "__main__":
    unittest.main()
