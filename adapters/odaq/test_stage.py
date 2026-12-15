"""Small offline controls for votes, keys, signed samples and private staging."""

import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage


# Metadata-only stand-ins for the two published archive members. Exercise
# the same file and digest checks as the full study with independent pins.
NOTICES = {
    "_detailed_license.csv": b"test.wav;;;;;generated\n",
    "_license_disclaimer.txt": b"generated control\n",
}
NOTICE_PINS = {name: stage.digest(data) for name, data in NOTICES.items()}


class Study(unittest.TestCase):
    def test_pool_people_keep_anchors_and_distinct_trials(self):
        def trial(name, vote):
            return f"""<doc><trials><trial trialName="{name}">
                <testFile fileName="LP35.wav" score="{vote}"/>
                <testFile fileName="reference.wav" score="100"/>
                </trial></trials></doc>"""

        rows = stage.ratings([trial("a", 0), trial("a", 80), trial("b", 10), trial("a", 40)])
        self.assertEqual(rows, {"a/LP35.wav": [3, 120], "b/LP35.wav": [1, 10]})
        with self.assertRaises(ValueError):
            stage.ratings([trial("a", "nan")])

    def test_signed_channel_order(self):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as f:
            f.setparams((2, 2, 48000, 2, "NONE", ""))
            f.writeframes(struct.pack("<4h", -32768, 1, -2, 32767))
        samples = struct.unpack("<4f", stage.planar(buf.getvalue()))
        self.assertEqual(samples, (-1, -2 / 32768, 1 / 32768, 32767 / 32768))
        with (
            patch.object(sys, "byteorder", "big"),
            self.assertRaisesRegex(ValueError, "little-endian"),
        ):
            stage.planar(buf.getvalue())

    @patch.object(stage, "NOTICES", NOTICE_PINS)
    def test_receipt_requires_both_independent_pins_and_the_current_build(self):
        banner = (b"ffmpeg version example\nconfiguration: --example\n"
                  b"libavcodec  60.1 / 60.1\nlibavformat 60.2 / 60.2\n"
                  b"libavutil 1 / 1\nlibswresample 2 / 2\n")
        build = stage.build_record("a" * 64, banner)
        decoder_pin = stage.digest(stage.canonical(build))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            stage.build_record("a" * 64, banner.split(b"libswresample")[0])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, receipt = root / "manifest.json", root / "decoder.json"
            manifest.write_bytes(b'{"version":"odaq-v1-bsu"}')
            pin = stage.digest(manifest.read_bytes())
            receipt.write_bytes(stage.receipt(build, pin))
            original = receipt.read_bytes()
            for name, data in NOTICES.items():
                (root / name).write_bytes(data)
            self.assertEqual(json.loads(original)["version"], "odaq-receipt-v1")
            stage.verify_receipt(root, build, decoder_pin, pin)

            for name, data in NOTICES.items():
                path = root / name
                path.unlink()
                with self.assertRaisesRegex(ValueError, "missing or changed ODAQ notice"):
                    stage.verify_receipt(root, build, decoder_pin, pin)
                copy = root / "copy"
                copy.write_bytes(data)
                path.symlink_to(copy)
                with self.assertRaisesRegex(ValueError, "missing or changed ODAQ notice"):
                    stage.verify_receipt(root, build, decoder_pin, pin)
                path.unlink()
                path.write_bytes(data + b" ")
                with self.assertRaisesRegex(ValueError, "missing or changed ODAQ notice"):
                    stage.verify_receipt(root, build, decoder_pin, pin)
                path.write_bytes(data)
                stage.verify_receipt(root, build, decoder_pin, pin)

            for changed in (
                stage.build_record("b" * 64, banner),
                stage.build_record("a" * 64, banner.replace(b"--example", b"--other")),
                stage.build_record("a" * 64, banner.replace(b"60.1 / 60.1", b"60.1 / 60.3")),
                dict(build, importer_sha256="c" * 64),
                dict(build, python=["cpython", "0.0.0"]),
            ):
                # A regenerated receipt cannot override the independent decoder pin.
                receipt.write_bytes(stage.receipt(changed, pin))
                with self.assertRaisesRegex(ValueError, "decoder SHA-256"):
                    stage.verify_receipt(root, changed, decoder_pin, pin)
            for damage in (original + b" ", stage.receipt(build, "0" * 64)):
                receipt.write_bytes(damage)
                with self.assertRaisesRegex(ValueError, "receipt mismatch"):
                    stage.verify_receipt(root, build, decoder_pin, pin)

            receipt.write_bytes(original)
            manifest.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "manifest SHA-256"):
                stage.verify_receipt(root, build, decoder_pin, pin)
            with self.assertRaisesRegex(ValueError, "receipt mismatch"):
                stage.verify_receipt(root, build, decoder_pin, stage.digest(b"{}"))

    def test_reject_wrong_archive_before_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wrong.zip"
            path.write_bytes(b"unexpected")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                stage.checked_zip(path, stage.ODAQ)

    def test_crosscheck_keeps_missing_paths_and_pair_ids_private(self):
        def assert_private_failure(root):
            script = Path(__file__).with_name("crosscheck.py")
            result = subprocess.run(
                [sys.executable, "-IB", script, root], capture_output=True, text=True
            )
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stdout, "")
            self.assertEqual(result.stderr, "Private ODAQ cross-check failed\n")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assert_private_failure(root)
            (root / "odaq").mkdir()
            (root / "zimt").mkdir()
            (root / "odaq/manifest.json").write_text('{"pairs":[{"id":"private","mos":1}]}')
            (root / "zimt/odaq.json").write_text('{"rows":[]}')
            (root / "google-summary.json").write_text('{}')
            assert_private_failure(root)

    def test_hosted_run_rejects_skipped_decoder(self):
        # Hide FFmpeg from the real test, then restore the local skip policy.
        control = "Study.test_two_pass_control_preserves_the_shared_manifest"
        for hosted, status in (("false", 0), ("true", 1), ("false", 0)):
            result = subprocess.run(
                [sys.executable, "-I", "-B", __file__, control],
                env={"PATH": "", "GITHUB_ACTIONS": hosted},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, status, result.stderr)
            self.assertIn("skipped=1", result.stderr)
            self.assertEqual("Hosted ODAQ controls cannot skip" in result.stderr, status == 1)

    @unittest.skipUnless(shutil.which("ffmpeg"), "two-pass control needs FFmpeg")
    @patch.object(stage, "NOTICES", NOTICE_PINS)
    def test_two_pass_control_preserves_the_shared_manifest(self):
        wav = io.BytesIO()
        with wave.open(wav, "wb") as stream:
            stream.setparams((2, 2, 48000, 0, "NONE", ""))
            stream.writeframes(struct.pack("<4h", -32768, 1, -2, 32767) * 256)
        binary, build = stage.decoder()
        pin = stage.digest(stage.canonical(build))
        with tempfile.TemporaryDirectory() as tmp, ZipFile(io.BytesIO(), "w") as archive:
            # PCM16 alone cannot distinguish a shortcut that omits the FLAC pass.
            # Encode a stereo IEEE-float WAV at +3/4 and -1/4 of one PCM16 unit.
            data = struct.pack("<ff", 0.75 / 32768, -0.25 / 32768) * 512
            riff = struct.pack("<4sI4s", b"RIFF", 36 + len(data), b"WAVE")
            fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 3, 2, 48000, 48000 * 8, 8, 32)
            floating = riff + fmt + struct.pack("<4sI", b"data", len(data)) + data
            cmd = [binary, "-nostdin", "-loglevel", "error", "-i", "-", "-vn"]
            direct = subprocess.check_output(
                cmd + ["-acodec", "pcm_s16le", "-f", "wav", "-ar", "48000", "-"],
                input=floating,
            )
            expected = struct.pack("<f", 0) * 512 + struct.pack("<f", -1 / 32768) * 512
            self.assertNotEqual(stage.planar(direct), expected)
            for name, data in NOTICES.items():
                archive.writestr("ODAQ/" + name, data)
            for name in ("reference.wav", "copy.wav"):
                archive.writestr(stage.ROOT + "trial_test/" + name, wav.getvalue())
            archive.writestr(stage.ROOT + "trial_test/float.wav", floating)
            rows = {"trial_test/copy.wav": (1, 1), "trial_test/float.wav": (1, 1)}
            root = Path(tmp) / "stage"
            with self.assertRaisesRegex(ValueError, "decoder SHA-256"):
                stage.stage(archive, rows, root, "0" * 64)
            self.assertFalse(root.exists())
            manifest_pin = stage.stage(archive, rows, root, pin)
            self.assertEqual(stage.stage(archive, rows, Path(tmp) / "original"), manifest_pin)
            manifest = json.loads((root / "manifest.json").read_bytes())
            self.assertEqual(
                set(manifest),
                {"version", "sample_rate", "pairs", "odaq_sha256", "bsu_sha256", "ffmpeg"},
            )
            self.assertEqual(manifest["pairs"][0]["samples_per_channel"], 512)
            self.assertEqual(manifest["pairs"][1]["estimate_sha256"], stage.digest(expected))
            self.assertEqual((root / (stage.digest(expected) + ".f32le")).read_bytes(), expected)
            pcm = stage.planar(wav.getvalue())
            self.assertEqual((root / (stage.digest(pcm) + ".f32le")).read_bytes(), pcm)


if __name__ == "__main__":
    result = unittest.main(exit=False).result
    if os.environ.get("GITHUB_ACTIONS") == "true" and result.skipped:
        sys.exit("Hosted ODAQ controls cannot skip the two-pass FFmpeg test")
    sys.exit(0 if result.wasSuccessful() else 1)
