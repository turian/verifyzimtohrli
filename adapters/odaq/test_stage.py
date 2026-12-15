"""Small offline controls for votes, keys, signed samples and private staging."""

import io
import json
import shutil
import struct
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage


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
        with patch.object(sys, "byteorder", "big"):
            with self.assertRaisesRegex(ValueError, "little-endian"):
                stage.planar(buf.getvalue())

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
            self.assertEqual(json.loads(original)["version"], "odaq-receipt-v1")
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

    @unittest.skipUnless(shutil.which("ffmpeg"), "two-pass control needs FFmpeg")
    def test_two_pass_control_preserves_the_shared_manifest(self):
        wav = io.BytesIO()
        with wave.open(wav, "wb") as stream:
            stream.setparams((2, 2, 48000, 0, "NONE", ""))
            stream.writeframes(struct.pack("<4h", -32768, 1, -2, 32767) * 256)
        pin = stage.digest(stage.canonical(stage.decoder()[1]))
        with tempfile.TemporaryDirectory() as tmp, ZipFile(io.BytesIO(), "w") as archive:
            archive.writestr("ODAQ/_detailed_license.csv", "test.wav;;;;;generated\n")
            archive.writestr("ODAQ/_license_disclaimer.txt", "generated control\n")
            for name in ("reference.wav", "copy.wav"):
                archive.writestr(stage.ROOT + "trial_test/" + name, wav.getvalue())
            rows = {"trial_test/copy.wav": (1, 1)}
            root = Path(tmp) / "stage"
            with self.assertRaisesRegex(ValueError, "decoder SHA-256"):
                stage.stage(archive, rows, root, "0" * 64)
            self.assertFalse(root.exists())
            manifest_pin = stage.stage(archive, rows, root, pin)
            self.assertEqual(stage.stage(archive, rows, Path(tmp) / "original"), manifest_pin)
            manifest = json.loads((root / "manifest.json").read_bytes())
            self.assertEqual(set(manifest), {
                "version", "sample_rate", "pairs", "odaq_sha256", "bsu_sha256", "ffmpeg"
            })
            self.assertEqual(manifest["pairs"][0]["samples_per_channel"], 512)
            pcm = stage.planar(wav.getvalue())
            self.assertEqual((root / (stage.digest(pcm) + ".f32le")).read_bytes(), pcm)


if __name__ == "__main__":
    unittest.main()
