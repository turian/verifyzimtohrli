"""Small offline controls for votes, keys, signed samples and private staging."""

import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import warnings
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
        for vote in ("nan", "-1", "101"):
            with self.assertRaises(ValueError):
                stage.ratings([trial("a", vote)])

        with ZipFile(io.BytesIO(), "w") as audio, ZipFile(io.BytesIO(), "w") as bsu:
            audio.writestr("a.xml", trial("a", 40))
            bsu.writestr("b.xml", trial("a", 80))
            bsu.writestr("b.txt", "not a study")
            with self.assertRaisesRegex(ValueError, "rating sums changed"):
                stage.inventory(audio, bsu)
            with patch.object(stage, "TOTALS", stage.digest(b'{"a/LP35.wav":[2,120.0]}')):
                self.assertEqual(stage.inventory(audio, bsu), {"a/LP35.wav": [2, 120]})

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
            pcm = struct.pack("<4f", -1.0, 0.0, 0.5, 1.0)
            pcm_sha = stage.digest(pcm)
            (root / f"{pcm_sha}.f32le").write_bytes(pcm)
            manifest.write_bytes(
                stage.canonical(
                    {
                        "version": "odaq-v1-bsu",
                        "pairs": [
                            {
                                "id": "trial_test/est.wav",
                                "reference_sha256": pcm_sha,
                                "estimate_sha256": pcm_sha,
                                "samples_per_channel": 2,
                            }
                        ],
                    }
                )
            )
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

    @patch.object(stage, "NOTICES", NOTICE_PINS)
    def test_recordings_decoded_at_once_give_the_same_stage_or_stop(self):
        # We replace the decoder, so that recordings finish out of order or fail on purpose.
        rows = {f"trial{t}_test/case{c}.wav": (2, c) for t in range(6) for c in range(7)}
        names = [f"trial{t}_test/{n}.wav" for t in range(6)
                 for n in ("reference", *(f"case{c}" for c in range(7)))]
        banner = (b"ffmpeg version example\nlibavcodec 1\nlibavformat 1\nlibavutil 1\n"
                  b"libswresample 1\n")
        found, other = ((Path("ffmpeg"), stage.build_record(sha * 64, banner)) for sha in "ab")
        started, together, lock = [], [0, 0], threading.Lock()
        shutdown = stage.ThreadPoolExecutor.shutdown

        def run(root, workers, fail=None, archived=names, long=None, damaged=None, after=found):
            started.clear()
            together[:] = 0, 0
            stopping = threading.Event()

            def stop(pool, *args, **kwargs):
                # The import has cancelled what had not started, or waits for all of it.
                stopping.set()
                shutdown(pool, *args, **kwargs)

            def decode(wav, work, _binary):
                name = wav.decode()
                with lock:
                    started.append(name)
                    together[0] += 1
                    together[1] = max(together)
                self.assertEqual(list(work.iterdir()), [])
                time.sleep(0.002 * (len(name) + 7 * names.index(name)) % 0.011)
                # After a failure, hold each worker until the import stops. Then the number of
                # recordings that start does not depend on how busy the machine is.
                if fail and names.index(name) > names.index(fail) and not stopping.wait(10):
                    stopping.set()
                with lock:
                    together[0] -= 1
                if name == fail:
                    raise ValueError("strict WAV decode rejected ODAQ audio")
                # case5 holds the same audio in every trial.
                level = 0 if "case5" in name else 1 + names.index(name)
                pcm = struct.pack("<4f", 0, level / 64, 0, -level / 64)
                return pcm * 2 if name == long else pcm

            with (
                io.BytesIO() as raw, ZipFile(raw, "w") as archive, warnings.catch_warnings(),
                patch.object(stage.ThreadPoolExecutor, "shutdown", stop),
                patch.object(stage, "decoder", side_effect=[found, after]),
                patch.object(stage, "decode", decode),
                patch.object(stage, "decode_workers", return_value=workers),
            ):
                warnings.simplefilter("ignore")  # ZipFile warns about the planted repeat.
                for name, data in NOTICES.items():
                    archive.writestr("ODAQ/" + name, data)
                for name in archived:
                    archive.writestr(stage.ROOT + name, name)
                if damaged:
                    # The name comes first in its header, then as its content.
                    at = raw.getvalue().index((damaged * 2).encode()) + len(damaged)
                    raw.getbuffer()[at] ^= 1
                stage.stage(archive, rows, root)

        def contents(root):
            return {path.name: path.read_bytes() for path in root.iterdir()}

        with tempfile.TemporaryDirectory() as tmp:
            single, several = Path(tmp) / "single", Path(tmp) / "several"
            run(single, 1)
            self.assertEqual((started, together[1]), (names, 1))
            run(several, 8)
            self.assertEqual(sorted(started), sorted(names))
            self.assertGreater(together[1], 1)
            self.assertEqual(contents(several), contents(single))
            self.assertEqual(len(contents(single)), 4 + 48 - 5)
            self.assertEqual(single.stat().st_mode & 0o777, 0o700)
            manifest = json.loads((single / "manifest.json").read_bytes())
            self.assertEqual(
                [manifest[key] for key in ("version", "sample_rate", "odaq_sha256", "bsu_sha256")],
                ["odaq-v1-bsu", 48000, stage.ODAQ, stage.BSU],
            )
            # The second pair: the recordings 0 and 2, and two people whose votes add up to 1.
            reference, estimate = (struct.pack("<4f", 0, n / 64, 0, -n / 64) for n in (1, 3))
            self.assertEqual(manifest["pairs"][1], {
                "id": names[2], "original": "test.wav", "license": "generated",
                "reference_wav_sha256": stage.digest(names[0].encode()),
                "estimate_wav_sha256": stage.digest(names[2].encode()),
                "reference_sha256": stage.digest(reference),
                "estimate_sha256": stage.digest(estimate),
                "channels": 2, "samples_per_channel": 2, "ratings": 2, "mos": 0.5,
            })

            for at, workers in ((0, 4), (20, 4), (47, 4), (20, 1)):
                root = Path(tmp) / f"failed-{at}-{workers}"
                with self.assertRaisesRegex(ValueError, "^strict WAV decode rejected ODAQ audio$"):
                    run(root, workers, fail=names[at])
                self.assertFalse((root / "manifest.json").exists())
                # After the error each worker can start one more recording, and no other starts.
                self.assertLessEqual(len(started), at + 1 + workers)
            for label, change, message in (
                ("long", {"long": names[9]}, "^unmatched ODAQ durations$"),
                # The decoder changed while we worked.
                ("replaced", {"after": other}, "^ODAQ decoder SHA-256 mismatch$"),
                # The private log must not name the recording.
                ("damaged", {"damaged": names[9]}, "^damaged ODAQ recording in the archive$"),
            ):
                with self.assertRaisesRegex(ValueError, message):
                    run(Path(tmp) / label, 4, **change)
            for label, archived in (
                ("missing", names[:9] + names[10:]),
                ("repeated", [*names, names[9]]),
            ):
                root = Path(tmp) / label
                with self.assertRaisesRegex(ValueError, "^missing or repeated ODAQ recording$"):
                    run(root, 4, archived=archived)
                self.assertEqual((started, (root / "manifest.json").exists()), ([], False))

    def test_decode_workers_respect_the_limits_of_a_container(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(os, "sched_getaffinity", return_value=range(12), create=True),
            patch.object(os, "sysconf", return_value=2**20),
        ):
            root = Path(tmp)
            self.assertEqual(stage.decode_workers(root), 12)
            for cpus, memory, workers in (
                ("max 100000", "max", 12), ("300000 100000", "max", 3), ("50000 100000", "max", 1),
                ("800000 100000", str(5 * stage.WORKER_BYTES), 5), ("max 100000", "4096", 1),
            ):
                (root / "cpu.max").write_text(cpus + "\n")
                (root / "memory.max").write_text(memory + "\n")
                self.assertEqual(stage.decode_workers(root), workers, (cpus, memory))
            with patch.object(os, "sched_getaffinity", return_value=range(99), create=True):
                (root / "memory.max").unlink()
                self.assertEqual(stage.decode_workers(root), stage.MAX_WORKERS)
            # The machine's own memory counts too: 2**30 bytes here.
            with patch.object(os, "sysconf", return_value=2**15):
                self.assertEqual(stage.decode_workers(root), 2**30 // stage.WORKER_BYTES)

    def test_decode_rejects_corrupt_wavs_before_ffmpeg(self):
        # Build a clean stereo 48 kHz PCM16 WAV and corrupt copies covering all
        # silent FFmpeg failure classes; wav-guard must reject every one before
        # FFmpeg is ever spawned.
        pcm_data = struct.pack("<4h", -32768, 0, 16384, 32767)
        valid_pcm = (
            struct.pack("<4sI4s", b"RIFF", 36 + len(pcm_data), b"WAVE")
            + struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 2, 48000, 48000 * 4, 4, 16)
            + struct.pack("<4sI", b"data", len(pcm_data))
            + pcm_data
        )

        def make_f32(values):
            raw = struct.pack(f"<{len(values)}f", *values)
            return (
                struct.pack("<4sI4s", b"RIFF", 36 + len(raw), b"WAVE")
                + struct.pack("<4sIHHIIHH", b"fmt ", 16, 3, 2, 48000, 48000 * 8, 8, 32)
                + struct.pack("<4sI", b"data", len(raw))
                + raw
            )

        corrupt_cases = {
            "empty_0byte": b"",
            "riff_sentinel_u32max": b"RIFF\xff\xff\xff\xff" + valid_pcm[8:],
            "trailing_garbage": valid_pcm + b"XXXX",
            "truncated_data": valid_pcm[:40] + struct.pack("<I", 192000) + valid_pcm[44:],
            "partial_frame": (
                struct.pack("<4sI4s", b"RIFF", 36 + 6, b"WAVE")
                + struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 2, 48000, 48000 * 4, 4, 16)
                + struct.pack("<4sI", b"data", 5)
                + b"\x00" * 5
                + b"\x00"
            ),
            "header_only_0samples": (
                struct.pack("<4sI4s", b"RIFF", 36, b"WAVE")
                + struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 2, 48000, 48000 * 4, 4, 16)
                + struct.pack("<4sI", b"data", 0)
            ),
            "wrong_sample_rate_44100": (
                struct.pack("<4sI4s", b"RIFF", 36 + len(pcm_data), b"WAVE")
                + struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 2, 44100, 44100 * 4, 4, 16)
                + struct.pack("<4sI", b"data", len(pcm_data))
                + pcm_data
            ),
            "mono_rejected_under_odaq": (
                struct.pack("<4sI4s", b"RIFF", 36 + 4, b"WAVE")
                + struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 1, 48000, 48000 * 2, 2, 16)
                + struct.pack("<4sI", b"data", 4)
                + b"\x00" * 4
            ),
            "float32_nan": make_f32([0.0, float("nan"), 0.25, -0.25]),
            "float32_pos_inf": make_f32([0.0, float("inf"), 0.25, -0.25]),
            "float32_neg_inf": make_f32([0.0, float("-inf"), 0.25, -0.25]),
            "float32_out_of_range": make_f32([0.0, 1.0001, 0.25, -0.25]),
        }
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for label, payload in corrupt_cases.items():
                with self.subTest(case=label):
                    with self.assertRaisesRegex(ValueError, "WAV ingestion guard rejected"):
                        stage.decode(payload, work, Path("/nonexistent-ffmpeg-must-not-run"))

    def test_run_strict_ffmpeg_rejects_stderr_and_stdout_on_exit_zero(self):
        stderr_buf = io.StringIO()
        stdout_buf = io.StringIO()
        with (
            patch.object(sys, "stderr", stderr_buf),
            patch.object(sys, "stdout", stdout_buf),
            patch.object(
                subprocess,
                "run",
                return_value=subprocess.CompletedProcess(
                    ["ffmpeg"], 0, stdout=b"", stderr=b"[wav] Packet corrupt\n"
                ),
            ),
            self.assertRaisesRegex(ValueError, "diagnostics despite exit 0"),
        ):
            stage.run_strict_ffmpeg(["ffmpeg"])
        self.assertIn("Packet corrupt", stderr_buf.getvalue())

        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        with (
            patch.object(sys, "stderr", stderr_buf),
            patch.object(sys, "stdout", stdout_buf),
            patch.object(
                subprocess,
                "run",
                return_value=subprocess.CompletedProcess(
                    ["ffmpeg"], 0, stdout=b"unexpected", stderr=b""
                ),
            ),
            self.assertRaisesRegex(ValueError, "unexpected stdout"),
        ):
            stage.run_strict_ffmpeg(["ffmpeg"])
        self.assertEqual(stdout_buf.getvalue(), "")
        self.assertEqual(stderr_buf.getvalue(), "unexpected")

        failed = subprocess.CompletedProcess(["ffmpeg"], 1, stdout=b"", stderr=b"")
        with (
            patch.object(subprocess, "run", return_value=failed),
            self.assertRaises(subprocess.CalledProcessError),
        ):
            stage.run_strict_ffmpeg(["ffmpeg"])

    @patch.object(stage, "NOTICES", NOTICE_PINS)
    def test_verify_receipt_rejects_non_finite_out_of_range_and_truncated_f32le(self):
        banner = (
            b"ffmpeg version example\nconfiguration: --example\n"
            b"libavcodec  60.1 / 60.1\nlibavformat 60.2 / 60.2\n"
            b"libavutil 1 / 1\nlibswresample 2 / 2\n"
        )
        build = stage.build_record("a" * 64, banner)
        decoder_pin = stage.digest(stage.canonical(build))
        clean_pcm = struct.pack("<4f", -1.0, 0.0, 0.5, 1.0)

        def write_stage(root, est_pcm, samples_per_channel=2):
            for name, data in NOTICES.items():
                (root / name).write_bytes(data)
            ref_sha = stage.digest(clean_pcm)
            est_sha = stage.digest(est_pcm)
            (root / f"{ref_sha}.f32le").write_bytes(clean_pcm)
            (root / f"{est_sha}.f32le").write_bytes(est_pcm)
            manifest = {
                "version": "odaq-v1-bsu",
                "sample_rate": 48000,
                "pairs": [
                    {
                        "id": "trial_test/est.wav",
                        "reference_sha256": ref_sha,
                        "estimate_sha256": est_sha,
                        "samples_per_channel": samples_per_channel,
                    }
                ],
            }
            manifest_bytes = stage.canonical(manifest)
            manifest_pin = stage.digest(manifest_bytes)
            (root / "manifest.json").write_bytes(manifest_bytes)
            (root / "decoder.json").write_bytes(stage.receipt(build, manifest_pin))
            return manifest_pin, est_sha

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pin, est_sha = write_stage(root, clean_pcm)
            stage.verify_receipt(root, build, decoder_pin, pin)

            # Symlinked .f32le must fail even with clean bytes.
            est_path = root / f"{est_sha}.f32le"
            backing = root / "backing.f32le"
            est_path.rename(backing)
            est_path.symlink_to(backing)
            with self.assertRaisesRegex(ValueError, "missing, linked or truncated stereo audio"):
                stage.verify_receipt(root, build, decoder_pin, pin)

        for label, bad_pcm, pattern in [
            ("nan", struct.pack("<4f", 0.0, float("nan"), 0.25, -0.25), "unexpected PCM payload"),
            ("pos_inf", struct.pack("<4f", 0.0, float("inf"), 0.25, -0.25), "unexpected PCM payload"),
            ("neg_inf", struct.pack("<4f", 0.0, float("-inf"), 0.25, -0.25), "unexpected PCM payload"),
            ("above_one", struct.pack("<4f", 0.0, 1.0001, 0.25, -0.25), "unexpected PCM payload"),
            ("below_neg_one", struct.pack("<4f", 0.0, -1.0001, 0.25, -0.25), "unexpected PCM payload"),
            ("truncated", clean_pcm[:12], "missing, linked or truncated stereo audio"),
        ]:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                pin, _ = write_stage(root, bad_pcm)
                with self.assertRaisesRegex(ValueError, pattern):
                    stage.verify_receipt(root, build, decoder_pin, pin)

        # Manifests omitting `pairs` or carrying an empty `pairs` list must fail closed.
        for label, bad_manifest in [
            ("missing_pairs", {"version": "odaq-v1-bsu", "sample_rate": 48000}),
            ("empty_pairs", {"version": "odaq-v1-bsu", "sample_rate": 48000, "pairs": []}),
        ]:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                for name, data in NOTICES.items():
                    (root / name).write_bytes(data)
                manifest_bytes = stage.canonical(bad_manifest)
                manifest_pin = stage.digest(manifest_bytes)
                (root / "manifest.json").write_bytes(manifest_bytes)
                (root / "decoder.json").write_bytes(stage.receipt(build, manifest_pin))
                with self.assertRaisesRegex(ValueError, "unexpected ODAQ manifest"):
                    stage.verify_receipt(root, build, decoder_pin, manifest_pin)

    def test_decode_deletes_stale_intermediates_before_each_pass(self):
        pcm_data = struct.pack("<4h", -32768, 0, 16384, 32767)
        valid_pcm = (
            struct.pack("<4sI4s", b"RIFF", 36 + len(pcm_data), b"WAVE")
            + struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 2, 48000, 48000 * 4, 4, 16)
            + struct.pack("<4sI", b"data", len(pcm_data))
            + pcm_data
        )

        # Pre-seed stale audio.flac and decoded.wav; if pass 1 exits without writing
        # audio.flac, decode must unlink both stale files and fail closed in pass 2.
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            flac, decoded = work / "audio.flac", work / "decoded.wav"
            flac.write_bytes(b"stale-flac")
            decoded.write_bytes(valid_pcm)
            with (
                patch.object(stage, "run_strict_ffmpeg", return_value=None),
                self.assertRaisesRegex(ValueError, "strict WAV decode rejected"),
            ):
                stage.decode(valid_pcm, work, Path("/nonexistent-ffmpeg"))
            self.assertFalse(flac.exists())
            self.assertFalse(decoded.exists())

        # If a stale decoded.wav appears before pass 2 and pass 2 fails, decoded.wav
        # must already be removed so prior decoded bytes cannot be reused.
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            flac, decoded = work / "audio.flac", work / "decoded.wav"

            def fake_pass1(_args):
                flac.write_bytes(b"fLaC-stub")
                decoded.write_bytes(valid_pcm)

            with (
                patch.object(stage, "run_strict_ffmpeg", side_effect=fake_pass1),
                self.assertRaisesRegex(ValueError, "strict WAV decode rejected"),
            ):
                stage.decode(valid_pcm, work, Path("/nonexistent-ffmpeg"))
            self.assertFalse(decoded.exists())


if __name__ == "__main__":
    result = unittest.main(exit=False).result
    if os.environ.get("GITHUB_ACTIONS") == "true" and result.skipped:
        sys.exit("Hosted ODAQ controls cannot skip the two-pass FFmpeg test")
    sys.exit(0 if result.wasSuccessful() else 1)
