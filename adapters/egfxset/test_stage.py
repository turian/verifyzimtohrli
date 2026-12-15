"""Offline parser controls only. No EGFxSet recordings or qualifying pairs."""

import hashlib
import io
import struct
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage


def waveform(width=3):
    # Mechanical signed extrema and one-bit impulses, interleaved left/right.
    samples = [-(1 << 23), 1, -1, (1 << 23) - 1]
    with io.BytesIO() as buf:
        with wave.open(buf, "wb") as wav:
            wav.setparams((2, width, 48000, 0, "NONE", ""))
            wav.writeframes(b"".join(n.to_bytes(3, "little", signed=True) for n in samples))
        return buf.getvalue()


class Reader(unittest.TestCase):
    def test_join_uses_performance_keys_even_when_orders_differ(self):
        left, right = ("Middle", 6, 22), ("Bridge", 2, 0)
        clean, echo = {left: 1, right: 2}, {right: 20, left: 10}
        self.assertEqual(stage.join(clean, echo), [(2, 20), (1, 10)])
        del echo[left]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            stage.join(clean, echo)
        echo[left] = 10
        self.assertEqual(stage.join(clean, echo), [(2, 20), (1, 10)])

    def test_real_mirdata_examples_are_different_performances(self):
        # Pinned tests/indexes/egfxset_index_1.0_sample.json, linked in README.
        clean = ["Clean/Middle/6-22.wav", "93c580d88d65400804f5c8f88f715ec1"]
        echo = ["TapeEcho/Bridge/2-0.wav", "bf9041e98fbc3c1145583d1601ab2d7b"]
        index = {"version": "1", "tracks": {
            "Clean_Middle/6-22": {"audio": clean},
            "TapeEcho_Bridge/2-0": {"audio": echo},
        }}
        self.assertEqual(stage.tracks(index, "Clean"), {("Middle", 6, 22): tuple(clean)})
        self.assertEqual(stage.tracks(index, "TapeEcho"), {("Bridge", 2, 0): tuple(echo)})
        with self.assertRaisesRegex(ValueError, "incomplete"):
            stage.pairs(index)
        index["tracks"]["Clean_Middle/6-22"]["audio"] = echo
        with self.assertRaisesRegex(ValueError, "disagree"):
            stage.tracks(index, "Clean")
        index["tracks"]["Clean_Middle/6-22"]["audio"] = clean
        self.assertEqual(stage.tracks(index, "Clean")[("Middle", 6, 22)], tuple(clean))

    def test_pcm24_low_bits_channel_order_and_format(self):
        data = waveform()
        expected = struct.pack("<4f", -1, -(2 ** -23), 2 ** -23, 1 - 2 ** -23)
        self.assertEqual(stage.decode(data), (expected, (2, 2)))
        for invalid in (waveform(2), data[:-1], data[:34] + b"\x14\0" + data[36:]):
            with self.assertRaises(ValueError):
                stage.decode(invalid)
        self.assertEqual(stage.decode(data), (expected, (2, 2)))

    def test_member_checksum_precedes_private_output(self):
        data = waveform()
        checksum = hashlib.md5(data, usedforsecurity=False).hexdigest()
        with tempfile.TemporaryDirectory() as tmp, io.BytesIO() as buf:
            out = Path(tmp)
            with ZipFile(buf, "w") as z:
                z.writestr("control.wav", data)
            with ZipFile(buf) as z:
                archive = z, hashlib.sha256(buf.getvalue()).hexdigest()
                with self.assertRaisesRegex(ValueError, "checksum"):
                    stage.asset(out, archive, ("control.wav", "0" * 32))
                self.assertEqual(list(out.iterdir()), [])
                asset, shape = stage.asset(out, archive, ("control.wav", checksum))
            self.assertEqual(shape, (2, 2))
            self.assertEqual((out / (asset["original_sha256"] + ".original")).read_bytes(), data)
            pcm = (out / (asset["staged_sha256"] + ".f32le")).read_bytes()
            self.assertEqual(pcm, stage.decode(data)[0])
            self.assertEqual(asset["scope"], "private-verification")


if __name__ == "__main__":
    unittest.main()
