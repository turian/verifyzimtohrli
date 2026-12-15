"""Small offline controls for votes, keys, signed samples and private staging."""

import io
import struct
import sys
import tempfile
import unittest
import wave
from pathlib import Path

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

    def test_reject_wrong_archive_before_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wrong.zip"
            path.write_bytes(b"unexpected")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                stage.checked_zip(path, stage.ODAQ)


if __name__ == "__main__":
    unittest.main()
