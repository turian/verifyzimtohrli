"""Prepare the full ODAQ v1 + BSU listening study in a new private directory."""

import argparse
import csv
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import wave
import xml.etree.ElementTree as ET
from array import array
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

# https://zenodo.org/records/10405774 and https://zenodo.org/records/13377284
ODAQ = "ef9004e2bce5876c6c8b1f44e211d9d9f9400fb736b17ddc7a649b40a50cd025"
BSU = "edae1cb0fa50f5931b71749cddd5096bf50484c21a89d00a3b1263337f30d4e9"
# Independently enumerated keys and [count, sum] over the published XML.
TOTALS = "5cfb5d7993f47a198264040a9d61c06e5d9dc7e837b230d02a2d0f24933696c8"
ROOT = "ODAQ/ODAQ_listening_test/"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked_zip(file, expected):
    with file.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"wrong SHA-256 for {file.name}")
    return ZipFile(file)


def ratings(xml):
    """Keep each supplied trial, even when another trial uses the same audio."""
    scores = defaultdict(list)
    for document in xml:
        for trial in ET.fromstring(document).findall("trials/trial"):
            name = trial.attrib["trialName"]
            for result in trial.findall("testFile"):
                filename = result.attrib["fileName"]
                if filename == "reference.wav":
                    continue
                score = float(result.attrib["score"])
                if not 0 <= score <= 100:
                    raise ValueError("MUSHRA score outside [0, 100]")
                scores[name + "/" + filename].append(score)
    return {key: [len(values), sum(values)] for key, values in sorted(scores.items())}


def inventory(audio, bsu):
    documents = (z.read(n) for z in (bsu, audio) for n in z.namelist() if n.endswith(".xml"))
    totals = ratings(documents)
    packed = json.dumps(totals, sort_keys=True, separators=(",", ":")).encode()
    if digest(packed) != TOTALS:
        raise ValueError("ODAQ trial names, vote counts or rating sums changed")
    return totals


def planar(wav):
    with wave.open(io.BytesIO(wav), "rb") as f:
        if (f.getnchannels(), f.getframerate(), f.getsampwidth()) != (2, 48000, 2):
            raise ValueError("expected stereo 48 kHz PCM16")
        # FFmpeg writes an open-ended WAV header to a pipe. Read to EOF.
        raw = f.readframes(f.getnframes())
    if not raw or len(raw) % 4:
        raise ValueError("incomplete stereo PCM")
    counts = array("h", raw)
    if sys.byteorder == "big":
        counts.byteswap()
    samples = array("f", (s / 32768 for c in (0, 1) for s in counts[c::2]))
    if sys.byteorder == "big":
        samples.byteswap()
    return samples.tobytes()


def decode(wav, work):
    # Mirror go/aio.Recode and Load. The first pass matters for float WAVs.
    source, flac = work / "input.wav", work / "audio.flac"
    source.write_bytes(wav)
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error"]
    subprocess.run(cmd + ["-y", "-i", source, "-vn", "-acodec", "flac", "-f", "flac", flac],
                   check=True)
    return planar(subprocess.check_output(
        cmd + ["-i", flac, "-vn", "-acodec", "pcm_s16le", "-f", "wav", "-ar", "48000", "-"]
    ))


def stage(audio, totals, out):
    out.mkdir(mode=0o700)
    for filename in ("_detailed_license.csv", "_license_disclaimer.txt"):
        (out / filename).write_bytes(audio.read("ODAQ/" + filename))
    with (out / "_detailed_license.csv").open(encoding="utf-8-sig", newline="") as f:
        terms = {r[0]: r[5] for r in csv.reader(f, delimiter=";") if r and r[0].endswith(".wav")}

    pairs = []
    files = {}
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        for key, (count, total) in totals.items():
            trial, _ = key.split("/")
            ref = trial + "/reference.wav"
            original = trial.split("_", 1)[1] + ".wav"
            for name in (ref, key):
                if name in files:
                    continue
                wav = audio.read(ROOT + name)
                pcm = decode(wav, Path(tmp))
                sha = digest(pcm)
                (out / (sha + ".f32le")).write_bytes(pcm)
                files[name] = (digest(wav), sha, len(pcm) // 8)
            wav_a, a, samples = files[ref]
            wav_b, b, size = files[key]
            if samples != size:
                raise ValueError("unmatched ODAQ durations")
            pairs.append({
                "id": key, "original": original, "license": terms[original],
                "reference_wav_sha256": wav_a, "estimate_wav_sha256": wav_b,
                "reference_sha256": a, "estimate_sha256": b,
                "channels": 2, "samples_per_channel": samples,
                "ratings": count, "mos": total / count,
            })

    manifest = {
        "version": "odaq-v1-bsu", "sample_rate": 48000, "pairs": pairs,
        "odaq_sha256": ODAQ, "bsu_sha256": BSU,
        "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
    }
    raw = (json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    (out / "manifest.json").write_bytes(raw)
    print(f"{len(pairs)} trial pairs, "
          f"{len({p['reference_sha256'] for p in pairs})} distinct PCM references, "
          f"{len({(p['reference_sha256'], p['estimate_sha256']) for p in pairs})} distinct PCM pairs",
          file=sys.stderr)
    return digest(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("odaq_zip", type=Path)
    parser.add_argument("bsu_zip", type=Path)
    parser.add_argument("output", type=Path, help="new directory outside the source tree")
    args = parser.parse_args()
    with checked_zip(args.odaq_zip, ODAQ) as audio, checked_zip(args.bsu_zip, BSU) as bsu:
        print(stage(audio, inventory(audio, bsu), args.output))


if __name__ == "__main__":
    main()
