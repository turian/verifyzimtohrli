"""Prepare the full ODAQ v1 + BSU listening study in a new private directory."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import shutil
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
# Raw archive members reviewed in https://github.com/turian/verifyzimtohrli/issues/6#issuecomment-7725892925
NOTICES = {
    "_detailed_license.csv": "b5092654bd141993f4209853c2378d67bac1bc67443ad2e5d5db19d653ec4608",
    "_license_disclaimer.txt": "15ec5b9ef55238eb137c61de1f45e1408f064a4cfb4adfbbd625848e166bfdb0",
}
# Independently enumerated keys and [count, sum] over the published XML.
TOTALS = "5cfb5d7993f47a198264040a9d61c06e5d9dc7e837b230d02a2d0f24933696c8"
ROOT = "ODAQ/ODAQ_listening_test/"
STRICT_FFMPEG_FLAGS = [
    "-v",
    "error",
    "-xerror",
    "-err_detect",
    "+crccheck+bitstream+buffer+explode",
    "-nostdin",
    "-hide_banner",
]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(record):
    return (json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def check_platform():
    if sys.byteorder != "little" or (array("h").itemsize, array("f").itemsize) != (2, 4):
        raise ValueError("expected little-endian PCM16 and binary32 arrays")


def build_record(executable_sha256, banner):
    lines = banner.decode().splitlines()
    libraries = dict(line.split(maxsplit=1) for line in lines if line.startswith("lib"))
    if not lines or not lines[0].startswith("ffmpeg version ") or not {
        "libavcodec", "libavformat", "libavutil", "libswresample"
    }.issubset(libraries):
        raise ValueError("incomplete FFmpeg build or dependency report")
    return {
        "version": "odaq-decoder-v1",
        "ffmpeg": lines[0],
        "executable_sha256": executable_sha256,
        "build_report_sha256": digest(banner),
        "libraries": libraries,
        "python": [sys.implementation.name, platform.python_version()],
        "importer_sha256": digest(Path(__file__).read_bytes()),
    }


def decoder():
    check_platform()
    found = shutil.which("ffmpeg")
    if not found:
        raise ValueError("FFmpeg is required for ODAQ staging")
    binary = Path(found).resolve(strict=True)
    with binary.open("rb") as stream:
        pin = hashlib.file_digest(stream, "sha256").hexdigest()
    banner = subprocess.check_output([binary, "-version"], stderr=subprocess.DEVNULL)
    return binary, build_record(pin, banner)


def check_decoder(build, expected):
    if digest(canonical(build)) != expected:
        raise ValueError("ODAQ decoder SHA-256 mismatch")


def receipt(build, manifest_pin):
    return canonical({"version": "odaq-receipt-v1", "decoder": build, "manifest_sha256": manifest_pin})


def verify_notices(out):
    for name, expected in NOTICES.items():
        path = out / name
        if path.is_symlink() or not path.is_file() or digest(path.read_bytes()) != expected:
            raise ValueError(f"missing or changed ODAQ notice: {name}")


def validate_f32le_bytes(pcm, expected_samples_per_channel):
    check_platform()
    if type(expected_samples_per_channel) is not int or expected_samples_per_channel <= 0:
        raise ValueError("invalid stereo f32le sample count")
    if len(pcm) != expected_samples_per_channel * 8:
        raise ValueError("invalid stereo f32le PCM byte length")
    samples = array("f")
    samples.frombytes(pcm)
    for value in samples:
        if not math.isfinite(value) or value < -1.0 or value > 1.0:
            raise ValueError("f32le PCM sample is non-finite or outside [-1, 1]")


def wav_guard_binary():
    env_bin = os.environ.get("ZIMT_WAV_GUARD")
    if env_bin:
        candidate = Path(env_bin)
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve(strict=True)
        raise ValueError("configured ZIMT_WAV_GUARD binary is missing or not executable")
    repo_bin = Path(__file__).resolve().parents[2] / "target" / "debug" / "wav-guard"
    if repo_bin.is_file() and os.access(repo_bin, os.X_OK):
        return repo_bin.resolve(strict=True)
    found = shutil.which("wav-guard")
    if found:
        return Path(found).resolve(strict=True)
    raise ValueError("wav-guard binary is required for ODAQ WAV validation")


def validate_wav_file(path):
    guard = wav_guard_binary()
    result = subprocess.run(
        [guard, "validate", "--odaq", path],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise ValueError("WAV ingestion guard rejected ODAQ input")


def verify_staged_pcm(out, manifest_obj):
    pairs = manifest_obj.get("pairs")
    if pairs is None:
        return
    if not isinstance(pairs, list):
        raise ValueError("invalid ODAQ manifest pairs")
    seen = {}
    for pair in pairs:
        if not isinstance(pair, dict):
            raise ValueError("invalid ODAQ manifest pair")
        samples = pair.get("samples_per_channel")
        if type(samples) is not int or samples <= 0:
            raise ValueError("invalid ODAQ pair sample count")
        for field in ("reference_sha256", "estimate_sha256"):
            sha = pair.get(field)
            if (
                not isinstance(sha, str)
                or len(sha) != 64
                or any(c not in "0123456789abcdef" for c in sha)
            ):
                raise ValueError("invalid ODAQ PCM digest")
            if sha in seen:
                if seen[sha] != samples:
                    raise ValueError("inconsistent ODAQ PCM sample count")
                continue
            path = out / f"{sha}.f32le"
            if path.is_symlink() or not path.is_file():
                raise ValueError("missing or linked ODAQ PCM file")
            pcm = path.read_bytes()
            if digest(pcm) != sha:
                raise ValueError("ODAQ PCM SHA-256 mismatch")
            validate_f32le_bytes(pcm, samples)
            seen[sha] = samples


def verify_receipt(out, build, decoder_pin, manifest_pin):
    check_decoder(build, decoder_pin)
    manifest_bytes = (out / "manifest.json").read_bytes()
    if digest(manifest_bytes) != manifest_pin:
        raise ValueError("ODAQ manifest SHA-256 mismatch")
    if (out / "decoder.json").read_bytes() != receipt(build, manifest_pin):
        raise ValueError("ODAQ decoder receipt mismatch")
    verify_notices(out)
    verify_staged_pcm(out, json.loads(manifest_bytes))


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
    check_platform()
    with wave.open(io.BytesIO(wav), "rb") as f:
        if (f.getnchannels(), f.getframerate(), f.getsampwidth()) != (2, 48000, 2):
            raise ValueError("expected stereo 48 kHz PCM16")
        # FFmpeg writes an open-ended WAV header to a pipe. Read to EOF.
        raw = f.readframes(f.getnframes())
    if not raw or len(raw) % 4:
        raise ValueError("incomplete stereo PCM")
    counts = array("h", raw)
    samples = array("f", (s / 32768 for c in (0, 1) for s in counts[c::2]))
    return samples.tobytes()


def _forward_stream(stream, data):
    if not data:
        return
    if hasattr(stream, "buffer"):
        stream.buffer.write(data)
        stream.buffer.flush()
    else:
        stream.write(data.decode("utf-8", errors="replace"))
        stream.flush()


def run_strict_ffmpeg(args):
    result = subprocess.run(args, capture_output=True, check=False)
    _forward_stream(sys.stdout, result.stdout)
    _forward_stream(sys.stderr, result.stderr)
    if result.returncode != 0:
        raise subprocess.CalledProcessError(
            result.returncode, result.args, result.stdout, result.stderr
        )
    if result.stderr.strip():
        raise ValueError("FFmpeg emitted diagnostics despite exit 0")
    if result.stdout:
        raise ValueError("FFmpeg emitted unexpected stdout")


def decode(wav, work, binary):
    # Mirror go/aio.Recode and Load. The first pass matters for float WAVs.
    source, flac, decoded = work / "input.wav", work / "audio.flac", work / "decoded.wav"
    source.write_bytes(wav)
    validate_wav_file(source)
    cmd = [binary, *STRICT_FFMPEG_FLAGS]
    run_strict_ffmpeg(
        cmd + ["-y", "-i", source, "-vn", "-sn", "-dn", "-acodec", "flac", "-f", "flac", flac]
    )
    run_strict_ffmpeg(
        cmd
        + [
            "-y",
            "-i",
            flac,
            "-vn",
            "-sn",
            "-dn",
            "-acodec",
            "pcm_s16le",
            "-f",
            "wav",
            "-ar",
            "48000",
            decoded,
        ]
    )
    validate_wav_file(decoded)
    pcm = planar(decoded.read_bytes())
    validate_f32le_bytes(pcm, len(pcm) // 8)
    return pcm


def stage(audio, totals, out, decoder_pin=None):
    binary, build = decoder()
    if decoder_pin is None:
        decoder_pin = digest(canonical(build))
    check_decoder(build, decoder_pin)
    out.mkdir(mode=0o700)
    for filename in NOTICES:
        (out / filename).write_bytes(audio.read("ODAQ/" + filename))
    verify_notices(out)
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
                pcm = decode(wav, Path(tmp), binary)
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
        "ffmpeg": build["ffmpeg"],
    }
    raw = canonical(manifest)
    manifest_pin = digest(raw)
    (out / "manifest.json").write_bytes(raw)
    (out / "decoder.json").write_bytes(receipt(build, manifest_pin))
    verify_receipt(out, decoder()[1], decoder_pin, manifest_pin)
    print(f"{len(pairs)} trial pairs, "
          f"{len({p['reference_sha256'] for p in pairs})} distinct PCM references, "
          f"{len({(p['reference_sha256'], p['estimate_sha256']) for p in pairs})} distinct PCM pairs",
          file=sys.stderr)
    return manifest_pin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path, help="ODAQ.zip BSU.zip NEW_PRIVATE_DIR")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--decoder-pin", action="store_true", help="print the current decoder SHA-256")
    mode.add_argument("--verify-receipt", type=Path, metavar="PRIVATE_DIR")
    parser.add_argument("--decoder-sha256")
    parser.add_argument("--manifest-sha256")
    args = parser.parse_args()
    if args.decoder_pin:
        if args.paths or args.decoder_sha256 is not None or args.manifest_sha256 is not None:
            parser.error("--decoder-pin takes no other arguments")
        print(digest(canonical(decoder()[1])))
        return
    if args.verify_receipt is not None:
        if args.paths or not args.decoder_sha256 or not args.manifest_sha256:
            parser.error("--verify-receipt requires --decoder-sha256 and --manifest-sha256")
        verify_receipt(args.verify_receipt, decoder()[1], args.decoder_sha256, args.manifest_sha256)
        return
    if len(args.paths) != 3 or args.manifest_sha256 is not None:
        parser.error("expected ODAQ.zip BSU.zip NEW_PRIVATE_DIR [--decoder-sha256 PIN]")
    archive, additional, out = args.paths
    with checked_zip(archive, ODAQ) as audio, checked_zip(additional, BSU) as bsu:
        print(stage(audio, inventory(audio, bsu), out, args.decoder_sha256))


if __name__ == "__main__":
    main()
