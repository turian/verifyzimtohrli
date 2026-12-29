"""Prepare the full ODAQ v1 + BSU listening study in a new private directory."""

import argparse
import csv
import hashlib
import io
import json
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
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from zipfile import BadZipFile, ZipFile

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


# We decode at most this many recordings at once, and allow this much memory for each.
MAX_WORKERS = 16
WORKER_BYTES = 512 * 1024**2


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


def rust_tool(name, env_var):
    env_bin = os.environ.get(env_var)
    if env_bin:
        candidate = Path(env_bin)
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve(strict=True)
        raise ValueError(f"configured {env_var} binary is missing or not executable")
    repo_bin = Path(__file__).resolve().parents[2] / "target" / "debug" / name
    if repo_bin.is_file() and os.access(repo_bin, os.X_OK):
        return repo_bin.resolve(strict=True)
    found = shutil.which(name)
    if found:
        return Path(found).resolve(strict=True)
    raise ValueError(f"{name} binary is required for ODAQ staging")


def wav_guard_binary():
    return rust_tool("wav-guard", "ZIMT_WAV_GUARD")


def check_stage_binary():
    return rust_tool("check_stage", "ZIMT_CHECK_STAGE")


def validate_wav_file(path):
    guard = wav_guard_binary()
    result = subprocess.run(
        [guard, "validate", "--odaq", path],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise ValueError("WAV ingestion guard rejected ODAQ input")


def decode_strict_wav(source, dest, ffmpeg_binary):
    guard = wav_guard_binary()
    result = subprocess.run(
        [
            guard,
            "decode-strict",
            "--odaq",
            "--codec",
            "pcm16",
            "--ffmpeg",
            ffmpeg_binary,
            source,
            dest,
        ],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise ValueError("strict WAV decode rejected ODAQ audio")


def verify_staged_pcm(out, manifest_pin):
    checker = check_stage_binary()
    result = subprocess.run(
        [checker, "--pcm-only", manifest_pin, out],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise ValueError(result.stderr.strip() or "ODAQ stage PCM check failed")


def verify_receipt(out, build, decoder_pin, manifest_pin):
    check_decoder(build, decoder_pin)
    manifest_bytes = (out / "manifest.json").read_bytes()
    if digest(manifest_bytes) != manifest_pin:
        raise ValueError("ODAQ manifest SHA-256 mismatch")
    if (out / "decoder.json").read_bytes() != receipt(build, manifest_pin):
        raise ValueError("ODAQ decoder receipt mismatch")
    verify_notices(out)
    verify_staged_pcm(out, manifest_pin)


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
    # The Hub step's stdout is public. Both decoder streams go to the private one.
    _forward_stream(sys.stderr, result.stdout)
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
    for stale in (source, flac, decoded):
        stale.unlink(missing_ok=True)
    source.write_bytes(wav)
    validate_wav_file(source)
    cmd = [binary, *STRICT_FFMPEG_FLAGS]
    run_strict_ffmpeg(
        cmd + ["-y", "-i", source, "-vn", "-sn", "-dn", "-acodec", "flac", "-f", "flac", flac]
    )
    decoded.unlink(missing_ok=True)
    decode_strict_wav(flac, decoded, binary)
    return planar(decoded.read_bytes())


def decode_workers(cgroup=Path("/sys/fs/cgroup")):
    """How many recordings to decode at once with the CPUs and the memory that we may use."""
    affinity = getattr(os, "sched_getaffinity", None)
    limits = [
        MAX_WORKERS,
        len(affinity(0)) if affinity else os.cpu_count() or 1,
        os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // WORKER_BYTES,
    ]
    # A container sees its own limits here. Outside one the files are absent.
    with suppress(OSError, ValueError):
        quota, period = (cgroup / "cpu.max").read_text().split()
        limits.append(int(quota) // int(period))
    with suppress(OSError, ValueError):
        limits.append(int((cgroup / "memory.max").read_text()) // WORKER_BYTES)
    return max(1, min(limits))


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

    # Every recording once, in the order in which the trials first name it.
    names = list(dict.fromkeys(
        name for key in totals for name in (key.split("/")[0] + "/reference.wav", key)
    ))
    members = list(audio.namelist())
    if any(members.count(ROOT + name) != 1 for name in names):
        raise ValueError("missing or repeated ODAQ recording")
    with tempfile.TemporaryDirectory(dir=out) as tmp:

        def prepare(name):
            try:
                wav = audio.read(ROOT + name)
            except BadZipFile:  # Its message names the recording.
                raise ValueError("damaged ODAQ recording in the archive") from None
            with tempfile.TemporaryDirectory(dir=tmp) as work:
                pcm = decode(wav, Path(work), binary)
                sha = digest(pcm)
                # Two names can hold the same audio, so we move a complete file into place.
                part = Path(work) / "pcm"
                part.write_bytes(pcm)
                part.replace(out / (sha + ".f32le"))
            return digest(wav), sha, len(pcm) // 8

        # Each thread waits for its own FFmpeg and WAV guard processes. The first error
        # cancels the recordings that have not started and leaves this block.
        with ThreadPoolExecutor(decode_workers()) as pool:
            files = dict(zip(names, pool.map(prepare, names), strict=True))

    pairs = []
    for key, (count, total) in totals.items():
        trial, _ = key.split("/")
        ref = trial + "/reference.wav"
        original = trial.split("_", 1)[1] + ".wav"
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
