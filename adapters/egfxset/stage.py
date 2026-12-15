"""Read EGFxSet v1 Clean and TapeEcho offline into a private real-v2 draft."""

import hashlib
import json
import re
import shutil
import struct
import sys
from array import array
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

RECORD = "https://zenodo.org/records/7044411"
INDEX_URL = "https://zenodo.org/records/13930501/files/egfxset_index_1.json"
INDEX_MD5 = "c72222f93e03fce0f6135a60aefe5312"
ARCHIVES = {
    "Clean": "cdb1b401960f56becc8640387910e78a",
    "TapeEcho": "77adf4a6a8ed4eb566b2b8e77735c7dc",
}


def checked(raw, expected):
    if hashlib.md5(raw, usedforsecurity=False).hexdigest() != expected:
        raise ValueError("published checksum mismatch")
    return raw


def tracks(index, effect):
    """Use the indexed spellings, including the two mirdata fret separators."""
    notes = {}
    for name, row in index["tracks"].items():
        if not name.startswith(effect + "_"):
            continue
        stem = name.removeprefix(effect + "_")
        match = re.fullmatch(r"([^/\\]+)/([1-6])[.-]([0-9]{1,2})", stem)
        member, checksum = row["audio"]
        if not match or member != f"{effect}/{stem}.wav":
            raise ValueError("indexed track and member disagree")
        pickup, string, fret = match.groups()
        key = pickup, int(string), int(fret)
        if int(fret) > 22 or key in notes or pickup in (".", ".."):
            raise ValueError("invalid or ambiguous performance")
        notes[key] = member, checksum
    return notes


def join(clean, echo):
    if clean.keys() != echo.keys():
        raise ValueError("incomplete EGFxSet v1 correspondence")
    return [(clean[k], echo[k]) for k in sorted(clean)]


def pairs(index):
    clean = tracks(index, "Clean")
    rows = join(clean, tracks(index, "TapeEcho"))
    if index["version"] != "1" or len(rows) != 690 or len({k[0] for k in clean}) != 5:
        raise ValueError("incomplete EGFxSet v1 grid")
    return rows


def decode(wav):
    """Read packed signed PCM24. Preserve channels, low bits and native duration."""
    if (wav[:4] != b"RIFF" or wav[8:12] != b"WAVE"
            or len(wav) != 8 + int.from_bytes(wav[4:8], "little")):
        raise ValueError("invalid RIFF")
    chunks = {}
    pos = 12
    while pos < len(wav):
        tag, size = struct.unpack_from("<4sI", wav, pos)
        pos += 8
        if pos + size + size % 2 > len(wav) or (tag in (b"fmt ", b"data") and tag in chunks):
            raise ValueError("invalid WAV chunk")
        chunks[tag] = memoryview(wav)[pos:pos + size]
        pos += size + size % 2
    fmt, raw = chunks[b"fmt "], chunks[b"data"]
    code, channels, rate, bps, width, bits = struct.unpack_from("<HHIIHH", fmt)
    # WAVE_FORMAT_EXTENSIBLE must specify 24 valid bits and the PCM subformat.
    if (code == 0xFFFE and len(fmt) >= 40 and struct.unpack_from("<HH", fmt, 16) == (22, 24)
            and fmt[24:40] == bytes.fromhex("0100000000001000800000aa00389b71")):
        code = 1
    if (code != 1 or channels not in (1, 2) or rate != 48000 or bits != 24
            or width != 3 * channels or bps != rate * width or not raw or len(raw) % width):
        raise ValueError("expected full frames of 48 kHz PCM24")
    samples = array("f", (
        int.from_bytes(raw[i:i + 3], "little", signed=True) / 8388608
        for c in range(channels) for i in range(3 * c, len(raw), width)
    ))
    if sys.byteorder != "little":
        samples.byteswap()
    if samples.itemsize != 4 or not any(samples):
        raise ValueError("expected active binary32 samples")
    return samples.tobytes(), (channels, len(raw) // width)


def save(out, data, suffix):
    digest = hashlib.sha256(data).hexdigest()
    (out / f"{digest}.{suffix}").write_bytes(data)
    return digest


def archive(stack, root, effect):
    stream = stack.enter_context((root / f"{effect}.zip").open("rb"))
    md5, sha = hashlib.md5(usedforsecurity=False), hashlib.sha256()
    while block := stream.read(1 << 20):
        md5.update(block)
        sha.update(block)
    if md5.hexdigest() != ARCHIVES[effect]:
        raise ValueError("wrong archive")
    files = stack.enter_context(ZipFile(stream))
    if len(files.namelist()) != len(set(files.namelist())):
        raise ValueError("ambiguous ZIP member")
    return files, sha.hexdigest()


def asset(out, archive_info, entry):
    member, expected = entry
    files, archive_sha = archive_info
    original = checked(files.read(member), expected)
    pcm, shape = decode(original)
    return {
        "member": member, "archive_sha256": archive_sha,
        "source_url": f"{RECORD}/files/{member.split('/')[0]}.zip",
        "original_sha256": save(out, original, "original"),
        "staged_sha256": save(out, pcm, "f32le"),
        "terms": "https://creativecommons.org/licenses/by/4.0/",
        "credit": "Hegel Pedroza, Gerardo Meza and Iran R. Roman, EGFxSet v1.0 (2022)",
        "scope": "private-verification",
    }, shape


def stage(root, out):
    raw = checked((root / "egfxset_index_1.json").read_bytes(), INDEX_MD5)
    rows = pairs(json.loads(raw))
    recipe = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with ExitStack() as stack:
        clean = archive(stack, root, "Clean")
        echo = archive(stack, root, "TapeEcho")
        out.mkdir(mode=0o700)
        try:
            mapping = save(out, raw, "mapping")
            grants = []
            for a, b in rows:
                reference, shape = asset(out, clean, a)
                estimate, other = asset(out, echo, b)
                if shape != other:
                    raise ValueError("unmatched native shapes")
                grants.append({
                    "source": "egfxset-v1/" + a[0], "group": "egfxset-v1",
                    "tuning_overlap": "unknown", "provider_release": "EGFxSet v1.0",
                    "mapping_url": INDEX_URL, "mapping_sha256": mapping,
                    "preprocessing": f"PCM24 / 2^23, full 48 kHz channel-major f32le, stage.py {recipe}",
                    "channels": shape[0], "samples_per_channel": shape[1],
                    "reference": reference, "variants": [{
                        "id": "egfxset-v1/" + b[0], "condition": "TapeEcho",
                        "evidence": f"{a[0]} -> {b[0]}", "estimate": estimate,
                    }],
                })
            (out / "draft-grants.json").write_text(json.dumps(grants, indent=2) + "\n", encoding="utf-8")
        except BaseException:
            shutil.rmtree(out)
            raise


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--private-verification":
        sys.exit("usage: stage.py --private-verification INPUT_DIRECTORY NEW_PRIVATE_DIRECTORY")
    try:
        stage(Path(sys.argv[2]), Path(sys.argv[3]))
    except Exception:
        sys.exit("EGFxSet staging failed. Check inputs, checksums, correspondence, PCM and destination.")
