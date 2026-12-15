"""Read a pinned distribution into a private tree for the Rust bundle check."""

import hashlib
import io
import json
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile


class Blocked(Exception):
    """Only fixed diagnostics may leave private staging."""


def pinned(path, digest):
    if not stat.S_ISREG(path.lstat().st_mode):
        raise Blocked("expected a regular input")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise Blocked("input digest mismatch")
    return raw


def stage(source, destination, allowed, root):
    wheel = destination == "wheel"
    prefix = "" if wheel else "torchzimtohrli-0.9.0/"
    names = {prefix + path for path in allowed}
    parents = {str(p) for name in names for p in Path(name).parents if p != Path(".")}
    seen = set()
    archive = zipfile.ZipFile(source) if wheel else tarfile.open(fileobj=source, mode="r:gz")
    with archive:
        for member in archive.infolist() if wheel else archive:
            if wheel:
                name = member.orig_filename
                directory = member.is_dir()
                kind = stat.S_IFMT(member.external_attr >> 16)
                expected = stat.S_IFDIR if directory else stat.S_IFREG
                if name != member.filename or kind not in (0, expected):
                    raise Blocked("invalid ZIP member")
                size = member.file_size
            else:
                name, directory, size = member.name, member.isdir(), member.size
                if not directory and member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE):
                    raise Blocked("invalid tar member")
            if directory:
                name = name.removesuffix("/")
            if name in seen:
                raise Blocked("duplicate member")
            seen.add(name)
            path = Path(name)
            if (
                not path.parts or path.is_absolute() or ".." in path.parts
                or "\\" in name or path.as_posix() != name
            ):
                raise Blocked("invalid member path")
            if directory:
                if name not in parents or size:
                    raise Blocked("unexpected directory")
                # ZIP iteration reads only the central directory. Open empty
                # entries too so zipfile checks each local header and name.
                if wheel:
                    try:
                        archive.read(member)
                    except zipfile.BadZipFile as exc:
                        raise Blocked("invalid ZIP directory") from exc
                continue
            if name not in names:
                raise Blocked("unlisted member")
            # Never apply archive permissions or follow archive link targets.
            target = root / name.removeprefix(prefix)
            target.parent.mkdir(parents=True, exist_ok=True)
            stream = archive.open(member) if wheel else archive.extractfile(member)
            with stream, target.open("xb") as out:
                shutil.copyfileobj(stream, out)


def check(checker, archive, archive_pin, inventory, inventory_pin):
    destination = {
        "torchzimtohrli-0.9.0-py3-none-any.whl": "wheel",
        "torchzimtohrli-0.9.0.tar.gz": "sdist",
    }.get(archive.name)
    if destination is None:
        raise Blocked("unexpected distribution name")
    raw = pinned(archive, archive_pin)
    allowed = json.loads(pinned(inventory, inventory_pin))["files"]
    with tempfile.TemporaryDirectory() as work:
        stage(io.BytesIO(raw), destination, [item["path"] for item in allowed], Path(work))
        # Rust verifies the inventory pin again, the destination, kinds, required
        # notices, completeness and the SHA-256 of every uncompressed file.
        result = subprocess.run(
            [checker, "bundle", destination, work, inventory, inventory_pin],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False,
        )
        matched = f"Matched {len(allowed)} files in private {destination} inventory\n"
        if result.returncode or result.stdout != matched.encode():
            raise Blocked("private inventory check failed")
    print(f"Matched private {destination} inventory")


if __name__ == "__main__":
    try:
        _, checker, archive, archive_pin, inventory, inventory_pin = sys.argv
        check(checker, Path(archive), archive_pin, Path(inventory), inventory_pin)
    except Blocked as exc:
        print(f"BLOCKED {exc}", file=sys.stderr)
        sys.exit(2)
    except Exception:
        print("BLOCKED unreadable archive or inventory", file=sys.stderr)
        sys.exit(2)
