"""Check the installed wheel in the scoring process before accepting its output."""

import base64
import csv
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
from pathlib import Path
import runpy
import sys
import sysconfig
import zipfile

env = Path(os.environ["VIRTUAL_ENV"])
name = "torchzimtohrli"
wheel = env / "torchzimtohrli-0.9.0-py3-none-any.whl"
pin = os.environ["ZIMT_WHEEL_SHA256"]
dist = importlib.metadata.distribution(name)
origin = json.loads(dist.read_text("direct_url.json"))
root = Path(sysconfig.get_path("purelib")) / name
if (Path(sys.prefix) != env or root.resolve() != env / "lib/python3.13/site-packages" / name
        or dist.version != "0.9.0" or wheel.is_symlink() or not wheel.is_file()):
    raise SystemExit(2)
with wheel.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()


def reject(reason):
    print(reason, file=sys.stderr)
    raise SystemExit(2)


info = origin.get("archive_info")
if origin.get("url") != wheel.as_uri():
    reject("wrong wheel origin")
if digest != pin:
    reject("wrong wheel digest")
if (not isinstance(info, dict)
        or info.get("hash", "sha256=" + pin) != "sha256=" + pin
        or info.get("hashes", {}).get("sha256", pin) != pin):
    reject("wrong recorded digest")


def record_entry(path, data):
    value = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
    return [path, "sha256=" + value.decode("ascii"), str(len(data))]


# Bind both RECORDs to the pinned archive, including the installed module bytes.
record = f"{name}-0.9.0.dist-info/RECORD"
with zipfile.ZipFile(wheel) as archive:
    rows = csv.reader(io.StringIO(archive.read(record).decode()))
    expected = [record_entry(path, archive.read(path))
                for path in archive.namelist() if path != record and not path.endswith("/")]
    if sorted(rows) != sorted(expected + [[record, "", ""]]):
        reject("wrong wheel RECORD")
installed = csv.reader(io.StringIO(dist.read_text("RECORD")))
modules = [row for row in expected if row[0].startswith(name + "/")]
if sorted(row for row in installed if row[0].startswith(name + "/")) != sorted(modules):
    reject("wrong installed RECORD")
owned = set()
for row in modules:
    file = root.parent / row[0]
    if file.is_symlink() or record_entry(row[0], file.read_bytes()) != row:
        reject("wrong installed module")
    owned.add(file)
if (Path(importlib.util.find_spec(name).origin) != root / "__init__.py"
        or not set(root.iterdir()) <= owned):
    raise SystemExit(2)
if sys.argv[1:] == ["--check-only"]:
    sys.exit(0)
sys.argv = sys.argv[1:]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
except SystemExit as result:
    if result.code not in (0, None):
        raise
if name not in sys.modules:
    raise SystemExit(2)
for key, module in tuple(sys.modules.items()):
    if key == name or key.startswith(name + "."):
        path = Path(module.__file__).resolve()
        filename = "__init__.py" if key == name else key.split(".")[-1] + ".py"
        if path != root / filename or path not in owned:
            raise SystemExit(2)
