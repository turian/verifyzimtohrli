"""Check the installed wheel in the scoring process before accepting its output."""

import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys
import sysconfig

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


def matches(record, expected):
    info = record.get("archive_info")
    return (record.get("url") == wheel.as_uri() and isinstance(info, dict)
            and digest == expected
            and info.get("hash", "sha256=" + expected) == "sha256=" + expected
            and info.get("hashes", {}).get("sha256", expected) == expected)


# The same installed modules must not authenticate a different origin or archive.
if (matches(origin | {"url": wheel.with_suffix(".tar.gz").as_uri()}, pin)
        or matches(origin, "0" * 64) or not matches(origin, pin)):
    raise SystemExit(2)
owned = {p.locate().resolve() for p in dist.files or ()}
if (Path(importlib.util.find_spec(name).origin) != root / "__init__.py"
        or not set(root.iterdir()) <= owned):
    raise SystemExit(2)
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
