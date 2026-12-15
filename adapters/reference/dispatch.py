"""Check the effective Highway calls in the actual extension compiler input."""

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

SOURCE = Path("cpp/zimt/zimtohrli.cc")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def target(text, sites):
    # For a single static target Highway expands each call to N_TARGET::function.
    # A runtime dispatch table or an omitted call must not look like static SSE2.
    pattern = r"\bN_([A-Z0-9_]+)\s*::\s*(" + "|".join(sites) + r")\s*\("
    calls = re.findall(pattern, text)
    if len(sites) != 8 or [name for _, name in calls] != sites:
        raise ValueError("missing, indirect or reordered Highway calls")
    targets = {name for name, _ in calls}
    if len(targets) != 1:
        raise ValueError("mixed Highway targets")
    return targets.pop()


def linked_object(link_map):
    objects = [
        Path(line[5:]).resolve()
        for line in link_map.read_text().splitlines()
        if line.startswith("LOAD ") and line.endswith("/zimtohrli.o")
    ]
    if len(objects) != 1:
        raise ValueError(f"{link_map.name}: expected exactly one scoring object")
    return objects[0]


def compare(extension, probe):
    if extension != probe:
        raise ValueError("extension and probe targets differ")
    if extension != "SSE2":
        raise ValueError("expected the pinned SSE2 target")


def main(compiler):
    stage = Path("/stage")
    obj = linked_object(stage / "extension.map")
    if obj != linked_object(stage / "native.map"):
        raise ValueError("direct probe did not link the extension's scoring object")
    sites = re.findall(r"HWY_DYNAMIC_DISPATCH\((\w+)\)", SOURCE.read_text())
    extension = target(obj.with_suffix(".ii").read_text(), sites)

    def preprocess(*extra):
        command = [*compiler, *extra, "-E", "-P", SOURCE]
        return target(subprocess.check_output(command, text=True), sites)

    probe = preprocess()
    compare(extension, probe)
    changed = preprocess("-mssse3")
    if changed != "SSSE3":
        raise ValueError("target control did not select SSSE3")
    try:
        compare(extension, changed)
    except ValueError as error:
        if str(error) != "extension and probe targets differ":
            raise
    else:
        raise ValueError("missed target mismatch")
    compare(extension, probe)

    (library,) = (stage / "google_latest").glob("_pyohrli*.so")
    receipt = {
        "version": "highway-dispatch-v1",
        "sites": sites,
        "extension": extension,
        "probe": probe,
        "probe_command": compiler,
        "rejected_probe": changed,
        "sha256": {
            path.name: digest(path)
            for path in (SOURCE, obj.with_suffix(".ii"), obj, library, stage / "native")
        },
    }
    (stage / "dispatch.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
