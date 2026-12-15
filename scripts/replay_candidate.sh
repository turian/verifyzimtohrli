#!/usr/bin/env bash
# Hosted Native references job, after native staging and the archive identity check.
# Usage: bash scripts/replay_candidate.sh STAGED_ARCHIVES VERIFIED_MATCH.json
set -euo pipefail
set -o noclobber
umask 077
cd "${GITHUB_WORKSPACE:?}"
stage=${1:?}
identity=${2:?}
work=${RUNNER_TEMP:?}/candidate-wheel
wheel=torchzimtohrli-0.9.0-py3-none-any.whl
digest() { sha256sum "$1" | cut -d' ' -f1; }
blocked() { echo "BLOCKED candidate wheel $1" >&2; exit 2; }

# The five pins come from the preceding verifier step, never from the archive.
commit=$(git -C candidate rev-parse HEAD)
lock=$(digest candidate/uv.lock)
manifest=$(jq -er .manifest_sha256 "$identity")
sdist=$(jq -er .sdist_sha256 "$identity")
pin=$(jq -er .wheel_sha256 "$identity")
check_modules() {
    target/debug/candidate --source-modules "$1" "$stage" "$manifest" "$commit" \
        "$lock" "$sdist" "$pin" | cmp -s - "$identity"
}
git -C candidate diff --quiet "$commit" -- pyproject.toml uv.lock tools/replay_controls.py \
    tools/probe_resonator.py || blocked "producer checkout"
reviewed=$(mktemp -d "$RUNNER_TEMP/reviewed-wheel.XXXXXXXX")
git -C candidate archive "$commit" src/torchzimtohrli | tar -x -C "$reviewed"
check_modules "$reviewed/src/torchzimtohrli" || blocked "source identity"

# A clean, external environment with locked dependencies and no project install.
[[ ! -e $work && ! -L $work && $(realpath -m "$work") != "$PWD"/* ]] || blocked "environment"
export UV_PROJECT_ENVIRONMENT="$work" UV_PYTHON=3.13.18 UV_OFFLINE=1
uv sync --project candidate --locked --no-dev --no-install-project \
    > "$reviewed/dependencies.log" 2>&1 || blocked "dependencies"
cp "$stage/$wheel" "$work/$wheel"
[[ $(digest "$work/$wheel") == "$pin" ]] || blocked "staged digest"
uv pip install --python "$work/bin/python" --no-deps "$work/$wheel" \
    > "$reviewed/install.log" 2>&1 || blocked "installation"
uv pip check --python "$work/bin/python" > "$reviewed/check.log" 2>&1 || blocked "dependencies"
modules="$work/lib/python3.13/site-packages/torchzimtohrli"
check_modules "$modules" || blocked "installed bytes"

# Run in each read-only scorer container, in the same interpreter as the public call.
cat > "$work/verify-wheel.py" <<'PY'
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
PY

ZIMT_WHEEL_SHA256="$pin" bash scripts/run_controls.sh batch-order
check_modules "$modules" || blocked "post-replay identity"
[[ $(digest "$work/$wheel") == "$pin" ]] || blocked "post-replay digest"

# Bind the staged wheel to the exact files consumed by the subsequent Rust recounts.
first="$RUNNER_TEMP/candidate-controls-first.json"
batched="$RUNNER_TEMP/candidate-controls-batched.json"
verifier=$(git rev-parse HEAD)
scalar_sha=$(digest "$first")
repeat_sha=$(digest "$RUNNER_TEMP/candidate-controls-second.json")
batch_sha=$(digest "$batched")
order_sha=$(digest "$batched.batch-order.json")
jq -n --slurpfile archive "$identity" --slurpfile first "$first" \
    --arg verifier "$verifier" --arg scalar "$scalar_sha" --arg repeat "$repeat_sha" \
    --arg batch "$batch_sha" --arg order "$order_sha" '
    {schema:"installed-wheel-replay-v1", qualification:"UNMEASURED",
     run_id:env.GITHUB_RUN_ID, attempt:env.GITHUB_RUN_ATTEMPT, runner_os:env.RUNNER_OS,
     verifier:$verifier, archive:$archive[0], environment:$first[0].environment,
     device:"cpu", module:"torchzimtohrli/__init__.py", origin:"verified-local-wheel",
     inventory_sha256:$first[0].inventory_sha256, benchmark_pairs:0,
     receipts_sha256:{first:$scalar,second:$repeat,batched:$batch,batch_order:$order}}' \
    > "$RUNNER_TEMP/candidate-wheel-replay.json"
echo "Verified wheel origin and bound CPU replay receipts. Qualification remains UNMEASURED."
