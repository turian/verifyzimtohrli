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
    tools/probe_resonator.py benchmarks/odaq.py || blocked "producer checkout"
reviewed=$(mktemp -d "$RUNNER_TEMP/reviewed-wheel.XXXXXXXX")
git -C candidate archive "$commit" src/torchzimtohrli | tar -x -C "$reviewed"
check_modules "$reviewed/src/torchzimtohrli" || blocked "source identity"

# A clean, external environment with locked dependencies and no project install.
[[ ! -e $work && ! -L $work && $(realpath -m "$work") != "$PWD"/* ]] || blocked "environment"
export UV_PROJECT_ENVIRONMENT="$work" UV_PYTHON=3.13.18 UV_OFFLINE=1
uv sync --project candidate --locked --no-dev --no-install-project \
    > "$reviewed/dependencies.log" 2>&1 || blocked "dependency sync"
cp "$stage/$wheel" "$work/$wheel"
[[ $(digest "$work/$wheel") == "$pin" ]] || blocked "staged digest"
uv pip install --python "$work/bin/python" --no-deps "$work/$wheel" \
    > "$reviewed/install.log" 2>&1 || blocked "installation"
uv pip check --python "$work/bin/python" > "$reviewed/check.log" 2>&1 || blocked "dependency consistency"
modules="$work/lib/python3.13/site-packages/torchzimtohrli"
check_modules "$modules" || blocked "installed bytes"

# Run in each read-only scorer container, in the same interpreter as the public call.
cp scripts/verify_wheel.py "$work/verify-wheel.py"
cp scripts/odaq_device.py scripts/test_odaq_device.py "$work/"

# Exercise the copied launcher without importing the scorer on the host.
probe() {
    VIRTUAL_ENV="$work" ZIMT_WHEEL_SHA256="$pin" \
        "$work/bin/python" -IB "$work/verify-wheel.py" --check-only
}
challenge() (
    local file=$1 reason=$2 status=0
    mv "$file" "$file.original"
    trap 'mv -f "$file.original" "$file"' EXIT
    if [[ $# == 3 ]]; then
        jq -e "$3" "$file.original" > "$file"
    else
        { cat "$file.original"; printf x; } > "$file"
    fi
    probe 2> "$reviewed/$reason.log" || status=$?
    [[ $status == 2 && $(< "$reviewed/$reason.log") == "$reason" ]] || blocked "$reason challenge"
)
origin="${modules}-0.9.0.dist-info/direct_url.json"
probe
challenge "$origin" "wrong wheel origin" '.url += ".other"'
probe
challenge "$origin" "wrong recorded digest" '.archive_info.hashes.sha256 = ("0" * 64)'
probe
challenge "$work/$wheel" "wrong wheel digest"
probe
challenge "$modules/__init__.py" "wrong installed module"
probe

bash scripts/run_controls.sh batch-order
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

# Challenge the reader with the same worker-local files, then restore the receipt.
receipt="$RUNNER_TEMP/candidate-wheel-replay.json"
proof=$(digest "$receipt")
replay() {
    target/debug/controls check-replay "$RUNNER_TEMP" "$verifier" "$1" "$2"
}
reject_replay() {
    local status=0
    replay "$1" "$2" 2> "$reviewed/$3" || status=$?
    [[ $status == 2 && $(< "$reviewed/$3") == "BLOCKED $3" ]] || blocked "$3 challenge"
}
replay "$pin" "$proof" > "$reviewed/recount.json"
reject_replay "$sdist" "$proof" "CPU wheel identity"
(
    mv "$receipt" "$receipt.original"
    trap 'mv -f "$receipt.original" "$receipt"' EXIT
    jq '.device = "cuda"' "$receipt.original" > "$receipt"
    reject_replay "$pin" "$proof" "CPU receipt digest"
    reject_replay "$pin" "$(digest "$receipt")" "CPU replay context"
    jq '.receipts_sha256.second = .receipts_sha256.batch_order' "$receipt.original" >| "$receipt"
    reject_replay "$pin" "$(digest "$receipt")" "CPU replay file digests"
)
replay "$pin" "$proof" | cmp - "$reviewed/recount.json"
jq -ce 'select(.cpu_controls == "MATCH" and .benchmark_pairs == 0 and .qualification == "UNMEASURED")
    | {cpu_controls, benchmark_pairs, qualification, verifier, wheel_sha256, receipt_sha256}' "$reviewed/recount.json"
