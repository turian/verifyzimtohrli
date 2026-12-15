#!/usr/bin/env bash
# Hosted Ubuntu only. The host opens each private receipt. The scorer gets
# read-only inputs and a fresh tmpfs, never a writable checkout or cache.
set -euo pipefail
set -o noclobber
umask 077
cd "${GITHUB_WORKSPACE:?}"
stage="${RUNNER_TEMP:?}/zimt"
venv="$PWD/candidate/.venv"
runtime=$(uv python dir --offline)
image=$(jq -er '.image | select(test("@sha256:[0-9a-f]{64}$"))' adapters/reference/pins.json)

# Keep both sides of uv's interpreter links at their original paths.
if [[ $(id -u) == 0 || $(readlink -f "$venv/bin/python") != "$runtime"/* ]]; then
    echo "BLOCKED expected a non-root worker and a uv-managed interpreter" >&2
    exit 2
fi
sandbox=(
    docker run --rm --pull=never --network=none --read-only --log-driver=none
    --cap-drop=ALL --security-opt=no-new-privileges --user "$(id -u):$(id -g)"
    --tmpfs /tmp:rw,nodev,nosuid,mode=1777 --workdir /tmp
    -e HOME=/tmp -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e "VIRTUAL_ENV=$venv"
    --mount "type=bind,src=$runtime,dst=$runtime,readonly"
    --mount "type=bind,src=$venv,dst=$venv,readonly"
)

# Read the installed source on the host without importing the package.
cargo run --quiet --locked --offline --bin controls -- check-installed \
    "$venv/lib/python3.13/site-packages/torchzimtohrli"

# The controls-only job also runs this auxiliary probe. It needs just
# two native files. Keep its optional failure witness on the host.
if [[ ${1:-} == resonator ]]; then
    "${sandbox[@]}" \
        --mount "type=bind,src=$PWD/candidate/tools/probe_resonator.py,dst=/probe.py,readonly" \
        --mount "type=bind,src=$stage/smoke.json,dst=/stage/smoke.json,readonly" \
        --mount "type=bind,src=$stage/v07-v08.json,dst=/stage/v07-v08.json,readonly" \
        "$image" bash -euc '
            "$VIRTUAL_ENV/bin/python" -I -B /probe.py /stage --difference /tmp/difference.json > /tmp/summary || {
                status=$?
                if test -f /tmp/difference.json; then cat /tmp/difference.json; fi
                exit "$status"
            }
            cat /tmp/summary
        ' 2>/dev/null > "$RUNNER_TEMP/resonator-observation.txt" || {
            status=$?
            echo "Isolated CPU resonator probe failed ($status)" >&2
            exit "$status"
        }
    cargo run --quiet --locked --offline --bin controls -- check-energy \
        "$RUNNER_TEMP/resonator-observation.txt"
    echo "CPU resonator probe exited successfully"
    exit 0
fi

# Report only the two numeric x86 fields. Do not print brand strings or flags.
LC_ALL=C awk -F: '
    /^cpu family[[:space:]]*:/ { family = $2 }
    /^model[[:space:]]*:/ { model = $2 }
    family && model { exit }
    END {
        if (family !~ /^[[:space:]]*[0-9]+$/ || model !~ /^[[:space:]]*[0-9]+$/) exit 2
        printf "CPU family %d model %d\n", family, model
    }
' /proc/cpuinfo

for run in first second batched; do
    flag=--native
    if [[ $run == batched ]]; then flag=--native-batches; fi
    # Check the actual mounts before each replay. Opening for append must
    # fail even for files the runner owns. Creating a scratch file must work.
    "${sandbox[@]}" \
        --mount "type=bind,src=$PWD/candidate/tools/replay_controls.py,dst=/replay.py,readonly" \
        --mount "type=bind,src=$PWD/fixtures/synthetic/v1.json,dst=/inventory.json,readonly" \
        --mount "type=bind,src=$RUNNER_TEMP/inputs,dst=/inputs,readonly" \
        --mount "type=bind,src=$stage/fixtures.json,dst=/native.json,readonly" \
        "$image" bash -euc '
            : > /tmp/writable
            for file in "$VIRTUAL_ENV/pyvenv.cfg" /inventory.json /inputs/first-31.json /native.json; do
                test -r "$file"
                if ( : >> "$file" ) 2>/dev/null; then exit 1; fi
            done
            "$VIRTUAL_ENV/bin/python" -I -B /replay.py /inventory.json /inputs /tmp/result.json \
                "$1" /native.json >/dev/null
            test -f /tmp/result.json && test ! -L /tmp/result.json || exit 1
            cat /tmp/result.json
        ' replay "$flag" 2>/dev/null > "$RUNNER_TEMP/candidate-controls-$run.json" || {
            echo "BLOCKED isolated CPU replay ($run)" >&2
            exit 2
        }
done

# Exercise the production CLI on these two files before the normal recount.
cargo test --locked --offline --test controls -- --ignored
