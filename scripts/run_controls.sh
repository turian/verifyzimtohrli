#!/usr/bin/env bash
# Hosted Ubuntu only. The host opens each private receipt. The scorer gets
# read-only inputs and a fresh tmpfs, never a writable checkout or cache.
set -euo pipefail
set -o noclobber
umask 077
case ${1:-} in
    resonator|batch-order) ;;
    *) echo "BLOCKED unknown CPU replay mode" >&2; exit 2 ;;
esac
cd "${GITHUB_WORKSPACE:?}"
stage="${RUNNER_TEMP:?}/zimt"
venv="$RUNNER_TEMP/candidate-wheel"
pin=$(jq -er .wheel_sha256 "$RUNNER_TEMP/match.json")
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

sandbox+=(-e "ZIMT_WHEEL_SHA256=$pin")

# Read the installed source on the host without importing the package.
modules="$venv/lib/python3.13/site-packages/torchzimtohrli"
cargo run --quiet --locked --offline --bin controls -- check-installed "$modules"

# The controls-only job also runs this auxiliary probe. It needs just
# two native files. Keep its optional failure witness on the host.
if [[ ${1:-} == resonator ]]; then
    save_energy() {
        local summary
        IFS= read -r -d '' summary || return 1
        printf '%s' "$summary" > "$RUNNER_TEMP/resonator-observation.txt" || return 1
        cat > "$RUNNER_TEMP/energy.json"
    }
    "${sandbox[@]}" \
        --mount "type=bind,src=$PWD/candidate/tools/probe_resonator.py,dst=/probe.py,readonly" \
        --mount "type=bind,src=$stage/smoke.json,dst=/stage/smoke.json,readonly" \
        --mount "type=bind,src=$stage/v07-v08.json,dst=/stage/v07-v08.json,readonly" \
        "$image" bash -euc '
            "$VIRTUAL_ENV/bin/python" -I -B "$VIRTUAL_ENV/verify-wheel.py" \
                /probe.py /stage --difference /tmp/difference.json \
                --energy-words /tmp/energy.json > /tmp/summary || {
                status=$?
                if test -f /tmp/difference.json; then cat /tmp/difference.json; fi
                exit "$status"
            }
            test -f /tmp/energy.json && test ! -L /tmp/energy.json || exit 1
            cat /tmp/summary
            printf "\0"
            cat /tmp/energy.json
        ' 2>/dev/null | save_energy 2>/dev/null || {
            status=$?
            echo "Isolated CPU resonator probe failed ($status)" >&2
            exit "$status"
        }
    cargo run --quiet --locked --offline --bin controls -- check-energy \
        "$RUNNER_TEMP/resonator-observation.txt"
    echo "CPU resonator probe exited successfully"
    exit 0
fi

# Exercise the ODAQ observer with synthetic stereo data, never study rows.
"${sandbox[@]}" --mount "type=bind,src=$PWD/candidate/benchmarks/odaq.py,dst=/odaq.py,readonly" \
    "$image" "$venv/bin/python" -IB "$venv/test_odaq_device.py"
echo "Installed ODAQ device controls passed"

# Keep candidate output private and require completion of all three walks.
"${sandbox[@]}" \
    --mount "type=bind,src=$PWD/scripts/challenge_walk.py,dst=/challenge_walk.py,readonly" \
    --mount "type=bind,src=$stage/near-tie.jsonl,dst=/near-tie.jsonl,readonly" \
    "$image" "$venv/bin/python" -I -B "$venv/verify-wheel.py" \
        /challenge_walk.py /near-tie.jsonl --device cpu 2>"$RUNNER_TEMP/near-tie.stderr" |
    cmp -s - <(printf 'near-tie passed\n') || {
        echo "BLOCKED isolated CPU near-tie challenge" >&2
        exit 2
    }
echo "CPU near-tie path, prefixes, tie control and restoration passed"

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

# A literal NUL cannot occur in JSON. Split the two private byte streams
# without giving the container a writable host directory or unpacking paths.
save_replay() {
    local output=$1 receipt=$2 report
    if [[ $receipt == batch-order ]]; then
        IFS= read -r -d '' report || return 1
        printf '%s' "$report" > "$output" || return 1
        cat > "$output.batch-order.json"
    else
        cat > "$output"
    fi
}

for run in first second batched; do
    flag=--native
    receipt=scalar
    if [[ $run == batched ]]; then
        flag=--native-batches
        receipt=batch-order
    fi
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
            "$VIRTUAL_ENV/bin/python" -I -B "$VIRTUAL_ENV/verify-wheel.py" \
                /replay.py /inventory.json /inputs /tmp/result.json \
                "$1" /native.json >/dev/null
            test -f /tmp/result.json && test ! -L /tmp/result.json || exit 1
            cat /tmp/result.json
            if [[ $2 == batch-order ]]; then
                order=/tmp/result.json.batch-order.json
                test -f "$order" && test ! -L "$order" || exit 1
                printf "\0"
                cat "$order"
            fi
        ' replay "$flag" "$receipt" 2>/dev/null |
        save_replay "$RUNNER_TEMP/candidate-controls-$run.json" "$receipt" 2>/dev/null || {
            echo "BLOCKED isolated CPU replay ($run)" >&2
            exit 2
        }
done

batched="$RUNNER_TEMP/candidate-controls-batched.json"
cargo run --quiet --locked --offline --bin controls -- check-batches \
    "$batched" "$batched.batch-order.json"

# Exercise the production CLI on both scalar files before the normal recount.
ZIMT_CONTROL_MODULES="$modules" cargo test --locked --offline --test controls -- --ignored
