#!/usr/bin/env bash
# Hosted Linux worker. Only the host opens the private score file.
set +x
set -euo pipefail
set -o noclobber
umask 077
[[ $# == 4 && $3 =~ ^[0-9a-f]{64}$ && $(id -u) != 0 ]] || exit 2
stage=$(realpath "$1")
odaq=$(realpath "$2")
output=$(realpath -m "$4")
[[ $output != "$stage"/* && $output != "$odaq"/* && ! -e $output && ! -L $4 ]] || exit 2
cd "$(dirname "$0")/.."
image=$(jq -er '.image | select(test("@sha256:[0-9a-f]{64}$"))' adapters/reference/pins.json)

# Discard compiler and native output, including tracebacks. Publish only
# validated digests after the entire isolated replay has succeeded.
result=$(docker run --rm --pull=never --network=none --read-only --log-driver=none \
    --cap-drop=ALL --security-opt=no-new-privileges --user "$(id -u):$(id -g)" \
    --tmpfs /tmp:rw,exec,nosuid,nodev,mode=1777 -w /tmp \
    -e HOME=/tmp -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
    --mount "type=bind,src=$stage,dst=/stage,readonly" \
    --mount "type=bind,src=$odaq,dst=/odaq,readonly" \
    --mount "type=bind,src=$PWD/adapters/reference,dst=/adapter,readonly" \
    --mount "type=bind,src=$PWD/provenance/source.json,dst=/source.json,readonly" \
    "$image" bash -euc '
        /stage/python/bin/python3.13 -I -B /adapter/ssse3.py "$1" >/dev/null
        cat /tmp/result
    ' replay "$3" 2>/dev/null) || {
    echo "BLOCKED Google SSSE3 replay" >&2
    exit 2
}
header=${result%%$'\n'*}
[[ $result == *$'\n'* && $header =~ ^([0-9a-f]{64})\ ([0-9a-f]{64})\ ([0-9a-f]{64})$ ]] || exit 2
printf '%s\n' "${result#*$'\n'}" > "$output"
printf 'Google static SSSE3 (-mssse3) SHA-256 object=%s wrapper=%s extension=%s\n' \
    "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}" "${BASH_REMATCH[3]}"
printf 'Google SSSE3 score SHA-256 %s\n' "$(sha256sum < "$output" | cut -d' ' -f1)"
