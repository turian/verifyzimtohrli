#!/usr/bin/env bash
# Reuse the offline native stage without modifying the sealed reference.
set -euo pipefail
stage=$(realpath "${1:?expected the absolute path to a completed reference stage}")
cd "$(dirname "$0")/.."
python3 -I -B adapters/reference/dispatch.py --check "$stage"
image=$(jq -er '.image | select(test("@sha256:[0-9a-f]{64}$"))' adapters/reference/pins.json)
flags=$(jq -er .cxxflags adapters/reference/pins.json)
cpu=$(python3 -I -B -c 'import os; print(min(os.sched_getaffinity(0)))')
docker run --rm --pull=never --network=none --read-only --cap-drop=ALL \
  --security-opt=no-new-privileges --user "$(id -u):$(id -g)" --cpuset-cpus "$cpu" \
  --tmpfs /tmp:rw,exec,nosuid,nodev,mode=1777 -e GITHUB_EVENT_NAME -e HOME=/tmp -e CXXFLAGS="$flags" \
  --mount "type=bind,src=$stage,dst=/stage,readonly" \
  --mount "type=bind,src=$PWD/scripts/profile_google.cc,dst=/profile.cc,readonly" \
  --mount "type=bind,src=$PWD/scripts/profile_cpu.py,dst=/cpu.py,readonly" \
  -w /stage/source "$image" bash -euo pipefail -c '
    read -ra flags <<< "$CXXFLAGS"
    mapfile -t objects < <(find build -name "*.o" ! -name pyohrli.o | sort)
    test "${#objects[@]}" -eq 11
    g++ -std=c++17 "${flags[@]}" -Icpp -Ithird_party/highway /profile.cc "${objects[@]}" -o /tmp/score
    sha256sum /profile.cc /tmp/score
    /stage/python/bin/python3.13 -I -B /cpu.py -- /tmp/score
    # Run the long-clip controls after timing and only on manual replays.
    if [[ ${GITHUB_EVENT_NAME:-} == workflow_dispatch ]]; then
      /stage/native --framing
    fi
  '
