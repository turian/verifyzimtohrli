#!/usr/bin/env bash
# The staging crate keeps the same relative path to the production module.
set -euo pipefail
cd "${1:?expected staging crate}"
out=${2:?expected new absolute output directory}
mkdir "$out"
mkdir "$out/generated"
export CARGO_TARGET_DIR="$out/target"
sha256sum Cargo.toml Cargo.lock ../src/alignment_step.rs
sysroot=$(rustc --print sysroot)
charon cargo --preset=aeneas --sysroot="$sysroot" --start-from=crate::step \
  --dest-file "$out/walk_step.llbc" -- --lib --locked --offline
test -s "$out/walk_step.llbc"
aeneas -backend lean -abort-on-error -dest "$out/generated" "$out/walk_step.llbc"
mapfile -d '' -t modules < <(find "$out/generated" -type f -name '*.lean' -print0)
if (( ${#modules[@]} != 1 )); then
  echo "Expected exactly one generated Lean module" >&2
  exit 1
fi
test -s "${modules[0]}"
cp "${modules[0]}" "$out/WalkStep.lean"
sha256sum "$out/walk_step.llbc" "$out/WalkStep.lean"
cat "$out/WalkStep.lean"
