#!/usr/bin/env bash
# Build once, audit both installations and challenge the same staged archives.
set -euo pipefail
umask 077
rustc --version --verbose
rustup show active-toolchain
cargo fetch --locked
cargo build --locked --offline --bin candidate
cd candidate
test "$(git rev-parse HEAD)" = "$PRODUCER"
echo "$LOCK  uv.lock" | sha256sum --check -
mkdir "$RUNNER_TEMP/reviewed"
git archive "$PRODUCER" src/torchzimtohrli LICENSE THIRD_PARTY_NOTICES.md | tar -x -C "$RUNNER_TEMP/reviewed"
chmod -R a-w "$RUNNER_TEMP/reviewed"
uv python install "$UV_PYTHON"
uv lock --check
uv sync --locked
build_env="$RUNNER_TEMP/package-build"
UV_PROJECT_ENVIRONMENT="$build_env" uv sync --locked --offline --only-group build
uv build --offline --no-build-isolation --python "$build_env/bin/python" --sdist
uv build --offline --no-build-isolation --python "$build_env/bin/python" \
  --wheel dist/*.tar.gz --out-dir dist
sha256sum dist/*.tar.gz dist/*.whl > "$RUNNER_TEMP/archives.sha256"
python_path="$(uv run --locked --offline python -Ic 'import sys; print(sys._base_executable)')"
sudo unshare --net -- setpriv --reuid="$(id -u)" --regid="$(id -g)" --clear-groups \
  --no-new-privs env -i HOME="$HOME" PATH="$PATH" UV_PYTHON="$python_path" \
  UV_CACHE_DIR="$(uv cache dir)" UV_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  uv run --locked --offline --no-sync python -I tools/check_dist.py > "$RUNNER_TEMP/producer.json"
sha256sum --check --status "$RUNNER_TEMP/archives.sha256"
jq -e --arg python "$UV_PYTHON" '.build.python == $python' dist/manifest.json
cd "$GITHUB_WORKSPACE"
stage="$RUNNER_TEMP/staged-archives"
mkdir "$stage"
original=candidate/dist
source_file=torchzimtohrli-0.9.0.tar.gz
wheel=torchzimtohrli-0.9.0-py3-none-any.whl
digest() { sha256sum "$1" | cut -d' ' -f1; }
manifest=$(digest "$original/manifest.json")
sdist_sha=$(digest "$original/$source_file")
wheel_sha=$(digest "$original/$wheel")
probe() {
  target/debug/candidate --source-modules "$RUNNER_TEMP/reviewed/src/torchzimtohrli" \
    "$stage" "$1" "$PRODUCER" "$LOCK" "$sdist_sha" "$wheel_sha"
}
blocked() {
  local rc=0
  probe "$1" > "$RUNNER_TEMP/blocked.json" || rc=$?
  test "$rc" = 2
  jq -es --arg detail "$2" '
    . == [{schema:"candidate-identity-v1", identity:"BLOCKED",
           qualification:"UNMEASURED", detail:$detail}]' "$RUNNER_TEMP/blocked.json"
}

cp "$original/manifest.json" "$original/$source_file" "$original/$wheel" "$stage/"
probe "$manifest" > "$RUNNER_TEMP/match.json"
jq -es --arg manifest "$manifest" --arg commit "$PRODUCER" --arg lock "$LOCK" \
  --arg source "$sdist_sha" --arg wheel "$wheel_sha" '
  . == [{schema:"candidate-identity-v1", identity:"MATCH", qualification:"UNMEASURED",
         manifest_sha256:$manifest, commit:$commit, uv_lock_sha256:$lock,
         source_modules_checked:11, sdist_sha256:$source, wheel_sha256:$wheel}]' "$RUNNER_TEMP/match.json"
# Compare the actual notice bytes with the reviewed source, independently of the builder.
for file in LICENSE THIRD_PARTY_NOTICES.md; do
  expected="$RUNNER_TEMP/reviewed/$file"
  tar -xzOf "$stage/$source_file" "torchzimtohrli-0.9.0/$file" | cmp -s - "$expected"
  unzip -p "$stage/$wheel" "torchzimtohrli-0.9.0.dist-info/licenses/$file" | cmp -s - "$expected"
  jq -e --arg file "$file" --arg sha "$(digest "$expected")" \
    'all(.artifacts[]; .metadata.licenses_sha256[$file] == $sha)' "$stage/manifest.json"
done
# Both archives can agree with each other and still omit required evidence.
jq -S 'del(.artifacts[].module_sha256["_cuda_fused.py"])' \
  "$original/manifest.json" > "$stage/manifest.json"
blocked "$(digest "$stage/manifest.json")" "$source_file: invalid module digests"
cp "$original/manifest.json" "$stage/"
probe "$manifest" | cmp - "$RUNNER_TEMP/match.json"

# The two declarations can agree on the wrong CUDA module hash.
jq -S '.artifacts[].module_sha256["_cuda_fused.py"] = ("0" * 64)' \
  "$original/manifest.json" > "$stage/manifest.json"
blocked "$(digest "$stage/manifest.json")" "_cuda_fused.py: SHA-256 mismatch"
cp "$original/manifest.json" "$stage/"
probe "$manifest" | cmp - "$RUNNER_TEMP/match.json"

cp "$original/$source_file" "$stage/$wheel"
blocked "$manifest" "$wheel: SHA-256 mismatch"
cp "$original/$wheel" "$stage/$wheel"
probe "$manifest" | cmp - "$RUNNER_TEMP/match.json"

# Change only the ZIP comment, preserving every installed file.
python3 -IB - "$stage/$wheel" <<'PY'
import sys, zipfile
with zipfile.ZipFile(sys.argv[1], "a") as archive:
    archive.comment += b"identity-control"
PY
jq -S --arg sha "$(digest "$stage/$wheel")" '.artifacts[1].sha256 = $sha' \
  "$original/manifest.json" > "$stage/manifest.json"
blocked "$manifest" "manifest.json: SHA-256 mismatch"
blocked "$(digest "$stage/manifest.json")" "$wheel: manifest digest disagrees with archive pin"
cp "$original/manifest.json" "$original/$wheel" "$stage/"
probe "$manifest" | cmp - "$RUNNER_TEMP/match.json"
