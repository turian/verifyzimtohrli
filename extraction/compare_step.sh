#!/usr/bin/env bash
# Extend only the disposable release workspace, after the Rust mutation check.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=${1:?expected extraction directory}
cd "${AENEAS_BACKEND:?}"
test "$PWD" = "${RUNNER_TEMP:?}/aeneas-release/backends/lean"
"${COMPARATOR_BWRAP:?}" --unshare-user --ro-bind / / /usr/bin/true
cp "$here/../VerifyZimtohrli.lean" "$here/StepRules.lean" "$here/StepChallenge.lean" "$here/comparator.json" .
cp "$work/restored/WalkStep.lean" .
# Freeze the actual generated function used in both statements, independently
# of this run's generator. Its source and translation must survive restoration.
echo '575b7ae27817c850e6d06e90f83eac94fa1fc1d5da599b7955e9829465946d30  WalkStep.lean' | sha256sum -c -
sha256sum StepRules.lean StepChallenge.lean VerifyZimtohrli.lean comparator.json lake-manifest.json

# Retain the pinned dependencies and their built artifacts. Check just the
# refinement as a default target. The challenge is built only by Comparator.
if [[ -f lakefile.lean ]]; then
    sed -i 's/@\[default_target\]//g' lakefile.lean
    cat >> lakefile.lean <<'LEAN'

lean_lib VerifyZimtohrli
lean_lib WalkStep
lean_lib StepRules
lean_lib StepChallenge
@[default_target] lean_lib StepRefinement
LEAN
else
    sed -i '/^defaultTargets[[:space:]]*=/d' lakefile.toml
    sed -i '1i defaultTargets = ["StepRefinement"]' lakefile.toml
    for name in VerifyZimtohrli WalkStep StepRules StepChallenge StepRefinement; do
        printf '\n[[lean_lib]]\nname = "%s"\n' "$name" >> lakefile.toml
    done
fi

replay() {
    cp "$here/StepRefinement.lean" .
    sha256sum StepRefinement.lean
    lake check
    lake comparator --paranoid 2>&1 | tee "$work/$1.log"
    python3 -IB "$here/../scripts/check_kernels.py" "$work/$1.log"
}

time replay baseline
# Restrict the interior result to square grids. The same proof still works.
sed 's/^theorem step_interior (c : Grid) (i j a b : U32)$/& (_square : a.val = b.val)/' \
    "$here/StepRefinement.lean" > StepRefinement.lean
grep -Fq '(_square : a.val = b.val)' StepRefinement.lean
lake check
status=0
lake comparator > "$work/weaker.log" 2>&1 || status=$?
cat "$work/weaker.log"
test "$status" = 1
grep -Fq "theorem statement do not match: 'VerifyZimtohrli.Extracted.step_interior'" "$work/weaker.log"
time replay restored
sha256sum --check "$RUNNER_TEMP/backend.sha256"
