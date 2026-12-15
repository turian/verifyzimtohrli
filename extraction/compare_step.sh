#!/usr/bin/env bash
# Extend only the disposable release workspace, after the Rust mutation check.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=${1:?expected extraction directory}
cd "${AENEAS_BACKEND:?}"
test "$PWD" = "${RUNNER_TEMP:?}/aeneas-release/backends/lean"
"${COMPARATOR_BWRAP:?}" --unshare-user --ro-bind / / /usr/bin/true
cp "$here/../VerifyZimtohrli.lean" "$here/StepRules.lean" "$here/StepChallenge.lean" "$here/comparator.json" .
python3 -IB "$here/../scripts/check_axioms.py" --check-config comparator.json
cp "$work/restored/WalkStep.lean" .
# Freeze the actual generated function used in both statements, independently
# of this run's generator. Its source and translation must survive restoration.
echo '575b7ae27817c850e6d06e90f83eac94fa1fc1d5da599b7955e9829465946d30  WalkStep.lean' | sha256sum -c -
sha256sum StepRules.lean StepChallenge.lean VerifyZimtohrli.lean comparator.json lake-manifest.json

# Register the modules for sandboxed builds. Comparator exports the two
# theorem roots and their dependencies, including the regenerated step.
if [[ -f lakefile.lean ]]; then
    sed -i 's/@\[default_target\]//g' lakefile.lean
    cat >> lakefile.lean <<'LEAN'

lean_lib VerifyZimtohrli
lean_lib WalkStep
lean_lib StepRules
lean_lib StepChallenge
lean_lib StepSquare
@[default_target] lean_lib StepRefinement
LEAN
else
    sed -i '/^defaultTargets[[:space:]]*=/d' lakefile.toml
    sed -i '1i defaultTargets = ["StepRefinement"]' lakefile.toml
    for name in VerifyZimtohrli WalkStep StepRules StepChallenge StepSquare StepRefinement; do
        printf '\n[[lean_lib]]\nname = "%s"\n' "$name" >> lakefile.toml
    done
fi

replay() {
    cp "$here/StepRefinement.lean" .
    sha256sum StepRefinement.lean
    lake comparator --paranoid 2>&1 | tee "$work/$1.log"
    python3 -IB "$here/../scripts/check_kernels.py" "$work/$1.log"
}

time replay baseline
# Restrict the interior result to square grids. The same proof still works.
restrict_to_squares() {
    sed 's/^theorem step_interior (c : Grid) (i j a b : U32)$/& (_square : a.val = b.val)/' "$1" > "$2"
    grep -Fq '(_square : a.val = b.val)' "$2"
}
restrict_to_squares "$here/StepRefinement.lean" StepRefinement.lean
restrict_to_squares "$here/StepChallenge.lean" StepSquare.lean
# A statement mismatch precedes kernel replay. First check the weakened
# proof against its own independent statement and the same axiom policy.
jq '.challenge_module = "StepSquare"' comparator.json > square.json
python3 -IB "$here/../scripts/check_axioms.py" --check-config square.json
lake comparator --config=square.json 2>&1 | tee "$work/square.log"
grep -Fxq 'Lean default kernel accepts the solution' "$work/square.log"
grep -Fxq 'Your solution is okay!' "$work/square.log"
cmp comparator.json "$here/comparator.json"
status=0
lake comparator > "$work/weaker.log" 2>&1 || status=$?
cat "$work/weaker.log"
test "$status" = 1
grep -Fq "theorem statement do not match: 'VerifyZimtohrli.Extracted.step_interior'" "$work/weaker.log"

# Keep both statements intact. Omit #print so the proof's axiom report
# cannot masquerade as Comparator's rejection of the extra dependency.
sed -e '/^namespace VerifyZimtohrli\.Extracted$/a\
axiom fourth : False
' \
    -e 's/^  exact ⟨rfl, \.stop hi hj edge⟩$/  exact False.elim fourth/' \
    -e '/^#print axioms /d' "$here/StepRefinement.lean" > StepRefinement.lean
grep -Fxq '  exact False.elim fourth' StepRefinement.lean
status=0
lake comparator > "$work/axiom.log" 2>&1 || status=$?
cat "$work/axiom.log"
test "$status" = 1
grep -F 'VerifyZimtohrli.Extracted.fourth' "$work/axiom.log" | grep -i 'axiom'

time replay restored
sha256sum --check "$RUNNER_TEMP/backend.sha256"
