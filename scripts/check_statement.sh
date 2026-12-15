#!/usr/bin/env bash
# Run from the repository root on a staged Linux worker.
set -euo pipefail
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
repo=$PWD
source_file=VerifyZimtohrli.lean
"${COMPARATOR_BWRAP:?}" --unshare-user --ro-bind / / /usr/bin/true

# Use only the committed Lean inputs. Build from scratch, without a
# solution cache or generated challenge from the candidate.
cp lean-toolchain lakefile.toml lake-manifest.json comparator.json Challenge.lean "$work/"
cp PaperChannels.lean "$source_file" "$work/"
cd "$work"
python3 -IB "$repo/scripts/check_axioms.py" --check-config comparator.json

replay() {
    lake check
    lake comparator --paranoid 2>&1 | tee paranoid.log
    python3 -IB "$repo/scripts/check_kernels.py" paranoid.log
}

reject() {
    local status=0
    lake "$1" > rejection.log 2>&1 || status=$?
    cat rejection.log
    test "$status" = 1
    grep -Fq "$2" rejection.log
}

replay

# Restrict the two axial costs to equality. A build error, rejected axiom,
# or unavailable sandbox earns no credit for this valid weaker theorem.
sed 's/^theorem diagonal_priority (d r e : Nat)/theorem diagonal_priority (d r e : Nat) (_same : r = e)/' \
    "$repo/$source_file" > "$source_file"
lake check
reject comparator "theorem statement do not match: 'VerifyZimtohrli.diagonal_priority'"

# Isolate the same theorem and its definitions. Ignoring a better estimate
# changes the winner on (3,2,1) but leaves the diagonal theorem provable.
sed -e '/^theorem axial_priority /,$d' \
    -e 's/if estimate < reference then .estimate else .reference/.reference/' \
    "$repo/$source_file" > "$source_file"
cat >> "$source_file" <<'LEAN'
example : choose 3 2 1 = .reference := by decide
end VerifyZimtohrli
LEAN
lake check
reject comparator "Const does not match between challenge and target 'VerifyZimtohrli.choose'"

# Keep the statement and definitions intact but replace the proof with a
# fourth assumption. Require a kernel-accepted export and an axiom rejection.
sed -e '/^theorem diagonal_priority /i\
axiom fourth : False
' \
    -e 's/^  simp \[choose, Nat.not_lt.mpr hr, Nat.not_lt.mpr he\]$/  exact False.elim fourth/' \
    "$repo/$source_file" > "$source_file"
reject check "Axiom 'VerifyZimtohrli.fourth' is not permitted"
grep -Fxq "Lean default kernel accepts the solution" rejection.log
reject comparator "VerifyZimtohrli.fourth"

cp "$repo/$source_file" "$source_file"
replay
echo "Rejected a weaker theorem, changed selector and fourth axiom, then rechecked the original."
