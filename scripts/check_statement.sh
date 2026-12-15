#!/usr/bin/env bash
# Run from the repository root on a staged Linux worker.
set -euo pipefail
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
source_file=VerifyZimtohrli.lean

# Use only the committed Lean inputs. Build from scratch, without a
# solution cache or generated challenge from the candidate.
cp lean-toolchain lakefile.toml lake-manifest.json comparator.json Challenge.lean "$work/"
cp PaperChannels.lean "$work/"
cp "$source_file" "$work/$source_file"
(
    cd "$work"
    lake check
    lake comparator --paranoid
)

# Weaken the claim and restrict the two axial costs to equality.
# A build error, rejected axiom, or unavailable sandbox earns no credit.
sed 's/^theorem diagonal_priority (d r e : Nat)/theorem diagonal_priority (d r e : Nat) (_same : r = e)/' \
    "$source_file" > "$work/$source_file"
(
    cd "$work"
    lake check
    status=0
    lake comparator > rejection.log 2>&1 || status=$?
    cat rejection.log
    test "$status" = 1
    grep -Fq "theorem statement do not match: 'VerifyZimtohrli.diagonal_priority'" rejection.log
)
cp "$source_file" "$work/$source_file"
(cd "$work" && lake comparator --paranoid)
echo "Rejected the weaker VerifyZimtohrli.diagonal_priority and rechecked the original."
