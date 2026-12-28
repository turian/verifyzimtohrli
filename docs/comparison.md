# Where do two observations first differ?

We compare two [version 1 bundles](schema.md) entirely offline. We take the
expected bundle and its SHA-256 from a pinned verifier revision. Only the last
argument comes from the implementation under test. We keep the expected
digest separate because accepting a candidate's own digest would let it
replace both the observations and the numerical policy.

`compare` prints one JSON verdict and exits 0 on PASS, 1 on FAIL and 2 when
evidence is blocked or coverage is incomplete. [Reading a verdict](#reading-a-verdict)
gives the full contract.

For a packaged submission we first [check candidate identity](candidate.md)
against the separately reviewed archive and manifest digests.

## Replay a tie

On a build worker with the Rust dependencies staged, we can run this small
[analytical example](../fixtures/comparison/expected.json) from the repository
root.

```sh
cargo build --locked --offline --bin compare
d=fixtures/comparison
pin=$(cat "$d/expected.sha256")
target/debug/compare "$pin" "$d/expected.json" "$d/policy.json" "$d/expected.json"
target/debug/compare "$pin" "$d/expected.json" "$d/policy.json" "$d/changed-path.json"
```

We supplied a three-by-three grid of zeros. On a tie we first take the
diagonal. The [altered walk](../fixtures/comparison/changed-path.json) advances
only the row. Both walks start at the origin and stop on the first edge.
Both average to zero over visited costs. We predict a failure on the second
coordinate of step 1, where the expected column is 1 and the submitted
column is 0. We rerun the baseline after the change in the
[CLI test](../tests/compare.rs). These are constructed operands. Their
reachability through a native analyzer and any effect on modified NSIM
remain unmeasured.

## Which stage changed when the distance stayed zero?

In the [staged control](../fixtures/comparison/staged.json) we initialize
a running sum from sample 0 of $(1,-1,1,-1,0)$ on both sides. We emit one
frame per remaining sample. Our sums before the updates are $(1,0,1,0)$.
After the updates they are $(0,1,0,0)$. We pass strictly positive sums
through and replace the rest with zero. This analytical front end gives
us exact operands for the [one-band Rust model](alignment.md).

We expect a diagonal walk. The gap to the runner-up is the finite border
sentinel on the first move, 1 on the second and 0 on the last. The final
tie permits a distinguishing control. Advancing only the reference
changes the last pair from (3,3) to (3,2). Both final features are zero.
We check the NSIM means independently by accumulating each side's
visited features and dividing every prefix sum by four, including
the first partial window. Both sides give $(0,1/4,1/4,1/4)$ and we
expect zero mono distance.

We run `cargo test --locked --offline --test compare staged_cli` on a
staged worker. The [test](../tests/compare.rs) recomputes all observations,
changes one operation and restores it. We check a late frame timestamp,
a reset before sample 3, a non-strict branch, a raised floor, a stale
successor cost, an axial tie winner and a swap of the last two margins.
Under the [exact policy](../fixtures/comparison/staged-policy.json)
we require the predicted first mismatch and zero final distance each time.
This exercises the portable comparison.
Native and installed front-end mutations require separate evidence.

## What we check

We validate both complete files before numerical comparison. We require
the pinned target profile, revision, policy ID and policy digest, and match
the ordered case and field lists including required flags. Each array must
carry its own valid SHA-256, finite values and matching layout. Execution
fingerprints can differ across engines. We retain them in the input files.
The comparison alone cannot authenticate an execution.

For each case we check reference then estimate samples exactly, then the
ordered trace and finally the results. The trusted bundle author records
operations in execution order, including all required state transitions,
branch decisions, costs, path, local statistics, channel distances and
reductions for the scope of that comparison. We do not count padding as
observations. The first numerical difference carries both raw words,
decoded values and the allowed error. We report the storage offset on
each axis in `index` and add the origin to obtain `coordinate` in the
named `axes`. For example, the reset changes `sum.before` at index 2,
which denotes sample 3.

We print both the storage index and the named coordinates on standard
error. The stale reference-only cost changes from 0 to 1 at
`index [2, 1]`. The successor array starts at step 1, so we report
`coordinate [step=3, candidate=1]`. In a separate copy of the control
we give the feature array origin $(-4,7)$. Changing its value at
`index [2, 0]` gives `coordinate [frame=-2, band=7]`. We restore the
original words and require the baseline report again. For private
observations we keep both output streams private.

For a path we also report the reference `path_margin` if supplied as a
vector with one entry per step. We index a decision by its destination step, including
an origin placeholder at index zero. Missing margins are null.

For a changed path we include `path_difference` with the case, field, both
valid lengths, the first differing step and the two frame pairs. We include
each side's margin only when its zero-origin step vector matches that
side's valid path length. If one route stops after a common prefix, its
pair and margin are null at the next step. We never read padding as a
visit to frame (0, 0). An earlier turn still takes precedence over a
later stop within the same path.

Unequal valid lengths fail the layout check before numerical comparison.
In that case `path_difference` explains the rejected path, `first` is
null and `compared_words` is zero. Earlier numerical fields remain
unchecked. Equal layouts still use the ordered numerical walk.

We compare exact words by default, including the sign of zero. Integer
fields such as paths and branch choices always use this rule. For each
floating field explicitly named in the [example policy](../fixtures/comparison/policy.json),
we accept a submitted value $y$ when the allowance $a+r|x|$ is positive
and $|y-x| \leq a+r|x|$ for reference value $x$, absolute budget $a$ in
the field's units and dimensionless relative budget $r$. At zero only
the absolute term remains. A zero allowance requires the exact word,
including the sign of zero. We reject duplicate, unknown, negative or
nonfinite budgets. We hash the exact policy bytes including whitespace.
Changing a budget requires a fresh policy ID, reviewed reference pin and
new confirmation. The example uses powers of two to test representable
neighbors of the boundary. We have recorded [native synthetic repeatability](repeatability.md),
but it does not justify [release budgets](https://github.com/turian/verifyzimtohrli/issues/17).

## Search for a difference and shorten it

Fixed cases show agreement only where we thought to look. Before a release, and after a
change of the reference pin, we therefore search generated inputs on a rented L4:

```sh
make differential-fuzz TORCH=../torchzimtohrli OUT="$(mktemp -d)/search"
```

The [observer](https://github.com/turian/torchzimtohrli/blob/main/tools/pyohrli_fuzz/shrink.py)
scores each input with CPU PyTorch, the fused CUDA kernels and Google at `bca3c9cd`. When they
differ, Hypothesis looks for a shorter input that still differs. We [read](../src/bin/differential-fuzz.rs)
every saved comparison ourselves and fail if any score differs by more than `1e-6` or any
alignment path differs, except at a proven near tie. That threshold serves discovery and is not a release budget. On failure we
print the first differing input and its shortened form. We name no input after a crash or a
nonfinite score, because it may be security-relevant.

At a near tie, two alignment steps cost almost the same, and rounding in the spectrograms decides
which one wins. Neither path is wrong, but stopping there would hide a real difference behind it.
The observer therefore sets such an input aside and searches on. It writes what it measured to the
last line of the file. We judge those measurements with our own limits and accept another path
only if

- Google takes our path when it aligns our spectrograms, and its score is within `1e-6` of ours;
- no value of our spectrograms differs from Google's by more than `0.001`. The observer computes
  this difference, and the file holds no spectrograms, so we cannot check that number;
- Google repeats the result that we are explaining; and
- nothing else differs, including the scores of the other channels.

We print the number of near ties and fail on more than three distinct inputs of one kind. We count
inputs by the observer's hash of each channel. We fail if two near ties share these hashes but
differ in their samples or shapes, or if an input does not fit the kind it claims.
Supplied spectrograms get no such exception, because both programs start from the same values. We
do not count an excused input among the 100 below. A mistake that moves our spectrograms by less
than `0.001` can still pass as a near tie if the scores of all other inputs stay within `1e-6`.

We block unless the search reached at least 100 distinct inputs of each kind: clips shorter than
one frame, lengths at and beside a frame boundary, unequal lengths, several channels, views that
are not contiguous in memory, and spectrograms with exact and near ties.
The public scorer refuses unequal lengths. We check that refusal and compare its internal stages
with Google instead, so agreement there says nothing about a public call.

We plant four mistakes in copies of the scorer and search each copy: one band too many in a
mean, a tie taken the wrong way in the PyTorch walk, the same tie in the CUDA walk kernel, and a
view read without its strides. The search must find each one on the inputs that expose it and
shorten it. The strides mistake must appear only on views. The CUDA mistake must not appear on
unequal lengths, because the kernel walks only grids of equal length.

## Reading a verdict

We emit one JSON object on standard output and the diagnosis on standard
error. We report a comparison over the supplied inventory only. A release
also needs [independent qualification](https://github.com/turian/verifyzimtohrli/issues/9).

| Exit | Verdict | Meaning |
| --- | --- | --- |
| 0 | PASS | All declared comparisons agree. |
| 1 | FAIL | The submission is malformed, a submitted control failed or an operand differs. |
| 2 | BLOCKED | We lack a valid reference, policy, file or mandatory observation. |
| 2 | UNMEASURED, UNSUPPORTED, SKIPPED | We report the reason for incomplete coverage. |

After both inventories validate, we collect coverage for every case before
comparing values. The numerical walk stops at the first difference. We
still report missing observations and failed controls in later fields and
cases under `gaps`. The word count covers only the operands we compared.

We preserve every expected field even on exploratory runs. A partial
submission gives the reason for each unavailable field with null data.
Omitting the row changes the inventory and fails. With `--explore` before
the digest we compare available data and report missing mandatory fields
by their reason instead of aggregating them as BLOCKED. Predictions and
derived substitutes for required measurements cannot establish a pass.
A malformed reference or a `failed` reference observation blocks both modes
before we judge the submission. For a failed observation we retain the case,
field and reason in `gaps`. With a valid reference, the same defect on the
submission side yields FAIL. We keep the comparison independent of Torch,
Google libraries and the candidate.
