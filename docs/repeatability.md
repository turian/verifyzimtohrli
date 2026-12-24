# Do native distances repeat in fresh processes?

We compare two synthetic replays of the same staged binaries on one worker.
We run each profile in its own Python process on each replay.

## Offline controls

We run the [receipt tests](../adapters/reference/repeat_tests.rs) offline
with `cargo test --locked --offline --bin native_repeat`. We include a
signed-zero score change. The two native scorers run in separate processes.

## Hosted procedure

The [hosted build](../adapters/reference/build.rs) separately checks
[filter transitions and complete frame bytes](filter.md) and
[alignment decisions](alignment.md) against the native implementation.

After the
[first fixture run](../adapters/reference/README.md#reproduce-on-a-linux-x86-64-build-worker),
we preserve the receipt and start a second container.

```sh
stage="$RUNNER_TEMP/zimt"
cargo test --locked --offline --bin native_repeat
mv "$stage/fixtures.json" "$stage/first.json"
python3 -I adapters/reference/stage.py "$stage" --replay --fixtures "$RUNNER_TEMP/inputs"
target/debug/native_repeat "$stage" "$RUNNER_TEMP/inputs"
```

We use the trusted build and smoke records for the execution environment.
We check pins, staged files, loaded paths, controls and both receipt headers.
We reconstruct each channel hash from the [pinned inputs](synthetic.md).
Before splitting channels we require the exact recipe, rate, normalized
units, axis order, shape, valid lengths, origins and binary32 word encoding.
A transposed singleton waveform has identical samples and still fails.
We require all 154 ordered channels in each profile. Google must score all
154. The challenge wheel must score 88 and explicitly exclude the remaining
66 because we cannot guarantee an eight-frame NSIM window. We compare each
profile only with its own previous run.

We require bitwise equality of finite binary32 outputs, including zero signs.
In the private `repeat.json` we record the inventory hash, the two receipt
hashes, the first differing words, changed counts and maximum absolute and
ULP differences. For each positive maximum we record the first channel
that attained it. We omit `max_abs_at` or `max_ulp_at` when the corresponding
maximum is zero, including a change only in the sign of zero.
The `pins_sha256` field is the SHA-256
of the exact [build configuration bytes](../adapters/reference/pins.json),
including whitespace and the final newline. We check the parsed settings
against the sealed build and use this digest to determine whether the
historical baseline applies.

We count signed zeros as zero ULPs apart and flag a sign change separately
through the bit comparison. Invalid evidence or any changed
word makes the command fail. We log counts, digests and the first affected channel.
The native repeat check keeps the individual words in private receipts.
In the separate [Torch recount](controls.md) we log the first differing
pair of words for each comparison of **public synthetic controls**.
We keep listening-study operands and per-trial scores private.

## Which binary32 gap is largest?

The [native receipt](../adapters/reference/repeat.rs) and [CPU recount](../src/bin/controls.rs)
use binary64 subtraction to summarize absolute differences. Subtracting
two binary32 values can still round in binary64. To inspect a possible tie
we use the [operand diagnostic](../src/bin/repeatability.rs). We supply
aligned pairs from the same stage in the same units, one pair of eight-digit
lowercase hexadecimal words per line, separated by a single space.

For example, we can replay the [public Google and Torch score words](https://github.com/turian/verifyzimtohrli/issues/17#issuecomment-7729565718)
for `final-31` and `first-31`, in that order.

```sh
printf '%s\n' '3c6e37c0 3c6e3800' '3b9dca00 3b9dc980' |
  cargo run --locked --offline --bin repeatability
```

Both gaps are $2^{-24}$. The first spans 64 ULPs and the second spans
128. We therefore expect `max_abs_at` to be 0 and `max_ulp_at` to be 1.
Separately, the [two rounded resonator predictions](resonator-stability.md#a-rounding-witness-and-a-remaining-obligation)
`bc735cb3 bc735cb4` differ by one ULP, or $2^{-30}$ in state units.

We return `max_abs` as two binary64 numbers whose **exact sum** is the
gap. We use FastTwoSum on signed operands $x,y$ chosen so that
$x\ge |y|$ and $x+y$ is the absolute difference. With round-to-nearest
we compute $h=\mathrm{round}(x+y)$ and retain the residual $y-(h-x)$.
Binary64 has sufficient exponent range for the largest sum and the
smallest nonzero residual. We compare the high parts first, then the
residuals, keeping the first maximum. For example, 1 and $1+2^{-149}$
both round to 1. The second gap has a positive residual.

We report both `rounded_max_abs_at`, the first maximum using the
binary64 subtraction in the native and CPU repeat reports, and
`max_abs_at`, the first maximum using the exact gaps. For the public
pair above they agree. For `3f800000 00000001` followed by
`00000000 3f800000`, both rounded gaps are 1. The exact first gap is
$1-2^{-149}$, so only the second row attains the exact maximum.
This can change our choice of witness. Both comparisons still detect
unequal input words. We leave the repeatability gates unchanged.

The `binary32-gaps/1` summary uses zero-based input rows. We retain the
first unequal pair in input order in `first_words`, even if a later
difference dominates both maxima. A sign change between zeros counts in
`changed` and can set `first_difference` and `first_words`. Its absolute
and ULP gaps are zero. We write a zero rounding residual as positive
zero, regardless of the input signs. Missing differences and locations
of zero maxima are `null`. We keep the output private for private inputs.

Exit 0 means the measurement completed. Empty, malformed or nonfinite
input exits 2 without a partial summary. We run the
[command controls](../tests/repeatability.rs) and the
[arithmetic check](../src/bin/repeatability.rs) with
`cargo test --locked --offline --bin repeatability --test repeatability`.
We check 144 pairs of signed boundary values, three published examples
and 4,096 deterministic finite pairs. We express both operands and both
reported terms over the common denominator $2^{149}$ and check the
difference of their numerators by integer carries. We retain input
provenance and alignment separately. The diagnostic sets no tolerance.

## Can a change repeat exactly?

Two runs can repeat the same incorrect output. To detect a change across
jobs, we first pin the [inventory bytes](../fixtures/synthetic/v1.json)
to the [v1 SHA-256](synthetic.md) and check both coverage counts per profile.
Only after both profiles repeat exactly do we print one
`synthetic-scores-v1` digest per profile. We compare both with the
[recorded native digests](https://github.com/turian/verifyzimtohrli/issues/18)
at [the baseline revision](https://github.com/turian/verifyzimtohrli/commit/217f45e2ec3a92c26873258f1630d1dab09da94d).
We never derive a baseline from the candidate.

We hash the compact ASCII JSON array
`["synthetic-scores-v1",inventory_sha256,profile,observations]` with SHA-256,
without whitespace or a final newline. We list observations in inventory
order, then ascending zero-based channel order. Each scored observation is
`[id,channel,"scored",word]`, where the word is the eight lowercase hex
digits of the binary32 bits, most significant first. Each excluded observation
is `[id,channel,"unsupported","cannot ensure eight frames"]`.
We keep machine metadata in the full receipt so the score digest remains
comparable across hosts. The [control](../adapters/reference/repeat_tests.rs)
changes the same score by one ULP in both runs. The two runs still agree
and the cross-run comparison identifies the changed profile. Restoring
both words restores the match. A digest alone cannot locate a difference
or reconstruct individual reference outputs.

## Scope of the baseline

We compare the recorded digests on Linux x86-64 Actions workers with the
[same build inputs](../adapters/reference/pins.json) and verified runtime
metadata. We require `pins_sha256` to match the [baseline pin](../adapters/reference/repeat.rs)
`7f12c0fd3b9bf14eaaae0ff978efc3b729d3a170fb9456ca1970e4314c42cc9e`.
The earlier jobs recorded the worker class but omitted the CPU model.
We retain the current CPU model privately. Identical hashes establish
equality for these observations only.

The private receipt records `repeatability`, `baseline_applicability` and
`cross_run.status`. `repeatability` is `PASS` when the two fresh processes
agree and `FAIL` when they differ. `baseline_applicability` is `APPLICABLE`
on the hosted configuration above, `NOT_APPLICABLE` for the opt-in below and
`UNSUPPORTED` otherwise. A `MATCH` exits 0.
A `MISMATCH` names the affected profiles and blocks the comparison with
exit 2. We investigate the build and CPU before interpreting a change.
A configuration outside this scope is `UNSUPPORTED` and also exits 2,
even when its own fresh-process comparison succeeded. A difference within
the current run still fails with exit 1 and leaves the historical comparison
`SKIPPED`. These decisions set no tolerance for other CPUs or the candidate.

On a devbox or other Linux x86-64 host outside GitHub Actions we can pass
`--allow-non-hosted-baseline` before the two arguments. It requires the same
build pins. The hosted digests then do not apply: `cross_run.status` is
`NOT_APPLICABLE`, and two identical fresh processes give `result: PASS` and
exit 0. This establishes repeatability on that host only, with no comparison
with the recorded baseline.

The [workflow](../.github/workflows/reference.yml) establishes separate runs.
Two copied receipts alone cannot establish process independence. This check
contributes zero real-audio pairs. It leaves compiler, dispatch and thread
variation, intermediate operands and candidate tolerances open under
[numerical budgets](https://github.com/turian/verifyzimtohrli/issues/17).

## How much can the reference move on ODAQ?

For permitted noncommercial research we run the Native references
workflow with only `google_variation` selected. We keep the [ODAQ
inputs](odaq.md), pinned source archives, GCC image, wrapper, worker and
floating-point contraction setting fixed. We repeat all 210 trials in
fresh processes and require identical SSE2 score files. Then we build
a separate extension with `-mssse3`. We check the linked scoring object,
its preprocessed Highway calls and the imported extension. We keep
the sealed SSE2 stage read-only during this alternate build.

We compare the two private score files in Rust with
`odaq variation MANIFEST SHA256 SSE2_SCORES SSSE3_SCORES`.
We join on trial and filename before counting different binary64
channel words, including zero signs. We report maximum absolute
differences, the smallest positive gaps and adjacent equalities in
each sorted series. A tie of size *k* contributes *k* − 1 equalities.
We count the trials whose stereo RMS midrank changed. Only stereo
RMS enters the benchmark ranking. We keep the raw observations
and identifiers off the public log.

A zero difference on these two builds leaves other targets, compilers
and devices unmeasured. Even a small nonzero gap cannot protect an
exact tie against independent perturbations. We use the result as
[input to the numerical study](budgets.md), with no release tolerance
or claim about unseen sources.
