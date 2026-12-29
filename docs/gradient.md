# Checking local waveform derivatives

We ask whether the estimate gradient predicts a small change in **raw
per-channel distance** while the same discrete decisions hold. We treat
conditioning and a short numerical update as separate questions. None of
these checks measures listener preference or training effectiveness.

We use the [gradient verification](https://github.com/turian/verifyzimtohrli/issues/8) protocol
`directional-f32-v4` in [the Rust probe](../src/gradient.rs). The thresholds
below govern the analytic controls and developmental probes. We now [check
the published 0.9.10 wheel](#checking-an-installed-wheel) on CPU in three
directions. We have no calibrated release thresholds or qualified devices yet.
Before confirmation we need the [native observations](https://github.com/turian/verifyzimtohrli/issues/7)
and [repeatability measurements](https://github.com/turian/verifyzimtohrli/issues/17).
We must freeze the policy hash, fixture identities, directions, required
signals, device settings and exclusions before inspecting holdout results.
Changes require a new version and fresh confirmation.

We return the executable's `PROTOCOL_ID` with each sweep and bounded
update. We check it against this document in the [offline tests](../tests/gradient.rs).
The [earlier Torch development probe](https://github.com/turian/torchzimtohrli/blob/c0352c77d8df137a0b6bd2b1a1403cd4f7ede963/tools/probe_gradients.py)
labels its own output `gain-development-v1`. It shares our four step sizes
but omits the one-sided check below. We keep those results separate.
The [current Torch probe](https://github.com/turian/torchzimtohrli/blob/4879030f330c9a2eacd139d826d772e7ffaebdf7/tools/probe_gradients.py)
reports `directional-f32-v4`, with the one-sided check and the exact-step
requirement below. A shared identifier alone cannot demonstrate waveform or
gradient agreement.

## What we compare

We run the public scorer at 48 kHz with binary32 samples in [−1, 1], without
autocast, TF32 or approximate kernels. We record the CPU model and dispatch
or the CUDA device, runtime and driver, Torch version, deterministic settings,
wheel hash, configuration and input hashes. We check CPU and each declared
CUDA configuration independently. Unlisted configurations remain unmeasured.

We seed the vector–Jacobian product with one output channel at a time.
We require a finite gradient of the original estimate, with exactly zero
entries outside that example and channel. We compare each item alone, in a
batch and after permutation, including a shared reference paired with
different estimates. We require unchanged reference and estimate bytes,
including for noncontiguous views. We keep all continuous operations on
the selected path in the graph, including the carried state, gathered
features and both pair-dependent scales.

For a selected channel of length T we freeze a unit-infinity-norm direction
*d*. We use the estimate divided by its peak, cut toward zero to multiples of
2⁻¹⁰ so that the steps are exact, for gain, a unit impulse at
⌊T/2⌋ for a transient, a pre-split impulse at sample 0 for a late-frame
readout across a carried chunk, and SplitMix64 signs (seed 0, high bit 1
means +1, in sample order). We probe asymmetric stereo one side at a time.
We give the auxiliary late-frame readout its own identifier and keep its
results separate from public distances. We select cases with amplitude
headroom and a nonzero expected response independently of the candidate.
We reject out-of-range perturbations without clipping.

For *h* = 2⁻⁸, 2⁻⁹, 2⁻¹⁰ and 2⁻¹¹ in full-scale sample units, we form
*x±* = binary32(*x* ± *h d*) and evaluate both sides afresh. We compare
the following scalars in binary64, using the actual rounded chord.

- The centered slope is *s* = (D(*x+*) − D(*x−*)) / (2*h*).
- The predicted slope is *p* = ∑ᵢ (*gᵢ* *x+ᵢ* − *gᵢ* *x−ᵢ*) / (2*h*).
  We accumulate it in exact dyadic fixed-point arithmetic over the exact binary32
  products so binary64 cancellation cannot hide a wrong gradient. We test
  |*s* − *p*| ≤ *b* against the exact accumulator and round *p* once to
  binary64 for reporting. If we cannot certify the arithmetic, we mark the
  sweep `Unresolved`.
- We use *b* = 2ε / *h* + 0.005 |*s*|, with ε = 2⁻²³. The first term
  allows for rounding of bounded scores. It does not quantify internal
  accumulation error. The relative allowance is provisional.

We retain every step. For agreement the two smallest steps must have
slopes within the sum of their budgets and each must satisfy |*s* − *p*|
≤ *b*. On required nonzero directions we also require |*s*| > 4*b* at
both steps. A failed convergence or resolution check is unresolved. We
cannot replace it with the best-looking step.

We also check the original score. A centered difference cancels
any error shared by the two perturbations and never uses D(*x*). We
record the forward slope minus the backward slope,
*q(h)* = (D(*x+*) − 2D(*x*) + D(*x−*)) / *h*. For the smallest step
*h* we require |2*q(h)* − *q(2h)*| ≤ 2(2*b(h)* + *b(2h)*). The weights
cancel the term proportional to *h* from smooth quadratic curvature.
We count the budget once per side at each weight. Excess disagreement
is unresolved even if every recorded branch matches.

The gap assumes that both steps are exactly *h d*. When *x* ± *h d* is
rounded, *q(h)* also picks up a term that is linear rather than curvature.
That term can leave an [exact linear function
unresolved](https://github.com/turian/verifyzimtohrli/issues/259), and it can
cancel a real kink, so that every gate passes. v4 therefore requires
*x±* = *x* ± *h d* in exact arithmetic on every coordinate at the two
smallest steps. Then the three points lie on one line at equal spacing, the
linear term is zero and a kink stays in the gap. Otherwise a sweep whose
branches hold is `InexactDisplacement`, which is neither agreement nor
evidence against the gradient. We withhold a mismatch too, because a
one-sided derivative at a hidden kink would read as one. The requirement reads only *x*,
*d*, *h* and the rounded points. We do not correct the gap with the candidate
gradient, because components that cancel in the slope can then [cancel a
real kink](https://github.com/turian/verifyzimtohrli/pull/254#issuecomment-7786515573).

To meet the requirement we choose *d* before the sweep, for example by
cutting its entries to multiples of a power of two. The cut direction is the
one checked, and its digest binds it. A sample much finer than the step
cannot be moved exactly in any direction with a nonzero entry there, so such
a coordinate needs a zero entry or a coarser fixture. The [tests](../tests/gradient.rs)
keep the linear and kink witnesses.

For example, along a displacement *t* we test ½ + *t* + 64*t*².
Adding ⅛|*t*| preserves the centered slope of one at every step while
the limiting one-sided slopes become ⅞ and 9⁄8. We also perturb only
the original score by 2⁻¹⁰. Both changes must prevent agreement. A
finite sweep cannot rule out finer changes between sampled points.

## Which branch we checked

For the original and **both** signs at every step, we compare the flattened
reference and estimate maximum indices, scale branch, ordered frame pairs
through the terminal pair, and flags for nonlinear choices such as floors,
clamps and zero guards in execution order. We include both unpadded
frame counts and the shared band count in the fingerprint. We check each
maximum against its own frame-major array and require a [valid path](../src/alignment.rs)
from the origin to the first edge. A consistently truncated path could
otherwise match on every perturbation. We still need the adapter to verify
coverage and dimensions against the original arrays.
We record the minimum gap between winner and runner-up or to a threshold,
divided by the larger of one and their absolute magnitudes. We retain
individual margins and operand locations in the source trace.

A producer writes a tie as +0.0. We reject a −0.0 margin as an invalid trace.
Any changed decision or zero margin marks the sweep unstable. The probe
retains both branch fingerprints at each step. For each *h* we compare
`minus` and `plus` separately with the original. We count differing entries
in `frames`, `bands`, `maxima`, `scale`, `path` and `nonlinear` in that order.
We count each path pair once and include each unmatched suffix entry.
We report `changed_entries` and the `first_change` field, zero-based index
(zero for a scalar) and both operands. A missing operand is null. A zero
margin alone gives zero changes and a null first change.

We report `distance_delta` = D(*x±*) − D(*x*) and its magnitude
`absolute_delta`. We calculate `projected_delta` = ∑ᵢ (*gᵢ* *x±ᵢ* − *gᵢ* *xᵢ*)
in exact dyadic fixed-point arithmetic from each rounded displacement and
round once to binary64. We subtract this prediction
from the observed change to obtain `residual`. We retain these diagnostics
even when the branch changes. Only stable sweeps can establish agreement.

We keep silence, ties, repeated or identical material, path
switches and undefined derivatives in separate diagnostic rows. A nonfinite
gradient, including one caused by invalid arithmetic on an inactive branch,
fails a required finite case. An unstable required case blocks confirmation
until a documented replacement is frozen. We retain both observations.

## Conditioning and a bounded update

For each case, branch and device we report L2 and infinity norms, counts
and fractions of exact zeros and nonfinite values over all T entries of
the owned channel. We withhold norms if any entry is nonfinite.
We compare gradients after the smallest positive perturbation, after
scaling the estimate by 1 − 2⁻⁸ and across devices on matching bytes.
We report L2 change, largest absolute change and its first index only for
matching stable branches. Otherwise we record the branch change.

On preselected stable, nonstationary inputs we replay the original unchanged
and take exactly one step, clipping *x* − (*g* / ‖*g*‖∞) / 512 to [−1, 1].
We record the starting and updated sample hashes, peak amplitude and actual
peak step, all three scores and fingerprints. We require a bit-identical
no-update score, unchanged branches, a nonzero step and a decrease greater
than 8ε. We must verify this floor exceeds observed noise before release.

We check finiteness **before** both binary32 maximum reductions in
[`descent`](../src/gradient.rs). `valid_input` requires every sample in
[−1, 1], and `owned_vjp` rejects any nonfinite gradient. A nonzero gradient
peak then bounds every normalized entry in [−1, 1]. The projected estimate
is finite and bounded, so each absolute step is at most two and finite.
`Update::decreased` checks the recorded estimate before recomputing its peak.
Our [negative control](../tests/gradient.rs) shows that a bare maximum
returns one for `[0, NaN, 1]` while both input guards reject it.

For offline replay we pass the protocol identifier, the original estimate,
its gradient and three `RecordedScore` rows to `replay_descent`. We require
`Original`, `NoUpdate` and `Updated` in that order. We hash each mono
estimate as contiguous little-endian binary32 samples with SHA-256.
The first two digests must match the starting bytes. We reconstruct the
third input from the gradient and compare its digest. We then call
`Update::decreased` on the returned observations. We recompute the final
peak and digest, check each final sample independently of the peak, and
check the protocol, step bound and three observation branches, margins
and finite distances. We retain the public fields for inspection and
mutation tests. The original samples are absent from this object, so
we can check only the range of the recorded starting peak, syntax of the
starting digest and inequality of the digests. We rely on construction
or replay with the original samples for their values and the step size.
A successful parse
alone establishes no decrease. Replay checks consistency of the recorded
observations. We still need an independently witnessed execution to
establish their origin and that the unchanged input ran twice.

## An independent control

We use [an analytic fixture](../tests/gradient.rs) with *x* = (¼, ⅛, ½),
carry *s* = *x₀* + 2*x₁* + *x₂* and scale *m* = max(*x*). For D = *m s*²
the value is ½ and the gradient is (1, 2, 2). Detaching the early carry
drops the first component to zero. Detaching the scale changes the last
component to one. We require both errors to fail and the restored vector
to agree. We also reject an absent gradient, cross-example leakage, an
altered replay and a reversed update. This fixture checks the comparison
logic. We apply the same two mistakes to [an installed wheel](#checking-an-installed-wheel).
Longer inputs still need the [public Torch probes](https://github.com/turian/torchzimtohrli/issues/8).

## Reproducing the binary32 predictions

We derive the [descent and directional controls](../tests/gradient.rs)
from the analytic fixture above. In units of 1/1024 the original is
(256, 128, 512). The gradient divided by its peak is (½, 1, 1), so the
prescribed step subtracts (1, 2, 2) in those units. All these fractions
are exactly representable. We can reproduce the hashes independently
with Perl and Digest::SHA on an IEEE binary32 host. We pack three
little-endian floats without a header, length or trailing newline.

```sh
perl -MDigest::SHA=sha256_hex -e '
sub digest { print sha256_hex(pack("f<*", @_)), "\n" }
digest(1/4, 1/8, 1/2);
digest(255/1024, 126/1024, 510/1024);
for my $k (0, -8, 8, -4, 4, -2, 2, -1, 1) {
    digest((512 + $k)/2048, 1/8, 1/2);
}
digest(1/8, -1/16, 0);
digest(1, 0, 0);
digest(1, 2, 2);
digest(0, 2, 2);
'
```

The first two lines predict the original and updated hashes. The next
nine cover the original again and both signs of each step along the
first sample. The last four cover the fixed reference, direction,
gradient and deliberately disconnected gradient. The reference serves
only as a pairing control in this analytic example.

We pass the frozen reference, estimate, direction and nonzero requirement
to `replay_probe` with a supplied gradient and `RecordedSweep`. We check
the protocol and signed offsets in order, starting with positive zero.
We verify the reference, direction and gradient digests and reconstruct
all nine estimate digests before accepting a verdict. We recompute the
projections and slopes from the supplied operands. An altered gradient
with an old digest fails binding. A disconnected gradient with its own
correct digest reaches the numerical check and fails there. These
controls test replay consistency. They establish no observation of a
particular wheel, recording or device.

## Replaying a recorded direction from files

We can run the [offline command](../src/bin/gradient.rs) for a single
mono direction whose response we require to be nonzero. We freeze the
first three files independently and supply the measured gradient and
observations separately. Each of the first four files contains the same
number of little-endian binary32 samples without a header.

```sh
cargo run --locked --offline --bin gradient -- \
  reference.f32le estimate.f32le direction.f32le gradient.f32le sweep.json
```

Exit 0 means `AGREEMENT`, 1 means `MISMATCH`, and 2 means `BRANCH_UNSTABLE`,
`UNRESOLVED`, `INEXACT_DISPLACEMENT` or `BLOCKED` for incomplete or invalid evidence.

We encode [`RecordedSweep`](../src/gradient.rs) as a JSON object with
`protocol`, `reference_sha256`, `direction_sha256`, `gradient_sha256` and
`rows`. Each of the nine rows contains `offset_bits`, `estimate_sha256`
and an `observation` with `distance_bits`, `margin` and `branch`. Both
`_bits` fields are unsigned integer IEEE 754 words. Positive zero is 0
and the distance ½ is 1056964608. The margin is a binary64 number.
The branch contains `frames`, `bands`, `maxima`, `scale`, `path` and
`nonlinear` as defined above. We encode the scale as `unscaled`,
`reference_larger` or `estimate_larger`, the path as ordered index
pairs and the nonlinear flags as bytes. We reject unknown fields at every
level. We add one to the sweep, the final row, its observation and its
branch in separate tests. We require a blocked parse with no echoed field
or value, then restore the original bytes and require the same report.

We report the input digests, the hash of the exact JSON bytes and the
four recomputed comparisons. Each step lists whether the margins are
positive and the branches match in minus, plus order. We assume a
preselected, nonstationary direction. Hashes bind supplied bytes without
verifying the execution identity. The [command test](../tests/gradient.rs)
reverses the two observed scores at every step while retaining all input
hashes. We expect the recomputed sign to disagree and the restored case
to agree again. This command reads supplied files. The check below runs the
wheel itself.

## Checking an installed wheel

We ask whether the gradient from the published torchzimtohrli 0.9.10 wheel
predicts what its own score does. [Our program](../src/bin/installed-gradient.rs)
generates the waveforms and all nine perturbations. [A pinned observer](https://github.com/turian/torchzimtohrli/blob/232435c20ac2c2aab345fc89f094a8f8d990cef6/tools/verification/observe_gradient.py)
returns the gradient, scores and alignment path from public calls. It
recomputes the other decisions in a replay whose score, path and scaled inputs
must match. We recompute the slopes, projections and tolerances here. [CI](../.github/workflows/pinned-claims.yml)
runs the check on Linux x86-64.

The reference has random signs (seed 0) whose level changes every 564
samples. The estimate is 1/16 of it plus random signs of 1/256 (seed 1).

| Case | Samples | Direction | Published wheel | Loudness scale detached | Filter state detached |
| --- | ---: | --- | --- | --- | --- |
| `gain` | 2,820 | The estimate divided by its peak, cut to multiples of 1/1024 | Agreement | Mismatch | Mismatch |
| `carried` | 2,820 | Random signs (seed 2) on the first 564 samples | Agreement | Agreement | Mismatch |
| `signs` | 5,640 | Random signs (seed 2) | Agreement | Agreement | Mismatch |
| `changed` | 1,137 | Random signs (seed 2) | Branch unstable | Branch unstable | Branch unstable |
| `silent` | 1,137 | Random signs (seed 2), silent estimate | Branch unstable | Branch unstable | Branch unstable |

These are additional development directions, separate from the frozen list
[above](#what-we-compare). In each agreeing case we also require a reversed
gradient and a zero gradient to fail. The first two altered wheels must reproduce
every score and decision, so only the gradient can change a verdict.

**We chose these cases after a search on the 0.9.5 wheel, so they are regression
checks and no independent confirmation.** We tried 45 combinations of
length, level and direction in a Python prototype, plus a few separate trials. Eight agreed, 29 had
slopes too small to resolve or had not converged, eight crossed a decision, and none
disagreed. The detached loudness scale failed in three of the eight agreeing
combinations. The detached filter state failed in seven. Agreement in one
direction says little about a path that direction barely uses.

The allowance is also coarse. A gradient that is wrong by a uniform few percent can
pass all three directions. We cover one signal family and first
derivatives on CPU. Pooled channel scores, CUDA and longer clips remain unmeasured
here.

### Does a batch keep its lanes apart?

A gradient can be right for one waveform and still cross examples or channels in a batch.
We score four different 2,820-sample pairs as one public `[2, 2, T]` call, take the gradient
of each of the four scores over the whole batch, and score each lane alone. We require every
entry outside a score's own lane to be exactly zero. Inside it, the gradient must match the
lane's gradient alone within 1/4096 of its largest entry, and the distance within 1/65536 of
the lane's own. The first lane is the `gain` pair, whose gradient alone must equal the checked one bit for bit.

The third faulty wheel adds a term to the scaled estimate that is zero for a lone lane but
passes gradient to the neighbouring lane in a batch. Every score and every mono verdict stays
the same, so only this comparison can fail it. It says nothing about CUDA, about pooling two
channels into one score, or about whether the other three lanes' gradients alone are right.

## Checking the hand-written filter gradient

From 0.9.6, torchzimtohrli on CPU no longer lets PyTorch record every filter
update. It computes the filter gradient with hand-written backward passes. A slip in one
would leave every score unchanged and quietly mislead training.

[Our check](../src/bin/front-end-gradient.rs) writes the filters twice in binary64,
from Google's definition and [its tables](../verification/filter_tables.rs), not from
the package. Forward, it moves the outputs when the waveform changes by $v$, which we call
$Jv$. Backward, it pulls output weights $w$ to the waveform, which we call $J^{T}w$. These
must satisfy $\langle Jv,w\rangle=\langle v,J^{T}w\rangle$ for every change and every
weight. We require our own pair to agree within $10^{-10}$, and
[a unit test](../src/bin/front-end-gradient.rs) compares our gradient with exact central
differences. We then compare the installed package's gradient with ours, entry by entry.

We use one lane and four lengths: 40, 564, 1,128 and 1,500 samples. They cover a partial frame,
exact frames and a third partial frame, and they carry filter state across frames. We weight every
drive sample and every band of every frame. We run the gradient once in ordinary
reverse mode, where we require the hand-written graph nodes, and once under a
non-reentrant checkpoint that stands alone. In 0.9.7 that checkpoint uses PyTorch's recorded
graph. From 0.9.9 it uses the hand-written passes on PyTorch 2.12 or later. The output names the one that ran.

We also differentiate the backward pass itself, with `create_graph=True` and `torch.func.jvp` in a
common factor of the weights. It is linear in that factor, so the derivative must equal the same
gradient. 0.9.6 and 0.9.7 [raise an error there](reference-bugs.md#torchzimtohrli-raises-when-forward-mode-runs-over-a-recorded-backward-pass)
without a checkpoint, and we require that known failure from them.

A last checkpoint makes its own leaf from the waveform and takes the same gradient there. Its
output is the sum of that gradient under a set of weights, so the derivative in the weights is again
the gradient we derived. We read it with `torch.func.jvp` over the backward pass. PyTorch then
wraps the leaf when it recomputes the region, but not in the forward pass, and it matches the tensors of the two
passes by position. A package that treats the wrapped leaf differently can therefore return a wrong
gradient without an error. [We found such a mistake during development](reference-bugs.md#a-checkpoint-whose-two-passes-treat-a-leaf-differently).
We require the right gradient from every release, and we plant that mistake in releases that use
the hand-written passes inside a checkpoint.

We also checkpoint a public score followed by the sines of one or two ramps, whose gradient is
their cosine. When the recomputation alone runs an extra score, its first saved tensors take the
place of the ramps. 0.9.6 and 0.9.7 then [return a wrong gradient silently](reference-bugs.md#torchzimtohrli-accepts-an-extra-score-in-a-checkpoints-recomputation),
and we require that known failure from them. Later releases must raise a `CheckpointError` on
PyTorch 2.12 or later, which this replay needs, because on older PyTorch they check nothing. We
remove their check from the installed wheel and require the wrong gradient to return. In every
release the gradient must be right when both passes run the same operations.

**The allowed error comes from the arithmetic.** For $n$ samples we allow
$\sqrt{128}\,\sqrt{10n+150}\;2^{-24}$ of the largest gradient entry, which is $8\times10^{-5}$ at
1,500 samples. The path from an output weight to an input sample passes over the samples
at most twice, with at most five roundings each, and under 150 more in the FIRs and sums.
The feedbacks all decay, so early errors do not grow. Independent roundings add up like the square root of their
number. The factor $\sqrt{128}$ covers bands whose values cancel while their errors do
not. This is a statistical estimate, not a worst-case bound, so we would first examine the arithmetic
after a result just above it. A uniform error of 0.05% fails.

In [pinned-claims.yml](../.github/workflows/pinned-claims.yml) we check the published 0.9.10
and 0.9.7 wheels and plant five mistakes in the backward passes of each. One drops
the state carried to the previous sample, one flips the sign of the part from the energies, one reads
the previous frame's weights, one reads the window weight of the neighboring sample, and one skips a decay. In 0.9.10 we
also plant the two checkpoint mistakes above. Each must fail, and the restored wheel must pass.

The published 0.9.5 has no hand-written pass, so we do not run this check on it. The published
0.9.6 has one, but we have not run this check on it on a CPU or with the planted mistakes.

This is an executable comparison on four inputs, not a proof. It leaves open longer
recordings, batches, other PyTorch versions, and whether rounding matters more on quiet or
nearly cancelling inputs. We did not write a Lean theorem about the transposed recurrence.
It would hold for exact numbers in a model that no code here runs, and would leave
the rounding and the package's code exactly as open as before.

**On a GPU (`MEASURED`).** We first ran the check on one Tesla T4 with
PyTorch 2.15.0+cu132, on a wheel built from torchzimtohrli
[8733a22](https://github.com/turian/torchzimtohrli/commit/8733a22f7bf983a7bea2b3cf821b56f952680ddb).
The largest error was 0.25 of what we allow, or 0.24 under a checkpoint. The sweep's separate
record on the same GPU model and wheel counted the launches of the CUDA gradient kernels. The published
0.9.6, 0.9.7 and 0.9.9 wheels later passed this command on all seven required GPUs with
PyTorch 2.16.0+cu132, with the same largest errors. The sweep compares gradients by the same
rule, and these wheels [passed that part on all seven](gpu-sweep.md#did-the-gradient-kernels-run).
The CUDA front end takes lanes in pairs, so the observer sends each case with its time reversal
and reports the first lane.

`$OBSERVER` is the observer pinned in the workflow and `$HELPER` is the pinned
`verify_wheel.py`. The helper accepts only a wheel that lies in `$VIRTUAL_ENV` and was installed
from there. It refuses any file that the wheel lacks, so we install without compiling bytecode.
The [GPU sweep](gpu-sweep.md#did-the-gradient-kernels-run) uses a similar observer and also
counts the kernel launches.

```sh
cp "$WHEEL" "$VIRTUAL_ENV/"
UV_COMPILE_BYTECODE=0 uv pip install --no-deps --no-index "$VIRTUAL_ENV/$(basename "$WHEEL")"
target/debug/front-end-gradient inputs > recipe.json
ZIMT_WHEEL_SHA256=... python -IB "$HELPER" "$OBSERVER" cuda:0 < recipe.json > gpu.json
target/debug/front-end-gradient check gpu.json
```

A pass prints one line and exits 0. A wrong gradient, or a run that did not use the
CUDA gradient kernels, exits nonzero:

```text
largest error as a share of what we allow: <plain> plain, <checkpointed> checkpointed (recorded graph); torch=<version> device=<GPU name>
```

## Can a nonfinite component escape a maximum?

We checked the three explicit `f64::max` folds. [Gradient conditioning](../src/gradient.rs)
counts nonfinite entries before computing either norm. The [ODAQ comparison](../src/bin/odaq.rs)
validates channel ranges and finite RMS values before taking differences.
The [constant-table test](../tests/constant_tables.rs) asserts finiteness first.
A planted NaN in [the conditioning control](../verification/waveform_boundaries.rs)
shows that a bare fold would still have returned a finite maximum.

We also checked the method form `max_abs.max(x.abs())` in the
[scaled derivative norm](../verification/autograd_edges.rs). The old
zero shortcut mapped `[0, NaN]` to zero. We now require finite components
before updating the maximum and test rejection of that vector. This is an
internal oracle precondition. We have no evidence of a nonfinite input in
the pinned derivative cases.

## Second-order and singular-edge oracles and live pinned replay

We run [the pinned CPU replay](../.github/workflows/pinned-claims.yml)
against the published `torchzimtohrli==0.9.4` wheel. We pin its SHA-256
separately from the [unpackaged observer](https://github.com/turian/torchzimtohrli/blob/cd87c3f6cce86aaaae960f4f4425b67f2b7d10f2/tools/autograd_edges.py)
and its installation checker. The [Rust verifier](../verification/autograd_edges.rs)
sends only the 28 recipe inputs, then checks the ordered observations
against independent formulas. We check exact binary64 words against
each reported value before numerical comparison. The
[offline controls](../tests/autograd_edges.rs) include mismatched and
jointly substituted digests. The live replay also substitutes an unrelated
observer and requires rejection.

- **Alignment.** We read the `torch.no_grad()` decorators on
  [`_rolling`, `_delta_pass` and `_cuda_walk`](https://github.com/turian/torchzimtohrli/blob/3220feb28aa70f104ad23620723c70c95be29ca6/src/torchzimtohrli/_alignment.py)
  and the [caller’s context](https://github.com/turian/torchzimtohrli/blob/3220feb28aa70f104ad23620723c70c95be29ca6/src/torchzimtohrli/_api.py#L112)
  in source. In the live `detached_route` case we query the interior local
  cost from `alignment_trace` for identical frames. We check that the
  cost has no gradient graph. `detached_grad_norm` measures the norm of
  its derivative with respect to the frame difference, adding a zero
  multiple of the squared norm so autograd can differentiate disconnected
  outputs. The `raw` and `eps_smoothed` rows are analytical references
  for `(‖d‖² + ε²)^p` at ε = 0 and ε > 0. We compare radial and
  tangential Hessian-vector products and separately check the
  `r^(2p−1)` and `r^(2p−2)` scaling laws offline down to `r = 10⁻¹²⁰`.
- **NSIM terms.** We reconstruct intensity and the structure ratio on
  prescribed operands using the installed masked square root. We check
  the reconstructed structure power on either side of the floor, the
  Clarke interval at the kink and finiteness of the second derivative
  selected there. The luminance product `4e-40` is normal in binary64.
  Separate direct root calls cover −1 and the least positive binary64
  subnormal. We check their values and first derivatives with zero
  absolute tolerance. The positive root’s second derivative exceeds
  binary64 range. These probes isolate operations and leave reachability
  through complete spectrograms unmeasured.
- **Final similarity clamp.** We replay the inline binary32
  `clamp(0, 1)` primitive at both endpoints and their adjacent words.
  We require reverse-mode, JVP and `jacfwd` slopes to be exactly one
  inside and zero outside. At the endpoints we expect one before Torch
  2.14 and zero from Torch 2.14 onward. The locked verifier replay uses
  Torch 2.14.1. We exercise the earlier convention here with a synthetic
  observation. The [companion CPU tests](https://github.com/turian/torchzimtohrli/pull/387)
  run the observer on Torch 2.13 and 2.15.
  These probes isolate the primitive. torchzimtohrli's own gradient at this
  bound must not follow it, which
  [a separate claim](reference-bugs.md#a-small-degradation-gets-an-all-zero-gradient)
  checks.
- **Trailing sum.** For the installed window operator `T` we check its
  banded Jacobian `J`, the VJP, the JVP and isolation of an early prefix
  from a later NaN. `linear_hvp` differentiates `T(x) · g_out` twice
  along the supplied direction. For `‖T(x)‖²` we compare `2 Jᵀ J v` with
  reverse-over-reverse, `hvp`, `vhp` and `jvp(grad)`.
- **Energy rescaling and MOS.** We check the installed `_factors` outputs
  after binary32 rounding and differentiate the first factor with respect
  to both binary64 peaks. At a tie, `rest_sum` is the fixed sum of
  nonwinning samples. `tie_grad_peak` differentiates its product with the
  first factor with respect to the first peak. We check Clarke interval
  membership, inactive zero peaks and tiny active peaks. For the public
  `zimtohrli_to_mos` function we require rejection of negative distances
  and compare first and second derivatives with relative tolerance
  `1e-11` and zero absolute tolerance at 0, 1.37, 10 and 100. This
  distinguishes tiny nonzero derivatives from true binary64 underflow.

### How do we check the two metric-state contracts?

We build a second wheel from [the metric fix](https://github.com/turian/torchzimtohrli/commit/4e4e7d5d34adea8c18e7682c47eb273ef3b3858d)
and run [a separate observer](https://github.com/turian/torchzimtohrli/blob/5ab9af9f84181925a324f1ce063a38c4cfae92db/tools/observe_metric_state_v2.py).
The development wheel and the [original published wheel’s source](https://github.com/turian/torchzimtohrli/commit/3bfe4d3f4282052256942e57eb884c85b37d80ca) both identify themselves as 0.9.3. We pin their distinct SHA-256
digests in [the workflow](../.github/workflows/pinned-claims.yml) and check
that the release digest fails on the candidate. We use candidate mode for
this v2 observation.

We replay the same recipe on the [0.9.4 wheel](https://pypi.org/project/torchzimtohrli/0.9.4/#files).
For this check the Rust verifier requires the 0.9.4 version, wheel and
metric module together with the separate v2 observer and installation
helper. We substitute the 0.9.3 observer and require rejection, then
reinstall 0.9.3 to replay the original contract.

No distance exceeds 1, so a metric cannot reach a sum above one per example. The first
contract loads `float16` sums that are possible: 65500 over 65500 pairs, which rounds up to
65504, and 2048 over 3000. Its first version loaded the same sums over 655 and 1000 pairs.
We still read those archived records, but only from releases up to 0.9.7. No possible sum
can overflow `float64`. For that merge we require an overflow error from releases up to
0.9.7. From any later release we require a refusal of the impossible sum. In both cases the
receiver must stay unchanged.

We test the cache after 62 self-merges and before attempting the 63rd.
We also start each empty-state operation with a fresh instance and record
the state before calling `compute()`, which can cache NaN. We compare
standalone and collected metrics on mono and stereo batches. With
`compute_groups=False`, the mono metric counts six and stereo counts
four. With grouping enabled, the published releases let TorchMetrics merge
the matching mono states, and the stereo count becomes six. We report that as
[a known failure](reference-bugs.md#torchzimtohrli-merges-differently-configured-metrics-in-one-collection)
and require separate, right results from any later release.
