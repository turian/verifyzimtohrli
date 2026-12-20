# Checking local waveform derivatives

We ask whether the estimate gradient predicts a small change in **raw
per-channel distance** while the same discrete decisions hold. We treat
conditioning and a short numerical update as separate questions. None of
these checks measures listener preference or training effectiveness.

We use the [gradient verification](https://github.com/turian/verifyzimtohrli/issues/8) protocol
`directional-f32-v3` in [the Rust probe](../src/gradient.rs). The thresholds
below govern the analytic controls and developmental probes. We have no
calibrated release thresholds, wheel results or qualified devices yet.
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
The [current Torch probe](https://github.com/turian/torchzimtohrli/blob/1a8fea14f19a85c6bef137db1ee5ea6ba0b10334/tools/probe_gradients.py)
now reports `directional-f32-v3` and performs the one-sided check. A shared
identifier alone cannot demonstrate waveform or gradient agreement.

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
*d*. We use the estimate divided by its peak for gain, a unit impulse at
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

In v3 we also check the original score. A centered difference cancels
any error shared by the two perturbations and never uses D(*x*). We
record the forward slope minus the backward slope,
*q(h)* = (D(*x+*) − 2D(*x*) + D(*x−*)) / *h*. For the smallest step
*h* we require |2*q(h)* − *q(2h)*| ≤ 2(2*b(h)* + *b(2h)*). The weights
cancel the term proportional to *h* from smooth quadratic curvature.
We count the budget once per side at each weight. Excess disagreement
is unresolved even if every recorded branch matches.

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
logic. We still need the [public Torch probes](https://github.com/turian/torchzimtohrli/issues/8)
and independent replay against the exact wheel.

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
`UNRESOLVED` or `BLOCKED` for incomplete or invalid evidence.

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
to agree again. The Torch summary alone omits the samplewise gradient
and perturbation hashes, so full directional-sweep replay against an
installed run still requires an adapter in `torchzimtohrli` that exports
those operands alongside the documented flag order and margin calculation.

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

Alongside first-order directional sweeps on interior waveforms, we check
five singular and second-order autograd sites with independent Rust
closed-form float64 oracles and planted-mistake negative controls in
[the autograd-edges claim verifier](../verification/autograd_edges.rs)
and [its fast offline test suite](../tests/autograd_edges.rs):

- **Alignment local cost `‖a_i − b_j‖₂^(2p)`** (`2p ≈ 0.645 < 1`):
  exact first-order `r^(2p−1)` and second-order `r^(2p−2)` radial and
  tangential blow-up laws with exponent splitting down to `r = 10⁻¹²⁰`,
  the smoothed `eps`-guarded Hessian at identical frames, and
  `torchzimtohrli`'s detached-route defense (`align` under
  `@torch.no_grad()`), which keeps identical frames at zero gradient and
  zero Hessian-vector product.
- **NSIM masked square roots `_sqrt(mean_a * mean_b)` and
  `_sqrt(var_a) * _sqrt(var_b)`**: exact first- and second-order
  derivatives on normal, subnormal, negative, and zero luminance or
  variance inputs, verifying that nonpositive arguments map to zero value,
  first derivative, and second derivative without `0 · ∞ = NaN`.
- **NSIM structure floor kink `clamp_min(C_8).pow(P_1)`**: exact left
  and right derivative jump at `STRUCTURE_FLOOR`, Clarke subdifferential
  containment at the kink, and smooth second-order derivatives on both
  sides away from the floor.
- **`_TrailingSum` custom `autograd.Function`**: exact banded Jacobian,
  leading-window VJP, trailing-window JVP, causal isolation under
  nonfinite or large upstream gradients, zero-Hessian linearity, and
  exact quadratic Hessian-vector products `2 Jᵀ J v` across reverse-over-reverse,
  `hvp`, `vhp`, and `jvp(grad)`.
- **Pair energy rescaling and approximate MOS mapping**: exponent-split
  first- and second-order derivatives and Euler homogeneity identities for
  `(other / own)^p` at tiny and subnormal peaks, inactive zero-peak
  guarding, peak-tie Clarke subdifferential bounds, and overflow-safe
  `zimtohrli_to_mos` derivatives at `d = 0`, interior distances, and
  `d > 1.37` (past the binary32 `exp(c d)` overflow threshold), plus
  rejection of negative distances.

We also run [the path-filtered pinned replay workflow](../.github/workflows/pinned-claims.yml)
on hosted Ubuntu CPU runners against the published PyPI
`torchzimtohrli==0.9.3` wheel (pinned by exact SHA-256) and separately
pinned unpackaged observers from `torchzimtohrli`. The workflow verifies
both claim binaries' planted negative controls, replays the
[metric-state verifier](../verification/metric_state.rs) live through
`tools/verification/verify_wheel.py` and `tools/observe_metric_state.py`,
and checks that a tampered installation helper or mutated wheel digest is
rejected. Live replay of `autograd-edges-claims` against an installed
wheel waits for a companion unpackaged observer in `torchzimtohrli`.
It will use the same `inputs | observer | check` contract and will cover
`zimtohrli_to_mos` once that is released on PyPI.

### How do we check the two metric-state contracts?

We build a second wheel from [the metric fix](https://github.com/turian/torchzimtohrli/commit/4e4e7d5d34adea8c18e7682c47eb273ef3b3858d)
and run [a separate observer](https://github.com/turian/torchzimtohrli/blob/5ab9af9f84181925a324f1ce063a38c4cfae92db/tools/observe_metric_state_v2.py).
Both wheels identify themselves as 0.9.3. We pin their distinct SHA-256
digests in [the workflow](../.github/workflows/pinned-claims.yml) and check
that the release digest fails on the candidate. We use candidate mode for
this v2 observation.

We replay the same recipe on the [0.9.4 wheel](https://pypi.org/project/torchzimtohrli/0.9.4/#files).
For this check the Rust verifier requires the 0.9.4 version, wheel and
metric module together with the separate v2 observer and installation
helper. We substitute the 0.9.3 observer and require rejection, then
reinstall 0.9.3 to replay the original contract.

We test the cache after 62 self-merges and before attempting the 63rd.
We also start each empty-state operation with a fresh instance and record
the state before calling `compute()`, which can cache NaN. We compare
standalone and collected metrics on mono and stereo batches. With
`compute_groups=False`, the mono metric counts six and stereo counts
four. With grouping enabled, TorchMetrics groups the matching mono states
and the stereo count becomes six. This is a discrimination control for
the pinned versions. We make no claim that automatic grouping is safe.
