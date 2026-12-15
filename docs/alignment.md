# When a traceback changes the comparison

We ask which frame pairs reach the similarity calculation. We use the
[Google DTW loop](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L567-L618)
as the behavioral specification for this probe. The [Rust model](../src/alignment.rs)
predicts its decisions on small supplied inputs. The [C++ probe](../fixtures/alignment/native.cc)
calls the pinned implementation separately.

## A three-frame witness

We supply one band per frame. In [the fixture](../fixtures/alignment/supplied.json),
A has values 0, 0, 8 and B has values 0, 0, 0. B's maximum is zero so
[the scaling branch](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L636-L669)
leaves both arrays unchanged. We have no evidence that an analyzer can emit
these particular arrays.

We index from zero, with A along rows and B along columns. We subtract
binary32 values, promote each difference to binary64, sum its square across
bands and raise that sum to the [binary32 exponent](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L103-L139)
$p=\mathrm{float32}(0.32264042946823823)$. We call $64^p$ the mismatch
cost $q$. With $d=0.90394786214451761$ and $M$ the maximum finite binary64
value, we predict this prefix matrix.

| A \\ B | 0 | 1 | 2 |
| --- | --- | --- | --- |
| 0 | 0 | M | M |
| 1 | M | 0 | 0 |
| 2 | M | q | dq |

The recurrence adds the entire local cost for a one-axis step, or $d$
times that cost for a diagonal step. The walk then compares **stored**
successor costs. From (1,1) the candidates are $dq$, $q$ and 0 in that order.
We therefore predict (0,0), (1,1), (1,2) and a stop at the B edge. All
three matched pairs contain zero on both sides.

A reverse traceback from (2,2) instead chooses (1,1) and then (0,0).
We keep both arrays fixed and vary only the path. The final A window now
has mean 8/3, and its intensity term falls below one. The scalar model
predicts distance zero on the forward path and about 0.032 on the reverse
path. This distinction tests the traversal. We make no optimality claim
about the forward path.

## Which axis advances on a tie?

We supply (0,1,0) and (0,0,1) as one-band frames in **both argument
orders**. The four interior local costs in row-major order are 1, 0, 0, 1.
At (1,1) the diagonal costs $2d$ and both axial successors cost $d$.
The first argument advances because the second axial candidate must be
strictly cheaper to replace the first. We predict (0,0), (1,1), (2,1)
in both orders. Exchanging the inputs changes the operands recorded at
(1,1), so a repeated run in the original order cannot stand in for both.

We check the complete path in the pristine and instrumented C++ probes.
The trace check also requires the supplied values, all incoming totals
and prefix minima, the three successor costs and a zero winning margin.
In each order we replace (2,1) with (1,2) in a separate copy of the
trace. Both routes are structurally valid.
We require rejection at the first different pair, path index 2, and
recheck the original observations.

## Can a different native walk give the same score?

We supply three zero frames on each side. From (0,0) the diagonal costs
zero and the other two successors cost $M$. From (1,1) all three cost
zero. We require the pristine probe and the instrumented probe to return
the diagonal path and the same similarity.

In a separate process we set `V09_LAST_TIE=1` for the instrumented
`--zero-tie` probe. This changes the [successor comparison](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L599-L617)
from `<` to `<=` on the tiny grid. The last candidate now wins the tie.
We require the first disagreement at path index 2, where (2,2) becomes
(1,2). The final NSIM window must use that new pair. All costs, samples,
moments, nonlinear terms, running sums and the returned similarity must
stay equal. We then rerun the original comparison in a fresh process
and require byte-identical output and trace. We keep the first
disagreement in the private build log and exclude the altered run from
the reference trace. A crash or a missing observation fails the control.

## Which other substitutions can we detect?

We enumerate 689 binary interior grids with each dimension from one
through four, smallest shape first, numbering row-major cells from the
least significant bit. These are abstract costs. We check every step
and the first-edge stop independently of the code that selects a successor.
The [tests](../tests/alignment.rs) include these distinguishing cases.

| Change | First difference |
| --- | --- |
| Complete a trailing edge | On 1×2 the correct path contains only (0,0). Appending (0,1) violates termination. |
| Change tie priority | On the 3×3 zero grid all three choices at (1,1) cost zero. Diagonal wins. Selecting (2,1) instead preserves the scalar on zero frames. |
| Backtrack on a square | The first disagreement is the 3×3 grid with only the last interior cost set to one. Forward ends at (2,1), reverse at (2,2). |
| Remove the diagonal discount | Interior costs (0, 0.95, 0.95, 1) switch the last choice from diagonal to A-only. |
| Change the window denominator | A leading 4 in a 2×2 window gives initial mean 1. Dividing by the observed count gives 4. |

We apply the [modified NSIM](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L229-L392)
to the ordered path. We cap the time and band windows at 8 and 5 and
at the available dimensions. Each trailing window keeps this fixed area
as its divisor even at the leading edges. Each sample is centered on
its own local mean before we take the windowed moments. The scalar model
sums the windows directly. Native prefix subtraction, SIMD reduction,
contraction and powers can round differently.

## Which NSIM operand changes first?

We fix the diagonal path and supply one-band sequences A = (4, 0, 0) and
B = (0, 4, 0). We call the pinned NSIM with a two-step window, shorten it
to one step, then restore two steps. The requested five bands reduce to
one. The [window implementation](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L387-L481)
divides by two even at the first step. We predict the following exact
binary32 operands for the two-step call.

| Step | Mean A | Mean B | Variance A | Variance B | Covariance |
| --- | --- | --- | --- | --- | --- |
| 0 | 2 | 0 | 2 | 0 | 0 |
| 1 | 2 | 2 | 4 | 2 | −2 |
| 2 | 0 | 2 | 2 | 4 | −2 |

We center each sample at its own mean. The residuals are (2, −2, 0) and
(0, 2, −2). At steps 1 and 2 the covariance plus the structure offset
is negative, so we require the structure ratio to reach the binary32
floor before the fractional power. Step 0 gives an unclamped ratio of one.

With a one-step window the first changed operand is mean A at step 0,
which rises from 2 to 4. Every variance and covariance becomes zero.
We check the complete restored trace and similarity against the first
call, and require the shortened window to increase similarity in both
builds. This control varies a public argument on supplied frames. It
does not establish that the analyzer can produce these frames.

## Does the structure floor matter for positive ratios?

We halve both pulses to A = (2, 0, 0) and B = (0, 2, 0). We keep the
diagonal path and two-step window. The means halve and the variances
and covariance fall to one quarter of the entries above. At step 0 the
structure ratio stays one. At steps 1 and 2 the covariance is −1/2 and
the product of standard deviations is $\sqrt{1/2}$. We therefore predict
$(C_3-1/2)/(C_3+\sqrt{1/2})$. With [the pinned constants and operations](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L310-L391)
rounded to binary32 at each step, the ratio is 0.5460944175720215.
It lies strictly between zero and the floor 0.632512629032135. Both
choices give a finite fractional power.

We compare the pristine and instrumented `--structure-floor` probes.
In a fresh instrumented process we set `V09_NO_FLOOR=1` to feed the raw
ratio to the power. We require the first difference at `structure_clamped`
on step 1, smaller structure terms at steps 1 and 2 and a lower returned
similarity. We compare the observed moments and ratio with our predictions.
The observer reconstructs the divisors. We use the two captured powers
to recompute the single-band sum in binary64 and the returned average in
binary32. This checks accumulation without assuming a particular power
approximation. We restore the floor and require the original output and
trace byte for byte. The private build log records the first difference.

## Replay and limits

On a staged build worker we run `cargo run --locked --offline --bin witness`
for the predicted matrix, costs, choices, margins, samples, moments and
similarities. We use `cargo test --locked --offline --test alignment` for
the enumeration and controls. We restrict each probe grid to 4,096 cells,
supplied costs to [0, 10¹⁰⁰] and aligned NSIM samples to [0, 10¹⁵].
The scalar probe rejects empty grids. The native wrapper checks both
empty-input orders at the public distance guard before entering DTW.

For rectangular one-band inputs we supply zeros. We require 1×3 and 3×1
paths to contain only the origin. On 2×3 and 3×2 we require exactly one
move, to (1,1). We check all border cells, interior costs and successor
comparisons against those predictions, including the absence of a move
when the origin is already on an edge.

The [reference build](../adapters/reference/build.sh) links the probe once
against pristine objects and once against a [separately instrumented copy](../fixtures/alignment/trace.py).
We pin the source hash, compare both probe outputs byte for byte, and
check the ordered observations. For the supplied one-band spectrograms
we record these JSON array fields in each private trace.

| Tag | Fields after the tag |
| --- | --- |
| border | origin, remaining first row, remaining first column of a 3×3 grid |
| rectangle | A length, B length, origin cost |
| edge | i, j, cost of a non-origin rectangular border cell |
| cost | i, j, A, B, powered delta, diagonal and two axial incoming totals, prefix minimum |
| walk | i, j, diagonal and two axial successor costs, selected i, selected j, runner-up gap |
| window | path index, i, j, step and band limits, A and B samples, means, variances, covariance |
| terms | path index, intensity divisor and term, structure divisor, ratio, clamped ratio and term |
| sum | path index, running binary64 sum |

We reconstruct incoming totals and nonlinear divisors from their native
operands in the observer. The wrapper records the final similarities
and raw distance. We alter one recorded winning coordinate, require the
trace check to reject it, then check the original again. This control
tests trace integrity. The separate executable controls cover tie
priority and the structure floor on supplied frames. We still need the other
[stage mutations](https://github.com/turian/verifyzimtohrli/issues/20)
and a frozen [numerical policy](https://github.com/turian/verifyzimtohrli/issues/17)
before qualifying implementations.

To seek a separate waveform witness we compare a unit impulse against
silence in 1,500 binary32 samples at 48 kHz. We try indices 0, 31, 563,
564, 1128, 1200, 1300 and 1499 in order, stopping at the first
non-diagonal path. With three frames on both axes and nonnegative local
costs, a diagonal predecessor is always cheapest or tied at (2,2).
When no waveform field appears, the bounded search found no difference.
We require an actual [reference run](https://github.com/turian/verifyzimtohrli/issues/2)
to claim a native observation or waveform witness.
