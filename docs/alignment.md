# When a traceback changes the comparison

We ask which frame pairs reach the similarity calculation. We use the
[Google DTW loop](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L567-L618)
as the behavioral specification for this probe. The [Rust model](../src/alignment.rs)
predicts its decisions on small supplied inputs. The [C++ probe](../fixtures/alignment/native.cc)
calls the pinned implementation separately.

## Which peaks enter alignment?

We use the [frozen level predictions](publication/predictions.md#level-adjustment-alignment-and-similarity)
and the [12 and 2 example](publication/walkthrough.md#can-we-turn-the-columns-into-a-score).
We chose these cases after reading the implementation. The paper describes
bringing maxima 82% closer and leaves the coordinates and the allocation
of that adjustment open. We test one linear reading against the
[pinned Google helper](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L636-L658).

For positive unequal peaks $H>L$, we predict gains $(L/H)^{0.58282842}$
for the higher input and $(H/L)^{0.63102391}$ for the lower one. We
round the source exponents to binary32, evaluate the powers independently
in decimal arithmetic, then round each gain and each product to binary32.
These are predictions for supplied one-frame, two-band spectrograms.

| Initial A, B maxima | Predicted Google maxima after scaling | Distinction |
| --- | --- | --- |
| 12, 2 and the swapped pair | 4.223307, 6.195295 and the swapped outputs | The order reverses. The gap is about 1.972. Closing 82% of a linear gap leaves 1.8. |
| 5, 5 with different peak bands | 5, 5 | Neither array changes. |
| 10, 0 and the swapped pair | 10, 0 and the swapped outputs | The positive-peak guard excludes both orders. |
| 0, 0 | 0, 0 | We expect no scaling call. The source guard skips the ratio expressions. |
| 10, 5 | 6.676536, 7.743319 | The second B bin moves from 1 to about 1.548664. |
| 100, 1 | 6.828781, 18.283012 | Holding A fixed would already disagree on A. |
| 1, 10 | 4.275864, 2.613194 | This pair distinguishes the rounding orders below. |

For positive unequal peaks, we derive the signed fraction of the original
log gap from the two snapshots, $r=\log(a'/b')/\log(a/b)$. Before rounding
the gains and products, the two exponents give
$r\approx 1-0.58282842-0.63102391\approx-0.214$. The correction spans
about 121.4% of the original signed gap, so the peaks reverse order.
Their absolute log gap shrinks by about 78.6%. Closing 82% without
crossing would leave $r=+0.18$. We check $-1<r<-0.18$ for each such
pair and compare the binary32 values exactly. The table rounds them
for display.

We capture both maxima before mutation and the actual arguments to
[`Spectrogram::rescale`](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L459-L462)
in call order, B then A. We require no calls on the guarded cases.
The Google trace does not observe the peak divisions. We infer from
the guard that two zero peaks bypass both ratios. We test the call
observer by setting
`V05_ZERO_GAIN=1` in a separate process. This inserts a unit-gain
call on B only for the all-zero pair. We require the checker to reject
that extra call even though all snapshots stay byte-identical.

The pristine wrapper records each pair of snapshots
in `alignment.peak_pairs` of the private native report. Each snapshot
lists the two maxima, both A bins and both B bins, in that order.
We require identical pristine and instrumented output.

We rerun `--peaks` with `V05_FIXED_A=1` in the instrumented process.
We preserve the guard and hold A fixed. We multiply B by
$(0.18b + 0.82a)/b$ for initial peaks $a,b$. The first difference must
be the first B gain, about 5.1 in place of 3.097648. For the supplied
B column (5, 1) we require (9.1, 1.82) to binary32 precision.
An additive shift to the same peak would give (9.1, 5.1).

We repeat this control with `V05_FIXED_A=fma-a` and `fma-b`. The first
fuses the multiplication of A with the addition. The second fuses B
instead. We predict the intermediate binary64 gains using exact fractions
of the binary64 constants and round only at the specified operations.
For (100, 1) fusing A changes the gain by one binary64 step. For (1, 10)
fusing B does so. We require all three orders to pass the same binary32
gain to the scaling call and produce identical outputs on these inputs.
We restore the two powers and require byte-identical output and trace.
We infer neither waveform reachability nor behavior of the historical wheel.

## A three-frame witness

We supply one band per frame. In [the fixture](../fixtures/alignment/supplied.json),
A has values 0, 0, 8 and B has values 0, 0, 0. B's maximum is zero so
[the scaling branch](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L636-L658)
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

## Does NSIM use a repeated frame?

We supply three frames of 128 binary32 zeros on each side, with one
exception. We set reference frame 2, band 0 to one. The estimate stays
zero. At (1,1) the diagonal, A-only and B-only successors cost $d$, 1
and 0. B alone advances with margin $d$. We require (0,0), (1,1), (1,2),
similarity one and raw distance zero. The final pair repeats A frame 1.

We compare the pristine and instrumented `--axial` runs. The probe calls
DTW and NSIM directly, then calls
[`Distance`](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L659-L670).
We require both traces to match. We capture band 0 operands and the
running sum over all bands. In the instrumented `--zip-a` run we replace
only the [NSIM lookup of A](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L254-L299)
with the path index. We require the complete DTW trace to stay unchanged.

The first different NSIM pair must be (2,2) at step 2. The newly included
one gives a band 0 mean of 1/15 in a 3 × 5 window. Exactly five band
windows include it. B stays zero, so structure stays one. If $I$ is the
captured band 0 intensity, we require $0<I<1$, a sum of $379+5I$ across
all 384 terms and a positive raw distance. We restore the lookup in a
fresh process and require byte-identical output and trace. This test
covers supplied features in the native library. The [installed scorer
probe](installed-tie.md) checks the wheel separately.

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

## Can rounding turn a unique winner into a tie?

We supply one-band frames $A=(0,1,x)$ and $B=(0,0,1)$ with $x=2^{-56}$.
The [frame cost](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L104-L141)
subtracts in binary32, so $x-1$ rounds to $-1$. Against zero the same
sample contributes $q=(2^{-112})^p$, where $p$ is the binary32 value of
0.32264042946823823. We evaluate this power independently in decimal
arithmetic, check its binary32 rounding and require the predicted
binary64 prefix after addition. From (1,1) the three costs in visit
order are $2d$, $d+q$ and $d$. We require a positive winning margin in
the instrumented trace and a final pair of (1,2) in both builds.

In a separate `--near-tie` run we set `V09_NARROW=1` to compare
successor costs in binary32 when both operands are within its range.
We keep the matrix in binary64. The axial costs now compare equal.
We require the first difference at path index 2, where (2,1) wins by
priority. The stored costs and the margin computed from them must stay
unchanged.

We pass each route to NSIM with a one-step, one-band window. Its last
sample pair changes from $(1,1)$ to $(x,0)$. The
[binary32 prefix](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L387-L481)
rounds $1+x$ to one, so the new mean of A is zero and its variance is
$x^2$. We check those operands and the changed intensity divisor. Both
last terms still equal one. With the observed middle intensity $I$,
we require $0<I<1$ and the same binary32 similarity $(2+I)/3$ on both
paths. Restoring binary64 comparisons must reproduce the original output
and trace byte for byte. This control uses supplied features and a
chosen NSIM window. It makes no claim about waveform reachability or
the installed scorer.

## Does the checked wheel preserve this choice?

After restoration we retain the validated observer trace privately as
`near-tie.jsonl`. The [isolated CPU replay](../scripts/run_controls.rs)
uses the [pinned observer](https://github.com/turian/torchzimtohrli/tree/5bdb346a5f54fe7755ea9b7db76ae4a2011ac104/tools/verification)
to measure the installed wheel. We generate the inputs and check the
[paths and costs](../scripts/walk_observation.rs) in Rust. We put the samples in band zero
and pad each frame with 127 zeros. We require the complete rolling path
and the diagnostic path to agree with the native route and compare all
nine binary64 prefix costs exactly, including the borders.

We then round A through binary16. Only $2^{-56}$ changes, to zero.
We require only the prefix at (2,1) to change, falling to the value at
(1,2). The final pair must switch to (2,1). We repeat the original check
afterward. This tests supplied features independently of waveform scoring.

For a separate CUDA run we can pass `--device cuda` with the same trace.
The [pinned implementation](https://github.com/turian/torchzimtohrli/blob/96240ef571ad03b0be3bfed13a69f3ddc7926545/src/torchzimtohrli/_alignment.py#L208-L236)
requires 128 bands for fused dispatch. We require one fused call per walk
and replay its input grid with auditing enabled. CPU success gives no
CUDA evidence.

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
| Fuse the diagonal cost | With $k$ the discount and $\varepsilon=2^{-52}$, interior costs $(1, 2, k+2\varepsilon, 1+3\varepsilon)$ tie the diagonal and A-only successors in binary64. A fused multiply-add rounds the diagonal one step higher and A-only wins. |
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

## Where do the CUDA walk's constants come from?

torchzimtohrli's CUDA kernel writes two constants into its source
([issue #472](https://github.com/turian/verifyzimtohrli/issues/472)). Both have
an authority outside that repository, and both are binary64 on each side.

| Literal in the kernel | Authority | Binary64 word |
| --- | --- | --- |
| `0.90394786214451761` | [`static const double kMul00`](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L579) at the pinned revision | `3feced24112664ec` |
| `1.7976931348623157e308` | The largest finite binary64 value, `std::numeric_limits<double>::max()`, with which Google [fills the matrix](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L555-L561) and [starts each walk step](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L604) | `7fefffffffffffff` |

torchzimtohrli's `tests/test_constants_parity.py` compares the kernel's literals
with these values and rejects a changed discount. This reads source text. It
does not observe the compiled kernel, and no table has been compared with a
dump from the C++ reference. Our [constant tables](../tests/constant_tables.rs)
are rebuilt independently in Rust.

## Replay and limits

On a staged build worker we run `cargo run --locked --offline --bin witness`
for the predicted matrix, costs, choices, margins, samples, moments and
similarities. We use `cargo test --locked --offline --test alignment` for
the enumeration and controls. We restrict each probe grid to 4,096 cells,
supplied costs to [0, 10¹⁰⁰] and every value of both NSIM inputs to
[0, 10¹⁵], including frames that the supplied path does not visit.
The scalar probe rejects empty grids. The native wrapper checks that the
public distance guard returns 1 when one or both inputs have no frames.
Two single frames filled with zeros give 0. We also [test the waveform
boundary](synthetic.md#is-an-empty-clip-silent) before alignment.

For rectangular one-band inputs we supply zeros. We require 1×3 and 3×1
paths to contain only the origin. On 2×3 and 3×2 we require exactly one
move, to (1,1). We check all border cells, interior costs and successor
comparisons against those predictions, including the absence of a move
when the origin is already on an edge.

The [reference build](../adapters/reference/build.rs) links the probe once
against pristine objects and once against a [separately instrumented copy](../fixtures/alignment/trace.py).
We pin the source hash, compare both probe outputs byte for byte, and
check the ordered observations. We record these JSON array fields in
each private trace. Only the peak probe uses two bands.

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
| peaks | initial A and B maxima |
| gain | actual binary32 multiplier, one row per scaling call |
| fixed64 | binary64 gain before narrowing, logged after the call in the fixed-A controls only |

We reconstruct incoming totals and nonlinear divisors from their native
operands in the observer. The wrapper records the final similarities
and raw distance. We alter one recorded winning coordinate, require the
trace check to reject it, then check the original again. This control
tests trace integrity. The separate executable controls cover tie
priority, comparison precision, the structure floor and peak scaling on
supplied frames. We still need the other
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
