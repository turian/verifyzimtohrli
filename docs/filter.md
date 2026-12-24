# What drives the rotators?

We observe the scalar entering all 128 rotators in Google's
[processing loop](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L479-L514).
Two forward-looking, 32-sample windows share the same input. Their dot
products give the resonator input $u$ and the direct contribution $v$.
Starting with $x=y=0$, the [resonator](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L67-L81)
updates $x'=ax+by+u$ and then $y'=y+x'$. We expect drive $x'+v$.

We examine [the linear state transition and its rounding witness](resonator-stability.md) separately.

## Which observations would catch a change?

We send the same 565 normalized binary32 samples to pristine Python,
[pristine C++](../fixtures/filter/native.cc) and a [separately instrumented
copy](../fixtures/filter/trace.py) of the pinned analyzer. We use silence,
unit impulses at samples 0, 31 and 564, and an impulse of −0.25 at 31.
Each dot product has at most one nonzero term. The impulse at 31 therefore
tests every tap in reverse order without uncertainty about a summation tree.

A trace records the digest of the whole `trace.py` file, so any edit to it
changes that digest. A private stage built before the edit then fails the
[energy check](energy.md) with `filter provenance`, and we rebuild it. CI and
`release_verify` build the stage in the same run.

We require byte-identical outputs for both 128-band frames. We also split
the C++ input after 1, 31, 32, 563 and 564 samples, then flush once at the
end. The recorded transitions must match the one-shot run exactly, including
the overlap clock restarting at sample 564. We check both FIRs against the
[pinned taps](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L333-L368),
the carried states and each update. We deliberately remove the direct
contribution in one run of the unit impulse at 31. The first drive must
differ at sample 0, the completed frames must change, and restoring the
original calculation must reproduce the full trace and frames.

### Does an intermediate binary64 conversion change a tap?

We read both 32-tap arrays from the [Google header](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L335-L368)
after checking its [pinned digest](../provenance/source.json). Each
`f`-suffixed decimal gives an exact fraction. We find its binary exponent
with integer comparisons and round the scaled significand to the nearest
integer, choosing the even integer on ties. We compare these words with
conversion through binary64. We can repeat this check without a native build.

```sh
python3 -I -B fixtures/filter/trace.py --taps "$RUNNER_TEMP/zimt/source/cpp/zimt/zimtohrli.h"
```

We found **zero differences in 64 taps**. These are SHA-256 digests of the
32 little-endian binary32 words in header order for each path.

| Path | Direct and via binary64 |
| --- | --- |
| Resonator | `d195a8464bb8e0ed2d4a6a69ad4506ca869ddda0ce6479cabf6b95d81cd21f4d` |
| Linear | `4fcbf95db61ea7e0d053e86e0844e97546eee0ab7b516480122e1d6c91f7bed6` |

We check both digests during native replay. We append a space to the header
in memory and require the header check to fail before reading the constants.
We then check the original bytes and both rounding routes.

The [Rust study](../src/bin/resonator.rs) uses transcribed resonator words.
Its [tap-swap test](../src/bin/resonator.rs#L184-L195) preserves the magnitude
sum while changing the digest. We derive both arrays independently of Rust.
In the hosted trace we reverse the first 32 FIR outputs of the unit impulse
at 31 and compare their bytes with the direct conversion. The private
`fir` record keeps the direct, binary64 and observed digests separately.

For a distinguishing control we add $10^{-24}$ to the midpoint $1+2^{-24}$.
Rounding directly gives `3f800001`. Binary64 loses the increment and the
tie then rounds to `3f800000`. We also check the opposite tie direction
with a negative literal and a carry across the boundary at one. Our direct
converter covers normal magnitudes below two. Both tap parsers reject
zero of either sign. This check gives no result
for subnormals, other coefficient tables or multi-term SIMD reductions.

### Does the sign of zero matter?

We compare the drive equations by exact numerical equality. For silence,
we flip just the sign bit of the first zero drive sample in a copy of
the trace. We require the same numerical result and retain the changed
word. Replacing that sample with the smallest positive normal binary32
value must fail at sample 0. We then check the original trace again.

We compare complete frames and split traces byte for byte. To test the
frame comparison independently of how silence maps to dB, we construct
two copies of the full output with $+0$ and $-0$ at the same coordinate.
We require rejection, then restore the sign and require agreement. The
phasor comparison also distinguishes both zero words.

## Can equal frames hide different phasors?

We capture all 128 bands at [initialization](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L421-L442)
and immediately before and after the first [renormalization](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L185-L197).
We predict each constructor word from the [pinned frequency table](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L84-L110)
before reading any observations. For each center frequency we subtract the
two adjacent geometric means to obtain its bandwidth $b$. We compute
$0.9996073584827937^{0.73227703638356523 b}$ in binary64 and round once to
binary32 for the decay. We use this decay to derive the gain $g$. We round
$2\pi/48000$ to binary32 before multiplying by the center frequency and
evaluate the rotation step $c+is$ with the system math library's `cosf`
and negated `sinf`. This checks the constructor independently of its outputs.
The two computations share the pinned build's math library.

Starting at $(g,0)$, we replay 564 rotations
$(x,y) \mapsto (cx-sy,cy+sx)$. We check both coordinates before and after
scaling by $g/\sqrt{x^2+y^2}$. We round each recurrence operation to
binary32 and compare words exactly for the [static SSE2 build](dispatch.md).
In separate copies of the first band we change the low bit of the decay,
real step and imaginary step. Each fault must first appear at the changed
operand. We then recheck the original words.

We repeat the delayed impulse with renormalization disabled. Only sample
564 remains after the boundary. Its phasor enters the first accumulator
after the [energy operands](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L157-L181)
have been computed. We therefore require both frames and the drive to
remain identical, while the phasor check must detect a changed component.
We restore the call and require identical frames and trace bytes.

## Do the drive and weights predict both output frames?

We check every [overlap weight](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L268-L278)
against the logistic window evaluated at sample centers in binary32 with
`expf`. In a copy of the delayed impulse trace we swap the weights at
samples 281 and 282. Both remain in range and the clock still restarts
at 564. We require the comparison to fail at sample 281.

We replay the [three complex accumulators](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L157-L181)
in all 128 bands from the checked drive and independently derived phasors.
Each accumulator decays before receiving the preceding accumulator's
updated value. We inject the new drive into the first accumulator only
after computing the other two. We split the third accumulator's squared
magnitude between the current and pending frames with weights $w$ and $1-w$.

One drive sample therefore leaves $T(k)\,d^k$ times its phasor in the
third accumulator $k$ samples later, where $T(k) = k(k+1)/2$ and $d$ is
the decay. The sample does not contribute to its own energy. We check
this form in [exact integers](../tests/impulse_response.rs) against the
update order above, and show that driving the first accumulator early
shifts every coefficient by one sample. The check leaves out rounding,
the phasor recurrence and its renormalization.

We carry the pending energy across the full block and [flush](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L288-L325)
the last sample's pending contribution into the partial frame. We read the
[noise slopes and multipliers](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L687-L725)
from the pinned source. We add each band's noise floor, evaluate `logf`
and multiply by the band's coefficient. Every resulting word must match
the pristine output.

We also observe the native energy entering `LoudnessDb` for each frame
and the [pending buffer just before the swap](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L501-L514)
after sample 563. We require the independent replay from the supplied
drive to match all three 128-band vectors bit for bit. This comparison
can reveal a difference that the logarithm and rounding would hide.

For the delayed impulse we clear the pending buffer immediately before
the swap in the instrumented executable. We make the same change in a
separate replay. The first changed carry word must be in band zero.
The drive, phasors and first frame must remain unchanged. Both the tail
energy and loudness must differ from baseline and match the altered
replay. We restore the carry and require the original trace and frames.

### Can a resonator reset escape the frame comparison?

At sample 564 the delayed impulse and silence have the same zero input
window and overlap weight. We replace just this row of a copy of the
delayed impulse trace with the corresponding native silence row. This
models a resonator restart with a locally consistent update. We require
a different drive and byte-identical replayed energies for both frames.
The last drive enters the first accumulator too late to affect either
energy. Only the continuity check connects the new state to sample 563.

We require the first mismatch at `x_before[564]`, restore the row and
recheck the entire trace byte for byte. We retain both state words and
the shared replay energy digest in `reset_control`. This control uses a
splice of two observed traces. We infer the effect on energy by replay.

## Reproduction and limits

We follow the [offline reference build](../adapters/reference/README.md#reproduce-on-a-linux-x86-64-build-worker).
The private stage contains `v07-v08.json` after the controls pass.
The `filter-drive/1` record names the source, header, observer and probe
hashes. Each mono case gives the impulse index and amplitude, input and
frame hashes, and one row per sample. After the zero-based sample index we
store eight-digit IEEE binary32 words in the declared field order. The
first and last input words refer to offsets 0 and 31 in the zero-extended
window. The weight applies to the current frame. Frame hashes cover
little-endian bytes in frame-major, then band order.

We store one shared `phasors.bands` table after checking identical words
across cases and splits. Its rows follow increasing band index from 0,
with binary32 words in `phasors.fields` order. The `before` and `after`
components bracket the call between samples 563 and 564. The control
records the first differing field and band, both words and the frame hash.

We record the three changed constructor words and their predictions in
`phasors.constant_controls`. Each case stores `observed_frames` from the
pristine analyzer, `observed_energy` from the instrumented analyzer and
`derived_energy` from the replay. Each array contains two rows of 128
binary32 words in band order. The second energy row includes the final
flush. `observed_carry` contains 128 words for the first block's pending
energy. We retain the first differing loudness words in `carry_control`
and the carry and energy differences in `native_carry_control`.

We infer the complex accumulator states between emissions. Per-update
phasors, later boundaries, pair scaling and the opaque challenge
extension remain outside this probe. [Filter states](https://github.com/turian/verifyzimtohrli/issues/5)
and [resonator and mapping](https://github.com/turian/verifyzimtohrli/issues/16) track the
remaining inputs and observations.
