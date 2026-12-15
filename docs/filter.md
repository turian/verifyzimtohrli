# What drives the rotators?

We observe the scalar entering all 128 rotators in Google's
[processing loop](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L479-L514).
Two forward-looking, 32-sample windows share the same input. Their dot
products give the resonator input $u$ and the direct contribution $v$.
Starting with $x=y=0$, the [resonator](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L67-L81)
updates $x'=ax+by+u$ and then $y'=y+x'$. We expect drive $x'+v$.

## Which observations would catch a change?

We send the same 565 normalized binary32 samples to pristine Python,
[pristine C++](../fixtures/filter/native.cc) and a [separately instrumented
copy](../fixtures/filter/trace.py) of the pinned analyzer. We use silence,
unit impulses at samples 0, 31 and 564, and an impulse of −0.25 at 31.
Each dot product has at most one nonzero term. The impulse at 31 therefore
tests every tap in reverse order without uncertainty about a summation tree.

We require byte-identical outputs for both 128-band frames. We also split
the C++ input after 1, 31, 32, 563 and 564 samples, then flush once at the
end. The recorded transitions must match the one-shot run exactly, including
the overlap clock restarting at sample 564. We check both FIRs against the
[pinned taps](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L333-L368),
the carried states and each update. We deliberately remove the direct
contribution in one run of the unit impulse at 31. The first drive must
differ at sample 0, the completed frames must change, and restoring the
original calculation must reproduce the full trace and frames.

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
`phasors.constant_controls`. Per-update phasors, accumulator states, energy
partitions, later boundaries, pair scaling and the opaque challenge extension
remain unmeasured by this probe. [V07](https://github.com/turian/verifyzimtohrli/issues/5)
and [V08](https://github.com/turian/verifyzimtohrli/issues/16) track the
remaining inputs and observations.
