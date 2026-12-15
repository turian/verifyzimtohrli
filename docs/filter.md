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

This probe covers only the path into the rotators. Internal phasors,
accumulators, energy partitions, pair scaling and the opaque challenge
extension remain unmeasured here. [V07](https://github.com/turian/verifyzimtohrli/issues/5)
and [V08](https://github.com/turian/verifyzimtohrli/issues/16) track the
remaining inputs and observations.
