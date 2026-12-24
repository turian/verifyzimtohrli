# Which profile should a port reproduce?

We propose the pinned Google Python **raw distance** as the development
target. We keep the challenge wheel as a separate comparison. The two
builds can differ before alignment, even on a 48 kHz pair with exactly the same
duration. The [profile ledger](https://github.com/turian/verifyzimtohrli/issues/15)
remains open. It records our frozen source predictions alongside the
operational native observations collected so far, and we track the remaining
unmeasured provenance, journal MathML and unseen-source items below.

We checked the [frozen clauses](publication/specification.md) and
[predictions](publication/predictions.md) against [their hashes](publication/SHA256SUMS)
and use the [independent qualifications](publication/review.md#qualifications-for-subsequent-comparisons).
The [source audit](source-audit.md) and [manifest](../provenance/source.json)
identify **G** as Google `bca3c9cd` and **C** as the source distribution
accompanying `zimtohrli==0.2.1.post1`. For C we link the matching September
header. It is a chronological proxy. The authors' experiment build and the
precise build history of the wheel remain unknown.

## Where to look first

The implementation columns below preserve our pre-measurement source predictions
for **G** (`bca3c9cd`) and **C** (`zimtohrli==0.2.1.post1`). These direct native
measurements are now **`MEASURED`** in the linked operational reports.

- FIR taps, resonator drive and split-vs-batch frames ([`docs/filter.md`](filter.md)).
- Fresh-process repeatability on 154 Google channels and 88 challenge-wheel
  channels ([`docs/repeatability.md`](repeatability.md)).
- Whole-signal vs streaming frame-count divergences at `16,777,309` and `25,233,924` samples
  ([`docs/reference-bugs.md`](reference-bugs.md#whole-signal-and-streaming-analysis-disagree-on-frame-count-and-distance)).
- Level-adjustment peak reversal, forward greedy DTW and NSIM window behavior
  ([`docs/alignment.md`](alignment.md), [`docs/reference-bugs.md`](reference-bugs.md)).
- Full ODAQ and cross-corpus studies ([`docs/odaq.md`](odaq.md),
  [`docs/scientific-findings.md`](scientific-findings.md)).
- `19/19` `0 ULP` constant tables for `torchzimtohrli==0.9.3`
  ([`tests/constant_tables.rs`](../tests/constant_tables.rs)).

These items remain **`UNMEASURED`**.

- The original compiler and build provenance of the prebuilt
  `zimtohrli==0.2.1.post1` wheel ([`docs/source-audit.md`](source-audit.md)).
- The *JASA Express Letters* (Oct 2026) Version-of-Record nonlinear resonator
  MathML (Eqs. 3–4, [`docs/scientific-findings.md`](scientific-findings.md#1-jasa-express-letters-oct-2026-blind-audit)).
- Post-release unseen-source confirmation ([`docs/holdout.md`](holdout.md)).

We still compare the listed operands before interpreting final distances.

| Frozen claim or choice | G | C | First discriminating observation |
| --- | --- | --- | --- |
| [Inputs and domain](publication/specification.md#inputs-and-processing-order) · 48 kHz, one channel per input, conversion and error policy open | [Wrapper](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/pyohrli.py#L47-L62) casts to float32 and flattens | Same wrapper bytes | Reject mismatched lengths, rates, nonfinite values and out-of-range samples at the caller. Capture the staged samples. The causal resampler delay prediction needs an explicit peak-delay convention. |
| [Frequency analysis and bandwidth](publication/predictions.md#auditory-processing) · 128 bands and approximate decay | [Fixed centers](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L86-L108) from 24.349 to 19658.3 Hz, with two guard values | Same [neighbor rule](https://github.com/google/zimtohrli/blob/ecb24ecb1523d864221661d34ae712632d13011e/cpp/zimt/zimtohrli.h#L145-L172) | The frozen bandwidth prediction's supplied 100, 200, 400 Hz yield width $\sqrt{400\cdot200}-\sqrt{200\cdot100}\approx141.42$ Hz and [decay](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L413-L440) about 0.960146. Both candidate widths in that prediction differ. |
| [Filter output and second path](publication/specification.md#auditory-processing) · unknown coupling, resonator described as nonlinear | Two 32-tap FIRs. The [linear state update](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L67-L81) returns the new first state. Add the other FIR before the cascades. | [Same coupling](https://github.com/google/zimtohrli/blob/ecb24ecb1523d864221661d34ae712632d13011e/cpp/zimt/zimtohrli.h#L282-L295), different tail | Two opposing unit drives cancel before injection. The frozen complex-response prediction's supplied final state $3+4i$ produces energy 25. The squaring introduces nonlinearity downstream. |
| [Frame rate](publication/predictions.md#perceptual-representation) · nominal 85 Hz | Fixed 564-sample clock and one [flush](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L285-L315) | [Length-dependent clock](https://github.com/google/zimtohrli/blob/ecb24ecb1523d864221661d34ae712632d13011e/cpp/zimt/zimtohrli.h#L666-L688) | Compare stride and initial rotator gain before the first update. See the count probes below. |
| [Spreading and loudness](publication/specification.md#perceptual-representation) · sigmoid spreading across frequency, biased logarithm | [Logistic weights](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L268-L278) partition across time. [Loudness](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L706-L725) uses $w_k\ln(E_k+b_k)$. | [Temporal overlap](https://github.com/google/zimtohrli/blob/ecb24ecb1523d864221661d34ae712632d13011e/cpp/zimt/zimtohrli.h#L254-L306) with different final-block handling | Inject energy only in band 0 into a nonterminal block. No transfer into band 1 occurs at this stage. Compare before the bias, since silent bins can later be positive. |
| [Level adjustment](publication/predictions.md#level-adjustment-alignment-and-similarity) · peak gap reduced by 82% | [Two powers](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L636-L657), positive unequal peaks only | [Only inequality guarded](https://github.com/google/zimtohrli/blob/ecb24ecb1523d864221661d34ae712632d13011e/cpp/zimt/zimtohrli.h#L694-L714) | Record ordered peak values before and after scaling. See the reversal below. |
| [Alignment](publication/specification.md#comparison-and-output) · powered deltas, search unspecified | [Square after widening](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L106-L139) float differences to double | [Square in float](https://github.com/google/zimtohrli/blob/ecb24ecb1523d864221661d34ae712632d13011e/cpp/zimt/zimtohrli.h#L594-L655), accumulate in double | For the frozen unit-pair differences $(1,1)$ both predict $2^{0.32264043}\approx1.250617$. Inspect rounding and ties separately from the walk. |
| [Similarity](publication/specification.md#comparison-and-output) · modified NSIM unspecified | [Cap the trailing window](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L243-L283) to path length and band count | [Fixed 8 × 5](https://github.com/google/zimtohrli/blob/ecb24ecb1523d864221661d34ae712632d13011e/cpp/zimt/zimtohrli.h#L482-L494) | For two aligned values $[0,2]$ in one band, G's means are $[0,1]$ and the second residual-square mean is 0.5. We exclude this undersized case from C. |
| [Channel reduction](publication/specification.md#comparison-and-output) · command-line L2 | [Distance](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L659-L669) is $1-s$ | Same orientation | For similarity 0.75 the library returns 0.25. For supplied distances 0.3 and 0.4 we get L2 0.5, CLI RMS about 0.353553 before MOS mapping, and [application mean](source-audit.md#what-the-application-calls) 0.35. Keep per-channel values first. |
| [Experiments and listener correlations](publication/specification.md#what-the-experiments-establish) · optimization and listener correlations | No reproduction claim | No reproduction claim | The distributional operand in the optimization clause remains unspecified. The ranks of $[1,2,3]$ and $[1,4,9]$ agree even though their gaps differ. |

## How can we distinguish the six entry points?

**MEASURED.** We ran eight [synthetic pairs](synthetic.md#recipes-and-distinctions)
of 5,075 samples at 48 kHz through six interfaces, each built or installed
from the [pinned inputs](../adapters/reference/pins.json). The Google rows
use `bca3c9cd`. The table shows raw distances. The [full record](../verification/surface-matrix.json)
keeps every binary32 word.

| Entry point | `between` | `gain` | `louder` | `gain` scored after `louder` |
| --- | ---: | ---: | ---: | ---: |
| C++ `Analyze` and `Distance` | 4.78625e-05 | 0.000146627 | 1.65701e-05 | 0.000146627 with a fresh reference, 0.000153482 with a reused one |
| C++ `ChunkedAnalyzer` | 4.78625e-05 | 0.000146627 | 1.65701e-05 | 0.000146627 with new analyzers |
| C++ `compare.cc` | 4.78625e-05 | 0.000146627 | 1.65701e-05 | **0.000153482** |
| Go `compare.go` | 4.78625e-05 | **0.000146449** | **1.66297e-05** | one estimate per run |
| `Pyohrli.distance` | 4.78625e-05 | 0.000146627 | 1.65701e-05 | 0.000146627 |
| `zimtohrli==0.2.1.post1` | **3.11136e-05** | **9.56059e-05** | **1.2815e-05** | not observed |

These fixtures tell the interfaces apart.

| To separate | Use | Why |
| --- | --- | --- |
| The wheel from everything else | `between`, `gain` or `louder` | Its score differs from every other score that we recorded for the pair. On `noise`, `asymmetric` and `permuted` it differs from each interface's ordinary score, but equals a second library `Distance` call on the same spectrograms. We have not explained that match. |
| `compare.go` from the other Google interfaces | `gain` or `louder` | It decodes through 16-bit PCM. `between` is already on the 16-bit grid, so its score does not change. |
| `compare.cc` from the other Google interfaces | `louder` then `gain` in one command. The other order gives the same six digits as `compare.go`. | It scores the second estimate against a [rescaled reference](reference-bugs.md#comparecc-repeats-output-rows-and-scores-later-estimates-against-a-rescaled-reference). |
| `ChunkedAnalyzer` from the others | Identical clips (`center`) through one analyzer, flushed after each | The second clip starts with [state left by the first](reference-bugs.md#chunkedanalyzer-keeps-filter-state-after-a-flush), so the distance is 0.000479877 instead of 0. |
| The C++ library from `Pyohrli` | `gain` scored twice, or `gain` and `louder` against one kept reference spectrogram | `Distance` rescales its inputs. A second call on the same spectrograms gives 9.32217e-05, and `gain` after `louder` on one reference gives 0.000153482. The binding analyzes the clips again and repeats its first score. |

One ordinary call per pair cannot separate the C++ library, `ChunkedAnalyzer`,
`compare.cc` and `Pyohrli`. They agree on all 11 channels, to the six digits
that `compare.cc` prints.

We take the library's scores and the wheel's as measured, and check how the
other results must relate to them. In [`src/surfaces.rs`](../src/surfaces.rs) we round the clips to 16 bits
ourselves, and the C++ library then returns exactly the Go command's scores.
Truncating instead does not. We recompute both stereo folds, binary32 RMS
in `compare.cc` and binary64 RMS in Go. We require `permuted` to exchange the
two channel distances of `asymmetric`, and each channel of `dual` to match
`gain`. Without flags both commands print an opinion score, 5 for identical
clips. The [tests](../tests/surface_matrix.rs) plant 20 mistakes in the record
and require each to fail for the expected reason.

On Linux with GCC 14.2, Go, FFmpeg and Bubblewrap we can measure the record
again. `REFERENCE_INPUTS` names a directory with the pinned downloads and
torchzimtohrli's `observe_google_scores.py`, under the names that the command
prints when one is missing.

```sh
make surface-matrix REFERENCE_INPUTS="$HOME/reference-inputs"
```

**Not observed.**

- `compare.cc` with libsndfile, SoXR and Abseil. We use [small stand-ins](../adapters/reference/cli/include)
  that read float32 WAV at 48 kHz, so its decoder and resampler did not run.
- `compare.go` with `--visqol`, `--pipe_metric` or resampling. Stand-ins
  replace ViSQOL and the pipe package. We used Go 1.27.4 and FFmpeg 7.1.6, and
  linked the library with our flags. Google's CMake build and Go 1.23.7 did not run.
- A stereo array passed whole to `Pyohrli.distance`. We pass one channel per
  call. The [wrapper source](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/pyohrli.py#L47-L62)
  flattens such an array into one longer clip.
- The wheel's stride, spectrograms and alignment, and its scores on clips too
  short for eight frames. Its source predicts a [stride](#clock-and-tail-probes) of 563 here
  against Google's 564. The scores differ, but they do not show why.
- Any clip length other than 5,075 samples, for any interface. Separately, the
  [framing measurement](#does-streaming-give-the-same-frames) found that `ChunkedAnalyzer`
  and `Analyze` emit different frame counts at 16,777,309 and 25,233,924 samples.
  Above 17 seconds it covers only those two lengths. It compares frames, not scores.

## Clock and tail probes

An exact 85 Hz clock spans 9,600 samples in 17 periods. G starts the
third block at sample 1,128. It emits 18 frames for 9,600 samples.
We separate emitted count $E=\lceil n/564\rceil$ from
[allocated count](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L518-L523)
$A=\lceil f(f(f(n) f(48000/564))/48000)\rceil$, with $f$ rounding to
nearest binary32. The [copy step](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L620-L634)
uses $A$. We can predict the counts from the lengths alone.

| Samples | G allocated / emitted | First distinction to capture |
| ---: | ---: | --- |
| 31 / 32 | 1 / 1 each | G can evaluate zero / one window before flush, then 31 / 32 total. C has zero updates for both. |
| 563 / 564 | 1 / 1 each | Only 563 adds pending energy into the partial final block. At 564 G emits a full block and renormalizes. |
| 565 | 2 / 2 | G carries pending energy into a one-sample partial block. C uses stride 282. |
| 384,000 | 681 / 681 | [Update counts](source-audit.md#distinguishing-the-builds) differ by 597 before comparison. |
| 16,777,309 | 29,747 / 29,748 | Last emitted row omitted by G. |
| 25,233,924 | 44,742 / 44,741 | Last allocated row zero-filled by G. |

### Does streaming give the same frames?

Google [promises bitwise equality](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L241-L260)
between batch analysis and streaming with the same block size. The two
long predictions above would violate this promise in opposite directions.
This claim is independent of any interpretation of the paper.

On a manual [Native references](../.github/workflows/reference.yml) run
we exercise [both public APIs](../fixtures/alignment/native.cc) after the
CPU timings. We supply binary32 zeros with a unit impulse at every index
divisible by 128. We stream up to 4,096 samples per call with an empty
update before and after the data, then flush once. We require identical
bytes for every common row. At 0, 1, 564, 565 and 816,000 samples we
also require identical shapes. The two longer cases are outside Torch’s
17-second input limit. We check for a dropped row with a finite nonzero
value in the first and an extra row of 128 positive zeros in the second.
A pass on these cases reproduces the predicted discrepancy. We make
no inference about the effect on a listening score.

## Peak and path probes

In real arithmetic with supplied absolute peaks $H>L>0$, the high input becomes
$H(L/H)^{0.58282842}$ and the low input becomes $L(H/L)^{0.63102391}$.
The new high-input to low-input ratio is $(H/L)^{-0.21385233}$.
The order reverses before rounding. The [walkthrough](publication/walkthrough.md#can-we-turn-the-columns-into-a-score)
uses 12 and 2. The predicted G outputs are about 4.223307 and 6.195295,
a gap of 1.971989 instead of the linear-gap prediction 1.8. Swapping inputs
swaps those outputs. Both sources leave $(5,5)$ and $(0,0)$ alone.
G leaves $(10,0)$ unchanged. C's ratio is undefined for this case.
We supply these maxima directly. A silent waveform need not give zero peaks.

Both sources use a [forward walk](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L567-L618).
The origin is zero and the other border cells start at maximum finite
double. The diagonal discount applies to the incoming local cost.
On a 3 × 3 zero grid at $(1,1)$ all three successors tie. The diagonal
wins. On a 2 × 3 zero grid the walk stops at $(1,1)$, whereas a traceback
from the far corner must include $(1,2)$. The [supplied single-band
case](../fixtures/alignment/supplied.json) distinguishes the walks even
with equal lengths. The last pair is $(1,2)$ forward and $(2,2)$ in
reverse, exposing a mismatch only in reverse. We can replay these operands
with the [scalar model](../src/bin/witness.rs) and [native probe](../fixtures/alignment/native.cc).
These small grids test the selection rule. They establish no waveform
reachability or global optimality.

## What would settle the default

The [upstream tone test](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/pyohrli_test.py#L43-L66)
overwrites its expected distance and subtracts the result from itself.
Any finite result would pass. We exclude those table entries as evidence.

Our hosted [native runs](../adapters/reference/observe.py) now execute both
builds on identical staged bytes with recorded hashes, selected CPU target and
first differing operands ([`docs/filter.md`](filter.md),
[`docs/repeatability.md`](repeatability.md)). We keep short challenge distances
with fewer than eight guaranteed frames explicitly unsupported. Missing
intermediates and opaque historical wheel internals remain `UNMEASURED`. We
treat changes in stride, endpoint or branch as discrete differences and
investigate floating-point spread separately under
[numerical budgets](https://github.com/turian/verifyzimtohrli/issues/17).

## Which published predictions can we test directly?

We take two examples from the [frozen predictions](publication/predictions.md)
and run them through the [Rust study reader](../src/bin/odaq.rs). We chose
these cases after seeing the implementations. The predictions predate that
comparison. We keep the original reading and its [qualifications](publication/review.md)
unchanged.

**Channel-reduction L2 control.** [Section 3.3](https://arxiv.org/pdf/2509.26133v1#page=3) describes
an L2 option. On supplied distances 3 and 4 it gives 5. The [Google study
protocol](odaq.md#what-we-measure) uses RMS, giving $\sqrt{12.5}$. An
arithmetic mean gives 3.5. We check the raw channels in both orders and
the RMS returned by the study reader. In exact arithmetic, stereo L2 is
$\sqrt{2}$ times RMS. This common positive factor preserves all ranks and
ties, so a rank correlation alone cannot tell the reductions apart.

Rounding can change a near-tie. We supply $(1,6\cdot 2^{-28})$ and
$(1,7\cdot 2^{-28})$ as channel distances. In binary64 the rounded sums of
squares are $1+2\cdot 2^{-52}$ and $1+3\cdot 2^{-52}$. Their square roots
round to the same L2 value. Dividing each sum by two before taking its
square root gives adjacent RMS values. This arithmetic control does not
assert that real recordings produce either pair.

In [Lean](../PaperChannels.lean) we use integers on a common scale.
Four times the difference between squared RMS and squared mean is the
squared channel difference. Duplicating one channel doubles the squared
L2 norm and leaves RMS unchanged. These identities concern the arithmetic.
In [the Rust reader test](../src/bin/odaq.rs) we check that the mean is
less than RMS and RMS is less than L2 for 3 and 4 in both channel orders.
This test leaves waveform reachability and the default command-line mode open.

**Rank-correlation tie control.** For scores $[1,1,2]$ against $[1,2,3]$, the first two ranks
tie. Substituting average ranks in the [paper’s equation 2](https://arxiv.org/pdf/2509.26133v1#page=3)
gives $7/8$. The paper leaves tie handling unspecified. The study reader’s
signed Spearman correlation is $\rho=\sqrt{3}/2$. We independently double
the midranks to get $[3,3,6]$ and $[2,4,6]$. Across the three unordered
pairs the products of differences sum to 18 and the squared differences
sum to 18 and 24. Thus $\rho^2=18^2/(18\cdot24)=3/4$ exactly.

We retain the exact binary64 assertion for the reader’s operation order,
$(3/2)/\sqrt{3}$. It gives 0.8660254037844387. Evaluating $\sqrt{3}/2$
gives 0.8660254037844386. A separate check accepts either adjacent value
bracketing the positive root and rejects $7/8$. This check applies only to
the supplied triple.

For $[1,2,3]$ against $[1,4,9]$ the ranks agree and Spearman is 1. The
unequal gaps give squared Pearson correlation $24^2/(6\cdot98)=48/49$.
Swapping the last two observations in the second series lowers Spearman
to $1/2$. We use the [study protocol](odaq.md#what-we-measure) for ranking
and track command-line defaults and raw entry-point measurements in the
[profile comparison](https://github.com/turian/verifyzimtohrli/issues/15).

On a staged worker we build the reader with `cargo build --locked --offline --bin check_axioms`.
We run `cargo test --locked --offline --bin odaq`
and `target/debug/check_axioms` after `lake build`. The
[axiom audit](lean.md#how-we-audit-the-proof) checks the two channel
claims separately from the alignment model.
