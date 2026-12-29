# verifyzimtohrli

verifyzimtohrli checks how Google’s Zimtohrli implementation and
[torchzimtohrli](https://github.com/turian/torchzimtohrli) compare two recordings.
We use Rust tests to reproduce scores and Lean proofs to check selected rules.

In both implementations, two recordings scored zero dissimilarity in both
directions. As references, they [ranked two other recordings in opposite
orders](#zero-dissimilarity-can-hide-opposite-rankings). When we forced frames
at matching times to align, both references picked the same recording.

[Use the verifier](#use-the-verifier) to rerun the synthetic checks with one
`cargo install` or import the Lean alignment model into another project.

[How we choose between proofs, executable tests and listening studies](docs/choosing-evidence.md)

## Background

[Zimtohrli](https://github.com/google/zimtohrli)
([Alakuijala et al., 2025](https://arxiv.org/abs/2509.26133v1); peer-reviewed journal article in
[*JASA Express Letters* 6(10), 105205, Oct 2026](https://doi.org/10.1121/10.0046909))
estimates perceptual dissimilarity between two audio recordings.
Alakuijala et al. describe it as a psychoacoustic audio similarity metric in the
evaluation sense, while Google’s C++ and Python APIs (`Zimtohrli::Distance` and
`Pyohrli.distance`) name `1 - NSIM` a distance. We read that name as
lower-is-closer dissimilarity; this is our interpretation. §3.3 of the paper
also speaks of "distances" without defining them. Zimtohrli aligns short audio frames before comparing them. Our frozen
[publication specification](docs/publication/specification.md) covers `arXiv:2509.26133v1`.
The October 2026 *JASA Express Letters* article adds explicit nonlinear resonator
equations (Eqs. 3–4), which still differ from Google’s pinned C++ revision `bca3c9cd`.
We track that difference separately in [issue #367](https://github.com/turian/verifyzimtohrli/issues/367).

## Key Findings

> [!NOTE]
> The standalone Zimtohrli `0.9.4` technical report, *"When Correcting a Perceptual Audio Model Changes What It Predicts: Reproduction, Co-Adaptation, and Verification of Zimtohrli"*, is a draft and unpublished. Read [the Zimtohrli technical report](docs/report/report.md) or its searchable static HTML source in [`docs/report/index.html`](docs/report/index.html). The companion 2f-model technical report lives in [verify2fmodel](https://github.com/turian/verify2fmodel/blob/main/docs/report/report.md).
>
> [Scientific findings and benchmarks](docs/scientific-findings.md) holds the underlying Zimtohrli studies. These are our blind audit of [*JASA Express Letters* 6(10), 105205 (Oct 2026)](docs/scientific-findings.md#1-jasa-express-letters-oct-2026-blind-audit), the 5-way [DTW correlation-drop decomposition and Sakoe-Chiba refutation](docs/scientific-findings.md#2-dtw-correlation-drop-paradox-and-sakoe-chiba-refutation), the [out-of-range amplitude and C++ OOM cliff characterization](docs/scientific-findings.md#3-out-of-range-amplitudes-c-oom-cliff-and-32768-hazard), and the [69-probe psychoacoustic blind-spot suite, open cross-corpus listening validation, and NVIDIA L4 speed/memory frontier](docs/scientific-findings.md#4-psychoacoustic-blind-spots-cross-corpus-listening-validation-and-speedmemory-frontier).

A scorer can follow its specification and still reverse a ranking. We check
the mathematical assumptions behind common uses of the score separately
from differences between the paper and the implementations.

### Mathematical expectations

Alakuijala et al. do not claim to define a mathematical metric or distance.
In psychoacoustics, perceptual dissimilarity models are **premetrics or divergences at best**.
Models of directed auditory masking need not be symmetric. Models with a just-noticeable
difference (JND) threshold can assign zero dissimilarity to distinct inputs, which violates strict
definiteness. Thresholded perceptual relations (such as Luce semiorders; Tversky 1977) can
violate the triangle inequality. Perceptual dissimilarity need not vary monotonically with
time-domain sample MSE.

We still check these properties as **downstream engineering guardrails**.
§5 of the paper proposes a differentiable version of Zimtohrli as a training loss.
Machine-learning and audio engineers may also use perceptual scores in
nearest-neighbor retrieval or symmetry-assuming benchmarks. In those settings non-symmetry,
ranking cycles, or non-monotonic error scaling silently break downstream assumptions.

The table below covers Zimtohrli’s
[per-channel dissimilarity](https://github.com/turian/verifyzimtohrli/issues/212#results-on-the-score-axioms)
$d(x,y)$, returned by `Zimtohrli::Distance`, `Pyohrli.distance`, and the
`channel_distances` of `torchzimtohrli.zimtohrli_details()`. Lower values indicate greater similarity. We mark properties that
psychoacoustic models in general need not satisfy with `ℹ️`, and genuine algorithmic and
premetric defects in the implementation with `🔴`/`⚠️`. The numerical
witnesses establish score and alignment behavior only. Listener audibility and causal
attribution to masking or perceptual thresholds remain `UNMEASURED`.

| Property | [Google’s C++ scorer and torchzimtohrli](https://github.com/turian/verifyzimtohrli/issues/212) · 48 kHz mono waveforms |
| --- | --- |
| Nonnegativity $d(x,y) \ge 0$ | 🟢 No negative scores observed. |
| Zero self-dissimilarity $d(w,w) = 0$ (nonempty 48 kHz waveforms) | 🟢 No nonzero waveform self-dissimilarity observed in [48,000 generated self-comparisons](https://github.com/turian/verifyzimtohrli/issues/212) (Google’s C++ scorer) or our receipted `470,783`-waveform bounded 128-band search scored by torchzimtohrli `0.9.3` on CUDA (with pinned Google C++ `bca3c9cd` SSE2 re-scoring the `3` top near-miss waveforms; [issue #417](https://github.com/turian/verifyzimtohrli/issues/417#issuecomment-7864232734)). On those `3` re-scored waveforms, every backend that scored each waveform returned `0x00000000` (CUDA `_cuda_fused.frontend` and pinned C++ SSE2 on `t2_L25`; pinned C++ SSE2 plus all five torchzimtohrli CPU/CUDA public checks on `coord_fused_N1128` and `coord_torch_N1128`), while interior cell `structure = 1 - 2^-24` counts differed between CUDA and pinned C++ SSE2 (peaking at `55/256` = `21.48%` on CUDA `_cuda_fused.frontend` vs `47/256` = `18.36%` recomputed on pinned C++ SSE2, below the `> 50%` threshold needed to flip the narrowed `binary32` score; consistent (`INFERRED`) with the documented frontend rounding floor in [`docs/budgets.md`](docs/budgets.md#frontend-simd-fma-and-glibc-trig-rounding-floor) and tracked in [issue #430](https://github.com/turian/verifyzimtohrli/issues/430)). |
| Empty-clip reflexivity $d(\emptyset,\emptyset) = 0$ | 🔴 Genuine premetric defect: Google’s C++ `Zimtohrli::Distance` returns `1.0` on two identical empty clips (`Distance(∅, ∅) = 1.0` at [`cpp/zimt/zimtohrli.cc:662`](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L662)); torchzimtohrli rejects empty waveforms with `ValueError`. |
| Separation $d(x,y) = 0 \Rightarrow x = y$ (small-perturbation control) | ℹ️ Not satisfied — not required of psychoacoustic models in general; downstream guardrail. A $2^{-21}$ impulse at sample 564 scored zero against silence with different analyzed features and a complete diagonal path ([quiet-impulse control](https://github.com/turian/verifyzimtohrli/issues/216)); audibility and JND status are `UNMEASURED`, though perceptual models can map sub-JND perturbations to zero. |
| Frame-skipping separation & substitution | 🔴 Genuine algorithmic defect: forward greedy DTW skipped the differing frame of a 25%-FS late impulse (audibility `UNMEASURED`; forced diagonal alignment gave `0.00311`), giving [zero dissimilarity](#distinct-waveforms-can-have-zero-dissimilarity) and letting [two recordings with zero dissimilarity both ways](#zero-dissimilarity-can-hide-opposite-rankings) rank two other recordings in opposite orders. |
| Symmetry $d(x,y) = d(y,x)$ (general model property) | ℹ️ Not satisfied — not required of psychoacoustic models in general; downstream guardrail. Models of directed auditory masking need not be symmetric; our numerical witnesses do not isolate masking as the cause. |
| Alignment tie-breaking symmetry & rank acyclicity | ⚠️ Genuine algorithmic defect: [swapping two clips](#one-float32-step-can-change-the-alignment) changed Google’s score from 0.01363 to 0.00958 via alignment tie-breaking, and [three generated clips formed a ranking cycle](#no-symmetric-score-preserves-all-three-rankings) eliminated by reversing one tie (we found none in the EARS speech sample). |
| Triangle inequality $d(x,z) \le d(x,y) + d(y,z)$ | ℹ️ Not satisfied — not required of psychoacoustic models in general; downstream guardrail. Thresholded perceptual models (Luce semiorders; Tversky 1977) can violate subadditivity; [on recorded speech](#the-triangle-inequality-fails-on-waveforms), direct dissimilarity was 0.05624 while two intermediate dissimilarities summed to 0.01856 (listener ratings `UNMEASURED`). |
| Metric or pseudometric | ℹ️ Not satisfied — not required of psychoacoustic models in general; downstream guardrail. Both require symmetry and the triangle inequality; perceptual dissimilarity models are premetrics or divergences at best. |
| Time-domain MSE monotonicity (halving every sample error) | ℹ️ Not satisfied — not required of psychoacoustic models in general; downstream guardrail. Perceptual models need not vary monotonically with time-domain MSE; [dissimilarity rose from 0.00347 to 0.01246](#halving-every-sample-error-can-worsen-the-score) on a one-second example (listener preferences `UNMEASURED`). |

**Supplied spectrograms.** We measured a different result when we supplied
the same constant matrix twice. For `x = 11589/512` in a `2 × 1` or
`2 × 128` matrix, rounding the product of two square roots produces
$d(a,a) = 2^{-24} > 0$ across pinned Google C++ `bca3c9cd`, torchzimtohrli
`0.9.3` (CPU and CUDA) and [the independent Rust verifier](tests/nsim_sqrt.rs).
Our [waveform search](https://github.com/turian/verifyzimtohrli/issues/417#issuecomment-7864232734)
left the existence of such a nonempty waveform open.

A perceptual dissimilarity model need not satisfy symmetry, strict definiteness, or the
triangle inequality, so non-metricity alone is not an upstream bug. The
[reference bugs](docs/reference-bugs.md#model-properties-and-practitioner-guardrails-not-upstream-bugs)
ledger separates those general model properties from genuine algorithmic and premetric defects.

### Discrepancies and verified rules

To explain differences in final scores, we trace how each implementation
aligns the recordings and check the tests used to validate it.

- **Test bug.** [Google’s tone test](#an-upstream-test-accepts-any-finite-score)
  overwrites the expected dissimilarity score with the measured value. Any finite score passes.
- **Unspecified behavior.** The [paper leaves alignment ties open](docs/publication/specification.md#comparison-and-output).
  In five test cases, reversing Google’s tie-breaking rule
  [exchanged the scores for the two input orders](#argument-order-can-change-the-score).
- **Implementation differences.** An earlier development wheel of torchzimtohrli
  matched Google’s rankings on [210 ODAQ stereo trials](docs/odaq.md#what-we-measure).
  These trials were exposed to upstream tuning, so we use them for numerical parity and
  claim nothing about generalization to unseen audio.
  Of 420 channel alignments, [one on CPU and two on an A100 differed](#identical-rankings-can-hide-different-alignments)
  from paths recomputed from Google’s rescaled features. Updated rotations
  removed the three path differences on those trials.
- **Verified rule.** We [proved in Lean](docs/lean.md) that the alignment
  model selects a unique path on every nonempty finite rectangular grid of
  ranked costs. The path ends as soon as either recording reaches its last frame.

### Known limitations of torchzimtohrli

- **Rounding can change the alignment.** On [one 5,640-sample pair](https://github.com/turian/torchzimtohrli/issues/180),
  an earlier CPU build returned 0.00958 where Google returned 0.01363.
  The [corrected build](https://github.com/turian/torchzimtohrli/issues/180#issuecomment-7759490940) reproduced Google’s score in each direction.
- **Backpropagation has a length limit.** From 0.9.7, ordinary reverse mode accepts
  [at most 960,000 samples per input tensor](https://github.com/turian/torchzimtohrli/blob/main/docs/api.md#errors-and-development-limits),
  or ten seconds of one stereo pair. Derivatives that PyTorch records operation by
  operation, such as `torch.func` and `create_graph=True`, stop at 16,384. In a
  non-reentrant checkpoint, 0.9.9 and 0.9.10 accept 960,000 on CPU with PyTorch 2.12 or later, with
  [some exceptions](https://github.com/turian/torchzimtohrli/blob/main/docs/api.md#errors-and-development-limits).
  Through 0.9.6 every gradient stopped at 16,384.
  [Two 1,137-sample gradient checks](https://github.com/turian/torchzimtohrli/issues/8#issuecomment-7730292674)
  remain unresolved in float32 on CPU and an L4. Binary64 differences on the same
  alignment path [agree with both gradients](https://github.com/turian/torchzimtohrli/blob/main/docs/backward.md).
- **Google’s CPU scorer can be faster.** For [one generated eight-second stereo pair](https://github.com/turian/torchzimtohrli/issues/11#issuecomment-7734305783),
  one Google CPU worker took 0.254 s and our L4 took 0.967 s. Four CPU
  workers also beat the L4 at 14 and 16 pairs. The L4 was faster at 32.
- **Version 0.9.5 has known faults.** We measured four on the published CPU wheel.
  0.9.6 has fixes for each. We have not measured them on CUDA.
  - On [three constructed pairs](docs/reference-bugs.md#equal-alignment-costs-rounded-differently-by-position)
    with AVX2 or AVX-512, the score differs from Google’s by up to 0.00148 because
    equal alignment costs round differently.
  - A program made with [`torch.jit.trace`](docs/reference-bugs.md#torchjittrace-drops-torchzimtohrlis-input-checks)
    accepts invalid audio without an error. It returns NaN for NaN or infinite samples
    and a finite score for out-of-range ones.
  - A metric with `sync_on_compute=False` can return [a stale mean](docs/reference-bugs.md#torchzimtohrli-returns-a-cached-mean-after-a-manual-sync)
    after a manual `sync()`. Separately, Ctrl-C during `reset()` or `unsync()` can leave a sum
    and count that do not match, so later means are wrong.
  - Second derivatives taken as [`jvp` of `jvp`](docs/reference-bugs.md#torchzimtohrli-loses-second-derivatives-of-forward-mode)
    are wrong. This fault leaves scores and first derivatives right.

  This list is partial. From its source we also expect 0.9.5 to
  [merge differently configured metrics in one collection](docs/reference-bugs.md#torchzimtohrli-merges-differently-configured-metrics-in-one-collection),
  which we measured on 0.9.4.
- **Version 0.9.6 can return different CUDA gradient bits for identical calls.** We
  measured this [on an L40S and an A10G](docs/reference-bugs.md#torchzimtohrli-gives-identical-cuda-gradient-calls-different-bits).
  Values differed by at most 5 × 10⁻⁷ of the largest gradient, and scores repeated exactly.
  0.9.7 has the fix.
- **Version 0.9.7 has known faults too.** We measured each on the published wheel, and
  0.9.9 and later have the fixes.
  - On CUDA, scoring plain waveforms inside `torch.func` transforms
    [raises an error](docs/reference-bugs.md#torchzimtohrli-cannot-score-plain-cuda-tensors-inside-torchfunc-transforms).
    Inside `functionalize` it [ends all CUDA work in the process](docs/reference-bugs.md#torchzimtohrli-hands-a-cuda-kernel-a-null-pointer-inside-functionalize).
  - A metric [copied inside `functionalize`](docs/reference-bugs.md#a-metric-copied-inside-functionalize-holds-arbitrary-totals)
    silently holds arbitrary totals, and a metric [accepts a damaged state](docs/reference-bugs.md#torchzimtohrli-accepts-a-running-sum-above-1-per-example)
    whose mean distance exceeds 1.
  - If only the recomputation of a checkpoint runs an extra score, a gradient can be
    [silently wrong](docs/reference-bugs.md#torchzimtohrli-accepts-an-extra-score-in-a-checkpoints-recomputation).
    On PyTorch 2.12 or later, 0.9.9 and 0.9.10 catch most such programs, not all. On older PyTorch they catch none.

**Release evidence.** We track release-wheel qualification, including
[alignment](#one-float32-step-can-change-the-alignment) and [ODAQ compatibility](docs/odaq.md),
from the [0.9.0 qualification record](https://github.com/turian/verifyzimtohrli/issues/9)
through the [0.9.10 installed wheel](https://github.com/turian/verifyzimtohrli/issues/9#issuecomment-8168888736).
We [reinstalled 0.9.10 from PyPI](https://github.com/turian/torchzimtohrli/issues/12#issuecomment-8170103936)
and ran its tensor and WAV examples on Linux.
We have not qualified any 1.0.0 files. The product’s
[support matrix](https://github.com/turian/torchzimtohrli/blob/main/docs/support-matrix.md)
lists each interpreter, Torch version and GPU with the check it passed.
The [migration guide](https://github.com/turian/torchzimtohrli/blob/v0.9.4/COMPATIBILITY.md) covers the removal of the reference-first functions.
For the [triangle counterexample](https://github.com/turian/verifyzimtohrli/issues/215),
we proved [the result for supplied features](docs/lean.md) under explicit
scalar assumptions. Waveform reachability remains outside the proof.

[Zimtohrli 0.9.4 technical report (draft)](docs/report/report.md) · [Scientific findings](docs/scientific-findings.md) · [Evidence](#evidence) · [What we have tested](#what-we-have-tested) · [Use the verifier](#use-the-verifier)

## Evidence

We [tested the metric axioms](https://github.com/turian/verifyzimtohrli/issues/212#results-on-the-score-axioms)
on equal-length mono waveforms at 48 kHz using [Google’s C++ scorer](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L659-L670)
and a development wheel of torchzimtohrli. We found no requirement in the
[paper](https://arxiv.org/abs/2509.26133v1) that the score satisfy the
[metric axioms](https://mathworld.wolfram.com/Metric.html). We can test
proposed changes against the counterexamples below and check for regressions
across [210 ODAQ stereo trials](docs/odaq.md#what-we-measure)
([ODAQ dataset](https://zenodo.org/records/10405774)).

### Distinct waveforms can have zero dissimilarity

Google’s C++ scorer and torchzimtohrli on CPU and CUDA [assigned zero
dissimilarity to two waveforms that differed by one late impulse](https://github.com/turian/verifyzimtohrli/issues/187#issuecomment-7749223502)
(a 25%-FS pulse at sample 8,491; audibility `UNMEASURED`).
Alignment skipped the only differing frame. Forcing frames at matching
times to align gave a dissimilarity score of 0.0031 in C++. In a separate
[quiet-impulse control](https://github.com/turian/verifyzimtohrli/issues/216),
2,287 zeros compared with a single $2^{-21}$ impulse at sample 564 also scored
zero on Google with different analyzed features and a complete diagonal path
(demonstrating a non-alignment zero score; audibility and JND status are `UNMEASURED`).

### Zero dissimilarity can hide opposite rankings

[Google’s scorer and torchzimtohrli on CPU](https://github.com/turian/verifyzimtohrli/issues/219)
agreed on all 16 comparisons of four generated recordings. A and B scored
zero against each other in both directions. Yet A was closer to C than to D,
and B was closer to D than to C. The rankings also reversed when we exchanged
the argument roles.

Google’s alignment skipped the frame where A and B differed. The resulting
similarity rounded to one. Forcing frames at matching times to align gave
a dissimilarity score of 0.00311 between A and B. Both then ranked D closer.

### The triangle inequality fails on waveforms

We took [three excerpts from separate recordings of one speaker](https://github.com/turian/verifyzimtohrli/issues/214)
in [EARS](https://github.com/facebookresearch/ears_dataset)
([Richter et al., 2024](https://arxiv.org/abs/2406.06185)).
For 9,024 samples per excerpt, the direct dissimilarity score was **0.05624**.
The two intermediate dissimilarity scores via the third excerpt summed to **0.01856**.
Google’s scorer and the same torchzimtohrli wheel on CPU and A100 agreed
exactly on all nine scores for this example.

The three dissimilarity scores were symmetric, so averaging directions left them unchanged.
They also fail the [squared Euclidean distance test](https://github.com/turian/verifyzimtohrli/issues/212#squared-euclidean-representation).
For a matrix $D$ of squared Euclidean distances, vᵀDv must be nonpositive
whenever the entries of $v$ sum to zero. We obtained +0.03823 for $v = (1,-2,1)$.

We also checked 195,054 ordered triples of distinct recordings
(non-independent overlapping triples from 59 clips of one speaker) at each of
two lengths. Google’s scorer and the A100 each produced 2,324 violations at
9,024 samples and 34 at 48,000 samples. We observed no asymmetry in either
speech matrix. These counts describe the recordings we tested.

On [seven generated waveforms](https://github.com/turian/verifyzimtohrli/pull/213),
the [installed CPU wheel matched all 49 Google scores](https://github.com/turian/verifyzimtohrli/issues/212#results-on-the-score-axioms).
We [checked every ordered triple in Rust](https://github.com/turian/verifyzimtohrli/actions/runs/49693474771/job/153072784059).
Of 343 ordered triples, 42 violated the inequality. Twelve had three positive sides.

In one example, $d(x,y) = d(y,z) = 0$ and $d(x,z) \approx 0.000246$.
This rules out a [pseudometric](https://github.com/turian/verifyzimtohrli/issues/212#results-on-the-score-axioms).
Any transformation that keeps zero at zero and positive dissimilarities positive
preserves this violation.

In a shorter family of 1,128-sample waveforms, all 364 strictly increasing
triples of gains violated the inequality on Google, Torch CPU and A100.
For one such triple, [forcing the frames to align by time](https://github.com/turian/verifyzimtohrli/issues/212#generated-waveform-checks)
left Google’s scores unchanged.

### No symmetric score preserves all three rankings

On [three generated waveforms](https://github.com/turian/verifyzimtohrli/issues/220),
Google’s scorer and torchzimtohrli on CPU produced a strict cycle.
A ranked B closer than C. B ranked C closer than A. C ranked A closer than B.
A symmetric score would have to satisfy $d(A,B) < d(A,C) < d(B,C) < d(A,B)$.
Reversing a single alignment tie removed the cycle.

In [59 recordings of one EARS speaker](https://github.com/turian/verifyzimtohrli/issues/214),
we found no cycles among 32,509 unordered triples (non-independent overlapping
triples from 59 clips of one speaker) at 9,024 or 48,000 samples with
Google’s scorer. For comparison, [torch2fmodel found 322 cycles](https://github.com/turian/verify2fmodel/issues/165#recorded-speech)
on one-second PCM16 excerpts from those recordings.

The triangle violation also rules out a directed metric, and distinct clips with
zero dissimilarity rule out a strict divergence (which vanishes only on identical
inputs). Perceptual models are not required to satisfy metric or strict-divergence
axioms, though violations remain hazardous for downstream pipelines that assume them.

We [checked two implications in Lean](https://github.com/turian/verifyzimtohrli/blob/8dfa7eeef616025d033af3d5f5e14b42cdeb5bb1/VerifyZimtohrli.lean#L10-L39).
The directed triangle inequality makes clips with zero dissimilarity in both directions
interchangeable in either argument. A strict ranking cycle rules out every
symmetric score that preserves those rankings. These proofs concern abstract
functions. The waveform results are empirical. [Lean Comparator and independent
kernels accepted both proofs](https://github.com/turian/verifyzimtohrli/actions/runs/49709196641).

### Halving every sample error can worsen the score

On [one second of generated audio](https://github.com/turian/verifyzimtohrli/issues/221), halving every
sample error reduced mean squared error by 75%. Google’s dissimilarity rose
from 0.00347 to 0.01246. On the same samples, [torch2fmodel 0.9.0 quality](https://github.com/turian/verify2fmodel/issues/166)
fell from 52.66 to 43.46.
Forcing Google’s scorer to align frames at matching times gave the same result.
We did not test listener preferences.

### A triangle violation without floating-point rounding

For three [supplied feature sequences](https://github.com/turian/verifyzimtohrli/issues/215),
we derived a lower bound of $1/200$ on the triangle violation in the
real-valued similarity equations. Rust checked the rational arithmetic.
The derivation is by hand. Whether waveforms can produce those exact features
remains open.

### Argument order can change the score

Swapping [five generated waveform pairs](https://github.com/turian/verifyzimtohrli/issues/216)
changed the score on Google’s reference implementation and on an A100.
Four pairs also gave different scores when swapped on CPU. When two moves
tied, Google’s alignment code advanced the first argument. Reversing that
choice exchanged the two scores in every case. We also observed asymmetry
with [synthetic auditory features](https://github.com/turian/verifyzimtohrli/issues/182#issuecomment-7749224202).

### One float32 step can change the alignment

The [5,640-sample pair](https://github.com/turian/torchzimtohrli/issues/180)
exposed a separate compatibility issue. Google’s scorer and torchzimtohrli on
an A100 returned 0.01363 in one order and 0.00958 in the other. The same
wheel on CPU returned 0.00958 both ways.

One CPU feature peak differed from Google’s by one float32 step. Replacing
only that value in a diagnostic replay changed the alignment and restored
0.01363. Reverting the substitution restored 0.00958. After we corrected phase arithmetic
and square-root rounding, we [tested five waveform pairs](https://github.com/turian/torchzimtohrli/issues/180#issuecomment-7759490940)
on CPU and A100. The scores and paths matched Google’s in both directions.

### Identical rankings can hide different alignments

Across [210 ODAQ stereo trials](https://github.com/turian/verifyzimtohrli/issues/199#issuecomment-7749713438),
an earlier development wheel of torchzimtohrli preserved every stereo rank. Of 420
channel paths, one on CPU and two on an NVIDIA A100 differed from paths we
recomputed from Google’s rescaled features. We
[traced all three discrepancies](https://github.com/turian/verifyzimtohrli/issues/199#issuecomment-7749713438)
to the filterbank. Computing filter rotations at higher precision
[eliminated those differences](https://github.com/turian/torchzimtohrli/pull/169)
on this set.

### Whole-signal and streaming analysis can disagree

[Google documents identical output](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L241-L259)
when analyzing a recording all at once or in chunks. From the
[frame count calculation](docs/profiles.md#clock-and-tail-probes), we predicted
and [confirmed two exceptions](https://github.com/turian/verifyzimtohrli/issues/150#issuecomment-7743245580)
in C++. Whole-signal analysis omitted the last frame at 16,777,309 samples and
added a zero-filled frame at 25,233,924 samples. In both cases,
[one mode gave zero and the other a small positive dissimilarity score](https://github.com/turian/verifyzimtohrli/issues/217).
Both recordings exceed the current torchzimtohrli length limit.

### Stereo scores depend on how channels are combined

The [paper](https://arxiv.org/pdf/2509.26133v1#page=3) describes an L2 option,
Google’s CLI uses root mean square, and
[one downstream application](docs/source-audit.md#what-the-application-calls)
takes the arithmetic mean. For channel scores of 0.3 and 0.4, these give 0.5,
about 0.354 and 0.35 respectively. We [prove the general identities](PaperChannels.lean)
and [test the ordering with 3 and 4 in the Rust reader](src/bin/odaq.rs). For stereo,
L2 and RMS differ by a constant factor, so rank comparisons alone can miss the
difference.

### Reference versions process different numbers of samples

The [challenge-era and newer Google sources](docs/source-audit.md#distinguishing-the-builds)
use different rules for frame spacing and the end of a recording. For eight
seconds at 48 kHz, both allocate 681 frames. The source code predicts 383,403
filter updates in the older version and 384,000 in the newer one.

### Gradient agreement depends on the input

With alignment fixed,
[one 96-sample directional derivative](https://github.com/turian/torchzimtohrli/blob/main/docs/backward.md)
agreed with finite differences on CPU and an NVIDIA L4. Two checks on a
1,137-sample pair remain unresolved in float32. Binary64 differences on the same
alignment path [agree with both gradients](https://github.com/turian/torchzimtohrli/blob/main/docs/backward.md).
On the published 0.9.10 wheel, on CPU,
[three longer directions agree](docs/gradient.md#checking-an-installed-wheel)
at 2,820 and 5,640 samples. Two of them do not notice when we detach the
loudness scale. These checks do not establish whether the
score is useful as a training objective.

### A shared offset can change the score

Adding the same constant to both signals left their samplewise difference
unchanged. On a
[short synthetic CPU test](https://github.com/turian/verifyzimtohrli/issues/157#issuecomment-7743843445),
a shared offset of 40.5 PCM16 counts raised the torchzimtohrli score by about
47%. A perceptual model can depend on the level of both signals. We have no
listener ratings for this example.

### A single sample can be indistinguishable from silence

We tested
[one-sample clips](https://github.com/turian/verifyzimtohrli/issues/184#issuecomment-7749245353)
with amplitudes −1, 0, 0.5 and 1. Google’s C++ implementation and torchzimtohrli
on CPU and CUDA produced identical features for all four. Every clip scored zero
against silence.

### An upstream test accepts any finite score

[Google’s tone test](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/pyohrli_test.py#L43-L66)
overwrites the expected dissimilarity score with the measured value and subtracts it from
itself. Any finite result passes, so we exclude this test from our evidence for
numerical agreement.

## What we have tested

We organize all verification claims into the
[five-level evidence matrix](docs/omnibus.md#five-level-evidence-matrix)
(mathematical proofs, refinement and extraction, floating-point fidelity,
installed artifact identity, and perceptual and training usefulness) so a
result at one level is never overstated as evidence at another.

In a [development replay](https://github.com/turian/verifyzimtohrli/issues/199#issuecomment-7749713438)
with the [updated rotations](https://github.com/turian/torchzimtohrli/pull/169),
we recorded the 420 paths that Torch passed to its similarity calculation on
each device. Each matched the path we recomputed from Google’s rescaled features
on the same worker. Against that static SSE2 build, 60 CPU and 67 A100 channel
dissimilarity scores differed. The maximum absolute difference was 5.96 × 10⁻⁸ on each
device. Stereo ranks were unchanged. We [registered limits](docs/budgets.md)
for the later 0.9.4 ODAQ comparison.

| Profile | Test and result | Qualification limit |
| --- | --- | --- |
| Original forward on CPU | We replayed pinned Google C++ and the historical challenge wheel in isolated CPython 3.13.9 processes on hosted Ubuntu 24.04. [Native job](https://github.com/turian/verifyzimtohrli/actions/runs/49514288377/job/152436770534) | The challenge wheel is a proxy for the historical submission. |
| Earlier Torch wheel on CPU | Against Google, 87 of 420 channel dissimilarity scores differed over 210 full stereo ODAQ trials. The largest absolute difference was 8.34465 × 10⁻⁷ (rounded). [Paired CPU receipt](https://github.com/turian/verifyzimtohrli/issues/6#issuecomment-7728879522) | We cannot use this development result to set tolerances or qualify the release wheel. |
| Earlier synthetic CUDA check | On one NVIDIA L4, float32, all 28 synthetic channel paths matched CPU and 18 raw dissimilarity scores differed, with a maximum difference of 2.98023 × 10⁻⁷ (rounded). [CUDA 13.0 and Torch 2.14.1 receipt](https://github.com/turian/torchzimtohrli/issues/22#issuecomment-7727599518) | These controls contribute zero real benchmark pairs. |
| Development Torch backward on CPU and L4 | A 96-sample directional derivative agreed with finite differences on both devices. Both 1,137-sample directions remained unresolved on each in float32. Binary64 differences on the same alignment path [agree with both](https://github.com/turian/torchzimtohrli/blob/main/docs/backward.md). [Case, environment and step results](https://github.com/turian/torchzimtohrli/issues/8#issuecomment-7730292674) | We [check the 0.9.10 wheel on CPU separately](docs/gradient.md#checking-an-installed-wheel). Training utility is unmeasured. |
| Rust and Lean | We compared complete routes on 689 grids. We check the extracted Rust forward walk against its Lean specification ([what the proof covers](docs/extraction.md)). [Grid replay](https://github.com/turian/verifyzimtohrli/issues/10#issuecomment-7729415397) · [Earlier extraction run, one step only](https://github.com/turian/verifyzimtohrli/actions/runs/49514288474) | The proof covers the walk over ordered integer keys for the costs. Floating-point front ends and framework gradients remain outside it. |
| Exact release wheel, CPU and CUDA | On the [0.9.10 wheel](https://github.com/turian/verifyzimtohrli/issues/9#issuecomment-8168888736), CPU and A100 CUDA scores differed from Google’s by at most 2⁻²⁴ per channel and 3.09 × 10⁻⁸ in stereo RMS over 210 ODAQ trials. No rank changed, and no tie appeared or split. In the [0.9.4 replay](https://github.com/turian/verifyzimtohrli/issues/9#issuecomment-7878203306), changing one channel by 2⁻¹⁰ broke agreement. | These trials concern the exposed ODAQ set. We report [short-window gradients](docs/gradient.md) separately. |

For speed comparisons, see the
[L4 GPU and 8-vCPU speed/memory frontier](docs/scientific-findings.md#speed-memory-and-operational-caps-48-khz-mono-modal-l4--8-vcpu-measured),
[Torch timings](https://github.com/turian/torchzimtohrli#how-fast-is-scoring)
and [Google CPU measurements](docs/profiling.md). We report timings on generated
inputs separately from the listening study.

| Google C++ work at 48 kHz | Portable x86-64 | Built for the host | Source |
| --- | ---: | ---: | --- |
| One 2 s mono pair, C++, one logical CPU | 27.8 ms | | [Method and hardware](docs/profiling.md#the-same-workload-on-one-logical-cpu) |
| One 10 s mono pair, via Python | 0.305 s | 0.166 s | [Commands](docs/profiling.md#replay-one-build-at-a-time) |
| One 10 s stereo pair, via Python | 0.603 s | 0.336 s | [Commands](docs/profiling.md#replay-one-build-at-a-time) |
| 14 stereo pairs of 8 s, one worker | | 3.645 s | [Receipt](https://github.com/turian/torchzimtohrli/issues/89#issuecomment-7731459786) |
| 14 stereo pairs of 8 s, four workers | | 1.098 s | [Receipt](https://github.com/turian/torchzimtohrli/issues/89#issuecomment-7731459786) |

The paper reports 1.01 s for 10 s via Python on an i9-9900K, with build and
channel count unstated. Our hosts were virtual machines, so compare rows from
one environment and not across processors.

## Why intermediate alignments matter

Google’s [alignment code](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L567-L618)
fills a cost matrix, then walks forward from the origin. It considers the
diagonal first, keeps the first candidate on a tie and stops when it reaches
either edge. A conventional reverse traceback need not choose the same frames.

That gives us a concrete
[alignment check](https://github.com/turian/verifyzimtohrli/issues/7). We can
compare the input representations, costs, ordered frame pairs and local
similarity windows before comparing the final dissimilarity score. Agreement on one output
alone leaves these decisions unchecked.

| Source | What we check |
| --- | --- |
| [The papers](https://arxiv.org/pdf/2509.26133) (`arXiv:2509.26133v1`, §3; [*JASA Express Letters* 6(10), 105205](https://doi.org/10.1121/10.0046909)) | Explicit equations, assumptions and conventions ([frozen specification](docs/publication/specification.md) covers `arXiv:2509.26133v1`; Eqs. 3–4 of the Oct 2026 journal article are tracked in [#367](https://github.com/turian/verifyzimtohrli/issues/367)). |
| [Google’s pinned C++ source](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc) | The operations and decisions that produce a raw dissimilarity score (`Zimtohrli::Distance`). |
| [The application’s two builds (private source)](https://github.com/turian-2027/audio-factors/blob/6de41a16d526a97936abeb8dee538215abd675c3/metric_environments/zimtohrli/build_runtime.py) | Agreement between the challenge-era wheel and the pinned Google build. |
| [torchzimtohrli](https://github.com/turian/torchzimtohrli) | CPU and CUDA scores on [ODAQ](docs/odaq.md), alignment paths and short-window gradients. |

We froze the [publication reading](docs/publication/specification.md) and
[predictions](docs/publication/predictions.md) independently of the
[source audit](docs/source-audit.md). We retain the
[second reading and qualifications](docs/publication/review.md). Our
[profile ledger](docs/profiles.md) marks which differences we predict from
source. We track the original
[Music Source Restoration Challenge scoring recipe](https://github.com/turian/verifyzimtohrli/issues/26)
separately. The historical wheel remains a proxy.

We use Rust to [compare portable observations](docs/comparison.md) and Lean to
[check progress, tie order and first-edge stopping](docs/lean.md). For 0.9.0 we
require the same retained wheel on CPU and CUDA for
[Google’s full ODAQ benchmark](docs/odaq.md). For each of 210 full-length
trial–file pairs we average 26 original and 16 Ball State University ratings. We
compare 420 channel dissimilarity scores per device before stereo RMS. The 194 distinct
ordered PCM pairs cover 22 previously evaluated references. We defer
[independent confirmation on unseen sources](docs/holdout.md) until after 0.9.0.

We use the [129 synthetic pairs](docs/synthetic.md) only as diagnostic controls.
They contribute zero benchmark pairs. An
[isolated adapter](adapters/reference/README.md) stages two native builds and
checks the inputs and loaded libraries. Our first candidate is the
[torchzimtohrli](https://github.com/turian/torchzimtohrli) wheel, whose
[qualification record](https://github.com/turian/verifyzimtohrli/issues/9) will
bind the tested artifact to frozen independent observations. The suite will
accept portable results from other implementations as well. A theorem about a
discrete walker does not verify a PyTorch or CUDA implementation. Numerical
agreement and local derivatives establish no claim about listener preference or
training effectiveness.

## Use the verifier

For audio scoring, use [torchzimtohrli](https://github.com/turian/torchzimtohrli#score-a-batch).

### Rust

With Git and Rust 1.100.1, we can check the [synthetic inputs](docs/synthetic.md)
from a clean directory without a local checkout. The command names no `--tag` or
`--rev`, so it builds the default branch, `main`.

```sh
cargo install --locked --git https://github.com/turian/verifyzimtohrli.git --bin synthetic verifyzimtohrli
synthetic check
```

We expect `129 distinct synthetic inputs verified, scores UNMEASURED`.
To see how equal scores can hide different paths, [replay a tie](docs/comparison.md#replay-a-tie).

### Lean

To use the proofs, [import the Lean model with Lake](docs/lean.md#use-the-model-in-another-project).
The [Lean guide](docs/lean.md) documents the alignment theorems and extracted
Rust walk.

### Maintainer checks

Readers can inspect [hosted checks](https://github.com/turian/verifyzimtohrli/actions).
Maintainers use [`make verify`](docs/omnibus.md#working-in-this-checkout) with
`bakery`, `gh` and GitHub access. A passing suite leaves wheel qualification open.
For a local audit we can
[read the paper, reference and verifier together](docs/omnibus.md#read-the-sources-together).

[Zimtohrli 0.9.4 technical report (draft)](docs/report/report.md) · [Research guide](docs/omnibus.md) · [Scientific findings](docs/scientific-findings.md) · [Reference bugs](docs/reference-bugs.md) · [All issues](https://github.com/turian/verifyzimtohrli/issues) · [PyTorch roadmap](https://github.com/turian/torchzimtohrli/issues/1)

## Citation and license

We cite the [verification suite](CITATION.cff) separately from the scorer we evaluate.
For an exact revision, run `make cite`
from the clean checkout used in the study.

<!-- citation:start -->
```bibtex
@software{turian_verifyzimtohrli,
  author = {Turian, Joseph},
  title = {{verifyzimtohrli}},
  version = {0.9.10},
  year = {2026},
  url = {https://github.com/turian/verifyzimtohrli}
}
```
<!-- citation:end -->

We license our original code under [Apache-2.0](LICENSE). See
[third-party notices](THIRD_PARTY_NOTICES.md) for the algorithms we adapted.
