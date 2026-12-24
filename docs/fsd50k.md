# Can we replay scores on real audio that we are allowed to use?

The [ODAQ study](odaq.md) includes noncommercial sources. We ask whether
freely licensed recordings can exercise the same CPU and CUDA comparison
with pinned Google, and what they cannot replace.

## Which clips do we use?

We take 32 recordings from the evaluation split of
[FSD50K](https://zenodo.org/records/4060432) (Fonseca et al.), 16 under CC0
and 16 under CC BY. The [manifest](../fixtures/fsd50k/subset.json) lists each
title, uploader, Freesound page, licence, size and SHA-256. It is the
attribution we owe for the CC BY clips. We store no audio in this repository.

We fetch the bytes from the Hugging Face copy `Fhrozen/FSD50k` at revision
`ccf1acaff12f3f4a4c10052dddafbb6d22152c9b`. Its
`eval_clips_info_FSD50K.json` has the SHA-256
`ced921d00c4f7ace86b92c259689a1a40a8452808e93235021165ad2d8b77e6c`,
which audio-factors recorded for the publisher's file from Zenodo. The WAV
digests come from the Hub's file listing at the same revision.

We order clip IDs by SHA-256 of `vzim-fsd50k-v1:<id>` and take the first 16
of each licence that last 2 to 10 seconds, with a new uploader each time. We
exclude CC BY-NC and Sampling+. On 2026-12-24 each chosen clip's Freesound
page showed CC0 or CC BY. The dataset metadata records CC BY 3.0. Ten of
those pages now show 4.0. We record both.

## What does the replay compare?

We resample each clip from 44.1 to 48 kHz with SciPy 1.18.1
`resample_poly(160, 147)` in binary64, clip to [-1, 1] and narrow to
binary32. The resampler overshot the range in six clips. We then make five
estimates: white noise 40 dB below the clip's RMS, an 8 kHz low-pass
(255 taps), rounding to 8 bits, half gain and an unchanged copy. Every scorer
receives the same bytes, so the comparison does not depend on the resampler.

## What did the development run show?

We ran torchzimtohrli `1bd586ce78f0285c172bca566b1aa8a70c2870f9` on one Modal
L4 with PyTorch 2.14.1+cu130 and an AVX512 CPU, against Google `bca3c9cd`
built as in [the CUDA audit](https://github.com/turian/torchzimtohrli/blob/1bd586ce78f0285c172bca566b1aa8a70c2870f9/tools/cuda_audit.py).
This is a diagnostic on a source checkout. It qualifies no wheel. The
rented-box script is not yet committed, so these numbers cannot be replayed
from this repository alone.

| Torch path | Audio | Pairs | Unequal to Google | Largest difference | Changed orders within a clip |
| --- | --- | ---: | ---: | ---: | ---: |
| fused CUDA | full clips | 160 | 21 | $2^{-24}$ | 0 of 320 |
| CPU | 1 s windows | 160 | 28 | $2^{-24}$ | 0 of 320 |
| fused CUDA | 1 s windows | 160 | 28 | $2^{-24}$ | 0 of 320 |
| eager CUDA | 1 s windows, two clips | 10 | 1 | $2^{-24}$ | 0 of 20 |

The windows are the loudest second of each clip. On the windows, both CUDA paths returned the CPU's bits on every pair they
scored. Google repeated its own score on all 320 pairs. We did not run
full-length clips through the CPU or eager CUDA paths, because they were too
slow for the run.

As a planted mistake we gave Torch the estimate scaled by 0.99. The score
left the $2^{-24}$ band in 126 of 128 full-clip comparisons and 117 of 128
window comparisons. We did not expect every pair to move.

### Gradients

Google's implementation has no gradient. We compare Torch's CUDA gradient with
its CPU gradient, and compare both with a central difference of Google's score
along the CPU gradient. We use the loudest 16,384 samples of each clip, the
public limit for gradients, with the noise and low-pass estimates.

All gradients were finite. Over 64 cases the default CUDA gradient differed
from the CPU gradient by at most $1.1\times 10^{-5}$ of the CPU gradient's
largest entry. Eager CUDA, in four cases, differed by at most
$1.7\times 10^{-6}$.

With a step of $2^{-16}$, Google's central difference had the sign of the
analytic slope in all 56 cases that stayed inside [-1, 1]. The median relative
error was 0.36%, 52 were within 10% and the worst was 55%. With a step of
$2^{-12}$, signs agreed in 52 of 54 cases and only 31 were within 10%. We
have not fixed the alignment branch or set a threshold, so we read this as a
direction check and not as a [gradient verdict](gradient.md).

## What can this replace in ODAQ?

FSD50K has **no listening ratings**. It can stand in for ODAQ audio when we
ask whether Torch and Google agree on scores, on the order of degradations of
one clip, and across CPU and CUDA. It cannot reproduce Google's Spearman
correlation with listeners, the [210 rated trials](odaq.md#what-we-measure) or
any claim about perception. Its clips are mono, so it does not exercise the
stereo channel fold. Our degradations are not codecs or separators, and they
do not count toward the [independent confirmation](holdout.md), which forbids
generated pairs.

## What remains?

1. Move the observer into torchzimtohrli's `tools/verification`, giving it
   inputs only, and keep the manifest checks, budgets and verdicts in a Rust
   reader here with a planted-mistake control.
2. Run the exact release wheel under a registered
   [comparison policy](budgets.md).
3. Add full-length CPU scores on a CPU worker.
