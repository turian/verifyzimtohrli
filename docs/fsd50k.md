# Can we replay scores on real audio that we are allowed to use?

The [ODAQ study](odaq.md) includes noncommercial sources. We ask whether
freely licensed recordings can exercise the same CPU and CUDA comparison
with pinned Google, and what they cannot replace.

## Which clips do we use?

We take 32 recordings from the evaluation split of
[FSD50K](https://zenodo.org/records/4060432) (Fonseca et al.), 16 under CC0
and 16 under CC BY. The [manifest](../fixtures/fsd50k/subset.json) lists each
title, uploader, Freesound page, licence, size and SHA-256. We store no audio
in this repository.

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

## Whom do we credit?

Each CC BY clip is by the uploader named beside it in the manifest, under the
licence linked there. FSD50K as a whole is by Eduardo Fonseca, Xavier Favory,
Jordi Pons, Frederic Font and Xavier Serra and is released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), as stated in its
`LICENSE-DATASET` (SHA-256
`ebee1f320405cc09abfcc3c77e14fbc3adb9734d53f2ef5274d35eddcbb476f1` for the
copy at the revision above). We cite
[FSD50K: An Open Dataset of Human-Labeled Sound Events](https://arxiv.org/abs/2010.00475),
IEEE/ACM Transactions on Audio, Speech, and Language Processing 30 (2022),
829–852, and the [dataset record](https://doi.org/10.5281/zenodo.4060432).

Our manifest is a **modified subset**. We selected 32 clips, kept their
titles, uploaders and licences, and added sizes, digests, page addresses and
the licences shown on those pages. On the workers we resample and degrade the
audio as described below. The authors and uploaders do not endorse this work.

## What does the replay compare?

The [observer](https://github.com/turian/torchzimtohrli/blob/9fefc54e3e0735d5f74c01d11996426c9546bd62/tools/verification/observe_fsd50k.py)
resamples each clip from 44.1 to 48 kHz with SciPy 1.18.1
`resample_poly(160, 147)` in binary64, clips to [-1, 1] and narrows to
binary32. The resampler overshot the range in six clips. From that reference
$x$ it makes five estimates, each clipped to [-1, 1] and narrowed to
binary32:

- white noise of standard deviation $0.01\,\mathrm{RMS}(x)$, drawn by NumPy
  2.5.5 `default_rng(<Freesound id>).standard_normal` (PCG64)
- `fftconvolve(x, firwin(255, 8000, fs=48000), mode="same")`, an 8 kHz
  low-pass with the default Hamming window
- `round(128 x) / 128`, ties to even
- $0.5x$
- an unchanged copy

Google and Torch receive the same bytes. Each row records the reference and
estimate SHA-256.

## What did the development run show?

We ran the observer at torchzimtohrli `9fefc54e3e0735d5f74c01d11996426c9546bd62`
on two Modal L4 sandboxes, 16 clips each, with PyTorch 2.14.1+cu130 and an
AVX512 CPU, against Google `bca3c9cd`. This is a diagnostic on a source
checkout. It qualifies no wheel.

| Torch path | Audio | Pairs | Unequal to Google | Largest difference | Changed orders within a clip |
| --- | --- | ---: | ---: | ---: | ---: |
| fused CUDA | full clips | 160 | 21 | $2^{-24}$ | 0 of 320 |
| CPU | loudest 1 s | 160 | 28 | $2^{-24}$ | 0 of 320 |
| fused CUDA | loudest 1 s | 160 | 28 | $2^{-24}$ | 0 of 320 |
| eager CUDA | loudest 1 s, first two clips | 10 | 1 | $2^{-24}$ | 0 of 20 |

On the windows, both CUDA paths returned the CPU's bits on every pair they
scored. Google repeated its own score on all 320 pairs. We did not run
full-length clips through the CPU or eager CUDA paths, which were too slow.

As a planted wrong input we gave Torch the estimate scaled by 0.99. The score
left the $2^{-24}$ band in 126 of 128 full-clip comparisons and 117 of 128
window comparisons. We did not expect every pair to move.

### Gradients

Google's implementation has no gradient. We compare Torch's CUDA gradient with
its CPU gradient, and compare the CPU gradient with a central difference of
Google's score along it. We use the loudest 16,384 samples of each clip, the
public limit for gradients, with the noise and low-pass estimates.

All gradients were finite. Over 64 cases the default CUDA gradient differed
from the CPU gradient by at most $1.1\times 10^{-5}$ of the CPU gradient's
largest entry. Eager CUDA, in four cases, differed by at most
$1.7\times 10^{-6}$.

With a step of $2^{-16}$, Google's central difference had the sign of the
analytic slope in all 56 cases that stayed inside [-1, 1]. The median relative
error was 0.35%, 52 were within 10% and the worst was 55%. With a step of
$2^{-12}$, signs agreed in 52 of 54 cases and only 31 were within 10%. We
have not fixed the alignment branch or set a threshold, so we read this as a
direction check and not as a [gradient verdict](gradient.md).

## Where is the evidence?

We keep the observer's rows as it printed them. Each file starts with the
observer and manifest SHA-256.

| Rows | SHA-256 |
| --- | --- |
| [clips 1 to 16](../fixtures/fsd50k/observations-clips-00-15.txt) | `1eef655c3bb945635586dcf01a0cfd75a0a91eefb5f80dec3d21b48883fe1bff` |
| [clips 17 to 32](../fixtures/fsd50k/observations-clips-16-31.txt) | `bd1746061a87ac0386ac5b0a1573cfb4ecbeddd540c12901ceaebadc91979efd` |

The manifest's SHA-256 is
`b3d59557a01ba33ce9a72f24fd1275d9a78acc7bfea3b3541289852f172c835f`. We counted
the figures above from these rows. No committed reader checks them yet. An
earlier run of an uncommitted script gave the same score counts. We did not
keep the script version behind its first 23 clips and its eager CUDA rows, so
we rely only on the rows above.

## What can this replace in ODAQ?

FSD50K has **no listening ratings**. It can stand in for ODAQ audio when we
ask whether Torch and Google agree on scores, on the order of degradations of
one clip, and across CPU and CUDA. It cannot reproduce Google's Spearman
correlation with listeners over the
[210 trial–file pairs in 30 trials](odaq.md#what-we-measure), or support any
claim about perception. Its clips are mono, so it does not exercise the
stereo channel fold. Our degradations are not codecs or separators, and they
do not count toward the [independent confirmation](holdout.md), which forbids
generated pairs.

## What remains?

1. Keep manifest checks, budgets and verdicts in a Rust reader here, with a
   planted-mistake control.
2. Run the exact release wheel under a registered
   [comparison policy](budgets.md).
3. Add full-length CPU scores on a CPU worker.
