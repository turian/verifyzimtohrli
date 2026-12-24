# Which Zimtohrli does a score identify?

We can identify the two inputs to the audio-factors build. We cannot identify
the executable that produced the paper's measurements. We keep the two score
columns separate even when the printed numbers match. Their source trees
already differ in how many samples reach the auditory model.

The [source manifest](../provenance/source.json) records the bytes we checked,
including the wheel's native extension. The [reference download pins](../adapters/reference/pins.json)
record the corresponding dependency hashes. We distinguish artifact inspection
and consequences of source code below from the execution evidence required by
[pristine builds](https://github.com/turian/verifyzimtohrli/issues/2) and the
[profile ledger](https://github.com/turian/verifyzimtohrli/issues/15).

## What the dates establish

- [Google tag v0.2.1](https://github.com/google/zimtohrli/blob/5c23d9e76958edcec0d596ba2073916ee33dbfa7/cpp/zimt/zimtohrli.h#L704-L714)
  dates to 2025-06-27. It uses an 84 Hz nominal clock and a 6 × 5 NSIM
  window. The [pinned revision descends from this tag](https://github.com/google/zimtohrli/compare/5c23d9e76958edcec0d596ba2073916ee33dbfa7...bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94)
  by 51 commits. The [pinned Python build](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/setup.py#L18-L20)
  still reports version 0.2.1.
- The [PyPI distribution](https://pypi.org/project/zimtohrli/0.2.1.post1/#files)
  for Linux x86-64, CPython 3.13, arrived on 2025-09-30 at 08:12 UTC.
  We verified both archive digests against [PyPI metadata](https://pypi.org/pypi/zimtohrli/0.2.1.post1/json).
  The source distribution's `zimtohrli.h`, `mos.h`, `pyohrli.cc` and
  `zimtohrli.py` match Google's September 9 and September 23 trees byte for
  byte, allowing for the Python file's rename from `pyohrli.py`.
  [Only the README changed between those commits](https://github.com/google/zimtohrli/compare/09c20f5fa1bc792a1a461114848facf4df1556f8...ecb24ecb1523d864221661d34ae712632d13011e).
  The packaging script changes the distribution name, version and Python
  module. The wheel contains the same wrapper. Its binary's precise build
  revision, flags and use by any challenge organizer remain unknown.
- [arXiv v1](https://arxiv.org/abs/2509.26133v1) was submitted at 11:54 UTC
  that day. Footnotes 1 and 10 point to a repository and package. Table 2
  names Python bindings. We have no experiment commit, binary hash or patch
  record. We use [the September 23 tree](https://github.com/google/zimtohrli/tree/ecb24ecb1523d864221661d34ae712632d13011e)
  only as the last main-branch revision before submission.
- The [JASA Express Letters article](https://doi.org/10.1121/10.0046909)
  has an October 2026 issue date and an [online date of October 27](https://api.crossref.org/works/10.1121/10.0046909).
  Google's [October 23 revision](https://github.com/google/zimtohrli/commit/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94)
  precedes the online date. We identify it by the application pin. The dates
  establish no link to the authors' experiment executable.

## What the application calls

We follow [audio-factors at 6de41a16](https://github.com/turian-2027/audio-factors/tree/6de41a16d526a97936abeb8dee538215abd675c3).
Its [sealed runtime recipe](https://github.com/turian-2027/audio-factors/blob/6de41a16d526a97936abeb8dee538215abd675c3/metric_environments/zimtohrli/build_runtime.py#L47-L126)
combines CPython 3.13.9, NumPy 2.5.5 and SciPy 1.18.1 with two separate
package directories. It installs the challenge wheel and builds unpatched
Google C++17 with setuptools 84.2.1 and Google's pinned Highway submodule.
[Configuration](https://github.com/turian-2027/audio-factors/blob/6de41a16d526a97936abeb8dee538215abd675c3/config/reconstruction_scoring.yaml#L143-L165)
declares a sealed runtime digest. We have not inspected that runtime. Its
compiler, optimization flags and active SIMD target remain unmeasured. The
verifier's compiler flags describe a separate build.

1. [Host preparation](https://github.com/turian-2027/audio-factors/blob/6de41a16d526a97936abeb8dee538215abd675c3/audio_factors/scoring/comparisons/prepared_waveforms.py#L307-L425)
   selects the declared reference recipe. House clips use the common span
   before format conversion. Released contest members keep their full length.
   The host stages the complete pair as frame-major float WAVs and binds
   each file digest to its key. The [adaptation report](https://github.com/turian-2027/audio-factors/blob/6de41a16d526a97936abeb8dee538215abd675c3/audio_factors/reporting/zimtohrli_scoring_copies.py#L68-L96)
   separately clips **copies of both signals** and records excursions. That
   choice changes the inputs and must accompany any comparison.
2. [The worker](https://github.com/turian-2027/audio-factors/blob/6de41a16d526a97936abeb8dee538215abd675c3/metric_environments/zimtohrli/score_pairs.py#L33-L61)
   starts a fresh interpreter per build because both import `_pyohrli`.
   [The reader](https://github.com/turian-2027/audio-factors/blob/6de41a16d526a97936abeb8dee538215abd675c3/zoo_environments/worker_protocol/metric_worker_protocol.py#L263-L273)
   checks distinct keys and both digests. [Each subprocess](https://github.com/turian-2027/audio-factors/blob/6de41a16d526a97936abeb8dee538215abd675c3/metric_environments/zimtohrli/score_build.py#L43-L124)
   reads both files with `scipy.io.wavfile.read`. It requires matching,
   finite, nonempty float32 arrays at 48 kHz with one or two channels.
   Any absolute sample above 1 makes the entire pair ineligible. The reference
   takes precedence when both exceed the limit. This worker applies no gain,
   clipping, resampling or channel mix.
   This is the reading of 6de41a16. After
   [audio-factors #7795](https://github.com/turian-2027/audio-factors/issues/7795)
   the worker instead clips each side to [-1, 1] and scores the pair
   ([`unit_range.py` lines 42-54](https://github.com/turian-2027/audio-factors/blob/c51dd342b248ff88ad715777991c3e2c6c0861d6/metric_environments/zimtohrli/unit_range.py#L42-L54)).
3. We get one raw distance per corresponding channel, reference first.
   `zimtohrli_challenge_era` uses `zimtohrli.Pyohrli().distance` and
   `zimtohrli_google_latest` uses `pyohrli.Pyohrli().distance`. Neither
   overrides parameters. Each build must return exactly one record per key
   in input order under its own metric name.
4. [The host reader](https://github.com/turian-2027/audio-factors/blob/6de41a16d526a97936abeb8dee538215abd675c3/audio_factors/scoring/backends/zimtohrli_records.py#L29-L94)
   keeps `channel_distances` or the first missing channel's reason.
   [The host folds](https://github.com/turian-2027/audio-factors/blob/6de41a16d526a97936abeb8dee538215abd675c3/audio_factors/scoring/protocol_reductions.py#L125-L133)
   use the arithmetic mean for `distance` and the square root of the mean
   of squares for `channel_rms`. For supplied distances 0 and 1 these give
   0.5 and about 0.7071. An unnormalized Euclidean norm would give 1.

## The pinned Google signal path

[The wrapper](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/pyohrli.py#L43-L62)
casts and flattens each mono vector. [The binding](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/pyohrli.cc#L95-L140)
calls `Analyze` twice, then `Zimtohrli::Distance` on two fresh spectrograms.
It returns a float widened to a Python number. This route uses DTW even for
equal lengths. It never calls `DistanceWithoutDtw` or the MOS mapping.

```mermaid
flowchart LR
    W["32 consecutive samples"] --> F["Resonator FIR"]
    W --> L["Linear FIR"]
    F --> R["Update both states"]
    R --> S["Add outputs"]
    L --> S
    S --> B["128 complex cascades"]
    B --> E["Squared magnitude"]
    E --> O["Current and pending energy"]
    O --> M["Noise floor, log and band gain"]
    M --> P["Scale both spectrograms together"]
    P --> D["Prefix costs and forward walk"]
    D --> N["Aligned NSIM"]
    N --> X["1 − similarity"]
```

- For each window starting at sample $t$, we read through $t+31$.
  [Both FIR outputs](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L479-L514)
  contribute to one drive. With filtered input $u$, zero initial states and
  [the two stored coefficients](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L67-L81),
  the update is $x'=a x+b y+u$, then $y'=y+x'$. We add $x'$ to the
  linear FIR output. Despite its comment, this recurrence is linear in
  real arithmetic. Rounding can break exact superposition. For a unit first
  drive and zero second drive, the second return is $a+b$. Updating $y$
  with the old $x$ would give $a$.
- [Each rotator](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L157-L182)
  propagates the decayed previous first accumulator through two more complex
  stages before injecting the current drive into the first. The third
  stage's squared magnitude is nonlinear. A logistic weight partitions
  energy between adjacent **time** frames. At each 564-sample boundary
  we emit, swap in pending energy and renormalize the phasors.
  [Flush](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L285-L325)
  extends the FIR input with 31 zeros. Only a partial block adds pending
  energy back before its last emission.
- [LoudnessDb](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L687-L725)
  adds a band-dependent noise floor, takes a natural logarithm and multiplies
  by a band gain. The [78.3 dB field](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L549-L560)
  does not multiply the waveform in this computation.
- [Pair scaling](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L636-L670)
  changes both arrays in place for positive unequal absolute maxima, using
  two powers selected by their order. Reusing a scaled reference would
  couple estimates. [DTW](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L567-L618)
  discounts diagonal moves in the prefix costs, then compares successors
  in diagonal, reference, estimate order using strict improvement until
  the first edge. [NSIM](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L243-L346)
  caps its 8 × 5 window to path length and band count. Each sample uses its
  own trailing mean before we window its residual products. The [divisor](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L469-L478)
  stays fixed even at the leading edges. The structure floor, powers and
  similarity clamp introduce additional nonlinearities.

## Distinguishing the builds

We derive these update counts from the source. They are predictions for the
corresponding executables. Both trees [allocate rows](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L518-L523)
by rounding up a floating-point calculation with rate $48000/564$. Google's
[copy loop](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L620-L634)
copies only allocated rows and zero-fills any excess allocation. In the
[challenge source](https://github.com/google/zimtohrli/blob/ecb24ecb1523d864221661d34ae712632d13011e/cpp/zimt/zimtohrli.h#L666-L688)
the stride is the integer quotient of samples and allocated rows.
[Its loop](https://github.com/google/zimtohrli/blob/ecb24ecb1523d864221661d34ae712632d13011e/cpp/zimt/zimtohrli.h#L282-L306)
requires strictly more than 32 remaining samples and stops once it fills the
allocation. The stride also affects rotator gain.

| Samples | Allocated rows | Google stride / updates | Challenge source stride / updates |
| ---: | ---: | ---: | ---: |
| 32 | 1 | 564 / 32 | 32 / 0 |
| 565 | 2 | 564 / 565 | 282 / 533 |
| 4,513 | 9 | 564 / 4,513 | 501 / 4,481 |
| 384,000 | 681 | 564 / 384,000 | 563 / 383,403 |

We exclude empty inputs and challenge distances with fewer than eight
aligned positions. The [earlier NSIM](https://github.com/google/zimtohrli/blob/ecb24ecb1523d864221661d34ae712632d13011e/cpp/zimt/zimtohrli.h#L482-L494)
passes its full window to [WindowMean](https://github.com/google/zimtohrli/blob/ecb24ecb1523d864221661d34ae712632d13011e/cpp/zimt/zimtohrli.h#L382-L411)
without capping it. We treat equal-length pairs of 3,948 samples or less as
unsupported in that profile. A missing challenge measurement remains visible.

The [C++ CLI](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/compare.cc#L69-L155)
loads via libsndfile, resamples each channel, defaults its full-scale flag to
80 dB and can reuse a mutated reference across estimates. The [Go CLI](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/go/bin/compare/compare.go#L105-L133)
[decodes through 16-bit PCM](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/go/aio/aio.go#L43-L47).
Both default to a mapped MOS after channel RMS, with raw and per-channel
options. We use neither CLI as a proxy for the staged float32 worker.

## Checking the manifest

We use exact source bytes with original line endings. Each parameter hash
covers the listed one-based inclusive line ranges concatenated in order,
including line terminators. The full file hashes cover surrounding logic.
With the Google archive unpacked under `google`, the pinned application
checkout under `audio-factors`, and the unpacked PyPI artifacts under
`wheel` and `sdist` (strip each tar's top directory), we check all four
inventories offline from their parent directory.

```sh
set -eu
manifest=/path/to/verifyzimtohrli/provenance/source.json
for source in google audio_factors challenge.wheel challenge.sdist
do
  directory=$(printf '%s' "${source##*.}" | tr '_' '-')
  jq -er ".$source.files | to_entries[] | .value + \"  \" + .key" "$manifest" |
    (cd "$directory" && shasum -a 256 -c -)
done
```

We checked 43 files this way. Appending one space to a disposable copy of
the wheel's wrapper made its checksum fail while the extension still passed.
We can check ancestry with `git merge-base --is-ancestor` on the recorded
revisions. To check the September attribution we compare `git hash-object`
of each of the four unpacked files with the corresponding blob from
`git ls-tree` at each revision, substituting the wrapper name above.
This identifies source matches without claiming that a binary was built
from any particular matching tree.
