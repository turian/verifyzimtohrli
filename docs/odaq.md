# Comparing whole ODAQ listening trials

We use [Google’s importer](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/go/bin/odaq/odaq.go#L153-L273)
as the authority for this study. The [published correlation report](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/CORRELATION.md#L152-L179)
lists an absolute Spearman correlation of 0.811875556025560 for Zimtohrli.
Its header identifies revision `6c3827d`. We test the separately pinned
`bca3c9c` build. We use that historical value for context only.

## Inputs and permissions

We obtain both files directly from their publishers for a permitted use.

| File | Source | SHA-256 |
| --- | --- | --- |
| `ODAQ.zip` | [Torcoli et al., ODAQ v1](https://zenodo.org/records/10405774), Fraunhofer IIS and Netflix | `ef9004e2bce5876c6c8b1f44e211d9d9f9400fb736b17ddc7a649b40a50cd025` |
| `ODAQ_v1_BSU.zip` | [Dick et al., additional Ball State University responses](https://zenodo.org/records/13377284) | `edae1cb0fa50f5931b71749cddd5096bf50484c21a89d00a3b1263337f30d4e9` |

We follow [Torcoli et al., ICASSP 2024](https://arxiv.org/abs/2401.00197)
for the description of the six impairment classes. Both releases provide
the listening data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
We pool the individual grades. Each processed WAV inherits the terms of
its own original. We retain the original credits, license table and
disclaimer with the private stage. The full study includes **CC BY-NC**
sources. The [119-row subset](https://github.com/turian/verifyzimtohrli/issues/6#issuecomment-7725892925)
has a different denominator. We run the full study only where the terms
allow it. We exclude the recordings, ratings and individual observations
from published artifacts, packages and ordinary CI.

## What we measure

1. We read 16 BSU and 26 original XML responses. For each trial we compare
   `reference.wav` with the seven other rated files, including anchors. We
   exclude hidden-reference votes. We retain **210 trial–file pairs** across
   30 trials, each with 42 votes, and take their arithmetic means. We check
   the exact keys, counts and sums against an independently enumerated digest.
2. We use [Google’s FFmpeg steps](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/go/aio/aio.go)
   from WAV to FLAC, then to 48 kHz signed PCM16. We divide by 32768
   and store little-endian binary32 in channel-major order. We retain both
   WAV hashes, both PCM hashes, source names, lengths and decoder version.
   We never generate degradations or attach grades to eight-second crops.
3. We use the raw distance on each channel, reference first in the native
   binding and predictions first in Torch. We follow the [Go wrapper’s RMS](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/go/goohrli/goohrli.go#L183-L207)
   in binary64. The wrapper performs no additional waveform peak adjustment.
4. We compute [one absolute Spearman correlation](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/go/data/study.go#L234-L260)
   over the 210 RMS distances and mean ratings, using average ranks for ties.
   We also retain the sign to expose a reversal. Missing or duplicate rows
   and constant rankings block the report.

We keep repeated audio when it was rated under different trial keys. The
trial count differs from the number of distinct sources. This exposed study
cannot establish [independent confirmation](holdout.md). Equal correlations
can hide different paths and channel scores.

## Replay privately

On an approved Linux worker we use Python 3.11 or later and FFmpeg. We set
`DATA` to the download directory, `OUT` to a private scratch directory and
`NATIVE` to the [staged reference build](../adapters/reference/README.md).

```sh
umask 077
pin=$(python3 -I adapters/odaq/stage.py "$DATA/ODAQ.zip" "$DATA/ODAQ_v1_BSU.zip" "$OUT/odaq")
python3 -I adapters/reference/stage.py "$NATIVE" --replay --odaq "$OUT/odaq" --manifest-sha256 "$pin"
cargo run --locked --offline --bin odaq -- "$OUT/odaq/manifest.json" "$pin" "$NATIVE/odaq.json"
```

We freeze the manifest digest separately before handing the same read-only
stage to the [installed Torch runner](https://github.com/turian/torchzimtohrli/blob/ece944926a161d2cd4dab900d4e70b8ee0d942d8/docs/benchmark.md#replay-googles-odaq-listening-test-pairs).
We run the same Rust command with its output in place of `odaq.json`.
The optional `full_odaq` dispatch in [Native references](../.github/workflows/reference.yml)
checks a pinned Torch checkout and the native reference on one ephemeral
worker. We cross-check both correlations against SciPy and discard private
results after the job. This is a development check. We qualify an exact
wheel and evaluate numerical error separately.
