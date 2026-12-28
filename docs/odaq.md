# Comparing whole ODAQ listening trials

We use [Google’s importer](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/go/bin/odaq/odaq.go#L153-L273)
as the authority for this study. The [published correlation report](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/CORRELATION.md#L152-L179)
lists an absolute Spearman correlation of 0.811875556025560 for Zimtohrli.
Its header identifies revision `6c3827d`. We test the separately pinned
`bca3c9c` build. We use that historical value for context only.

## Inputs and permissions

We use these two publisher releases for permitted research.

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
from published artifacts, packages and ordinary CI. Public documentation and
summaries report aggregate ODAQ statistics (counts, maxima, quantiles and
correlations) only and omit individual trial filenames, pair indices and
per-trial scores.

## Select the input source in [Native references](../.github/workflows/reference.yml)

By default, the workflow fetches the two 2024 cohorts from the verified public
Hugging Face mirror `turian/ODAQ-Collection` at full 40-character commit
`64f2f2e7f8bc43a788d534a6c95a1372eacccf3b` (tag `zenodo-23425817`, verified
signed out in [the mirror publication](https://github.com/turian/ODAQ/issues/5)).
Direct Zenodo downloads are disabled by default and never run automatically on
failure. A failed Hub check stops the run. To opt in to downloading the
original Zenodo archives instead, we pass exact lowercase `odaq_source=zenodo`
explicitly. We can also select another verified 40-character lowercase
hexadecimal Hub commit through `odaq_source`. An unconditional case-sensitive
`bash` validation step (`id: odaq_source`, `LC_ALL=C`) rejects any other value
(including mixed-case `ZENODO`, uppercase hex, tags or surrounding whitespace)
before fetching audio.

The [shared reader](https://github.com/turian/torchzimtohrli/blob/5fbaf1bf30a3ecb42384e8ad6705c1fd4fd935ae/benchmarks/odaq_collection.py)
fetches 240 WAVs, 42 XML responses and two notices from the 2024 cohorts.
We check paths, file hashes and each cohort’s counts and sums before pooling.
We require the historical decoded manifest. Its ZIP hashes identify the
original releases. On the Hub path we log the dataset commit and both
source digests separately because we never download the ZIPs.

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

## What the first complete run established

In the [first complete CPU replay](https://github.com/turian/verifyzimtohrli/actions/runs/49482834679/job/152330316932)
we used [verifier 917b503](https://github.com/turian/verifyzimtohrli/tree/917b503ec04293dfcba449989b3929c828a42d9c),
Google `bca3c9c` and Torch `ece9449`. We obtained 210 rows per profile from
194 distinct decoded pairs and 22 distinct references. For each profile,
Rust and SciPy agreed on signed and absolute Spearman correlation within
`1e-12`. We [recorded the counts and limitations](https://github.com/turian/verifyzimtohrli/issues/6#issuecomment-7726921328)
without retaining scores. We did not test numerical parity between profiles.
Upstream exposure and the shortfall against 32 references rule out independent
confirmation. That run predates the decoder receipt below.

## Replay privately

On an approved little-endian Linux worker we use Python 3.11 or later and
FFmpeg. Python's WAV reader returns native-order samples. We require two-byte
signed shorts and four-byte floats and reject other layouts before decoding.
We set `READER` to the pinned shared reader above, `OUT` to a private scratch
directory and `NATIVE` to the
[staged reference build](../adapters/reference/README.md). By default we fetch
the verified public Hub commit `64f2f2e7f8bc43a788d534a6c95a1372eacccf3b`
(`turian/ODAQ-Collection`):

```sh
umask 077
echo "6fe39832b43b94cf38b684eff626a6ca160ee06c7a556dcda8b301aed2a690a6  $READER" | sha256sum -c -
decoder=$(python3 -I adapters/odaq/stage.py --decoder-pin)
python3 -I "$READER" --decoder-sha256 "$decoder" -- 64f2f2e7f8bc43a788d534a6c95a1372eacccf3b adapters/odaq/stage.py "$OUT/odaq" 2>"$OUT/stage.stderr"
pin=42ad571d4e6d04da2bc067e900d860efbe989fd999d06a306703d695ffc5ab6d
python3 -I adapters/odaq/stage.py --verify-receipt "$OUT/odaq" --decoder-sha256 "$decoder" --manifest-sha256 "$pin"
python3 -I adapters/reference/stage.py "$NATIVE" --replay --odaq "$OUT/odaq" --manifest-sha256 "$pin"
cargo run --locked --offline --bin odaq -- "$OUT/odaq/manifest.json" "$pin" "$NATIVE/odaq.json"
```

To decode from a local copy of the original Zenodo archives instead (explicit
opt-in fallback), set `DATA` to the download directory and replace the Hub
staging and `pin=` lines above with:

```sh
pin=$(python3 -I adapters/odaq/stage.py "$DATA/ODAQ.zip" "$DATA/ODAQ_v1_BSU.zip" "$OUT/odaq" --decoder-sha256 "$decoder")
```

We decode several recordings at once, each with its own FFmpeg processes. We use the CPUs and the
memory that the worker may use, with 512 MiB for each recording and at most 16 at a time. The number
changes neither the manifest nor a waveform. A missing, repeated or rejected recording stops the
import before we write a manifest.

## Hosted decoder controls

In [hosted CI](../.github/workflows/reference.yml) we install the
[Ubuntu 24.04 amd64 decoder](https://packages.ubuntu.com/noble/amd64/ffmpeg/download)
from the authenticated package index at `7:6.1.1-3ubuntu5`. We verify the
package and executable SHA-256 before running the two-pass controls on
every supported interpreter. We check which executable the importer
will resolve. We clear supplementary groups in the offline scoring steps.
The runtime library versions remain observations in the private receipt.

We run the [offline controls](../adapters/odaq/test_stage.py) with
`python3 -I -B adapters/odaq/test_stage.py`. With `GITHUB_ACTIONS=true`,
a skipped decoder test fails the command. We verify that behavior by hiding
FFmpeg from a separate test process. A local run without FFmpeg reports
the skip. On a small float WAV, direct PCM16 conversion and conversion
through FLAC must produce different samples. We check the staged bytes
against the two-pass result. This diagnostic contributes zero study pairs.

## Verify the decoder receipt

We keep both pins outside the stage. We use the resolved FFmpeg executable
for both passes. The decoder pin covers its SHA-256, the full `-version`
report digest, reported build and runtime library versions, Python
implementation and version, and importer file digest. We do not hash the
shared libraries themselves. A fresh preflight establishes the build for
one run. For a repeat of that build we reuse the previously frozen decoder
pin. Omitting `--decoder-sha256` on the original three-argument command
checks consistency only within that staging run.

We check the original bytes of both `_detailed_license.csv` and
`_license_disclaimer.txt` against their [reviewed SHA-256 values](https://github.com/turian/verifyzimtohrli/issues/6#issuecomment-7725892925)
before decoding and again with every receipt check. A missing or altered
notice or a symbolic link invalidates the stage even if the manifest and
decoder receipt still match. These checks preserve the reviewed evidence.
Reviewers must still establish permission for the intended use.

The private `odaq/decoder.json` receipt (`odaq-receipt-v1`) binds the decoder
record to the unchanged `odaq-v1-bsu` manifest format. Before returning the
manifest pin we measure the decoder again and check the receipt. The
separate verification command repeats those checks against both supplied
pins and exits silently on success. A different executable, dependency
report, importer, Python version, manifest or receipt invalidates the
check. We leave PCM verification to the two readers of the shared manifest.

We freeze the manifest digest separately before handing the same read-only
stage to the [installed Torch runner](https://github.com/turian/torchzimtohrli/blob/main/docs/benchmark.md#replay-googles-odaq-listening-test-pairs).
We run the same Rust command with its output in place of `odaq.json`.
The optional `full_odaq` dispatch in [Native references](../.github/workflows/reference.yml)
checks the installed Torch wheel and the native reference on one ephemeral
worker. We cross-check both correlations against SciPy and discard private
results after the job. This is a development check. We qualify an exact
wheel and evaluate numerical error separately.

## Compare the installed implementations

We use the `PRODUCER` revision in [Native references](../.github/workflows/reference.yml).
We install the [verified development wheel](candidate.md), then invoke the
scorer with Python isolation and no network access. We capture both output
streams privately and fail if either contains any output. We run the
[paired comparison](odaq-comparison.md) on both sets of predictions and
report aggregate residuals. We enable round-trip parsing of decimal
floating-point values before computing differences. We discard the
worst-case locator with the private stage.

We run the verifier launcher with `ZIMT_ODAQ_DEVICE=cpu` on the hosted
worker. We check the inputs, NSIM tensors and returned scores on every
public call against the expected device and manifest-derived batch sizes.
We require all 420 channels. A complete CPU forward copied to CUDA would
expose CPU tensors at NSIM. These checks do not establish where opaque
kernel internals execute. The synthetic controls use short CPU inputs and
deliberately misplaced tensors.

With `ZIMT_OBSERVE_CALLS=1` we also keep a private `OUTPUT.calls.json`.
We reconstruct the first-seen duration groups and batches of at most 14
from the checked manifest. For each public call we check 48 kHz, binary32,
the channel-major stereo sample digest for each estimate and reference,
and both returned values against the row for that input. A swapped
equal-length recording can pass a shape check and fail this comparison.
We run this check before accepting the pending scores on the hosted
worker. We disable the observation for timing. The observer and scorer
share a process, so a match alone cannot establish isolation.

We write the private `OUTPUT.installed.json` receipt after the checks.
For offline replay we take the receipt and wheel digests from the reviewed
run record. We use the same private predictions with the [comparison
command](odaq-comparison.md) and add the following before any policy arguments.

```sh
--installed "$RECEIPT" "$RECEIPT_SHA256" "$WHEEL_SHA256" "$DEVICE"
```

We check the device, manifest and exact prediction bytes against the pinned
receipt. The development job computes a fresh receipt digest on the same
worker, so it checks consistency only. Without `--installed` the comparison
cannot identify the originating wheel. Neither mode qualifies a release.

The [bound replay](../src/bin/native_prediction.rs) scores blind inputs with
opaque IDs, so its receipt authenticates those bytes and not the joined
`torch.json`, which restores the trial IDs. Opaque IDs keep the manifest's
trial order. To replay it offline we keep the whole private stage, with
`blind-input/`, `torch.pending` and its two receipts, `torch.json` and
`torch-join.json`. We take the `native-odaq-v1` receipt digest and the wheel
digest from the reviewed run record, then check the native evidence and compare:

```sh
RUNNER_TEMP="$STAGE" target/debug/native_prediction check "$NATIVE_SHA256"
target/debug/odaq compare "$STAGE/odaq/manifest.json" "$pin" "$STAGE/zimt/odaq.json" "$STAGE/torch.json" "$PRIVATE_LOCATOR" --blind "$STAGE" "$WHEEL_SHA256" "$DEVICE"
```

`--blind` rebuilds the joined bytes and the join record from the frozen blind
files and requires both to match.

We also use the same installed package to [compare native drive
operands](https://github.com/turian/torchzimtohrli/blob/main/docs/resonator.md)
on five short diagnostic inputs. The two chunk schedules must each agree
with the pinned trace. These inputs contribute no study pairs.
