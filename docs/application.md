# Do the staged worker results preserve channel order?

We compare one complete call of the [two native builds](source-audit.md#what-the-application-calls)
with the [torchzimtohrli worker in audio-factors](https://github.com/turian-2027/audio-factors/blob/main/metric_environments/torchzimtohrli/score_pairs.py).
We use each worker’s existing `pairs.jsonl` and `scores.jsonl` before any
host reduction. A table of means cannot distinguish a channel swap.

## Replay a wheel with audio-factors

We use the [downstream replay](https://github.com/turian-2027/audio-factors/blob/main/metric_environments/zimtohrli/README.md#before-adopting-a-different-torchzimtohrli-wheel)
on an approved worker. We record the exact audio-factors commit and use its
[worker and recount pins](https://github.com/turian-2027/audio-factors/blob/main/config/zimtohrli_wheel_replay.yaml).
We stage the locked wheel and pinned recount binary together in a fresh input
directory. The checkout supplies the adapter, shared clipping rule and worker
protocol. The isolated interpreter checks that the imported candidate modules
match the staged wheel.

```sh
devbox run -workload python-publisher-reader-audio-factors -data-in "$INPUT" \
  -data-out "$OUTPUT" "turian-2027/audio-factors@$AF_COMMIT" -- make verify VERIFY_PART=zimtohrli-replay
```

We check the worker digest at staging time in audio-factors. The recount
checks the results independently. The wheel label alone cannot authenticate
the worker. A new release without an in-tree adapter uses `adapter_sha256: None`
in both [release tables](../src/releases.rs). We still require an exact pin
for every accepted wheel. We retain the historical adapter hashes through
0.9.3. This change admits no new wheel or worker label.

## Reproduce a historical staged call offline

On an approved Linux x86_64 runner we start in a private scratch directory
with an authorized audio-factors `pairs.jsonl` and its WAVs. We preserve
the working directory for relative paths through the recount. We include
a known-good pair and a stereo pair with unequal channel distances.
We use absolute paths for these already staged inputs:

- `AF` points to the read-only [audio-factors checkout at c51dd342](https://github.com/turian-2027/audio-factors/blob/c51dd342b248ff88ad715777991c3e2c6c0861d6/metric_environments/zimtohrli/README.md),
  whose worker follows [the clipping policy](https://github.com/turian-2027/audio-factors/issues/7795).
  `RUNTIME` is the unpacked sealed runtime whose archive was verified against
  the [zimtohrli runtime_sha256](https://github.com/turian-2027/audio-factors/blob/c51dd342b248ff88ad715777991c3e2c6c0861d6/config/reconstruction_scoring.yaml#L151-L155).
- `TZ_ROOT` points to the [adapter checkout at v0.9.3 (3bfe4d3f)](https://github.com/turian/torchzimtohrli/blob/3bfe4d3f4282052256942e57eb884c85b37d80ca/docs/adapter.md)
  (or the earlier v0.9.2 adapter at `85ff927f`, or v0.9.1 at `e999da87` for
  in-range-only replays).
  `CANDIDATE_PYTHON` is the isolated interpreter with the staged release
  wheel, Torch, NumPy and SciPy. We retain the wheel hash and imported
  module path privately. We stop if either environment is unavailable.
- `VERIFY` points to this verifier checkout with offline dependencies.

We create fresh output directories so a failed call cannot leave an old
score file in the comparison. Only the native worker receives the protocol
path. It launches each build in a separate interpreter.

```sh
set -eu
umask 077
mkdir native torch
PAIRS_SHA256=$(sha256sum pairs.jsonl)
PAIRS_SHA256=${PAIRS_SHA256%% *}
cp pairs.jsonl native/pairs.jsonl
cp pairs.jsonl torch/pairs.jsonl
PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
  PYTHONPATH="$AF/zoo_environments/worker_protocol" \
  "$RUNTIME/python/bin/python3.13" "$AF/metric_environments/zimtohrli/score_pairs.py" \
  --pairs native/pairs.jsonl --scores native/scores.jsonl
"$CANDIDATE_PYTHON" -I -B "$TZ_ROOT/integrations/audio_factors/score_pairs.py" \
  --pairs torch/pairs.jsonl --scores torch/scores.jsonl --device cpu --batch-size 14
sha256sum pairs.jsonl native/scores.jsonl torch/scores.jsonl
cargo run --manifest-path "$VERIFY/Cargo.toml" --locked --offline --bin application -- \
  "$PAIRS_SHA256" native/pairs.jsonl native/scores.jsonl torch/pairs.jsonl torch/scores.jsonl
```

## Recount a private call

We use the [reader](../src/bin/application.rs) on both workers’ files.
We require both manifests to match the frozen bytes. For each distinct
pair key we verify both file digests and read the same bytes as 48 kHz
mono or stereo float32. We support the application’s
[SciPy RIFF layout](https://github.com/scipy/scipy/blob/v1.18.1/scipy/io/wavfile.py#L877-L930)
with `fmt`, `fact` and `data` chunks. We reject other layouts, mismatched
shapes, empty WAVs and nonfinite samples.

A sample outside [−1, 1] no longer excludes a pair. Since
[audio-factors #7795](https://github.com/turian-2027/audio-factors/issues/7795)
the native worker clips each side to [−1, 1] and scores the pair
([`unit_range.py` lines 42-54](https://github.com/turian-2027/audio-factors/blob/c51dd342b248ff88ad715777991c3e2c6c0861d6/metric_environments/zimtohrli/unit_range.py#L42-L54)).
So we require every channel of all three results to be scored. We refuse the
earlier `ineligible` rows with their own message. Beside the distances, the native worker reports
each raw side's largest magnitude over every channel and sample, and its count
of samples with magnitude above 1
([lines 24-29](https://github.com/turian-2027/audio-factors/blob/c51dd342b248ff88ad715777991c3e2c6c0861d6/metric_environments/zimtohrli/unit_range.py#L24-L29)).
We do not take these four levels from the worker. We recount them from the
staged WAV bytes and require both native blocks to match bit for bit. For the
0.9.2 and 0.9.3 Torch blocks, all four levels are required and checked bit for
bit against our recount. For the 0.9.1 Torch block, all four levels may be
reported or all four omitted. The historical 0.9.1 adapter reports none and
marks an out-of-range pair ineligible, which blocks a recount. The downstream
worker clips and reports all four levels even with 0.9.1. We refuse any other
output name. The summary counts the scored pairs that had a side out of range
as `clipped_pairs`. This count is what the worker's rule should have clipped.
The recount does not clip, score or observe clipping, and it takes the
distances of those pairs from the workers. `scored_pairs` always equals
`pairs`.

We require one block in manifest order for `zimtohrli_challenge_era`
followed by one for `zimtohrli_google_latest`. The Torch file must contain
one ordered block labelled `torchzimtohrli_<X_Y_Z>_<GOOGLE_PIN>`. We derive
the accepted labels from `RECOUNT_RELEASES` in the [pinned release table](../src/releases.rs)
and from the Google revision in [provenance/source.json](../provenance/source.json).
The recount releases are pinned apart from this verifier's own version, so a
verifier release does not move the accepted labels. Each entry must equal,
field for field, a release that the controls also pin. Today we accept 0.9.1
(`torchzimtohrli_0_9_1_bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94`, levels optional),
0.9.2 (`torchzimtohrli_0_9_2_bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94`, all four
levels required) and 0.9.3
(`torchzimtohrli_0_9_3_bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94`, all four levels
required), which the
[published 0.9.3 adapter builds](https://github.com/turian/torchzimtohrli/blob/3bfe4d3f4282052256942e57eb884c85b37d80ca/integrations/audio_factors/score_pairs.py#L35-L37).
We reject mixed-release Torch files, 0.9.0, unpinned versions and any other
Google revision. The [candidate](candidate.md) and [installed tie](installed-tie.md)
readers still accept 0.9.0 archives.
An incomplete measurement, including a failed candidate or an undefined
native distance, blocks this comparison.

For each native build we count unequal channel words and report the
largest absolute difference from Torch. We then do the same for the
arithmetic mean (`distance`) and root mean square (`channel_rms`) computed
in binary64. The [CLI test](../tests/application.rs) swaps the two values
0 and 1. Both channel words differ while the mean and RMS stay fixed.
It also challenges coverage, profile labels, identities, digests, the clip
rule, unknown outputs and each level, then restores the files and requires
the original summary.

Exit 0 means the recount completed. Exit 2 means evidence was missing,
invalid or unsupported. We print aggregate diagnostics without paths,
keys or individual scores. No acceptance threshold is implied. The
worker lines cannot establish execution provenance, verify host table
entries or identify the installed wheel. Those require the private
[application replay](https://github.com/turian/verifyzimtohrli/issues/21)
and [artifact qualification](https://github.com/turian/verifyzimtohrli/issues/9).

We can append a fresh private output path to the application command.
We record the manifest SHA-256 after verifying both copies against it,
along with the SHA-256 of each score stream. We hash the exact JSONL
bytes, including whitespace and line endings. For each native build we record
the first unequal channel in manifest order, with zero-based pair and
channel indices and both values, or `null` if all scored channels agree.
