# Do the staged worker results preserve channel order?

We compare one complete call of the [two native builds](source-audit.md#what-the-application-calls)
with the [opt-in Torch worker](https://github.com/turian/torchzimtohrli/blob/2e3c6877d30f416f13edb465ca9b5ca0592b4a1c/integrations/audio_factors/score_pairs.py).
We use each worker’s existing `pairs.jsonl` and `scores.jsonl` before any
host reduction. A table of means cannot distinguish a channel swap.

## Recount a private call

We freeze the SHA-256 of the staged manifest before scoring. We preserve
the two workers’ manifests and results separately and keep the original
WAVs available at the staged paths. We run the [reader](../src/bin/application.rs)
in the same working directory if the paths are relative.

```sh
cargo run --locked --offline --bin application -- "$PAIRS_SHA256" \
  native/pairs.jsonl native/scores.jsonl torch/pairs.jsonl torch/scores.jsonl
```

We require both manifests to match the frozen bytes. For each distinct
pair key we verify both file digests and read the same bytes as 48 kHz
mono or stereo float32. We support the application’s
[SciPy RIFF layout](https://github.com/scipy/scipy/blob/v1.18.1/scipy/io/wavfile.py#L877-L930)
with `fmt`, `fact` and `data` chunks. We reject other layouts, mismatched
shapes, empty WAVs and nonfinite samples. A sample outside [−1, 1] makes
the entire pair ineligible. We require the corresponding reason on every
channel of all three results, with the reference taking precedence.

We require one block in manifest order for `zimtohrli_challenge_era`
followed by one for `zimtohrli_google_latest`. The Torch file must contain
one ordered block for `torchzimtohrli_0_9_0_bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94`.
An incomplete measurement, including a failed candidate or an undefined
native distance, blocks this comparison. We require at least one scored pair.

For each native build we count unequal channel words and report the
largest absolute difference from Torch. We then do the same for the
arithmetic mean (`distance`) and root mean square (`channel_rms`) computed
in binary64. The [CLI test](../tests/application.rs) swaps the two values
0 and 1. Both channel words differ while the mean and RMS stay fixed.
It also challenges coverage, profile labels, identities, digests and
eligibility, then restores the files and requires the original summary.

Exit 0 means the recount completed. Exit 2 means evidence was missing,
invalid or unsupported. We print aggregate diagnostics without paths,
keys or individual scores. No acceptance threshold is implied. The
worker lines cannot establish execution provenance, verify host table
entries or identify the installed wheel. Those require the private
[application replay](https://github.com/turian/verifyzimtohrli/issues/21)
and [artifact qualification](https://github.com/turian/verifyzimtohrli/issues/9).
