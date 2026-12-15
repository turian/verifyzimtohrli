# Prerelease runbook

## Scope

We release verifier source by Git tag. The [producer](https://github.com/turian/torchzimtohrli/issues/12) owns package registry publication. [V20](https://github.com/turian/verifyzimtohrli/issues/9) qualifies exact wheel bytes.

For 0.9.0 we use [Google’s full ODAQ benchmark](https://github.com/turian/verifyzimtohrli/issues/6)
as our real-audio comparison. We defer other datasets and the
[192-pair, 32-reference holdout](holdout.md) until after release. ODAQ has
already been evaluated upstream. We make no claim about unseen sources.

## Prepare

```sh
REF=$(git rev-parse HEAD) && cargo run --locked --bin release -- --ref "$REF" --suite-only  # clean merged checkout
```

We freeze the suite revision, reference builds, [ODAQ manifest and decoder
receipt](odaq.md#verify-the-decoder-receipt), required cases and independent
[CPU and CUDA budgets](https://github.com/turian/verifyzimtohrli/issues/17)
before testing the candidate. We justify tolerances independently of the
[development residuals](odaq-comparison.md). The full study includes
noncommercial material. If any source terms preclude the intended use,
we report BLOCKED. Neither the 119-row license screen nor eight-second
timing excerpts can replace the full study.

## Follow progress

We run `make verify` to follow the hosted checks. While we wait, stderr
shows the active workflow, completed count and elapsed time every 30 seconds.
The final `suite: PASS 0` covers hosted checks only.

In the hosted Lean log we count five phases. We check the original, reject
a weaker theorem, a changed selector and an extra axiom, then recheck the
original. We estimate the time left from the first completed phase onward.
For [standalone Torch scoring](https://github.com/turian/torchzimtohrli/blob/5b5c3fb92dcda5988163187390eb6ed8ea4bea3c/docs/odaq.md#diagnose-a-private-run)
we use `--progress` when redirecting stderr. The private replay stays silent.

## Qualify the exact artifacts

We retrieve the [retained manifest, sdist and wheel](candidate.md) into a
private stage on an approved worker and check the independently reviewed
[freeze](https://github.com/turian/torchzimtohrli/issues/25). A rebuild
creates a different candidate. We [export a read-only snapshot](candidate.md)
from the frozen producer commit into a separate directory and use its
`src/torchzimtohrli` as `MODULE_DIR`.

```sh
cargo run --locked --offline --bin candidate -- --source-modules "$MODULE_DIR" \
  "$STAGE" "$MANIFEST_SHA256" "$SOURCE_COMMIT" "$UV_LOCK_SHA256" \
  "$SDIST_SHA256" "$WHEEL_SHA256"
```

We require `identity: MATCH` and `source_modules_checked: 11`. We retain
the producer’s archive and installed-file checks for both formats and
record exact tested dependency versions for each environment.
We install that wheel outside both checkouts in
clean CPU and CUDA environments. We verify the imported modules against
the archive and bind every result to the same wheel digest.

1. We follow the [ODAQ protocol](odaq.md#what-we-measure) on both devices.
   We pool original and BSU votes per trial and filename. BSU adds ratings
   only. We retain anchors and repeated trials, omit hidden references and
   require all 210 full-length rows (194 distinct ordered PCM pairs from
   22 references).
2. We preserve and compare all 420 raw channel distances per device against
   pinned Google before taking stereo RMS. We report signed and absolute
   Spearman against pooled means separately for Google, Torch CPU and Torch
   CUDA. We report per-channel residuals, maxima and worst cases even when
   correlations agree.
3. We run at least 64 [diagnostic controls](controls.md) separately, with
   zero contribution to benchmark counts. We check intermediate operands,
   branches and paths, retain the first divergence and replay a deliberate
   failure and restoration offline. We report challenge compatibility separately.
4. We check that gradient requests preserve the graph on short windows and
   require [actual audio-factors replay](https://github.com/turian/verifyzimtohrli/issues/21)
   on the same wheel. We defer accelerated backward and the broader
   [derivative study](gradient.md).

We record the freeze pins, suite and reference revisions, inventory and
policy digests, environments, run IDs and first outstanding step on
[V20](https://github.com/turian/verifyzimtohrli/issues/9). We keep restricted
inputs, predictions, replay witnesses and private worker details out of
public artifacts.

For timing, reserve approved CCX53 and A100-SXM4 40 GB workers, save environment and run IDs, then release them. [Dedicated profiles](https://github.com/turian/torch2fmodel/issues/244)

## Decide

```sh
cargo run --locked --bin release -- --ref "$REF"    # optional --run pins the main ci.yml run
```

To recheck installed CPU controls we use a clean checkout at `$REF` on a
prepared Linux worker. We obtain the wheel digest and the SHA-256 of
`candidate-wheel-replay.json` from an independently reviewed record.
Computing both pins from the supplied files would only test self-consistency.

```sh
cargo build --locked --offline --bin controls
cargo run --locked --bin release -- --ref "$REF" --cpu-replay "$DIR" "$WHEEL_SHA256" "$REPLAY_SHA256"
```

We keep the replay directory private and immutable during the check. It
contains the session above, `match.json`, `zimt/{fixtures,repeat}.json`,
`candidate-controls-{first,second,batched}.json` and
`candidate-controls-batched.json.batch-order.json`. We check the recorded
archive identity and recount both scalar and permuted runs in Rust. This
assumes the original installation check and its reviewed pins are trusted.
We exercise the same reader on disposable development files in the hosted
controls run.

A CPU MATCH means the reports agree with our recount and the repeated and
permuted scores agree. Differences from Google remain visible. These controls
add zero benchmark pairs. A disagreement gives FAIL 1 and missing or mismatched
evidence gives BLOCKED 2. Even after MATCH we stop at V20 with BLOCKED 2
pending both-device qualification. Suite success alone authorizes neither
a tag nor package publication.

We check core CI and then native references. In `make verify` we use
`gh run view` to inspect each successful `bakery ci-wait` run for the clean
PR or main checkout. The release command accepts main pushes only. Both
readers require each named job and step exactly once, including the native
citation check. We stop at the first unfinished stage.

A failed or timed-out required step or job gives FAIL 1. Missing, duplicate,
skipped or cancelled evidence gives BLOCKED 2. In the release command a
queued or running job gives PENDING 3, as does an absent, unpinned run at the
current main tip. We read the final suite receipt because Make maps nonzero
recipe exits to 2. Suite PASS 0 leaves wheel behavior unmeasured.

[Read-only replay](https://github.com/turian/verifyzimtohrli/actions/runs/49514288389) uses `--ref a2cd2fc66553ef3de61e45d7542570fc0ccef97f --run 49514288389`. This passes suite CI alone and blocks on the missing installed-wheel evidence.

## Publish and verify

```sh
make cite && cargo run --locked --bin release -- --ref "$REF" --tag "$TAG" --suite-only
```
After review we replay the tested tag from a clean checkout with full history. We match the stable version in Cargo and its lockfile, require a dated CFF and check the hosted citation refresh. We trace the extraction workflow’s input paths back to their last first-parent change and require its successful main run with identical inputs.

We record the tag, a permitted offline pass and a deliberate failure. The [development archive check](candidate.md#check-a-development-build) provides no released-wheel evidence. We keep restricted inputs private. [Permissions](permissions.md)
