# Prerelease runbook

## Scope

We release verifier source and reviewed evidence by annotated Git tag and GitHub Release. The [producer](https://github.com/turian/torchzimtohrli/issues/12) owns package registry publication. [Exact-wheel qualification](https://github.com/turian/verifyzimtohrli/issues/9) qualifies exact wheel bytes.

For this release we use [Google’s full ODAQ benchmark](https://github.com/turian/verifyzimtohrli/issues/6)
as our real-audio comparison. We defer other datasets and the
[192-pair, 32-reference holdout](holdout.md) until after release. ODAQ has
already been evaluated upstream. We make no claim about unseen sources.

We check [GPU architecture coverage](gpu-sweep.md) separately from full
qualification. A partial replay cannot authorize a release.

## Coordinate the pair

The latest release is
[0.9.10](https://github.com/turian/verifyzimtohrli/releases/tag/v0.9.10), and the
[citation](../CITATION.cff) names it. For 0.9.9 we skipped 0.9.8, so that this pair shared a version with
torch2fmodel and verify2fmodel. We check the
[split Python requirements and GPU declaration](candidate.md) independently
in each archive. The installed loader probe remains bound to the supplied
wheel digest. The [application recount](application.md) continues to require
separate worker and product pins. A version bump alone cannot authorize
a new worker label or transfer 0.9.4 measurements to the candidate.

We use the same version tag in both repositories. We link the two GitHub Releases in
both directions and identify the tested bytes by SHA-256. The
[PyPI workflow](https://github.com/turian/torchzimtohrli/blob/main/.github/workflows/publish.yml)
requires the product tag, staged commit and Torch main to agree. From 0.9.10 on
we also run [`cpu-loops`](candidate.md) on the retained wheel before publication. We hold
Torch main at the frozen revision through the download check. We keep one
[freeze record](https://github.com/turian/torchzimtohrli/issues/25) for the
product commit, manifest, sdist and wheel hashes. The
[qualification record](https://github.com/turian/verifyzimtohrli/issues/9)
names the exact verifier and observer commits used, the reference builds,
the policy and the run IDs. We report later checks separately, including
any changed verdicts and known failures.

The coordinating agent waits for the retained files to pass a clean restore.
It then starts independent CPU and CUDA runs on approved workers using
the same wheel and frozen inputs. Each agent records the device, environment,
start and finish times, elapsed time, verdict and first discrepancy. We
release workers after collecting the permitted evidence, including on failure.
We keep timing runs on the agreed dedicated hardware free of competing jobs.
A missing worker leaves its result unmeasured. We schedule publication only
after both results, the rights review and owner approval of the exact hashes.

When advancing the pair to a new version, we land the `verifyzimtohrli`
version-compatibility update first so [`src/bin/tie.rs`](../src/bin/tie.rs) and
[`src/bin/candidate.rs`](../src/bin/candidate.rs) accept both the prior pinned
release and the target version. Every bump also changes
[`fuzz/Cargo.lock`](../fuzz/Cargo.lock) and [`tests/application.rs`](../tests/application.rs).
The [product release guide](https://github.com/turian/torchzimtohrli/blob/main/docs/release.md#coordinate-the-pair)
lists the other files. Only after that verifier commit merges do we
update the `verifyzimtohrli` pin in
[torchzimtohrli’s CI workflow](https://github.com/turian/torchzimtohrli/blob/main/.github/workflows/ci.yml)
alongside the version bump in `torchzimtohrli`. This order keeps the pinned
development archive check in `verifyzimtohrli` green while unblocking the
`torchzimtohrli` release bump.

## Prepare

We set the target version once and run the checks in the same shell. To avoid
long GitHub Actions release-verification jobs, we can run release verification
on a Linux devbox via `make release-verify` and verify its receipt with
`scripts/release.rs`:

```sh
set -eu
VERSION="${next_version:?target release version, e.g. 0.9.1}"
TAG="v$VERSION"
REF=$(git rev-parse HEAD)
WORK=$(mktemp -d)
SEED="$WORK/pins"
OUT="$WORK/result"
devbox pinned-archives -out "$SEED" "turian/verifyzimtohrli@$REF"
devbox run -provider hetzner -workload lean-release-verify -fresh -expect os=debian-13 -timeout 6h -data-in "$SEED" -data-out "$OUT" "turian/verifyzimtohrli@$REF" -- make release-verify
```

After the devbox run finishes, we obtain `$RECEIPT_SHA256` from the
**independent published record**, such as the operator or judge's devbox run
receipt or log, or the GitHub issue comment that posted the result. We never
take it from the `release-verify.sha256` sidecar shipped next to
`release-verify.json`. That sidecar only checks transfer integrity, so using it
here would be circular.

The digest alone does not show that anyone ran the job. A well-formed
hand-written receipt passes with its own digest. We therefore also pass
`--devbox-run-receipt`, the JSON that `devbox run` saved for this run, with its
`.log` beside it. `devbox run` prints both paths when it finishes. We copy them
from the machine that started the run, never from `$OUT`. The gate checks that
the two records agree.

- The run receipt names this repository, `$REF` and exactly `make release-verify`,
  with a result of `PASS`, a job exit of 0 and an unmodified devbox build.
- The log contains exactly one `release-verify: PASS` line with this commit,
  run ID and receipt SHA-256, and devbox's own `PASS` line for the commit.
- The job's start and finish lie within the run.
- For a `box:` run ID, the host name in it is the server devbox recorded.

A match ends in `stage=unsigned-devbox-record`, never in the `stage=complete` of
the GitHub Actions path. devbox signs neither file, so someone who writes the
receipt, the run receipt and the log can still forge a match. The verdict rests on
whoever copied the record. With `--v20` the last line names only the wheel review,
so we read `devbox-run-record MATCH authenticated=no` above it. The GitHub Actions
path reads its results from GitHub instead of from supplied files. The same
assurance here needs a record that devbox signs with a key the release operator
cannot use ([verifyzimtohrli#298](https://github.com/turian/verifyzimtohrli/issues/298)).

Verification requires `--devbox-receipt-sha256`. Omitting it
fails while the command line is parsed, with a usage error on stderr, exit `2`
and no `BLOCKED` line on stdout. Omitting `--devbox-run-receipt` gives `BLOCKED` 2
at `stage=devbox-run-record`. Whenever the receipt records an external (non-`box:`)
run identity, verification also requires `--devbox-run-id` to match
it. When installed `devbox` does not export `DEVBOX_RUN_ID` or `DEVBOX_TRACE_ID`,
`make release-verify` derives `box:<hostname>:<started_utc>:<pid>`, which the
run record covers. We set `$RUN_RECEIPT` to the copied JSON and verify the receipt.
We pass `--devbox-run-id` only when `DEVBOX_RUN_ID` is set, so that a `box:`
run does not stop `set -u` on an unbound variable.

```sh
cargo run --locked --bin release -- \
  --ref "$REF" \
  --devbox-receipt "$OUT" \
  --devbox-receipt-sha256 "$RECEIPT_SHA256" \
  --devbox-run-receipt "$RUN_RECEIPT" \
  ${DEVBOX_RUN_ID:+--devbox-run-id "$DEVBOX_RUN_ID"} \
  --suite-only
```

To inspect receipt formatting, pins, step ordering and timing consistency
without an independent execution digest, we use `--check-receipt-structure`.
This check is non-authoritative. A well-formed receipt prints
`receipt-structure STRUCTURE_ONLY` and exits 4, which no verdict uses (0 is
PASS, 1 FAIL, 2 BLOCKED and 3 PENDING). A failed step exits 1 and missing or
inconsistent evidence exits 2. It never returns authoritative `PASS`.

```sh
cargo run --locked --bin release -- \
  --ref "$REF" \
  --devbox-receipt "$OUT" \
  --check-receipt-structure
```

`make release-verify` fails closed on macOS (`Darwin`, exit `2` `BLOCKED`) so
heavy Rust, Lean, extraction and native builds never run on a laptop. On a
Linux devbox or approved Linux worker, `make release-verify` takes these steps.

1. It requires a clean checkout.
2. It runs an explicit setup phase. Setup requires `jq`, Python 3.11 or newer and, without
   `DEVBOX_DATA_DIR`, a running Docker. It verifies active `rustc`/`cargo`
   against `rust-toolchain.toml`, builds binaries offline, probes Bubblewrap
   and hashes its binary before any Lean check, and stages the pinned Lean/Lake
   toolchain. It also stages the pinned CFF 1.2.0 schema and `jsonschema-cli 0.61.2`,
   and the pinned Charon, Aeneas and Mathlib extraction backend while writing
   and checking `backend.sha256` for `lake-manifest.json`. The receipt states
   the pinned archive digests, so setup always unpacks Lean, the validator and
   Aeneas from archives it has hashed. It ignores preinstalled or preset copies.
3. It runs five timed verification phases in exact order (`rust_tests`, `lean_build`,
   `lean_checks`, `extraction` and `native_smoke`).
4. It rechecks that `HEAD` and the working tree stayed clean. Before the first
   phase, `release_verify` also exits `2` `BLOCKED` when it was built from another
   commit or from a modified tree, so an old executable run by hand signs nothing.
5. It writes canonical JSON `release-verify.json`
   (schema `devbox-release-verify-v1`) plus `release-verify.sha256` into `OUT_DIR`,
   `DEVBOX_OUT_DIR`, `DEVBOX_DATA_OUT` or `target/release-verify` (in that order).

`make release-verify` exits 2 for both FAIL and BLOCKED, because GNU make
reports any failed recipe as 2. Read the result from `release-verify.json` with
`cargo run --locked --bin release -- --ref "$REF" --devbox-receipt "$OUT" --check-receipt-structure`,
which exits 1 for a failed step and 2 for missing or inconsistent evidence. A blocked setup writes no receipt and prints `BLOCKED`
with the reason. `make release-verify` first removes the receipt and sidecar that an
earlier run left in the same directory, so a blocked run cannot leave an old PASS there.
`release_verify` run by hand does the same once it has read its arguments. A wrong argument
stops it before it knows the directory, and then the old files stay.

If its output closes, for example a closed pipe or a full disk, the run continues and still
writes its receipt. It then exits `4`, which make reports as 2, because some output was
lost. We never read that as a PASS. A phase that needs the lost output can still fail, and
the receipt then records FAIL. Closing the terminal itself still kills the run, and no
receipt is written.

During `native_smoke`, `make release-verify` invokes
`native_repeat --allow-non-hosted-baseline` so exact fresh-process
repeatability runs on a genuine Linux `x86_64` devbox without spoofing
`GITHUB_ACTIONS=true`. Fresh-process repeatability must pass bit-for-bit.
Outside pinned GitHub-hosted Linux X64 runners, `repeat.json` records
`baseline_applicability: "NOT_APPLICABLE"` and `cross_run.status: "NOT_APPLICABLE"`.
On GitHub Actions the check still enforces the historical baseline.

We bind the staged inputs to this commit and to the SHA-256 of
`.devbox/pinned-archives.json`. The controller stages the toolchain archives,
native sources and Git packs. We check the split files and their joined bytes,
restore the Lake packages at the specified commits and record the staging
receipt digest in `inputs.devbox`. We keep rustup and Cargo in a temporary
directory. Rust components, crates, PyPI wheels and the Mathlib cache still
need their approved download hosts. A missing staged input blocks the run.

The native build needs the Debian C++ compiler in the
[verification profile](https://github.com/turian-2027/devbox/issues/1386).
We record its bubblewrap runtime separately from the hosted comparison image.
Work on one receipt schema shared with `verify2fmodel` and on a signed devbox run
record is tracked in
[verifyzimtohrli#298](https://github.com/turian/verifyzimtohrli/issues/298)
(paired with [verify2fmodel#237](https://github.com/turian/verify2fmodel/issues/237)).

The GitHub Actions receipt path remains available for PR checks and backwards
compatibility:

```sh
cargo run --locked --bin release -- --ref "$REF" --suite-only
```

We freeze the suite revision, reference builds, [ODAQ manifest and decoder
receipt](odaq.md#verify-the-decoder-receipt), required cases and independent
[CPU and CUDA budgets](https://github.com/turian/verifyzimtohrli/issues/17)
before testing the candidate. We justify tolerances independently of the
[development residuals](odaq-comparison.md). The full study includes
noncommercial material. If any source terms preclude the intended use,
we report BLOCKED. Neither the 119-row license screen nor eight-second
timing excerpts can replace the full study.

For ODAQ staging we fetch the two 2024 cohorts from the verified Hugging Face
dataset [`turian/ODAQ-Collection`](https://huggingface.co/datasets/turian/ODAQ-Collection/tree/64f2f2e7f8bc43a788d534a6c95a1372eacccf3b)
at full 40-character commit `64f2f2e7f8bc43a788d534a6c95a1372eacccf3b` as the
primary source (see [ODAQ source selection](odaq.md#select-the-input-source-in-native-references)).
Direct Zenodo acquisition is strictly opt-in via `odaq_source=zenodo` and never
runs automatically as a fallback on Hub failure.

We run these checks from a clean merged checkout. Before tagging we match
the version in the root Cargo package, its lock entry, the Lake package and
the dated `CITATION.cff` to `$VERSION`. We keep Cargo publishing disabled.
We distribute the Lean package through Lake and the Rust command from Git.
PyPI is for Torch. We track [crates.io readiness](https://github.com/turian/verifyzimtohrli/issues/206)
separately. Lake consumers can use the Git revision before Reservoir indexing.

## Follow progress

We run `make verify` to follow the hosted checks. While we wait, stderr
shows the active workflow, completed count and elapsed time every 30 seconds.
The final `suite: PASS 0` covers hosted checks only.

In the hosted Lean log we count `N + 4` phases for the `N` theorem names in
[`comparator.json`](../comparator.json). We use [the statement checker](../scripts/check_statement.rs)
to check the original, reject one weakening per target, a changed selector
and an extra axiom, then recheck the original. We estimate the time left from the first completed
phase onward.
For [standalone Torch scoring](https://github.com/turian/torchzimtohrli/blob/main/docs/odaq.md#diagnose-a-private-run)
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

We require `identity: MATCH` and `source_modules_checked: 12`. We retain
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
4. We check that gradient requests preserve the graph on short windows.
   We defer accelerated backward and the broader
   [derivative study](gradient.md).

### Which kernels did the installed wheel run?

We now require a separate synthetic loader probe of the **same wheel** in
the `v20-review-v2` review. We copy [the observer](https://github.com/turian/torchzimtohrli/blob/5a8a4be76c7bc45a12b2fd98e329900812f220d1/tools/verification/gpu_loader.py)
from the independent commit `5a8a4be76c7bc45a12b2fd98e329900812f220d1`
and record that commit as `gpu_loader_observer` in `review.json`. With
TorchMetrics, NumPy and CUDA bindings installed, we run in a fresh process
outside the checkouts.

```console
python -I gpu_loader.py "$WHEEL" > gpu-loader.json
```

We bind the file digest in `review.json` under `files["gpu-loader.json"]`
before obtaining the independent review digest. [The reader](../scripts/gpu_loader.rs)
checks the observer path and source hash, the wheel and both waveform hashes,
then requires separately loaded frontend and walk modules. We count completed
kernel calls through the actual handles followed by device synchronization.
We check the automatic dispatch alongside explicit fused execution, the
ambient device around each call and the distance sums of the one-lane and
two-lane replicas before and after merging. Missing or malformed evidence
blocks review. An eager fallback, absent execution or unknown module format
fails the check. This probe cannot identify the kernels used by a different
process in the private study.

For the [published 0.9.4 wheel](https://pypi.org/project/torchzimtohrli/0.9.4/)
we measured two cells with CUDA driver API 13.5 and NVRTC 13.0.
The [two L4 devices](../verification/gpu-loader-0.9.4-l4.json) exercised
`sm_89` on device 1 with device 0 current. The
[A100 PCIe](../verification/gpu-loader-0.9.4-a100.json) exercised `sm_80`.
Both loaded CUBIN for both modules. H100/H200, driver package 580 and
PTX JIT remain unmeasured here. The driver API level does not identify a
driver package build. The earlier 0.9.3 table and multi-GPU records lack
observer path and digest. We check their exact recorded environments and
preserve those limits on their provenance.

The `v20-review-v2` receipt covers the released artifacts. It makes no claim
about downstream compatibility. Before adopting the wheel, we run the
[application replay](application.md) in
[audio-factors](https://github.com/turian-2027/audio-factors/issues/7315).

### How do we read the private review?

We run the reader from a clean checkout at `$REF`, with the private directory
kept immutable and `REVIEW_SHA256` taken from an independent record of the
review.

```sh
cargo run --locked --bin release -- --ref "$REF" --v20 "$DIR" "$WHEEL_SHA256" "$REVIEW_SHA256"
```

The reader gives BLOCKED 2 when `HEAD` differs from `$REF`, or when evidence is
absent, mistyped or bound to other inputs. This includes a report without
`source_modules_checked: 12`. A recorded failure in a reader exit, scaling or
rank count, repeat flag, named check, loader probe or review verdict gives
FAIL 1. The suite receipts are read first, as described below.

`review.json` is compact JSON with schema `v20-review-v2`. It names `ref`, and
it repeats the suite evidence that this run read. On the hosted path `ci` and
`native` hold the run URLs that the reader prints. With `--tag`, `extraction`
holds the extraction run URL as well. With `--devbox-receipt`,
`devbox_receipt_sha256` takes the place of these URLs. The
[reader fixture](../scripts/release.rs),
`review_binds_the_installed_wheel_and_both_fresh_device_runs`, shows the layout
of the directory.

Attachment integrity differs from independent judgment. The reader checks that
the audit archives and the inventory, reference, controls, gradient and timing
attachments are non-empty files with their recorded digests, and that each
named check records a run and a verdict. It does not read their contents or
establish that the review was independent. A PASS supplies no missing device,
timing result, application replay or approval.

We record the freeze pins, suite and reference revisions, inventory and
policy digests, environments, run IDs and first outstanding step on the
[exact-wheel qualification issue](https://github.com/turian/verifyzimtohrli/issues/9). We keep restricted
inputs, predictions, replay witnesses and private worker details out of
public artifacts.

For timing we use the approved CCX53 and A100-SXM4 40 GB
[dedicated profiles](https://github.com/turian/torch2fmodel/issues/244).
We track the custom-CUDA verification matrix (architecture coverage across
`sm_75..sm_120`, older-driver/newer-NVRTC H200 compatibility,
`compute-sanitizer` checks and `2×L40S` multi-GPU runs) and independent GPU
provenance checks in
[torchzimtohrli#246](https://github.com/turian/torchzimtohrli/issues/246) and
[verifyzimtohrli#274](https://github.com/turian/verifyzimtohrli/issues/274).
For `torchzimtohrli==0.9.3`, we verify two receipts offline.
[`tests/multigpu_receipt.rs`](../tests/multigpu_receipt.rs) checks the pin-keyed
two-GPU `L4:2` receipt for non-current-device use (`cuda:1` and bidirectional
`cuda:0`), zero-launch mixed-device rejection, `Zimtohrli.merge_state`, and
`CUDAGraph` capture
([`verification/multigpu-receipt-0.9.3.json`](../verification/multigpu-receipt-0.9.3.json),
[verifyzimtohrli#394](https://github.com/turian/verifyzimtohrli/issues/394)).
[`tests/constant_tables.rs`](../tests/constant_tables.rs) checks the full
19-table `0 ULP` CPU-vs-CUDA SHA-256 audit and the analytical `K_FREQ` ERB audit
([`verification/constant-tables-receipt-0.9.3.json`](../verification/constant-tables-receipt-0.9.3.json),
[verifyzimtohrli#395](https://github.com/turian/verifyzimtohrli/issues/395)).
The 19 tables cover `torch` and `cuda_fused`, with 8 direct frontend GPU buffers
plus 11 shared Python pipeline tables copied onto `cuda:0` under the fused
pipeline configuration.

### Search for differences from Google

We run the [shrinking search](comparison.md#search-for-a-difference-and-shorten-it) on the
commit to be released and record the verdict with the Modal run and its cost. We also run it
when we change the reference pin.

## Decide

With a devbox receipt directory or `release-verify.json` file plus the
`$RECEIPT_SHA256` and `$DEVBOX_RUN_ID` recorded in the independent run record
(such as the operator or judge's devbox receipt or posted issue comment), we
pass `--devbox-receipt`, `--devbox-receipt-sha256` and `--devbox-run-id` to
`scripts/release.rs`, with devbox's own [run record](#prepare) as
`--devbox-run-receipt`:

```sh
cargo run --locked --bin release -- \
  --ref "$REF" \
  --devbox-receipt "$OUT" \
  --devbox-receipt-sha256 "$RECEIPT_SHA256" \
  --devbox-run-receipt "$RUN_RECEIPT" \
  ${DEVBOX_RUN_ID:+--devbox-run-id "$DEVBOX_RUN_ID"}
```

A failed, signal-terminated or timed-out step or `FAIL` verdict gives FAIL 1.
A missing external `--devbox-receipt-sha256`, a missing or disagreeing devbox run
record, unpinned external `run_id`, non-main commit, out-of-order steps, contradictory timings, or a missing,
skipped, blocked, cancelled, duplicate, unknown, tampered, wrong-commit,
wrong-pin, wrong-run-id, duplicate-key, non-canonical or non-finite-timing
receipt gives BLOCKED 2.

When `--devbox-receipt` is supplied without `--check-receipt-structure`,
`scripts/release.rs` runs offline without `gh` or `bakery`. It requires an
externally supplied `--devbox-receipt-sha256`, plus `--devbox-run-id` whenever
the receipt records a non-`box:` external run identity, and devbox's run record. It
compares the run record as described under [Prepare](#prepare) and performs these checks.

- It checks locally via Git that `$REF` is reachable on `origin/main`. Run
  `git fetch origin main` first. Without `origin/main` it reports BLOCKED 2,
  even if local `main` contains `$REF`.
- It loads `rust-toolchain.toml`, `lean-toolchain`, `extraction.toml` and
  `adapters/reference/pins.json` at `$REF`.
- It verifies the `release-verify.sha256` sidecar (transfer integrity)
  together with `--devbox-receipt-sha256` and `--devbox-run-id`.
- It parses `release-verify.json` with duplicate-key rejection and enforces
  canonical JSON.
- It verifies `schema == "devbox-release-verify-v1"`, `repository`, exact
  `commit == $REF`, non-empty `run_id` and `environment.os == "linux"`.
- It verifies probed Bubblewrap sandbox metadata (`binary`,
  `mode == "bubblewrap-userns-net"`, `sha256`), exact pinned
  `rustc`/`cargo`/`lean`/`lake` versions, and exact `extraction_pins` and
  `inputs` digests.
- It requires valid ordered UTC timestamps and finite non-negative
  `setup_duration_s`, `run_duration_s`, `total_duration_s` and per-step timings.
- It checks timing consistency. `total_duration_s` must lie within `0.01s` of
  `setup_duration_s + run_duration_s`. The sum of step durations must agree with
  `run_duration_s` within `0.05s` underflow and `2.0s` overhead. Monotonic
  `total_duration_s` must agree with wall-clock `finished_utc - started_utc`
  within `2.0s` shortfall and `10.0s` overhead. Skipped steps must have `0.0s`
  duration.
- It requires all five required steps in exact order (`rust_tests`, `lean_build`,
  `lean_checks`, `extraction` and `native_smoke`) exactly once with consistent
  `exit_code` and `signal` fields.

Structural inspection without an independent execution digest uses
`--check-receipt-structure`. That mode is mutually exclusive with release
qualification flags (`--suite-only`, `--tag`, `--v20`, `--cpu-replay`) and
reports `receipt-structure STRUCTURE_ONLY` with exit 4, never an authoritative
`PASS`.
With `--v20`, `review.json` binds the verified `devbox_receipt_sha256` in place
of hosted workflow URLs.

Without `--devbox-receipt`, `scripts/release.rs` reads exact-main GitHub
Actions receipts:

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
evidence gives BLOCKED 2. Even after MATCH we stop at exact-wheel qualification with BLOCKED 2
pending both-device qualification. Suite success alone authorizes neither
a tag nor package publication.

We check core CI and then native references. In `make verify` we use
`gh run view` to inspect each successful `bakery ci-wait` run for the clean
PR or main checkout. The release command accepts main pushes only. Both
readers require each named job and step exactly once, including the Lake
metadata and consumer import check and the native citation check. We stop at the
first unfinished stage.

A failed or timed-out required step or job gives FAIL 1. Missing, duplicate,
skipped or cancelled evidence gives BLOCKED 2. There is one exception. A pull
request into main that changes none of the replay's inputs records the replay
step as skipped. `make verify` accepts that for a pull request run only and
prints `replay: SKIPPED`, so a PASS there does not say the replay ran. The
release command reads main pushes, which replay, and does not accept a skip. In the release command a
queued or running job gives PENDING 3, as does an absent, unpinned run at the
current main tip. We read the final suite receipt because Make maps nonzero
recipe exits to 2. Suite PASS 0 leaves wheel behavior unmeasured.

[Read-only replay](https://github.com/turian/verifyzimtohrli/actions/runs/49514288389) passed suite CI and stopped at the missing installed-wheel evidence.

## Publish and verify

After approval we check the annotated tag against the reviewed verifier
commit. We use a clean checkout with full history on the build worker.

```sh
test "$(git cat-file -t "refs/tags/$TAG")" = tag
test "$(git rev-parse "refs/tags/$TAG^{commit}")" = "$REF"
make cite && cargo run --locked --bin release -- \
  --ref "$REF" \
  --devbox-receipt "$OUT" \
  --devbox-receipt-sha256 "$RECEIPT_SHA256" \
  --devbox-run-receipt "$RUN_RECEIPT" \
  ${DEVBOX_RUN_ID:+--devbox-run-id "$DEVBOX_RUN_ID"} \
  --tag "$TAG" \
  --suite-only
```

For the GitHub Actions fallback, omit `--devbox-receipt`, `--devbox-receipt-sha256`, `--devbox-run-receipt` and `--devbox-run-id`. We match the stable version in Cargo, its lockfile and `lakefile.toml`, require a dated CFF and check the hosted citation refresh. On the hosted path we also trace the extraction workflow’s input paths back to their last first-parent change and require its successful main run with identical inputs.

We record the tag, a permitted offline pass and a deliberate failure. The [development archive check](candidate.md#check-a-development-build) provides no released-wheel evidence. We keep restricted inputs private. We check [redistribution permissions](permissions.md).

### Check the public package from an empty directory

We run this block in a subshell from the verifier checkout on the pinned
toolchains. Before running it we set `PIN="$REF"` for rehearsal or
`PIN="$TAG"` after tagging. Both must resolve to the same commit.

```sh
(
set -eu
case "$PIN" in
  "$REF") flag=--rev ;;
  "$TAG") flag=--tag ;;
  *) exit 1 ;;
esac
URL=https://github.com/turian/verifyzimtohrli.git
WORK=$(mktemp -d)
cp lean-toolchain rust-toolchain.toml "$WORK/"
cd "$WORK"
cargo install --locked --git "$URL" "$flag" "$PIN" --bin synthetic --root "$WORK/install" verifyzimtohrli
./install/bin/synthetic check
printf '%s\n' 'name = "consumer"' '[[require]]' 'name = "verifyzimtohrli"' "git = \"$URL\"" "rev = \"$PIN\"" '[[lean_lib]]' 'name = "Consumer"' > lakefile.toml
printf '%s\n' 'import VerifyZimtohrli' '#check VerifyZimtohrli.choose' > Consumer.lean
lake update
test "$(git -C .lake/packages/verifyzimtohrli rev-parse HEAD)" = "$REF"
lake build Consumer
)
```

We copy `lean-toolchain` before resolving dependencies so Lake uses the
same compiler without a restart. The generator checks 129 distinct input
pairs and computes no scores. The Lake consumer
checks that a separate project can import the model. We also download
the GitHub source archive, unpack it on a fresh worker and repeat
`cargo test --locked --workspace` and `lake build` there. The archive has no
Git history, and four tests need a repository, so we first make one:

```sh
git init -q . && git add -A -f && git -c user.name=archive -c user.email=archive@localhost commit -qm archive
```

For v0.9.9, `cargo test --locked --workspace` then gave 890 passed, 0 failed and 17 ignored
(`MEASURED`, [recorded with the release](https://github.com/turian/torchzimtohrli/issues/12#issuecomment-8153719243)).
We record those results separately from wheel qualification. We link the
[product release procedure](https://github.com/turian/torchzimtohrli/blob/main/docs/release.md)
and publish only material cleared for redistribution.
