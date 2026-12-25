# Research guide

The [verification roadmap](https://github.com/turian/verifyzimtohrli/issues/1)
tracks dependencies and open work. Each link below points to the
corresponding question, acceptance criteria and evidence requirements.

## Keep the readings independent

Start the [source audit](https://github.com/turian/verifyzimtohrli/issues/13) and [publication specification](https://github.com/turian/verifyzimtohrli/issues/3) separately.
A reader working from the paper should freeze that interpretation before
opening implementation traces. We can then compare predictions, observed
behavior and unresolved ambiguities in the [profile ledger](https://github.com/turian/verifyzimtohrli/issues/15).

The SHA-256-frozen [publication specification](publication/specification.md) covers
the September 2025 preprint (`arXiv:2509.26133v1`). The subsequent peer-reviewed
journal article ([*JASA Express Letters* 6(10), 105205, Oct 2026](https://doi.org/10.1121/10.0046909))
introduces explicit nonlinear resonator equations (Eqs. 3–4) that differ from
pinned C++ `bca3c9cd`. We track it separately in
[issue #367](https://github.com/turian/verifyzimtohrli/issues/367) so that the frozen
preprint specification and its `SHA256SUMS` remain intact.

## Follow a comparison

| Question | Work items |
| --- | --- |
| What ran and what can we share? | [Pristine builds](https://github.com/turian/verifyzimtohrli/issues/2) and [Distribution permissions](https://github.com/turian/verifyzimtohrli/issues/14) |
| How do we represent measurements? | [Portable schemas](https://github.com/turian/verifyzimtohrli/issues/4) and [Numerical budgets](https://github.com/turian/verifyzimtohrli/issues/17) |
| Where do two executions first differ? | [Filter states](https://github.com/turian/verifyzimtohrli/issues/5), [Resonator and mapping](https://github.com/turian/verifyzimtohrli/issues/16) and [Paths and similarity](https://github.com/turian/verifyzimtohrli/issues/7) |
| Which inputs distinguish the alternatives? | [Synthetic cases](https://github.com/turian/verifyzimtohrli/issues/18) and [Full ODAQ replay with BSU ratings](https://github.com/turian/verifyzimtohrli/issues/6) |
| Would the comparison catch a wrong implementation? | [Independent checker](https://github.com/turian/verifyzimtohrli/issues/19) and [Mutation controls](https://github.com/turian/verifyzimtohrli/issues/20) |
| Do the integrated results preserve channel semantics? | [Application replay](https://github.com/turian/verifyzimtohrli/issues/21) |
| Which local derivatives did we check? | [Gradient protocol](https://github.com/turian/verifyzimtohrli/issues/8) |
| What may we report for the release? | [Prerelease runbook](release.md) and [Exact-wheel qualification](https://github.com/turian/verifyzimtohrli/issues/9) |

## Five-level evidence matrix

We separate five distinct evidence levels so readers never conflate a theorem
about an abstract model with floating-point fidelity, installed wheel identity
or perceptual utility. The proofs and checks link to this checkout. The
measurements below identify the releases that we tested.

| Level | Scope of claim | Evidence and scope | What this level does **not** establish |
| --- | --- | --- | --- |
| **1. Mathematical proofs** | Properties of abstract discrete `Nat`/`Int` models (`choose`, forward-walk progress, uniqueness and incompleteness, score-axiom implications, stereo identities, `metric_state_checked_addition_contract` and *JASA* scalar/norm separations) | We check [selected statements](../comparator.json) from [the model](../VerifyZimtohrli.lean) against [the frozen challenge](../Challenge.lean) using Lean `4.36.0`, six kernels and [mutation checks](../scripts/check_statement.rs). The selected statements include route uniqueness (`route_unique`) and the complete route contract (`runWalk_spec`) of the ranked-grid walk. We allow only `propext`, `Quot.sound` and `Classical.choice`. We separately build the [stereo identities](../PaperChannels.lean) and [audit their axioms](../scripts/check_axioms.rs) outside Comparator. We test the 3 and 4 example in the [Rust stereo reader](../src/bin/odaq.rs). | Floating-point rounding, compiled C++/Python/CUDA implementations, waveform reachability or listener preference |
| **2. Refinement and extraction** | Equality between the path of the extracted Rust walk (`src/alignment_step.rs`) and the path of the ranked Lean model on every grid, plus finite-grid route checks | Pinned Charon `f981ec14` + Aeneas `nightly-2026.12.13-b89ab1e` + Lean `4.36.0` ([`docs/extraction.md`](extraction.md), [`extraction/StepRefinement.lean`](../extraction/StepRefinement.lean)) with four planted mistakes, restoration and six-kernel replay, plus the 689-grid walk bridge ([`docs/walk-bridge.md`](walk-bridge.md)) | Alignment costs and their order, `binary32`/`binary64` front-end arithmetic, PyTorch/CUDA kernels or unrelated Aeneas library modules |
| **3. Floating-point fidelity** | Bitwise or bounded numerical agreement between pinned Google C++ `bca3c9cd` (GCC `14.2.0-bookworm`, static SSE2, `-ffp-contract=off`), Rust models and `torchzimtohrli` (CPU and CUDA) | Fresh-process native repeatability on 129 synthetic pairs (154 channels, [`docs/repeatability.md`](repeatability.md)), FIR/drive traces ([`docs/filter.md`](filter.md)), `19/19` `0 ULP` constant-table and `L4:2` multi-GPU receipts for `torchzimtohrli==0.9.3` ([`tests/constant_tables.rs`](../tests/constant_tables.rs), [`tests/multigpu_receipt.rs`](../tests/multigpu_receipt.rs)), paired CPU controls ([`docs/controls.md`](controls.md)) and numerical bug/boundary witnesses ([`docs/reference-bugs.md`](reference-bugs.md)) | Untested hardware or compiler targets outside the pinned builds, release-wheel qualification across all platforms or training stability |
| **4. Installed artifact identity** | Exact byte identity and provenance of a built sdist/wheel, its installed modules and its bound replay receipts | [`src/bin/candidate.rs`](../src/bin/candidate.rs), [`scripts/stage_candidate.rs`](../scripts/stage_candidate.rs) and [`scripts/replay_candidate.rs`](../scripts/replay_candidate.rs) with archive, module, launcher and receipt tamper controls ([0.9.4 installed wheel](https://github.com/turian/verifyzimtohrli/issues/9#issuecomment-7878203306) and [served files](https://github.com/turian/torchzimtohrli/issues/12#issuecomment-7879848849), historical `0.9.0`–`0.9.3` digests in [`src/releases.rs`](../src/releases.rs); [`docs/candidate.md`](candidate.md), [`docs/release.md`](release.md)) | Correctness of unreviewed upstream dependencies, unseen-device behavior or release qualification without per-version CPU and CUDA receipts |
| **5. Perceptual and training usefulness** | Listener-rating correlation across domains and suitability as a differentiable training objective | Aggregate correlations and ablations across exposed ODAQ (210 trials) and held-out `EARS-EMO-OpenACE` (144) and `NISQA_TEST_FOR`/`P501` (240 each) ([`docs/scientific-findings.md`](scientific-findings.md)), plus narrow local derivative checks ([`docs/gradient.md`](gradient.md)); unseen post-release confirmation ([`docs/holdout.md`](holdout.md)) and general training utility remain **`UNMEASURED`** | Mathematical proofs, extraction or floating-point parity never establish listener preference or training effectiveness |

## Which theorems reach code that runs?

A theorem holds for a mathematical model. We list below what connects each
group to code, and what a reader still has to trust. We prove a link only for
Rust in this repository. Every link to the PyTorch package is an executable
comparison on chosen inputs, never a proof.

| Theorems | Connected to | Check | What remains trusted |
| --- | --- | --- | --- |
| One alignment move and the whole walk: [`step_interior`, `step_boundary`, `walk_path`](../extraction/StepRefinement.lean) | The [Rust loop](../src/alignment_step.rs) that [our alignment](../src/alignment.rs) calls | [Proof about Lean generated from that Rust file](extraction.md), with four planted mistakes | The Rust-to-Lean translators, the costs we pass in, and the [conversion of costs to ordered integers](../tests/alignment_step.rs), which we test |
| Properties of the model's path, such as `runWalk_spec`, `transpose_law`, `stability_gap` and `forward_walk_incomplete_and_suboptimal` | The same Rust loop, because `walk_path` says that it returns the model's path | The proof above, plus [689 small grids with their costs](walk-bridge.md) | The cost recurrence beyond those grids, including its rounding |
| The same path in the installed package | torchzimtohrli 0.9.5 and a pinned commit of its `main` | [Comparison of the wheel's own paths](../src/bin/walk-paths.rs) with the Rust loop, with four wrong walks planted in the wheel | Every input that we did not run, and CUDA |
| Filter bounds, similarity rounding, decay, frequency spacing, stereo identities and metric counters | No code directly | Separate Rust tests of the same ideas, such as the [filter](../tests/resonator.rs) and [similarity](../tests/nsim_sqrt.rs) tests | That the model and the tested code describe the same calculation |
| Consequences of assumptions about any score, such as `triangle_violation`, `ranking_cycle_obstruction`, `polarity_energy` and `causal_suffix` | No code | None | That the scorer satisfies each assumption |

## Separate research work

We compare the [complete route on 689 grids](walk-bridge.md) and check
[the extracted Rust walk](extraction.md) against the independent Lean model.
The second study uses the same Lean release with a pinned extraction backend. On revisions changing
the walk, use `make verify-extraction` to read its hosted result.

[Alignment semantics](https://github.com/turian/verifyzimtohrli/issues/10) and [Resonator bounds](https://github.com/turian/verifyzimtohrli/issues/22) have independent
budgets. Their conclusions must name the precise model and assumptions.
[Research publication](https://github.com/turian/verifyzimtohrli/issues/11) and [A future JAX adapter](https://github.com/turian/verifyzimtohrli/issues/12) can consume
frozen results without changing the package release criteria.

## Working in this checkout

We use `make help` for the front door. We use the [pinned Rust toolchain](../rust-toolchain.toml)
to compile just the [receipt reader](../src/bin/suite.rs) to `target/suite`.
Local checks need `rustc`, Git, `bakery ci-wait`, `gh` and GitHub read
access. When we use rustup from this checkout, its proxy selects the pinned
compiler unless an explicit override takes precedence. We check
`rustup show active-toolchain` and `rustc --version --verbose`. With an
independently staged compiler we check the actual `rustc` on the Make
process’s path against the [toolchain file](../rust-toolchain.toml).
On a pushed revision, `make test` waits for the Rust and Lean checks. `make verify` also waits for the
[native replay](../adapters/reference/README.md). We run expensive checks
on hosted workers. We leave deployment disabled.

### Replaying the metric state on an installed wheel

The [pinned claims workflow](../.github/workflows/pinned-claims.yml) is the authority for this
replay. It takes `observe_metric_state.py` and `verify_wheel.py` from torchzimtohrli commit
`3bfe4d3f4282052256942e57eb884c85b37d80ca`, checks both digests, installs that commit's lock with
the `metrics` extra on Python 3.13.18 and installs the digest-checked 0.9.3 wheel. It names the
environment in `VIRTUAL_ENV` and the wheel digest in `ZIMT_WHEEL_SHA256`. With `observers` naming
that checkout, we pipe the inputs through the observer into the check:

```sh
set -o pipefail
target/debug/metric-state-claims inputs |
  "$VIRTUAL_ENV/bin/python" -IB observers/tools/verification/verify_wheel.py \
    observers/tools/observe_metric_state.py --recipe - |
  tee metric-state-obs.json |
  target/debug/metric-state-claims check \
    --wheel "$VIRTUAL_ENV/torchzimtohrli-0.9.3-py3-none-any.whl" \
    --observer observers/tools/observe_metric_state.py \
    --installation-helper observers/tools/verification/verify_wheel.py
```

A pass prints the package version and the metric module digest that the observer reported.
Setting `VERIFYZIMTOHRLI_METRIC_STATE_OBSERVATION=metric-state-obs.json` for
`cargo test --test metric_state` checks a saved observation again. That test checks the observed
values only, not which wheel, observer or helper produced them.

| Evidence | Where we inspect it |
| --- | --- |
| Scientific studies & benchmarks | [Scientific findings and benchmark characterization](scientific-findings.md) (JASA Oct 2026 blind audit, DTW decomposition, out-of-range OOM cliff, 69-probe psychoacoustic suite, cross-corpus listening validation, L4 speed/memory frontier) |
| Publication only | [Frozen clauses](publication/specification.md) (`arXiv:2509.26133v1`; Oct 2026 *JASA Express Letters* tracked in [#367](https://github.com/turian/verifyzimtohrli/issues/367)), [predictions](publication/predictions.md), [second reading](publication/walkthrough.md) and [review](publication/review.md) |
| Version and authority | [Source audit](source-audit.md), [profile ledger](profiles.md) and [permissions](permissions.md) |
| Reference defects | [Reference bugs, findings, and issues](reference-bugs.md) |
| Native observations | [Compiled target](dispatch.md), [FIR and drive trace](filter.md) and [repeatability](repeatability.md) |
| First disagreement | [Portable records](schema.md), [alignment witnesses](alignment.md) and [comparison CLI](comparison.md) |
| Coverage | [Synthetic inputs](synthetic.md), [ODAQ listening trials](odaq.md), [paired differences](odaq-comparison.md), [post-release confirmation inventory](holdout.md), [unrated FSD50K clips](fsd50k.md) and [gradient protocol](gradient.md) |

## Read the sources together

For a private audit we run [`./context --all`](../context). It prints the reference
material first, then the verifier under review, with explicit boundaries, the
Git revision and file names. We can pipe stdout to `pbcopy` on macOS. The
character count goes to stderr.

We include every regular text file in the local Git HEAD archive with
`--repo`. New paths and extensions appear automatically. We list the path
and byte count for files containing a NUL byte or invalid UTF-8. We omit
symlinks, uncommitted edits and untracked files. We can add individual
references or use `--sources` for all of them.

```sh
./context --latex             # arXiv v1 TeX and bibliography
./context --paper --core      # PDF text, zimtohrli.h and zimtohrli.cc
./context --reference         # Google C++, Go, Python, build scripts and tests
./context --repo --latex --core  # Full verifier and selected sources
```

We check equations in the TeX when PDF extraction loses an exponent. The
Google selection includes Markdown and Python cells from both notebooks.
We omit saved cell outputs, figures, audio and external dependencies.

We compile the reader on first use with Make and the pinned Rust compiler.
We use Git, curl, tar, jq, shasum and, for PDF text, Poppler’s `pdftotext`. We check
SHA-256 on every read and cache downloads in `$XDG_CACHE_HOME/verifyzimtohrli`
(default `~/.cache/verifyzimtohrli`). We keep the output local and
respect each source’s terms.

## Independent statement check

We [review one proof from the statement to the executable control](proof-review.md).

We pin [Rust](../rust-toolchain.toml) for executable checks and
[Lean](../lean-toolchain) for the model. The workflow verifies the Linux
archive by SHA-256. We use the same stable releases in both audio verifiers.
Charon requires a separate compiler nightly for extraction. We evaluate
the compiler, Charon, Aeneas, Lean backend and Mathlib revisions together.
Routine upgrades wait 14 days after publication of the required binaries.
We expedite relevant security and kernel soundness fixes after review.

We install [Bubblewrap 0.13.1](../.github/stage-bubblewrap.rs) only on a temporary
GitHub-hosted Linux worker. After `cargo build --locked --bins`, we run
`target/debug/stage-bubblewrap` from the repository root.
It writes `COMPARATOR_BWRAP` to `GITHUB_ENV` for subsequent steps.
We run `target/debug/check_statement` with Lean 4.36.0.
We follow [Lean Eval’s sandbox setup](https://github.com/leanprover/lean-eval/blob/063acb7e9c63ae1c1a6b40fcecd58c5406796994/scripts/install_bwrap.sh)
and grant namespace creation only to the pinned binary on the temporary worker. We build the default model from source in a
fresh directory and run `lake check`. We use `lake comparator --paranoid`
to compare the frozen statements in [the Lean model](../VerifyZimtohrli.lean)
against the independent [challenge](../Challenge.lean), including the definitions
in the statements. We restrict the [axioms](../comparator.json) to `propext`,
`Quot.sound` and `Classical.choice`. We require all bundled checkers, including
nanoda, to accept the proofs.

We run `N + 4` logged phases in [the statement checker](../scripts/check_statement.rs)
for the `N` [Comparator targets](../comparator.json). We use the original
checkout and `N + 2` mutated copies. We test one weakening per target,
including a restriction of `nsim_rounding_threshold` that excludes the
exact midpoint. We also change the selector to overlook a cheaper estimate.
For each weaker statement we require all six kernels to accept the proof
with the matching challenge. We then restore the independent challenge
and require rejection of that statement by name. The changed selector
passes `lake check` before Comparator rejects its definition.
One final copy proves `diagonal_priority`
with a forbidden fourth axiom. We require rejection of that dependency
and then restore and replay the original with all six kernels.

We [check the same three-axiom policy](../scripts/check_axioms.rs) in the
model and [extraction](../extraction/comparator.json) configurations.
The [extraction replay](extraction.md#would-a-weaker-statement-pass)
covers three theorems and their exported dependencies. The
[full backend audit](https://github.com/turian/verifyzimtohrli/actions/runs/49520210050/job/152457400886)
failed on additional axioms elsewhere in Aeneas. The translation and
public PyTorch call each require separate evidence.

## Checking dependencies

We use uv 0.13.10 in CI and for the maintenance commands. We retired the
earlier `.github/producer-uv.toml` `UV_CONFIG_FILE` override. The
pinned producer checkout (`330367e8`) no longer pins an older `uv`
`required-version` in `pyproject.toml`, and setting `UV_CONFIG_FILE` would
shadow the producer’s 14-day `exclude-newer` cutoff and explicit CPU wheel
index. Both [`scripts/stage_candidate.rs`](../scripts/stage_candidate.rs) and
[`scripts/replay_candidate.rs`](../scripts/replay_candidate.rs) clear any
ambient `UV_CONFIG_FILE` before invoking `uv` while keeping the checked-out
files, lock hashes and locked resolution unchanged.

We run `make check-deps` in CI to check weekly Dependabot coverage, the
14-day cooldown for routine proposals and consistent GitHub Action pins.
We review security updates separately.

We run `make audit` in a trusted checkout with uv and curl. We look
up release tags for action commits and send package names, ecosystems and
versions to [OSV](https://osv.dev/). The [audit script](../scripts/dependencies.rs)
checks registry entries in uv and Cargo locks, pinned experiment requirements,
and Actions. A match makes the command fail so we can review
the affected code. An empty result applies only to the versions we queried
that day. The pinned jsonschema CLI, system packages, toolchain binaries and vendored sources require
separate checks.

## Software citation

We read the software version from `Cargo.toml`.
We keep the author and repository URL in `CITATION.cff`.
Run `make update-citation` to refresh the citation and `make cite` to print
BibTeX for a clean checkout.
CI checks for drift, validates the file
against the [CFF 1.2.0 schema](https://github.com/citation-file-format/citation-file-format/blob/396f738fb025b1d8acdb02a56ffc923f95dc8999/schema.json) and rejects a numeric family name.
Until we set `date-released` in the citation file, the entry describes a
development snapshot. Include a top-level `doi` only for that release.

## Does the installed scorer preserve the alignment tie?

We [replay an observed wrong move](installed-tie.md) that leaves the
distance unchanged. We check the observed path against the Rust model
and compare the original and restored reports.

[Back to the project](../README.md)
