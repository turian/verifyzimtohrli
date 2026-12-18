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
journal article ([*JASA Express Letters* 6(10), 105205, Oct 2026](https://doi.org/10.1121/10.0046909)),
which introduces explicit nonlinear resonator equations (Eqs. 3–4) differing from
pinned C++ `bca3c9cd`, is tracked separately in
[issue #367](https://github.com/turian/verifyzimtohrli/issues/367) so the frozen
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

## Separate research work

We compare the [complete route on 689 grids](walk-bridge.md) and check
[one extracted Rust step](extraction.md) against the independent Lean model.
The second study uses the same Lean release with a pinned extraction backend. On revisions changing
the step, use `make verify-extraction` to read its hosted result.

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

| Evidence | Where we inspect it |
| --- | --- |
| Scientific studies & benchmarks | [Scientific findings and benchmark characterization](scientific-findings.md) (JASA Oct 2026 blind audit, DTW decomposition, out-of-range OOM cliff, 69-probe psychoacoustic suite, cross-corpus listening validation, L4 speed/memory frontier) |
| Publication only | [Frozen clauses](publication/specification.md) (`arXiv:2509.26133v1`; Oct 2026 *JASA Express Letters* tracked in [#367](https://github.com/turian/verifyzimtohrli/issues/367)), [predictions](publication/predictions.md), [second reading](publication/walkthrough.md) and [review](publication/review.md) |
| Version and authority | [Source audit](source-audit.md), [profile ledger](profiles.md) and [permissions](permissions.md) |
| Reference defects | [Reference bugs, findings, and issues](reference-bugs.md) |
| Native observations | [Compiled target](dispatch.md), [FIR and drive trace](filter.md) and [repeatability](repeatability.md) |
| First disagreement | [Portable records](schema.md), [alignment witnesses](alignment.md) and [comparison CLI](comparison.md) |
| Coverage | [Synthetic inputs](synthetic.md), [ODAQ listening trials](odaq.md), [paired differences](odaq-comparison.md), [post-release confirmation inventory](holdout.md) and [gradient protocol](gradient.md) |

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
to compare the [diagonal tie rule and two score implications](../VerifyZimtohrli.lean)
against the independent [challenge](../Challenge.lean), including the definitions
in the statements. We restrict the [axioms](../comparator.json) to `propext`,
`Quot.sound` and `Classical.choice`. We require all bundled checkers, including
nanoda, to accept the proofs.

We test five separate copies. Three weaken one statement each by requiring equal
axial costs, adding symmetry or adding totality. A fourth changes the selector
to overlook a cheaper estimate. All four pass `lake check`, and we require
Comparator to reject each weakened statement and the changed definition. A fifth
proves `diagonal_priority` with a forbidden fourth axiom. We require rejection
of that dependency and replay the original with all six kernels.

We [check the same three-axiom policy](../scripts/check_axioms.rs) in the
model and [extraction](../extraction/comparator.json) configurations.
The [extraction replay](extraction.md#would-a-weaker-statement-pass)
covers two theorems and their exported dependencies. The
[full backend audit](https://github.com/turian/verifyzimtohrli/actions/runs/49520210050/job/152457400886)
failed on additional axioms elsewhere in Aeneas. The translation and
public PyTorch call each require separate evidence.

## Checking dependencies

We use uv 0.13.10 in CI and for the maintenance commands. For historical
producer checkouts we select the [patched installer](../.github/producer-uv.toml)
through `UV_CONFIG_FILE`. The checked-out files and their lock hashes remain
unchanged. We still require locked resolution.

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
