# Does the Rust walk return the model's path?

We check the whole [forward walk](alignment.md), not only its moves. The
[Rust caller](../src/alignment.rs) computes the binary64 cost of every
cell and calls [`walk`](../src/alignment_step.rs). That loop reads the diagonal,
reference-only and estimate-only successors, compares them, calls `step` for
the next cell and stops at the first edge. Its indices are `u32`, and
$(a,b)$ are the **last valid indices**.

## What Lean must check

The [extraction crate](../extraction/Cargo.toml) uses the same Rust file
as the caller. Charon translates the integer and Boolean code.
Aeneas generates its Lean definition. We check three
[refinement statements](../extraction/StepRefinement.lean) against
the independent [ranked model](../VerifyZimtohrli.lean).

- In `walk_path` we take any grid of $a+1$ rows with $b+1$ keys each.
  The walk must neither panic nor overflow. It must return exactly the
  path of `runWalk`, cell by cell. The loop also stops once its path has
  $a+b$ cells. Without that limit, a faulty move such as a return to the origin
  would run forever. The proof shows that the limit never cuts a walk short.
- In `step_interior` we assume $i<a$ and $j<b$ and supply the strict
  comparisons of the three successor ranks. The function must succeed
  and return a pair satisfying `Step`, including its tie priority.
- In `step_boundary` we assume an in-bounds cell on either last index.
  For any comparison bits the function must succeed and return that
  cell. This represents a zero-move stop.

## What the walk theorem assumes

- **Every row is full.** The caller builds all $a+1$ rows with $b+1$ cells.
- **The path fits in memory.** It has at most $a+b+1$ cells, and we require
  that number to fit in `usize`. The caller accepts at most 4,096 cells, so it
  also fits both last indices in `u32`.
- **The keys order the costs.** Extraction does not model floating-point
  numbers, so the walk compares `u64` keys. `order_key` returns the bit
  pattern of a binary64 cost. Among nonnegative finite numbers, a larger
  value has a larger pattern and equal values have equal patterns. `order_key`
  refuses NaN, infinity and every negative sign, including negative zero.
  We [test](../tests/alignment_step.rs) this order around every power of two
  and refuse each of those values. We do not prove it.
- **Equal distances have equal costs.** This matters for ties. The theorem
  follows whatever costs it receives. If rounding gives two equal distances
  different costs, the walk breaks a tie that should exist and the theorem still
  holds. torchzimtohrli 0.9.0 to 0.9.5 [do this on CPU](reference-bugs.md#equal-alignment-costs-rounded-differently-by-position).

## What remains trusted or only tested

- **Trusted:** Charon and Aeneas, which translate the Rust to Lean, and Lean's
  kernel, which checks the proof. Independent kernels replay the proof, so a
  mistake would have to pass all six. The Rust compiler is also trusted.
- **Tested:** the conversion from floating-point costs to keys, and the refusal of NaN,
  infinity and negative signs.
- **Bounded:** our caller refuses a grid of more than 4,096 cells.
- **Compared, not proved:** the PyTorch code, on the 357 cases below.

We leave the cost recurrence and its rounding outside extraction. The
[689-grid replay](walk-bridge.md) compares costs and complete paths on a finite
inventory. Neither study proves waveform reachability or verifies C++,
Torch or CUDA.

## Does the installed package take the same path?

This is a comparison, not a proof. [`walk-paths`](../src/bin/walk-paths.rs) sends
pairs of frame matrices to an installed wheel. An observer returns the
paths that the package's own `align` picked, and the path inside one public
waveform call. We compute the expected paths with the Rust walk. The pairs cover
all 225 binary one-band pairs of one to four frames, 128 longer pairs with
ties, unequal lengths and long unmatched tails, and three pairs with 128 bands
and no ties. That makes 356 pairs and one waveform call.

[pinned-claims.yml](../.github/workflows/pinned-claims.yml) runs this on pull requests
and on `main`, whenever a file it reads changes. It checks two wheels: the published 0.9.5, and one built from
torchzimtohrli `main` at [8c3a9b9](https://github.com/turian/torchzimtohrli/commit/8c3a9b91789cc938fa40684ebb7f9bcdb725a300).
It does not follow `main`. After the next torchzimtohrli release:

- Point the download step at the new wheel, with its version, URL and SHA-256 digest.
- Replace the pinned `main` commit (`path-product`) if the release does not already cover it.
- Leave the new wheel's digest out of `UNEVEN_WHEELS` in [`walk-paths`](../src/bin/walk-paths.rs).
  That list names releases with the known cost failure, so a new release must pass.

We then plant four wrong walks in the wheel: a swapped tie, a wrong neighbor, an
early stop and a jump to the far corner. Each must fail, and the restored wheel
must pass. We also repeat one distance across a grid and require
bit-identical costs. On 0.9.5 with AVX2 or AVX-512 we require the known failure.

## Does the caller hand on what the walk returns?

The walk theorem stops at `walk`. The caller still converts the bounds and
the path, records each decision and returns the result. We state what it
owes on a supplied prefix matrix in
[`loop_contract.rs`](../tests/support/loop_contract.rs). The whole path
equals a Rust restatement of `runWalk`. Each decision starts at the live
cell, records the diagonal, reference-only and estimate-only successor
costs bit for bit, records the margin and moves to the next cell of the
path.

The [caller tests](../tests/alignment_loop.rs) check this on the 689 grids
and on the longest axes under the cell guard. They also compile altered
copies of [`alignment.rs`](../src/alignment.rs) beside the unaltered walk,
and pin the first grid that rejects each copy.

This is a finite comparison, not a proof about the caller. We trust that
the Rust restatement says what Lean's `runWalk` says, and we take the
prefix matrix as given.

## How we challenge the connection

On a staged worker we run `cargo test --locked --offline --test alignment_step`.
The [Rust tests](../tests/alignment_step.rs) call `from_costs` on all 27
triples of ranks from zero through two. For discount $k$ we
supply row-major interior costs $(0,ke,kr,d)$ on a 3 × 3 grid.
At (1,1) the stored successor costs are exactly $(kd,kr,ke)$.
We check all 13 weak orders against integer ranks with explicit tie
priority. We also test adjacent binary64 values, replace each strict
comparison separately by a non-strict one and restore it, and check the
integer guard up to `u32::MAX`.

We budget 25 minutes for the separate [hosted extraction](../.github/workflows/extraction.yml).
With its [pinned tools](../extraction.toml) staged, we run
`target/debug/check_extraction`. The [driver](../extraction/check_step.rs)
regenerates Lean from the original Rust, four altered copies and the
restored source. In each [altered copy](../extraction/controls.rs) we plant one mistake:

- We invert the first comparison of a move.
- We read the wrong neighbor for the estimate-only move.
- We stop one row early.
- We append the far corner to every path.

The [executable control](../extraction/replay_step.rs) runs each copy on one
3 × 4 grid with a three-way tie and requires its own wrong path. The unchanged
proof must then fail inside the theorem that covers the mistake. For the
inverted comparison we also prove a [counterexample](../extraction/StepMutant.lean).
Restoration must reproduce the generated Lean bytes and pass every
proof. We inspect the source, intermediate and generated hashes and
allow only `propext`, `Classical.choice` and `Quot.sound` in the reported
axioms.

## Would a weaker statement pass?

After restoring the Rust source, we check the generated function against
a pinned SHA-256 digest. The [challenge](../extraction/StepChallenge.lean)
imports that function and [frozen rank definitions](../extraction/StepRules.lean).
Its three proof holes serve only to state the questions. The solution imports
neither challenge file. We check the theorem types and the definitions
they use with [Comparator](../extraction/comparator.json).

We use [Lean’s sandboxed Comparator](https://github.com/leanprover/lean4/blob/v4.36.0/src/lake/Lake/CLI/Check.lean#L515-L539)
to export the theorem roots and their dependencies from the challenge
and the solution. We keep the three-axiom policy for every comparison.
The [driver](../extraction/compare_step.rs) requires [six kernel verdicts](../scripts/check_kernels.rs),
including nanoda, on the original and restored solution.

We also tried [checking the whole imported environment](https://github.com/turian/verifyzimtohrli/actions/runs/49520210050/job/152457400886).
That failed. Even with only the refinement as a default target,
`lake check` saw extra axioms in unrelated Aeneas declarations,
including `sorryAx` in `Aeneas.Data.ListN.Test.E3`. We cannot certify
the whole backend. The independent [model check](../scripts/check_statement.rs)
continues to run `lake check` on its complete default targets.

We then add $a=b$ to the hypotheses of `step_interior`, and separately to
those of `walk_path`. This restricts each result to square grids. We require
the weaker proof to pass the default kernel against a separately restricted
challenge before the unchanged challenge rejects that theorem by name. Comparator checks
statement equality before kernel replay, so rejection alone would leave
the validity of the weaker proof untested.

We then restore the statements and replace the boundary proof with a
derivation from a fourth axiom. We require Comparator to identify that
axiom before we restore and replay the original proof.

The workflow records hashes and elapsed time. Run `make verify-extraction`
to read the separate receipt on changes to the extraction files, pins,
Rust step or caller, Lean model, audit scripts or sandbox setup. A missing
receipt leaves [the check](https://github.com/turian/verifyzimtohrli/issues/85)
unmeasured. Replay covers the exported proof dependencies. We still trust
the compiler, Charon and Aeneas translation, exporter and sandbox. We
reuse the built Aeneas library and downloaded Mathlib cache and do not
rebuild every imported module from source.

## Offline run

`make extraction` asks whether the same check holds on a devbox with no access
to GitHub. It reuses the [release driver](../scripts/release_verify.rs) for
staging and then runs the same
[extraction driver](../extraction/check.rs), including the changed Rust branch,
the weaker statement and the fourth axiom. It writes no receipt. A missing or
wrong-version tool or input prints one `BLOCKED` line, and the program exits 2.
A verifier that does not build, or a failed translation or proof check, prints a
`FAILED` line, and the program exits 1. `make` reports exit 2 for both, so the
printed `BLOCKED` or `FAILED` line tells them apart.

The complete offline run has not yet run on any machine. In particular,
`lake exe cache unpack` and the cache coverage check are untested against the
real Mathlib cache.

The target first runs `cargo fetch --locked`, so it needs crates.io or a
filled Cargo cache. We stage these inputs before the job:

| Input | Pin |
| --- | --- |
| `DEVBOX_DATA_DIR`, the export of [the archive manifest](../.devbox/pinned-archives.json) for the tested commit | each entry by SHA-256 or Git revision and tree |
| In that export, the Aeneas release with Charon and the Lean backend, and `charon-pin` | [extraction.toml](../extraction.toml) |
| In that export, the Lean release archive | [extraction.toml](../extraction.toml) |
| In that export, Mathlib and the eight other Lake packages | the manifest, matched against the backend's `lake-manifest.json` |
| `MATHLIB_CACHE_DIR`, the `.ltar` files `lake exe cache get` writes in the pinned backend | Mathlib revision in [extraction.toml](../extraction.toml) |
| Rust in rustup with `rustc-dev`, `rust-src` and `llvm-tools-preview` | `charon.rust` in [extraction.toml](../extraction.toml) |
| Rust for the drivers | [rust-toolchain.toml](../rust-toolchain.toml) |
| bubblewrap, at `COMPARATOR_BWRAP`, `/opt/lean-check/bin/bwrap` or on `PATH` | 0.13.1 |

The cache files and the installed Rust toolchains are trusted as staged. We
check their presence and version, not their bytes.

