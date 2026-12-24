# Does one Rust step satisfy the ranked walk?

We isolate one decision in [the forward walk](alignment.md). The
[Rust caller](../src/alignment.rs) reads the stored binary64 costs of
the diagonal, reference-only and estimate-only successors, in that order.
It passes three strict comparisons to [`step`](../src/alignment_step.rs).
For costs $d,r,e$ these are $r<d$, $e<r$ and $e<d$. The remaining inputs
are the current indices $(i,j)$ and the **last valid indices** $(a,b)$,
all `u32`. The caller stops before reading successors at either edge.

## What Lean must check

The [extraction crate](../extraction/Cargo.toml) uses the same Rust file
as the caller. Charon translates the integer and Boolean function.
Aeneas generates its Lean definition. We check two
[refinement statements](../extraction/StepRefinement.lean) against
the independent [ranked model](../VerifyZimtohrli.lean).

- In `step_interior` we assume $i<a$ and $j<b$ and supply the strict
  comparisons of the three successor ranks. The function must succeed
  and return a pair satisfying `Step`, including its tie priority.
- In `step_boundary` we assume an in-bounds cell on either last index.
  For any comparison bits the function must succeed and return that
  cell. This represents a zero-move stop.

We assume the bits preserve the ordering of finite costs, including
ties. The [sentinel assumptions](lean.md#what-we-assume) apply when
relating ranks to Google’s walk. We leave the prefix recurrence, floating
comparisons, index conversion and enclosing loop outside extraction.
The [689-grid replay](walk-bridge.md) checks complete paths on a finite
inventory. Neither study proves waveform reachability or verifies C++,
Torch or CUDA.

## Can the caller misuse a correct step?

We state what the loop owes on a supplied prefix matrix in
[`loop_contract.rs`](../tests/support/loop_contract.rs). The whole path,
from the origin to the first edge, equals a Rust restatement of
`runWalk`. Each decision starts at the live cell, records the diagonal,
reference-only and estimate-only successor costs bit for bit, and moves
to the next cell of the path.

The [caller tests](../tests/alignment_loop.rs) check this on the 689
grids and on the longest axes under the cell guard. They also compile
altered copies of [`alignment.rs`](../src/alignment.rs) beside an
unaltered step, and pin the first grid that rejects each copy. A wrong
neighbor read passes the caller's own tie check, because its flags and
recorded costs agree with each other. With that check removed, a changed
tie on the 3 × 3 zero grid changes the route while both routes give
distance zero.

This is a finite comparison, not a proof about the loop. We trust that
the Rust restatement says what Lean's `runWalk` says, and we take the
prefix matrix as given. The loop, the neighbor reads and the index
conversion remain outside extraction.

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
regenerates Lean from the original Rust, a copy with `if rd` changed to
`if !rd`, and the restored source. On a constant 2 × 2 rank grid the
[executable control](../extraction/replay_step.rs) starts each run at (0,0).
We require (1,1) in the original and restored runs and (1,0) in the altered run.
This abstract tie occurs at (1,1) in the all-zero 3 × 3 production grid.

We require a [positive counterexample](../extraction/StepMutant.lean)
for the altered function and a failure inside the unchanged interior
proof. Restoration must reproduce the generated Lean bytes and pass both
proofs. We inspect the source, intermediate and generated hashes and
allow only `propext`, `Classical.choice` and `Quot.sound` in the reported
axioms.

## Would a weaker statement pass?

After restoring the Rust source, we check the generated function against
a pinned SHA-256 digest. The [challenge](../extraction/StepChallenge.lean)
imports that function and [frozen rank definitions](../extraction/StepRules.lean).
Its two proof holes serve only to state the questions. The solution imports
neither challenge file. We check both theorem types and the definitions
they use with [Comparator](../extraction/comparator.json).

We use [Lean’s sandboxed Comparator](https://github.com/leanprover/lean4/blob/v4.36.0/src/lake/Lake/CLI/Check.lean#L515-L539)
to export both theorem roots and their dependencies from the challenge
and the solution. We keep the three-axiom policy for every comparison.
The [driver](../extraction/compare_step.rs) requires [six kernel verdicts](../scripts/check_kernels.rs),
including nanoda, on the original and restored solution.

We also tried [checking the whole imported environment](https://github.com/turian/verifyzimtohrli/actions/runs/49520210050/job/152457400886).
That failed. Even with only the refinement as a default target,
`lake check` saw extra axioms in unrelated Aeneas declarations,
including `sorryAx` in `Aeneas.Data.ListN.Test.E3`. We cannot certify
the whole backend. The independent [model check](../scripts/check_statement.rs)
continues to run `lake check` on its complete default targets.

We then add $a=b$ to the interior hypotheses. This restricts the result
to square grids. We require the proof to pass the default kernel against
a separately restricted challenge before the unchanged challenge rejects
`VerifyZimtohrli.Extracted.step_interior` by name. Comparator checks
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
