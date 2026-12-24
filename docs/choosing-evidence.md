# What would a proof tell us about alignment?

Suppose we want to keep a score for every part of a recording. We can force
the greedy walk to the opposite corner. Would that also recover a minimum-cost
alignment? The answer determines whether that proposed repair is sufficient.

## Choose evidence for the decision

| Question | Evidence we would seek |
| --- | --- |
| Does reaching the corner guarantee minimum cost? | A [counterexample on a grid produced by the recurrence](https://github.com/turian/verifyzimtohrli/blob/v0.9.5/VerifyZimtohrli.lean#L289-L303) rules it out. Even one such grid settles the universal claim. We still need audio experiments to learn which grids occur. |
| Can we discard old cost bands without changing the walk? | [Prove equivalence](https://github.com/turian/verifyzimtohrli/blob/v0.9.5/VerifyZimtohrli.lean#L1469-L1472) across grid sizes. Then compare paths in the optimized caller to catch indexing, rounding and synchronization errors outside the model. |
| Does the reader combine channels as intended? | Exercise the [Rust reader](../src/bin/odaq.rs) with 3 and 4. The arithmetic mean, RMS and L2 differ. The [general identity](../PaperChannels.lean) explains when the mean and RMS coincide. |
| Does a different path better predict perception? | Compare competing predictions on held-out listener judgments. A lower path cost alone cannot answer this. |

## Read a theorem from the caller back to its premises

In `step_interior`, part of [the Rust proof](../extraction/StepRefinement.lean),
we supply three correct comparisons. A caller that reverses one comparison could
still ship beside a valid proof. In `walk_path` we therefore include the loop that
reads the cells, compares them and stops. Its premise moves to the costs: equal
costs must have equal keys. Inspect [the caller](../src/alignment.rs), exercise a
tie and a near tie, and compare the first differing step. The [grid replay](walk-bridge.md)
checks entire routes and their costs on a finite set.

For a claim about a silent suffix, ask how the scorer could still read it.
[The conditional result](https://github.com/turian/verifyzimtohrli/blob/v0.9.5/VerifyZimtohrli.lean#L1531-L1538) assumes that the
evaluator sees only a fixed prefix and an unchanged scale. A useful experiment
varies the suffix while fixing the peak, then changes the peak as a control.
The proof becomes more useful when we can establish those dependencies for
the actual caller.

## Decide whether to keep a proof

Following [Hillel Wayne’s critique](https://buttondown.com/hillelwayne/archive/formal-methods-theater/),
we start by describing a plausible mistake and the decision it would change.
We read the statement without its proof, find an input satisfying the
hypotheses, and ask whether the wrong design could satisfy them too.
If the difficult part is a premise, we check that premise or narrow the claim.

We keep short lemmas that support a larger result, establish a sharp bound,
or connect the mathematics to code. Before retiring a proof, we check its
callers, downstream imports, independent statement checks and negative
controls. We preserve useful examples in executable tests and say exactly
which guarantee we are giving up. A count of theorems cannot measure that loss.
