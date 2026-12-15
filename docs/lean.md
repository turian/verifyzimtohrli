# Where the forward walk stops

We ask whether a walk over **already computed** costs can get stuck,
leave the matrix or continue past the first edge. The [Lean model](../VerifyZimtohrli.lean)
states that a walk exists from the origin of any nonempty rectangle,
that every step is unique and stays in bounds, and that every complete
walk reaches the first exhausted axis. On an $R \times C$ grid we bound
the number of moves by $R+C-2$. The path also includes its starting cell.

## What we assume

We index the reference and estimate from zero. The last indices are
$a=R-1$ and $b=C-1$. We model a finite grid by restricting a function
of two natural numbers to $[0,a] \times [0,b]$. The step rule reads
three successors only when $i<a$ and $j<b$. No value outside the
rectangle influences a decision. Empty inputs take a separate
[distance guard](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L659-L669).

We represent costs by natural-number ranks that preserve order and
equality. To compare a native matrix with this model we exclude NaNs
and infinities, treat both zeros as tied, and put the finite border
sentinel above all ordinary costs. At each reachable interior point
at least one candidate must be strictly cheaper than the sentinel.
Otherwise the [native loop](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L567-L618)
can leave the position unchanged. These conditions are assumptions
for correspondence. The Lean relation accepts arbitrary natural ranks.

## How the argument works

For diagonal, reference-only and estimate-only ranks $d,r,e$, we
specify the winning move independently of the selector.

| Move | Condition in `Preferred` |
| --- | --- |
| Advance both | $d \le r$ and $d \le e$ |
| Advance reference | $r < d$ and $r \le e$ |
| Advance estimate | $e < d$ and $e < r$ |

We check that `choose` meets this relation and that its winner is unique.
The `Step` relation permits just these three moves. The `Walk` relation
admits a stop only at an edge and forbids any further move there.
Each step increases the index sum by at least one. In `walk_exists`
we induct on a bound for the remaining distance to the far corner.
In `walk_bounds` we induct on a complete walk and bound its length by
the increase in the index sum. Together these give `from_origin`.
We require neither a bottom-right endpoint nor global optimality.

## How we challenge the rules

- We change the final axial comparison from strict to non-strict. On
  ranks $(2,1,1)$ the altered selector advances the estimate.
  `tie_mutation` checks that this violates `Preferred`. The
  [supplied one-band frames](alignment.md#which-axis-advances-on-a-tie)
  give the same ordering in both argument orders. We exercise those
  frames directly in the [native probe](../fixtures/alignment/native.cc).
  Their reachability from waveforms remains open.
- On a $1 \times 2$ grid, `forced_tail_rejected` permits a zero-move
  walk and rejects a forced step to the far corner. This tests the
  abstract stop rule. It makes no waveform claim.

The [Rust walker](../src/alignment.rs) uses a stable sort of three
binary64 costs. Its [tests](../tests/alignment.rs) compare each
decision on 689 small grids against the inequalities above and check
the allowed steps and first-edge stop independently. The shared cases
support a comparison between models. We have no checked translation
from Rust or proof about C++, Torch, CUDA, the prefix-cost recurrence
or listener preferences.

## How we audit the proof

We budget ten minutes for this [V16](https://github.com/turian/verifyzimtohrli/issues/10)
modeling pass. We leave the correspondence between executable Rust
transitions and `Step` open. The [extraction pins](../extraction.toml)
record prospective tools only.

We use [Lean 4.25.2](../lean-toolchain) with `Std` and no additional
Lake packages. On the [hosted worker](../.github/workflows/ci.yml)
we run `lake build`, then
`lake env lean -DwarningAsError=true VerifyZimtohrli.lean`. We inspect
the `#print axioms` lines for each theorem at the tested revision.
We rely on Lean's kernel to check the generated proof terms. The
arithmetic tactic supplies terms for the kernel to check. Any extra
axiom or proof placeholder needs an explicit audit before we rely
on that result.
