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

## Which cells the executable walk returns

We run `runWalk c a b (a + b) 0 0` to obtain the ordered list of cells.
Each recursive call spends one unit of fuel on the move selected by
`choose` and `advance`. The list includes the origin and the first edge.
On a singleton axis these are the same cell.

We use `Route` to record every cell. Its constructors check each
successive pair against `Step` and allow the final singleton only
at an edge. In `runWalk_route` we prove that the returned list
satisfies this relation whenever the starting cell is in bounds and
the fuel is at least $(a-i)+(b-j)$. Each move decreases that bound
by at least one. In `route_walk` we forget the list and recover
`Walk` with the same endpoint and one move per adjacent pair.
`runWalk_spec` combines these results at the origin with the
bound of $a+b$ moves.

In `route_unique` we compare any two complete routes from the same start
on the same ranked grid. We induct on the first route. A stop and a step
require incompatible edge conditions. When both routes step, `step_unique`
gives the same successor, so the induction hypothesis identifies the two
remaining lists and their endpoints. This argument uses the relation alone,
without assuming either list came from `runWalk`.

The fuel bound can exceed the actual number of moves.
In `fuel_required` we use a $2 \times 2$ grid of equal ranks.
Zero fuel returns just the interior origin. With two units available
the walker takes one diagonal step and stops. In `zero_fuel_rejected`
we exclude the singleton result from every interior start, for every
proposed endpoint. Its length would force a zero-move `Walk`, whose only
constructor requires an edge. A singleton at a starting edge remains valid.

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

The [Rust walker](../src/alignment.rs) turns each binary64 cost into an
integer key and passes the keys to the [integer walk](../src/alignment_step.rs).
[We prove](extraction.md) that this walk returns the path of `runWalk` on
every full grid of keys. We check each selected cell against a stable sort of the
costs when we compute the margin.
Our [tests](../tests/alignment.rs) compare each
decision on 689 small grids against the inequalities above and check
the allowed steps and first-edge stop independently. In the
[Rust and Lean comparison](walk-bridge.md) we check every returned
pair on those grids. A changed tie rule can preserve both the final
cell and the move count. We make no claim here about C++, Torch,
CUDA or listener preferences.

## When does reversing the comparison change the walk?

We compare both entire ordered lists in `transpose_law`. If the second
grid is the exact transpose, its route equals the first route with axes
exchanged **if and only if** no executed decision sees $r=e<d$. A tie
with the diagonal still picks the diagonal. At an axial minimum tie
both walks advance their own reference. Conversely, a common transposed
prefix and any other rank triple force transposed next cells. The first
mismatch therefore identifies a tie. Changes in computed costs under
argument reversal lie outside the premise.

We measure margins in common fixed-point units. In `stability_gap` we
allow each cell to move by at most $\varepsilon$ in either direction.
We require both losing successors on the original walk to exceed the
winner by strictly more than $2\varepsilon$. This preserves that move,
so induction compares the same cells again. At the boundary,
$(3,1,5)\to(2,2,5)$ changes reference to diagonal for
$\varepsilon=1$. The [control](../Stress.lean) checks both choices.
An ordinal rank difference alone does not measure a numerical margin.

## Which walk minimizes cost?

We define `PrefixPath` from the origin, adding only diagonal and axial
unit steps into the positive interior. `stepCost` assigns zero to
nonsteps to totalize the function. We require admissibility separately.
We exclude other border starts. In `backward_minimum` we prove a lower
bound by induction over **every** admissible competitor, then prove
attainment by the reversed output of `runBacktrackRev`. At endpoint
$(i,j)$ we require $i+j$ moves of fuel or more and a computed cost
strictly below the sentinel. A chosen predecessor also costs less than
the sentinel because increments are nonnegative. Thus an exhausted
axis must be the origin. This minimum applies to backward traceback.

In `rolling_refinement` we prove the same prefix costs by induction on
the anti-diagonal index. We represent the three ring slots in
[torchzimtohrli](https://github.com/turian/torchzimtohrli/blob/main/src/torchzimtohrli/_alignment.py)
by the previous two row-indexed bands and the newly computed band.
We compare the two axial successors on band $i+j+1$ with the diagonal
on band $i+j+2$. An axial move advances the state once and a diagonal
move twice. Induction on fuel gives precisely the forward list. The
functional model can recompute a band. The proof covers data dependence
and excludes synchronization, memory layout, compilation and rounding.

`finite_candidates` supplies a sufficient per-cell bound for the three
incoming costs on a common integer scale. We require finite nonnegative
predecessors, local cost $x$, weights $0\le d\le w$, representable
$wx$, and each predecessor at most $\mathrm{cap}-wx$. The direct
products, additions and minimum stay within the cap. For these exact
representable operands there is no NaN for `fmin` to ignore or
`torch.minimum` to propagate. We must still check the front end and
border separately. This bound does not cover adding to a maximal sentinel.

## Can the triangle inequality fail without roundoff?

We supply three one-band frame vectors $A=(2,0,1)$, $B=(2,0,0)$ and
$C=(2,0,2)$, all with peak 2. We reduce the prefix recurrence after
the zero first interior cost to `threePath`. The common initial move
needs only a positive border, represented by 1. We encode the four
positive costs of diagonal and axial moves on differences 1 and 2 by
integers preserving their order. The equations below use only those
comparisons. The diagonal discount is strictly between zero and one,
and the positive local power makes difference 2 more expensive than 1.

| Comparison | Last cell after $(0,0),(1,1)$ | Samples there |
| --- | --- | --- |
| $A,B$ | $(1,2)$ | $0,0$ |
| $B,C$ | $(2,1)$ | $0,0$ |
| $A,C$ | $(2,2)$ | $1,2$ |

We freeze the [one-band NSIM](../src/alignment.rs) divisor at three,
including the first two windows. Both earlier window scores equal one.
We express the last means in thirds and residual moments in
twenty-sevenths. On both axial paths the last window also agrees.
For the diagonal path the means have numerators 3 and 4, the residual
vectors scaled by three are $(4,-2,0)$ and $(4,-2,2)$, and their
Gram entries are $20,24,20$. Lean checks $4\cdot3\cdot4<7^2$
and $20^2\le20\cdot24$.

We state the real scalar laws as hypotheses of `triangle_violation`.
Strict arithmetic–geometric mean makes the intensity below one, and
Cauchy–Schwarz bounds the structural base by one. Positive offsets,
positive powers and the structural floor below one preserve the strict
product bound. With two earlier unit scores, the clamped mean gives
positive distance exactly when the final score is below one. Thus
$d(A,B)+d(B,C)=0<d(A,C)$. We prove the comparison from these laws
without formalizing real powers. We make no waveform reachability or
binary32 claim.

## What can we bound before rounding?

We model [the scalar resonator](https://github.com/turian/torchzimtohrli/blob/main/src/torchzimtohrli/_resonator.py)
at its printed decimal coefficients $a,b$, before binary32 conversion.
For input $u$ the update is $x'=ax+by+u$, $y'=y+x'$.
We clear the common denominator $S=10^{17}$ once per update. In
`resonator_bounds` we prove integer linearity and sign reversal for
zero initial state. We use the quadratic form
$V(x,y)=2Sa x^2+2S(1+b-a)xy-2Sb y^2$. With no input, one update
multiplies the energy of the physical state by $a<1$. With input
bounded by $U$ in absolute value, completing a square bounds the next
energy by $1.01aV+101V(u,u)$. We prove
$10^{15}(x^2+y^2)\le V\le10^{22}U^2$ after accounting for
$S^{2n}$ in the integer numerators. The excitation is the FIR output.

In `causal_suffix` we allow a downstream score to depend on FIR windows
through zero-based start $t$ and a separate global scale. The windows
consume the prefix ending at index $t+31$. If a perturbation leaves that
prefix and the scale unchanged throughout a neighborhood, every nonzero
difference quotient there vanishes. For real scores the derivative is
then zero. We require that factorization and scale stability as premises.
A suffix that changes the peak need not be silent.

In `product_and_step` we bound each decoded finite binary32 significand
by $2^{24}-1$ and its exponent offset from $-149$ by 253. In units of
$2^{-298}$ the product magnitude fits in 554 bits. Even $2^{148}$
copies of the largest magnitude fit below the signed limit of 703
magnitude bits. This bounds the sum of absolute magnitudes, assuming
correct decoding. For the [descent step](gradient.md), the ideal
$2^{-9}$ cap plus an assumed absolute rounding error of $2^{-24}$ fits
under the implemented $2^{-9}+2^{-23}$ limit. We prove this arithmetic
with a common integer scale and leave the rounding premise explicit.

## How we audit the proof

We budget ten minutes for this [alignment semantics](https://github.com/turian/verifyzimtohrli/issues/10)
modeling pass. We check [one Rust transition](extraction.md) separately
with the [paired extraction tools](../extraction.toml). That check
uses the same independent `Step` relation and assumes that the caller
provides the three strict comparisons of the ranked successors.

We use [Lean 4.36.0](../lean-toolchain) with `Std` and no additional
Lake packages. On the [hosted worker](../.github/workflows/ci.yml)
we run `lake build`, `lake build Stress` and then `target/debug/check_axioms`.
The [audit](../scripts/check_axioms.rs) runs
`lake env lean --json -DwarningAsError=true -Dpp.fullNames=true -DautoImplicit=false -DrelaxedAutoImplicit=false`
on each model. We keep the explicit inventories for the alignment, score,
channel and stress claims and the independent challenge in
[`check_axioms`](../scripts/check_axioms.rs). We reject symbolic links in the
source tree except the two root instruction links to `AGENTS.md`. We scan
for the `theorem` keyword even after indentation,
attributes and modifiers, and retain primes in names. We test those
forms alongside comments, character literals and raw strings. For each
source we add a private theorem in memory. In a separate copy we rename
a theorem and its report together, using `runWalk_spec` for alignment,
`duplicated_channel` for the channel model and `runWalk_fuel_stable` for
the stress file. We require all six edits to fail the inventory check
and recheck the three originals. This syntactic
check covers explicit declarations in our model. It does not enumerate
theorems generated by macros.

We require one information message per theorem, from the audited
file at the line and column of its
[`#print axioms` command](https://github.com/leanprover/lean4/blob/v4.36.0/src/Lean/Elab/Print.lean#L293-L303).
We match the theorem named in the message to the command at that
position. Missing, repeated, unexpected or unrecognized reports fail
the check.

We allow only `propext`, `Classical.choice` and `Quot.sound` as axiom
dependencies. We compare the [model](../comparator.json) and
[extraction](../extraction/comparator.json) lists separately with that
policy, including the staged copies used for replay. In each configuration
we also require nonempty trimmed `challenge_module` and `solution_module`
names that differ from each other, and a nonempty `theorem_names` array of
nonempty trimmed strings (`expected distinct modules and nonempty theorem list`),
checked by unit tests alongside the policy mutations. For the axiom policy
we try removing, adding and repeating a name, replacing one name with
`sorryAx` at the same list length, substituting an object for
the list and repeating the policy key in each configuration. We also insert
an unknown top-level key. Only `challenge_module`, `solution_module`,
`theorem_names` and `permitted_axioms` are allowed. We require rejection of
every edit and recheck each original. We also log how Lean
prints `Audit.propext` inside its namespace with full names disabled. Only
the fully qualified report counts for the audit, which must reject that
dependency.

Lean checks proof terms, including those generated by arithmetic tactics.
We also [replay the diagonal tie rule and both score implications with independent kernels](omnibus.md#independent-statement-check). To test the audit, we omit
the `from_origin` report and require a missing-report error. We also
compile a temporary Lean module that pairs `choose_spec` with a proof
using a fourth axiom, `Audit.extra`. We require rejection for that
specific dependency. Finally, we replace the command in that module
with `#eval IO.println` claiming the proof has no axiom dependencies.
We require rejection for the message location even though the text
matches the report format. A compiler error fails either control.
We then recheck the unchanged reports.

### How we bound the cost of mutation checks

We compare the **full** independent modules with all kernels at the
start and after restoration. We stage one fresh sandbox per group of
weakened theorems. No proof in a group's module uses another member of the
group, so all of its weakenings fit in one solution. To avoid rechecking
unrelated proofs, we select the original theorem family up to the last member,
or the new theorems of the group with their definitions and the core from
`Move` through `pathCost`. We select
the Lean challenge and implementation from their respective files.
We check the selected target inventory and the three-axiom policy,
then add the same hypotheses independently to the challenge. All six
Comparator kernels must accept the selected proofs and their dependencies
under this matching challenge. For each member we then restore its statement
alone in the challenge, keep the altered solution unchanged and require
rejection of the exact theorem by name. The other members still match, so
they cannot cause that rejection.
This avoids running six kernels over the same dependencies for each weakened theorem.
Declarations outside the selected proofs' dependencies receive no separate
kernel check in those synthetic variants. We retain full `lake check` on
the original, the fourth-axiom control, restoration and the changed selector.
For the selector
mutation we retain the original source prefix and require the specific
definition mismatch. A compiler failure cannot count as a rejection.

## What the statements require

Lean 4.36.0 [binds an unknown name in a statement](https://github.com/leanprover/lean4/blob/v4.36.0/src/Lean/Elab/AutoBound.lean#L17-L25)
as a new implicit variable by default. A mistyped name would then weaken
a claim without an error. The [lakefile](../lakefile.toml) turns this off
for every library, and the audit passes the same options to `lean`.
We infer that the setting leaves every elaborated statement unchanged.
Turning the option off only turns a name that the defaults would bind
into an error, and all four libraries build with it off. We have not
compared hashes of the elaborated statements. The score theorems declare
`X`, `D` and `S` with `variable`. Lean places an
auto-bound name before the binders of the declaration but after section
variables. Next to a type declared as a binder, a mistyped name therefore
fails with a type mismatch even with the defaults. Next to a section
variable, as in the score theorems, it binds silently with that type.
In [the stress file](../Stress.lean) a guarded example uses a mistyped
name in the second position. The guard requires the error. The audit
also elaborates that file with Lean's defaults and requires exactly that
guard to fail. We also scan the code of the model, the challenge, the
channel model and the stress file for 41 escape, placeholder and
metaprogramming forms: `partial`, `unsafe`, `implemented_by`, `extern`,
`opaque`, `native_decide`, `native`, `autoImplicit`,
`relaxedAutoImplicit`, `axiom`, `skipKernelTC`, `ofReduceBool`,
`ofReduceNat`, `sorry`, `sorryAx`, `admit`, `run_cmd`, `run_elab`,
`run_meta`, `run_tac`, `by_elab`, `elab`, `elab_rules`, `command_elab`,
`builtin_command_elab`, `term_elab`, `builtin_term_elab`, `doElem_elab`,
`builtin_doElem_elab`, `tactic`, `builtin_tactic`, `macro`, `macro_rules`,
`builtin_macro`, `syntax`, `declare_syntax_cat`, `initialize`,
`builtin_initialize`, `init`, `builtin_init` and `#eval` (including
`#eval!` and optional whitespace between `#` and `eval`). Before matching
word boundaries, the escape scan unwraps every guillemet-quoted identifier
such as `«autoImplicit»`. It does not re-lex punctuation inside the identifier
as comments or strings. `code_only`, which the theorem inventory and the
extraction check use, instead exposes single-word guillemet identifiers and
masks multi-word ones to preserve line and column positions. Both paths
scan `{...}` expressions inside double-quoted strings as live code and
fail closed (`ambiguous Lean string`) whenever plain and brace-aware
readings of a string disagree about where it ends. This lexical scan
covers only these four files, not the imported libraries, and it does not
catch every evasion.

We treat eight theorems: `mutual_zero_substitution`,
`ranking_cycle_obstruction`, `diagonal_priority`, `axial_priority`,
`interior_step`, `walk_exists`, `runWalk_route` and `zero_fuel_rejected`.
For each we exhibit values that satisfy all hypotheses, and for each
hypothesis we refute the statement without it, with one exception. Each
refutation family uses a parameterized statement whose all-enabled instance
is checked definitionally equal (`rfl`) to the theorem's type, so changing
a theorem statement makes its refutation fail to build. The exception is the
fuel bound of `walk_exists`, which is redundant because the fuel does not occur
in the conclusion, so `walk_exists_any` drops it. The existing `zero_fuel_rejected` refutes
`runWalk_route` without its fuel bound, and `(a, b, i, j) = (1, 1, 0, 0)`
(as used in `fuel_required`) satisfies all hypotheses of both
`interior_step` and `zero_fuel_rejected` at once. We have not treated the
relational premises of `preferred_unique`, `step_unique`, `step_bounds`,
`walk_bounds`, `route_unique` and `route_walk`. The classes
`OfNat`, `Add` and `LE` carry no laws, and `mutual_zero_substitution` needs
only its displayed laws. Distances between halves of natural numbers
satisfy them with $d(0,1)=0$ and $d(0,2)=1$. Each of the six hypotheses is
necessary. A truncated difference shows that zero distance in one direction
is not enough. An addition with a one-sided zero breaks the substitution on
the other side. For `ranking_cycle_obstruction` a cyclic triad on three
points satisfies every hypothesis, and each of the six is necessary.

From a start in the rectangle, the walk reads only cells of
$[0,a] \times [0,b]$ other than the origin. `runWalk_local` proves that two
grids that agree there give the same list for every fuel. The far row
and column matter. Changing only the corner of a $2 \times 2$ grid changes
the route. From a start outside the rectangle the model reads beyond it,
but no theorem uses such a start.

A rectangle has at least one cell because $a$ and $b$ are last indices.
A single row or column returns the origin for every cost and fuel. From
an interior cell a complete walk makes at most $a+b-1-i-j$ moves, so
`runWalk_spec` spends one unit of fuel more than it needs. With
$0<a+b$ the returned list has at most $a+b$ cells, and a $1 \times 1$
grid shows that this condition is needed. On a
$3 \times 3$ grid we attain both bounds and show that fuel 2 truncates
the route. We have not proved that other sizes attain them.

## Use the model in another project

In an existing Lean 4.36.0 project we add one line to `lakefile.lean`.

```lean
require verifyzimtohrli from git "https://github.com/turian/verifyzimtohrli.git" @ "main"
```

For `lakefile.toml` we use this table instead.

```toml
[[require]]
name = "verifyzimtohrli"
git = "https://github.com/turian/verifyzimtohrli.git"
rev = "main"
```

With the matching `lean-toolchain` in place, we run
`lake update verifyzimtohrli` and `lake build VerifyZimtohrli`.
In our Lean file we can now inspect the choice between three moves.

```lean
import VerifyZimtohrli
#check VerifyZimtohrli.choose
```

Lake records the resolved revision in `lake-manifest.json`. We commit that
file to reproduce the build.

[`check_lake`](../scripts/check_lake.rs) builds the package and such a consumer
with `lake --wfail` inside bubblewrap, so warnings fail and the build has no
network. It requires the sandbox to refuse a loopback connection that succeeds
outside it, and requires the manifest to name `lakefile.toml` as the file Lake
read. CI requires the sandbox. Elsewhere, a machine without bubblewrap needs
`CHECK_LAKE_UNSANDBOXED=1`, which builds with network access.

The [proof review](proof-review.md) explains which statements and assumptions we
check.
