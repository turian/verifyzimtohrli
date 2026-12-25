# Do Rust and Lean visit the same cells?

We compare the [Rust walker](../src/alignment.rs) with
[`runWalk`](../VerifyZimtohrli.lean) on 689 supplied cost grids. We vary
each dimension from one through four and enumerate all binary interiors
in row-major order, starting with the least significant bit. The
[extraction proof](extraction.md) covers the walk once its costs are given. Here
we also compare the costs, and the conversion of costs to ordered integers.

## Replay on a staged worker

```sh
lake build
cargo run --locked --offline --bin walk_bridge > "$RUNNER_TEMP/walks.txt"
lake env lean -DautoImplicit=false -DrelaxedAutoImplicit=false --run scripts/WalkBridge.lean "$RUNNER_TEMP/walks.txt"
```

The [exporter](../src/bin/walk_bridge.rs) calls `from_costs` once per
grid. We rank each stored binary64 prefix cost by counting strictly
cheaper cells in that grid. This preserves ties, including signed zeros.
We require the largest finite binary64 value on the first row and
first column, except at the origin. We check that the origin and all
interior costs are finite and strictly smaller before converting to ranks.
The [exporter test](../src/bin/walk_bridge.rs) removes and adds a row,
then shortens and lengthens each row on rectangular and singleton grids.
We also substitute NaN, infinity and a misplaced finite value in each
cell. We require rejection of each change and recheck the restored grid.

Each line gives the row count, column count, interior bit mask, all
row-major ranks, path length in cells, final row and column, then every
ordered pair including the origin. The [driver](../scripts/WalkBridge.lean)
checks the complete ordered inventory and the rank counts. We also check
the sentinel ranks independently in Lean. On an $R \times C$ grid,
exactly $1+(R-1)(C-1)$ cells are ordinary. Each border rank must equal
this count and every ordinary rank must be smaller. On a singleton
axis only the origin is ordinary. A $1 \times 1$ grid has no border cells.

We compare the path fields exactly and report the first differing field,
starting at zero for the length. Empty, truncated, duplicate, reordered or
extra rows fail. For a row out of place we name the expected and received grid.

## Can the wrong grid produce the right path?

We independently reconstruct every prefix matrix in Lean from the
dimensions and the binary mask. The [Rust discount](../src/alignment.rs)
is the exact binary64 number $2035509627558203/2^{51}$. We multiply
the recurrence by $2^{51}$ and place the border at $8\cdot2^{51}$.
For every interior cell here, we can take at most three unit-cost
steps from the origin using a diagonal first. Its minimum is therefore
at most three, so any finite interior predecessor plus one increment
is at most four. All multiples of $2^{-51}$ through four fit exactly
in binary64. The border cannot win against these paths.

We count strictly cheaper cells over the whole matrix, including the
origin and borders. We compare these ranks before reading any path
field and report the first mismatched row-major index. This is a
finite check on all 689 binary grids. Larger grids or nonbinary
operands need their own rounding argument.

Mask 9 has local costs $(1,0,0,1)$, the same as the [supplied one-band
frames in both argument orders](alignment.md#which-axis-advances-on-a-tie).
At (1,1) the three costs are $(2k,k,k)$ and the exported ranks are
$(4,1,1)$. Mask 8 gives ranks $(4,0,0)$ and the same path. Both rank
vectors pass the rank-count and border checks.

## Distinguishing controls

We alter one row, or swap two, at a time in a private temporary copy of the
Rust export. We read that file through the same Lean consumer and require
the specific rejection below. After each change we restore the original
bytes, reopen the copy, check all 689 grids and compare the reloaded
rows with the original rows.

- On the 1×2 grid we lower the border rank from one to zero. The
  altered ranks `[0, 0]` still satisfy the rank-count rule. The
  sentinel check must reject cell (0,1).
- We relabel the 4×4 mask 0 row as mask 1. Both take only diagonal
  moves, but the first strictly positive interior cost moves the
  rank at index 5 from zero to one.
- We swap the intact 3×3 mask 8 and mask 9 rows. The rejection must name
  `[3, 3, 8]` as expected and `[3, 3, 9]` as received.
- We relabel the 3×3 mask 8 row as mask 9. The first differing rank is
  at row-major index 4, where we expect one and receive zero.
- On mask 9 we run the [Lean `changedTie` selector](../VerifyZimtohrli.lean)
  on the predicted ranks. Its non-strict comparison moves to (1,2)
  instead of (2,1). With the length unchanged, the first differing
  field is the final row at index 1.
- On the 4×4 grid with mask 320, all three successors at (1,1) tie.
  Advancing the reference before the diagonal changes (2,2) to (2,1).
  Both routes end at (3,2) after three moves. Only field 8 changes.
- On the 1×2 grid, forcing the trailing step to (0,1) changes field 0
  from one cell to two. We include the altered endpoint in the control.

We require the 4×4 rank control and mask 9 controls exactly once. We count the 4×4 tie and
1×2 stop only after rejection at the expected field and successful replay
of the restored copy. We separately remove and duplicate each of these
two completed controls in memory and require the counter to reject all
four changes. We report `tie=1, stop=1` alongside the 689 comparisons.

We trust the file exchange and the correspondence of the fixed discount
with the Rust literal. We check [one extracted Rust decision](extraction.md)
separately, given the three strict comparisons. The [prefix and rolling
proofs](lean.md#which-walk-minimizes-cost) cover exact integer models.
We have no proof of the compiled Rust loop or waveform reachability.
The [separate native probes](alignment.md) test supplied frames. This
replay makes no claim about Google C++, Torch, CUDA or listener preferences.
