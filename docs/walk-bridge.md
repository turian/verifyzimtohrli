# Do Rust and Lean visit the same cells?

We compare the [Rust walker](../src/alignment.rs) with
[`runWalk`](../VerifyZimtohrli.lean) on 689 supplied cost grids. We vary
each dimension from one through four and enumerate all binary interiors
in row-major order, starting with the least significant bit. The
[Lean theorem](lean.md) concerns the walk over ranks. We test its connection
to the Rust implementation by replay.

## Replay on a staged worker

```sh
lake build
cargo run --locked --offline --bin walk_bridge > "$RUNNER_TEMP/walks.txt"
lake env lean --run scripts/WalkBridge.lean "$RUNNER_TEMP/walks.txt"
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
starting at zero for the length. Empty, truncated, duplicate or extra rows fail.

## Distinguishing controls

We alter one row at a time in a private temporary copy of the Rust
export. We read that file through the same Lean consumer and require
the specific rejection below. After each change we restore the original
bytes, reopen the copy, check all 689 grids and compare the reloaded
rows with the original rows.

- On the 1×2 grid we lower the border rank from one to zero. The
  altered ranks `[0, 0]` still satisfy the rank-count rule. The
  sentinel check must reject cell (0,1).
- On the 4×4 grid with mask 320, all three successors at (1,1) tie.
  Advancing the reference before the diagonal changes (2,2) to (2,1).
  Both routes end at (3,2) after three moves. Only field 8 changes.
- On the 1×2 grid, forcing the trailing step to (0,1) changes field 0
  from one cell to two. We include the altered endpoint in the control.

We count each path control only after rejection at the expected field
and successful replay of the restored copy. We separately remove and
duplicate each completed path control in memory and require the counter
to reject all four changes. We report `tie=1, stop=1` alongside the
689 grid comparisons. The border check contributes no path control.

We trust the Rust rank conversion and the file exchange. We have no
proof of the complete Rust loop or the prefix recurrence. We have
not established waveform reachability for these controls. The
[separate native probes](alignment.md) test supplied frames. This replay
makes no claim about Google C++, Torch, CUDA or global path optimality.
