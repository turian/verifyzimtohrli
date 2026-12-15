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
The [exporter test](../src/bin/walk_bridge.rs) changes each cell in turn
on rectangular and singleton grids, requires rejection and restores it.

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

We alter the observation, check the first difference and recheck the
original on each of two grids.

- On the 4×4 grid with mask 320, all three successors at (1,1) tie.
  Advancing the reference before the diagonal changes (2,2) to (2,1).
  Both routes end at (3,2) after three moves. Only field 8 changes.
- On the 1×2 grid, forcing the trailing step to (0,1) changes field 0
  from one cell to two. We include the altered endpoint in the control.

We count a control only after we reject the altered observation at
the expected field and recheck the original. We require exactly one of
each and report `tie=1, stop=1` alongside the 689 grid comparisons.

We trust the Rust rank conversion and the file exchange. We have no
extracted Rust semantics or proof of the prefix recurrence. We have
not established waveform reachability for these controls. The
[separate native probes](alignment.md) test supplied frames. This replay
makes no claim about Google C++, Torch, CUDA or global path optimality.
