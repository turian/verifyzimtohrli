# Which wrong calculations can we detect?

We change one operation per run in the [Rust probes](../tests/mutations.rs).
We derive expected operands by hand and use the same [comparison
runner](comparison.md) for the baseline, substitution and restored baseline.
Each result must be a valid, freshly hashed bundle. We require PASS, then
FAIL at the specified index with both predicted operands, then PASS again.
A parse error, a different array shape or a crash cannot satisfy this test.

| Substitution | Supplied input | First difference, expected → altered |
| --- | --- | --- |
| Remove diagonal discount | One interior cost of 1 | `diagonal` 0.90394786214451761 → 1 |
| Prefer the first axis on a three-way tie | Three zero frames per side | `tie.path[2,1]` 2 → 1 |
| Complete the trailing edge | Interior costs (0, 0, 1, 1) | `terminal_row` 1 → 2 |
| Zip frames by index | Same grid, whose step 2 repeats row 1 | `repeat.path[2,0]` 1 → 2 |
| Divide the first NSIM sum by one | Leading 4 in a 2 × 2 window | `first_mean` 1 → 4 |
| Exchange estimate channels | (0, ⅛) against (⅛, 1) | `channels[0]` ⅛ → 1 |
| Substitute arithmetic mean for RMS | Channel differences ⅛ and ⅞ | `rms` ⅝ → ½ |

We use the [scalar model](alignment.md) on supplied grids and frames. Both
tie routes give zero NSIM distance, so checking that distance alone misses
the altered walk. We record the terminal row separately to compare a
forced edge step without changing the trace shape. The stereo probe uses
absolute sample differences to isolate channel pairing and reduction.

On a staged build worker we run `cargo test --locked --offline --test mutations`.
These controls test the supplied probes and checker. We still need
[executable coverage](https://github.com/turian/verifyzimtohrli/issues/20)
in the native and candidate pipelines for waveform tails, state ordering and
chunk carry, scaling, floors, frame counts, cost power and reverse traversal.
We have no waveform reachability or release evidence from this matrix.
