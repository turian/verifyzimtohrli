# Which wrong calculations can we detect?

We change one operation per run in the [Rust probes](../tests/mutations.rs).
We derive expected operands independently and use the same [comparison
runner](comparison.md) for the baseline, substitution and restored baseline.
Each result must be a valid, freshly hashed bundle. We require PASS, then
FAIL at the specified index with both predicted operands, then PASS again.
For paths we also require both complete coordinate pairs at the first
changed step and equal route lengths. A parse error, a different array
shape or a crash cannot satisfy this test.

In the [bundle](schema.md), `source_revision` names the Google source whose
[alignment](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L567-L618)
and [NSIM](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L229-L392)
rules we model. We mark every field `derived`. We supply grids and frames
directly to the [scalar model](alignment.md). Only the stereo probe uses
the fixture's sample words, taking absolute differences to isolate channel
pairing and reduction. We collect no native observations in this test.

| Substitution | Supplied input | First recorded difference, expected → altered |
| --- | --- | --- |
| Remove diagonal discount | One interior cost of 1 | `diagonal` 0.90394786214451761 → 1 |
| Change cost exponent to ½ | (0, 9, 10) against (0, 0, 0) | `power.path[2,0]` 2 → 1 |
| Prefer the first axis on a three-way tie | Three zero frames per side | `tie.path[2,1]` 2 → 1 |
| Trace weighted predecessors from the far corner | 5 × 5 grid below | `walk.path[2,0]` 2 → 1 |
| Complete the trailing edge | Interior costs (0, 0, 1, 1) | `terminal_row` 1 → 2 |
| Zip frames by index | Same grid, whose step 2 repeats row 1 | `repeat.path[2,0]` 1 → 2 |
| Divide the first NSIM sum by one | Leading 4 in a 2 × 2 window | `first_mean` 1 → 4 |
| Center both B samples at the last mean | (4, 0) against (0, 4) | `second_variance_b` 2 → 4 |
| Lower the reconstructed clamp to ½ | Same two-step window | `structure_clamped` binary32 `0x3f21ec59` → ½ |
| Lower the floor used in the powered term to ½ | Same two-step window | `structure_powered` binary32 `0x3f637503` → `0x3f56111f` |
| Exchange estimate channels | (0, ⅛) against (⅛, 1) | `channels[0]` ⅛ → 1 |
| Substitute arithmetic mean for RMS | Channel differences ⅛ and ⅞ | `rms` ⅝ → ½ |

## Why do the paths change?

For the one-band ramp, we subtract the common prefix at (1,1). The
diagonal, A-only and B-only successor costs then reduce to $d 10^{2p}$,
$10^{2p}$ and $9^{2p}$. With the [pinned exponent](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L103-L139)
$p=\mathrm{float32}(0.32264042946823823)$ and the discount $d$ above,
$d < (9/10)^{2p}$, so we advance diagonally. At $p=1/2$ we have
$d > 9/10$, so only B advances. We compare the discrete decision to avoid
requiring identical rounding of fractional powers.

On the 5 × 5 grid we set interior costs at (2,2), (4,2) and (4,3) to
one and all other interior costs to zero. We index from the origin (0,0).
Both routes start at (0,0), (1,1) and finish at (3,3), (4,4). The forward
walk breaks the axial tie at (1,1) toward A and visits (2,1), (3,2).
Tracing weighted predecessors from (4,4) breaks the axial tie at (3,3)
toward the predecessor (2,3). In forward order the middle pairs become
(1,2), (2,3). We check path validity and the common endpoint in both runs.

Both routes on the separate all-zero tie probe give zero NSIM distance,
so checking that distance alone misses the altered walk. We record the
terminal row separately to compare a forced edge step without changing
the trace shape.

## Which NSIM operands distinguish the alternatives?

With a two-step window and one band, B has means (0, 2). Its residuals
(0, 2) give variance 2. Reusing the last mean gives residuals (−2, 2)
and variance 4. In a separate run we keep the original residuals.
A has residuals (2, −2), so the covariance is −2. Adding the structure
offset of about 1.952 leaves the ratio negative. We require this sign
so that the floor determines the powered term.

The [Rust model](../src/alignment.rs) returns the ratio and the powered
term. We reconstruct the intermediate clamp separately. In one control
we lower only this reconstructed floor. In the other we leave that
reconstruction intact and substitute the power computed with a floor of ½.
For both the baseline and restoration we read `Window.structure` directly
from a fresh `nsim` call. If the model itself used ½, the baseline would
fail at `structure_powered` even though `structure_clamped` still agreed.

We round the [source constants](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L315-L344)
to binary32, evaluate the two powers at 80 decimal digits and round the
results back to binary32. We can reproduce the words independently in Python.

```python
from decimal import Decimal, getcontext
from struct import pack, unpack

getcontext().prec = 80

def single(x):
    return Decimal.from_float(unpack(">f", pack(">f", float(x)))[0])

exponent = single("0.25808223975919764")
for floor in (single("0.6325126087671703"), single("0.5")):
    print(pack(">f", float(floor)).hex(), pack(">f", float(floor ** exponent)).hex())
```

We expect `3f21ec59 3f637503` and `3f000000 3f56111f`. We check those
powers exactly on this scalar fixture. We set no cross-platform tolerance
for `powf` or the native vector implementation.

## Which implementations do we exercise?

We distinguish the substitutions above from the separate
[native probe](../fixtures/alignment/native.cc) and its
[trace checks](../fixtures/alignment/trace.py). Candidate coverage here
refers to the [installed wheel](https://github.com/turian/verifyzimtohrli/issues/9).

| Operation | Rust model control | Pinned native probe | Candidate mutation |
| --- | --- | --- | --- |
| DTW cost exponent | Change the ramp decision with exponent ½ | Record powered costs without altering the exponent. The zero and unit tie costs cannot distinguish positive exponents. | Unmeasured |
| Traversal direction | Trace predecessors on the same 5 × 5 costs | Score a supplied alternative path alongside the forward path. We do not replace the native walker with a traceback. | Unmeasured |
| NSIM centering | Reuse the final mean | Check the moments at each step. We vary window length and retain the centering rule. | Unmeasured |
| NSIM structure floor | Check the reconstructed clamp and returned power separately | Bypass the native floor with `V09_NO_FLOOR=1`, check the first difference at `structure_clamped` and restore. | Unmeasured |

On a staged build worker we run `cargo test --locked --offline --test mutations`.
These probes check the supplied operands and comparison runner. We still
need [executable coverage](https://github.com/turian/verifyzimtohrli/issues/20)
in the native and candidate pipelines, including waveform tails, state
ordering and chunk carry, pair scaling, auditory noise floors and frame
counts. We have no waveform reachability or release evidence from this matrix.
