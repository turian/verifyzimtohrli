# Can an installed scorer choose the wrong path at zero distance?

We predict one decision in the [installed CPU probe](https://github.com/turian/verifyzimtohrli/issues/90).
We supply paired features directly to alignment. We also run the public waveform
call separately. These controls contribute zero listening-study pairs. Even a
complete pass leaves [release qualification](https://github.com/turian/verifyzimtohrli/issues/9)
open.

## Predictions to freeze before collecting observations

We extend the [all-zero grid witness](../tests/mutations.rs) to 128 bands. Each
side contains three frames of 128 positive binary32 zeros. For the second
case only, we set band 0 of frame 2 to 1 on both sides. We hash each side
in frame-major order as 384 little-endian words without a header. The
[offline tests](../tests/tie.rs) pin both hashes and the ordered paths.

| Case in order | SHA-256 of either side | Successors at (1,1) in diagonal, down, right order |
| --- | --- | --- |
| `zero-features-3x128` | `80422bc3d307b4a25bdafcc84ac7fb01cb55a09810e8b0f37bb12e0edb5c48ca` | (0,0,0) |
| `unique-features-3x128` | `d3f1231fb5562f3f78838e1bdfb32a1686d8d0e69b34998ae4e3ee0a67e11f05` | (0,1,1) |

We index pairs as (reference, estimate) from zero. At the origin only the
diagonal enters the interior. At (1,1) the first grid has three equal costs.
On the second grid each axial move pairs a zero with a one, giving a unit
cost. The diagonal still pairs identical frames and wins uniquely. The
[Rust model](../src/alignment.rs) predicts (0,0), (1,1), (2,2) in both cases,
with length 3, terminal (2,2), similarity 1 and unreduced distance 0.
The [Lean result](lean.md) establishes the route under ranked comparisons.
We test a consequence of that rule on finite Torch inputs.

We change only the [Torch down-versus-diagonal comparison](https://github.com/turian/torchzimtohrli/blob/5fd588f44533256b16a28928c00f890d60b30374/src/torchzimtohrli/_alignment.py#L79-L94)
from strict to non-strict. On the zero case we now predict (0,0), (1,1),
(2,1) in both ordinary and diagnostic alignment. The first edge stops the
walk. Both routes pair only zeros and keep the same length and scores.
The unique winner must survive the change.

For the public `zimtohrli(preds, target)` call we use
[`first-31`](../fixtures/synthetic/v1.json) from the [synthetic inventory](synthetic.md).
The mono 48 kHz reference has a 0.75 impulse at sample zero and 30 zeros.
The estimate is silent. We require identical public and diagnostic distances
in [0,1]. We have no independent distance prediction for this waveform or
evidence that it reaches the internal tie.

## Replay on an isolated worker

We record the verifier commit and SHA-256 of this prediction, the checker
and its fixtures before collecting observations. In the pinned verifier
checkout with locked crates staged, we run

```sh
cargo test --locked --offline --test tie
cargo build --locked --offline --bin tie --target-dir "$RUNNER_TEMP/tie-build"
TIE="$RUNNER_TEMP/tie-build/debug/tie"
```

The test constructs observation files to exercise the [reader](../src/bin/tie.rs).
For the [installed experiment](https://github.com/turian/torchzimtohrli/issues/88)
we first verify each wheel against its separate build digest and install it
offline into a fresh environment outside both checkouts. We set `PYTHON`
to that environment’s absolute interpreter path, `PROBE` to a staged copy
of `tools/installed_tie.py` from the pinned package revision and `RUN` to
a fresh private directory outside the trees. We take `MODULE_SHA256` from
the independently checked build’s `torchzimtohrli/_alignment.py` bytes.
The module pin and the wheel digest cover different bytes.

```sh
cd "$RUN" || exit 2
"$PYTHON" -I "$PROBE" > observation.json || exit 2
"$TIE" "$MODULE_SHA256" observation.json > verdict.json
```

We retain the exit code and JSON for each run. We record source and probe
revisions, wheel and module digests, import location, Python, Torch, device
and input hashes with each private observation. We verify import ownership
in the probe. The reader checks the declared module and digest against the
pin. We keep the modified wheel private.

| Installation | Required result |
| --- | --- |
| Original | Exit 0 and `PASS` |
| One comparison changed, with its own wheel and module digests | Exit 1 and `FAIL` on `zero-features-3x128`, field `path`, index 2, expected [2,2], actual [2,1], `only_tie_change: true` |
| Original wheel reinstalled from the same bytes | Exit 0 and `PASS` again |

We compare the waveform distances across all three runs as well.
`only_tie_change` checks the entire predicted feature change and waveform
agreement within one observation. The reader reports the first differing
coordinate even for clipped or padded walks, using `null` for an absent
pair. Missing fields, stale hashes and missing, duplicate or reordered
cases block the comparison (exit 2). A blocked comparison, failed install
or crash cannot establish [mutation sensitivity](mutations.md).

## Replay an observed development wheel

We retain three [observations](../fixtures/installed-tie.jsonl) from the
[Python 3.13.18 job](https://github.com/turian/torchzimtohrli/actions/runs/49515756817)
at [the producer revision](https://github.com/turian/torchzimtohrli/tree/28d4adfa007c2724af8b46ee39d71267cd45f1c0).
We select only `INSTALLED_TIE` wheel records, keep their order and write
one compact JSON object per line with sorted keys and a final newline.
The SHA-256 of these bytes is `967607b99d34224e638ad11ad50e9ebb1d7f955c4e653907de1a9f4d2753f6c4`.
We compare against the [independent predictions](https://github.com/turian/verifyzimtohrli/blob/e66cd573069890dadec29eb2456d7b8753f27902/docs/installed-tie.md).
The prediction document has SHA-256
`38eeee746349f718a362fb4a18893d30ba332b0d0adc5ee01a6f8ff44576f7e5`.
To reproduce the two module pins we run these commands in a Torch checkout.

```sh
revision=28d4adfa007c2724af8b46ee39d71267cd45f1c0
source="$revision:src/torchzimtohrli/_alignment.py"
git show "$source" | sha256sum
git show "$source" | sed 's/down < diagonal/down <= diagonal/' | sha256sum
```

The producer’s [installation audit](https://github.com/turian/torchzimtohrli/blob/28d4adfa007c2724af8b46ee39d71267cd45f1c0/tools/check_dist.py)
checks archive bytes and import ownership. The verifier replays the recorded
observations offline. It cannot reconstruct a retained wheel from a log.

Run `cargo test --locked --offline --test tie installed_wheel_wrong_move_and_restoration`.
We require identical original and restored reports, a single changed tie
and the same public waveform distance in all three observations. This
experiment returned to the unchanged installation in a fresh interpreter.
A fresh reinstall of the original archive is a separate check. A development
build labelled 0.9.0 still requires independent release qualification.

The [reader](../src/bin/tie.rs) accepts observations labelled `0.9.0` through
`0.9.7`, `0.9.9` or `0.9.10` under one rule. It applies no per-version metadata profile and identifies
the observed code by the alignment module's SHA-256.
