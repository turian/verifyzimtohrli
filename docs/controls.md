# Which public channel differs first?

We use the [Rust recount](../src/bin/controls.rs) to check the
[installed CPU scorer’s report](https://github.com/turian/torchzimtohrli/blob/2c9413c9c4509fd9ac7cf3a4c2fdb70988a77c00/tools/replay_controls.py).
We compare raw channel distances for [129 regression pairs](synthetic.md).
These contribute zero pairs to the listening benchmark.

## Reproduce the recount

We run [Native references](../.github/workflows/reference.yml) with
`torch_controls` enabled. We first require the [native repeatability
check](repeatability.md) on the Linux x86-64 worker. We use Google's
[fixed revision](https://github.com/google/zimtohrli/tree/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94)
with [the pinned build](../adapters/reference/pins.json) and static SSE2.
We use one Torch CPU thread, Python 3.13.18 and Torch 2.14.1+cpu.
After both adapters have written their files, we can repeat the comparison
offline on that worker.

```sh
cargo run --locked --offline --bin controls -- \
  "$RUNNER_TEMP/zimt/fixtures.json" "$RUNNER_TEMP/zimt/repeat.json" \
  "$RUNNER_TEMP/candidate-controls.json"
```

We verify the second native file's hash against the successful repeatability
receipt and require the recorded baseline to match. We regenerate the
[frozen inputs](../fixtures/synthetic/v1.json), verify their pair hashes
and check both files against the ordered channel hashes and sample counts.
We require 154 finite binary32 distances from each scorer, including both
channels of duplicated mono pairs. We recompute both `synthetic-scores-v1`
digests and require the [observed Google digest](https://github.com/turian/verifyzimtohrli/issues/18#issuecomment-7727507983).

## Read the receipt

We recompute every difference in inventory order, then zero-based channel
order. We check the adapter's claimed digests, equality decision and entire
ordered list of changed operands and absolute errors. The `control-recount-v1`
receipt gives the count and the first changed public ID, channel and two
binary32 words in hexadecimal. Equal sequences give `first_difference: null`.
A zero sign change counts even when the absolute error is zero.

| Exit | Meaning |
| --- | --- |
| 0 | We reproduced the adapter's report, including any differences. |
| 1 | The report contradicts the rows. We retain our independent witness. |
| 2 | Evidence is missing, malformed or outside the pinned comparison. We emit only a fixed diagnostic. |

We test a signed-zero change, a false claim of agreement and restoration
in the [binary tests](../src/bin/controls.rs). The [CLI tests](../tests/controls.rs)
also reject a stale receipt, reordered or duplicated channels, changed
samples and fabricated native scores. We run both with
`cargo test --locked --offline --bin controls --test controls`.

We rely on the workflow for process isolation, source selection and package
installation. A receipt alone cannot prove how either scorer ran. We keep
listening-study files and locators outside this command. Intermediate
decisions, a [numerical policy](https://github.com/turian/verifyzimtohrli/issues/17)
and [wheel qualification](candidate.md) remain unmeasured here.
