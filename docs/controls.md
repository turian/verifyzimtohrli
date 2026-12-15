# Which public channel differs first?

We use the [Rust recount](../src/bin/controls.rs) to check the
[installed CPU scorer’s report](https://github.com/turian/torchzimtohrli/blob/b1899b01faadcea336937f47dee7e74344257743/tools/replay_controls.py).
We compare raw channel distances for [129 regression pairs](synthetic.md).
These contribute zero pairs to the listening benchmark.

## Reproduce the recount

We run [Native references](../.github/workflows/reference.yml) with
`torch_controls` enabled. We first require the [native repeatability
check](repeatability.md) on the Linux x86-64 worker. We use Google's
[fixed revision](https://github.com/google/zimtohrli/tree/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94)
with [the pinned build](../adapters/reference/pins.json) and static SSE2.
We use one Torch CPU thread, Python 3.13.18 and Torch 2.14.1+cpu.
Before starting the scorer, the [launcher](../scripts/run_controls.sh)
runs the following independent check on the host. We require the pinned
package directory to contain only regular Python source files. We reject
a linked package root, linked modules, subdirectories, cached bytecode and
compiled extensions before import. Python’s `-B` prevents cache writes
but still permits reads. This check covers the package directory. We rely
on the launcher for the interpreter and surrounding environment.

```sh
cargo run --locked --offline --bin controls -- check-installed \
  candidate/.venv/lib/python3.13/site-packages/torchzimtohrli
```

We then start three fresh scorer containers
from the same digest-pinned `gcc:14.2.0-bookworm` image as the native
stage. The interpreter, installed package and inputs are read-only. Each
run has temporary storage, no network and no writable host mount.
Inside each container we check that the inputs and interpreter configuration
are readable, cannot be opened for append and that temporary storage is
writable. The host saves each receipt separately. The launcher records numeric CPU
family and model. The changed user space, including glibc, prevents us
from attributing a difference from [earlier Ubuntu runs](https://github.com/turian/verifyzimtohrli/issues/17#issuecomment-7729565718)
to CPU family alone.

We score every pair separately in two processes, then rotate the rows
within each of 20 groups of identical shape in a third. We restore inventory
order before comparing the 154 channel scores with both the scalar run and
the native records. The second comparison uses the same reader with
`candidate-controls-batched.json` in the last argument. For these controls
we check exact replay on a fixed CPU. This sets no CPU-to-CUDA tolerance.

The isolated filter probe starts from five native drives. We require its
existing resonator checks and record 1,280 frame energies and 640 carry
values in aggregate. We check coverage and the numeric fields before
printing the counts and maximum absolute differences. We preserve
signed-zero changes in the word counts. We set no energy threshold here.

We can repeat the comparison offline on that worker.

```sh
cargo run --locked --offline --bin controls -- \
  "$RUNNER_TEMP/zimt/fixtures.json" "$RUNNER_TEMP/zimt/repeat.json" \
  "$RUNNER_TEMP/candidate-controls-first.json" \
  "$RUNNER_TEMP/candidate-controls-second.json"
```

We verify the second native file's hash against the successful repeatability
receipt and require the recorded baseline to match. We regenerate the
[frozen inputs](../fixtures/synthetic/v1.json), verify their pair hashes
and check all three runs against the ordered channel hashes and sample counts.
We require 154 finite binary32 distances from each run, including both
channels of duplicated mono pairs. We recompute the `synthetic-scores-v1`
digests and require the [observed Google digest](https://github.com/turian/verifyzimtohrli/issues/18#issuecomment-7727507983).

We require matching Torch CPU dispatch labels from the x86 list in the
[reader](../src/bin/controls.rs). We reject duplicate module names before
hashing. We bind the host observation and both reported module maps to
the [ten Python files](https://github.com/turian/torchzimtohrli/tree/b1899b01faadcea336937f47dee7e74344257743/src/torchzimtohrli)
by hashing the compact JSON object of base names and lowercase file
SHA-256 digests in sorted key order, without a trailing newline. We
omit arbitrary environment strings from the public report.

## Read the receipt

We recompute every difference in inventory order, then zero-based channel
order. We check the adapter's claimed digests, equality decision and entire
ordered list of changed operands and absolute errors. The `control-recount-v1`
receipt compares Google to the first Torch run at the top level.
Within `candidate_repeat` we report the second file and score hashes,
whether its Google comparison is accurate, and how the two Torch runs
differ. Each comparison gives the count and the first changed public ID,
channel and two binary32 words in hexadecimal. Equal sequences give
`first_difference: null`. The repeat also gives maximum absolute and
ULP differences with the first `[id, channel]` attaining each positive
maximum, or `null` when it is zero. A zero sign change counts as a
different word with zero absolute and ULP error.

| Exit | Meaning |
| --- | --- |
| 0 | Torch repeated exactly and both reports match our recount, including any differences from Google. |
| 1 | A candidate word changed between runs or a report contradicts its rows. |
| 2 | Evidence is missing, malformed or outside the pinned comparison. We emit only a fixed diagnostic. |

We test a signed-zero change, a false claim of agreement and restoration
in the [binary tests](../src/bin/controls.rs). The [CLI tests](../tests/controls.rs)
require `python3` on the path for the [native receipt encoder](../adapters/reference/repeat.py)
on dummy rows. We reject duplicate module names, exchanged file hashes,
unrecognized or changed dispatch, a stale receipt, linked replay files,
reordered or duplicated channels, changed samples and fabricated native
scores. We run these with
`cargo test --locked --offline --bin controls --test controls`.

The launcher additionally runs `cargo test --locked --offline --test controls -- --ignored`
after all three fresh replays. On a scratch copy of the installation we add
`metric.abi3.so` and `metric.pyc` separately. We require a blocked host
check each time and the same successful digest after removing each file.

The receipt test requires the real native digest and a successful recount.
In a scratch copy of each scalar receipt in turn we flip the low bit of the
binary32 distance for `first-1`, channel zero, leaving its comparison stale.
We require exit 1, both predicted
words at that channel, exactly one changed channel and a maximum of one
ULP. Separately we invert just the reported digest agreement and require
exit 1 with zero changed channels. In both cases the unchanged report must
still match. Restoring the original file bytes must reproduce the
entire successful recount, including its file hashes.

We rely on the workflow for process isolation, source selection and package
installation. A receipt alone cannot prove how either scorer ran. We keep
listening-study files and locators outside this command. Intermediate
decisions, a [numerical policy](https://github.com/turian/verifyzimtohrli/issues/17)
and [wheel qualification](candidate.md) remain unmeasured here.
