# Which public channel differs first?

We use the [Rust recount](../src/bin/controls.rs) to check the
installed CPU scorer. We run `tools/verification/observe_controls.py` from a
[torchzimtohrli revision pinned separately](../.github/workflows/reference.yml)
from the wheel. We give it only waveforms, pair names and the call order.
We compare raw channel distances for [129 regression pairs](synthetic.md).
These contribute zero pairs to the listening benchmark.

## Reproduce the recount

We run [Native references](../.github/workflows/reference.yml) with
`torch_controls` enabled. On the Linux x86-64 worker we first run the
[native smoke check](../adapters/reference/README.md) and then two
synthetic replays of the native builds. Only the two synthetic replays
enter the [native repeatability check](repeatability.md). We use Google's
[fixed revision](https://github.com/google/zimtohrli/tree/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94)
with [the pinned build](../adapters/reference/pins.json) and static SSE2.
We use one Torch CPU thread, Python 3.13.18 and Torch 2.14.1+cpu.
Before starting the scorer, the [launcher](../scripts/run_controls.rs)
runs the following independent check on the host. We require the pinned
package directory to contain only the eleven allowlisted regular Python source
files, plus the empty regular PEP 561 `py.typed` marker on the pinned `0.9.1`, `0.9.2` and `0.9.3` releases
(and no `py.typed` on `0.9.0`). We reject a linked package root, linked or
non-empty markers, linked modules, subdirectories, cached bytecode, compiled
extensions and unexpected files before import. Python’s `-B` prevents cache
writes but still permits reads. This check covers the package directory
against the independently [pinned release digests](../src/releases.rs). We rely on the launcher for
the interpreter and surrounding environment.

```sh
cargo run --locked --offline --bin controls -- check-installed \
  "$RUNNER_TEMP"/candidate-wheel/lib/python3.13/site-packages/torchzimtohrli
```

We then start three fresh Torch containers from the same digest-pinned
`gcc:14.2.0-bookworm` image as the native stage. The interpreter, installed
package and inputs are read-only. Each run has temporary storage, no
network and no writable host mount.
Before each container starts we require every requested mount to be one exact
listed file: the launcher, an observer, a recipe or a single synthetic input.
A directory, an unlisted neighbor, the native stage and a link on the way to any
of them all fail. Candidate build code runs on the same host before this point,
so just before mounting an observer or the ODAQ script we also require the
SHA-256 of its [pinned revision](../.github/workflows/reference.yml). The ODAQ
script comes from that separately pinned checkout, not from the wheel producer's.
The [ODAQ replay](odaq.md) takes its digest as an argument, which the workflow supplies.
The interpreter and the installed environment are mounted as directories and
this file check does not cover them. Inside each score, resonator and energy
container we check that the native stage, `/native.json` and `/stage` are absent,
that the inputs and interpreter configuration are readable and cannot be
opened for append, and that temporary storage is writable. The host saves each receipt separately. The launcher records numeric CPU
family and model. The changed user space, including glibc, prevents us
from attributing a difference from [earlier Ubuntu runs](https://github.com/turian/verifyzimtohrli/issues/17#issuecomment-7729565718)
to CPU family alone.

We score every pair separately in two processes, then rotate the rows
within each of 20 groups of identical shape in a third. We restore inventory
order before comparing the 154 channel scores with both the scalar run and
the native records. The second comparison uses the same reader with
`candidate-controls-batched.json` in the last argument. For these controls
we check exact replay on a fixed CPU. This sets no CPU-to-CUDA tolerance.

We give the isolated filter probe five impulses first and compare all seven
resonator operands on the host. Only then do we start a second container
with the five native drives, which are the inputs to the energy stage. We record 1,280 frame energies and 640 carry
values in aggregate. We check coverage and the numeric fields before
printing the counts and maximum absolute differences. We preserve
signed-zero changes in the word counts. We also [recount the private
binary32 words](energy.md) against the native trace and check the digest
and summary. We set no energy threshold here.

Before the Rust recounts we compare the replay’s archive identity with
the verified match and recompute the hashes of both scalar reports,
the batched report and its call order. We can repeat the comparison
offline on that worker.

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
the eleven Python files under `src/torchzimtohrli` at that revision
by hashing the compact JSON object of base names and lowercase file
SHA-256 digests in sorted key order, without a trailing newline. We
omit arbitrary environment strings from the public report.

## Did the batched scorer use the intended order?

Scores alone cannot answer this, because a scalar replay could return the same
ordered scores. We run
`target/debug/run_controls batch-order` and require a separate `torch-cpu-batch-order-v1` receipt
from the third Torch container. The host builds both JSON files
from the candidate's observation. Each container sends one observation in
8-byte little-endian length-prefixed frames (`encode_frame` and
`decode_frame` in [`scripts/run_controls.rs`](../scripts/run_controls.rs),
preserving any embedded NUL bytes and rejecting truncated or trailing bytes)
and checks them before the usual score recounts.

```sh
batched="$RUNNER_TEMP/candidate-controls-batched.json"
cargo run --locked --offline --bin controls -- check-batches \
  "$batched" "$batched.batch-order.json"
```

We check the inventory SHA-256 and recompute the candidate score digest
from the 154 binary32 words. The sidecar binds both digests to an ordered
`calls` array. Each entry gives the observed `shape` as
`[batch, channels, samples]` and the zero-based pair `indices` in call
order. From the frozen inventory alone we form 20 groups of equal
channel and sample counts, ordered by first occurrence. Within each
group we move the first pair to the end. For example, the first call
has shape `[5, 1, 1]` and indices `[1, 2, 3, 40, 0]`.

We require exact agreement on every shape and index. We check rejection
of a missing call, swapped calls, duplicate or missing indices, an
unrotated group, a changed shape, stale hashes and a changed zero sign.
Restoring both files must reproduce the original result and file hashes.
The host writes this sidecar from its own call plan, so agreement here
shows only that the saved receipt still matches the plan. The evidence that
the scorer followed the plan comes earlier. For every call the pinned observer
reports the input and output shapes and a SHA-256 digest of each channel it
passed to the scorer. Before saving a report, the host requires those shapes to
match the plan and those digests to match the regenerated controls. We rely on
the observer to report these values faithfully.

## Read the receipt

We recompute every difference in inventory order, then zero-based channel
order. The host computes the saved digests, equality decision and ordered list
of changed operands and absolute errors from the candidate's distances. The later
check repeats that calculation with the same Rust function. Thus
`candidate_report: MATCH` shows that the saved report agrees with its rows. It
is not a second implementation. We check the native rows against a pinned
digest and test the calculation on planted changes. The `control-recount-v1`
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
exercise the [native receipt encoder](../adapters/reference/repeat.rs)
on dummy rows. We reject repeated JSON keys at any depth, positional records
in place of named fields, duplicate module names, exchanged file hashes,
unrecognized or changed dispatch, a stale receipt, linked replay files,
reordered or duplicated channels, changed samples and fabricated native
scores. We run these with
`cargo test --locked --offline --bin controls --test controls`.

After all three fresh replays the launcher runs the following tests.

```sh
ZIMT_CONTROL_MODULES="$RUNNER_TEMP/candidate-wheel/lib/python3.13/site-packages/torchzimtohrli" \
  cargo test --locked --offline --test controls -- --ignored
```

On a scratch copy of the installation we add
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
