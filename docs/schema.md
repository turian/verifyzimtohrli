# Portable observations, version 1

We use one UTF-8 JSON envelope for a manifest and its ordered cases. Each case
contains a fixture, trace and result. The envelope version applies to all four
records. We can recover every sample and state word from the document alone.
The [schema](../schemas/bundle-v1.schema.json) checks structure. We also apply
the cross-field and digest checks in [the Rust validator](../src/schema.rs)
by deserializing a `Bundle` and calling `validate()`. Both refuse a name that is
empty or holds only white space, and both count U+0085 and U+FEFF as white space. These checks establish
well-formedness. The comparison policy decides which observations to require
and how to compare them.

## Which inputs and execution?

We name the reference target in `profile` and `source_revision`, and the
independently frozen numerical policy in `policy_id` and `policy_sha256`.
The latter hashes the exact policy file bytes. We pin the expected bundle
outside the submission. In `execution` we record the observing engine, build,
settings, hardware and dispatch, or a digest identifying that full record.
The engine can differ from the target. We label the permitted use as
`private`, `restricted` or `cleared` in `redistribution`. The label carries no
publication authority.

We require `version` 1, a nonempty `cases` list and a unique `id` per pair.
The fixture's `recipe` identifies either the versioned generator and seed or
the licensed acquisition record, decoding and preprocessing. Each fixture
has matched `reference` and `estimate` arrays of normalized finite binary32
samples in [−1, 1] at `sample_rate` 48000 Hz. We set `units` to `normalized`.
We use shape `[C,T]` with axes `["channel","sample"]`, one or two channels,
at least one sample, zero origins and no padding. Channel 0 is mono or left,
channel 1 is right. Sample 0 is the first decoded sample. Sample i is at
i / 48000 seconds. Pair-level folds have no channel axis.

## What was observed?

We list `trace` fields in execution order and `result` fields in reduction
order, with a unique `name` across both lists. The trusted inventory sets
`required` for each field. We preserve that flag and the field's position
even if an adapter lacks the observation.

| Authority | Payload |
| --- | --- |
| `measured` | Engine observation in `data` |
| `derived` | Analytical consequence in `data` |
| `predicted` | Prediction in `data`, pending measurement |
| `unavailable`, `failed`, `skipped`, `unsupported` | Nonempty `reason` giving the cause |

We omit the unused payload or set it to null. A measurement of zero and an
observed empty path both carry arrays. Recording a prediction preserves its
origin even if later measurements agree.

For state transitions we pair `<state>.before` and `<state>.after` on matching
axes. We use a separate integer field for the selected branch with its codebook
fixed by the target profile. The sample or frame axis identifies the update.
We record actual frame sample indices separately when the frame clock or
flush semantics matter. A `path` field has u32 axes `["step","coordinate"]`,
shape `[capacity,2]`, valid lengths `[L,2]` and zero origins. Row k holds the
reference and estimate frame indices in that order. We retain repeated
coordinates and stop after L rows. For independent stereo paths we use
`channel.0.path` and `channel.1.path`. Reachability and tie behavior are
questions for the profile and runner.

## How do we decode an array?

We store dense row-major arrays, last axis fastest. For each distinct axis
name in `axes`, we give a signed integer `origin`, allocated `shape` and
`valid` length from zero through that allocation. We add the origin to a
storage index to obtain its logical coordinate. The valid rectangle is the
Cartesian product of those prefixes. We fill unused storage with all-zero
words. The product of the allocated lengths equals the length of `words`.
A scalar has four empty metadata lists and one word.

Each word is a lowercase, zero-padded hexadecimal **numeric bit pattern**.
We encode IEEE binary32 (`f32`), signed two's complement (`i32`) and unsigned
(`u32`) in eight digits, IEEE binary64 (`f64`) in sixteen. For example,
`80000000` as f32 is negative zero. We reject nonfinite values in this
version. For `sha256` we concatenate each word's **little-endian bytes** in
storage order, including padding, without metadata or separators. All SHA-256
digests use 64 lowercase hex digits. The outer bundle pin binds the metadata,
order and coverage as well.

## Can another producer reproduce it?

The [example](../schemas/example.json) is an analytical two-sample running
sum. Its policy digest covers the ASCII bytes `codec-only` with no newline.
We use it only to exercise the codec. We include the sign bit of zero, state
on both sides of the update, a positive-value flag, an identity path, an
unavailable field and a binary64 difference of 0.75. No metric was run.

On a staged build worker we run the [independent Rust producer](../src/bin/wire_example.rs).
It constructs the JSON directly without importing the verification codec.

```sh
(
set -eu
out=$(mktemp -d)
trap 'rm -f "$out/transpose.json" "$out/hash.json" "$out/duplicate.json" && rmdir "$out"' EXIT
cargo run --locked --offline --bin wire_example | cmp - schemas/example.json
for fault in transpose hash duplicate
do
  cargo run --locked --offline --bin wire_example -- -fault "$fault" > "$out/$fault.json"
  sha256sum "$out/$fault.json"
done
)
```

The [offline integration test](../tests/schema.rs) compares the complete
example bytes and the three malformed output digests against the
[original producer](https://github.com/turian/verifyzimtohrli/blob/4e921bd4a6b37671b20fc52cac9ddf9712dae309/schemas/example.go).
We also decode and reconstruct the fixture and trace words, serialize the
record again and check all three rejection reasons.

To reconstruct the historical evidence we can use the linked original
revision on a staged worker with Go. We hash all standard output, including
the final line feed, for each of the following commands. We need only
Rust for the current producer.

```sh
go run schemas/example.go -fault transpose | sha256sum
go run schemas/example.go -fault hash | sha256sum
go run schemas/example.go -fault duplicate | sha256sum
```

We reject unknown versions, unknown or repeated fields and records written as
arrays without field names.
For any incompatible change we assign a new version, preserve the old bytes
and pin, and generate a separately pinned conversion with explicit provenance.
A converter must mark unavailable observations and retain the original
authority of every copied value.
