# What ran in each reference process?

We exercise the public `Pyohrli().distance(reference, estimate)` call at
48 kHz on normalized, contiguous binary32 samples. We pass each channel
separately, including the unequal-channel stereo case. We measure raw
distances, with no MOS conversion or channel fold.

The [download lock](pins.json) identifies seven inputs from the
[audio-factors recipe](https://github.com/turian-2027/audio-factors/blob/6de41a16d526a97936abeb8dee538215abd675c3/metric_environments/zimtohrli/build_runtime.py).
Access to that repository is unnecessary for reproduction. We check each
archive before extraction. We pin the Debian userspace, GCC 14.2 and C++17,
disable floating-point contraction and select Highway's static SSE2 target.
We require `cosf`, `sinf`, `logf`, `expf` and `pow` to be glibc imports, because
other versions [can change scores](../../docs/budgets.md#frontend-simd-fma-and-glibc-trig-rounding-floor).
A planted program with its own `logf` must be rejected.
We compile Google's unpatched [binding](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/setup.py)
with its own build command, retaining the object files for the direct C++
probe. We cannot infer the compiler or active CPU target of the original
application or challenge wheel. See the [source audit](../../docs/source-audit.md).

## Reproduce on a Linux x86-64 build worker

We use the [hosted job](../../.github/workflows/reference.yml) with a new
private directory. We use the [pinned Rust toolchain](../../rust-toolchain.toml),
Python 3.11 or later, curl, GNU tar and Docker. The digest-pinned container has no network for compilation or scoring.
A read-only stage and isolated CPython 3.13.9 processes keep the two extensions
named `_pyohrli` apart. We check both wrapper and extension paths and digests.
The replay uses an already trusted stage and local image. The build manifest
detects accidental substitution. It carries no signature, so it cannot vouch for an
untrusted stage.

```sh
cargo build --locked --bin build_reference --bin native_repeat
python3 -I adapters/reference/stage.py "$RUNNER_TEMP/zimt"
cargo run --locked --offline --bin synthetic -- export "$RUNNER_TEMP/inputs"
python3 -I adapters/reference/stage.py "$RUNNER_TEMP/zimt" --replay \
  --fixtures "$RUNNER_TEMP/inputs"
cargo test --locked --offline --bin native_repeat
mv "$RUNNER_TEMP/zimt/fixtures.json" "$RUNNER_TEMP/zimt/first.json"
python3 -I adapters/reference/stage.py "$RUNNER_TEMP/zimt" --replay \
  --fixtures "$RUNNER_TEMP/inputs"
target/debug/native_repeat "$RUNNER_TEMP/zimt" "$RUNNER_TEMP/inputs"
```

We build the tools and run the smoke checks. We then replay the
same exported inputs in two separate processes and check the
[repeatability records](../../docs/repeatability.md) in CI order. For a
standalone smoke replay on an existing stage, we use
`python3 -I adapters/reference/stage.py "$RUNNER_TEMP/zimt" --replay`.

We write `smoke.json` for identity, gain, delay, a final sample after eight
full 564-sample blocks and asymmetric stereo. We check rejection of a bad
archive, a missing extension and an extension swapped between builds. We
compare the pristine and instrumented [alignment probe](../../fixtures/alignment/native.cc)
outputs byte for byte and retain its observations in `v09.jsonl`.

We write `fixtures.json` in the [synthetic inventory](../../fixtures/synthetic/v1.json)
order after checking the exported hashes. The [challenge source distribution](https://pypi.org/project/zimtohrli/0.2.1.post1/#files)
copies eight rows for the NSIM window. Inputs of 3,948 samples or fewer cannot
guarantee eight frames, so we mark them unsupported for the challenge profile.
We do not infer the precise wheel implementation from this
source. Google and challenge results can legitimately differ.

The private `native-smoke-v1` reports contain build and platform details,
loaded file hashes, exit status and one record per ordered pair and channel.
We print status, counts and digests. For a failure we can also report adapter
line numbers, exception classes and the affected profile. For trace failures
we distinguish `alignment/trace.py` and `filter/trace.py` and report known
operand names. We keep observed words and exception messages in the private
log. The [offline controls](../../docs/dispatch.md) cover these diagnostics
and substitutions in the sealed build. Hosted workers discard the reports
and private diagnostics after the job. An authorized worker can retain the
directory privately under the [permissions inventory](../../docs/permissions.md).
These observations do not freeze numerical tolerances or qualify a candidate.

## Which Python versions do we exercise?

We check the native replay receipts in Rust. We run the offline ODAQ
parser and reference dispatch controls with CPython
3.11.18, 3.12.16, 3.13.18, 3.14.10 and 3.15.2 in one
[hosted job](../../.github/workflows/reference.yml). We compile the native
references once and preserve their separate CPython 3.13.9 ABI. Passing
the portable checks does not establish support for loading the original
binary extensions on another interpreter.
