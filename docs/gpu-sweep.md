# Which GPU observations cover the proposed wheel?

We check the [shared architecture list](../scripts/gpu-matrix.yaml) against
independently pinned evidence. A claimed device name alone cannot establish
coverage. We require the recorded name and compute capability and replay the
product's existing checks on the actual observations. The architecture
comparison is one part of the [release matrix](https://github.com/turian/verifyzimtohrli/issues/300).

## What does the wheel declare?

For new candidates we check the static inventory against a separately
reviewed digest. We read the same bytes as the full sweep.

```sh
cargo run --locked --bin release -- verify-gpu-wheel "$WHEEL" "$WHEEL_SHA256"
```

We require the exact module list, empty typing marker, metadata filenames
and the canonical `torchzimtohrli/gpu-capabilities.json` document.
The [source scan](../scripts/gpu_sweep/capabilities.rs) checks
the custom tier and the expected CUDA definitions in their owning modules.
The manifest must declare exactly those kernels: six with the two gradient
kernels, or four for the published 0.9.5 wheel.
We reject extra files and recognized kernel or loader markers in other
modules. This lexical check can miss dynamically constructed code. It
cannot establish what PyTorch loads at runtime or replace package integrity
checks. A successful standalone scan establishes only the static inventory.

## Replay a historical example

We use an isolated directory on a build worker and set `WHEEL` to the
[0.9.4 wheel](https://pypi.org/project/torchzimtohrli/0.9.4/#files).
The [example index](../verification/gpu-sweep-example.json) identifies
the exact inputs. This example deliberately exits 2.

```sh
work=$(mktemp -d)
cp verification/gpu-sweep-example.json "$work/sweep.json"
cp verification/gpu-loader-0.9.4-a100.json "$work/A100-40GB.json"
cargo run --locked --bin release -- verify-gpu-sweep "$work" 6176ae9cdfae373b8a60df435032bace0f56406f6fa4f3aea839f02b14c93ae5 "$WHEEL"
```

The [archived loader observation](../verification/gpu-loader-0.9.4-a100.json)
records an A100 80GB PCIe. We allow that substitution for the A100-40GB
slot with a warning. Six mandatory architectures have no evidence in this
example, so the result is **BLOCKED**.

## Compare quiet bands on the installed wheel

We generate three one-second sine pairs at 48 kHz, ordered by frequency
(1, 15 and 23 kHz). We compute the sine in binary64 and narrow it to
binary32 before scaling. We write the quiet tone at gain `1e-6` followed
by the sum of that tone and a copy at gain `0.5`. We pin the concatenated
little-endian bytes against the [original comparison](https://github.com/turian/torchzimtohrli/issues/404).
The generator stops if the bytes change.

We copy both `gpu_loader.py` and `observe_gpu_sweep.py` from the pinned
`tools/verification` directory into `$OBSERVERS` outside both checkouts.
We install NumPy and CUDA bindings as well as the metrics extra.
We run the [sweep observer](https://github.com/turian/torchzimtohrli/blob/64b39be4e0af24901d1b30958e19329c2e04783b/tools/verification/observe_gpu_sweep.py)
on the installed wheel. We set
`observer_commit` to `64b39be4e0af24901d1b30958e19329c2e04783b` and
pin the resulting file for each requested SKU in `files`.

```sh
cargo run --locked --bin release -- quiet-band-inputs > quiet.f32
python -I "$OBSERVERS/observe_gpu_sweep.py" "$WHEEL" < quiet.f32 > "$SKU.json"
```

We check both orders and both identities through the public details call
on CPU, eager CUDA, automatic CUDA and fused CUDA. We require zero for
each identity and agreement within `2^-24` of each recorded Google
addition distance. We require exact equality for single calls, reversed
batches and the corresponding mono channel. A missing observation blocks
the check. We retain the loader-only format solely for the incomplete
historical example above.

The [quiet-band reader](../scripts/gpu_sweep/quiet.rs) checks the supplied
scores. The loader probe exercises different inputs in the same process.
We make no inference about audibility from these distances.

The filename specifies the request independently of the observed
device. The [loader reader](../scripts/gpu_loader.rs) verifies the script
digest, observed calls, module identities, inputs and replica arithmetic.
We require the reviewed observer commit in the index. We also require
native CUBIN loads and reject repeated binary hashes across architectures.
The probe records a driver API version. The loader probe alone cannot establish the installed
driver package or reference parity.

### Seven-device rehearsal

The [0.9.5 rehearsal index](../verification/quiet-bands-0.9.5/sweep.json)
binds the observations on T4, A10, A100, L40S, H200, B200 and RTX PRO 6000.
We used PyTorch 2.14.1+cu130. `nvidia-smi` in the
[worker logs](https://github.com/turian/verifyzimtohrli/pull/489) reported
driver package 620.70.10. The raw JSON records the driver API version, 13.5,
which does not identify the package. All identities gave zero. The
[Google comparison](https://github.com/turian/torchzimtohrli/issues/404)
measured each addition in both directions and obtained the same value.
Both directions matched Google exactly at 1 and 23 kHz. At 15 kHz
we obtained 0.02804654836654663 against 0.028046607971191406, exactly
`2^-24` lower (see the
[reference ledger](reference-bugs.md#summary-of-findings)). These checks concern the [rehearsal wheel](https://github.com/turian/torchzimtohrli/issues/402#issuecomment-7898910477).

```sh
cargo run --locked --bin release -- verify-gpu-sweep verification/quiet-bands-0.9.5 a2ceddb9619f30202102566a6ee511e1382cb6e8b89a3272ee69ae0f7101e9cf "$WHEEL" --observations-only
```

## Did the gradient kernels run?

Scores never run the two gradient kernels, so a wheel that ships them owes a second
record per architecture, `$SKU.gradient.json`. Without it the sweep is **BLOCKED**, even
with `--observations-only`. We exempt two 0.9.5 wheels, the rehearsal and the published one,
by digest, and the historical example above, which always exits 2. We do not infer an
exemption from the source, where a scan could miss a moved kernel.

```sh
cargo run --locked --bin front-end-gradient -- inputs > recipe.json
python -I "$OBSERVERS/observe_gpu_gradient.py" "$WHEEL" < recipe.json > "$SKU.gradient.json"
```

We take the [observer](https://github.com/turian/torchzimtohrli/blob/b2e06373c584c0b0c0b0730ef2620440dd8ae2c5/tools/verification/observe_gpu_gradient.py)
and the two files beside it from that commit, set `gradient_observer_commit` in the index
to `b2e06373c584c0b0c0b0730ef2620440dd8ae2c5`, and pin each record in `files`.

The [gradient reader](../scripts/gpu_sweep/gradient.rs) requires the same device as the
loader record, one native binary for the forward kernels and one for the gradient kernels,
and exactly one completed launch of each of the five kernels in each of the four cases. It
compares every gradient with [our own](gradient.md#checking-the-hand-written-filter-gradient)
within the same allowance. The name of the graph node is not enough, because its backward
pass can fall back to recorded operations. The CUDA front end takes lanes in pairs, so the
observer sends each case with its reversal in time, and we check both lanes against our own
gradients. The cases have up to 1,500 samples.

**No GPU has produced such a record yet (`UNMEASURED`).** Our tests use synthetic records.

## What if the driver-580 job cannot run?

An outage may stop the Hugging Face H200 job. We allow one attempt and two retries. After
that the sweep is **BLOCKED**, unless we can reuse a prior live result for the same wheel
bytes and the same freshly resolved lockfile bytes. The
[outage rule](../scripts/gpu_sweep/outage.rs) reads three files, each pinned in `files`.

| File | Contents |
| --- | --- |
| `driver-580.lock` | The dependency lock freshly resolved for this run |
| `driver-580.json` | This run's attempts |
| `driver-580.prior.json` | The record of the run whose live result we reuse |

A record has the `schema` `driver-580-lane-v1`, the `wheel_sha256`, the `lockfile_sha256`
and a list of `attempts`. An attempt is `{"outcome": "outage"}`, or `"observed"` with the
raw `observation`.

- A record holds one to three attempts. Only the last may be observed, so we never retry
  after a result. Any observed failure fails the sweep.
- Fewer than three outages block with a request to retry.
- We reuse only after three outages. Both records must name the wheel under test and the
  digest of `driver-580.lock`. We compare the whole wheel, which is stricter than the
  [executable bytes](https://github.com/turian/verifyzimtohrli/issues/300) alone: a change
  to the version or other metadata also refuses reuse.
- We read no recorded verdict. The prior record must hold the raw live observation, and the
  same reader judges it again. A blocked or reused run has no observation to pass on.
- A submitted record is checked with `--observations-only` too.

**No reader for the driver-580 controls exists yet.** Every observation, new or reused, is
**BLOCKED**, so this rule cannot yet pass the lane. A reader must also check that the
observation itself names the wheel and lock digests it is given. The rule cannot tell a real
outage from a job that crashed and was recorded as one, show that the lock was freshly
resolved, or show that the prior run belonged to a release. We rely on the review of the
pinned index for those.

## How to interpret a new result

Use the SHA-256 of an independently reviewed `sweep.json` from the approval
record. A sidecar supplied by the worker cannot authenticate its own run.
We check the exact wheel and attachment bytes against that index, reject
duplicate keys and accept only the product-specific files above. The
index establishes byte identity relative to the supplied pin. It cannot
authenticate a worker or prove execution.

The shared policy requires seven distinct architectures. It allows the
listed A100 and H100 substitutions with warnings. A missing advisory B300
is a warning where the product reader permits it. We still check every
submitted B300 observation.

- An observed failure exits 1. Missing, unreadable or inconsistent evidence
  blocks the check with exit 2.
- Appending `--observations-only` limits the check to the evidence above.
  Only this scoped check can exit 0. We never use it to authorize publication.
- Full verification remains **BLOCKED** even after a successful partial
  replay. We scan the pinned wheel after complete architecture coverage.
  We still need the shared run receipt, L40S ODAQ and sanitizer results, dual-L40S
  isolation, the old-runtime job and the driver-580 controls. We accept
  reuse only under the [driver-580 rule](#what-if-the-driver-580-job-cannot-run). A PyPI reinstall and periodic monitoring remain separate.

We exercise the reader and its negative controls with
`cargo test --locked --bin release gpu_sweep`.
