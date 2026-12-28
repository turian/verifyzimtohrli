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
The manifest must declare exactly those kernels: nine with the kernel that adds
the gradients of repeated frames, eight for the published 0.9.6 wheel, which has
the window-sum kernel of the similarity but not that one, seven with the grid
kernel of the fused walk but no window-sum kernel, six for a product with
neither of those two, or four for the published 0.9.5 wheel.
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
python -IB "$OBSERVERS/observe_gpu_sweep.py" "$WHEEL" < quiet.f32 > "$SKU.json"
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

A wheel with the window-sum kernel loads it as a third binary, once per device,
on the first fused call. A wheel with the repeated-frame kernel compiles both into
that binary. The published 0.9.5 wheel has neither. The
[loader reader](../scripts/gpu_loader.rs) requires that binary exactly when the wheel's
own declaration names its kernels, and checks its identity, format and device. The pinned observer
does not report the launches of those kernels, so the record shows that they
loaded and not that they ran.

## Did the gradient kernels run?

Scores never run the two gradient kernels, so a wheel that ships them owes a second
record per architecture, `$SKU.gradient.json`. Without it the sweep is **BLOCKED**, even
with `--observations-only`. We exempt two 0.9.5 wheels, the rehearsal and the published one,
by digest, and the historical example above, which always exits 2. We do not infer an
exemption from the source, where a scan could miss a moved kernel.

```sh
cargo run --locked --bin front-end-gradient -- inputs > recipe.json
python -IB "$OBSERVERS/observe_gpu_gradient.py" "$WHEEL" < recipe.json > "$SKU.gradient.json"
```

We take the [observer](https://github.com/turian/torchzimtohrli/blob/d525daa569314bd18164d5aba6ca68ac88eca607/tools/verification/observe_gpu_gradient.py)
and the two files beside it from that commit, set `gradient_observer_commit` in the index
to `d525daa569314bd18164d5aba6ca68ac88eca607`, and pin each record in `files`.

The [gradient reader](../scripts/gpu_sweep/gradient.rs) requires the same device as the
loader record, one native binary for the forward kernels and one for the gradient kernels,
and exactly one completed launch of each of the five kernels in each of the four cases. It
compares every gradient with [our own](gradient.md#checking-the-hand-written-filter-gradient)
within the same allowance. The name of the graph node is not enough, because its backward
pass can fall back to recorded operations. The CUDA front end takes lanes in pairs, so the
observer sends each case with its reversal in time, and we check both lanes against our own
gradients. The cases have up to 1,500 samples.

**Three GPUs have produced such records on development wheels (`MEASURED`).** A Tesla T4 with
PyTorch 2.15.0+cu132 ran a wheel built from torchzimtohrli
[8733a22](https://github.com/turian/torchzimtohrli/commit/8733a22f7bf983a7bea2b3cf821b56f952680ddb),
with an earlier commit of the observer. An L40S and an A10G with PyTorch 2.14.1+cu130 ran a wheel
built from [4fb7d4f](https://github.com/turian/torchzimtohrli/commit/4fb7d4fbb20bb2a364464191cdcb711b3dbdf35f)
with observer files identical to those at the commit above. All passed our reader, and the largest gradient error was 0.25 of what we
allow. Each sweep was **BLOCKED**, as it should be, because it lacked architectures.

**The published 0.9.6 wheel passed this part on all seven required architectures (`MEASURED`),**
[with PyTorch 2.16.0+cu132](https://github.com/turian/torchzimtohrli/issues/229#issuecomment-8083076537)
and the [reader we used](https://github.com/turian/verifyzimtohrli/commit/a72a6c6ee365ab431c2bb6b525c54851aca3db7b).
The largest error was again 0.25 of what we allow. That reader did not yet ask for the record
of the next section, which this wheel fails.

**The published 0.9.7 wheel passed the sweep of that time on the same seven (`MEASURED`),**
[with PyTorch 2.16.0+cu132](https://github.com/turian/torchzimtohrli/issues/229#issuecomment-8088785834)
and the [reader we used](https://github.com/turian/verifyzimtohrli/commit/68345d5922c0a6c29f8a4c3335293da8824b1ed0).
The largest gradient error was 0.25 of what we allow. That reader did not yet ask for the
[record of `torch.func` transforms](#do-scores-work-inside-torchfunc-transforms), which this
wheel fails.

**The published 0.9.9 wheel passed the whole sweep on the same seven (`MEASURED`),**
[with PyTorch 2.16.0+cu132](https://github.com/turian/torchzimtohrli/issues/12#issuecomment-8144551013)
and the [reader we used](https://github.com/turian/verifyzimtohrli/commit/2480167c6aae12e433f6aa62c2c1e7df8d19e10c).
The largest gradient error was 0.25 of what we allow. We did not archive the records of these
three wheels here. Our tests use synthetic ones.

## Do identical gradient calls return identical bits?

The alignment path can visit one frame several times, and the gradient adds those visits.
PyTorch's `gather` adds them with atomic operations, in any order. Two visits add to the same
bits either way, but from three the rounding can differ, so
[identical calls gave different gradients](reference-bugs.md#torchzimtohrli-gives-identical-cuda-gradient-calls-different-bits)
in the published 0.9.6 wheel. A new kernel, `repeat_sum`, adds the visits in path order.

A wheel that owes the gradient record therefore owes a third one per architecture,
`$SKU.repeated-gradient.json`.

```sh
cargo run --locked --bin release -- repeated-gradient-inputs > decay.f32
python -IB "$OBSERVERS/observe_repeated_gradient.py" "$WHEEL" < decay.f32 > "$SKU.repeated-gradient.json"
```

We take this [observer](https://github.com/turian/torchzimtohrli/blob/d525daa569314bd18164d5aba6ca68ac88eca607/tools/verification/observe_repeated_gradient.py)
from the same commit, so `gradient_observer_commit` covers it. The input is white noise of
16,384 samples that decays at two rates. We generate it with multiplications only, because
library exponentials can round differently, and pin its digest.

The [reader](../scripts/gpu_sweep/repeat.rs) requires the wheel and device of the loader
record, PyTorch's default settings and 16 calls. In every call the path that the call itself
used must visit some frame at least three times. All calls must then return the same bits for
both gradients, and `repeat_sum` must finish twice in each, once per input. The record holds
digests, so it says nothing about whether the gradient is right. The gradient record above
checks the front end's part of that.

**We first ran it on two GPUs (`MEASURED`),** an L40S and an A10G, with PyTorch 2.14.1+cu130. In every
call the most visited estimate frame had four visits, and no reference frame had more than two. The published 0.9.6 wheel gave 16 different results in
16 calls on each GPU. A wheel built from torchzimtohrli
[4fb7d4f](https://github.com/turian/torchzimtohrli/commit/4fb7d4fbb20bb2a364464191cdcb711b3dbdf35f)
gave one. We archive the [four records](../verification/repeated-gradient). The published 0.9.7
and 0.9.9 wheels then gave one result on each of the seven required architectures
([0.9.7](https://github.com/turian/torchzimtohrli/issues/229#issuecomment-8088785834), [0.9.9](https://github.com/turian/torchzimtohrli/issues/12#issuecomment-8144551013)).

We do not exempt the published 0.9.6 wheel, so its sweep fails. Our tests replay its two
records and require that failure. We keep the known failure there, and not as a special case in
the reader, so that every pull request shows that the reader rejects real defective runs. On the
other five required architectures that wheel is `UNMEASURED`.

## Do scores work inside torch.func transforms?

`torch.func.grad` and its relatives wrap every tensor made inside them, and a wrapper has no
memory for a kernel to read. The published 0.9.7 wheel therefore
[raises an error](reference-bugs.md#torchzimtohrli-cannot-score-plain-cuda-tensors-inside-torchfunc-transforms)
when such a function scores plain CUDA tensors. A wheel with gradient kernels owes a fourth
record per architecture, `$SKU.transformed-gradient.json`.

```sh
python -IB "$OBSERVERS/observe_transformed_gradient.py" "$WHEEL" < decay.f32 > "$SKU.transformed-gradient.json"
```

The [observer](https://github.com/turian/torchzimtohrli/blob/d525daa569314bd18164d5aba6ca68ac88eca607/tools/verification/observe_transformed_gradient.py)
comes from the same commit and reads the same pair as the repeated gradient. It scores the first 4,096
samples of each signal, the shortest clip whose ordinary score uses the kernels.

The [reader](../scripts/gpu_sweep/transform.rs) requires four things:

- **The value.** The derivative of $y$ times the score is the score. Six transforms must return
  the bits of the ordinary call, which must itself have run the kernels.
- **The outer gradient.** An inner transform hides that the score depends on a variable outside
  it. A repair that unwraps the tensors for the kernels would return the right score with a zero
  gradient. We allow a relative error of 1e-5 from the gradient of `backend="torch"`, taken
  without an inner transform.
- **A clear refusal.** An explicit `backend="cuda_fused"` request inside `grad` must name
  `torch.func` in its error, or return the right score.
- **The value inside `functionalize`.** This transform wraps the arguments of the function and
  every tensor made from numbers, such as our filter taps, but not the plain waveforms that the
  function uses directly. The published 0.9.7 wheel
  [hands a kernel a null pointer](reference-bugs.md#torchzimtohrli-hands-a-cuda-kernel-a-null-pointer-inside-functionalize)
  there, which ends all CUDA work in the process, so the observer runs this case last. It must
  return the bits of the ordinary call.

**We ran it on two GPUs (`MEASURED`),** a T4 and an A100, with PyTorch 2.14.1+cu130. The published
0.9.7 wheel raised in every transformed case on both, and lost its CUDA context inside
`functionalize`. A wheel built from the commit above gave the ordinary score in all seven
transforms, with no error in either outer gradient. Our tests replay these
[four records](../verification/transformed-gradient) and reject planted mistakes, including a lost
outer gradient. We do not exempt the published 0.9.7 wheel, so its sweep now fails. On the other
five required architectures that wheel is `UNMEASURED`. The published 0.9.9 wheel
[passed this part on all seven](https://github.com/turian/torchzimtohrli/issues/12#issuecomment-8144551013) (`MEASURED`).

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
  no reuse claim. A PyPI reinstall and periodic monitoring remain separate.

We exercise the reader and its negative controls with
`cargo test --locked --bin release gpu_sweep`.
