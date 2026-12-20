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
the custom tier and the four expected CUDA definitions in their owning modules.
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

For each requested SKU use `<sku>.json` with the unmodified
[loader probe](https://github.com/turian/torchzimtohrli/blob/5a8a4be76c7bc45a12b2fd98e329900812f220d1/tools/verification/gpu_loader.py)
output. The filename specifies the request independently of the observed
device. The [loader reader](../scripts/gpu_loader.rs) verifies the script
digest, observed calls, module identities, inputs and replica arithmetic.
We require the reviewed observer commit in the index. We also require
native CUBIN loads and reject repeated binary hashes across architectures.
The probe records a driver API version. It cannot establish the installed
driver package or reference parity.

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
