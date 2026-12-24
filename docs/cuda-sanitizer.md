# CUDA sanitizer diagnostics for torchzimtohrli 0.9.4

We check whether NVIDIA Compute Sanitizer reports a fault during the installed
wheel's fused frontend and alignment walk. We use the same four tools to
diagnose intentionally faulty kernels first. The [captured rows](../verification/cuda-sanitizer-0.9.4.log)
are the environment, controls, workloads and final summary from the
[L4 run](https://modal.com/apps/turian/main/ap-OZ2os4uURs3W94RgU8meTW).
We can replay them without a GPU.

```console
cargo run --locked --bin cuda_sanitizer -- replay
```

The Rust runner checks the capture digest, both input digests, environment,
tool exit statuses, control signatures with source locations, both NVRTC flag
lists, workload dimensions and zero-error summaries. It prints one
`verifyzimtohrli/cuda-sanitizer-v1` diagnostic JSON object. We report a
successful workload's error count only after matching its complete zero-error
summary. For racecheck this includes zero warnings and hazards. Incomplete
evidence or a failed check yields `FAIL`, a reason and nonzero exit status.
We keep these diagnostics separate from the numerical release verdict.

The [GPU sweep](gpu-sweep.md#which-other-cells-does-a-release-owe) reads the same
rows for a proposed wheel on an L40S, with its own wheel and worker digests.

## What we measured

We ran [the worker](https://github.com/turian/torchzimtohrli/blob/60834dfb597fc0fc6bf0bee01c9eb15aec233212/tools/cuda_audit.py)
directly on NVIDIA L4 (8.9), driver 620.70.10, driver API 13.5, NVRTC 13.0 and
Compute Sanitizer 2025.3.1.0. We installed the published
[wheel](https://pypi.org/project/torchzimtohrli/0.9.4/) without dependencies
in the worker's pinned PyTorch image. We used the worker's full audit
including the Google reference. Rust replays only the sanitizer evidence.

| Tool | Required fault caught with exit code 42 | Workload |
| --- | --- | --- |
| memcheck | Invalid global read | 0 errors |
| initcheck | Uninitialized global read | 0 errors |
| racecheck | Shared-memory read after write without a barrier | 0 hazards |
| synccheck | Invalid warp synchronization | 0 errors |

We tested odd and multi-block lengths, including 563–565 and 4096–4097,
single and multiple lanes, and a non-default stream. We exercised the
28-lane schedule as two chunks of 14 on a six-frame grid. The full
816,000-sample test ran separately without instrumentation.
The isolated fault probes triggered a GPU health warning during the run.
The two additional scope probes went undetected. We cannot infer coverage
of uninitialized shared-memory reads or divergent block barriers from these
measurements. We make no claim about untested inputs or other architectures.

## Repeat on a provisioned GPU

We use one visible device with `nvidia-smi` and `compute-sanitizer` on PATH.
We stage the worker's `tools/` and `tests/` directories from the linked
revision, use its pinned environment and install the exact wheel in a fresh
Python environment. We set `PYTHON`, `WORKER` and `WHEEL` to the absolute
paths of that interpreter, `tools/cuda_audit.py` and the installed archive.
We bound GPU allocation and runtime externally. This command skips the
unrelated Google C++ comparison.

```console
cargo run --locked --bin cuda_sanitizer -- run "$PYTHON" "$WORKER" "$WHEEL"
```

| Input | SHA-256 |
| --- | --- |
| torchzimtohrli-0.9.4-py3-none-any.whl | `3b2d98b407a057cbdade2dfde1fb3719484bd83d6afc34a3d22853cfa9d70cd1` |
| tools/cuda_audit.py | `2d3a730053abbe67bf869bd262dcd8e0acd663fa1e50efe54abd8b57dd325cde` |
| Captured rows | `40f8a78328780353a161e940a475e03c028fa5ac296c5e5e5ef35a8143faaf8a` |
