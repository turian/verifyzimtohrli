# Did we retrieve the reviewed candidate?

Before [independent qualification](https://github.com/turian/verifyzimtohrli/issues/9)
we compare the retrieved bytes against five values from the separately reviewed
[candidate freeze](https://github.com/turian/torchzimtohrli/issues/25).
We need the SHA-256 of the original manifest, the full source commit, and
SHA-256 digests for `uv.lock`, the sdist and the wheel. We use lowercase
hexadecimal. A checksum supplied with a replacement archive cannot authorize
a change to any of these values.

We stage `manifest.json` alongside the matching `0.9.0`, `0.9.1`, `0.9.2`, `0.9.3`, `0.9.4`, `0.9.5`, `0.9.6`, `0.9.7`, `0.9.9` or `0.9.10` archives
(`torchzimtohrli-<version>.tar.gz` and
`torchzimtohrli-<version>-py3-none-any.whl`) as regular files in a private,
immutable directory outside both checkouts. We take `SOURCE_COMMIT` from
the freeze and export it from a trusted producer repository (`PRODUCER_REPO`)
on the offline worker. We keep this snapshot separate from the handoff.

```bash
set -euo pipefail
snapshot=$(mktemp -d)
git -C "$PRODUCER_REPO" archive "$SOURCE_COMMIT" src/torchzimtohrli | tar -x -C "$snapshot"
chmod -R a-w "$snapshot"
MODULE_DIR="$snapshot/src/torchzimtohrli"
```

We run the [Rust reader](../src/bin/candidate.rs) from the pinned verifier
revision with the locked crates.

```sh
cargo run --locked --offline --bin candidate -- --source-modules "$MODULE_DIR" \
  "$STAGE" "$MANIFEST_SHA256" "$SOURCE_COMMIT" "$UV_LOCK_SHA256" \
  "$SDIST_SHA256" "$WHEEL_SHA256"
```

The JSON result records `identity` as `MATCH` (exit 0) or `BLOCKED` with the
first inconsistency (exit 2). In both cases `qualification` is `UNMEASURED`.
On failure we identify the fixed input or check and, for an inventory
difference, the first zero-based index. We omit private paths, supplied pins,
unexpected filenames and raw parser messages from both failure streams.

We hash the original manifest bytes before parsing them. We require the
producer’s `torchzimtohrli-distributions-v1` encoding with sorted keys,
two-space indentation and a final newline. We enforce exact per-release v1
metadata and inventory profiles.

- The published 0.9.0 profile requires
  `>=3.12,<3.16` and `torch>=2.14.1`, omits `provides_extra`, requires
  `torchmetrics>=1.9` unconditionally and omits `py.typed`. For 0.9.0 alone we
  also accept the optional `metrics` extra with `py.typed`, the profile of the
  unpublished development build.
- The 0.9.1 and 0.9.2 profile requires `>=3.12,<3.16`, `torch>=2.14.1`, `provides_extra:
  ["metrics"]`, `torchmetrics>=1.9` gated solely under `extra == "metrics"` or
  `extra == 'metrics'`, and ships `src/torchzimtohrli/py.typed` in the sdist
  and `torchzimtohrli/py.typed` in the wheel.
- The 0.9.3 and 0.9.4 profiles widen
  the public floors to `>=3.11,<3.16` and `torch>=2.4.0` while keeping the same
  optional `metrics` extra and `py.typed` inventory.

From [0.9.5](https://github.com/turian/verifyzimtohrli/issues/481) on, we require
[split Torch requirements](https://github.com/turian/torchzimtohrli/pull/389)
in both archive declarations. We require `torch>=2.4.0` below Python 3.15 and `torch>=2.15`
from Python 3.15 onward, using `python_full_version` for both markers.
The optional metrics requirement stays at `torchmetrics>=1.9`.
In this profile we expect Torch 2.15.0+cpu on Python 3.15.2 and
2.14.1+cpu on the other three interpreters. We keep the earlier build
matrix for the published archives. The manifest and archive pins identify
the build even when the versions coincide. A match leaves qualification
unmeasured.

We require `gpu-capabilities.json` in both inventories from 0.9.5 on and compare
its source bytes with an independent declaration. A loader with the repeated-frame
kernel requires the [nine-kernel declaration](../scripts/gpu_sweep/manifest.json), one
with the window-sum kernel but no repeated-frame kernel the
[eight-kernel declaration](../scripts/gpu_sweep/manifest-eight-kernels.json), one
with the grid kernel but neither of those two the
[seven-kernel declaration](../scripts/gpu_sweep/manifest-seven-kernels.json), one
with only the gradient kernels the
[six-kernel declaration](../scripts/gpu_sweep/manifest-six-kernels.json), and one
without either the [four-kernel declaration](../scripts/gpu_sweep/manifest-four-kernels.json).
After authenticating each archive, the candidate and release readers
[inspect the embedded bytes](../scripts/archive_requirements.rs). We check
`PKG-INFO` in the sdist and `METADATA` in the wheel for the pinned version,
Python range, extra and three requirements in the producer's header format.
We compare each embedded GPU declaration byte for byte. Neither archive can
supply evidence for the other. The [GPU wheel scan](gpu-sweep.md) separately
checks the custom kernels. We retain the 0.9.4 rehearsals with split Torch
requirements, including the one without the GPU declaration. Neither
rehearsal qualifies a later release.

We require `uv-build==0.13.8` for 0.9.0 through 0.9.3,
`uv-build==0.13.10` for 0.9.4 and 0.9.5, and `uv-build==0.13.13` for 0.9.6, 0.9.7, 0.9.9 and 0.9.10. We check the Linux CPU
build matrix, the exact file inventories including `_cuda_fused.py` and
positive API, metric and WAV test counts for both formats. We require
identical release metadata, module hashes and license hashes across formats.
We then hash both archives at their fixed names.

From 0.9.10 on, both archives hold
[the C loops that score on a CPU](https://github.com/turian/torchzimtohrli/issues/621): their loader
`_cpu_loops.py`, their source `_cpu_loops.c` and one compiled file each for Linux on x86-64 and ARM,
macOS on ARM and Windows on x86-64. We require all of them in the new candidate and none in an
older release from 0.9.5 on. The archives of 0.9.0 to 0.9.4 we only hash. We require each compiled file
to sit beside the modules, to name its system and processor in its first bytes, and to reach the end that
its headers give, which a file cut short does not. We hash the files
inside each archive and require the digests in the manifest's `library_sha256`, and we compare the
archived C source with the reviewed one. The release reader relies on this check for the digests. A digest
shows that we received the file that the producer's CI built. It does not show what the file computes.
We test that separately with [`cpu-loops`](../src/bin/cpu-loops.rs). On an installed wheel it requires
the same frame energies and scores, in every bit, from the C loops and from the PyTorch loops. It then
rejects a wheel that skips the C loops, one with the wrong rounding and one with a feedback factor off by 2⁻²⁰.
It covers the system it runs on. [pinned-claims.yml](../.github/workflows/pinned-claims.yml) runs it on the published 0.9.10
wheel, on Linux with x86-64. Before a release we run it on Linux with x86-64 and AVX2, and we do not cover the
other three systems independently. For them we have the producer's own comparison, which its CI runs on the
same compiled files. This program cannot run on Windows, because it looks for `bin/python`.

We compare both declarations with the eleven fixed source files (twelve from 0.9.10 on), plus an empty
regular `py.typed` marker when the manifest declares the optional `metrics`
profile. We reject missing or linked directories, unexpected entries, missing,
linked or empty modules, and any absent, linked or non-empty `py.typed`
marker. We require `source_modules_checked: 12` for a new release. The
historical six-argument mode omits this field and can accept two matching
declarations of the same wrong digest.

The [controls](../tests/candidate.rs) use opaque bytes for historical versions.
For 0.9.5, 0.9.6, 0.9.7, 0.9.9 and 0.9.10 we change one archive at a time, recalculate the archive and
manifest digests and require rejection of altered headers and missing or
changed GPU declarations. We then restore the original bytes.

For the release comparison we trust the freeze record and the stability of
both the stage and the independent snapshot. We inspect archive members in memory without extracting them to disk,
checking out the source or rerunning producer tests.
We still need [permission and content review](permissions.md), a clean
installation of these same wheel bytes and [independent numerical evidence](comparison.md).
We keep the files and results private.

## Check a development build

We run the [candidate workflow](../.github/workflows/candidate.yml) on
changes to the reader, its tests, Cargo inputs, Rust toolchain or workflow.
We can also dispatch it manually. The workflow pins the producer commit
and lock digest in `PRODUCER` and `LOCK`. At that revision we follow
[`docs/packaging.md`](https://github.com/turian/torchzimtohrli/blob/330367e8c072aeb00b1a2e993ad3c383202dcaff/docs/packaging.md) and run
[`tools/check_dist.py`](https://github.com/turian/torchzimtohrli/blob/330367e8c072aeb00b1a2e993ad3c383202dcaff/tools/check_dist.py). The clean wheel check includes the 96-sample CPU derivative probe.
We record the Rust toolchain, build the sdist and its wheel and check that
both digests survive the producer’s installation tests. The Linux x86-64
CPU workflow uses Python 3.13.18, `torch==2.14.1+cpu`, `torchmetrics==1.9.0`
and `uv-build==0.13.8`. We check the Python patch release in the manifest.
Both archives must declare their release's exact public minimums (`torch>=2.14.1`
and `>=3.12,<3.16` for 0.9.0 through 0.9.2; `torch>=2.4.0` and `>=3.11,<3.16`
for 0.9.3 on) and `torchmetrics>=1.9` (unconditionally for the pinned 0.9.0
producer, or gated under `extra == "metrics"` or `extra == 'metrics'` alongside
`provides_extra: ["metrics"]` from 0.9.1 on). We reject the previous
ceilings, cross-release floor mismatches, unknown extras, malformed markers and
mismatched `py.typed` inventories even if both records agree.

We remove the CUDA digest from both records, then separately replace it
with the same wrong digest in both. We recompute the manifest pin each
time. We expect `torchzimtohrli-0.9.0.tar.gz: invalid module digests` for
the omission and `_cuda_fused.py: SHA-256 mismatch` for the substitution.

We also substitute the sdist for the wheel and require a wheel hash
failure. Finally we add a ZIP comment to the wheel and update its digest
in the manifest. The original manifest pin must block this change. With
a replacement manifest pin, the original wheel pin must still block it.
After each change we restore the original files and require a byte-for-byte
match with the first successful report.

[Native references](../.github/workflows/reference.yml) uses the same
producer and lock pins. With either Torch input enabled we run the
[same archive challenges](../scripts/stage_candidate.rs), then
[install the restored wheel](../scripts/replay_candidate.rs) outside
both checkouts. We compare the installed files to the reviewed source
and check the wheel digest, local installation URL and module origins
inside each scoring process. We bind the two scalar reports, batch report
and order receipt to the archive identity by SHA-256 on the private worker.
We recount the [controls](controls.md) in Rust. With `full_odaq` we score
the [listening trials](odaq.md) using that same installation.
[CUDA behavior](https://github.com/turian/torchzimtohrli/issues/22)
requires a separate device run.

These temporary hashes test compatibility between the producer and reader.
They confer no authority to freeze release bytes.
