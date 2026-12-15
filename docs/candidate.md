# Did we retrieve the reviewed candidate?

Before [independent qualification](https://github.com/turian/verifyzimtohrli/issues/9)
we compare the retrieved bytes against five values from the separately reviewed
[candidate freeze](https://github.com/turian/torchzimtohrli/issues/25).
We need the SHA-256 of the original manifest, the full source commit, and
SHA-256 digests for `uv.lock`, the sdist and the wheel. We use lowercase
hexadecimal. A checksum supplied with a replacement archive cannot authorize
a change to any of these values.

We stage `manifest.json`, `torchzimtohrli-0.9.0.tar.gz` and
`torchzimtohrli-0.9.0-py3-none-any.whl` as regular files in a private,
immutable directory outside both checkouts. We run the [Rust reader](../src/bin/candidate.rs)
from the pinned verifier revision on an offline worker with the locked crates.

```sh
cargo run --locked --offline --bin candidate -- "$STAGE" \
  "$MANIFEST_SHA256" "$SOURCE_COMMIT" "$UV_LOCK_SHA256" "$SDIST_SHA256" "$WHEEL_SHA256"
```

We hash the original manifest bytes before parsing them. We require the
[producer’s v1 encoding](https://github.com/turian/torchzimtohrli/blob/770a19d0d45307d0fde6694e6e17ca5b12c48219/tools/check_dist.py)
with sorted keys, two-space indentation and a final newline. We check the
[Linux CPU build matrix](https://github.com/turian/torchzimtohrli/blob/770a19d0d45307d0fde6694e6e17ca5b12c48219/docs/packaging.md),
the exact file inventories including `_cuda_fused.py` and positive API, metric and WAV test counts
for both formats. We require identical release metadata, module hashes and
license hashes across formats. We then hash both archives at their fixed names.

The JSON result records `identity` as `MATCH` (exit 0) or `BLOCKED` with the
first inconsistency (exit 2). In both cases `qualification` is `UNMEASURED`.
On failure we identify the fixed input or check and, for an inventory
difference, the first zero-based index. We omit the staging path, supplied
pins, unexpected filenames and raw parser messages from both output streams.
The [controls](../tests/candidate.rs) use opaque byte strings, swap and restore
them, change the manifest and test inconsistent disclosures even under a new
manifest digest.

For the release comparison we trust the freeze record and the stability of
the staging directory. The reader inspects the producer’s declarations without
extracting the archives, checking out the source or rerunning its tests.
We still need [permission and content review](permissions.md), a clean
installation of these same wheel bytes and [independent numerical evidence](comparison.md).
We keep the files and results private.

## Check a development build

We run the [candidate workflow](../.github/workflows/candidate.yml) when the
reader, its tests, Cargo inputs, Rust toolchain or workflow changes. We can also dispatch it manually. We exercise the reader
against a real
[Torch development revision](https://github.com/turian/torchzimtohrli/tree/770a19d0d45307d0fde6694e6e17ca5b12c48219).
We pin its [dependency lock](https://github.com/turian/torchzimtohrli/blob/770a19d0d45307d0fde6694e6e17ca5b12c48219/uv.lock)
to SHA-256 `345b9f0befc642ba7237b7ecf8c64837363c9efce3d571b10ec223def58f46fa`.
We record the Rust toolchain, build the sdist and its wheel, and check that
both digests survive the producer’s installation tests. We require the manifest
to identify the selected Python patch release. We compare the reader’s entire
`MATCH` report with the five original values.

We delete the CUDA module digest from both archive records and recompute
the manifest digest. Agreement between two incomplete lists must still
fail the independent module inventory. We restore the original and require
the same successful report. The CPU job checks the kernel source bytes.
Numerical [CUDA verification](https://github.com/turian/torchzimtohrli/issues/22)
requires a separate device run.

We exercise two archive substitutions on private copies. First, the sdist under the
wheel name must fail the wheel hash check. Second, we add a ZIP comment to
the wheel and update its digest in the manifest. The package files stay the
same. The original manifest digest must block the change. Even if we supply
the replacement manifest digest, the original wheel pin must still block it.
We require the specific reason for each rejection and restore the original
files after each substitution. The restored report must match byte for byte.

These temporary hashes test compatibility between the producer and reader.
They confer no authority to freeze release bytes.
