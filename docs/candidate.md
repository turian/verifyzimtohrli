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
immutable directory outside both checkouts. We run the
[Rust reader](../src/bin/candidate.rs) from the pinned verifier revision
on an offline worker with the locked crates.

```sh
cargo run --locked --offline --bin candidate -- "$STAGE" \
  "$MANIFEST_SHA256" "$SOURCE_COMMIT" "$UV_LOCK_SHA256" "$SDIST_SHA256" "$WHEEL_SHA256"
```

We hash the original manifest bytes before parsing them. We require the
producer’s v1 encoding with sorted keys, two-space indentation and a final
newline. We check the Linux CPU build matrix, the exact file inventories
including `_cuda_fused.py` and positive API, metric and WAV test counts for
both formats. We require identical release metadata, module hashes and
license hashes across formats. We then hash both archives at their fixed
names. This six-argument check can establish agreement between the two
module lists even when both declare the same wrong digest.

The JSON result records `identity` as `MATCH` (exit 0) or `BLOCKED` with the
first inconsistency (exit 2). In both cases `qualification` is `UNMEASURED`.
On failure we identify the fixed input or check and, for an inventory
difference, the first zero-based index. We omit private paths, supplied pins,
unexpected filenames and raw parser messages from both failure streams.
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

We run the [candidate workflow](../.github/workflows/candidate.yml) on
changes to the reader, its tests, Cargo inputs, Rust toolchain or workflow.
We can also dispatch it manually. The workflow pins the producer commit
and lock digest in `PRODUCER` and `LOCK`. We use
[the pinned Torch source](https://github.com/turian/torchzimtohrli/tree/ab993d7fcab82636fcd91c2506a2b3d87a6e8cda)
with lock SHA-256 `44aa79f28ceae093f5d10318bb05586e2ddc165008da9fa206a26cb4bba02076`. We use that
revision’s `tools/check_dist.py` and Linux CPU matrix. We record the Rust
toolchain, build the sdist and its wheel and check that both digests survive
the producer’s installation tests. We require the manifest to identify the
selected Python patch release.
We require the public minima `torch>=2.14.1` and `torchmetrics>=1.9` in both
archives. We reject the previous ceilings even if both records agree.
The replay still uses its locked versions.

We also supply a separate snapshot of `src/torchzimtohrli` from the
reviewed commit. We rely on the workflow to bind this directory to the
commit and keep its contents stable.

```sh
cargo run --locked --offline --bin candidate -- --source-modules "$MODULE_DIR" \
  "$STAGE" "$MANIFEST_SHA256" "$SOURCE_COMMIT" "$UV_LOCK_SHA256" \
  "$SDIST_SHA256" "$WHEEL_SHA256"
```

After all six-argument checks pass, we compare both declarations with
SHA-256 digests computed from the eleven source files. We open only the
reader’s fixed module names. We reject a linked directory, missing, linked
or empty files and unexpected entries. A successful report adds
`source_modules_checked` with value 11. This check reads the reviewed
source directly. We still rely on the producer for archive extraction
and installed-file tests.

We remove the CUDA digest from both records, then separately replace it
with the same wrong digest in both. We recompute the manifest pin each
time. The first change must fail the inventory check and the second must
fail the source hash check for `_cuda_fused.py`.

We also substitute the sdist for the wheel and require a wheel hash
failure. Finally we add a ZIP comment to the wheel and update its digest
in the manifest. The original manifest pin must block this change. With
a replacement manifest pin, the original wheel pin must still block it.
After each change we restore the original files and require a byte-for-byte
match with the first successful report.

[Native references](../.github/workflows/reference.yml) uses the same
producer and lock pins. With either Torch input enabled we run the
[same archive challenges](../scripts/stage_candidate.sh), then
[install the restored wheel](../scripts/replay_candidate.sh) outside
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
