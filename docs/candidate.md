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
[producer’s v1 encoding](https://github.com/turian/torchzimtohrli/blob/1a8fea14f19a85c6bef137db1ee5ea6ba0b10334/tools/check_dist.py)
with sorted keys, two-space indentation and a final newline. We check the
[Linux CPU build matrix](https://github.com/turian/torchzimtohrli/blob/1a8fea14f19a85c6bef137db1ee5ea6ba0b10334/docs/packaging.md),
the exact declared file lists and positive API, metric and WAV test counts
for both formats. We require identical release metadata, module hashes and
license hashes across formats. We then hash both archives at their fixed names.

The JSON result records `identity` as `MATCH` (exit 0) or `BLOCKED` with the
first inconsistency (exit 2). In both cases `qualification` is `UNMEASURED`.
The [controls](../tests/candidate.rs) use opaque byte strings, swap and restore
them, change the manifest and test inconsistent disclosures even under a new
manifest digest.

We trust the freeze record and the stability of the staging directory for
this comparison. We inspect the producer’s declarations without extracting
the archives, checking out the source or rerunning its tests. We still need
[permission and content review](permissions.md), a clean installation of
these same wheel bytes and [independent numerical evidence](comparison.md).
We keep the files and results private.
