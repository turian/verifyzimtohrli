# Which bytes can travel with a result?

We publish the source repositories. We keep release builds, private measurements and restricted recordings separate. A successful
inventory check permits no upload. For [distribution permissions](https://github.com/turian/verifyzimtohrli/issues/14)
we distinguish the public source suite, the Torch wheel and sdist, and a
possible public receipt or Pages site. No recording, permission record or
published figure is approved for packaging here.

## Scope of the evidence

| Material and basis | Source suite and private staging | Wheel and sdist | Downloadable results and Pages |
| --- | --- | --- | --- |
| Our source, original tests and synthetic recipes under [Apache-2.0](../LICENSE) | Include with license and notices. Keep generated inputs reproducible. | Include only the product's own reviewed code, examples and metadata. | Consider original text, small synthetic examples and regeneration instructions after review. |
| Translated equations and commentary on [Alakuijala et al., v1](https://arxiv.org/abs/2509.26133v1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | We credit the authors, link the original and license, and identify the changes in [our notices](../THIRD_PARTY_NOTICES.md). | Use independent code and retain credit for any adaptation. | Keep credit, source, license and changes with each adaptation. We do not transfer the preprint's terms to a later edition. |
| Published figures, tables and PDF | Cite the source. Exclude original graphics pending an asset-level check for separate credits. | Exclude. | Draw new figures from cleared data. Exclude unreviewed assets. |
| Source-derived parameters and algorithm translations from [Google Zimtohrli at `bca3c9c`](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/LICENSE) | Include with original attribution, license and prominent change notices. | Same conditions for translated product files. Exclude native libraries. | Link the pinned source. Carry the same notices for adapted code. |
| Native instrumentation | Keep patches and independent harnesses in the suite. Identify changes and preserve notices on modified source. | Exclude. | Describe observations only after checking input rights and any copied source. |
| Google source archives, Highway, challenge wheel and runtime dependencies | Fetch by hash into an isolated worker. Exclude native binaries and toolchains from the bundle. | Exclude. Resolve product dependencies separately. | Identify pins and recipes. Exclude archives and binaries. |
| External audio, excerpts and impaired derivatives | We stage only individually approved sources privately under the [ODAQ terms](odaq.md#inputs-and-permissions) or the separate [follow-up protocol](holdout.md). For the [FSD50K subset](fsd50k.md#which-clips-do-we-use) a rented worker fetches the listed CC0 and CC BY clips, derives the estimates and is terminated. We commit no audio. | Exclude. | Exclude audio and reconstructions. Prefer synthetic substitutes. |
| Annotations and other metadata | Record a distinct grant or omit. A recording grant cannot clear a transcript, rating or reference label. The [FSD50K manifest](../fixtures/fsd50k/subset.json) is a modified subset of metadata from a dataset released as a whole under CC BY 4.0. We include it with [credit, license and changes](fsd50k.md#whom-do-we-credit). | Exclude. | Exclude until separately cleared. |
| Traces, diagnostics, scores and receipts | Keep access at least as restrictive as the underlying inputs. Review invertible or identifying fields. We include the [FSD50K score and digest rows](fsd50k.md#where-is-the-evidence), whose inputs are CC0 or CC BY clips and our stated changes to them. They hold no samples. | Exclude. | Consider synthetic replays and aggregated statistics after review. Exclude raw real-audio traces and private identifiers. |

The [Apache redistribution terms, §4](https://www.apache.org/licenses/LICENSE-2.0)
call for the license, applicable source notices, prominent notices on modified
files and applicable attribution from any upstream NOTICE. We found no
top-level NOTICE in the pinned Google source archive. We make no endorsement
claim.

## Pinned native inputs

We use [the fetch manifest](../adapters/reference/pins.json) and
[the source audit](../provenance/source.json) to separate a reproducible
download from redistribution. On a worker with access, retrieve each named
URL, compare its complete SHA-256 before extraction, and stop on a missing
or changed file. If access fails we can run synthetic checks and mark the
profile unavailable.

* The [binding build](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/setup.py)
  compiles [Highway at `7fff3c6`](https://github.com/google/highway/blob/7fff3c667fb62475cdfb2b6c441452c8223c1a67/LICENSE).
  We use its Apache-2.0 option and preserve The Highway Project Authors'
  notices. We have no blanket clearance for a complete native build.
* We compared the [0.2.1.post1](https://pypi.org/project/zimtohrli/0.2.1.post1/)
  Linux x86-64 CPython 3.13 wheel's
  `zimtohrli-0.2.1.post1.dist-info/licenses/LICENSE` with Google's LICENSE.
  Both files have SHA-256
  `7f2df5e6bbe0a9d9650e1c79d1d1ce243d7f39d484c88248bca83d1235712610`.
  We checked the wheel hash against the manifest. This leaves the compiled
  extension's precise source lineage and complete component notices open.
* We exclude the pinned [CPython 3.13.9 standalone distribution](https://docs.astral.sh/python-build-standalone/distributions/),
  [setuptools 84.2.1](https://pypi.org/project/setuptools/84.2.1/),
  [NumPy 2.5.5](https://pypi.org/project/numpy/2.5.5/) and
  [SciPy 1.18.1](https://pypi.org/project/scipy/1.18.1/).
  Before bundling any environment we would need the licenses and notices
  for the exact archives and their included libraries. We likewise exclude
  build images and compiled verification tools from the source inventory.
* The private [audio-factors recipe](https://github.com/turian-2027/audio-factors/blob/6de41a16d526a97936abeb8dee538215abd675c3/metric_environments/zimtohrli/build_runtime.py)
  identifies the inputs. We have no grant here to redistribute that project
  or its staged recordings.

## Test the boundary

The [example inventory](../rights/notices.json) covers just two notice files.
From the checkout root on a staged worker, we can verify a directory containing
only copies of those two files.

```sh
holdout bundle suite "$NOTICE_DIR" rights/notices.json \
  231a7849a98c53031d651f617f25edf1fc4cf8996c90d9b6cbe0021fcdfa7ed6
```

We inspect a trusted, immutable extraction on Linux. Each independently
reviewed list pins the destination (`suite`, `wheel` or `sdist`), relative paths,
kinds and exact file hashes. We accept `license`, `notice`, `code`, `docs` and
`metadata`, plus `synthetic` for the suite. We require a license and notices.
We reject extra, missing, changed or nonregular entries. The check cannot
evaluate a misleading classification or a self-supplied list.

[The controls](../tests/holdout.rs) add a restricted file, remove it, and
alter the license. A complete suite, wheel and sdist each still need their
own reviewed inventory. The maintainers review the actual file list, credits,
changes, rights and receipt redactions against the proposed destination.
The repository owner must separately authorize any public visibility or
external distribution. We keep unresolved entries excluded.

From the repository root we run `target/debug/source-visibility check` after
`cargo build --locked --bins`. The [visibility tool](../.github/source-visibility.rs)
uses the GitHub CLI to read the setting without changing it.

## Check an archive before installation

A duplicate member can overwrite an earlier copy during extraction. After
[checking candidate identity](candidate.md), we run the [archive reader](../scripts/check_permissions.rs)
once per pinned wheel and sdist on a private Linux worker. We use a separate
reviewed list for each destination in the format above. We accept the
`0.9.0`, `0.9.1`, `0.9.2`, `0.9.3`, `0.9.4`, `0.9.5`, `0.9.6`, `0.9.7`, `0.9.9` and `0.9.10` archive names, giving wheel paths from the ZIP root and
sdist paths relative to `torchzimtohrli-0.9.0/`, `torchzimtohrli-0.9.1/`,
`torchzimtohrli-0.9.2/`, `torchzimtohrli-0.9.3/`, `torchzimtohrli-0.9.4/`, `torchzimtohrli-0.9.5/`, `torchzimtohrli-0.9.6/`, `torchzimtohrli-0.9.7/`, `torchzimtohrli-0.9.9/` or `torchzimtohrli-0.9.10/`.
We use the archive digest from the freeze and the inventory digest from
the rights review. A wheel must also agree with its own file name: every
`.dist-info` directory it holds must name that version, and its `METADATA`,
when the inventory lists one, must give it in exactly one `Version` header.

```sh
cargo build --locked --offline --bin holdout --bin check_permissions
target/debug/check_permissions target/debug/holdout \
  "$ARCHIVE" "$ARCHIVE_SHA256" "$INVENTORY" "$INVENTORY_SHA256"
cargo test --locked --offline --test permissions
```

In the Rust archive reader we check the distribution name and both pins before reading
members. We reject duplicate or unsafe paths, links and unlisted files.
We accept empty directory entries only for parents of reviewed files.
For a wheel we read the stored central and local ZIP headers directly from the
archive bytes before staging any member. These raw-byte checks decide what we
accept. We also run `zip` 9.9.0 duplicate-name detection (`has_duplicate_names()`),
its local-to-central header validation (`validate_header_consistency()`) and a
comparison of the stored offset with the offset its reader uses. Mutation showed
that these three reject nothing that the raw checks do not already reject, so
they are defense in depth. We reject the following member defects with
`BLOCKED invalid ZIP member`, or `BLOCKED invalid ZIP directory` for a directory
name mismatch.

- Non-UTF-8 raw names, non-ASCII names without the UTF-8 flag (`0x0800`),
  raw-versus-decoded name mismatches and NUL bytes.
- Nonzero per-entry comments and nonzero disk numbers.
- A needed ZIP version other than 1.0, 2.0 or 4.5, or a different one in each header.
- Extra fields outside the allowlist (`0x0001`, `0x5455`, `0x7875`, rejecting
  `0x7075`, `0x6375` and unknown IDs), and duplicate extra fields per header.
- `0x5455` (Extended Timestamp) or `0x7875` (Info-ZIP New Unix) extra fields
  outside their defined formats.
- Non-spec ZIP64 (`0x0001`) extra fields, rejected whenever no 32-bit or 16-bit
  sentinel requires them, or when their length does not match the sentinel fields.
- Asymmetric local-versus-central ZIP64 sentinel sizes.
- Mismatches between the stored central relative offset and the reader's local
  header offset.
- Local-to-central mismatches in name, flags, compression method (allowing only
  Stored and Deflated), CRC-32, compressed size or uncompressed size.
- Non-directory entries carrying the DOS directory attribute (`0x10`).

We also require the following of the whole archive and report a violation as
`BLOCKED invalid ZIP archive`.

- Zero archive offset and an empty archive comment.
- No flags except the Deflate level (`0x0006`) and UTF-8 names (`0x0800`).
- Contiguous local entry spans covering `[0, central_directory_start)` without
  gaps or prefix bytes.
- Central directory headers terminating directly at the end-of-central-directory
  record (with exact disk numbers, entry counts, central-directory size and offset,
  and no `0xFFFF`/`0xFFFFFFFF` sentinels without ZIP64) or at a standard 44-byte
  ZIP64 end record that needs version 4.5, 20-byte locator (matching the ZIP64
  end-record offset and
  single-disk counts) and 22-byte EOCD32 (with exact or sentinel fields), with no
  trailing bytes.

For an sdist we require the following.

- A single gzip member with zero header flags. We reject `FTEXT`, `FHCRC`,
  `FEXTRA`, `FNAME`, `FCOMMENT` and reserved flag bits with
  `BLOCKED invalid gzip header`. The level byte must be 0, 2 or 4, and the system byte
  0 to 13, 19 or 255.
- Tar numbers that end the way common tools end them. A number may be left out with
  NULs but not with spaces.
- Zero unused tar header regions (`157..257` and `500..512`,
  `BLOCKED invalid tar member`) and zero 512-byte entry padding bytes.
- Zero trailing tar bytes after the last parsed entry and no trailing bytes or
  concatenated gzip members after the gzip stream (`BLOCKED trailing tar data`).

The archives that our build backend writes pass these checks. Some that other tools write do
not, for example from Info-ZIP with `-fz`, yazl with `forceZip64Format` or Perl's
`IO::Compress::Gzip` with `TextFlag`.

We copy only listed regular files into a fresh private directory.

The [Rust `bundle` check](../src/holdout.rs) then verifies the inventory
pin, destination, file kinds, completeness and uncompressed file hashes,
rejecting unlisted empty subdirectories and symlinked roots (including with
trailing `/` or `/.`). We discard the directory after the check. The reader
rejects an extra file. A missing or changed notice fails the inventory check.

In the [controls](../tests/permissions.rs) we first reject damaged bytes
against the original archive digest. We then pin those same bytes to
exercise the parser. For wheels we also test NUL bytes in filenames, non-UTF-8
raw names, raw-versus-decoded UTF-8/CP437 mismatches, disallowed extra fields
(`0x7075`, `0x6375` and an unknown ID), oversized or duplicate `0x5455` and
`0x7875` extra fields (alongside valid `0x5455`, `0x7875` and ZIP64 entry
positive controls), unrequested and non-spec ZIP64 extra fields (`zip64-offset`,
`zip64-shape`, unrequested central and local ZIP64 blocks, and asymmetric ZIP64
sentinel sizes), nonzero archive and entry comments, local-to-central mismatches
(file and directory names, flags, compression method, CRC-32, compressed size
and uncompressed size), the DOS directory attribute on a regular file, raw and
offset-shifted prefix bytes before the first local header, gaps between local
entries or before the central directory, unindexed bytes after the central
directory, EOCD32 sentinels without ZIP64, and valid and mutated ZIP64 end
records (locator offset, EOCD32 size and counts, ZIP64 record counts and
directory bounds, and trailing bytes). For sdists we test concatenated gzip
members, nonzero gzip header flags (`FEXTRA`, `FCOMMENT`, `FNAME`), nonzero tar
header and data-block padding, nonzero bytes after the tar end blocks and an
orphaned PAX header (which `tar` rejects as unreadable). We require the
predicted rejection and replay the original bytes after each control. These
small archives use suite notices as test data. Release inventories still require
review.
