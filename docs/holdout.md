# Real-audio staging and separation

We have an offline inventory check for [V12](https://github.com/turian/verifyzimtohrli/issues/6).
**The real corpus remains unmeasured.** We have no frozen recording list,
reviewed grants, staged real samples or paired native results here.
The tiny generated files in [the controls](../tests/holdout.rs) test the
checker and contribute zero real pairs.

## Freeze before candidate inspection

We plan 32 distinct recordings with six conditions each. We choose speech
and music spanning quiet and dense passages, sustained and transient sounds,
mono and genuinely asymmetric stereo. Possible sources include
[LibriSpeech SLR12](https://www.openslr.org/12/) for speech and
[FMA](https://github.com/mdeff/fma/blob/607364e7d8263f890d23c838802f29637600611f/README.md#L258-L263)
for music. LibriSpeech lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
and 16 kHz source audio. We would disclose any resampling. FMA separates
artist-selected track licenses from its metadata license. We would select
only tracks with documented permission for the intended use and derivatives.
Neither source is an approved inventory.

We assign one stable source ID per original recording. We group associated
speakers, artists and excerpts before splitting and review possible development
and upstream tuning overlap. We keep at least one group sealed from tuning and
use disjoint access for confirmation. After failed confirmation we retain the
failure, record exposed groups and require a documented decision before reuse.
We do not replace missing entries with synthetic audio or lower the minima.

## Two independently pinned JSON files

We pin exact file bytes and store the SHA-256 values in the independent freeze.
The [permissions review](permissions.md) covers staging, transformations and
retention. We keep both files and audio in approved private storage. All hashes
are lowercase SHA-256 hex. We use the following fields for version 1.

| Grants array, one object per reviewed original | Meaning |
| --- | --- |
| `original_sha256`, `reference_sha256` | Digests of the acquired object and approved staged reference respectively |
| `source`, `group` | Canonical recording ID and related-source group ID |
| `terms`, `credit` | Reviewed license or permission record with scope and the required attribution |
| `scope`, `tuning_overlap` | Only `private-verification` is accepted. Overlap is `clear`, `known` or `unknown`. Every grant in a held group must be clear. |

The plan object has `version` equal to `real-v1`, `sample_rate` equal to
`48000` and a `recordings` array. Each recording contains the following fields.

| Recording fields | Meaning |
| --- | --- |
| `original_sha256`, `reference_sha256` | Join to the grant, verify both pins and identify the staged reference |
| `acquisition`, `preprocessing` | Source release, immutable locator, decoder and version, exact excerpt, resampler, scaling and channel policy |
| `channels`, `samples_per_channel` | One or two channels, positive sample count per channel. Duration in seconds is that count divided by 48,000. |
| `split` | `development` or `holdout` |
| `material`, `density`, `envelope` | `speech` or `music`, `quiet` or `dense`, `sustained` or `transient` |
| `pairs` | Nonempty array of objects with global `id`, `estimate_sha256`, `condition` and exact `recipe` including tool versions, parameters and seeds |

Conditions are `identity`, `gain`, `timing` (delay or drift), `coding`,
`dropout` and `reconstruction` (including separation artifacts). We require
all six across the inventory. We require exact byte identity only for the
identity condition. We count unique ordered pairs, active recording IDs and
held groups separately. We reject repeated reference bytes under a second
ID, duplicate pairs, repeated IDs and any waveform shared across splits.

## Verify the staged directory

After verifying the original object at acquisition, we write headerless
little-endian binary32 arrays in channel-major `[channel, sample]` order,
named `<sha256>.f32le`. Both sides have the declared shape and finite samples
in [−1, 1]. We reject completely silent files in this real-audio inventory.
The synthetic corpus separately probes silence. We run the built verifier
on an immutable directory on a worker with access.

```sh
holdout stage "$STAGED_DIR" plan.json "$PLAN_SHA256" grants.json "$GRANTS_SHA256"
```

The checker reads only declared sample files. It verifies their lengths,
sample domain and digests and requires at least 32 sources and 192 pairs.
It cannot infer rights, source identity, prior exposure or actual impairment
semantics from sample bytes. We review these separately against acquisition
records. We do not ask the candidate for any pin.

We still need both native profiles' observations on the same inputs, linked
by pair ID, channel, sample hashes and profile. We require the
[comparison runner](https://github.com/turian/verifyzimtohrli/issues/19)
to reject missing mandatory results and retain unsupported cases with their
reasons. Staging alone establishes no compatibility claim.
