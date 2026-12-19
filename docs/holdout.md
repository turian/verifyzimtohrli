# Independent confirmation after 0.9.0

For [0.9.0 qualification](release.md) we use the [full ODAQ v1 study with
BSU ratings](odaq.md). We preserve repeated trials in the ODAQ manifest.
We require no sealed group for that comparison.

For [follow-up research](https://github.com/turian/verifyzimtohrli/issues/6)
we ask whether the result extends to unseen sources. We use the offline
[`real-v2` checker](confirmation.md) for this separate inventory. All
minima and exclusions below apply only to that study. The tiny files in
[the controls](../tests/holdout.rs) contribute zero real pairs.

Even a silent waveform in an unselected grant may have the same bytes as
silence in an unrelated recording. When our audit links groups through
that shared payload, we conservatively exclude both from confirmation.

## Freeze before candidate inspection

We require at least 192 distinct licensed PCM pairs with a changed estimate
from at least 32 reference recordings overall. Frozen before candidate
inspection, the sealed confirmation (holdout) subset must independently
supply at least 2 connected groups, 8 active sources, 48 changed pairs and
2 distinct published impairment conditions counted on changed pairs only.
Within this subset we require both speech and music, mono and asymmetric
stereo references, both densities (`quiet`, `dense`) and both envelopes
(`sustained`, `transient`). We take
both waveforms and the condition labels from the provider. We never
generate an impaired signal or count a clean recording alone. We use the
[version 2 inventory](confirmation.md) to check the provider mapping, both
original files, both PCM files and the corresponding permission records.

We also compare each verified PCM pair against the hash-pinned
[synthetic inventory](synthetic.md). A match in either order fails
staging, including in development. Renaming a case, changing its
container or swapping the two roles cannot make it a real benchmark
pair. Matching just one waveform does not establish a pair match.
The check detects exact bytes only and cannot certify provenance.

We assign one stable source ID per original recording. We group associated
speakers, artists and excerpts before splitting and review possible development
and upstream tuning overlap. We keep at least two groups sealed from tuning
so that a single speaker or artist group cannot supply the whole confirmation.
We require both materials and both channel layouts here because coverage
confined to development tells us nothing about these cases on unseen sources.
These are marginal coverage checks. They establish neither a balanced design
nor statistical independence. We use disjoint access for confirmation.
After failed confirmation we retain the
failure, record exposed groups and require a documented decision before reuse.
We do not replace missing entries with synthetic audio or lower the minima.

## Which groups remain clear?

We link **all reviewed grants** that share a group ID, a source ID, an
original file hash or a staged PCM hash. We compare both sides of each
pair and follow links through grants outside the plan. Sharing an archive
or a mapping table alone creates no link. We count each connected group
once and reject a group spanning development and confirmation. A single
`known` or `unknown` overlap anywhere in the group excludes it from
confirmation. We still need review to identify related recordings with
different IDs and bytes.

We also check each reviewed asset’s `archive_sha256` against three
[documented archive hashes](../src/holdout.rs). We keep the
[ODAQ v1 audio archive](odaq.md#inputs-and-permissions),
[SASSEC archive](https://github.com/turian/verifyzimtohrli/issues/6#issuecomment-7725892925)
and [PACC-T pilot archive](https://github.com/turian/verifyzimtohrli/issues/6#issuecomment-7725182981)
in development even if a grant says `clear`. A match on either side
excludes its connected group from confirmation. We distinguish prior
evaluation from evidence of tuning. These pins cover only those archive
versions. Repackaged material and related speakers still need review.

We apply the 192-pair and 32-recording minima across the full inventory.
We count changed pairs once in reference-first order and report identities
separately. We report the clear development subset in
`clear_development_sources` and `clear_development_pairs`. Only
`held_groups`, `held_sources`, `held_pairs`, `held_conditions` and
`held_materials` describe the sealed subset, which must meet the
[frozen coverage requirements](#freeze-before-candidate-inspection). A development group
can be clear of known upstream overlap and still be used for tuning.

### Why is a development group outside the clear subset?

We report three counts for each reason in the private staging result.
`groups` counts connected groups, `sources` counts their selected active
references, and `pairs` counts their distinct changed pairs. We omit
identities. An unselected grant can supply a reason without adding any
references or pairs.

| Field | Evidence anywhere in the connected group |
| --- | --- |
| `documented_archive` | Either side belongs to a pinned development archive. |
| `known_tuning_overlap` | A reviewed grant declares `known` overlap. |
| `unknown_tuning_overlap` | A reviewed grant declares `unknown` overlap. |

We count a group once per reason. The reasons can overlap. For example,
in the [linked-grant control](../tests/holdout.rs), two references with
seven changes each appear under all three reasons. They contribute 14
changed pairs to the inventory. To count all changed development pairs
outside the clear subset, we subtract `held_pairs` and
`clear_development_pairs` from `pairs`.

## How far short are the published studies?

We report all seven numerical shortfalls separately: overall `sources` and
`changed_pairs`, plus confirmation-subset `held_groups`, `held_sources`,
`held_pairs`, `held_conditions` and `held_materials`.
The [count checks](../tests/holdout.rs) use published totals only.

* [ODAQ v1 with BSU](https://github.com/turian/verifyzimtohrli/issues/6#issuecomment-7728879522)
  has 210 trial rows and 194 distinct ordered PCM pairs. Even if all
  194 pairs were changed, its 22 references leave a shortfall of ten.
* [SASSEC](https://github.com/turian/verifyzimtohrli/issues/6#issuecomment-7725892925)
  has 182 distinct pairs including 14 identities. Its 14 references and
  168 changes leave shortfalls of 18 references and 24 changed pairs.

Neither study supplies a sealed confirmation subset, so each leaves the full
shortfalls of 2 held groups, 8 held sources, 48 held changed pairs, 2 held
conditions and 2 held materials. Meeting all seven numerical minima would
still leave the file, permission and coverage checks. For example, a
holdout of speech and effects meets the material count but lacks music.

## What remains unmeasured?

We still need both native profiles' observations on the same inputs, linked
by pair ID, channel, sample hashes and profile. We require the
[comparison runner](https://github.com/turian/verifyzimtohrli/issues/19)
to reject missing mandatory results and retain unsupported cases with their
reasons. Staging alone establishes no compatibility claim.
