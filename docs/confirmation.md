# Independent confirmation inventory

We verify the **existing** reference and processed files that a provider
pairs. We keep the [benchmark and confirmation](holdout.md) inventories
separate. We use `real-v2` for [follow-up research](https://github.com/turian/verifyzimtohrli/issues/6)
after 0.9.0. For release we stage the [ODAQ manifest](odaq.md) directly.
The confirmation checker counts pairs without scoring audio or approving
any material for distribution.

## Freeze the provider evidence

We review [permissions](permissions.md) for both sides, identify related
sources and assign splits before looking at candidate results. We pin the
exact bytes of two JSON files independently of the candidate. All digests
are lowercase hexadecimal SHA-256. We keep source files, evidence, grants,
plans and diagnostics in approved private storage.

The grants file is an array. Each object represents one original recording.

| Fields | Meaning |
| --- | --- |
| `source`, `group`, `tuning_overlap` | Canonical recording and related-source IDs, with `clear`, `known` or `unknown` overlap. A held group requires every grant to be clear. |
| `provider_release`, `mapping_url`, `mapping_sha256` | Provider and exact version, URL and digest of the published correspondence table or equivalent evidence. |
| `preprocessing`, `channels`, `samples_per_channel` | Document the pinned decoder, common rate conversion and bounds. We preserve full matched duration, one or two channels and a positive common sample count at 48 kHz. |
| `reference`, `variants` | The reference asset and an array of its published variants. A variant has a global `id`, verbatim provider `condition`, an `evidence` locator within the mapping and an `estimate` asset. |

Every asset carries its own `source_url`, `archive_sha256`, `member`,
`original_sha256`, `staged_sha256`, `terms`, `credit` and `scope`. The scope
must be `private-verification`. For a direct file, we use its own digest as
the archive digest. At acquisition we verify the archive, member and mapping,
and review the transcription of each pairing. We cannot establish the truth
of a grant, the decoding history or a provider-specific table interpretation
from hashes alone.

We use HTTPS for the mapping and both source locators. We check the
scheme and authority offline, allowing ASCII host labels or a bracketed
IPv6 address and an optional nonzero port. We reject embedded user
credentials, whitespace, controls and backslashes. We do not contact
the provider or infer availability from this syntax check. If an older
record cites HTTP, we need a reviewed HTTPS locator and a new grant pin.
Switching the scheme alone cannot establish the identity of an asset.

## Select the observations

The plan object has `version` equal to `real-v2`, `sample_rate` equal to
`48000` and a `recordings` array. We reject v1 and recipe fields. We cannot
upgrade a generated variant into a published pair.

* Each recording selects A by `original_sha256` and `reference_sha256`
  (staged). We specify `split` (`development` or `holdout`), `material`
  (`speech`, `music`, `environment`, `effects` or `mixed`), `density`
  (`quiet` or `dense`), `envelope` (`sustained` or `transient`) and `pairs`.
* Every row in `pairs` selects a B for that A. Its `id`, `condition`,
  `original_sha256` and `estimate_sha256` (staged) must all agree with the
  same reviewed variant. We preserve unequal numbers of variants per source.

## Replay offline

We place the supplier's recording bytes at `<original_sha256>.original`,
the pairing evidence at `<mapping_sha256>.mapping` and the headerless
little-endian binary32 samples at `<staged_sha256>.f32le` in a single
immutable directory. Both signals use channel-major `[channel, sample]`
order, finite normalized values in [−1, 1] and their declared shape. We
reject completely silent substitutions. We hash the originals and provider
mapping incrementally with a 64 KiB buffer, including any shorter final
block. We still read each staged PCM array into memory to check samples
and channel asymmetry. The replay needs no network access.

```sh
holdout stage "$STAGED_DIR" plan.json "$PLAN_SHA256" grants.json "$GRANTS_SHA256"
```

We count at least 192 distinct changed PCM pairs from 32 or more active
references across the inventory. Within the independent confirmation
(holdout) subset we require at least 2 [connected groups](holdout.md#which-groups-remain-clear),
8 active sources, 48 changed pairs and 2 distinct published impairment
conditions counted on changed pairs only. The active holdout references
must include speech and music, mono and asymmetric stereo, both densities
(`quiet`, `dense`) and both envelopes (`sustained`, `transient`).
We check asymmetry on the staged reference samples. A stereo estimate
cannot compensate for identical channels in the reference.
We reject repeated reference IDs, repeated
reference bytes, duplicate ordered pairs, inconsistent decoding and
cross-split reuse. Exact PCM identities count separately, regardless of
provider label. They cannot satisfy any minimum or supply missing
diversity. We report gaps in domain and processing
coverage separately. Label diversity alone cannot establish that two
processes differ. The [test inputs](../tests/holdout.rs) are mechanical
controls and contribute zero benchmark pairs.

## Which duplicates affect the count?

We require a unique variant ID across the **entire grants file**, including
rows outside the plan. We count only the selected rows. For references,
ordered pairs and changed estimates, the preflight reports the submitted
row count, distinct original file hashes and distinct decoded PCM hashes.
For pairs we group by both hashes in reference-first order. On a duplicate
we report the conflicting entry and the relevant counts from the declared
plan. We stop before qualification, so these counts can include unverified
pins.

The [duplicate controls](../tests/holdout.rs) illustrate the policy on
mechanical inputs. The baseline has 224 ordered rows including 32 identity
controls. We use the remaining 192 changed pairs to check the minimum.

| Change | Quantity | Rows | Distinct originals | Distinct PCM | Outcome |
| --- | --- | ---: | ---: | ---: | --- |
| Two references encode the same samples as PCM16 and PCM32 | References | 32 | 32 | 31 | Reject the duplicate reference |
| Two supplied B files decode identically for the same A | Ordered pairs | 224 | 224 | 223 | Reject the duplicate pair |
| Two different A recordings in one split share a reviewed B file | Changed estimates | 192 | 191 | 191 | Retain all 192 distinct changed pairs |
| We move one of the two recordings across the split boundary | Changed estimates | 192 | 191 | 191 | Reject leakage |

Before counting a shared B, we check that the provider identifies **both**
relationships. We record a variant ID, condition and mapping locator under
each A and verify each grant against the selected B. A matching B digest
alone cannot authorize a new pairing. In the [shared-file control](../tests/holdout.rs)
we first change the plan alone and require rejection. We then supply the
second mapping and keep the related references in one group.

| Counter in that control | Count | Unit |
| --- | ---: | --- |
| `ordered_pairs.decoded` | 224 | Distinct ordered PCM pairs including 32 identities |
| `pairs` | 192 | Changed ordered PCM pairs |
| `changed_estimates.decoded` | 191 | Distinct B waveforms among changed pairs |
| `sources` | 32 | Active reference recordings |
| `active_groups` | 31 | Declared source groups with changed observations |
| `held_groups` | 8 | Active groups reserved for confirmation |

We count groups from the reviewed relationships between recordings.
These counts describe coverage. They cannot establish statistical independence.
We keep the [listening trial counts](odaq.md) separate from this inventory.
