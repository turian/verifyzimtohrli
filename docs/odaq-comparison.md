# Comparing the two ODAQ predictions

We use the [private ODAQ study](odaq.md) to ask whether Google and Torch
return different raw distances on the same full recordings. Equal rank
correlations can hide a channel exchange or a change in scale.

On the permitted worker we pass the original manifest pin and the two
prediction files from the same replay. We choose a new locator path in a
private directory.

```sh
umask 077
cargo run --locked --offline --bin odaq -- compare \
  "$OUT/odaq/manifest.json" "$pin" "$NATIVE/odaq.json" "$OUT/torch.json" "$OUT/worst.json"
```

We validate both profiles against the pinned manifest and join all 210
trial/file IDs. The two scoring adapters check the staged PCM against
the manifest. This comparison reads their predictions. It cannot
independently establish which bytes an adapter actually scored.

We compare channel 0 with 0 and 1 with 1 before taking the binary64 RMS
of each pair of distances. We count unequal bit patterns after decoding,
so a sign flip on zero increments `different_channels` even when its
absolute difference is zero. Standard output reports the
denominators (`pairs`, `channels`), counts (`different_channels`,
`different_rms`), maximum absolute differences (`max_abs_channel`,
`max_abs_rms`) and RMS gating status (`rms_checked`). We also report
aggregate rank changes (`ranks`).
Without a [registered device policy](budgets.md#apply-a-reviewed-device-policy)
we apply no acceptance tolerance (`rms_checked: false`). A successful exit means
we completed the comparison, with no claim of parity or qualification.

The private file binds `manifest_sha256` to `rms_checked`, the worst
`channel` (ID and zero-based index) and `rms` (ID).
Ties use manifest order, then channel order. A null `channel` means all
corresponding channel bits match. If only the sign of zero differs, `channel`
names the first such flip and `max_abs_channel` is zero. A null `rms` means every
RMS absolute difference was zero.

In budgeted mode both the summary and the private locator also include
`device`, `registration_sha256`, `policy_sha256` and `rms_budget`
(`"policy"` or `"exact"`). Only the locator contains
`first_channel_over_budget` and `first_rms_over_budget`. Each is null
when the corresponding rule passes. Otherwise we record the first
violation in manifest order with `id`, `index` (zero-based channel or
null for RMS), `google`, `torch`, `absolute_difference` and `limit`.
On a budget failure we write the locator and report violation counts
instead of a successful summary. We keep the locator off the logs and
discard it with the predictions. The locator also names the first split tie
and the first reversal as `first_split` and `first_reversal`, each with both
rows' IDs and RMS values, or null when there is none.

## Do different distances change the ranking?

Across the 210 trial rows (30 MUSHRA trials × 7 rated conditions), the comparison
tool ([`src/bin/odaq.rs`](../src/bin/odaq.rs#L187-L303)) currently inspects all
$\binom{210}{2} = 21,945$ pooled unordered row pairs and reports pooled ordering
changes, Spearman correlation deltas, and maximum absolute channel/RMS errors
(`max_abs_channel`, `max_abs_rms`). That pooled denominator decomposes into:

- **630 within-trial MUSHRA condition pairs** ($30 \times \binom{7}{2}$),
  comparing conditions rated against the same reference by the same listeners, and
- **21,315 cross-trial pairs**, combining rows from different trials (which can
  still share source recordings because the 30 trials cover 22 distinct
  references).

Every trial row enters 209 pooled pairs, and the 210 rows cover 194
distinct decoded PCM pairs across 22 distinct references. The 21,945 pooled pairs
are therefore **non-independent pseudoreplicates**, and we do not count them as
independent listening comparisons. `src/bin/odaq.rs` does not yet compute
within-trial and system-mean rank preservation, p99 score errors, margins to
first rank flip, or score errors relative to listener 95% CIs. We track those
**proposed analyses** as primary decision statistics in
[issue #370](https://github.com/turian/verifyzimtohrli/issues/370). We keep the
existing pooled pair counts strictly as an exhaustive tie- and
reversal-checking diagnostic. Correlations alone cannot establish numerical
parity. ODAQ was exposed to Google’s upstream tuning, so ODAQ residual and path
comparisons verify parity and say nothing about generalization to unseen audio.

For each scorer, the exhaustive diagnostic asks whether equality of the two
ordered PCM digests agrees with equality of the stereo RMS scores. Zero
disagreements means the partitions coincide. We count repeated row pairs, so a
group of three identical recordings contributes three comparisons.

We count splits of Google ties, new Torch ties and reversals of strict
order separately. We then count trial rows whose average rank
changed. We report Torch minus Google for signed Spearman and for the
magnitudes of the two correlations. If either scorer or the listener
means have constant rank the delta is undefined and we write `null`. We
give these diagnostics no numerical pass threshold. A stable ranking
alone cannot establish path agreement.
