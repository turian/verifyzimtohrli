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
`different_rms`) and maximum absolute differences (`max_abs_channel`,
`max_abs_rms`). We also report aggregate rank changes.
Without a [registered device policy](budgets.md#apply-a-reviewed-device-policy)
we apply no acceptance tolerance. A successful exit means
we completed the comparison, with no claim of parity or qualification.

The private file binds `manifest_sha256` to the worst `channel` (ID and
zero-based index) and `rms` (ID). Ties use manifest order, then channel
order. A null entry means every corresponding absolute difference was
zero, even if a sign flip on zero incremented `different_channels`.
We keep this file off the logs and discard it with the predictions.

## Do different distances change the ranking?

We compare all 21,945 unordered pairs of trial rows. For each scorer
we ask whether equality of the two ordered PCM digests agrees with
equality of the stereo RMS scores. Zero disagreements means the
partitions coincide. We count repeated row pairs, so a group of three
identical recordings contributes three comparisons.

We count splits of Google ties, new Torch ties and reversals of strict
order separately. We then count trial rows whose average rank
changed. We report Torch minus Google for signed Spearman and for the
magnitudes of the two correlations. If either scorer or the listener means have constant rank the delta
is undefined and we write `null`. We give these diagnostics no numerical
pass threshold. A stable ranking alone cannot establish path agreement.
