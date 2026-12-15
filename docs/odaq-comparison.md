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
of each pair of distances. We count unequal values after decoding, with
positive and negative zero equal. Standard output reports only the
denominators (`pairs`, `channels`), counts (`different_channels`,
`different_rms`) and maximum absolute differences (`max_abs_channel`,
`max_abs_rms`). No acceptance tolerance applies. A successful exit means
we completed the comparison, with no claim of parity or qualification.

The private file binds `manifest_sha256` to the worst `channel` (ID and
zero-based index) and `rms` (ID). Ties use manifest order, then channel
order. A null entry means every corresponding difference was zero.
We keep this file off the logs and discard it with the predictions.
