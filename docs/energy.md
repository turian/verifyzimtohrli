# Can we reproduce the supplied-drive energy summary?

We compare the installed CPU filterbank against the [native observer](filter.md)
on five mono inputs. We supply each native drive directly to Torch. This
isolates the filterbank from any difference in the upstream resonator.

## What we compare

The private `torch-supplied-energy-v1` export binds `filter_sha256` to the
bytes of `v07-v08.json`. The `cases` array follows the native order of
`silence`, `leading`, `delayed`, `negative` and `final`. Each case contains
its `id` and two arrays of eight-digit lowercase hexadecimal binary32 words.

| Torch array | Native array | Axes |
| --- | --- | --- |
| `frames` | `observed_energy` | Two emitted frames by 128 bands, before loudness conversion |
| `carry` | `observed_carry` | 128 bands pending after sample 563, before the last sample |

The [Rust reader](../src/bin/energy.rs) checks the retained Google source
and header against the [source inventory](../provenance/source.json).
We bind the trace to the probe, adapter, instrumented source digest, static
SSE2 build and reconstructed input hashes. We require the native replay
to agree with emitted energies. We count unequal words, including opposite
zero signs, and find the largest absolute difference after widening each
operand to binary64. We reject nonfinite and negative energies.

## Reproduce privately

We run `target/debug/run_controls resonator` on the isolated worker. The
candidate receives the native drives and returns energy words. The host
writes three summary lines and the private JSON bytes for the recount. The last line gives the SHA-256 of those bytes. We keep the
word arrays, paths and per-case witnesses out of the public report.

```sh
cargo run --quiet --locked --offline --bin energy -- "$RUNNER_TEMP/zimt" \
  "$RUNNER_TEMP/resonator-observation.txt" "$RUNNER_TEMP/energy.json"
cargo test --quiet --locked --offline --test energy -- --ignored
```

We change the last band of each array independently in a temporary copy,
first retaining the old digest and then recomputing it. We also change
each reported maximum alone. Every rejection must leave stdout empty.
We restore the original files and require the same report each time.

A successful recount confirms the reported statistics for 1,280 frame
words and 640 carry words. We rely on the isolated producers for execution
identity. We set no error threshold and make no release qualification claim.
