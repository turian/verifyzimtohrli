# Freeze forward score budgets before the ODAQ replay

We have **no approved release tolerances**. The [CPU dispatch observations](https://github.com/turian/verifyzimtohrli/issues/17#issuecomment-7734300558)
concern development controls. The [cross-device smoke proposal](https://github.com/turian/verifyzimtohrli/issues/17#issuecomment-7733235755)
uses CPU as the baseline. We need separate decisions for CPU and CUDA
against the same pinned Google build. We never infer an allowance from a
candidate’s errors on [ODAQ](odaq.md). We have already used this benchmark
for development. The independent holdout remains follow-up research.

## What we register

We keep six files together in immutable private storage. We copy the
exact `manifest.json` from the verified ODAQ stage and retain the reviewed
permissions for this use in `grants.json`.
We retain the reviewed [repeatability](repeatability.md) evidence as
`variability`, including the development inputs, environments, varying
factors, worst cases and first differing operands.

We write `cpu.json` and `cuda.json` as [comparison policies](comparison.md).
Each contains `version` 1, a nonempty `id` and `budgets`. We include one
`channel_distance` rule and optionally a `distance` rule for the declared
fold. We leave unlisted operands exact. Each rule names its `field`, uses
`units` equal to `dimensionless` and supplies finite nonnegative `absolute`
and `relative` numbers. For Google value $x$ we allow $a+r|x|$, so only
$a$ contributes at zero. Different policy bytes require different IDs.
These files cannot grant tolerances for branches, paths or other stages.

We review the following fields in `registration.json`. Each SHA-256 is
lowercase hexadecimal over the entire file, including whitespace.

| Field | Reviewed value |
| --- | --- |
| `schema`, `profile` | `forward-budgets-v1`, `google_latest` |
| `pins_sha256` | Digest of the verifier's [native build pins](../adapters/reference/pins.json) |
| `manifest_sha256`, `grants_sha256`, `variability_sha256` | Digests of the three private inputs above |
| `cpu_vs_google`, `cuda_vs_google` | Each object has `status` equal to `approved`, `environment`, `justification` and the corresponding `policy_sha256` |

In each decision we identify the execution configuration and justify the
allowances from independent variability and downstream sensitivity. We
include near-zero cases, just-inside and just-outside controls and evidence
that a wrong discrete decision still fails. If either justification is
missing, we stop before scoring.

## When the pin becomes authoritative

Before testing the retained wheel, we record the reviewed
registration SHA-256, verifier revision, approval and date in the independent
[budget record](https://github.com/turian/verifyzimtohrli/issues/17). We
retrieve the pin from that record for each replay. We keep restricted
material private. We run the [reader](../src/bin/budgets.rs) before scoring.

```sh
cargo run --locked --offline --bin budgets -- "$DIR" "$REGISTRATION_SHA256"
```

We stop on `BLOCKED` (exit 2). A `MATCH` (exit 0) authenticates the files
against the supplied pin. The reader cannot establish when we recorded
the pin, the independence of the review or the validity of the evidence.
We check those separately. We reuse the [ODAQ reader’s checks](../src/odaq.rs)
for 30 trials with seven distinct non-reference files each, stereo metadata
and 42 ratings per row. These checks establish structure only. We compare
the returned `manifest_sha256` with the independently frozen stage digest,
verify the [decoder receipt](odaq.md#replay-privately) and use that same
digest for both scoring runs. We bind each expected bundle to its device’s
policy ID and exact digest. We retain the pin with the [wheel qualification](https://github.com/turian/verifyzimtohrli/issues/9).
We require a new policy ID, review, pin and a fresh replay
after a revision. The reader always reports qualification as `UNMEASURED`.

On a staged worker we run `cargo test --locked --offline --test budgets`.
The [controls](../tests/budgets.rs) use the analytical fixture and synthetic
trial metadata. They change a rule and its local digest, exercise provisional
decisions and invalid rules, remove evidence and change a trial key.
We reject the duplicate even with a matching digest, then restore the baseline.
