# Prerelease runbook

## Scope

We release verifier source by Git tag. The [producer](https://github.com/turian/torchzimtohrli/issues/12) owns package registry publication. [V20](https://github.com/turian/verifyzimtohrli/issues/9) qualifies exact wheel bytes.

## Prepare

```sh
REF=$(git rev-parse HEAD) && python3 scripts/release.py --ref "$REF" --suite-only  # clean merged checkout
```

## Qualify the exact artifacts

```sh
cargo run --locked --offline --bin candidate -- "$STAGE" "$MANIFEST_SHA256" "$SOURCE_COMMIT" "$UV_LOCK_SHA256" "$SDIST_SHA256" "$WHEEL_SHA256"
python3 scripts/release.py --ref "$REF"    # optional --run pins the main ci.yml run
```
Record the [freeze](https://github.com/turian/torchzimtohrli/issues/25), suite SHA, wheel hash, licensed inventory, [budgets](https://github.com/turian/verifyzimtohrli/issues/17) and run IDs on V20. For timing, reserve approved CCX53 and A100-SXM4 40 GB workers, save environment and run IDs, then release them. [Dedicated profiles](https://github.com/turian/torch2fmodel/issues/244)

## Decide

We read the first unfinished stage in the same order as `make verify`. A failed job gives FAIL 1. An absent run for the current main tip without a pin gives PENDING 3, as does a queued or running job. Missing older evidence, a wrong pin or a cancelled run gives BLOCKED 2. Suite PASS 0 leaves wheel behavior unmeasured.

[Read-only replay](https://github.com/turian/verifyzimtohrli/actions/runs/49514288389) uses `--ref a2cd2fc66553ef3de61e45d7542570fc0ccef97f --run 49514288389`. This passes suite CI alone and blocks on the missing installed-wheel evidence.

## Publish and verify

```sh
make cite && python3 scripts/release.py --ref "$REF" --tag "$TAG" --suite-only
```
After review we replay the tested tag from a clean checkout with full history. We match the stable version in Cargo and its lockfile, require a dated CFF and check the hosted citation refresh. We trace the extraction workflow’s input paths back to their last first-parent change and require its successful main run with identical inputs.

We record the tag, a permitted offline pass and a deliberate failure. The [development archive check](candidate.md#check-a-development-build) provides no released-wheel evidence. We keep restricted inputs private. [Permissions](permissions.md)
