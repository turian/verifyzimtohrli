# Prerelease runbook

## Scope

We release this verification suite as a versioned Git tag with reproducible evidence. The product we evaluate is a separate artifact, the exact torchzimtohrli wheel. A suite release can report a blocked candidate. Only an independent V20 pass supports a claim that the wheel qualified. We keep the product version, suite commit and candidate digest together in every verdict. [Product freeze](https://github.com/turian/torchzimtohrli/issues/25) · [V20 acceptance](https://github.com/turian/verifyzimtohrli/issues/9)

## Prepare

1. Freeze the verifier commit, reference revisions and dispatch, independently derived expected results, licensed pair inventory, controls and numerical budgets before inspecting candidate outputs. Preserve the source permissions, input digests and split by original recording. [Reference profiles](profiles.md) · [Budgets](repeatability.md) · [Confirmation inventory](confirmation.md)
2. Retrieve the reviewed SHA-256 of the original product manifest, its source commit and the digests of the lockfile, sdist and wheel from the product freeze. Stage the three files in a private immutable directory outside both checkouts. Run the [offline candidate identity command](candidate.md) and require `MATCH`, rejection of substituted bytes, and restoration. Record the same wheel digest at installation.
3. From a clean suite checkout, read the shared GitHub correctness jobs with `make verify`. Record the SHA and run URLs. For an extracted-step change, also run `make verify-extraction` and verify the extraction run names the intended SHA. The [native workflow](../.github/workflows/reference.yml) runs the CPU smoke by default. Its isolated Torch control and full ODAQ replays are separate opt-in runs.

## Qualify the exact artifacts

| Evidence | What we execute and retain |
| --- | --- |
| Paired forward | Install the frozen wheel offline outside either checkout on CPU and CUDA. Record its imported location and hash, suite revision, Python, Torch, dtype, CPU dispatch and threads, CUDA runtime, driver and device. Run at least **192 licensed real pairs from 32 distinct references**, plus **64 or more separate diagnostic controls**. Record denominators, per-channel errors, ordered path and branch differences, worst IDs, first differing operands, native revisions and application integration. Replay a deliberate fault and its restoration. [Independent comparison](comparison.md) · [Integration](https://github.com/turian/verifyzimtohrli/issues/21) |
| Listening study | Score all 210 full-length Google ODAQ trial pairs with original and BSU ratings under the [ODAQ protocol](odaq.md). Retain anchors, omit hidden references, pool channels by RMS and report absolute Spearman. Upstream exposure and shared references limit independence. Controls and repeated trials cannot supply missing independent references. [Confirmation criteria](holdout.md) |
| Backward | On each required device, record estimate gradients, direction, perturbed input hashes, margins, path fingerprints and a step-size sweep. Report conditioning and the bounded update against a no-update control. Keep ties, branch changes and unresolved slopes visible. Check an actual graph disconnect. Record missing exports explicitly. [V18 protocol](gradient.md) · [Product backward evidence](https://github.com/turian/torchzimtohrli/issues/8) |
| Formal claims | For each cited theorem pin the statement, input domain, allowed axioms, independent kernel results, extraction tools and mutant/restoration results as applicable. Distinguish the universal extracted-step claim from the finite 689-grid correspondence. [Extracted step](extraction.md) · [Complete-walk comparison](walk-bridge.md) |
| Dedicated performance profiles | Use a named CPU host for single-pair latency and matched parallel native/Torch throughput, and a named GPU for synchronized forward and backward profiles. Freeze identical input hashes, lengths, channels, workers, affinity/threads, compiler settings, device, warmups, repetitions, transfer boundary and peak memory. Record hardware and scope for every result. Shared Ubuntu correctness job elapsed time measures a different workload. [Native timing plan](https://github.com/turian/verifyzimtohrli/issues/92) · [Product benchmark protocol](https://github.com/turian/torchzimtohrli/issues/11) |

## Decide

We record the suite version, product wheel SHA-256, environment-specific results and unresolved observations on [V20](https://github.com/turian/verifyzimtohrli/issues/9). Generate the human summary and machine verdict from the same inputs. A successful archive check establishes identity only. Missing required observations, changed digests, failed adverse controls or unresolved deviations preclude a qualification pass. Keep the original numerical budgets and retain the smallest permitted reproducer. Record the separate decision about the product on its [release issue](https://github.com/turian/torchzimtohrli/issues/12).

## Publish and verify

For a suite release, update the suite version in `Cargo.toml`, its locked package entry, and `CITATION.cff` together. Set `date-released`, run `make update-citation`, and review the resulting source, notices and evidence inventory. From the merged, reviewed revision verify the checks named above, check each releasable item against its recorded permissions, and create the agreed version tag at that commit. From a fresh checkout of the tag, confirm the resolved commit, run `make cite`, and reproduce a permitted passing comparison and a deliberately failing one offline with pinned inputs. Link the tag, hashes, commands and both outcomes in the release record. Mark any unavailable private inputs and the corresponding reproduction limits. [Permissions](permissions.md) · [Citation procedure](omnibus.md#software-citation)

The verifier distributes Git source and approved receipts. The Cargo package has `publish = false`, and `make deploy` reports that deployment is unsupported. Pages has its own [publication decision](https://github.com/turian/verifyzimtohrli/issues/11). Product publication uses the producer's tested bytes after its own release decision.
