# verifyzimtohrli

**What does a Zimtohrli implementation compute?** We compare the published algorithm, Google’s implementation and independent
ports. We want a disagreement to lead to a particular sample, state update or
alignment choice.

**Research in progress.** The [roadmap](https://github.com/turian/verifyzimtohrli/issues/1)
and [0.9.0 milestone](https://github.com/turian/verifyzimtohrli/milestone/1)
define the remaining release checks. We have published development measurements.
The exact 0.9.0 Torch wheel still awaits independent qualification.

## How we check implementations

We use Rust to [compare portable observations](docs/comparison.md) and
Lean to [check progress, tie order and first-edge stopping](docs/lean.md). We follow [Google’s ODAQ protocol](docs/odaq.md) on 210 rated trial pairs.
We plan [independent confirmation](docs/holdout.md) on a separate inventory. We use the [129 synthetic pairs](docs/synthetic.md)
only as diagnostic controls. They contribute zero benchmark pairs. An
[isolated adapter](adapters/reference/README.md) stages two native builds
and checks the inputs and loaded libraries. Use `make help` for the hosted
checks. [The research guide](docs/omnibus.md) links the evidence and open work.

## What we have tested

| Profile | Test and result | Qualification limit |
| --- | --- | --- |
| Original forward on CPU | We replayed pinned Google C++ and the historical challenge wheel in isolated CPython 3.13.9 processes on hosted Ubuntu 24.04. [Native job](https://github.com/turian/verifyzimtohrli/actions/runs/49514288377/job/152436770534) | The challenge wheel is a proxy for the historical submission. |
| Development Torch forward on CPU | Against Google, 87 of 420 channel distances differed over 210 full stereo ODAQ trials. The largest absolute difference was 8.34465 × 10⁻⁷ (rounded). [Paired CPU receipt](https://github.com/turian/verifyzimtohrli/issues/6#issuecomment-7728879522) | The 194 distinct pairs cover 22 references. They do not qualify as independent confirmation. |
| Development Torch forward on CUDA | On one NVIDIA L4, float32, all 28 synthetic channel paths matched CPU and 18 raw distances differed, with a maximum difference of 2.98023 × 10⁻⁷ (rounded). [CUDA 13.0 and Torch 2.14.1 receipt](https://github.com/turian/torchzimtohrli/issues/22#issuecomment-7727599518) | These controls contribute zero real benchmark pairs. Full-corpus CUDA parity remains unmeasured. |
| Development Torch backward on CPU and L4 | A 96-sample directional derivative agreed with finite differences on both devices. Both 1,137-sample directions remained unresolved on each. [Case, environment and step results](https://github.com/turian/torchzimtohrli/issues/8#issuecomment-7730292674) | The verifier's [gradient reader](docs/gradient.md) still needs independently exported wheel operands. Training utility is unmeasured. |
| Rust and Lean | We compared complete routes on 689 grids and checked one extracted Rust alignment step against its Lean specification. [Grid replay](https://github.com/turian/verifyzimtohrli/issues/10#issuecomment-7729415397) · [Pinned extraction run](https://github.com/turian/verifyzimtohrli/actions/runs/49514288474) | The proof covers the step under its ordering assumptions. Floating-point front ends and framework gradients remain outside it. |
| Exact release wheel, CPU and CUDA | The [development archive check](https://github.com/turian/verifyzimtohrli/actions/runs/49507475923) accepts matching bytes and rejects a swapped archive. | Forward and backward qualification on the privately frozen release bytes remains open. [Release runbook](docs/release.md) · [V20 criteria](https://github.com/turian/verifyzimtohrli/issues/9) |

## Three sources, three questions

| Source | What we can learn |
| --- | --- |
| [The paper, §3](https://arxiv.org/pdf/2509.26133) | Which equations, assumptions and conventions are stated explicitly? |
| [Google’s pinned C++ source](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc) | Which operations and decisions produce a particular raw distance? |
| [The application’s two builds (private source)](https://github.com/turian-2027/audio-factors/blob/6de41a16d526a97936abeb8dee538215abd675c3/metric_environments/zimtohrli/build_runtime.py) | Where do the challenge-era wheel and the pinned Google build agree or differ? |

We froze the [publication reading](docs/publication/specification.md) and
[predictions](docs/publication/predictions.md) independently of the
[source audit](docs/source-audit.md). We retain the [second reading and
qualifications](docs/publication/review.md). Our [profile ledger](docs/profiles.md)
marks which differences we predict from source. We track the original
[Music Source Restoration Challenge scoring recipe](https://github.com/turian/verifyzimtohrli/issues/26)
separately. The historical wheel remains a proxy.

## A distinction the final number can hide

Google’s [alignment code](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L567-L618) fills a cost matrix, then
walks forward from the origin. It considers the diagonal first, keeps the
first candidate on a tie and stops when it reaches either edge. A conventional
reverse traceback need not choose the same frames.

That gives us a concrete [alignment check](https://github.com/turian/verifyzimtohrli/issues/7).
We can compare the input representations, costs, ordered frame pairs and local
similarity windows before comparing the final distance. Agreement on one
output alone leaves these decisions unchecked.

## What a result would mean

- **Numerical agreement** describes the tested cases, reference revision,
  environment and tolerances. We’ll identify missing measurements explicitly.
- **Gradient checks** describe local derivatives on selected branches.
  Lowering a numerical objective does not establish a listener preference.
- **Formal results** apply to the exact statement, model and assumptions we
  checked. A theorem about a discrete walker does not verify a PyTorch or
  CUDA implementation.

Our first candidate is the [torchzimtohrli](https://github.com/turian/torchzimtohrli)
wheel. Its [qualification record](https://github.com/turian/verifyzimtohrli/issues/9)
will bind the tested artifact to frozen independent observations. The suite
will accept portable results from other implementations as well.

[Research guide](docs/omnibus.md) · [All issues](https://github.com/turian/verifyzimtohrli/issues) · [PyTorch roadmap](https://github.com/turian/torchzimtohrli/issues/1)

## Citation and license

We cite the [verification suite](CITATION.cff) separately from the scorer we evaluate.
For an exact revision, run `uv run --script scripts/citation.py --bibtex`
from the clean checkout used in the study.

<!-- citation:start -->
```bibtex
@software{turian_verifyzimtohrli,
  author = {Turian, Joseph},
  title = {{verifyzimtohrli}},
  version = {0.9.0-dev.0},
  note = {Development snapshot},
  url = {https://github.com/turian/verifyzimtohrli}
}
```
<!-- citation:end -->

Our original code uses [Apache-2.0](LICENSE). Vendored verification code retains
its own license. See [third-party notices](THIRD_PARTY_NOTICES.md).
