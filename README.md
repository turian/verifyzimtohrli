# verifyzimtohrli

We show that Zimtohrli can assign zero distance to distinct waveforms
when its alignment skips the final reference frame.

- [Zimtohrli](https://arxiv.org/abs/2509.26133v1) estimates how different two recordings
  sound by aligning short frames in a model of human hearing.
- For [two clips differing by one sample](https://github.com/turian/verifyzimtohrli/issues/187#issuecomment-7749223502),
  we measured zero with Google’s implementation and 0.0031 when we paired
  frames at matching times.
- Different paths can [yield the same score](docs/comparison.md#replay-a-tie).
  We compare paths in Rust and [prove in Lean](docs/lean.md) that our alignment
  model selects a unique path from the origin on every nonempty finite grid
  of ranked costs.

**Development preview.** We still need to [qualify the exact Torch wheel](https://github.com/turian/verifyzimtohrli/issues/9)
for [0.9.0](https://github.com/turian/verifyzimtohrli/milestone/1).

## Try the verifier

For audio scoring, use [torchzimtohrli](https://github.com/turian/torchzimtohrli#score-a-batch).

With Git and Rust 1.100.1, we can check the [synthetic inputs](docs/synthetic.md)
from a clean directory without a local checkout.

```sh
cargo install --locked --git https://github.com/turian/verifyzimtohrli.git --bin synthetic
synthetic check
```

We expect `129 distinct synthetic inputs verified, scores UNMEASURED`.
To see how equal scores can hide different paths, [replay a tie](docs/comparison.md#replay-a-tie).
To use the proofs, [import the Lean model with Lake](docs/lean.md#use-the-model-in-another-project).

## How we check implementations

We use Rust to [compare portable observations](docs/comparison.md) and
Lean to [check progress, tie order and first-edge stopping](docs/lean.md). For 0.9.0 we require the same retained wheel on CPU and CUDA for
[Google’s full ODAQ benchmark](docs/odaq.md). For each of 210 full-length trial–file
pairs we average 26 original and 16 Ball State University ratings. We compare
420 channel distances per device before stereo RMS. The 194 distinct ordered PCM pairs
cover 22 previously evaluated references. We defer [independent confirmation
on unseen sources](docs/holdout.md) until after 0.9.0.

We use the [129 synthetic pairs](docs/synthetic.md) only as diagnostic
controls. They contribute zero benchmark pairs. An
[isolated adapter](adapters/reference/README.md) stages two native builds
and checks the inputs and loaded libraries. Readers can inspect [hosted checks](https://github.com/turian/verifyzimtohrli/actions).
Maintainers use [`make verify`](docs/omnibus.md#working-in-this-checkout) with
`bakery` and GitHub access. A passing suite leaves wheel qualification open.

## What we have tested

In a [development replay](https://github.com/turian/verifyzimtohrli/issues/199#issuecomment-7749713438)
with the [updated rotations](https://github.com/turian/torchzimtohrli/pull/169),
we recorded the 420 paths that Torch passed to its similarity calculation
on each device. Each matched the path we recomputed from Google’s rescaled
features on the same worker. Against that static SSE2 build, 60 CPU and 67 A100 channel
distances differed. The maximum absolute difference was 5.96 × 10⁻⁸ on each
device. Stereo ranks were unchanged. [Release tolerances](docs/budgets.md)
remain open.

| Profile | Test and result | Qualification limit |
| --- | --- | --- |
| Original forward on CPU | We replayed pinned Google C++ and the historical challenge wheel in isolated CPython 3.13.9 processes on hosted Ubuntu 24.04. [Native job](https://github.com/turian/verifyzimtohrli/actions/runs/49514288377/job/152436770534) | The challenge wheel is a proxy for the historical submission. |
| Earlier Torch wheel on CPU | Against Google, 87 of 420 channel distances differed over 210 full stereo ODAQ trials. The largest absolute difference was 8.34465 × 10⁻⁷ (rounded). [Paired CPU receipt](https://github.com/turian/verifyzimtohrli/issues/6#issuecomment-7728879522) | We cannot use this development result to set tolerances or qualify the release wheel. |
| Earlier synthetic CUDA check | On one NVIDIA L4, float32, all 28 synthetic channel paths matched CPU and 18 raw distances differed, with a maximum difference of 2.98023 × 10⁻⁷ (rounded). [CUDA 13.0 and Torch 2.14.1 receipt](https://github.com/turian/torchzimtohrli/issues/22#issuecomment-7727599518) | These controls contribute zero real benchmark pairs. |
| Development Torch backward on CPU and L4 | A 96-sample directional derivative agreed with finite differences on both devices. Both 1,137-sample directions remained unresolved on each. [Case, environment and step results](https://github.com/turian/torchzimtohrli/issues/8#issuecomment-7730292674) | The verifier's [gradient reader](docs/gradient.md) still needs independently exported wheel operands. Training utility is unmeasured. |
| Rust and Lean | We compared complete routes on 689 grids and checked one extracted Rust alignment step against its Lean specification. [Grid replay](https://github.com/turian/verifyzimtohrli/issues/10#issuecomment-7729415397) · [Pinned extraction run](https://github.com/turian/verifyzimtohrli/actions/runs/49514288474) | The proof covers the step under its ordering assumptions. Floating-point front ends and framework gradients remain outside it. |
| Exact release wheel, CPU and CUDA | The [development archive check](https://github.com/turian/verifyzimtohrli/actions/runs/49507475923) accepts matching bytes and rejects a swapped archive. | Full ODAQ replay and short-window gradient regression checks on the retained wheel remain unmeasured. [Release runbook](docs/release.md) · [V20 criteria](https://github.com/turian/verifyzimtohrli/issues/9) |

For speed comparisons, see the [Torch timings](https://github.com/turian/torchzimtohrli#how-fast-is-scoring)
and [Google CPU measurements](docs/profiling.md). We report timings on
generated inputs separately from the listening study.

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

For a local audit we can [read the paper, reference and verifier together](docs/omnibus.md#read-the-sources-together).

## Citation and license

We cite the [verification suite](CITATION.cff) separately from the scorer we evaluate.
For an exact revision, run `make cite`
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
