# verifyzimtohrli

**What does a Zimtohrli implementation compute?** We’re building a reproducible
way to compare the published algorithm, Google’s implementation and independent
ports. We want a disagreement to lead to a particular sample, state update or
alignment choice.

**Private research project.** The [roadmap](https://github.com/turian/verifyzimtohrli/issues/1)
and [0.9.0 milestone](https://github.com/turian/verifyzimtohrli/milestone/1)
define planned checks. We have no qualified implementation or published
verification results yet.

## How we plan to check implementations

We’ll use Rust for executable comparisons and Lean for precise statements
about selected discrete algorithms. Adapters will connect those checks to
Google’s implementation and the PyTorch wheel.

## Three sources, three questions

| Source | What we can learn |
| --- | --- |
| [The paper, §3](https://arxiv.org/pdf/2509.26133) | Which equations, assumptions and conventions are stated explicitly? |
| [Google’s pinned C++ source](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc) | Which operations and decisions produce a particular raw distance? |
| [The two audio-factors builds](https://github.com/turian-2027/audio-factors/blob/6de41a16d526a97936abeb8dee538215abd675c3/metric_environments/zimtohrli/build_runtime.py) | Where do the challenge-era wheel and the pinned Google build agree or differ? |

We’ll freeze an independent reading of the paper before reconciling it with
execution traces. Each expected value should identify its source and the
conditions under which it applies.

## A distinction the final number can hide

Google’s [alignment code](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L567-L622) fills a cost matrix, then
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

## License

Our original code uses [Apache-2.0](LICENSE). Vendored verification code retains
its own license. See [third-party notices](THIRD_PARTY_NOTICES.md).
