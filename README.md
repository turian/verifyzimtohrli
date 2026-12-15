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
Lean to [check progress, tie order and first-edge stopping](docs/lean.md). For 0.9.0 we require the same retained wheel on CPU and CUDA for
[Google’s full ODAQ benchmark](docs/odaq.md). We pool ODAQ v1 and Ball State
University ratings separately for each of 210 full-length trial rows. We compare 420 channel
distances per device before stereo RMS. The 194 distinct ordered PCM pairs
cover 22 previously evaluated references. We defer [independent confirmation
on unseen sources](docs/holdout.md) until after 0.9.0.

We use the [129 synthetic pairs](docs/synthetic.md) only as diagnostic
controls. They contribute zero benchmark pairs. An
[isolated adapter](adapters/reference/README.md) stages two native builds
and checks the inputs and loaded libraries. Use `make help` to list hosted
checks and `make verify` to [follow progress](docs/release.md#follow-progress).
`suite: PASS 0` leaves wheel qualification open.
[The research guide](docs/omnibus.md) links the evidence and open work.

## What we have tested

| Profile | Test and result | Qualification limit |
| --- | --- | --- |
| Original forward on CPU | We replayed pinned Google C++ and the historical challenge wheel in isolated CPython 3.13.9 processes on hosted Ubuntu 24.04. [Native job](https://github.com/turian/verifyzimtohrli/actions/runs/49514288377/job/152436770534) | The challenge wheel is a proxy for the historical submission. |
| Development Torch forward on CPU | Against Google, 87 of 420 channel distances differed over 210 full stereo ODAQ trials. The largest absolute difference was 8.34465 × 10⁻⁷ (rounded). [Paired CPU receipt](https://github.com/turian/verifyzimtohrli/issues/6#issuecomment-7728879522) | We cannot use this development result to set tolerances or qualify the release wheel. |
| Development Torch forward on CUDA | On one NVIDIA L4, float32, all 28 synthetic channel paths matched CPU and 18 raw distances differed, with a maximum difference of 2.98023 × 10⁻⁷ (rounded). [CUDA 13.0 and Torch 2.14.1 receipt](https://github.com/turian/torchzimtohrli/issues/22#issuecomment-7727599518) | These controls contribute zero real benchmark pairs. Full-corpus CUDA parity remains unmeasured. |
| Development Torch backward on CPU and L4 | A 96-sample directional derivative agreed with finite differences on both devices. Both 1,137-sample directions remained unresolved on each. [Case, environment and step results](https://github.com/turian/torchzimtohrli/issues/8#issuecomment-7730292674) | The verifier's [gradient reader](docs/gradient.md) still needs independently exported wheel operands. Training utility is unmeasured. |
| Rust and Lean | We compared complete routes on 689 grids and checked one extracted Rust alignment step against its Lean specification. [Grid replay](https://github.com/turian/verifyzimtohrli/issues/10#issuecomment-7729415397) · [Pinned extraction run](https://github.com/turian/verifyzimtohrli/actions/runs/49514288474) | The proof covers the step under its ordering assumptions. Floating-point front ends and framework gradients remain outside it. |
| Exact release wheel, CPU and CUDA | The [development archive check](https://github.com/turian/verifyzimtohrli/actions/runs/49507475923) accepts matching bytes and rejects a swapped archive. | Full ODAQ replay and short-window gradient regression checks on the retained wheel remain unmeasured. [Release runbook](docs/release.md) · [V20 criteria](https://github.com/turian/verifyzimtohrli/issues/9) |

## Profiling against Google CPU

We [time the same stereo batch](docs/profiling.md) through Google’s Python
binding with one and four CPU workers and through PyTorch on CUDA.
We include transfers in the GPU timing and distinguish the portable SSE2
build from one compiled for the worker’s CPU. These synthetic timings
measure execution cost. We evaluate [numerical agreement](docs/controls.md)
and [listening trials](docs/odaq.md) separately.

| Measurement | Elapsed time | Audio seconds per second |
| --- | ---: | ---: |
| [Google README](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/README.md#L87), one 2.5 GHz core | Unspecified | ≈70 |
| [Paper, Table 2](https://arxiv.org/pdf/2509.26133#page=4), Python, 10 s, i9-9900K | 1.01 s | 9.9 |
| Our runs of Google C++, 2 s mono tones, one thread | 24.803–24.924 ms | 80.2–80.6 |
| Google C++ on one pinned Xeon vCPU, portable / v3 / v4 | 27.83 / 20.37 / 25.74 ms | 71.9 / 98.2 / 77.7 |
| Google Python binding, 10 s mono, one worker | 0.165636 s | 60.4 |
| Google Python binding, 14 × 8 s stereo, one / four workers | 3.645 / 1.098 s | 30.7 / 102.0 |
| PyTorch on NVIDIA L4, same stereo batch | 85.279 s | 1.31 |

We report warm wall-time medians. We compiled Google’s code for the worker
CPU. The first two C++ runs and the Python single-pair tests exposed
Intel family 6 model 85 and a 2.20 GHz snapshot. E2B exposed an Intel
Xeon (family 6 model 106) reporting 2.60 GHz. We used separate static
builds for its three [compiler targets](docs/profiling.md#the-same-workload-on-one-logical-cpu).
The batch worker exposed four x86-64 virtual CPUs. Exact physical
models and sustained clocks remain unknown. Comparing the host-tuned
Google binding with PyTorch on the L4, two of 28 channel distances differed.
The largest gap was 5.96 × 10⁻⁸. The published workloads
and build settings are incomplete, so we cannot infer a speedup over either.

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

## Read the sources together

For a private audit we run [`./context --all`](context). It prints the reference
material first, then the verifier under review, with explicit boundaries, the
Git revision and file names. We can pipe stdout to `pbcopy` on macOS. The
character count goes to stderr.

We include every regular text file in the local Git HEAD archive with
`--repo`. New paths and extensions appear automatically. We list the path
and byte count for files containing a NUL byte or invalid UTF-8. We omit
symlinks, uncommitted edits and untracked files. We can add individual
references or use `--sources` for all of them.

```sh
./context --latex             # arXiv v1 TeX and bibliography
./context --paper --core      # PDF text, zimtohrli.h and zimtohrli.cc
./context --reference         # Google C++, Go, Python, build scripts and tests
./context --repo --latex --core  # Full verifier and selected sources
```

We check equations in the TeX when PDF extraction loses an exponent. The
Google selection includes Markdown and Python cells from both notebooks.
We omit saved cell outputs, figures, audio and external dependencies.

We compile the reader on first use with Make and the pinned Rust compiler.
We use Git, curl, tar, jq, shasum and, for PDF text, Poppler’s `pdftotext`. We check
SHA-256 on every read and cache downloads in `$XDG_CACHE_HOME/verifyzimtohrli`
(default `~/.cache/verifyzimtohrli`). We keep the output local and
respect each source’s terms.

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
