# When Correcting a Perceptual Audio Model Changes What It Predicts: Reproduction, Co-Adaptation, and Verification of Zimtohrli and the 2f-Model

**Technical Report · `1.0` Release Edition** (`verifyzimtohrli@e87bfd3`, `verify2fmodel@10ddaab`)  
**Repositories:** [torchzimtohrli](https://github.com/turian/torchzimtohrli) · [verifyzimtohrli](https://github.com/turian/verifyzimtohrli) · [torch2fmodel](https://github.com/turian/torch2fmodel) · [verify2fmodel](https://github.com/turian/verify2fmodel)  
**Interactive searchable edition:** [`docs/report/index.html`](index.html)

---

## 1. Abstract & Executive Summary

Full-reference perceptual audio models such as Google's **Zimtohrli** ([Alakuijala et al., 2025](https://arxiv.org/abs/2509.26133v1); [*JASA Express Letters* 6(10), 105205, Oct 2026](https://doi.org/10.1121/10.0046909)) and the Fraunhofer AudioLabs **2f-model** ([Kastner & Herre, 2019](https://doi.org/10.1109/WASPAA.2019.8937179); [April 2020 recalibration](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams) atop McGill `PQevalAudio-v1r0`) are widely used to evaluate audio codecs, source separation systems, and generative models. Yet practitioners routinely encounter a hidden methodological trap: **correcting an apparent implementation bug in a calibrated perceptual model can silently degrade its agreement with human listeners or break comparability with published benchmarks**.

Across two clean-room PyTorch implementations (`torchzimtohrli` and `torch2fmodel`) and two companion Rust-and-Lean verification suites (`verifyzimtohrli@e87bfd3` and `verify2fmodel@10ddaab`), we establish machine-precision numerical reproduction of pinned upstream reference builds, isolate genuine defects from co-adapted model behavior, characterize psychoacoustic blind spots and cross-corpus listening agreement, map the GPU/CPU speed and memory frontier, and formally verify discrete algorithmic rules with 105 axiom-audited Lean 4 theorems (62 Comparator-frozen statements replayed across six independent kernels).

### Epistemic status legend

Every factual claim in this report carries an explicit epistemic label:

| Label | Meaning |
| --- | --- |
| **`MEASURED`** | Directly observed in executed runs on pinned toolchains, inputs, and hardware (with exact digests, run IDs, or counts). |
| **`OBSERVED`** | Verified by byte-level inspection of primary standards, pinned upstream source code, metadata, or machine-checked formal proofs. |
| **`INFERRED`** | Mechanistic or statistical interpretation consistent with measured/observed evidence, not yet isolated by direct causal intervention. |
| **`UNMEASURED`** | Explicitly untested, access-blocked (for example, Cloudflare or Zenodo `HTTP 403`), or deferred; never silently assumed. |

### Executive summary table

| Theme | Headline finding | Status | Primary evidence |
| --- | --- | --- | --- |
| **Unified `1.0` PyTorch API & runtime hardening** | Both `torchzimtohrli` and `torch2fmodel` unify positional scoring strictly on `(preds, target)`, expose keyword-only `*_details(*, reference, degraded)` helpers, adopt API + reference-tolerance SemVer, widen installation floors (`torch>=2.4.0` / `torch>=2.8`), and cut warm import latency **`139–206×`** via lazy `@torch.compiler.disable` (`1033.52 ms → 5.01 ms`, `206.3×` in `torchzimtohrli` on PyTorch `2.14.1+cpu`; `852.31 ms → 5.78 ms`, `147.5×` on `2.13.0+cpu` and `956.51 ms → 6.87 ms`, `139.2×` on `2.15.0+cpu` in `torch2fmodel`). | `MEASURED` / `OBSERVED` | [torchzimtohrli `COMPATIBILITY.md`](https://github.com/turian/torchzimtohrli/blob/main/COMPATIBILITY.md), [torchzimtohrli#334](https://github.com/turian/torchzimtohrli/pull/334), [torchzimtohrli#336](https://github.com/turian/torchzimtohrli/pull/336), [torch2fmodel#458](https://github.com/turian/torch2fmodel/pull/458), [torch2fmodel#460](https://github.com/turian/torch2fmodel/pull/460) |
| **Zimtohrli DTW paradox & co-adaptation** | Pinned Google C++ `bca3c9cd` walks the DTW matrix forward greedily instead of backtracking, taking higher-cost paths on `405/420` ODAQ channels and truncating `190/420` (up to `7.38 s`). In a 5-way decomposition, endpoint truncation explains `~0%` of the backward-DTW correlation drop while suboptimal path selection explains `~100%`; Sakoe-Chiba banding `w = 1..16` is `100%` identical to unconstrained optimal backward DTW on `EARS-EMO-OpenACE` and still drops held-out `|ρ|` by `-0.0227` (LORO `r -0.0308`, 95% CI `[-0.0591, -0.0015]`). Frozen `bca3c9cd` parameters appear co-adapted to forward-greedy axial detours (`INFERRED`; joint refit `UNMEASURED`). | `MEASURED` (`INFERRED` co-adaptation; refit `UNMEASURED`) | [docs/scientific-findings.md](../scientific-findings.md#2-dtw-correlation-drop-paradox-and-sakoe-chiba-refutation), [verifyzimtohrli#368](https://github.com/turian/verifyzimtohrli/issues/368#issuecomment-7835767822), [google/zimtohrli#223](https://github.com/google/zimtohrli/issues/223) |
| ***JASA Express Letters* (Oct 2026) blind audit** | Identifies 4 specification deltas vs `arXiv:2509.26133v1` and pinned C++ `bca3c9cd`: nonlinear resonator Eqs. 3–4 (`kappa = -0.3`, `s = 0.8`), `L_p` (`p = 0.323`) vs `‖·‖_2^(2p)` (`2p ≈ 0.64528`) DTW cost, `5 × 5` vs `8 × 5` NSIM patch, and `82%` peak-order-preserving contraction vs `RescaleToMatchEnergy` peak reversal (`(H/L)^-0.21385`). Five claims + binary32 boundary contract are formalized in Lean 4 + Rust; Eqs. 3–4 MathML remains blocked by Cloudflare `HTTP/2 403`. | `OBSERVED` / `MEASURED` (VoR MathML `UNMEASURED`) | [docs/scientific-findings.md](../scientific-findings.md#1-jasa-express-letters-oct-2026-blind-audit), [verifyzimtohrli#373](https://github.com/turian/verifyzimtohrli/pull/373) |
| **Zimtohrli numerical & amplitude hazards** | `_TrailingSum` prefix-sum cancellation shifts valid 17 s `[-1, 1]` scores by up to `4.77e-7` (`8` ULP) and stage spikes by `0.08396`; the resonator locks into an exact `44`-sample binary32 subnormal limit cycle at sample `6,319` (`88.733%` subnormal drive), causing an Intel Xeon slowdown of up to `~4.1×` (`2.1×–4.1×` in filterbank microbenchmarks; `4.07×–4.12×` on GitHub Actions; `2.57×` on Modal x86-64 CPU) resolved via caller-side FTZ (`0 ULP` score change); C++ OOMs at `3.80×10^12`–`8.07×10^12`; unnormalized `±32768` silently corrupts `Pyohrli` scores vs normalized `[-1, 1]` by up to `0.013947` (`est_only`) / `0.011485` (`both_scaled`), and diverges vs hard-clipped `[-1, 1]` by up to `86.3%` (`est_only`) / `435.4%` (`both_scaled`). | `MEASURED` | [docs/reference-bugs.md](../reference-bugs.md), [docs/scientific-findings.md](../scientific-findings.md#3-out-of-range-amplitudes-c-oom-cliff-and-32768-hazard), [`tests/resonator_subnormal.rs`](../../tests/resonator_subnormal.rs), [torchzimtohrli `docs/filterbank.md`](https://github.com/turian/torchzimtohrli/blob/main/docs/filterbank.md#subnormal-decay-on-intel-cpus) |
| **2f-model ITU-R BS.1387 conformance & `PQCB.m` audit** | All `16` official ITU-R BS.1387 pairs are `32/32` byte-identical between `-1` and `-2`, and Table 6 has `0/109` differences. Pinned McGill `PQevalAudio-v1r0` passes only **`1/16`** (`0/16` after patching Table 6) and `AFsp-v9r0` passes **`1/16`**, corroborating AudioLabs' April 2020 recalibration to McGill features (`INFERRED` motive). `PQCB.m` has **4** Table 6 typos (`fu[28]`, `fl[66]`, `fu[70]`, `fc[100]`); fixing the 3 band edges shifts `168/182` SASSEC scores (max `0.080375`) with **`0/1,092` within-ref** and **`0/16,471` global** rank flips, while `fc[100]` shifts ITU `2f` by `≤ 2.947e-7`. `torch2fmodel 0.9.3` matches McGill within `≤ 2.84e-14` on all `16` ITU items (`≤ 2.14e-14` on `210` ODAQ trials in `0.9.4`). | `OBSERVED` / `MEASURED` (`INFERRED` recalibration motive) | [verify2fmodel `scientific-findings.md`](https://github.com/turian/verify2fmodel/blob/main/docs/scientific-findings.md), [verify2fmodel `reference-bugs.md`](https://github.com/turian/verify2fmodel/blob/main/docs/reference-bugs.md) |
| **Psychoacoustic blind spots & cross-corpus listening** | `69`-probe suite exposes polarity and `(L, -R)` blindness in both models, `17×` SPL dependence in `torchzimtohrli`, `-48 dBFS` / silent-reference `100.0` ceilings and pure-delay collapse in `torch2fmodel`, non-monotonic delay near `564`-sample stride in `torchzimtohrli`, and triangle violations in `torchzimtohrli`. On held-out `EARS-EMO-OpenACE` (`N = 144`), both tie globally (`|ρ| = 0.7437`); on held-out VoIP (`NISQA_TEST_FOR` / `P501`, `N = 240` each), `torchzimtohrli` leads by `+0.306` / `+0.311` Spearman; on `SEBASS-DB` (`4` non-calibration subsets: held-out for `torch2fmodel`, overlap-marked for `torchzimtohrli`), each leads on `2/4` subsets. `WASPAA 2025` (Zenodo `403`) and full 4-cohort `ODAQ` remain `UNMEASURED`. | `MEASURED` / `UNMEASURED` | [docs/scientific-findings.md](../scientific-findings.md#4-psychoacoustic-blind-spots-cross-corpus-listening-validation-and-speedmemory-frontier), [verify2fmodel#295](https://github.com/turian/verify2fmodel/issues/295#issuecomment-7838752621) |
| **Speed & memory frontier (Modal L4 + `8` vCPU)** | Batched L4 CUDA reaches **`874.5x` RTF** (`7.8–9.5×` faster than Highway C++ `Pyohrli`) in `torchzimtohrli 0.9.2` and **`656.5x` RTF** (`~5,300×` faster than persistent McGill Octave `PQevalAudio-v1r0`) in `torch2fmodel 0.9.3`. At unbatched `B = 1`, native Highway C++ beats `torchzimtohrli` L4 (`2.8–6.2×`) and CPU (`~326×` at `5 s`), and `8`-thread CPU beats `torch2fmodel` L4 (`22.8–23.9x` vs `17.0–17.6x` RTF). | `MEASURED` | [docs/scientific-findings.md](../scientific-findings.md#speed-memory-and-operational-caps-48-khz-mono-modal-l4--8-vcpu-measured), [verify2fmodel `scientific-findings.md`](https://github.com/turian/verify2fmodel/blob/main/docs/scientific-findings.md#4-speed-and-memory-frontier-measured) |
| **Independent formal verification** | **105 axiom-audited Lean 4 theorems** (`48` in `verifyzimtohrli@e87bfd3` + `57` in `verify2fmodel@10ddaab`), of which **62 Comparator-frozen statements** (`5` in `verifyzimtohrli@e87bfd3` + `57` in `verify2fmodel@10ddaab`) are replayed across **6 independent kernels** (Lean default, Lean paranoid, `lean4lean`, `nanoda`, `con-leche`, `con-ron`) using only `{propext, Quot.sound, Classical.choice}`, plus `9` weakening controls and `8` targeted Rust mutants + `35`-fixture Rust/Lean replay in `verify2fmodel`, Aeneas/Charon Rust-to-Lean step extractions, planted-mistake Rust negative controls, and Class A/B/C defect governance. | `OBSERVED` / `MEASURED` | [docs/lean.md](../lean.md), [docs/proof-review.md](../proof-review.md), [verify2fmodel `omnibus.md`](https://github.com/turian/verify2fmodel/blob/main/docs/omnibus.md#independent-statement-check) |

---

## 2. Motivation & Scope: Why Machine-Precision Reproduction Precedes "Fixing" a Perceptual Audio Model

Perceptual audio quality models sit at an uneasy intersection of auditory modeling, floating-point numerical software, and empirical parameter optimization. A model's published scores are not solely functions of the equations printed in a paper; they are joint artifacts of:

1. **Discretization and algorithmic edge rules** (such as how frames are aligned, how silent boundaries are scanned, or how running window means accumulate floating-point rounding error),
2. **Hardcoded constant tables and empirical regressions** calibrated against the outputs of one specific reference binary on specific listening corpora, and
3. **Runtime arithmetic semantics** (SIMD contraction, `libm` transcendental rounding, FFTW thread plans, and PCM16 quantization boundaries).

When engineers re-implement a perceptual model in PyTorch or Rust—or "fix" a clear algorithmic bug in the reference—without first reproducing the pinned reference to machine precision and measuring downstream perceptual impact, two failure modes arise:

- **Silent port divergence (`OBSERVED` / `MEASURED`):** Across third-party 2f/PEAQ ports evaluated on the same inputs, `peaqb-fast` scored an identical active signal at `74.600002` (`0/6` development matches), `PyEvalAudio` dropped the zero-padded final frame (`3/6`), `Seabass` dropped a physically complete tail frame (`15/182` archived SASSEC matches, max error `0.72` points), `GstPEAQ` Basic used analytical band edges (`1/6`), and `audioeval-rs` matched `182/182` published SASSEC scores while beginning `4,092` samples (3 frames) later than McGill on a staggered stereo onset. Similarly, in Zimtohrli, Google's challenge-era PyPI wheel `zimtohrli==0.2.1.post1` (source `ecb24ecb`) uses a length-dependent stride (`383,403` vs `384,000` filter updates on `8 s`), squares DTW deltas in `float32`, omits the positive-peak guard, and aborts (`SIGABRT`) on clips shorter than `~90 ms` ([google/zimtohrli#221](https://github.com/google/zimtohrli/issues/221)).
- **Co-adaptation breakage (`MEASURED` score/conformance drops; co-adaptation mechanism `INFERRED`):** When a model's numerical parameters were fitted *around* a quirky upstream algorithm (forward-greedy DTW in Zimtohrli, or McGill `PQevalAudio-v1r0`'s non-conforming PEAQ features in the April 2020 2f-model), "fixing" the algorithm without jointly refitting the parameters degrades held-out listener correlation on `EARS-EMO-OpenACE` (`MEASURED`) or drops McGill ITU Basic conformance from `1/16` to `0/16` (`MEASURED`).

### Separating non-metric perceptual properties from genuine defects

A parallel source of confusion is treating perceptual models as mathematical metrics. Neither Alakuijala et al. nor Kastner & Herre claim that their scores satisfy the metric axioms (`OBSERVED`). In psychoacoustics, perceptual dissimilarity models are **premetrics or divergences at best**:

- **Directional asymmetry** is expected because auditory masking and disturbance weighting are anchored to the reference signal.
- **Zero dissimilarity on distinct small perturbations** is compatible with a just-noticeable difference (JND) threshold (for example, a $2^{-21}$ impulse scored `0.0` in Zimtohrli; a `1`-count PCM16 perturbation at `≈ -90.31 dBFS` scored `100.0` both ways in the 2f-model—audibility `UNMEASURED`).
- **Triangle-inequality violations** occur in thresholded perceptual relations (Luce semiorders; Tversky 1977) and are observed numerically in both models (`0.05624 > 0.01856` on EARS speech in Zimtohrli; `14.54 > 4.95 + 4.07` on active clips in `torch2fmodel`).
- **Non-monotonicity in time-domain MSE** is expected: halving every sample error reduced MSE by `75%` on a `1 s` generated pair yet raised Zimtohrli dissimilarity from `0.00347` to `0.01246` and lowered `torch2fmodel 0.9.0` quality from `52.66` to `43.46` (`MEASURED`; listener preference `UNMEASURED`).

We still document these non-metric behaviors as **practitioner guardrails** because machine-learning pipelines routinely plug perceptual scores into training losses, nearest-neighbor indices, or symmetry-assuming benchmarks. Crucially, we separate them from **genuine algorithmic and premetric defects**—such as `Zimtohrli::Distance(∅, ∅) = 1.0`, forward-greedy frame skipping of a 25%-FS late impulse (`0.0` dissimilarity), alignment tie-breaking ranking cycles, McGill `PQevalAudio.m:140` zero-padding unequal-length pairs, and the `2,044`-sample block stride (`2,043`-sample jump)—and govern every remediation under a strict **Class A / Class B / Class C** taxonomy (detailed in Section 8.3).

---

## 3. Clean-Room PyTorch Reproduction & Unified `1.0` API

Both `torchzimtohrli` and `torch2fmodel` are clean-room native PyTorch implementations under Apache-2.0 with explicit third-party numerical notices, requiring neither Google's C++ toolchain nor MATLAB/GNU Octave at runtime (`OBSERVED`).

### Eliminating silent argument-order swaps

Prior to `1.0`, both packages mixed PyTorch/TorchMetrics prediction-first entry points (`zimtohrli(preds, target)`, `two_f_model(preds, target)`) with DSP reference-first entry points (`distance(reference, estimate)`, `score(reference, test)`) in the same top-level namespace. Because both models are asymmetric, silent argument swaps materially alter results (`MEASURED`):

- Swapping a `5,640`-sample pair shifts Google Zimtohrli from `0.01363` to `0.00958` via axial tie-breaking.
- Swapping a `5,120`-sample pair shifts `100 - S` in the 2f-model from `35.83` to `17.27` via reference-anchored masking.

Beginning with `1.0`, **every positional tensor entry point across both packages strictly follows PyTorch/TorchMetrics `(preds, target)` order** (degraded/estimate first, clean reference second, time on the last axis `[..., T]`, optional `channel_dim=-2` for stereo `[B, 2, T]`). For DSP workflows that prefer explicit reference/degraded naming, each package provides a **strictly keyword-only `*_details(*, reference, degraded, ...)` helper** that rejects positional arguments with `TypeError` (`OBSERVED`).

### Unified `1.0` public API surface

#### `torchzimtohrli` (`torchzimtohrli.__all__` = 5 symbols + lazy `__version__`)

| Symbol | Kind | Contract (`OBSERVED`) |
| --- | --- | --- |
| `zimtohrli(preds, target, fs=48_000, *, channel_dim=None, channel_reduction="mean", backend="auto")` | Function | Full-reference psychoacoustic dissimilarity score (`1 - NSIM`, `higher_is_better=False`; lower indicates closer perceptual match). Strict `(preds, target)` order. |
| `zimtohrli_details(*, reference, degraded, fs=48_000, channel_dim=None, channel_reduction="mean", backend="auto")` | Function | Keyword-only diagnostic helper returning `ZimtohrliDetails`; rejects positional arguments with `TypeError`. |
| `ZimtohrliDetails` | `NamedTuple` | Fields: `(distance, mos, channel_distances, sample_rate)`. |
| `zimtohrli_to_mos(distance)` | Function | Maps non-negative Zimtohrli dissimilarity (`Tensor` or `float`) to Google's approximate 1–5 MOS curve from pinned `cpp/zimt/mos.h` (`bca3c9cd`). |
| `Zimtohrli(fs=48_000, *, channel_dim=None, channel_reduction="mean", backend="auto", **kwargs)` | `torchmetrics.Metric` | Stateful metric (`higher_is_better=False`, `is_differentiable=True`, `full_state_update=False`); lazily imported via optional `torchzimtohrli[metrics]`. |

#### `torch2fmodel` (`torch2fmodel.__all__` = 4 symbols + lazy `__version__`)

| Symbol | Kind | Contract (`OBSERVED`) |
| --- | --- | --- |
| `two_f_model(preds, target, fs=48_000, *, channel_dim=None, chunk_frames=16)` | Function | Full-reference perceptual quality score in `[0, 100]` (`higher_is_better=True`). Strict `(preds, target)` order. |
| `two_f_model_details(*, reference, degraded, fs=48_000, channel_dim=None, chunk_frames=16)` | Function | Keyword-only diagnostic helper returning `TwoFModelDetails`; rejects positional arguments with `TypeError`. |
| `TwoFModelDetails` | `NamedTuple` | Fields: `(raw, clipped, avg_mod_diff_1b, adb_b, active_frames, has_active_reference)`. |
| `TwoFModel(fs=48_000, *, channel_dim=None, chunk_frames=16, **kwargs)` | `torchmetrics.Metric` | Stateful metric (`higher_is_better=True`, `is_differentiable=True`, `full_state_update=False`); lazily imported via optional `torch2fmodel[metrics]`. |

To prevent silent-reference clips from silently inflating 2f-model averages (`raw ≈ 118.530892825`, `clipped = 100.0` when zero frames are retained), `two_f_model_details` exposes `active_frames` (`int64`) and `has_active_reference` (`bool`) directly alongside canonical scores (`OBSERVED`).

### SemVer & reference-tolerance contract

Both packages define **API + reference-tolerance Semantic Versioning** across `1.x`, explicitly **not** cross-release bitwise floating-point invariance (`OBSERVED`):

- **Pinned canonical defaults:** `google_bca3c9cd` for `torchzimtohrli` (anchored to `verifyzimtohrli` numerical budgets) and `mcgill_v1r0_audiolabs2020` for `torch2fmodel` (`AvgModDiff1B ≤ 1e-8`, `ADBB ≤ 1e-9`, `raw` and `clipped ≤ 4e-8` on canonical PCM-equivalent operands; exact 3-decimal agreement on all `182` SASSEC targets).
- **Strict fail-closed `[-1, 1]` binary32 boundary contract (`MEASURED` on `torchzimtohrli==0.9.2` and `torch2fmodel==0.9.3`):** Both `torchzimtohrli==0.9.2` and `torch2fmodel==0.9.3` accepted `8/8` valid boundary values (`±1.0`, `±0.0`, `±2^-149`, `1 - 2^-24`, `32767/32768`) and rejected `5/5` out-of-range or non-finite values (`±(1 + 2^-23)`, `NaN`, `±Inf`) with `ValueError`. `torch2fmodel==0.9.3` additionally satisfies same-sign saturation identities `two_f_model(+1.0, +1.0) = two_f_model(-1.0, -1.0) = 100.0`.
- **Major (`2.0.0`) vs Minor/Patch (`1.Y.Z`):** Changing `__all__`, argument ordering, return fields, validation contracts, or the canonical reference profile requires `2.0.0`. Compiler, PyTorch, BLAS/FFT, or kernel updates that stay within documented reference tolerances remain `1.x` and document any numerical shift in GitHub Release notes.

### Widened installation floors & `139–206×` faster lazy imports

| Improvement | `torchzimtohrli` | `torch2fmodel` | Verification (`MEASURED`) |
| --- | --- | --- | --- |
| **Widened version floors** | `Python >=3.11,<3.16`, `torch>=2.4.0`, optional `torchmetrics>=1.9` | `Python >=3.11`, `torch>=2.8`, optional `torchmetrics>=1.7` | `torchzimtohrli`: `863` passed across Python `3.11.18` × Torch `2.4.0`, `2.5.1`, `2.6.0`, `2.8.0+cpu` ([torchzimtohrli#336](https://github.com/turian/torchzimtohrli/pull/336)). `torch2fmodel`: full `unittest` suite on Python `3.11.14` + Torch `2.8.0+cpu` + TorchMetrics `1.7.0` ([torch2fmodel#460](https://github.com/turian/torch2fmodel/pull/460)), plus Linux x86-64/arm64, macOS arm64, and Windows x86-64 smoke CI. |
| **Lazy `@torch.compiler.disable` warm import (`139–206×`)** | `1033.52 ms → 5.01 ms` (**`206.3×`** faster, PyTorch `2.14.1+cpu`) | `852.31 ms → 5.78 ms` (**`147.5×`** faster, PyTorch `2.13.0+cpu`); `956.51 ms → 6.87 ms` (**`139.2×`** faster, PyTorch `2.15.0+cpu`) | `5` fresh subprocesses per revision on Modal CPU (Python `3.13.18`); `torch._dynamo` loaded drops `5/5 → 0/5`, `warnings.filters` untouched, and `torch.compile(..., fullgraph=True)` still fails closed naming every entry point ([torchzimtohrli#334](https://github.com/turian/torchzimtohrli/pull/334), [torch2fmodel#458](https://github.com/turian/torch2fmodel/pull/458)). |
| **Arithmetic & multi-GPU parity hardening** | `_exp_f32` (`float64` exp fixes `128 ULP` offset-119 CUDA cancellation, [torchzimtohrli#297](https://github.com/turian/torchzimtohrli/pull/297)); `_nsim._sqrt` (`float64` sqrt fixes `17.4%` CPU MKL-VML `±1 ULP` divergence, [torchzimtohrli#307](https://github.com/turian/torchzimtohrli/pull/307)). | `_safe_ldexp` works around PyTorch `2.13.0`–`2.15.0` `_ldexp_int_exponent` missing CUDA device guard ([pytorch/pytorch#210150](https://github.com/pytorch/pytorch/issues/210150), [torch2fmodel#441](https://github.com/turian/torch2fmodel/pull/441)); bounded `[-4*eps, 0)` non-RNE detection roundoff guard ([torch2fmodel#408](https://github.com/turian/torch2fmodel/pull/408)). | `0 ULP` parity restored across CPU and NVIDIA L4/multi-GPU CUDA; `10/10` Verrou `random` and `1/1` `upward` crashes eliminated while preserving `0 ULP` RNE forward, VJP, and HVP parity. |

---

## 4. Case Study I — Zimtohrli: Forward-Greedy DTW Suboptimality, Co-Adaptation Hypothesis, *JASA Express Letters* (Oct 2026) Audit, `_TrailingSum` Cancellation, and Resonator Subnormal Limit Cycle

### 4.1 Forward-greedy DTW suboptimality and the Sakoe-Chiba refutation

In pinned Google C++ `google/zimtohrli@bca3c9cd` ([`cpp/zimt/zimtohrli.cc:567-618`](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L567-L618); tracked upstream in [google/zimtohrli#223](https://github.com/google/zimtohrli/issues/223)), `DTW` fills the cumulative dynamic-programming cost table forward from `(0, 0)` with diagonal discount `kMul00 = 0.90394786214451761`, and then walks **forward greedily** from `(0, 0)` to the minimum-cost neighbor among `{(i+1, j+1), (i+1, j), (i, j+1)}` until either axis reaches its last frame (`OBSERVED`).

- **Constructive Lean 4 proofs (`OBSERVED`):** In [`VerifyZimtohrli.lean`](../../VerifyZimtohrli.lean) (checked independently against [`Challenge.lean`](../../Challenge.lean) via `VerifyZimtohrli.forward_walk_incomplete_and_suboptimal`), we prove both that for all `0 < diagWeight ≤ axialWeight` on a `3 × 3` matrix the forward walk stops early at `(1, 2) ≠ (2, 2)`, and that for all `0 < diagWeight ≤ axialWeight < 2 * diagWeight` on a `4 × 4` matrix **both** walks reach `(3, 3)` yet forward-greedy takes a strictly suboptimal detour with cost `3 * axialWeight > 2 * diagWeight = dp(3, 3)`.
- **Synthetic and real-audio reachability (`MEASURED`):**
  - On deterministic 12-frame (`6,768`-sample) waveforms ([`tests/dtw_forward_walk.rs`](../../tests/dtw_forward_walk.rs)), `two_burst_detour_12f` stops early at `(7, 11)` vs backward `(11, 11)`, incurs higher DTW cost (`75.056` vs `67.837`), and *lowers* distance from backward `0.011889` (`0x3c42cb80`) to forward `0.005558` (`0x3bb62180`); `suboptimal_same_endpoint_12f` reaches `(11, 11)` in 14 vs 13 steps (cost `73.458` vs `60.811`) and raises distance from backward `0.004973` (`0x3ba2f800`) to forward `0.009105` (`0x3c152e40`). On both witnesses, `torchzimtohrli` matches `bca3c9cd` forward walk to `0 ULP`.
  - On permissive FSD50K (`133` clips `1–6 s`, `399` constructed pairs): `133/133` diverge and stop early under `60 ms` onset shift (up to `6.86×` distance shift on clip `17012`), `133/133` diverge and stop early under `2%` tempo speedup, and `130/133` diverge and incur strictly higher DTW cost under a `50 ms` mid-clip silence dropout with zero time shift—of which `117` reach `(N - 1, M - 1)` (up to `3.73×` distance / `5.44×` cost on clip `16152`) and **`13` stop early** by up to `236` frames / `2,773 ms` (including `59` frames / `693.25 ms` omitted with `12.21×` cost on clip `1910`).
  - On `ODAQ v1 + BSU` (`210` stereo trials / `420` channels): `405/420` channels (`96.4%`, `203/210` trials) take a different path, `190/420` (`45.2%`) terminate strictly before `(N - 1, M - 1)` omitting up to `628` frames (`7.38 s`), and `405/420` incur strictly higher DTW path cost (worst stereo RMS shift `|Δ| = 0.022673` on `PE_39_clapping/LP35.wav`).

#### Five-way decomposition of the correlation-drop paradox (`MEASURED`)

Switching directly from forward-greedy DTW to standard optimal backward DTW without refitting parameters **drops** ODAQ MUSHRA `|ρ|` from `0.836879` to `0.821149` (`-0.015730`). To isolate whether that drop comes from endpoint truncation, optimal-path over-warping, or co-adaptation, we evaluated five alignment variants (plus a `w = 0` pure-diagonal control) on identical frozen `torchzimtohrli==0.9.2` scaled spectrograms across both ODAQ (exposed to upstream tuning; `210` all trials / `150` non-anchor coded items; `K = 22` source-clustered bootstrap `B = 10,000`) and strictly held-out `mcernak/EARS-EMO-OpenACE` (`144` non-anchor trials, `K = 36` references, `48 kHz` mono `PCM_24`, `6.00 s` equal-length pairs; Modal NVIDIA L4 + `8` vCPU, `ap-7Eoh3gyLqeqwUgpvmvxn63`):

##### ODAQ (`210` all trials vs `150` non-anchor coded items, `MEASURED`)

Entries marked `*` reflect unconstrained cubic-tail extrapolation in LORO when the single highest-distance reference is held out; in-sample monotonic cubic `r_in` is shown in parentheses.

| Variant | Path / cost (`388` unique ch) | ODAQ-all `\|ρ\|` (`Δ` [95% CI]) | Within-trial `\|ρ\|` | Raw `\|r\|` (`Δ`) | LORO `r` / RMSE (`r_in`) | Non-anchor `\|ρ\|` (`Δ` [95% CI]) | Non-anchor `\|τ_b\|` (`Δ` [95% CI]) |
| --- | ---: | --- | ---: | --- | --- | --- | --- |
| **(1) Forward-greedy (`bca3c9cd`)** | `503,219` / `3.161M` | `0.836879` (base) | `0.857143` | `0.696882` (base) | `0.7422` / `16.14` (`0.8129`) | `0.767569` (base) | `0.589915` (base) |
| **(2) Greedy forced to edge** | `504,125` / `3.179M` | `0.836939` (`+0.000060` `[0.0000, +0.0003]`) | `0.857143` | `0.696318` (`-0.000564`) | `0.7406` / `16.21` (`0.8131`) | `0.767569` (`+0.000000` `[0, 0]`) | `0.589915` (`+0.000000` `[0, 0]`) |
| **(3) Opt bwd → greedy end** | `403,048` / `2.032M` | `0.821454` (`-0.015425` `[-0.0314, +0.0110]`) | `0.851190` | `0.625886` (`-0.070996`) | `0.7277` / `16.26` (`0.7770`) | `0.776149` (`+0.008580` `[-0.0021, +0.0311]`) | `0.604949` (`+0.015034` `[+0.0012, +0.0363]`) |
| **(4) Opt bwd → `(M-1,N-1)`** | `403,080` / `2.039M` | `0.821149` (`-0.015730` `[-0.0321, +0.0105]`) | `0.851190` | `0.631239` (`-0.065643`) | `0.7496` / `15.57` (`0.7822`) | `0.775808` (`+0.008239` `[-0.0023, +0.0303]`) | `0.604591` (`+0.014676` `[+0.0007, +0.0357]`) |
| **(5) Sakoe-Chiba `w = 0` (diag)** | `402,024` / `2.048M` | `0.788662` (`-0.048218` `[-0.0897, -0.0196]`) | `0.786905` | `0.693404` (`-0.003478`) | `0.7010` / `17.17` (`0.7773`) | `0.723608` (`-0.043961` `[-0.1233, -0.0099]`) | `0.557161` (`-0.032753` `[-0.0949, -0.0015]`) |
| **(5) Sakoe-Chiba `w = 1` (`12 ms`)** | `402,673` / `2.040M` | `0.821463` (`-0.015416` `[-0.0316, +0.0109]`) | `0.852381` | `0.684881` (`-0.012001`) | `0.4406*` / `35.41*` (`0.7982`) | `0.775505` (`+0.007936` `[-0.0029, +0.0302]`) | `0.603875` (`+0.013960` `[+0.0003, +0.0352]`) |
| **(5) Sakoe-Chiba `w = 4` (`47 ms`)** | `403,008` / `2.039M` | `0.821113` (`-0.015766` `[-0.0321, +0.0104]`) | `0.851190` | `0.640864` (`-0.056018`) | `0.6850*` / `17.94*` (`0.7832`) | `0.775758` (`+0.008189` `[-0.0023, +0.0302]`) | `0.604412` (`+0.014497` `[+0.0004, +0.0353]`) |
| **(5) Sakoe-Chiba `w = 16` (`188 ms`)** | `403,080` / `2.039M` | `0.821149` (`-0.015730` `[-0.0321, +0.0105]`) | `0.851190` | `0.631239` (`-0.065643`) | `0.7496` / `15.57` (`0.7822`) | `0.775808` (`+0.008239` `[-0.0023, +0.0303]`) | `0.604591` (`+0.014676` `[+0.0007, +0.0357]`) |

##### Held-out `mcernak/EARS-EMO-OpenACE` (`144` rated trials, zero anchors, `MEASURED`)

| Variant | Path / cost (`144` ch) | Global `\|ρ\|` (`Δ` [95% CI]) | Within-trial `\|ρ\|` (`Δ`) | Global `\|τ_b\|` (`Δ` [95% CI]) | Raw `\|r\|` (`Δ` [95% CI]) | LORO P.1401 `r` (`Δ` [95% CI]) | LORO RMSE (`Δ` [95% CI]) |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| **(1) Forward-greedy (`bca3c9cd`)** | `89,352` / `324.6k` | `0.743688` (base) | `0.700000` (base) | `0.521541` (base) | `0.784993` (base) | `0.784498` (base) | `14.597` (base) |
| **(2) Greedy forced to edge** | `89,376` / `324.7k` | `0.743700` (`+0.000012` `[-0.0007, +0.0008]`) | `0.700000` (`+0.000000`) | `0.521541` (`+0.000000` `[-0.0010, +0.0012]`) | `0.785169` (`+0.000175` `[+0.00001, +0.00035]`) | `0.784731` (`+0.000233` `[+0.00001, +0.00047]`) | `14.590` (`-0.007` `[-0.014, -0.001]`) |
| **(3) Opt bwd → greedy end** | `73,604` / `254.8k` | `0.721138` (`-0.022551` `[-0.0538, +0.0061]`) | `0.688889` (`-0.011111`) | `0.503667` (`-0.017874` `[-0.0538, +0.0145]`) | `0.757049` (`-0.027944` `[-0.0505, -0.0049]`) | `0.753872` (`-0.030625` `[-0.0589, -0.0015]`) | `15.474` (`+0.877` `[+0.077, +1.751]`) |
| **(4) Opt bwd → `(M-1,N-1)`** | `73,605` / `254.8k` | `0.720993` (`-0.022695` `[-0.0540, +0.0060]`) | `0.688889` (`-0.011111`) | `0.503278` (`-0.018262` `[-0.0544, +0.0143]`) | `0.756850` (`-0.028144` `[-0.0507, -0.0050]`) | `0.753737` (`-0.030761` `[-0.0591, -0.0015]`) | `15.478` (`+0.881` `[+0.078, +1.758]`) |
| **(5) Sakoe-Chiba `w = 0` (diag)** | `73,584` / `254.8k` | `0.719446` (`-0.024243` `[-0.0556, +0.0045]`) | `0.683333` (`-0.016667`) | `0.501919` (`-0.019622` `[-0.0560, +0.0130]`) | `0.756055` (`-0.028938` `[-0.0527, -0.0045]`) | `0.753144` (`-0.031354` `[-0.0604, -0.0010]`) | `15.494` (`+0.897` `[+0.068, +1.798]`) |
| **(5) Sakoe-Chiba `w ∈ {1,2,4,8,16}`** | `73,605` / `254.8k` | **identical to (4)** | **identical to (4)** | **identical to (4)** | **identical to (4)** | **identical to (4)** | **identical to (4)** |

Three mechanistic conclusions follow:

1. **Truncation explains `~0%`; path selection explains `~100%` (`MEASURED`).** Forcing forward-greedy to finish along the boundary **(2)** changes `|ρ|` by `+0.000060` (ODAQ-all) and `+0.000012` (EARS), whereas optimal backward traceback to the *same* greedy endpoint **(3)** reproduces `98.1%` of ODAQ-all's `|ρ|` drop and `99.4%` of EARS's `|ρ|` drop.
2. **Sakoe-Chiba refutation (`MEASURED`).** Optimal backward DTW does *not* over-warp: on `EARS-EMO-OpenACE`, `w = 1..16` are `100%` identical to unconstrained backward DTW (**`21`** excess cells above pure diagonal across `144` clips), whereas forward-greedy takes **`15,768`** excess cells (`~750×` more; `101,195` vs `1,056` = `~96×` on ODAQ), `+21.4%` to `+25%` more total steps, and `+27.4%` to `+55.1%` higher DTW cost.
3. **Co-adaptation hypothesis (`INFERRED`; joint refit `UNMEASURED`).** Forward-greedy's repeated-frame axial detours act as an accidental distortion amplifier. While removing ODAQ's low-pass anchors reverses ODAQ's non-anchor rank delta (`|ρ| +0.0082`, `|τ_b| +0.0147` `[+0.0007, +0.0357]`), held-out anchor-free `EARS-EMO-OpenACE` drops consistently across every metric (linear raw `|r|` and LORO P.1401 `r` / RMSE CIs exclude zero), supporting keeping forward-greedy as the canonical default profile (`google_bca3c9cd`) unless parameters are jointly refitted (`UNMEASURED`).

### 4.2 Blind audit of *JASA Express Letters* 6(10), 105205 (Oct 2026)

A read-only auditor inspected Crossref metadata and search-indexed passages of the peer-reviewed journal article ([`doi:10.1121/10.0046909`](https://doi.org/10.1121/10.0046909), published online `2026-10-27`, `PMID: 42937451`, CC BY 4.0) strictly before inspecting source code, traces, or our frozen `arXiv:2509.26133v1` specification (`OBSERVED`). Direct HTTP download of the Version-of-Record (VoR) PDF returned `HTTP/2 403` (`cf-mitigated: challenge`, Cloudflare); per policy no anti-bot workaround was attempted, leaving full MathML display equations (Eqs. 3–4) `UNMEASURED`.

| Component | *JASA Express Letters* (Oct 2026) (`OBSERVED` from indexed text) | Pinned C++ `google/zimtohrli@bca3c9cd` (`OBSERVED`) | Status & formal claims |
| --- | --- | --- | --- |
| **Nonlinear 2nd-order resonator (Sec. 3.1, Eqs. 3–4)** | Sliding `32`-sample window + cubic term (`kappa = -0.3`) + soft saturation (`s = 0.8`), underdamped (`f_0 ≈ 500 Hz`, `Q ≈ 1.2`, stated `\|mu_0\| + \|mu_1\| < 1` in mathematical tension with standard direct-form `\|a_1\| ≈ 1.94 > 1`); Sec. 4.2 ablation reports mean `+0.0033` Spearman (`+1.33%` on `NISQA-TEST-P501`) | Linear 2nd-order `Resonator::Update` ([`zimtohrli.h:67-81`](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L67-L81), confirmed in [google/zimtohrli#218](https://github.com/google/zimtohrli/issues/218)) | `UNMEASURED` pending human VoR PDF download |
| **Level normalization (Sec. 3.3)** | `82%` partial linear gap contraction preserving strict peak order (`0.18 \|a - b\|` gap) | `RescaleToMatchEnergy` (`cora + corb = 0.5828 + 0.6310 > 1`) strictly **reverses** unequal positive peaks (`(H/L)^-0.21385`) | `OBSERVED` / `MEASURED` — Lean `level_norm_contraction_vs_reversal` + [`tests/jasa_claims.rs`](../../tests/jasa_claims.rs) |
| **DTW local frame cost (Sec. 3.3)** | Described as `L_p` distance with `p = 0.323` and diagonal discount `mu_00 = 0.904` | `delta_norm` computes `‖a_i - b_j‖_2^(2p)` (`2p ≈ 0.64528`, concave power of Euclidean norm) with `kMul00 = 0.90394786214451761` | `OBSERVED` / `MEASURED` — 4-way norm separation & `p` vs `2p` distinctness in Lean + Rust |
| **Modified NSIM patch & clamp (Sec. 3.3)** | Default **`5 × 5`** patch; structural term clamped at `C_8 = 0.633`, raised to `P_1 = 0.258` (non-differentiable kink at `s = C_8`) | Default **`8 × 5`** patch with matching clamp/power | `OBSERVED` / `MEASURED` — patch support observability & clamp kink in Lean + Rust |

### 4.3 `_TrailingSum` prefix-sum cancellation, resonator subnormal limit cycle, and out-of-range OOM cliff

- **Shared `float32` prefix-sum cancellation (`WindowMean` / `_TrailingSum`, `MEASURED`, Class B):** Running `float32` prefix-sum subtraction in `cpp/zimt/zimtohrli.h:395-481` lets expired spikes corrupt later quiet windows (`var_a` drift `0.75–3.00`, `128/128` causally disconnected cells corrupted, up to `0.08396` distance drift on stage spikes). Even on valid `17 s` (`816,000`-sample) `[-1, 1]` waveforms, prefix sums grow to `~3.22e5`, yielding `1.85e-2` peak `var_a` drift and shifting final distance by up to **`4.77e-7`** (`8` ULP, `5×` relative on a `0.5 s` burst + `16.5 s` quiet tail) vs `float64` or direct `float32` active-window sums. `torchzimtohrli` intentionally mirrors `_TrailingSum` in forward for `0 ULP` Google parity while keeping `backward` and `jvp` strictly local via `_window_sum` ([torchzimtohrli#337](https://github.com/turian/torchzimtohrli/pull/337)).
- **Resonator `binary32` subnormal limit cycle & Intel Xeon slowdown (`MEASURED`, [`docs/reference-bugs.md`](../reference-bugs.md#binary32-ear-drum-resonator-subnormal-limit-cycle), [`tests/resonator_subnormal.rs`](../../tests/resonator_subnormal.rs), [torchzimtohrli `docs/filterbank.md`](https://github.com/turian/torchzimtohrli/blob/main/docs/filterbank.md#subnormal-decay-on-intel-cpus)):** On a `48,000`-sample unit impulse followed by digital silence, the ear-drum recurrence (`MUL0 = 0x3f78_5e2d`, `MUL1 = 0xbcb4_fca2`, `RESONATOR_0 = 0xbbf9_d8ad`) enters binary32 subnormals at zero-based sample `5,086`, produces **`42,592 / 48,000` (`88.733%`)** subnormal drive samples, and locks at sample **`6,319`** into a permanent **44-sample binary32 subnormal limit cycle** (`acc0 ∈ [-16, +16] · 2^-149`, `acc1 ∈ [-108, +112] · 2^-149`), continuously injecting subnormals into all `128` rotator bands. On Intel Xeon CPUs without flush-to-zero, hardware microcode assists slowed `frame_energy` and scoring by up to **`~4.1×`** relative to white noise (`2.1×–4.1×` in filterbank microbenchmarks; `4.07×–4.12×` on GitHub Actions; `2.57×` on Modal x86-64 CPU), whereas AMD EPYC (`1.00×–1.01×`), Apple arm64 (`0.86×–0.99×`), and NVIDIA L4 CUDA (`0.99×` fused, `1.01×` eager) showed no slowdown. A planted flush-to-zero (FTZ) negative control preserves bit-identical states for every sample `< 5,086`, yields `0` subnormal drives, and freezes into a period-1 non-subnormal fixed point below `2^-126 / |MUL1|`. Because `_perceptual._NOISE` has a minimum floor of `744,465.62` (ULP `0.0625`, `> 10^36×` above subnormals), caller-side `torch.set_flush_denormal(True)` restores `1.00×–1.01×` runtime with `0 ULP` score change on measured unit-impulse, white-noise, and ambient-state batches without mutating ambient process state inside the library.
- **Out-of-range amplitudes, exact C++ OOM cliff, and `±32768` hazard (`MEASURED`, Class A):**
  - Across `10` adversarial `±1.0` stereo pairs (`8 s` and `17 s`), pinned `google/zimtohrli@bca3c9cd` returned finite distances (`10/10`) matching `torchzimtohrli==0.9.2` within `≤ 1` ULP (`0.0` on `9/10`, `5.9605e-8` on `17 s` sine); across `80/80` overshoot-clipped pairs, `torchzimtohrli==0.9.2` matched `Pyohrli(clip(raw))` within `≤ 2` ULP (`≤ 1.19e-7`).
  - Bisecting out-of-range finite inputs (`1 s` mono `48 kHz`, `RLIMIT_AS = 4 GiB`) locates the exact `std::bad_alloc` OOM cliff—triggered when overflow in `IncrementAndAccumulateRotators` feeds `+Inf`/`NaN` into `DTW`'s strict `< DBL_MAX` loop—at **`3.803042×10^12`** (`2^41.7903`, `sine_1khz` `both_scaled`) through **`8.069231×10^12`** (`2^42.8756`, `est_only_scaled`).
  - Unnormalized `int16`-as-`float32` (`±32768.0`) stays finite yet silently corrupts `Pyohrli` scores vs normalized `[-1, 1]` by up to **`0.013947`** (`est_only`) / **`0.011485`** (`both_scaled`), and diverges vs hard-clipped `[-1, 1]` by up to **`86.3%`** (`est_only`) / **`435.4%`** (`both_scaled`). Conversely, silent clipping distorts mild `1.01×` gain overshoot by up to **`94.5%`** relative (`|raw − clip| / clip`), supporting `torchzimtohrli`'s strict fail-closed `ValueError` outside `[-1, 1]`.

---

## 5. Case Study II — The 2f-Model (PEAQ Basic): Official 16-Item ITU-R BS.1387-1/2 Conformance, `PQCB.m` Table 6 Discrepancies, and Corroboration of AudioLabs' April 2020 Recalibration

### 5.1 Official 16-item ITU-R BS.1387-1 / BS.1387-2 conformance (`OBSERVED` / `MEASURED`)

All `16` official ITU-R BS.1387 PEAQ conformance pairs (`32` stereo `48 kHz` 16-bit PCM WAV files) and primary standard texts are publicly accessible from ITU without an access gate (`OBSERVED`; `COPYRIGHT_1.RTF` prohibits redistribution, so no audio is committed). Despite BS.1387-1's `.zip` archive actually being a RAR container (`Rar!`), all **`32/32`** WAV files are SHA-256 byte-identical between BS.1387-1 (`2001`) and BS.1387-2 (`2023`; `2026` editorial amendment), and Table 6 (`109` Basic critical bands) has **`0/109`** differences (`OBSERVED`).

Under ITU-R BS.1387 §7.4 (Table 22), Basic conformance requires `|DI - DI_ref| < 0.02` on all `16` items at `92 dB SPL`:

| Implementation / arm | Status | Passed (`\|ΔDI\| < 0.02`) | Passing item(s) | Max `\|ΔDI\|` (item) | Median `\|ΔDI\|` | Key notes |
| --- | --- | ---: | --- | ---: | ---: | --- |
| **Pinned McGill MATLAB `PQevalAudio-v1r0`** (canonical `PQCB.m`, Octave `8.4.0`, 1-thr) | `MEASURED` | **`1 / 16`** | `gcodcla.wav` (`+0.0183`) | `2.0544` (`ncodsfe.wav`) | `0.0804` | `max \|ΔODG\| = 0.8893`; `ClipMOV = 1` changes `0/16` items |
| **McGill MATLAB `PQevalAudio-v1r0`** (3 band edges or all 4 Table 6 typos fixed) | `MEASURED` | **`0 / 16`** | — | `2.0545` (`ncodsfe.wav`) | `0.0800` | `gcodcla.wav` shifts `+0.0183 → +0.0221`; 3-edge shifts `DI` by up to `0.01970` (`lcodpip.wav`) |
| **Pinned McGill C `AFsp-v9r0`** | `MEASURED` | **`1 / 16`** | `mcodcla.wav` (`-0.0180`) | `2.1590` (`ncodsfe.wav`) | — | Matches MATLAB `v1r0` on `ADBB`/`AvgModDiff1B` to `5–6` sig. digits; `EHSB` `~2×` higher |
| **Published `GstPEAQ` Basic** (`HSU-ANT/gstpeaq` XML) | `OBSERVED` (not re-executed) | `2 / 16` | `acodsna.wav`, `gcodcla.wav` | `0.762` (`lcodpip.wav`) | — | Agrees with McGill 3-edge within `0.0002–0.0089` DI on `10/16`; `3/16` (`acodsna` `-0.845`, `bcodtri` `-1.133`, `ncodsfe` `-2.020`) separate both McGill builds from ITU/`GstPEAQ` |

Across all `16` official ITU conformance items (`MEASURED`), `torch2fmodel 0.9.3` reproduces pinned McGill `PQevalAudio-v1r0` within **`2.220 × 10⁻¹⁶` CPU / `4.441 × 10⁻¹⁶` L4 GPU** on `ADBB`, **`1.421 × 10⁻¹⁴` CPU** on canonical (**`≤ 2.487 × 10⁻¹⁴`** CPU across all four `PQCB` arms—canonical, 3-edge, 4-fix, `fc100`-only—and **`≤ 3.020 × 10⁻¹⁴`** L4 GPU) on `AvgModDiff1B`, and **`≤ 2.842 × 10⁻¹⁴`** on both raw and clipped `2f` (with `0.0` scalar-vs-batch difference on CPU).

### 5.2 The four `PQCB.m` Table 6 discrepancies (including `fc[100]`) and SASSEC sensitivity

Comparing McGill `PQevalAudio-v1r0` `CB/PQCB.m` (and `AFsp-v9r0` `CB/PQCB.h`, mirrored in `torch2fmodel/_basic_bands.py`) bit-for-bit against all `327` entries of ITU-R BS.1387-1/2 Table 6 exposes **four** hardcoded transcription typos (`OBSERVED` / `MEASURED`, locked with `18` planted negative controls in `verify2fmodel` `verification/constant_tables.rs`):

| Zero-based entry | McGill `PQCB.m` / `PQCB.h` | ITU-R BS.1387-1/2 Table 6 | `ITU − McGill` | Analytical `650·sinh(z/7)` | Structural effect |
| --- | ---: | ---: | ---: | ---: | --- |
| **`fu[28]`** (band 28 upper) | `933.113 Hz` | `933.119 Hz` | `+0.006 Hz` | `933.119 Hz` | `0.006 Hz` gap before `fl[29]` (FFT bin `40` sum `< 1`) |
| **`fl[66]`** (band 66 lower) | `3853.817 Hz` | `3853.348 Hz` | `-0.469 Hz` | `3853.347 Hz` | `0.469 Hz` gap after `fu[65]` (FFT bin `164` sum `< 1`) |
| **`fu[70]`** (band 70 upper) | `4643.482 Hz` | `4616.482 Hz` | `-27.000 Hz` | `4616.481 Hz` | `27.000 Hz` overlap into band `71` (FFT bin `198` double-counted at `0.621898666667` vs `0`) |
| **`fc[100]`** (band 100 center) | `13294.850 Hz` | `13296.850 Hz` | `+2.000 Hz` | `13296.848 Hz` | Preserves contiguity & `band_weights`; shifts band-100 `internal_noise`, `upper_base`, spreading `normalization`, temporal retentions, and `noise_weight` |

- **Impact on the `16` ITU items (`MEASURED`):** Fixing `fc[100]` alone shifts `DI` by at most `1.003 × 10⁻⁷`, `ADBB` by `8.457 × 10⁻⁹`, `AvgModDiff1B` by `4.808 × 10⁻⁷`, and `2f` by **`2.947 × 10⁻⁷`**—six orders of magnitude smaller for `2f` (`~5.3` orders for `DI`) than fixing the three band-edge typos (`DI ≤ 0.01970` = `98.5%` of the `±0.02` budget; `2f ≤ 0.3327` clipped on `fcodtr1.wav` / `0.9016` raw on `lcodpip.wav`).
- **Ranking sensitivity on all `182` SASSEC pairs (`MEASURED`):**

| Arm (vs canonical McGill `PQCB.m`) | Changed pairs (`clipped`) | Max `\|Δ clipped\|` | Mean / median `\|Δ\|` (`168` non-id) | Within-ref flips (`1,092` pairs) | Global flips (`16,471` pairs) | Tightest margin (`wdrums_inst_sim_3` `Algo1` vs `Algo3`, canon `0.022905`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **All 3 BS.1387-1 edges jointly** | `168 / 182` | **`0.080375`** | `0.009721` / `0.005528` | **`0 / 1,092`** (`min τ_b = 1.0000`) | **`0 / 16,471`** | `0.014333` (`-37.4%`, no flip) |
| **Band `70` upper only (`-27.000 Hz`)** | `168 / 182` | `0.080724` | `0.009930` / `0.005749` | **`0 / 1,092`** | `1 / 16,471`\* | `0.014524` (`-36.6%`, no flip) |
| **Band `66` lower only (`-0.469 Hz`)** | `168 / 182` | `0.004248` | `0.000390` / `0.000273` | **`0 / 1,092`** | `0 / 16,471` | `0.022377` (`-2.3%`, no flip) |
| **Band `28` upper only (`+0.006 Hz`)** | `168 / 182` | `0.000273` | `0.000011` / `0.000005` | **`0 / 1,092`** | `0 / 16,471` | `0.022905` (`+0.0%`, no flip) |

\* The single cross-reference global flip under band-70-only (`orig/male_inst_sim_2.wav :: Algo4` vs `orig/nodrums_inst_sim_2.wav :: Algo4`, gap `+0.000549 → -0.000401`) reverses back to `0` global flips when all three edges are applied jointly.

### 5.3 Corroborating AudioLabs' April 2020 recalibration—and additional McGill reference defects

Neither McGill MATLAB `PQevalAudio-v1r0` nor McGill C `AFsp-v9r0` passes ITU-R BS.1387 Basic conformance (`1/16`), and patching `PQCB.m` drops conformance to `0/16` while shifting `168/182` SASSEC scores (`MEASURED`). This directly corroborates Kastner & Herre's [April 2020 AudioLabs supplement](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams) recalibrating the 2f-model regression specifically to McGill `PQevalAudio` Basic `v1r0` MOVs (`mcgill_v1r0_audiolabs2020`, `INFERRED` historical motive given PEAQ non-interchangeability), supporting `torch2fmodel` mirroring all four `PQCB.m` values by default while classifying ITU Table 6 as an opt-in **Class B** profile.

Our audit also uncovered and guarded five operational McGill/pipeline defects (`MEASURED` / `OBSERVED`):

1. **`PQevalAudio.m:140` unequal-length mis-scoring (Critical · Class A):** Prints `using the minimum` yet sets `Ns = WAV(1).Nframe`, zero-padding past EOF and scoring identical `1000 Hz` sine prefixes `(8192, 4096)` and `(4096, 8192)` at `ADBB = 3.360951` and `3.335252` instead of `0`. `torch2fmodel` fails closed with `ValueError`.
2. **`ffmpeg 6.1.1` silent exit `0` on `6` corrupt WAV classes (Critical · Class A):** Silently clamps `|f32| > 1`, zeros `NaN`/`±Inf` in `s16le`, and accepts `0`-sample `data`, truncated chunks, odd partial frames, and `0xFFFFFFFF` sizes. Guarded by pure-Rust `wav-guard` in `verify2fmodel` and a fail-closed pure-stdlib parser in `torch2fmodel/examples/score_wav.py` (`51,000` fuzzed containers raised only `ValueError`).
3. **`PQmovPD.m:40` missing probability/excitation guards and zero-loudness pole (High · Class A):** Unclamped `-2^-52` across `109` bands amplifies `109×` to `Pc = -2.4203e-14`; `L = 1e-6` hits sensitivity `s = 2.7234e12`. Across `44,098,130` retained band evaluations (`210` ODAQ + `182` SASSEC), both `torch2fmodel` and McGill produced `0` negative probabilities under RNE, while `torch2fmodel`'s bounded `[-4*eps, 0)` guard eliminates non-RNE Verrou crashes at `0 ULP` RNE cost.
4. **`PQevalAudio.m:148` `Starts(1)` undefined-variable typo (High · Class A):** Dead branch under default `DataBounds = 1`; immediately aborts when `DataBounds = 0`.
5. **Octave `fftw("threads") = min(nproc, 3)` run-to-run jitter (Low · Class A):** Leaving `OMP_NUM_THREADS` unset shifts unequal-length witnesses by `1`/`138`/`440` ULPs and `Algo7` `AvgModDiff1B` by `1` ULP; pinning `fftw('threads', 1)` achieves `0 ULP` across 6 Zen 3 / Zen 4 hosts.

---

## 6. Psychoacoustic Blind Spots & Cross-Corpus Human Listening Validation

### 6.1 Deterministic 69-probe psychoacoustic blind-spot suite (`MEASURED`)

We evaluated `69` deterministic `48 kHz` probes (`3.0 s` harmonic+chirp+transient signals at `-6 dBFS`, plus `10 s` late-corruption probes) across `torchzimtohrli==0.9.2`, pinned C++ `Pyohrli` `bca3c9cd` SSE2, `torch2fmodel==0.9.3`, and pinned McGill `PQevalAudio-v1r0` (GNU Octave `8.4.0`). Parity checks passed across every probe: `torchzimtohrli` CPU matched C++ `Pyohrli` to `0.0` on `65/69` probes (max `5.96e-8`, `1` ULP `f32`) and L4 CUDA `cuda_fused` matched CPU to `0.0` on `69/69`; `torch2fmodel` L4 CUDA matched CPU within `6.39e-13` on `69/69` probes and CPU matched Octave within `1.05e-02` across `39/39` Octave probes (attributable to PCM16 WAV quantization of `preds` in Octave vs unquantized `f32` `preds` in `two_f_model`).

| Behavior | Representative probe(s) | `torchzimtohrli` (`0.9.2`, lower = closer) | `torch2fmodel` (`0.9.3`, `[0, 100]`, higher = better) | Practitioner takeaway |
| --- | --- | --- | --- | --- |
| **Identity & silent reference** | `(x, x)` / `(0, 0)` / `(0, x)` / `(x, 0)` | `0.0` / `0.0` / `0.050722` / `0.050722` | `100.0` / `100.0` / **`100.0`** / `6.6693` | `torchzimtohrli` detects silent-reference injection; `torch2fmodel` returns `100.0` (filter on `has_active_reference`) |
| **Polarity & stereo polarity blindness** | `(x, -x)` and stereo `(L, -R)` | **`0.000000`** / **`0.000000`** | **`100.0000`** / **`100.0000`** | Both models are completely blind to polarity inversion and single-channel stereo polarity flip |
| **Pure sample delay** | `16` / `48` / `240` (`5 ms`) / `480` (`10 ms`) / `4800` (`100 ms`) samp | `0.000005` / `0.000048` / **`0.000862`** / **`0.000223`** / `0.003392` | `97.40` / `87.36` / `74.30` / `60.98` / `16.26` | Non-monotonic `3.9×` dip in `torchzimtohrli` at `480` vs `240` samp (near one `564`-sample / `11.75 ms` frame stride; hypothesis `INFERRED`); monotonic collapse in `torch2fmodel` |
| **Monotonic degradations** | AWGN `60 → 0 dB`; LPF `16 → 3.5 kHz`; clip `-9 → -18 dBFS` | `0.000014 → 0.033669`; `0.000013 → 0.019881`; `0.002229 → 0.020945` | `100.0 → 3.77`; `100.0 → 38.81`; `43.46 → 16.99` | Both models are strictly monotonic on SNR, LPF cutoff, and hard clipping |
| **Simultaneous masking** | `1 kHz` masker + `1.05 kHz` in-band vs `4.0 kHz` out-of-band (`-36 dBFS`) | `0.000004` vs `0.011692` (`~2,900×`) | `100.0000` vs `42.5818` | Strong in-band masking selectivity in both models |
| **Joint SPL / level dependence** | Fixed `20 dB` SNR scaled `-12` / `-36` / `-48 dBFS` | `0.014614` / `0.007133` / `0.000872` (`17×` drop) | `23.50` / `50.82` / **`100.0`** | Neither model is level-invariant: quieter playback pushes distortion into the loudness/activity floor |
| **Late corruption (`10 s`)** | `3 s` clean + `7 s` noise (aligned / `2.55 s` drift) | `0.021358` / `0.025449` (`0–1` unvisited of `852` frames) | `0.0000` / `0.0000` | Sustained late corruption is detected in both models (`1,494` / `1,590` forward-greedy steps reach frame `851`) |
| **Triangle-inequality probes** | `tri2_snr`: `d(x,20)+d(20,10)` vs `d(x,10)`; `tri3_gain`: `d(x,0.9x)+d(0.9x,0.5x)` vs `d(x,0.5x)` | `0.018883 < 0.023715` (`+25.6%`); `0.000346 < 0.000414` (`+19.7%`) | `23.51 / 32.73 / 12.76`; `71.24 / 41.75 / 38.86` (no violation under `100 - S` on these two probes) | `torchzimtohrli` violates subadditivity identically across CPU, L4 CUDA, and C++ `Pyohrli`; `torch2fmodel` violates subadditivity on a separate active-clip triple (`14.54 > 4.95 + 4.07`, Section 2) |

### 6.2 Open cross-corpus human listening validation (`MEASURED` & explicit `UNMEASURED`)

All audio corpora were staged strictly inside ephemeral Modal containers; zero third-party audio or listening ratings are committed. Metrics are sign-aligned so positive values indicate agreement with human ratings (`-ρ`, `-τ_b`, `-r` for `torchzimtohrli`). ITU-T P.1401 fits use globally monotonic cubic polynomials (in-sample and out-of-fold LORO / `10`-fold group CV); `95%` CIs use source-clustered bootstrap (`B = 2,000` rank/linear, `200–400` P.1401, seed `42`).

| Corpus (domain, `N`, `K` clusters) | Exposure (`tz` / `2f`) | Metric | Global `\|ρ\|` [95% CI] | Within-trial `\|ρ\|` | Global `\|τ_b\|` [95% CI] | Raw `\|r\|` | P.1401 `r` (LORO) | P.1401 RMSE (LORO) | Paired `Δ\|ρ\|` (`tz − 2f`) [95% CI] |
| --- | --- | --- | --- | ---: | --- | ---: | --- | --- | --- |
| **`mcernak/EARS-EMO-OpenACE`** (`48 kHz` speech codecs, `N=144`, `K=36`, no anchors) | held-out / held-out | `torchzimtohrli` | `0.7437` `[0.677, 0.802]` | `0.7000` | `0.5215` `[0.462, 0.586]` | `0.7850` | `0.7949` (`0.7845`) | `14.27` (`14.60`) | `-0.0001` `[-0.070, +0.058]` |
| | | `torch2fmodel` | `0.7437` `[0.698, 0.791]` | **`0.7889`** | `0.5338` `[0.486, 0.594]` | `0.7569` | `0.7929` (`0.7842`) | `14.34` (`14.60`) | |
| **`NISQA_TEST_FOR`** (`48 kHz` VoIP/noise/codecs, `N=240`, `K=240`, `80` len mismatches) | held-out / held-out | `torchzimtohrli` | `0.6392` `[0.548, 0.716]` | `0.0833` | `0.4611` `[0.390, 0.528]` | `0.6348` | `0.7004` (`0.6860`) | `0.618` (`0.630`) | **`+0.3064` `[+0.180, +0.432]`** |
| | | `torch2fmodel` | `0.3328` `[0.200, 0.462]` | `0.0203` | `0.2438` `[0.152, 0.340]` | `0.4499` | `0.4589` (`0.4429`) | `0.769` (`0.777`) | |
| **`NISQA_TEST_P501`** (`48 kHz` P.501 speech/VoIP, `N=240`, `K=4`, `96` len mismatches) | held-out / held-out | `torchzimtohrli` | `0.7007` `[0.697, 0.705]` | `0.2899` | `0.5173` `[0.508, 0.528]` | `0.6378` | `0.7585` (`0.7541`) | `0.663` (`0.669`) | **`+0.3111` `[+0.258, +0.401]`** |
| | | `torch2fmodel` | `0.3896` `[0.300, 0.442]` | `0.0842` | `0.2873` `[0.228, 0.333]` | `0.5252` | `0.5328` (`0.5265`) | `0.862` (`0.866`) | |

#### `SEBASS-DB` source separation (held-out for `torch2fmodel` except `SASSEC`; overlap-marked for `torchzimtohrli`; global `|ρ|` `MEASURED`, Kendall/P.1401/CIs `UNMEASURED` due to worker timeout)

| `SEBASS-DB` subset | `N` | Exposure (`tz` / `2f`) | `torchzimtohrli` Global `\|ρ\|` | `torch2fmodel` Global `\|ρ\|` |
| --- | ---: | --- | ---: | ---: |
| `SASSEC` | `168` | overlap-marked / **EXPOSED calibration** (Kastner 2024 §7.8.2) | `0.8797` | **`0.8999`** |
| `SiSEC08` | `140` | overlap-marked / held-out | `0.8414` | **`0.8737`** |
| `SiSEC18` | `120` | overlap-marked / held-out | `0.6858` | **`0.7957`** |
| `SAOC` | `276` | overlap-marked / held-out | **`0.8044`** | `0.7838` |
| `PEASS-DB` | `70` | overlap-marked / held-out | **`0.5202`** | `0.4393` |

On `NISQA_TEST_FOR` (`80/240` length mismatches) and `NISQA_TEST_P501` (`96/240` length mismatches), `torch2fmodel`'s `~0.31` Spearman deficit relative to `torchzimtohrli` is consistent with the severe pure-delay sensitivity measured in the 69-probe suite (`INFERRED`; per-item delay attribution on NISQA remains `UNMEASURED`).

#### Explicitly `UNMEASURED` scope

- **`WASPAA 2025 Metrics Bake-Off`** (Zenodo `15843080` / `24332144`): `UNMEASURED` — Zenodo returned `HTTP 403 Forbidden` to Modal cloud egress IPs; per policy no anti-bot workaround was attempted.
- **Joint parameter refit under optimal backward DTW:** `UNMEASURED` — whether refitting Zimtohrli's filterbank/NSIM weights around optimal backward DTW recovers or exceeds `bca3c9cd`'s held-out `EARS-EMO-OpenACE` correlation remains open.
- **Full 4-cohort `ODAQ-Collection` listener statistics:** `UNMEASURED` in this sweep (`692` pairs scored before worker timeout, uncovering `24` real stereo clips exceeding `torchzimtohrli==0.9.2`'s `816,000`-sample / `17.0 s` guard; the `210`-trial baseline is reported in Section 4.1).
- **Remaining mechanistic probes:** *JASA* Oct 2026 VoR PDF Eqs. 3–4 MathML (`HTTP/2 403`), temporal forward/backward masking offsets, resampler variance (`soxr` vs `torchaudio` vs `scipy`), Torcoli et al. (2021) `boundary_disabled` comparison, sharp-onset `2,043`-sample cliff probe, and targeted 1-ULP DTW tie-break / frame-detection discontinuity audits.

---

## 7. Speed & Memory Frontier

We benchmarked `torchzimtohrli==0.9.2` and `torch2fmodel==0.9.3` on `48 kHz` mono audio in ephemeral Modal containers (`NVIDIA L4 sm_89`, `8` allocated vCPU / `16 GiB` RAM, `torch 2.16.0+cu132`, CUDA `13.2`, `g++ 13.3.0`, GNU Octave `8.4.0`), reporting warm median latency (`ms`), throughput (`RTF = B × D / wall_s`), and peak CUDA allocation (`torch.cuda.max_memory_allocated()`, `MiB`) (`MEASURED`):

| Implementation / Device | `B=1, 1 s` | `B=1, 5 s` | `B=1, 10 s` | `B=8, 5 s` | `B=32, 5 s` | `B=64, 1 s` | `B=64, 5 s` | `B=64, 10 s` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`torchzimtohrli` `0.9.2` L4 CUDA (`cuda_fused`)** | `55.8 ms` (`17.9x`, `2.6 MiB`) | `205.8 ms` (`24.3x`, `13.1 MiB`) | `396.6 ms` (`25.2x`, `26.3 MiB`) | `284.7 ms` (`140.5x`, `103.5 MiB`) | `313.0 ms` (`511.3x`, `413.0 MiB`) | **`73.2 ms` (`874.5x`, `165.7 MiB`)** | **`374.2 ms` (`855.2x`, `823.9 MiB`)** | `ValueError` (`>384k` samp/ch cap) |
| **`torchzimtohrli` `0.9.2` CPU (`8` thr)** | `3,578 ms` (`0.28x`) | `18,168 ms` (`0.28x`) | `36,583 ms` (`0.27x`) | `20,046 ms` (`2.00x`) | `25,184 ms` (`6.35x`) | `6,818 ms` (`9.39x`) | `36,318 ms` (`8.81x`) | `ValueError` (`>384k` samp/ch cap) |
| **`torchzimtohrli` `0.9.2` CPU (`1` thr)** | `3,537 ms` (`0.28x`) | `18,047 ms` (`0.28x`) | `36,160 ms` (`0.28x`) | — | — | — | — | — |
| **C++ `Pyohrli` SSE2 (`1` thr)** | `24.5 ms` (`40.9x`) | `135.9 ms` (`36.8x`) | `293.2 ms` (`34.1x`) | — | — | — | — | — |
| **C++ `Pyohrli` Highway SIMD (`1` thr)** | **`8.96 ms` (`111.6x`)** | **`55.3 ms` (`90.5x`)** | **`143.8 ms` (`69.6x`)** | — | — | — | — | — |
| **`torch2fmodel` `0.9.3` L4 CUDA (FP64 internal)** | `58.9 ms` (`17.0x`, `7.1 MiB`) | `289.8 ms` (`17.3x`, `15.3 MiB`) | `569.7 ms` (`17.6x`, `25.8 MiB`) | `283.8 ms` (`141.0x`, `118.8 MiB`) | `304.8 ms` (`525.0x`, `470.0 MiB`) | `110.7 ms` (`577.9x`, `436.5 MiB`) | `492.5 ms` (`649.8x`, `939.6 MiB`) | **`974.8 ms` (`656.5x`, `1,566.6 MiB`)** |
| **`torch2fmodel` `0.9.3` CPU (`8` thr)** | `43.8 ms` (`22.8x`) | `209.1 ms` (`23.9x`) | `428.9 ms` (`23.3x`) | `489.9 ms` (`81.6x`) | `2,092 ms` (`76.5x`) | `698.4 ms` (`91.6x`) | `3,828 ms` (`83.6x`) | `7,703 ms` (`83.1x`) |
| **`torch2fmodel` `0.9.3` CPU (`1` thr)** | `77.3 ms` (`13.0x`) | `353.9 ms` (`14.1x`) | `733.0 ms` (`13.6x`) | — | — | — | — | — |
| **McGill `PQevalAudio-v1r0` Octave (`1` thr)** | `7,982 ms` (`0.13x`) | `40,934 ms` (`0.12x`) | `80,695 ms` (`0.12x`) | — | — | — | — | — |

### Honest `B = 1`, autograd, and operational caveats (`MEASURED`)

- **Batched GPU wins decisively:** `torchzimtohrli==0.9.2` L4 CUDA (`cuda_fused`) beats single-core Highway SIMD C++ `Pyohrli` by **`7.8–9.5×`** (`874.5x` RTF at `B = 64 × 1 s`, `855.2x` RTF at `B = 64 × 5 s`). `torch2fmodel==0.9.3` L4 CUDA reaches **`656.5x` RTF** at `B = 64 × 10 s` (**`~5,300×`** faster than persistent McGill Octave `PQevalAudio-v1r0`, while `1`-thread CPU is `103×–116×` faster and `8`-thread batched CPU is `~626×–730×` faster than Octave).
- **Unbatched `B = 1` caveats:** At `B = 1`, native single-core Highway C++ `Pyohrli` (`69.6x–111.6x` RTF) beats `torchzimtohrli` L4 CUDA (`17.9x–25.2x` RTF) by **`2.8–6.2×`**, and `torchzimtohrli` CPU (`0.28x` RTF) is **`~326×` slower at `5 s`** (`18,047 ms` vs `55.3 ms`). Similarly, in `torch2fmodel` at `B = 1`, `8`-thread CPU (`22.8x–23.9x` RTF) beats L4 CUDA (`17.0x–17.6x` RTF); the exact breakdown between per-call launch overhead and FP64 throughput (including `1:64` FP64 throttling on consumer/L4/L40S GPUs) is `UNMEASURED`, though scaling `B = 1 → 64` at `5 s` increases L4 wall time by only `1.7×` (`289.8 ms → 492.5 ms`).
- **Autograd & extent caps:** `torchzimtohrli==0.9.2` rejects `B = 32 × 10 s` and `B = 64 × 10 s` (`>384,000` samples/ch above `28` channel pairs) and clips exceeding `17.0 s` (`816,000` samples/ch). Forward+backward autograd in `torchzimtohrli==0.9.2` on NVIDIA L4 CUDA is hard-capped at `B*C*T <= 16,384` (`0.341 s` at `48 kHz`) and takes `12,560 ms` (`0.027x` RTF, `49.7 MiB` VRAM on L4) due to un-fused PyTorch fallback. By contrast, `torch2fmodel==0.9.3` runs forward+backward on NVIDIA L4 CUDA in `51.8 ms` (`6.59x` RTF, `11.7 MiB`) at `B = 1, T = 16,384`, `631.2 ms` (`7.92x` RTF, `120.6 MiB`) at `B = 1 × 5 s`, and `633.8 ms` (`63.1x` RTF, `979.1 MiB` VRAM) at `B = 8 × 5 s`.

---

## 8. Independent Formal Verification Architecture

Every verifier tool, test, and adapter in `verifyzimtohrli` and `verify2fmodel` is written strictly in **Rust** (`1.100.1`) and **Lean 4** (`4.36.0`, `Std` only, zero external Lake packages in the core models), keeping independent expectations completely outside the PyTorch wheels (`OBSERVED`).

### 8.1 One hundred five axiom-audited Lean 4 theorems; 62 Comparator-frozen statements replayed on six kernels (`OBSERVED`, pinned to `verifyzimtohrli@e87bfd3` & `verify2fmodel@10ddaab`)

| Suite / module | Axiom-audited Lean 4 theorems | Comparator-frozen (6-kernel replay) | Scope & independent frozen `Challenge.lean` targets |
| --- | ---: | ---: | --- |
| **`verifyzimtohrli@e87bfd3`** | **48 audited** | **5 statements** | `21` alignment theorems (`from_origin`, `runWalk_spec`, `route_unique`, `forward_walk_incomplete_endpoint`, `forward_walk_strictly_suboptimal`, bundled in Comparator target `forward_walk_incomplete_and_suboptimal`); `9` *JASA* 2026 & binary32 boundary theorems (bundled in Comparator target `jasa_and_unit_interval_claims`); `2` abstract score theorems (`mutual_zero_substitution`, `ranking_cycle_obstruction`); plus `3` channel-reduction theorems (`PaperChannels.lean`) and `13` stress/hypothesis-necessity theorems (`Stress.lean`) audited for axioms outside `comparator.json`. Plus Aeneas/Charon extraction of `src/alignment_step.rs` (`step_interior`, `step_boundary`, replayed on 6 kernels). |
| **`verify2fmodel@10ddaab` — Core PCM & boundary models** | **42 audited** (+ `StatementChecks.lean`) | **42 statements** | `14` in `FirstSlice.PcmBounds` (`fiveMagnitudeSum_le`, stereo channel-exchange symmetry, first-window characterizations, concrete witnesses); `7` in `FirstSlice.Historical` (`reverse_correct`, `reverse_correct_any_length`, symmetry); `12` in `FirstSlice.EndpointBridge` (last-window, `bounds`, forward/reverse upper-endpoint equivalence); `9` in `FirstSlice.PcmSaturation` (`saturatePcm16_bounds`, wraparound & `i16::MIN` activity proofs). |
| **`verify2fmodel@10ddaab` — `McGillBlock`** | **7 audited** | **7 statements** | `formal/lean/McGillBlock.lean` + `formal/lean/McGillWinning.lean`: `2,044`-stride block ownership (`complete_window_in_block`, `first_in_block`, `first_exists`), winning-block equivalence (`onset_eq_byWinningBlock`, `onset_of_winning`), and the `2,043`-sample maximum onset lag (`onset_delay`, `onset_delay_tight`). |
| **`verify2fmodel@10ddaab` — `BandGeometry`** | **5 audited** | **5 statements** | `formal/lean/BandGeometry.lean`: exact critical-band and FFT-bin overlap bounds (`numerator_bounds`), disjointness (`disjoint_zero`), shared-edge additivity (`shared_edge`), and native-replay numerator witnesses against `band-edges.tsv` (`edge_witnesses_exact`, `edge_witnesses`). |
| **`verify2fmodel@10ddaab` — `TwoF.Bounds`** | **3 audited** | **3 statements** | `formal/lean/BoundsSpec.lean`: block-candidate list stability (`firstActive_append`, `laterBlocksPreserveStart`) and delayed right-channel preservation (`delayedRightChannel`). Plus Aeneas/Charon extraction of `five_sample_hit` (`GateRefinement.lean`, covering all `2^80` five-sample PCM16 windows; Lean-checked without independent 6-kernel replay). |
| **Combined total (`e87bfd3` + `10ddaab`)** | **105 axiom-audited theorems** (`48` + `57`) | **62 Comparator-frozen statements** (`5` + `57`) | Independently replayed via `lake comparator --paranoid` inside a Bubblewrap `0.13.1` sandbox across **6 kernels**: Lean default, Lean paranoid, **`lean4lean`**, **`nanoda`**, **`con-leche`**, and **`con-ron`**. Paired in `verify2fmodel@10ddaab` with `9` weakening controls, `8` targeted Rust source mutants, and `35`-fixture (`32` sparse stereo PCM16 + `3` channel controls) cross-language Rust/Lean replay. |

### 8.2 Soundness defenses & planted-mistake negative controls (`OBSERVED` / `MEASURED`)

- **Three-axiom policy & escape ban:** Both Comparator and `check_axioms` permit only `{propext, Quot.sound, Classical.choice}` (our constructive proofs use only `[propext, Quot.sound]`), disable `autoImplicit` and `relaxedAutoImplicit` globally, lexically scan all model/challenge files for `41` forbidden escape and metaprogramming forms (`sorry`, `admit`, `unsafe`, `partial`, `native_decide`, `axiom`, `#eval`, macros, etc.), and reject both provable weakenings (for example, adding `r = e` to `diagonal_priority` or assuming equal stereo channels in `reverse_correct`) and undeclared-axiom proofs.
- **Rust-to-Lean extraction mutation controls:** Changing a single branch in Rust (`if rd` → `if !rd` in `verifyzimtohrli`; `> 200` → `>= 200` in `verify2fmodel`), regenerating Lean via pinned Charon/Aeneas, and re-running proves that the mutant breaks the refinement proof and is caught natively before restoring byte-identical Lean. (Independent 6-kernel replay covers `verifyzimtohrli`'s extracted alignment step; `verify2fmodel`'s extracted gate relies on Lean's kernel without independent kernel replay.)
- **Executable Rust claims with planted negative controls:** Every bug discovered in either reference or PyTorch implementation becomes a permanent deterministic Rust test with a planted-mistake control proving the check can fail (`tests/dtw_forward_walk.rs`, `tests/jasa_claims.rs`, `tests/resonator_subnormal.rs`, `tests/filterbank_window.rs`, `tests/nsim_sqrt.rs`, `tests/window_rounding.rs`, `tests/mos_mapping.rs`, `verification/constant_tables.rs` with `18` negative controls over all `327` ITU Table 6 entries, `verification/detection_and_autograd.rs`, `wav-guard`, `RLIMIT_AS` allocator canary, and the Highway `SSE2`/FMA build canary).
- **Explicit trust boundary:** Lean proofs cover discrete models and extracted Rust transitions under their stated ordering/domain assumptions; floating-point PyTorch and CUDA kernels, framework autograd, and human listening utility are verified empirically rather than formally proved.

### 8.3 Defect remediation taxonomy (Class A / Class B / Class C)

| Class | Definition | Examples across both models | Default policy |
| --- | --- | --- | --- |
| **Class A** | Safe default fixes with zero valid-domain shift under a fixed runtime configuration | Out-of-range/non-finite OOM guards (`verifyzimtohrli`), empty-clip rejection (`Distance(∅, ∅) = 1.0`), `PQevalAudio.m:140` unequal-length rejection, `ffmpeg` corrupt-WAV guards, `PQmovPD` bounded roundoff guard, `_exp_f32` / `_nsim._sqrt` / `_safe_ldexp`, pinned Highway `SSE2` / `fftw("threads") = 1` | Apply by default in `1.x` |
| **Class B** | Genuine DSP/numerical/specification discrepancies that shift valid-domain scores | `WindowMean` / `_TrailingSum` `float32` prefix-sum cancellation, `ChunkedAnalyzer` vs `Analyze` framing beyond `17 s`, McGill's 4 `PQCB.m` Table 6 typos (`fu[28]`, `fl[66]`, `fu[70]`, `fc[100]`), `2,044`-sample block stride (`2,043`-sample jump), boundary-disabled silent-reference mode, third-party port framing divergences (`Seabass`, `PyEvalAudio`, `audioeval-rs`) | Preserve canonical default; expose only as explicit opt-in mechanistic profiles after cross-corpus measurement |
| **Class C** | Co-adapted algorithmic, regression, or model-definition changes | Forward-greedy vs optimal backward DTW in Zimtohrli, *JASA* 2026 Eqs. 3–4 nonlinear resonator, `RescaleToMatchEnergy` level normalization, McGill `1/16` ITU conformance gap vs April 2020 AudioLabs 2f recalibration | Keep canonical pinned profile (`google_bca3c9cd` / `mcgill_v1r0_audiolabs2020`); require joint parameter refitting and a new named profile / major version |

---

## 9. Limitations, Threats to Validity, and Planned Upstream Engagement

### 9.1 Limitations and threats to validity

1. **Numerical parity ≠ listening validity or training utility:** Matching pinned references to `≤ 1` ULP on `±1.0` adversarial pairs and 69 probes (`≤ 2` ULP on overshoot-clipped pairs in `torchzimtohrli`) or `≤ 2.84e-14` (`torch2fmodel`) and checking local derivatives establishes no claim about unseen listener preference or perceptual loss training effectiveness (training utility remains `UNMEASURED`).
2. **Open gradient and CUDA boundaries (`MEASURED`):**
   - In `torch2fmodel 0.9.4`, CPU sustained and asymmetric gradients pass with `0` failed coordinates, while sustained samplewise CUDA gradients still differ from scalar CPU at `41,954`–`46,720 / 131,072` coordinates across eight GPUs (`T4`, `A10`, `A100-40GB`, `L40S`, `H200`, `B200`, `RTX-PRO-6000`, and advisory `B300`), and strict frozen-challenge CUDA branch checks fail at frame `85` (`signed_dB`, band `101`) on cases A, B, and C.
   - In `torchzimtohrli`, backpropagation is capped at `16,384` samples per tensor, and two `1,137`-sample gradient checks remain unresolved on CPU and L4.
   - At exact clipping endpoints (`0` and `100` in `torch2fmodel`, `1.0` in `torchzimtohrli`), PyTorch's clamp subgradient changed from `1` (`torch 2.4–2.13`) to `0` (`torch >=2.14`).
3. **Corpus exposure & sampling caveats:** `ODAQ` was exposed during Google's upstream Zimtohrli tuning and `SASSEC` is the AudioLabs 2f-model calibration corpus; both are used strictly for numerical parity and sensitivity analysis, never unseen generalization. `NISQA_TEST_P501` has only `K = 4` independent speaker/condition clusters, and EARS axiom/cycle sweeps used non-independent overlapping triples from `59` clips of one speaker.
4. **Access-blocked & deferred evaluations (`UNMEASURED`):** `WASPAA 2025 Metrics Bake-Off` (Zenodo `403`), *JASA Express Letters* Oct 2026 VoR MathML Eqs. 3–4 (Cloudflare `403`), full 4-cohort `ODAQ-Collection`, joint backward-DTW parameter refitting, and `SEBASS-DB` bootstrap CIs / P.1401 fits remain explicitly `UNMEASURED`.

### 9.2 Planned upstream engagement (held until `1.0` public launch)

> **Status: Held.** No upstream issues, comments, or pull requests are opened until the paired `v1.0.0` packages and public GitHub Pages technical report are finalized and published.

Upon `v1.0.0` launch, we plan three targeted, evidence-backed upstream contributions:

1. **Google Zimtohrli ([google/zimtohrli#223](https://github.com/google/zimtohrli/issues/223) & [#218](https://github.com/google/zimtohrli/issues/218)):** Private safety disclosure if warranted for out-of-range OOM reachability, followed by a respectful technical comment on `#223` sharing our 5-way DTW decomposition and co-adaptation warning (highlighting that switching without refitting alters `96.7%` of ODAQ trials and drops held-out `EARS-EMO-OpenACE` LORO `r` by `-0.0308`), clarification on `#218` regarding the linear vs *JASA* 2026 nonlinear resonator, and minimal **Class A** PRs (empty-clip reflexivity `Distance(∅, ∅)`, non-finite/OOM loop guard, and `compare.cc` in-place reference reuse).
2. **AudioLabs Erlangen & McGill (`PQevalAudio` / Peter Kabal):** Share a draft provenance and errata note documenting the `1/16` official ITU-R BS.1387 Basic conformance finding, all four `PQCB.m` Table 6 discrepancies (including `fc[100]`), the `PQevalAudio.m:140` unequal-length bug, the `PQevalAudio.m:148` `Starts(1)` typo, and `PQmovPD.m:40` domain guards.
3. **`kwatcharasupat/2f-model` (`Seabass`):** Share our **Class B** late-tail frame-retention witness (`frames 7–10` vs `7–11`) and offer opt-in or clearly scoped **Class B** framing alignment PRs alongside any safe **Class A** hygiene fixes.

---

## 10. References & Artifacts

### Primary literature & standards

1. J. Alakuijala, M. Zond, et al., *"Zimtohrli: A New Psychoacoustic Audio Similarity Metric,"* preprint [`arXiv:2509.26133v1`](https://arxiv.org/abs/2509.26133v1) (Sep 2025).
2. J. Alakuijala et al., *"Zimtohrli: A psychoacoustic audio similarity metric,"* *JASA Express Letters* 6(10), 105205, [`doi:10.1121/10.0046909`](https://doi.org/10.1121/10.0046909), `PMID: 42937451` (Oct 2026, CC BY 4.0).
3. T. Kastner and J. Herre, *"An Efficient Model for Estimating Subjective Quality of Separated Audio Source Signals,"* *IEEE WASPAA 2019*, [`doi:10.1109/WASPAA.2019.8937179`](https://doi.org/10.1109/WASPAA.2019.8937179); and [April 2020 AudioLabs 2f-model recalibration supplement](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams).
4. M. Torcoli, T. Kastner, and J. Herre, *"Objective Measures of Perceptual Audio Quality Reviewed: An Evaluation of Their Application Domain Dependence,"* *IEEE/ACM TASLP* / [`arXiv:2110.11438v1`](https://arxiv.org/abs/2110.11438v1) (WASPAA 2021, §2.1).
5. P. Kabal, *"An Examination and Interpretation of ITU-R BS.1387: Perceptual Evaluation of Audio Quality,"* McGill University Technical Report (2002; Version 2, 2003-12-08), [`KabalR2002v2.pdf`](https://www.mmsp.ece.mcgill.ca/Documents/Reports/2002/KabalR2002v2.pdf).
6. ITU-R Recommendation BS.1387-1 (11/2001) and BS.1387-2 (05/2023; 2026 editorial amendment), *"Method for objective measurements of perceived audio quality."*
7. ITU-T Recommendation P.1401, *"Methods, metrics and procedures for statistical evaluation, qualification and comparison of objective quality prediction models."*
8. M. Torcoli et al., *ODAQ: Open Dataset of Audio Quality*, [`Zenodo:10405774`](https://zenodo.org/records/10405774); J. Richter et al., *EARS Dataset*, [`arXiv:2406.06185`](https://arxiv.org/abs/2406.06185) (2024); `mcernak/EARS-EMO-OpenACE` (`@31acd607eb4fb1d136677fab2aa6ced0af0e1194`).
9. A. Tversky, *"Features of similarity,"* *Psychological Review* 84(4), 327–352 (1977).

### Pinned upstream artifact & archive SHA-256 registry (`OBSERVED`)

| Artifact | Pin / URL | Size / Toolchain | `SHA-256` |
| --- | --- | --- | --- |
| `google/zimtohrli` reference source tarball | [`bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94`](https://github.com/google/zimtohrli/tree/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94) | Source tarball digest; GCC `14.2.0` (`-O3 -march=x86-64 -ffp-contract=off -DHWY_COMPILE_ONLY_STATIC`) | `1b0c4aa97f306eab1d8773e1e9aaa201a713e4436aa0dee70e0b9a9e7b8a5e91` |
| `google/highway` SIMD dependency tarball | [`7fff3c667fb62475cdfb2b6c441452c8223c1a67`](https://github.com/google/highway/tree/7fff3c667fb62475cdfb2b6c441452c8223c1a67) | Source tarball digest; static `SSE2` target | `609c611e6445bb7bf80a6c426a771ecb34b91fbc9cc207b21f81df31af93cc56` |
| Reference build container | `docker.io/library/gcc:14.2.0-bookworm` | Container image digest; GCC `14.2.0`, glibc `2.36` | `82549aa8f90ada3236a8be70c74543132a76662ef33f0c3271ed802b81584a82` |
| Historical PyPI proxy (`zimtohrli==0.2.1.post1`) | CPython 3.13 Linux x86-64 wheel (source `ecb24ecb`) | Prebuilt wheel digest | `be6fbb52bc5967970a0dd5159b32812c9dbf7e8d6c9ef85b1b05afc0cf1db05b` |
| McGill MATLAB `PQevalAudio-v1r0` | [`PQevalAudio-v1r0.tar.gz`](https://www.mmsp.ece.mcgill.ca/Documents/Downloads/PQevalAudio/PQevalAudio-v1r0.tar.gz) | `16,827` bytes (Octave `8.4.0`) | `3ea1d0d6edc72ca5a13566369e011c35a485c81d72b0d4812e6025252a175b7a` |
| McGill C `AFsp-v9r0` | [`AFsp-v9r0.tar.gz`](https://www.mmsp.ece.mcgill.ca/Documents/Downloads/AFsp/AFsp-v9r0.tar.gz) | `1,548,031` bytes | `5e9c257e301b34e1fef3130046dcf9df100ac2dcf42db138aba6d6dad619b36a` |
| Kabal Technical Report (`v2`, 2003-12-08) | [`KabalR2002v2.pdf`](https://www.mmsp.ece.mcgill.ca/Documents/Reports/2002/KabalR2002v2.pdf) | `497,055` bytes | `ec66459e9d49450420bb3624e073cb52939362b0a59cc6cd53f9465e9d23d722` |
| ITU-R BS.1387-1 (11/2001) PDF | [`R-REC-BS.1387-1-200111-S!!PDF-E.pdf`](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S%21%21PDF-E.pdf) | `775,770` bytes | `1a5da5f3cf550ff01438530145ef1988c2fc01463f66d9355e868b35213655b1` |
| ITU-R BS.1387-2 (05/2023; 2026 amdt.) PDF | [`R-REC-BS.1387-2-202305-I!!PDF-E.pdf`](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-2-202305-I%21%21PDF-E.pdf) | `2,244,530` bytes | `a6ab29c0ad2cc2f87eec416df4bbc30479eda109d050266b17c28e7510dabb58` |
| ITU-R BS.1387-1 components (RAR misnamed `.zip`) | `R-REC-BS.1387-1-200111-S!!ZIP-E.zip` | `43,427,474` bytes (not redistributed) | `402b81ab1f31e84955130ede0a44a6971acc93cd9b76331c6b8a4696a10900c3` |
| ITU-R BS.1387-2 components ZIP | `R-REC-BS.1387-2-202305-I!!ZIP-E.zip` | `65,169,089` bytes (not redistributed) | `91c756b61393686b057d579b501d454fe9b8a50f041b5a2bc4225a72b0fbd43a` |

### Project repositories & primary ledgers

- **PyTorch implementations:** [torchzimtohrli](https://github.com/turian/torchzimtohrli) ([`COMPATIBILITY.md`](https://github.com/turian/torchzimtohrli/blob/main/COMPATIBILITY.md)) · [torch2fmodel](https://github.com/turian/torch2fmodel)
- **Companion Rust & Lean 4 verifiers:** [verifyzimtohrli](https://github.com/turian/verifyzimtohrli) ([scientific findings](../scientific-findings.md), [reference bugs](../reference-bugs.md), [Lean guide](../lean.md)) · [verify2fmodel](https://github.com/turian/verify2fmodel) ([scientific findings](https://github.com/turian/verify2fmodel/blob/main/docs/scientific-findings.md), [reference bugs](https://github.com/turian/verify2fmodel/blob/main/docs/reference-bugs.md), [provenance](https://github.com/turian/verify2fmodel/blob/main/docs/provenance.md))
