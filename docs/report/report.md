# When Correcting a Perceptual Audio Model Changes What It Predicts: Reproduction, Co-Adaptation, and Verification of Zimtohrli

**Technical Report · `1.0` Release Edition (Draft, Unpublished)** (`verifyzimtohrli@e87bfd3`, `google/zimtohrli@bca3c9cd`, `torchzimtohrli` `1.0` API / `0.9.2`–`0.9.3` measured baselines)  
**Repositories:** [torchzimtohrli](https://github.com/turian/torchzimtohrli) · [verifyzimtohrli](https://github.com/turian/verifyzimtohrli)  
**Interactive searchable edition:** [`docs/report/index.html`](index.html)

> [!NOTE]
> **Companion 2f-model report:** This report covers Zimtohrli (`torchzimtohrli` and `verifyzimtohrli`) standalone. For the companion study of the Fraunhofer AudioLabs 2f-model / PEAQ Basic (`torch2fmodel` and `verify2fmodel`)—including ITU-R BS.1387 conformance, `PQCB.m` Table 6 discrepancies, and companion 2f-model scores on the same 69 psychoacoustic probes and open listening corpora—see [the companion 2f-model technical report](https://github.com/turian/verify2fmodel/blob/main/docs/report/report.md) ([interactive HTML edition](https://github.com/turian/verify2fmodel/blob/main/docs/report/index.html)).

---

## 1. Abstract & Executive Summary

Full-reference perceptual audio models such as Google's **Zimtohrli** ([Alakuijala et al., 2025](https://arxiv.org/abs/2509.26133v1); [*JASA Express Letters* 6(10), 105205, Oct 2026](https://doi.org/10.1121/10.0046909)) are widely used to evaluate audio codecs, source separation systems, and generative models. Yet practitioners routinely encounter a hidden methodological trap: **correcting an apparent implementation bug in a calibrated perceptual model can silently degrade its agreement with human listeners or break comparability with published benchmarks**.

Across our clean-room PyTorch implementation (`torchzimtohrli`) and companion Rust-and-Lean verification suite (`verifyzimtohrli@e87bfd3`), we establish machine-precision numerical reproduction of Google's pinned C++ reference build (`google/zimtohrli@bca3c9cd`), isolate genuine defects from co-adapted model behavior, audit four specification deltas in *JASA Express Letters* (Oct 2026), characterize psychoacoustic blind spots and open listening-corpus agreement, map the NVIDIA L4 GPU and CPU speed/memory frontier against native Highway C++ `Pyohrli`, and formally verify discrete algorithmic and boundary rules with **48 axiom-audited Lean 4.36.0 theorems** (**5 Comparator-frozen model statements**, plus **2 Comparator-frozen extracted Rust alignment-step theorems**, replayed across six independent kernels in `12–15 min` parallel clean-sandbox CI).

### Epistemic status legend

Every factual claim in this report carries an explicit epistemic label:

| Label | Meaning |
| --- | --- |
| **`MEASURED`** | Directly observed in executed runs on pinned toolchains, inputs, and hardware (with exact digests, run IDs, or counts). |
| **`OBSERVED`** | Verified by byte-level inspection of primary publications, pinned upstream source code, metadata, or machine-checked formal proofs. |
| **`INFERRED`** | Mechanistic or statistical interpretation consistent with measured/observed evidence, not yet isolated by direct causal intervention. |
| **`UNMEASURED`** | Explicitly untested, access-blocked (for example, Cloudflare or Zenodo `HTTP 403`), or deferred; never silently assumed. |

### Executive summary table

| Theme | Headline finding | Status | Primary evidence |
| --- | --- | --- | --- |
| **Unified `1.0` PyTorch API & runtime hardening** | `torchzimtohrli` unifies positional scoring strictly on `(preds, target)`, exports 5 symbols in `__all__` (plus lazy `__version__`) including keyword-only `zimtohrli_details(*, reference, degraded)` and `zimtohrli_to_mos` (`cpp/zimt/mos.h`), adopts API + reference-tolerance SemVer (`google_bca3c9cd`), widens installation floors (`Python >=3.11,<3.16`, `torch>=2.4.0`), adds NVRTC SASS/CUBIN compatibility with graceful eager CUDA fallback, and cuts warm import latency **`206.3×`** via lazy `@torch.compiler.disable` (`1033.52 ms → 5.01 ms`, PyTorch `2.14.1+cpu`). | `MEASURED` / `OBSERVED` | [torchzimtohrli `COMPATIBILITY.md`](https://github.com/turian/torchzimtohrli/blob/main/COMPATIBILITY.md), [torchzimtohrli#334](https://github.com/turian/torchzimtohrli/pull/334), [torchzimtohrli#336](https://github.com/turian/torchzimtohrli/pull/336), [`tests/mos_mapping.rs`](../../tests/mos_mapping.rs) |
| **Forward-greedy DTW paradox & co-adaptation** | Pinned Google C++ `bca3c9cd` walks the DTW matrix forward greedily instead of backtracking, taking higher-cost paths on `405/420` ODAQ channels and truncating `190/420` (up to `7.38 s`), and diverging on `130/133` FSD50K mid-dropout pairs (`117` reach the end; `13` stop early). In a 5-way decomposition, endpoint truncation explains `~0%` of the backward-DTW correlation drop while suboptimal path selection explains `~100%`; Sakoe-Chiba banding `w = 1..16` is `100%` identical to unconstrained optimal backward DTW on `EARS-EMO-OpenACE` and still drops held-out `|ρ|` by `-0.0227` (LORO `r -0.0308`, 95% CI `[-0.0591, -0.0015]`). Frozen `bca3c9cd` parameters appear co-adapted to forward-greedy axial detours (`INFERRED`; joint refit `UNMEASURED`). | `MEASURED` (`INFERRED` co-adaptation; refit `UNMEASURED`) | [docs/scientific-findings.md](../scientific-findings.md#2-dtw-correlation-drop-paradox-and-sakoe-chiba-refutation), [verifyzimtohrli#368](https://github.com/turian/verifyzimtohrli/issues/368#issuecomment-7835767822), [`tests/dtw_forward_walk.rs`](../../tests/dtw_forward_walk.rs), [google/zimtohrli#223](https://github.com/google/zimtohrli/issues/223) |
| ***JASA Express Letters* (Oct 2026) blind audit** | Identifies 4 specification deltas vs `arXiv:2509.26133v1` and pinned C++ `bca3c9cd`: nonlinear resonator Eqs. 3–4 (`kappa = -0.3`, `s = 0.8`), `L_p` (`p = 0.323`) vs `‖·‖_2^(2p)` (`2p ≈ 0.64528`) DTW cost, `5 × 5` vs `8 × 5` NSIM patch, and `82%` peak-order-preserving contraction vs `RescaleToMatchEnergy` peak reversal (`(H/L)^-0.21385`). Five claims + binary32 boundary contract are formalized in Lean 4 + Rust; Eqs. 3–4 MathML remains blocked by Cloudflare `HTTP/2 403`. | `OBSERVED` / `MEASURED` (VoR MathML `UNMEASURED`) | [docs/scientific-findings.md](../scientific-findings.md#1-jasa-express-letters-oct-2026-blind-audit), [verifyzimtohrli#373](https://github.com/turian/verifyzimtohrli/pull/373), [`tests/jasa_claims.rs`](../../tests/jasa_claims.rs) |
| **Numerical & amplitude hazards** | `_TrailingSum` prefix-sum cancellation shifts valid 17 s `[-1, 1]` scores by up to `4.77e-7` (`8` ULP) and stage spikes by `0.08396`; the ear-drum resonator locks into an exact `44`-sample binary32 subnormal limit cycle at sample `6,319` (`88.733%` subnormal drive), causing an Intel Xeon slowdown of `2.1×–4.1×` (summary in `torchzimtohrli/docs/filterbank.md`; `4.07×–4.12×` on GitHub Actions and `2.11×` `frame_energy` / `2.57×` scoring on Modal x86-64 CPU in [torchzimtohrli#208](https://github.com/turian/torchzimtohrli/issues/208); vs `0.86×–0.96×` Apple arm64 and `0.997×` fused / `1.008×` eager L4 CUDA) resolved via caller-side FTZ (`0 ULP` score change); C++ OOMs at `3.80×10^12`–`8.07×10^12`; unnormalized `±32768` silently corrupts `Pyohrli` scores vs normalized `[-1, 1]` by up to `0.013947` (`est_only`) / `0.011485` (`both_scaled`), and diverges vs hard-clipped `[-1, 1]` by up to `86.3%` (`est_only`) / `435.4%` (`both_scaled`). | `MEASURED` | [docs/reference-bugs.md](../reference-bugs.md), [docs/scientific-findings.md](../scientific-findings.md#3-out-of-range-amplitudes-c-oom-cliff-and-32768-hazard), [`tests/resonator_subnormal.rs`](../../tests/resonator_subnormal.rs), [torchzimtohrli `docs/filterbank.md`](https://github.com/turian/torchzimtohrli/blob/main/docs/filterbank.md#subnormal-decay-on-intel-cpus) |
| **Psychoacoustic blind spots & open listening validation** | `69`-probe suite matches C++ `Pyohrli` (`65/69` exact `0.0`, max `1` ULP) and L4 CUDA (`69/69` exact `0.0`) while exposing polarity and `(L, -R)` blindness, `17×` SPL dependence, a `3.9×` non-monotonic delay dip near the `564`-sample stride, and triangle violations. On strictly held-out corpora, `torchzimtohrli` achieves global `|ρ| = 0.7437` on `EARS-EMO-OpenACE` (`N = 144`), `0.6392` on `NISQA_TEST_FOR` (`N = 240`), and `0.7007` on `NISQA_TEST_P501` (`N = 240`), plus `0.5202–0.8797` on overlap-marked `SEBASS-DB`. `WASPAA 2025` (Zenodo `403`) and full 4-cohort `ODAQ` remain `UNMEASURED`. | `MEASURED` / `UNMEASURED` | [docs/scientific-findings.md](../scientific-findings.md#4-psychoacoustic-blind-spots-cross-corpus-listening-validation-and-speedmemory-frontier), [verifyzimtohrli#370](https://github.com/turian/verifyzimtohrli/issues/370#issuecomment-7838735948) |
| **Speed & memory frontier (Modal L4 + `8` vCPU)** | Batched L4 CUDA (`cuda_fused`) reaches **`874.5x` RTF** (`B = 64 × 1 s`, `165.7 MiB`) and **`855.2x` RTF** (`B = 64 × 5 s`, `823.9 MiB`)—**`7.8–9.5×` faster** than single-core Highway SIMD C++ `Pyohrli`. At unbatched `B = 1`, native Highway C++ (`69.6x–111.6x` RTF) beats L4 CUDA (`17.9x–25.2x` RTF) by `2.8–6.2×` and PyTorch CPU (`0.28x` RTF) by `~326×` at `5 s`. | `MEASURED` | [docs/scientific-findings.md](../scientific-findings.md#speed-memory-and-operational-caps-48-khz-mono-modal-l4--8-vcpu-measured), [torchzimtohrli `README.md`](https://github.com/turian/torchzimtohrli/blob/main/README.md#speed-and-memory-frontier) |
| **Independent formal & executable verification** | **48 axiom-audited Lean 4.36.0 theorems** (`verifyzimtohrli@e87bfd3`: `21` alignment + `9` *JASA* 2026 & binary32 boundary + `2` abstract score + `3` `PaperChannels.lean` + `13` `Stress.lean`), including **5 Comparator-frozen model statements** plus **2 Comparator-frozen Aeneas/Charon extracted Rust alignment-step theorems** replayed across **6 independent kernels** (`Lean default`, `Lean paranoid`, `lean4lean`, `nanoda`, `con-leche`, `con-ron`) in **`12–15 min`** parallel clean-sandbox CI under `{propext, Quot.sound, Classical.choice}`, paired with deterministic planted-mistake Rust negative controls and Class A/B/C defect governance. | `OBSERVED` / `MEASURED` | [docs/lean.md](../lean.md), [docs/proof-review.md](../proof-review.md), [verifyzimtohrli#384](https://github.com/turian/verifyzimtohrli/pull/384) |

---

## 2. Motivation & Scope: Why Machine-Precision Reproduction Precedes "Fixing" Zimtohrli

Zimtohrli ([Alakuijala et al., 2025](https://arxiv.org/abs/2509.26133v1); [*JASA Express Letters* 6(10), 105205, Oct 2026](https://doi.org/10.1121/10.0046909)) computes a **full-reference psychoacoustic dissimilarity score** (`1 - NSIM`, where lower values indicate closer perceptual match). Its published numbers are not solely functions of the equations printed in a paper; they are joint artifacts of:

1. **Discretization and algorithmic edge rules** (such as how frames are stepped, how the DTW cost table is walked, or how running `WindowMean` sums accumulate floating-point rounding error),
2. **Hardcoded filterbank tables and empirical parameters** calibrated against the outputs of one specific reference binary on specific listening corpora, and
3. **Runtime arithmetic semantics** (Highway SIMD target selection, FMA contraction, `libm` transcendental rounding, and IEEE-754 binary32 subnormal handling).

When engineers re-implement Zimtohrli in PyTorch or Rust—or "fix" a clear algorithmic defect in the C++ reference—without first reproducing the pinned reference to machine precision and measuring downstream perceptual impact, two failure modes arise:

- **Silent port & build divergence (`OBSERVED` / `MEASURED`):** Even between two Google revisions, the challenge-era PyPI wheel `zimtohrli==0.2.1.post1` (source `ecb24ecb`) diverges from pinned `google/zimtohrli@bca3c9cd` before alignment via a length-dependent stride (`383,403` vs `384,000` filter updates on `8 s`), `float32` DTW delta squaring, an omitted positive-peak guard in `RescaleToMatchEnergy`, and `SIGABRT` heap-corruption crashes on clips shorter than `~90 ms` ([google/zimtohrli#221](https://github.com/google/zimtohrli/issues/221)). Even within `bca3c9cd` alone, switching Highway SIMD targets from `SSE2`/`SSSE3`/`SSE4` to `EMU128`, `AVX2`, `AVX3`, or `SSSE3 + FMA` alters scores on `5–10%` of finite pairs by up to `2 × 2^-24` (`1.19e-7`, up to `1.0%` on a `2 s` `440` vs `445 Hz` tone pair), and enabling FMA contraction under `-march=x86-64-v3` alters `203/564` overlap-window weights ([docs/reference-bugs.md](../reference-bugs.md#cross-isa-and-fma-contraction-self-divergence-across-highway-targets)).
- **Co-adaptation breakage (`MEASURED` correlation drop; co-adaptation mechanism `INFERRED`):** When Zimtohrli's numerical parameters were fitted *around* forward-greedy DTW, replacing forward-greedy alignment with optimal backward DTW without jointly refitting the parameters degrades human listener agreement on both ODAQ-all (`|ρ| -0.015730`) and strictly held-out `mcernak/EARS-EMO-OpenACE` (`|ρ| -0.022695`, LORO P.1401 `r -0.030761`, 95% CI `[-0.0591, -0.0015]`, `MEASURED`).

### Separating non-metric perceptual properties from genuine defects

A parallel source of confusion is treating Zimtohrli as a mathematical metric. Alakuijala et al. describe Zimtohrli as a psychoacoustic similarity metric in the evaluation sense and do not claim that `1 - NSIM` satisfies the mathematical metric axioms (`OBSERVED`). In psychoacoustics, perceptual dissimilarity models are **premetrics or divergences at best**:

- **Directional asymmetry** is expected because simultaneous and temporal auditory masking are anchored to the reference signal.
- **Zero dissimilarity on distinct small perturbations** is compatible with a just-noticeable difference (JND) threshold: in our quiet-impulse control, comparing `2,287` zeros against a single $2^{-21}$ impulse at sample `564` scored `0.0` on Google C++ with different analyzed features and a complete diagonal path (audibility and JND status `UNMEASURED`).
- **Triangle-inequality violations** occur in thresholded perceptual relations (Luce semiorders; Tversky 1977) and are observed numerically on EARS speech (`0.05624 > 0.01856` via an intermediate excerpt; `2,324 / 195,054` violations at `9,024` samples and `34 / 195,054` at `48,000` samples across non-independent overlapping triples from 59 clips of one speaker; listener ratings `UNMEASURED`), as well as in an analytical hand-derived lower bound of `1/200` in the real-valued similarity equations.
- **Non-monotonicity in time-domain MSE** is expected: halving every sample error reduced time-domain MSE by `75%` on a `1 s` generated pair yet raised Zimtohrli dissimilarity from `0.00347` to `0.01246` (`MEASURED`; listener preference `UNMEASURED`).

We still document these non-metric behaviors as **practitioner guardrails** because machine-learning pipelines routinely plug perceptual scores into training losses, nearest-neighbor indices, or symmetry-assuming benchmarks. Crucially, we separate them from **genuine algorithmic and premetric defects**—such as `Zimtohrli::Distance(∅, ∅) = 1.0` (violating empty-clip reflexivity), forward-greedy frame skipping of a 25%-FS late impulse (`0.0` dissimilarity vs `0.00311` forced diagonal) and opposite rankings from mutually-zero clips, and alignment tie-breaking asymmetry (`0.01363` vs `0.00958` on a `5,640`-sample pair) plus strict ranking cycles (`0` cycles found in `32,509` EARS speech triples)—and govern every remediation under a strict **Class A / Class B / Class C** taxonomy (Section 7.3).

---

## 3. Clean-Room PyTorch Reproduction & Unified `1.0` API (`torchzimtohrli`)

`torchzimtohrli` is a clean-room native PyTorch implementation under Apache-2.0 with explicit third-party numerical notices, requiring no Google C++ toolchain at runtime (`OBSERVED`).

### Eliminating silent argument-order swaps

Prior to `1.0`, the top-level `torchzimtohrli` namespace mixed PyTorch/TorchMetrics prediction-first entry points (`zimtohrli(preds, target)`, `Zimtohrli()(preds, target)`) with DSP reference-first entry points (`distance(reference, estimate)`, `distance_batch(refs, ests)`). Because Zimtohrli alignment tie-breaking and perceptual scaling are asymmetric, silent argument swaps materially alter scores (`MEASURED`): swapping a `5,640`-sample pair shifts Google Zimtohrli from `0.01363` to `0.00958` via axial tie-breaking.

Beginning with `1.0`, **every positional tensor entry point strictly follows PyTorch/TorchMetrics `(preds, target)` order** (degraded/estimate first, clean reference second, time on the last axis `[..., T]`, optional `channel_dim=-2` for stereo `[B, 2, T]`). For DSP workflows that prefer explicit reference/degraded naming, `torchzimtohrli` exposes the **strictly keyword-only `zimtohrli_details(*, reference, degraded, ...)` helper**, which rejects positional arguments with `TypeError` (`OBSERVED`).

### `1.0` public API surface (`torchzimtohrli.__all__` = 5 symbols + lazy `__version__`)

| Symbol | Kind | Contract (`OBSERVED`) |
| --- | --- | --- |
| `zimtohrli(preds, target, fs=48_000, *, channel_dim=None, channel_reduction="mean", backend="auto")` | Function | Full-reference psychoacoustic dissimilarity score (`1 - NSIM`, `higher_is_better=False`; lower indicates closer perceptual match). Strict `(preds, target)` positional order. |
| `zimtohrli_details(*, reference, degraded, fs=48_000, channel_dim=None, channel_reduction="mean", backend="auto")` | Function | Keyword-only diagnostic helper returning `ZimtohrliDetails`; rejects positional arguments with `TypeError`. |
| `ZimtohrliDetails` | `NamedTuple` | Typed return container with fields `(distance, mos, channel_distances, sample_rate)`. |
| `zimtohrli_to_mos(distance)` | Function | Maps non-negative Zimtohrli dissimilarity (`Tensor` or `float`) to Google's approximate 1–5 MOS curve from pinned `cpp/zimt/mos.h` (`bca3c9cd`). |
| `Zimtohrli(fs=48_000, *, channel_dim=None, channel_reduction="mean", backend="auto", **kwargs)` | `torchmetrics.Metric` | Stateful metric (`higher_is_better=False`, `is_differentiable=True`, `full_state_update=False`); lazily imported via optional `torchzimtohrli[metrics]`. |

### Pinned `cpp/zimt/mos.h` logistic MOS mapping (`OBSERVED` / `MEASURED`)

In pinned `google/zimtohrli@bca3c9cd` (`cpp/zimt/mos.h`), Google maps dissimilarity `d ≥ 0` to an approximate `1–5` MOS scale via `mos_params = {1.000e+00, -6.799e-09, 6.487e+01}`, `sigmoid(x) = a / (b + exp(c * x))`, and `MOSFromZimtohrli(d) = 1.0 + 4.0 * sigmoid(d) / sigmoid(0)`. Our independent Rust claim in [`tests/mos_mapping.rs`](../../tests/mos_mapping.rs) pins the exact constants, documents binary32 zero-crossing absorption (`|-6.799e-9| < 2^-25`, so `b + 1.0f` rounds to exact `1.0f` in `binary32` whereas `binary64` preserves `b`), and verifies `torchzimtohrli::zimtohrli_to_mos`'s overflow-safe negative-exponent form `1 + 4 * ((1 + b) * exp(-c * d)) / (1 + b * exp(-c * d))`—avoiding `exp(64.87 * d)` binary32 overflow past `d ≈ 1.368` through `d = 100.0`—with exact endpoints (`0.0`/`-0.0 → 5.0`, `1.0`/`100.0 → 1.0`), closed-form midpoint `d = ln(2)/c → MOS ≈ 3.0`, algebraic `f64` equivalence `< 1e-14` across `[0, 1]`, `f32` agreement `≤ 1e-6` against `cpp/zimt/mos.h`, and four planted negative controls (sign flip, `0.1%` slope drift, offset drift, and scale drift).

### SemVer, reference tolerances, compatibility floors, NVRTC fallback, and `206.3×` faster imports

- **API + reference-tolerance SemVer ([`COMPATIBILITY.md`](https://github.com/turian/torchzimtohrli/blob/main/COMPATIBILITY.md), `OBSERVED`):** Across `1.x`, `torchzimtohrli` guarantees public API stability and numerical agreement against the canonical pinned **`google_bca3c9cd`** baseline (anchored to `verifyzimtohrli` numerical budgets), explicitly **not** cross-release bitwise invariance across compiler, PyTorch, BLAS, NVRTC, or GPU architecture changes. Changing `__all__`, argument ordering, return fields, input validation contracts, or the canonical reference profile requires `2.0.0`.
- **Strict fail-closed `[-1, 1]` binary32 boundary contract (`MEASURED`, Class A):** On `torchzimtohrli==0.9.2`, all `8/8` valid binary32 boundary values (`±1.0`, `±0.0`, `±2^-149`, `1 - 2^-24`, `32767/32768`) were accepted and all `5/5` out-of-range or non-finite values (`±(1 + 2^-23)`, `NaN`, `±Inf`) were rejected with `ValueError` (formalized in Lean `VerifyZimtohrli.unit_interval_f32_boundary_contract` and [`tests/jasa_claims.rs`](../../tests/jasa_claims.rs)).
- **Widened installation floors (`MEASURED`, Class A):** `torchzimtohrli` supports **`Python >=3.11,<3.16`** and **`torch>=2.4.0`** (with optional `torchzimtohrli[metrics]` requiring `torchmetrics>=1.9`), passing `863` CPU tests across Python `3.11.18` × Torch `2.4.0`, `2.5.1`, `2.6.0`, and `2.8.0+cpu` ([torchzimtohrli#336](https://github.com/turian/torchzimtohrli/pull/336)), alongside Linux x86-64/arm64, macOS arm64, and Windows x86-64 smoke CI.
- **`206.3×` faster warm imports via lazy `@torch.compiler.disable` (`MEASURED`, Class A):** Replacing eager `@torch.compiler.disable` with static TorchDynamo metadata + `set_code_exec_strategy(SKIP, SKIP)` and lazy delegation reduced warm import median latency (`5` fresh subprocesses on Modal CPU, Python `3.13.18`, PyTorch `2.14.1+cpu`) from `1033.52 ms` to **`5.01 ms`** (**`206.3×`** faster), dropping `torch._dynamo` import side effects from `5/5 → 0/5` while leaving `warnings.filters` untouched and keeping `torch.compile(..., fullgraph=True)` fail-closed on every public entry point ([torchzimtohrli#334](https://github.com/turian/torchzimtohrli/pull/334)).
- **NVRTC SASS/CUBIN compatibility & graceful eager CUDA fallback ([`docs/api.md`](https://github.com/turian/torchzimtohrli/blob/main/docs/api.md#automatic-execution), `OBSERVED`):** For `backend="auto"` on CUDA waveforms of at least `4,096` samples without active gradients, `torchzimtohrli` compiles front-end and alignment kernels directly to device SASS/CUBIN (`--gpu-architecture=sm_XY` via `nvrtcGetCUBIN`) so a host driver older than bundled NVRTC within the same CUDA major release requires no PTX JIT step. It compares `cuDriverGetVersion` against `nvrtcVersion` and inspects `nvrtcGetSupportedArchs` before module load; on an incompatible driver, unsupported `sm_XY`, or non-OOM NVRTC compile/load failure, `backend="auto"` caches the failure per normalized device, emits a single `UserWarning` naming driver, NVRTC, and architecture versions, and falls back cleanly to the eager `"torch"` CUDA path (while explicit `backend="cuda_fused"` or `TORCHZIMTOHRLI_STRICT_CUDA_FUSED=1` fails closed with `RuntimeError`, and CUDA graph capture raises `RuntimeError`).
- **Arithmetic parity hardening (`MEASURED`, Class A):** `_exp_f32` evaluates overlap-window `exp` in `float64` before `float32` rounding, eliminating a `+1 ULP` NVIDIA L4 CUDA `expf` shift at offset `119` (`exponent[119] = 0xc093f8af`) that magnified via `1 - weight` to `128 ULP` in `complement[119]` ([torchzimtohrli#297](https://github.com/turian/torchzimtohrli/pull/297), locked by [`tests/filterbank_window.rs`](../../tests/filterbank_window.rs)); `_nsim._sqrt` evaluates NSIM and stereo RMS square roots in `float64`, fixing `17.4%` Linux x86-64 PyTorch CPU MKL-VML `±1 ULP` divergence and `23.6%` stereo RMS mismatches against correctly rounded SSE2 `sqrtps` ([torchzimtohrli#307](https://github.com/turian/torchzimtohrli/pull/307), locked by [`tests/nsim_sqrt.rs`](../../tests/nsim_sqrt.rs)).

---

## 4. Deep Dive: Forward-Greedy DTW, Co-Adaptation, *JASA Express Letters* (Oct 2026) Audit, and Numerical/Amplitude Hazards

### 4.1 Forward-greedy DTW suboptimality and the Sakoe-Chiba refutation (Class C)

In pinned Google C++ `google/zimtohrli@bca3c9cd` ([`cpp/zimt/zimtohrli.cc:567-618`](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L567-L618); tracked upstream in [google/zimtohrli#223](https://github.com/google/zimtohrli/issues/223)), `DTW` fills the cumulative dynamic-programming cost table forward from `(0, 0)` with diagonal discount `kMul00 = 0.90394786214451761`, and then walks **forward greedily** from `(0, 0)` to the minimum-cost neighbor among `{(i+1, j+1), (i+1, j), (i, j+1)}` until either axis reaches its last frame (`OBSERVED`).

- **Constructive Lean 4 proofs (`OBSERVED`):** In [`VerifyZimtohrli.lean`](../../VerifyZimtohrli.lean) (checked independently against [`Challenge.lean`](../../Challenge.lean) via `VerifyZimtohrli.forward_walk_incomplete_and_suboptimal`), we prove both that for all `0 < diagWeight ≤ axialWeight` on a `3 × 3` matrix the forward walk stops early at `(1, 2) ≠ (2, 2)`, and that for all `0 < diagWeight ≤ axialWeight < 2 * diagWeight` on a `4 × 4` matrix **both** walks reach `(3, 3)` yet forward-greedy takes a strictly suboptimal detour with cost `3 * axialWeight > 2 * diagWeight = dp(3, 3)`.
- **Synthetic and real-audio reachability (`MEASURED`):**
  - On deterministic 12-frame (`6,768`-sample) waveforms ([`tests/dtw_forward_walk.rs`](../../tests/dtw_forward_walk.rs)), `two_burst_detour_12f` stops early at `(7, 11)` vs backward `(11, 11)`, incurs higher DTW cost (`75.056` vs `67.837`), and *lowers* distance from backward `0.011889` (`0x3c42cb80`) to forward `0.005558` (`0x3bb62180`); `suboptimal_same_endpoint_12f` reaches `(11, 11)` in 14 vs 13 steps (cost `73.458` vs `60.811`) and raises distance from backward `0.004973` (`0x3ba2f800`) to forward `0.009105` (`0x3c152e40`). On both witnesses, `torchzimtohrli` matches `bca3c9cd` forward walk to `0 ULP`.
  - On permissive FSD50K (`133` clips `1–6 s`, `399` constructed pairs): `133/133` diverge and stop early under `60 ms` onset shift (up to `6.86×` distance shift on clip `17012`), `133/133` diverge and stop early under `2%` tempo speedup, and **`130/133`** diverge and incur strictly higher DTW cost under a `50 ms` mid-clip silence dropout with zero time shift—of which **`117`** reach `(N - 1, M - 1)` (up to `3.73×` distance / `5.44×` cost on clip `16152`) and **`13` stop early** by up to `236` frames / `2,773 ms` (including `59` frames / `693.25 ms` omitted with `12.21×` cost on clip `1910`).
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
| **Modified NSIM patch & clamp (Sec. 3.3)** | Default **`5 × 5`** patch; structural term clamped at `C_8 = 0.633`, raised to `P_1 = 0.258` (non-differentiable kink at `s = C_8`) | Default **`8 × 5`** patch with matching clamp/power | `OBSERVED` / `MEASURED` — clamp kink in Lean (`nsim_structural_clamp_kink`) + Rust; `5 × 5` vs `8 × 5` patch-support observability in Rust [`tests/jasa_claims.rs:503`](../../tests/jasa_claims.rs#L503) |

### 4.3 `_TrailingSum` cancellation, resonator subnormal limit cycle, out-of-range OOM cliff, and framing/numerical hazards

- **Shared `float32` prefix-sum cancellation (`WindowMean` / `_TrailingSum`, `MEASURED`, Class B):** Running `float32` prefix-sum subtraction in `cpp/zimt/zimtohrli.h:395-481` lets expired spikes corrupt later quiet windows (`var_a` drift `0.75–3.00`, `128/128` causally disconnected cells corrupted, up to `0.08396` distance drift on stage spikes). Even on valid `17 s` (`816,000`-sample) `[-1, 1]` waveforms, prefix sums grow to `~3.22e5`, yielding `1.85e-2` peak `var_a` drift and shifting final distance by up to **`4.77e-7`** (`8` ULP, `5×` relative on a `0.5 s` burst + `16.5 s` quiet tail) vs `float64` or direct `float32` active-window sums. `torchzimtohrli` intentionally mirrors `_TrailingSum` in forward for `0 ULP` Google parity while keeping `backward` and `jvp` strictly local via `_window_sum` ([torchzimtohrli#337](https://github.com/turian/torchzimtohrli/pull/337), locked by [`tests/window_rounding.rs`](../../tests/window_rounding.rs)).
- **Resonator `binary32` subnormal limit cycle & Intel Xeon slowdown (`MEASURED`, Class A, [`docs/reference-bugs.md`](../reference-bugs.md#binary32-ear-drum-resonator-subnormal-limit-cycle), [`tests/resonator_subnormal.rs`](../../tests/resonator_subnormal.rs), [torchzimtohrli `docs/filterbank.md`](https://github.com/turian/torchzimtohrli/blob/main/docs/filterbank.md#subnormal-decay-on-intel-cpus)):** On a `48,000`-sample unit impulse followed by digital silence, the ear-drum recurrence (`MUL0 = 0x3f78_5e2d`, `MUL1 = 0xbcb4_fca2`, `RESONATOR_0 = 0xbbf9_d8ad`, under `-ffp-contract=off`) enters binary32 subnormals at zero-based sample `5,086`, produces **`42,592 / 48,000` (`88.733%`)** subnormal drive samples, and locks at sample **`6,319`** into a permanent **44-sample binary32 subnormal limit cycle** (`acc0 ∈ [-16, +16] · 2^-149`, `acc1 ∈ [-108, +112] · 2^-149`), continuously injecting subnormals into all `128` rotator bands. On Intel Xeon CPUs without flush-to-zero, hardware microcode assists slowed `frame_energy` and scoring by up to **`~4.1×`** relative to white noise (`2.1×–4.1×` summary in `torchzimtohrli/docs/filterbank.md`; `4.07×–4.12×` on GitHub Actions and `2.11×` `frame_energy` / `2.57×` scoring on Modal x86-64 CPU in [torchzimtohrli#208](https://github.com/turian/torchzimtohrli/issues/208)), whereas AMD EPYC (`1.00×–1.01×`), Apple arm64 (`0.86×–0.96×`), and NVIDIA L4 CUDA (`0.997×` fused on eight lanes, `1.008×` eager on one lane) showed no slowdown. A planted flush-to-zero (FTZ) negative control preserves bit-identical `(acc0, acc1)` states for every sample `< 5,086`, yields `0` subnormal drives, and freezes into a period-1 non-subnormal fixed point below `2^-126 / |MUL1|`. Because `_perceptual._NOISE` has a minimum floor of `744,465.62` (ULP `0.0625`, `> 10^36×` above subnormals), caller-side `torch.set_flush_denormal(True)` restores `1.00×–1.01×` runtime with `0 ULP` score change on measured unit-impulse, white-noise, and ambient-state batches without mutating ambient process state inside the library.
- **Out-of-range amplitudes, exact C++ OOM cliff, and `±32768` hazard (`MEASURED`, Class A):**
  - Across `10` adversarial `±1.0` stereo pairs (`8 s` and `17 s`), pinned `google/zimtohrli@bca3c9cd` returned finite distances (`10/10`) matching `torchzimtohrli==0.9.2` within `≤ 1` ULP (`0.0` on `9/10`, `5.9605e-8` on `17 s` sine); across `80/80` overshoot-clipped pairs, `torchzimtohrli==0.9.2` matched `Pyohrli(clip(raw))` within `≤ 2` ULP (`≤ 1.19e-7`).
  - Bisecting out-of-range finite inputs (`1 s` mono `48 kHz`, `RLIMIT_AS = 4 GiB`) locates the exact `std::bad_alloc` OOM cliff—triggered when overflow in `IncrementAndAccumulateRotators` feeds `+Inf`/`NaN` into `DTW`'s strict `< DBL_MAX` loop—at **`3.803042×10^12`** (`2^41.7903`, `sine_1khz` `both_scaled`) through **`8.069231×10^12`** (`2^42.8756`, `est_only_scaled`).
  - Unnormalized `int16`-as-`float32` (`±32768.0`) stays finite yet silently corrupts `Pyohrli` scores vs normalized `[-1, 1]` by up to **`0.013947`** (`est_only`) / **`0.011485`** (`both_scaled`), and diverges vs hard-clipped `[-1, 1]` by up to **`86.3%`** (`est_only`) / **`435.4%`** (`both_scaled`). Conversely, silent clipping distorts mild `1.01×` gain overshoot by up to **`94.5%`** relative (`|raw − clip| / clip`), and Go CLI `ffmpeg` (`WAV → FLAC → pcm_s16le / 32768`) shifts `odaq_clapping` by `7.736e-4`, supporting `torchzimtohrli`'s strict fail-closed `ValueError` outside `[-1, 1]`.
- **Whole-signal vs streaming framing beyond `17 s` and stochastic precision hotspots (`MEASURED`, Class B):** Beyond `torchzimtohrli`'s `816,000`-sample (`17 s`) cap, Google's `SpectrogramSteps` (`float32` ratio) disagrees with streaming `ChunkedAnalyzer` at `16,777,309` samples (dropping a nonzero final row) and `25,233,924` samples (appending a zero row), flipping distance from `0` to positive. Under `Verificarlo` `PRISM SR` (`t = 24`) and native Clang 20 `NSan`, six `binary32` precision-loss sites (`414 ULP` init loss in `Rotators`, resonator cancellation, rotator accumulation, DTW shadow `fcmp` flips, `WindowMean`, and `1.0f - NSIM` cancellation yielding `2^-24` on identical silence) account for `20%–50%` stochastic spread on burst/impulse pairs while `torchzimtohrli` matches Google C++ to `0 ULP` on top `DFuzz` witnesses.

---

## 5. Psychoacoustic Blind Spots & Open Human Listening Validation

### 5.1 Deterministic 69-probe psychoacoustic blind-spot suite (`MEASURED`)

We evaluated `69` deterministic `48 kHz` probes (`3.0 s` harmonic+chirp+transient signals at `-6 dBFS`, plus `10 s` late-corruption probes) across `torchzimtohrli==0.9.2` and pinned C++ `Pyohrli` `bca3c9cd` SSE2. Parity checks passed across every probe: `torchzimtohrli` CPU matched C++ `Pyohrli` to `0.0` on `65/69` probes (max `5.96e-8`, `1` ULP `f32`) and L4 CUDA `cuda_fused` matched CPU to `0.0` on `69/69`. (For companion 2f-model scores on the same `69` probes, see [the companion 2f-model technical report](https://github.com/turian/verify2fmodel/blob/main/docs/report/report.md).)

| Behavior | Representative probe(s) | `torchzimtohrli` (`0.9.2`, lower = closer) | Practitioner takeaway |
| --- | --- | --- | --- |
| **Identity & silent reference** | `(x, x)` / `(0, 0)` / `(0, x)` / `(x, 0)` | `0.0` / `0.0` / `0.050722` / `0.050722` | Detects silent-reference injection and silent-estimate dropout symmetrically (`0.050722`) |
| **Polarity & stereo polarity blindness** | `(x, -x)` and stereo `(L, -R)` | **`0.000000`** / **`0.000000`** | Completely blind to mono polarity inversion and single-channel stereo polarity flip (squared band energies + independent channel scoring) |
| **Pure sample delay** | `16` / `48` / `240` (`5 ms`) / `480` (`10 ms`) / `4800` (`100 ms`) samp | `0.000005` / `0.000048` / **`0.000862`** / **`0.000223`** / `0.003392` | Non-monotonic `3.9×` dip at `480` vs `240` samp (near one `564`-sample / `11.75 ms` frame stride; hypothesis `INFERRED`) |
| **Monotonic degradations** | AWGN `60 → 0 dB`; LPF `16 → 3.5 kHz`; clip `-9 → -18 dBFS` | `0.000014 → 0.033669`; `0.000013 → 0.019881`; `0.002229 → 0.020945` | Strictly monotonic on SNR, low-pass cutoff, and hard clipping |
| **Simultaneous masking** | `1 kHz` masker + `1.05 kHz` in-band vs `4.0 kHz` out-of-band (`-36 dBFS`) | `0.000004` vs `0.011692` (`~2,900×`) | Strong in-band simultaneous masking selectivity |
| **Joint SPL / level dependence** | Fixed `20 dB` SNR scaled `-12` / `-36` / `-48 dBFS` | `0.014614` / `0.007133` / `0.000872` (`17×` drop) | Not level-invariant: quieter playback pushes distortion into the absolute loudness noise floor |
| **Late corruption (`10 s`)** | `3 s` clean + `7 s` noise (aligned / `2.55 s` drift) | `0.021358` / `0.025449` (`0–1` unvisited of `852` frames) | Sustained late corruption is detected (`1,494` / `1,590` forward-greedy steps reach frame `851`) |
| **Triangle-inequality probes** | `tri2_snr`: `d(x,20)+d(20,10)` vs `d(x,10)`; `tri3_gain`: `d(x,0.9x)+d(0.9x,0.5x)` vs `d(x,0.5x)` | `0.018883 < 0.023715` (`+25.6%`); `0.000346 < 0.000414` (`+19.7%`) | Concrete subadditivity violations confirmed identically across CPU, L4 CUDA, and C++ `Pyohrli` |

### 5.2 Open cross-corpus human listening validation (`MEASURED` & explicit `UNMEASURED`)

All audio corpora were staged strictly inside ephemeral Modal containers; zero third-party audio or listening ratings are committed. Metrics are sign-aligned so positive values indicate agreement with human ratings (`-ρ`, `-τ_b`, `-r` for `torchzimtohrli`). ITU-T P.1401 fits use globally monotonic cubic polynomials (in-sample and out-of-fold LORO / `10`-fold group CV); `95%` CIs use source-clustered bootstrap (`B = 2,000` rank/linear, `200–400` P.1401, seed `42`). For companion 2f-model scores and paired comparisons on the same open corpora, see [the companion 2f-model technical report](https://github.com/turian/verify2fmodel/blob/main/docs/report/report.md).

| Corpus (domain, `N`, `K` clusters) | Exposure (`torchzimtohrli`) | Global `\|ρ\|` [95% CI] | Within-trial `\|ρ\|` | Global `\|τ_b\|` [95% CI] | Raw `\|r\|` | P.1401 `r` (LORO) | P.1401 RMSE (LORO) |
| --- | --- | --- | ---: | --- | ---: | --- | --- |
| **`mcernak/EARS-EMO-OpenACE`** (`48 kHz` emotional speech codecs, `N=144`, `K=36`, no anchors) | held-out | `0.7437` `[0.677, 0.802]` | `0.7000` | `0.5215` `[0.462, 0.586]` | `0.7850` | `0.7949` (`0.7845`) | `14.27` (`14.60`) |
| **`NISQA_TEST_FOR`** (`48 kHz` VoIP/noise/codecs, `N=240`, `K=240`, `80` len mismatches) | held-out | `0.6392` `[0.548, 0.716]` | `0.0833` | `0.4611` `[0.390, 0.528]` | `0.6348` | `0.7004` (`0.6860`) | `0.618` (`0.630`) |
| **`NISQA_TEST_P501`** (`48 kHz` P.501 speech/VoIP, `N=240`, `K=4`, `96` len mismatches) | held-out | `0.7007` `[0.697, 0.705]` | `0.2899` | `0.5173` `[0.508, 0.528]` | `0.6378` | `0.7585` (`0.7541`) | `0.663` (`0.669`) |

#### `SEBASS-DB` source separation (`torchzimtohrli` overlap-marked; global `|ρ|` `MEASURED`, Kendall/P.1401/CIs `UNMEASURED` due to worker timeout)

| `SEBASS-DB` subset | `N` | Exposure (`torchzimtohrli`) | `torchzimtohrli` Global `\|ρ\|` |
| --- | ---: | --- | ---: |
| `SASSEC` | `168` | overlap-marked | `0.8797` |
| `SiSEC08` | `140` | overlap-marked | `0.8414` |
| `SiSEC18` | `120` | overlap-marked | `0.6858` |
| `SAOC` | `276` | overlap-marked | `0.8044` |
| `PEASS-DB` | `70` | overlap-marked | `0.5202` |

The historical `210`-trial ODAQ baseline (`|ρ| = 0.836879`, exposed to Google's upstream tuning) is analyzed in full in Section 4.1.

#### Explicitly `UNMEASURED` scope

- **`WASPAA 2025 Metrics Bake-Off`** (Zenodo `15843080` / `24332144`): `UNMEASURED` — Zenodo returned `HTTP 403 Forbidden` to Modal cloud egress IPs; per policy no anti-bot workaround was attempted.
- **Joint parameter refit under optimal backward DTW:** `UNMEASURED` — whether refitting Zimtohrli's filterbank/NSIM weights around optimal backward DTW recovers or exceeds `bca3c9cd`'s held-out `EARS-EMO-OpenACE` correlation remains open.
- **Full 4-cohort `ODAQ-Collection` listener statistics:** `UNMEASURED` in this sweep (`692` pairs scored before worker timeout, uncovering `24` real stereo clips exceeding `torchzimtohrli==0.9.2`'s `816,000`-sample / `17.0 s` guard; the `210`-trial baseline is reported in Section 4.1).
- **Remaining mechanistic probes:** *JASA* Oct 2026 VoR PDF Eqs. 3–4 MathML (`HTTP/2 403`), `SEBASS-DB` bootstrap CIs and ITU-T P.1401 fits, temporal forward/backward masking offsets, resampler variance (`soxr` vs `torchaudio` vs `scipy`), and targeted 1-ULP DTW tie-break discontinuity audits.

---

## 6. Speed & Memory Frontier

We benchmarked `torchzimtohrli==0.9.2` alongside pinned native C++ `Pyohrli` (`google/zimtohrli@bca3c9cd`, single-core Highway dynamic SIMD AVX-512/NEON and portable SSE2) on `48 kHz` mono audio in ephemeral Modal containers (`NVIDIA L4 sm_89`, `8` allocated vCPU / `16 GiB` RAM, `torch 2.16.0+cu132`, CUDA `13.2`, `g++ 13.3.0`), reporting warm median latency (`ms`), throughput (`RTF = B × D / wall_s`), and peak CUDA allocation (`torch.cuda.max_memory_allocated()`, `MiB`) (`MEASURED`):

| Implementation / Device | `B=1, 1 s` | `B=1, 5 s` | `B=1, 10 s` | `B=8, 5 s` | `B=32, 5 s` | `B=64, 1 s` | `B=64, 5 s` | `B=64, 10 s` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`torchzimtohrli` `0.9.2` L4 CUDA (`cuda_fused`)** | `55.8 ms` (`17.9x`, `2.6 MiB`) | `205.8 ms` (`24.3x`, `13.1 MiB`) | `396.6 ms` (`25.2x`, `26.3 MiB`) | `284.7 ms` (`140.5x`, `103.5 MiB`) | `313.0 ms` (`511.3x`, `413.0 MiB`) | **`73.2 ms` (`874.5x`, `165.7 MiB`)** | **`374.2 ms` (`855.2x`, `823.9 MiB`)** | `ValueError` (`>384k` samp/ch cap) |
| **`torchzimtohrli` `0.9.2` CPU (`8` thr)** | `3,578 ms` (`0.28x`) | `18,168 ms` (`0.28x`) | `36,583 ms` (`0.27x`) | `20,046 ms` (`2.00x`) | `25,184 ms` (`6.35x`) | `6,818 ms` (`9.39x`) | `36,318 ms` (`8.81x`) | `ValueError` (`>384k` samp/ch cap) |
| **`torchzimtohrli` `0.9.2` CPU (`1` thr)** | `3,537 ms` (`0.28x`) | `18,047 ms` (`0.28x`) | `36,160 ms` (`0.28x`) | — | — | — | — | — |
| **C++ `Pyohrli` SSE2 (`1` thr)** | `24.5 ms` (`40.9x`) | `135.9 ms` (`36.8x`) | `293.2 ms` (`34.1x`) | — | — | — | — | — |
| **C++ `Pyohrli` Highway SIMD (`1` thr)** | **`8.96 ms` (`111.6x`)** | **`55.3 ms` (`90.5x`)** | **`143.8 ms` (`69.6x`)** | — | — | — | — | — |

### Honest `B = 1`, autograd, and operational caveats (`MEASURED`)

- **Batched GPU wins decisively:** `torchzimtohrli==0.9.2` L4 CUDA (`cuda_fused`) beats single-core Highway SIMD C++ `Pyohrli` by **`7.8–9.5×`** (`874.5x` RTF at `B = 64 × 1 s`, `165.7 MiB`; `855.2x` RTF at `B = 64 × 5 s`, `823.9 MiB`). On an earlier end-to-end stereo checkpoint (`32` eight-second stereo pairs including host transfer and validation on a `4`-vCPU Intel guest), `torchzimtohrli` L4 took `1.312 s` (`195.1` stereo audio-s/s) vs `2.163 s` for `4` Google CPU workers (`1.65×` faster).
- **Unbatched `B = 1` crossover:** At `B = 1`, native single-core Highway C++ `Pyohrli` (`69.6x–111.6x` RTF) beats `torchzimtohrli` L4 CUDA (`17.9x–25.2x` RTF) by **`2.8–6.2×`**, and `torchzimtohrli` CPU (`0.28x` RTF) is **`~326×` slower at `5 s`** (`18,047 ms` vs `55.3 ms`). On the earlier `8 s` stereo checkpoint, `4` Google CPU workers also beat the L4 at `14` (`1.047 s` vs `1.204 s`) and `16` (`1.086 s` vs `1.200 s`) pairs before the L4 crossed over at `32` pairs.
- **Autograd & operational extent caps:** `torchzimtohrli==0.9.2` caps `B > 28` channel pairs at `384,000` samples/ch (`8 s`, rejecting `B = 32 × 10 s` and `B = 64 × 10 s`) and caps all inputs at `816,000` samples/ch (`17.0 s`, rejecting `24` real stereo clips in `ODAQ-Collection`). Forward+backward autograd on NVIDIA L4 CUDA is hard-capped at `B*C*T <= 16,384` (`0.341 s` at `48 kHz`) and takes `12,560 ms` (`0.027x` RTF, `49.7 MiB` VRAM on L4) because autograd falls back to un-fused PyTorch.

---

## 7. Independent Formal & Executable Verification Architecture (`verifyzimtohrli`)

Every verifier tool, test, and adapter in `verifyzimtohrli` is written strictly in **Rust** (`1.100.1`) and **Lean 4** (`4.36.0`, `Std` only, zero external Lake packages in the core models), keeping independent expectations completely outside the `torchzimtohrli` wheel (`OBSERVED`).

### 7.1 Forty-eight axiom-audited Lean 4 theorems; 5 Comparator-frozen model statements replayed on six kernels (`OBSERVED`, pinned to `verifyzimtohrli@e87bfd3`)

| Module / suite (`verifyzimtohrli@e87bfd3`) | Axiom-audited model theorems | Comparator-frozen (6-kernel replay) | Scope & independent frozen `Challenge.lean` targets |
| --- | ---: | ---: | --- |
| **`VerifyZimtohrli.lean` — Alignment model** | **21 audited** | **2 statements** | `diagonal_priority` and `forward_walk_incomplete_and_suboptimal` (bundling `forward_walk_incomplete_endpoint` on `3 × 3` grids and `forward_walk_strictly_suboptimal` on `4 × 4` grids); plus `from_origin`, `runWalk_spec`, `route_unique`, `fuel_required`, `zero_fuel_rejected`, `tie_mutation`, and `forced_tail_rejected`. |
| **`VerifyZimtohrli.lean` — *JASA* 2026 & binary32 boundary** | **9 audited** | **1 statement** | `jasa_and_unit_interval_claims` (bundling `gammatone_decay_strict_bounds_and_monotone`, `glasberg_moore_erb_strict_order`, `level_norm_contraction_vs_reversal`, 4-way DTW norm separation and `p` vs `2p` distinctness, `dtw_diagonal_discount_unique_minimizer`, `monotone_path_full_diagonal_unique`, structural clamp kink at `C_8 = 0.633`, and `unit_interval_f32_boundary_contract`; `5 × 5` vs `8 × 5` NSIM patch-support observability is checked in Rust [`tests/jasa_claims.rs:503`](../../tests/jasa_claims.rs#L503)). |
| **`VerifyZimtohrli.lean` — Abstract score implications** | **2 audited** | **2 statements** | `mutual_zero_substitution` (directed triangle inequality implies mutual-zero interchangeability) and `ranking_cycle_obstruction` (strict ranking cycle rules out any rank-preserving symmetric score). |
| **`PaperChannels.lean` — Stereo reductions** | **3 audited** | `0` (audited outside `comparator.json`) | Exact arithmetic relationships among paper L2, CLI RMS, and arithmetic mean channel reductions (`unequal_channels`, etc.). |
| **`Stress.lean` — Hypothesis necessity & stress** | **13 audited** | `0` (audited outside `comparator.json`) | Refutation families checked definitionally equal (`rfl`) to theorem types, auto-implicit guard checks, `runWalk_local`, `runWalk_fuel_stable`, and an explicit `example` witnessing `monotone_path_full_diagonal_unique`. |
| **Model total (`verifyzimtohrli@e87bfd3`)** | **48 axiom-audited theorems** | **5 statements** | Replayed via `lake comparator --paranoid` inside clean Bubblewrap `0.13.1` sandboxes across **6 independent kernels** (`Lean default`, `Lean paranoid`, **`lean4lean`**, **`nanoda`**, **`con-leche`**, **`con-ron`**) in **`12–15 min`** parallel CI (`12m21s` replay / `14m51s` total job in [PR #384](https://github.com/turian/verifyzimtohrli/pull/384), down from `22m15s` / `24m35s` serial). |
| **`extraction/StepRefinement.lean` (separate Rust extraction suite)** | — (separate Aeneas/Charon workflow) | **2 extracted statements** | `VerifyZimtohrli.Extracted.step_interior` and `VerifyZimtohrli.Extracted.step_boundary` extracted from `src/alignment_step.rs` via pinned Charon/Aeneas, independently replayed across all 6 kernels (`extraction/comparator.json`) with `if rd → if !rd` branch-mutation control. |

### 7.2 Soundness defenses & planted-mistake Rust negative controls (`OBSERVED` / `MEASURED`)

- **Three-axiom policy & escape ban:** Both Comparator and `check_axioms` permit only `{propext, Quot.sound, Classical.choice}` (our constructive proofs use only `[propext, Quot.sound]`), disable `autoImplicit` and `relaxedAutoImplicit` globally, lexically scan all four core Lean files for `41` forbidden escape and metaprogramming forms (`sorry`, `admit`, `unsafe`, `partial`, `native_decide`, `axiom`, `#eval`, macros, etc.), and reject all **5** provable statement weakenings (for example, adding `r = e` to `diagonal_priority`), a changed selector, and an undeclared fourth axiom before rechecking the restored original in the same clean sandbox (`scripts/check_statement.rs`).
- **Cross-language Rust/Lean & extraction mutation controls:** `walk_bridge` + `scripts/WalkBridge.lean` cross-check complete routes on `689` small grids between Rust and Lean. For extracted Rust, flipping `if rd → if !rd` in `src/alignment_step.rs`, regenerating Lean via pinned Charon/Aeneas, and re-running proves that the mutant returns `(1, 0)` natively, satisfies `StepMutant.lean`, and breaks `step_interior` before restoring byte-identical Lean (`docs/proof-review.md`).
- **Executable Rust claims with planted negative controls:** Every reference or PyTorch bug is locked into a deterministic Rust check with a negative control proving the check can fail:
  - [`tests/dtw_forward_walk.rs`](../../tests/dtw_forward_walk.rs) (matrix + 12-frame waveform witnesses with backward-traceback mutants),
  - [`tests/jasa_claims.rs`](../../tests/jasa_claims.rs) (*JASA* 2026 deltas + binary32 `[-1, 1]` boundary contract),
  - [`tests/resonator_subnormal.rs`](../../tests/resonator_subnormal.rs) (44-sample subnormal limit cycle + FTZ negative control),
  - [`tests/mos_mapping.rs`](../../tests/mos_mapping.rs) (pinned `cpp/zimt/mos.h` logistic mapping + 4 parameter-drift controls),
  - [`tests/filterbank_window.rs`](../../tests/filterbank_window.rs) (`564`-word overlap-window SHA-256 digests + `+1 ULP` offset-119 control),
  - [`tests/nsim_sqrt.rs`](../../tests/nsim_sqrt.rs) (SSE2 `sqrtps` vs MKL-VML `±1 ULP` witness),
  - [`tests/window_rounding.rs`](../../tests/window_rounding.rs) (prefix-sum eviction rounding witness),
  - plus `RLIMIT_AS` allocator canary, Highway `SSE2`/FMA build canary (`adapters/reference/build.rs`), and 64-lowercase-hex `setup-uv` checksum enforcement (`scripts/dependencies.rs`).
- **Explicit trust boundary:** Lean proofs cover discrete models and the extracted Rust alignment step under their stated ordering/domain assumptions; floating-point PyTorch and CUDA kernels, framework autograd, and human listening utility are verified empirically rather than formally proved.

### 7.3 Defect remediation taxonomy (Class A / Class B / Class C)

| Class | Definition | Zimtohrli examples | Default policy |
| --- | --- | --- | --- |
| **Class A** | Safe default fixes with zero valid-domain shift under a fixed runtime configuration | Out-of-range/non-finite OOM guards, empty-clip rejection (`Distance(∅, ∅) = 1.0`), direct C++ helper preconditions, `compare.cc` in-place reference reuse, `_exp_f32` / `_nsim._sqrt` IEEE-754 parity fixes, pinned Highway `SSE2` + `-ffp-contract=off`, caller-FTZ documentation for the resonator subnormal limit cycle | Apply by default in `1.x` |
| **Class B** | Genuine DSP/numerical/specification discrepancies that shift valid-domain scores | `WindowMean` / `_TrailingSum` `float32` prefix-sum cancellation (`4.77e-7` on `17 s` valid audio, `0.08396` on stage spikes), `ChunkedAnalyzer` vs whole-signal `Analyze` framing beyond `17 s` | Preserve canonical `google_bca3c9cd` default; expose only as explicit opt-in mechanistic profiles after cross-corpus evaluation |
| **Class C** | Co-adapted algorithmic or model-definition changes | Forward-greedy vs optimal backward DTW ([google/zimtohrli#223](https://github.com/google/zimtohrli/issues/223)), *JASA* 2026 Eqs. 3–4 nonlinear resonator ([google/zimtohrli#218](https://github.com/google/zimtohrli/issues/218)), `RescaleToMatchEnergy` level normalization | Keep canonical pinned profile (`google_bca3c9cd`); require joint parameter refitting and a new named profile / major version |

---

## 8. Limitations, Threats to Validity, and Planned Upstream Engagement

### 8.1 Limitations and threats to validity

1. **Numerical parity ≠ listening validity or training utility:** Matching pinned `google/zimtohrli@bca3c9cd` to `≤ 1` ULP on `±1.0` adversarial pairs and 69 probes (`≤ 2` ULP on overshoot-clipped pairs) and checking local derivatives establishes no claim about unseen listener preference or perceptual loss training effectiveness (training utility remains `UNMEASURED`).
2. **Open gradient boundaries (`MEASURED`):** In `torchzimtohrli`, backpropagation is hard-capped at `16,384` samples per input tensor (`0.341 s` mono at `48 kHz`), and two `1,137`-sample gradient checks remain unresolved on CPU and NVIDIA L4. At exact clamp endpoints (`1.0`), PyTorch's clamp subgradient changed from `1` (`torch 2.4–2.13`) to `0` (`torch >=2.14`).
3. **Corpus exposure & sampling caveats:** `ODAQ` was exposed during Google's upstream Zimtohrli tuning and is used strictly for numerical parity and sensitivity analysis, never unseen generalization. `NISQA_TEST_P501` has only `K = 4` independent speaker/condition clusters, `SEBASS-DB` is overlap-marked for Zimtohrli, and EARS axiom/cycle sweeps used non-independent overlapping triples from `59` clips of one speaker.
4. **Access-blocked & deferred evaluations (`UNMEASURED`):** `WASPAA 2025 Metrics Bake-Off` (Zenodo `403`), *JASA Express Letters* Oct 2026 VoR MathML Eqs. 3–4 (Cloudflare `403`), full 4-cohort `ODAQ-Collection`, joint backward-DTW parameter refitting, and `SEBASS-DB` bootstrap CIs / P.1401 fits remain explicitly `UNMEASURED`.

### 8.2 Planned upstream engagement (held until `1.0` public launch)

> **Status: Held.** No upstream issues, comments, or pull requests are opened until the paired `v1.0.0` packages and public GitHub Pages technical report are finalized and published.

Upon `v1.0.0` launch, we plan targeted, evidence-backed engagement with Google Zimtohrli ([google/zimtohrli#223](https://github.com/google/zimtohrli/issues/223) and [#218](https://github.com/google/zimtohrli/issues/218)):

1. **Out-of-range OOM reachability:** Private safety disclosure if warranted for the `DTW` strict `< DBL_MAX` OOM cliff (`3.80×10^12`–`8.07×10^12`).
2. **Forward-greedy DTW co-adaptation evidence (`#223`):** A respectful technical comment sharing our 5-way DTW decomposition and co-adaptation warning (highlighting that switching without refitting alters `96.7%` of ODAQ trials and drops held-out `EARS-EMO-OpenACE` LORO `r` by `-0.0308`, 95% CI `[-0.0591, -0.0015]`).
3. **Resonator specification clarification (`#218`):** Sharing our *JASA Express Letters* (Oct 2026) delta findings regarding the linear `bca3c9cd` resonator vs Eqs. 3–4.
4. **Minimal Class A PRs:** Empty-clip reflexivity (`Distance(∅, ∅)`), non-finite/OOM DTW loop guard, and `compare.cc` in-place reference reuse.

---

## 9. References & Artifacts

### Primary literature & standards

1. J. Alakuijala, M. Zond, et al., *"Zimtohrli: A New Psychoacoustic Audio Similarity Metric,"* preprint [`arXiv:2509.26133v1`](https://arxiv.org/abs/2509.26133v1) (Sep 2025).
2. J. Alakuijala et al., *"Zimtohrli: A psychoacoustic audio similarity metric,"* *JASA Express Letters* 6(10), 105205, [`doi:10.1121/10.0046909`](https://doi.org/10.1121/10.0046909), `PMID: 42937451` (Oct 2026, CC BY 4.0).
3. ITU-T Recommendation P.1401, *"Methods, metrics and procedures for statistical evaluation, qualification and comparison of objective quality prediction models."*
4. M. Torcoli et al., *ODAQ: Open Dataset of Audio Quality*, [`Zenodo:10405774`](https://zenodo.org/records/10405774); J. Richter et al., *EARS Dataset*, [`arXiv:2406.06185`](https://arxiv.org/abs/2406.06185) (2024); `mcernak/EARS-EMO-OpenACE` (`@31acd607eb4fb1d136677fab2aa6ced0af0e1194`).
5. A. Tversky, *"Features of similarity,"* *Psychological Review* 84(4), 327–352 (1977).

### Pinned upstream artifact & archive SHA-256 registry (`OBSERVED`)

| Artifact | Pin / URL | Digest scope & toolchain | `SHA-256` |
| --- | --- | --- | --- |
| `google/zimtohrli` reference source tarball | [`bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94`](https://github.com/google/zimtohrli/tree/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94) | Source tarball digest; GCC `14.2.0` (`-O3 -march=x86-64 -ffp-contract=off -DHWY_COMPILE_ONLY_STATIC`) | `1b0c4aa97f306eab1d8773e1e9aaa201a713e4436aa0dee70e0b9a9e7b8a5e91` |
| `google/highway` SIMD dependency tarball | [`7fff3c667fb62475cdfb2b6c441452c8223c1a67`](https://github.com/google/highway/tree/7fff3c667fb62475cdfb2b6c441452c8223c1a67) | Source tarball digest; static `SSE2` target | `609c611e6445bb7bf80a6c426a771ecb34b91fbc9cc207b21f81df31af93cc56` |
| Reference build container | `docker.io/library/gcc:14.2.0-bookworm` | Container image digest; GCC `14.2.0`, glibc `2.36` | `82549aa8f90ada3236a8be70c74543132a76662ef33f0c3271ed802b81584a82` |
| Historical PyPI proxy (`zimtohrli==0.2.1.post1`) | CPython 3.13 Linux x86-64 wheel (source `ecb24ecb`) | Prebuilt PyPI wheel digest | `be6fbb52bc5967970a0dd5159b32812c9dbf7e8d6c9ef85b1b05afc0cf1db05b` |

### Project repositories, primary ledgers, and companion report

- **PyTorch implementation:** [torchzimtohrli](https://github.com/turian/torchzimtohrli) ([`COMPATIBILITY.md`](https://github.com/turian/torchzimtohrli/blob/main/COMPATIBILITY.md), [`docs/api.md`](https://github.com/turian/torchzimtohrli/blob/main/docs/api.md), [`docs/filterbank.md`](https://github.com/turian/torchzimtohrli/blob/main/docs/filterbank.md))
- **Companion Rust & Lean 4 verifier:** [verifyzimtohrli](https://github.com/turian/verifyzimtohrli) ([scientific findings](../scientific-findings.md), [reference bugs](../reference-bugs.md), [Lean guide](../lean.md), [proof review](../proof-review.md))
- **Companion 2f-model technical report:** [verify2fmodel `docs/report/report.md`](https://github.com/turian/verify2fmodel/blob/main/docs/report/report.md) · [interactive HTML edition](https://github.com/turian/verify2fmodel/blob/main/docs/report/index.html)
