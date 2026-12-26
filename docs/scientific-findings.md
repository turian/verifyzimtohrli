# Scientific findings and benchmark characterization

This page summarizes eight scientific and benchmark studies of pinned Google C++ `google/zimtohrli` (`bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94`), [torchzimtohrli](https://github.com/turian/torchzimtohrli) (`0.9.2`–`0.9.3`), sibling [torch2fmodel](https://github.com/turian/torch2fmodel) (`0.9.3`) and McGill `PQevalAudio-v1r0`. The table below gives each headline finding and its evidence. We label every claim `MEASURED` (from executed runs), `OBSERVED` (from byte-verified source or metadata inspection) or `UNMEASURED` (untested or blocked). A mechanism we propose but have not replayed is labelled `INFERRED`.

We staged all third-party audio corpora inside ephemeral cloud containers. No third-party audio or raw listening ratings are committed to this repository. Links to Modal app runs below require workspace login. Our SHA-256-frozen [publication specification](publication/specification.md) remains pinned to `arXiv:2509.26133v1` and is unchanged by this summary.

| Study | Headline finding | Primary evidence & claims |
| --- | --- | --- |
| [1. *JASA Express Letters* (Oct 2026) blind audit](#1-jasa-express-letters-oct-2026-blind-audit) | Identifies 4 specification deltas vs `arXiv:2509.26133v1` and pinned C++ `bca3c9cd` (nonlinear resonator Eqs. 3–4, `L_p` vs `‖·‖_2^(2p)` DTW cost, `5 × 5` vs `8 × 5` NSIM patch, 82% level contraction vs peak reversal); 5 claims + binary32 boundary contract encoded in Lean 4 + Rust, 3 nonlinear-resonator claims `UNMEASURED` pending VoR PDF | [verifyzimtohrli#367](https://github.com/turian/verifyzimtohrli/issues/367#issuecomment-7834709769), [verifyzimtohrli#373](https://github.com/turian/verifyzimtohrli/pull/373), [`tests/jasa_claims.rs`](../tests/jasa_claims.rs), [`VerifyZimtohrli.lean`](../VerifyZimtohrli.lean) |
| [2. DTW correlation-drop paradox & Sakoe-Chiba refutation](#2-dtw-correlation-drop-paradox-and-sakoe-chiba-refutation) | Endpoint truncation explains `~0%` of the backward-DTW drop while suboptimal forward-greedy axial detours explain `~100%` (`w = 1..16` identical on `EARS-EMO-OpenACE`). Held-out 4-corpus evaluation (`MEASURED`, `torchzimtohrli==0.9.3`) shows the frozen drop **reverses** on held-out VoIP speech (`NISQA_TEST_FOR` `v4` OOF `r` `0.6860 → 0.7138`, `+0.0278`, CI `[+0.0106, +0.0467]`; `native_unequal` `w = 32` `\|ρ\| = 0.6719`, `+0.0317`, CI `[+0.0032, +0.0617]`). A 2×2 differentiable co-adaptation factorial (`MEASURED`) **supports co-adaptation under multi-domain refitting at `λ ∈ {0.01, 0.05}`** (4-fold CV Tier 2 `0.7670` vs `0.7530`, `DiD = +0.0164`; Tier 3 `0.7681` vs `0.7507`, `DiD = +0.0198`; eliminating `99%` of ODAQ's gap `DiD = +0.0155` `[+0.0027, +0.0271]` and `69–76%` point-estimate recovery on EARS where DiD CIs cross zero, `p = 87.3%`/`90.0%`, with `4/4` vs `3/4` `(p, μ)` fold divergence); **the effect disappears at `λ = 0.002` and reverses significantly under single-domain holdouts** (LOCO `ODAQ` no anchors Tier 2/3 `DiD = -0.0245`/`-0.0244`, LOFO `NISQA_TEST_FOR` Tier 3 `DiD = -0.0372`, macro-LOFO `fg > dp` at Tiers 1 & 3), reinforcing keeping `google_bca3c9cd` as canonical default unless refitted across domains | [verifyzimtohrli#368 (5-way)](https://github.com/turian/verifyzimtohrli/issues/368#issuecomment-7835767822), [verifyzimtohrli#368 (co-adaptation)](https://github.com/turian/verifyzimtohrli/issues/368#issuecomment-7857019069), [addendum](https://github.com/turian/verifyzimtohrli/issues/368#issuecomment-7860709235), [`tests/dtw_coadaptation_receipt.rs`](../tests/dtw_coadaptation_receipt.rs), [google/zimtohrli#223](https://github.com/google/zimtohrli/issues/223) |
| [3. Out-of-range amplitudes, C++ OOM cliff, and `±32768` hazard](#3-out-of-range-amplitudes-c-oom-cliff-and-32768-hazard) | `±1.0` adversarial inputs are safe (`10/10` finite, `≤ 1` ULP); exact C++ OOM cliff lies at `3.80×10^12`–`8.07×10^12` (`2^41.79`–`2^42.88`). Unnormalized `int16`-as-`float32` (`±32768.0`) silently corrupts finite `Pyohrli` scores by up to `0.013947` (`est_only`) / `0.011485` (`both_scaled`) absolute vs normalized `[-1, 1]` (and diverges up to `435.4%` relative vs its hard-clipped `[-1, 1]` copy), while silent clipping distorts `1.01×` overshoot by up to `94.5%` relative (`\|raw − clip\| / clip`) | [verifyzimtohrli#366](https://github.com/turian/verifyzimtohrli/issues/366#issuecomment-7835854823), [verifyzimtohrli#373](https://github.com/turian/verifyzimtohrli/pull/373) |
| [4. Psychoacoustic blind spots, cross-corpus listening validation, and speed/memory frontier](#4-psychoacoustic-blind-spots-cross-corpus-listening-validation-and-speedmemory-frontier) | `69/69` probes match C++ `Pyohrli` (`65/69` exact `0.0`, max `1` ULP) and L4 CUDA (`69/69` exact `0.0`); uncovers polarity blindness, non-monotonic delay, `17×` SPL dependence, and triangle violations. Ties `torch2fmodel` on held-out `EARS-EMO-OpenACE` (`\|ρ\| = 0.7437`), leads by `+0.306`/`+0.311` Spearman on held-out VoIP (`NISQA_TEST_FOR`/`P501`). Batched L4 GPU reaches `874.5x` RTF (`7.8–9.5×` faster than Highway C++), while `B = 1` L4 and PyTorch CPU lag native C++ | [verifyzimtohrli#370](https://github.com/turian/verifyzimtohrli/issues/370#issuecomment-7838735948), [verify2fmodel#295](https://github.com/turian/verify2fmodel/issues/295), [torchzimtohrli#332](https://github.com/turian/torchzimtohrli/issues/332) |
| [5. Real-corpus branch-margin census & counterfactual DTW tie-break flip replay](#5-real-corpus-branch-margin-census-and-counterfactual-dtw-tie-break-flip-replay) | Across `1,199,286` real forward-greedy DTW steps (`4` corpora, `torchzimtohrli==0.9.3`), `0` exact ties and `0` `≤ 1 ULP` near-ties occur (min margin `1.360e-6` / `2.99M` ULPs on `NISQA_TEST_P501`), yet counterfactual single-step 1%-tail flips amplify (`MEASURED`) into `3.402e-4` (worst ODAQ 1%-tail channel, `24`-step detour—consistent [`INFERRED`, not replayed on the `ffmpeg`-perturbed input; `~2.3×` smaller than `7.736e-4` on a different ODAQ pair] with `ffmpeg` `7.736e-4`) and up to `2.074e-3` (`NISQA_TEST_P501`). NSIM `C_8 = 0.6325126` clamps `1.674%` ODAQ `420`-ch / `0.132%` EARS / `5.75%–5.77%` NISQA (`245,540` negative VoIP cells, `3` exact `== C_8_f32` hits); `RescaleToMatchEnergy` hits `2/420` exact ODAQ peak ties; `WindowMean` reaches cancellation ratio up to `2^40` (`floor(log2(\|prefix\|/\|window\|))` up to `40`, beyond binary32's 24-bit significand so the window value is pure rounding residue; `0.1462` window err, `0` negative variance) while end-to-end drift stays `≤ 5.96e-7` (proposed `INFERRED` mechanism: `C_3 = 1.952` stabilization) | [verifyzimtohrli#396](https://github.com/turian/verifyzimtohrli/issues/396#issuecomment-7860849748), [`tests/margins_and_jasa_ablation_receipt.rs`](../tests/margins_and_jasa_ablation_receipt.rs) |
| [6. Single-factor & joint `WindowMean` and *JASA* (Oct 2026) rank-flip ablation](#6-single-factor-and-joint-windowmean-and-jasa-oct-2026-rank-flip-ablation) | Fixing Class B `WindowMean` (`F1_direct_win_f32`) produces **`0 / 8,286` within-group & `0 / 89,601` global rank flips** (`Δ\|ρ\| = 0.000000 [0, 0]`, max `\|Δscore\| ≤ 5.96e-7`) across all 4 corpora—ranking-inert, keeping `prefix_f32` canonical for `0 ULP` parity. *JASA* `82%` linear level contraction (`F4`) significantly improves both held-out VoIP corpora (`TEST_FOR +0.0361 [+0.0138, +0.0609]`, `TEST_P501 +0.0347 [+0.0029, +0.0759]`) while mildly lowering `ODAQ`-all (`-0.0072 [-0.0137, -0.0017]`) and non-significantly lowering `EARS` (`-0.0124 [-0.0391, +0.0070]`). `F3a` significantly degrades all four corpora (`-0.1176` worst); `F3b` and `F3c` have negative point estimates on all four with `NISQA_TEST_P501` (both) and `EARS` `F3c` (`-0.0008 [-0.0099, +0.0080]`, neutral) crossing zero; `F2` `5×5` degrades VoIP (`-0.0322`/`-0.0140`); and joint *JASA* 2026 shifts `\|ρ\|` by `-0.0102` to `-0.1016` across all four corpora (where `NISQA_TEST_P501` crosses zero on all six joint arms `J_jasa_lp_sum`, `J_jasa_lp_quasi`, and `J_jasa_l2_p`, each with and without `F1`, and `EARS` crosses zero on `J_jasa_l2_p` and `J_jasa_l2_p_F1`) | [verifyzimtohrli#397](https://github.com/turian/verifyzimtohrli/issues/397#issuecomment-7860849946), [`tests/margins_and_jasa_ablation_receipt.rs`](../tests/margins_and_jasa_ablation_receipt.rs) |
| [7. Nonzero binary32 NSIM self-distance on identical supplied spectrograms and 128-band waveform reachability](#7-nonzero-binary32-nsim-self-distance-on-identical-supplied-spectrograms-and-128-band-waveform-reachability) | On identical supplied spectrograms with `x = 11589/512` (`0x41b51400`), `fl(sqrt(var) * sqrt(var)) > var` (`+1 ULP`) produces **`distance = 0x33800000 = 2^-24 > 0`** identically (`0 ULP`) across pinned Google C++ `bca3c9cd` (`Zimtohrli::Distance`, `DistanceWithoutDtw`, `NSIM`), `torchzimtohrli==0.9.3` (CPU and CUDA L4), and `verifyzimtohrli::alignment::nsim` on both `2 × 1` (`2/2` cells) and `2 × 128` (`222/256` C++/Torch cells, `0` `> 1.0`). In a separate search over 470,783 waveforms we measured no nonzero self-distance. For `t2_L25` we counted `55/256` low cells on fused CUDA and recomputed `47/256` on C++ SSE2. We counted `47/256` on both fused and Torch CUDA for `coord_fused_N1128` and `47/256` on Torch CUDA for `coord_torch_N1128`. Recomputed C++ SSE2 gave `33/256` on each. Our original attribution to the [frontend rounding floor](budgets.md#frontend-simd-fma-and-glibc-trig-rounding-floor) was **INFERRED**. We track the [first differing operands](https://github.com/turian/verifyzimtohrli/issues/430) separately. | [verifyzimtohrli#417](https://github.com/turian/verifyzimtohrli/issues/417), [receipts](https://github.com/turian/verifyzimtohrli/issues/417#issuecomment-7864232734), [`tests/nsim_sqrt.rs`](../tests/nsim_sqrt.rs), [`tests/alignment.rs`](../tests/alignment.rs), [reference bugs](reference-bugs.md#nonzero-binary32-nsim-self-distance-on-identical-supplied-spectrograms) |
| [8. Waveform boundaries and FIR reduction](#8-waveform-boundaries-and-fir-reduction) | One common silent sample increased distance from 0.00096 to 0.01702. Sign reversal cancelled a stereo downmix at zero distance. | [Waveform tests](../verification/waveform_boundaries.rs), [measurements](../verification/waveform-boundaries.json) |

---

## 1. *JASA Express Letters* (Oct 2026) blind audit

Full raw report: [verifyzimtohrli#367 comment](https://github.com/turian/verifyzimtohrli/issues/367#issuecomment-7834709769). Formalized Rust and Lean claims: [verifyzimtohrli#373](https://github.com/turian/verifyzimtohrli/pull/373) (merged; follow-up polish tracked in [verifyzimtohrli#374](https://github.com/turian/verifyzimtohrli/issues/374)).

### Audit protocol and access boundary

- **Blind reading (`OBSERVED`):** A read-only auditor inspected Crossref metadata and indexed `pubs.aip.org` passages for the peer-reviewed journal article (*JASA Express Letters* 6(10), 105205, [`doi:10.1121/10.0046909`](https://doi.org/10.1121/10.0046909), Gold Open Access CC BY 4.0, published online `2026-10-27`, `PMID: 42937451`) without inspecting any source code, traces, tests, or source-audit notes. Only afterward did the auditor consult our frozen [publication specification](publication/specification.md) (`arXiv:2509.26133v1`) to construct the delta table.
- **Version-of-Record (VoR) MathML boundary (`UNMEASURED`):** Direct HTTP fetch to `pubs.aip.org` returned `HTTP/2 403` (`cf-mitigated: challenge`, Cloudflare). Per policy no anti-bot workaround was attempted, so full MathML display equations (in particular Eqs. 3–4) remain `UNMEASURED` until a human downloads the open-access CC-BY VoR PDF.

### Specification deltas vs `arXiv:2509.26133v1` and pinned C++ `bca3c9cd` (`OBSERVED` from search-indexed passages; VoR MathML `UNMEASURED`)

| Component | *JASA Express Letters* 6(10), 105205 (Oct 2026) | Pinned C++ `google/zimtohrli@bca3c9cd` | Verification status |
| --- | --- | --- | --- |
| Prepend resonator topology (Sec. 3.1) | Sliding `32`-sample window drives parallel resonator-driving FIR and linear-bypass FIR whose outputs sum into the `128`-channel ERB gammatone filterbank | Linear 2nd-order `Resonator::Update` ([`zimtohrli.h:67-81`](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L67-L81)) without nonlinear Duffing/saturation terms ([google/zimtohrli#218](https://github.com/google/zimtohrli/issues/218)) | `UNMEASURED` — awaiting exact VoR PDF MathML (Eqs. 3–4) |
| Nonlinear 2nd-order IIR resonator (Sec. 3.1, Eqs. 3–4) | Cubic term (`kappa = -0.3`) + soft saturation (`s = 0.8`), fixed (excluded from Sec. 3.4 search), underdamped (`f_0 ≈ 500 Hz`, `Q ≈ 1.2`, stated condition `\|mu_0\| + \|mu_1\| < 1`—mathematical tension vs standard direct-form 2nd-order recurrence where `\|a_1\| ≈ 1.94 > 1`); `kappa = s = 0` recovers linear resonator. Sec. 4.2 ablation across `NISQA-TEST-FOR` (`n=240`), `NISQA-TEST-P501` (`n=240`), `EARS-EMO-OpenACE` (`n=216`), and `SQAM-POP-MUSIC` (`n=30`) reports mean `+0.0033` Spearman (`+1.33%` on `NISQA-TEST-P501`, near zero on emotional speech and music); Table 2 adds `aPEAQ` | Linear resonator only | `UNMEASURED` — awaiting exact VoR PDF MathML (Eqs. 3–4) |
| Adaptive gammatone bandwidth & ERB ordering | `128` channels with Glasberg–Moore ERB / ERB-rate ordering and `0.9996^(0.7323 * b)` bandwidth monotonicity | Matches pinned `K_FREQ`, `kWindow`, `kBandwidthMagic` | `OBSERVED` / `MEASURED` — Lean + Rust in [`tests/jasa_claims.rs`](../tests/jasa_claims.rs) & [`VerifyZimtohrli.lean`](../VerifyZimtohrli.lean) ([PR #373](https://github.com/turian/verifyzimtohrli/pull/373)) |
| Level normalization (Sec. 3.3) | `82%` partial linear gap contraction (explicitly clarified as numerically optimized), preserving strict peak order with exact `0.18 \|a - b\|` gap | `RescaleToMatchEnergy` ([`zimtohrli.cc:636-657`](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L636-L657)) applies overcorrected powers (`cora + corb = 0.5828 + 0.6310 > 1`), strictly **reversing** unequal positive peaks (`(H/L)^-0.21385`) | `OBSERVED` / `MEASURED` — Lean + Rust ([PR #373](https://github.com/turian/verifyzimtohrli/pull/373)) and 4-corpus ablation (`F4`, [Section 6](#6-single-factor-and-joint-windowmean-and-jasa-oct-2026-rank-flip-ablation): VoIP `+0.0361`/`+0.0347`, ODAQ-all `-0.0072`, EARS `-0.0124`) |
| DTW local frame cost & diagonal discount (Sec. 3.3) | `L_p` local cost with `p = 0.323` (compared to Stevens' 1955 loudness exponent `0.3`) and diagonal discount `mu_00 = 0.904` | `delta_norm` raises squared Euclidean frame difference to `p = f32(0.32264042946823823)`, giving `‖a_i - b_j‖_2^(2p)` (`2p ≈ 0.64528`), plus `kMul00 = 0.90394786214451761` | `OBSERVED` / `MEASURED` — 4-way norm separation in Lean + Rust ([PR #373](https://github.com/turian/verifyzimtohrli/pull/373)) and 4-corpus ablation ([Section 6](#6-single-factor-and-joint-windowmean-and-jasa-oct-2026-rank-flip-ablation): `F3a` significantly degrades all 4 corpora up to `-0.1176`; `F3b`/`F3c` negative point estimates on all 4 with `P501` and `EARS` `F3c` crossing zero) |
| Modified NSIM patch & structural clamp (Sec. 3.3) | Default **`5 × 5` patch**; structural term clamped at `C_8 = 0.633` then raised to `P_1 = 0.258` (non-differentiable kink at `s = C_8`) | Default **`8 × 5` patch** with matching clamp/power structure | `OBSERVED` / `MEASURED` — Lean + Rust ([PR #373](https://github.com/turian/verifyzimtohrli/pull/373)), real-corpus `C_8` census ([Section 5](#5-real-corpus-branch-margin-census-and-counterfactual-dtw-tie-break-flip-replay)), and 4-corpus `5 × 5` ablation (`F2`, [Section 6](#6-single-factor-and-joint-windowmean-and-jasa-oct-2026-rank-flip-ablation): neutral on ODAQ/EARS, VoIP `-0.0322`/`-0.0140`) |

**Has upstream published code for Eqs. 3–4?** Not that we found (`OBSERVED`, 2026-12-24). `main` of `google/zimtohrli` was still `bca3c9cd`. We searched the C++ sources of its nine other branch heads for the cubic term and soft saturation. Those with a resonator, including [`hwy-free-nsim`](https://github.com/google/zimtohrli/blob/05ff44e7ca5a805f1731b343132add5987d5d9f4/cpp/zimt/fourier_bank.h#L41), keep a linear update. Code outside that repository is `UNMEASURED`.

---

## 2. DTW correlation-drop paradox and Sakoe-Chiba refutation

Full raw reports: [verifyzimtohrli#368 5-way decomposition](https://github.com/turian/verifyzimtohrli/issues/368#issuecomment-7835767822), [verifyzimtohrli#368 held-out multi-variant & 2×2 co-adaptation receipt](https://github.com/turian/verifyzimtohrli/issues/368#issuecomment-7857019069), and [contrary single-domain holdout & macro-LOFO addendum](https://github.com/turian/verifyzimtohrli/issues/368#issuecomment-7860709235). Executable receipt invariants: [`tests/dtw_coadaptation_receipt.rs`](../tests/dtw_coadaptation_receipt.rs). Background defect record: [reference bugs](reference-bugs.md#dtw-forward-greedy-walk-instead-of-backward-traceback) and [google/zimtohrli#223](https://github.com/google/zimtohrli/issues/223).

### Experimental setup (`MEASURED`)

We evaluated five alignment variants (plus a zero-warp `w = 0` pure-diagonal control) on identical frozen `torchzimtohrli==0.9.2` scaled perceptual spectrograms (`Modal` NVIDIA L4 + `8` vCPU, app [`ap-7Eoh3gyLqeqwUgpvmvxn63`](https://modal.com/apps/turian/main/ap-7Eoh3gyLqeqwUgpvmvxn63), `torch 2.16.0+cu132`, `scipy 1.18.1`, `numba 0.68.1`, `190.9 s` remote wall). On both corpora, our forward-greedy baseline **(1)** reproduced `torchzimtohrli==0.9.2` `_alignment.align` with `0` path mismatches and `0.000e+00` max `|Δ RMS|` across all channels.

- **ODAQ** (`turian/ODAQ-Collection@64f2f2e7f8bc43a788d534a6c95a1372eacccf3b`; exposed to upstream tuning): `210` trials (`30` trials × `7` conditions, `194` distinct pairs / `388` unique channels, `22` distinct source references, `42` pooled MUSHRA ratings per trial), stereo `float64` RMS pooling. The trials comprise `60` anchor rows (`3.5 kHz` and `7.0 kHz` low-pass anchor conditions) and `150` non-anchor coded rows. ITU-T P.1401 mapping uses `22`-fold leave-one-reference-out (LORO) globally monotonically non-increasing cubic fits. `95%` CIs use source-clustered paired bootstrap (`K = 22`, `B = 10,000`, seed `42`).
- **Held-out `mcernak/EARS-EMO-OpenACE`** (`@31acd607eb4fb1d136677fab2aa6ced0af0e1194`, public MIT, ungated, never in Google's training set): `144` rated trials (`6` speakers × `6` emotions = `36` distinct references × `4` codecs: `EVS`, `LC3`, `LC3Plus`, `Opus`; `metadata.csv` SHA-256 `ea296ebe5d339a57…`; all `144` rated rows are non-anchor coded items, `48 kHz` mono `PCM_24`, exact `6.00 s` equal-length pairs, `max |x| = 0.990784`). Reference-clustered paired bootstrap (`K = 36`, `B = 10,000`; speaker-clustered `K = 6` CIs are nearly identical).

### Key findings (`MEASURED`)

1. **Endpoint truncation explains `~0%` of the correlation drop, and suboptimal path selection explains `~100%`.** Forcing forward-greedy to complete along the remaining edge **(2)** eliminates all truncation (`174/388` unique ODAQ channels, up to `628` frames / `7.38 s`; `24/144` EARS channels, max `1` frame) while changing `|ρ|` by only `+0.000060` on ODAQ-all and `+0.000012` on `EARS-EMO-OpenACE` (`0.000000` within-trial on both). Replacing only the path with optimal backward traceback to the *same* truncated greedy endpoint **(3)** reproduces `98.1%` of the ODAQ-all `|ρ|` drop (`-0.015425` of `-0.015730`), `108%` of the ODAQ-all raw `|r|` drop (`-0.070996` vs `-0.065643`), and `99.4%` of the held-out `EARS-EMO-OpenACE` `|ρ|` drop (`-0.022551` of `-0.022695`).
2. **Restricting the optimal path left the EARS scores unchanged.** Across `w ∈ {1, 2, 4, 8, 16}` frames (`±11.75 ms` to `±188 ms`), optimal backward DTW stays nearly diagonal. On `EARS-EMO-OpenACE`, all five tested bands (`w = 1..16`) give paths `100%` identical to unconstrained optimal backward DTW **(4)** (`73,605` total cells vs `73,584` pure diagonal, only `21` excess cells over the diagonal path, i.e., `42` axial moves on equal-length pairs, across `144` six-second utterances). On ODAQ, `w = 16` is identical to **(4)** (`403,080` total cells vs `402,024` diagonal), and even `w = 1` (`±11.75 ms`) gives `|ρ| = 0.821463` vs `0.821149`. Forward-greedy **(1)** instead takes `~25%` more **total** steps on ODAQ (`503,219` vs `403,080`, `+55.1%` higher DTW cost) and `21.4%` more **total** steps on `EARS-EMO-OpenACE` (`89,352` vs `73,605`, `+27.4%` higher DTW cost). Its excess over the diagonal path is `101,195` vs `1,056` cells (`~96×`) on ODAQ and `15,768` vs `21` cells (`~750×`) on `EARS-EMO-OpenACE`. These axial detours repeat frames and act as an accidental distortion amplifier. The 2×2 differentiable refit study below (`MEASURED`) supports co-adaptation under multi-domain refitting at `λ ∈ {0.01, 0.05}`. The effect disappears at `λ = 0.002` and reverses significantly under single-domain holdouts.
3. **Anchor reversal on ODAQ vs consistent drop on held-out `EARS-EMO-OpenACE` (and reversal on held-out VoIP speech below).** Excluding the `3.5 kHz` and `7.0 kHz` low-pass anchors on ODAQ (`150` coded items), optimal backward DTW **(4)** *improves* over forward-greedy on rank and linear metrics (global `|ρ| +0.008239` with 95% CI `[-0.0023, +0.0303]`, within-trial `|ρ| +0.026667`, global `|τ_b| +0.014676` with strictly positive 95% CI `[+0.0007, +0.0357]`, raw `|r| +0.065725`). The exception is the non-anchor LORO P.1401 cubic fit, which drops `0.6173 → 0.4511` because of cubic-tail extrapolation while in-sample `r_in` rises `0.7476 → 0.7528`. On held-out `EARS-EMO-OpenACE` (zero anchors), optimal backward DTW **(4)** and all bands `w ≥ 1` drop consistently (`|ρ| -0.022695` with 95% CI `[-0.0540, +0.0060]`, raw `|r| -0.028144` `[-0.0507, -0.0050]`, LORO P.1401 `r -0.030761` `[-0.0591, -0.0015]`, LORO RMSE `+0.881` `[+0.078, +1.758]`). Our follow-up held-out multi-variant evaluation (Part A) and 2×2 differentiable co-adaptation factorial (Part B) test cross-domain generalization and joint parameter refitting directly (`MEASURED`). Both support keeping `google_bca3c9cd` as the canonical default profile unless parameters are jointly refitted across domains.

### ODAQ (`210` all trials vs `150` non-anchor coded items, `MEASURED`)

Entries marked `*` reflect steep unconstrained cubic-tail extrapolation in LORO when the single highest-distance reference is held out; in-sample monotonic cubic `r_in` is shown alongside.

| Variant | ODAQ-all path / cost (`388` ch) | ODAQ-all `\|ρ\|` (`Δ` [95% CI]) | ODAQ-all within-trial `\|ρ\|` | ODAQ-all raw `\|r\|` (`Δ`) | ODAQ-all LORO `r` / RMSE (`r_in`) | ODAQ non-anchor `\|ρ\|` (`Δ` [95% CI]) | ODAQ non-anchor `\|τ_b\|` (`Δ` [95% CI]) |
| --- | ---: | --- | ---: | --- | --- | --- | --- |
| **(1) Forward-greedy (`bca3c9cd`)** | `503,219` / `3.161M` | `0.836879` (base) | `0.857143` | `0.696882` (base) | `0.7422` / `16.14` (`0.8129`) | `0.767569` (base) | `0.589915` (base) |
| **(2) Greedy forced to edge** | `504,125` / `3.179M` | `0.836939` (`+0.000060` `[0.0000, +0.0003]`) | `0.857143` | `0.696318` (`-0.000564`) | `0.7406` / `16.21` (`0.8131`) | `0.767569` (`+0.000000` `[0, 0]`) | `0.589915` (`+0.000000` `[0, 0]`) |
| **(3) Opt bwd → greedy end** | `403,048` / `2.032M` | `0.821454` (`-0.015425` `[-0.0314, +0.0110]`) | `0.851190` | `0.625886` (`-0.070996`) | `0.7277` / `16.26` (`0.7770`) | `0.776149` (`+0.008580` `[-0.0021, +0.0311]`) | `0.604949` (`+0.015034` `[+0.0012, +0.0363]`) |
| **(4) Opt bwd → `(M-1,N-1)`** | `403,080` / `2.039M` | `0.821149` (`-0.015730` `[-0.0321, +0.0105]`) | `0.851190` | `0.631239` (`-0.065643`) | `0.7496` / `15.57` (`0.7822`) | `0.775808` (`+0.008239` `[-0.0023, +0.0303]`) | `0.604591` (`+0.014676` `[+0.0007, +0.0357]`) |
| **(5) Sakoe-Chiba `w = 0` (diag)** | `402,024` / `2.048M` | `0.788662` (`-0.048218` `[-0.0897, -0.0196]`) | `0.786905` | `0.693404` (`-0.003478`) | `0.7010` / `17.17` (`0.7773`) | `0.723608` (`-0.043961` `[-0.1233, -0.0099]`) | `0.557161` (`-0.032753` `[-0.0949, -0.0015]`) |
| **(5) Sakoe-Chiba `w = 1` (`12 ms`)** | `402,673` / `2.040M` | `0.821463` (`-0.015416` `[-0.0316, +0.0109]`) | `0.852381` | `0.684881` (`-0.012001`) | `0.4406*` / `35.41*` (`0.7982`) | `0.775505` (`+0.007936` `[-0.0029, +0.0302]`) | `0.603875` (`+0.013960` `[+0.0003, +0.0352]`) |
| **(5) Sakoe-Chiba `w = 4` (`47 ms`)** | `403,008` / `2.039M` | `0.821113` (`-0.015766` `[-0.0321, +0.0104]`) | `0.851190` | `0.640864` (`-0.056018`) | `0.6850*` / `17.94*` (`0.7832`) | `0.775758` (`+0.008189` `[-0.0023, +0.0302]`) | `0.604412` (`+0.014497` `[+0.0004, +0.0353]`) |
| **(5) Sakoe-Chiba `w = 16` (`188 ms`)** | `403,080` / `2.039M` | `0.821149` (`-0.015730` `[-0.0321, +0.0105]`) | `0.851190` | `0.631239` (`-0.065643`) | `0.7496` / `15.57` (`0.7822`) | `0.775808` (`+0.008239` `[-0.0023, +0.0303]`) | `0.604591` (`+0.014676` `[+0.0007, +0.0357]`) |

### Held-out `mcernak/EARS-EMO-OpenACE` (`144` rated trials, zero anchors, `MEASURED`)

| Variant | Path / cost (`144` ch) | Global `\|ρ\|` (`Δ` [95% CI]) | Within-trial `\|ρ\|` (`Δ`) | Global `\|τ_b\|` (`Δ` [95% CI]) | Raw `\|r\|` (`Δ` [95% CI]) | LORO P.1401 `r` (`Δ` [95% CI]) | LORO RMSE (`Δ` [95% CI]) |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| **(1) Forward-greedy (`bca3c9cd`)** | `89,352` / `324.6k` | `0.743688` (base) | `0.700000` (base) | `0.521541` (base) | `0.784993` (base) | `0.784498` (base) | `14.597` (base) |
| **(2) Greedy forced to edge** | `89,376` / `324.7k` | `0.743700` (`+0.000012` `[-0.0007, +0.0008]`) | `0.700000` (`+0.000000`) | `0.521541` (`+0.000000` `[-0.0010, +0.0012]`) | `0.785169` (`+0.000175` `[+0.00001, +0.00035]`) | `0.784731` (`+0.000233` `[+0.00001, +0.00047]`) | `14.590` (`-0.007` `[-0.014, -0.001]`) |
| **(3) Opt bwd → greedy end** | `73,604` / `254.8k` | `0.721138` (`-0.022551` `[-0.0538, +0.0061]`) | `0.688889` (`-0.011111`) | `0.503667` (`-0.017874` `[-0.0538, +0.0145]`) | `0.757049` (`-0.027944` `[-0.0505, -0.0049]`) | `0.753872` (`-0.030625` `[-0.0589, -0.0015]`) | `15.474` (`+0.877` `[+0.077, +1.751]`) |
| **(4) Opt bwd → `(M-1,N-1)`** | `73,605` / `254.8k` | `0.720993` (`-0.022695` `[-0.0540, +0.0060]`) | `0.688889` (`-0.011111`) | `0.503278` (`-0.018262` `[-0.0544, +0.0143]`) | `0.756850` (`-0.028144` `[-0.0507, -0.0050]`) | `0.753737` (`-0.030761` `[-0.0591, -0.0015]`) | `15.478` (`+0.881` `[+0.078, +1.758]`) |
| **(5) Sakoe-Chiba `w = 0` (diag)** | `73,584` / `254.8k` | `0.719446` (`-0.024243` `[-0.0556, +0.0045]`) | `0.683333` (`-0.016667`) | `0.501919` (`-0.019622` `[-0.0560, +0.0130]`) | `0.756055` (`-0.028938` `[-0.0527, -0.0045]`) | `0.753144` (`-0.031354` `[-0.0604, -0.0010]`) | `15.494` (`+0.897` `[+0.068, +1.798]`) |
| **(5) Sakoe-Chiba `w ∈ {1,2,4,8,16}`** | `73,605` / `254.8k` | **identical to (4)** | **identical to (4)** | **identical to (4)** | **identical to (4)** | **identical to (4)** | **identical to (4)** |

### Part A: Held-out multi-variant DTW evaluation (`NISQA`, `EARS-EMO-OpenACE`, `ODAQ`, `MEASURED`)

We extended the 5-way DTW evaluation to held-out VoIP speech (`NISQA_TEST_FOR`, `N = 240`, `K = 240` refs, `160` equal-length / `80` length-mismatched up to `3.20 s` / `272` frames, CSV SHA-256 `93fd9162c1568a7b…`; `NISQA_TEST_P501`, `N = 240`, `K = 60` conditions / `K = 4` refs, `144` equal-length / `96` length-mismatched up to `4.00 s` / `341` frames, CSV SHA-256 `1114f779b8adb9bd…`) and added length-normalized DP variants (`v6a` Dinkelbach min-mean-cost and `v6b` symmetric `2×`-diagonal) across all four corpora (`834` trials / `1,044` audio channels). All runs executed inside ephemeral Modal containers (`NVIDIA L4` + `8` vCPU, app [`ap-WwwkckBBMdWgr6yyNMJGyf`](https://modal.com/apps/turian/main/ap-WwwkckBBMdWgr6yyNMJGyf), `torchzimtohrli==0.9.3`, `torch 2.16.0+cu132`, `scipy 1.18.1`, `numpy 2.5.5`, `numba 0.68.1`, `576.6 s` remote wall, script SHA-256 `e9bdc57cd4fb45df0958ad9911b56abc770aaa217bacdd878bad3644012ae21c`; full receipt in [verifyzimtohrli#368 comment `7857019069`](https://github.com/turian/verifyzimtohrli/issues/368#issuecomment-7857019069)). Exact baseline parity was verified across all four corpora: `0` path mismatches and `0.000e+00` max `|Δ|` against `torchzimtohrli==0.9.3`. Paired deltas report source/condition-clustered bootstrap 95% CIs (`B = 10,000`, seed `42`).

1. **The frozen-parameter drop reverses on held-out VoIP speech (`NISQA`).** Under frozen `google_bca3c9cd` parameters, exact optimal backward DP (`v4_opt_bwd_full`) improves over forward-greedy (`v1`) on both held-out `NISQA` corpora. On `NISQA_TEST_FOR` (`min_trunc`), `|ρ|` rises `0.6392 → 0.6576` (`+0.0184`, CI `[-0.0094, +0.0473]`) and ITU-T P.1401 OOF `r` improves significantly `0.6860 → 0.7138` (`+0.0278`, 95% CI `[+0.0106, +0.0467]`; OOF RMSE `0.6305 → 0.6066`, CI `[-0.0393, -0.0090]`). Under native untruncated `M×N` alignment (`native_unequal`), `Sakoe-Chiba w = 32` (`±376 ms`) reaches `|ρ| = 0.6719` (`+0.0317`, 95% CI `[+0.0032, +0.0617]`; OOF `r = 0.7247`, CI `[+0.0114, +0.0510]`). On `NISQA_TEST_P501`, `min_trunc` `v4` improves `0.7007 → 0.7111` (`+0.0104`) and `Sakoe-Chiba w = 64` (`±752 ms`) reaches `0.7155` (`+0.0147`). Under `native_unequal`, merely eliminating forward-greedy truncation (`v2_greedy_completed`) yields a strictly positive gain (`|ρ| +0.0090`, 95% CI `[+0.0033, +0.0171]`; OOF `r +0.0060`, CI `[+0.0020, +0.0114]`).
2. **Equal-length vs. length-mismatched `NISQA` subgroups explain why narrow warping bands fail in VoIP.** On `NISQA_TEST_FOR` equal-length pairs (`160/240`), pure diagonal (`w = 0`) beats forward-greedy (`0.7079` vs `0.6638`, `+0.0441`, CI `[+0.0169, +0.0767]`), and `v4` gains `+0.0219` (`0.6857`). On the `80/240` length-mismatched VoIP pairs (duration mismatch up to `3.20 s` / `272` frames), `w = 0` collapses to `0.0482` and narrow bands `w ≤ 16` (`±188 ms`) drop to `0.072–0.486`, whereas `w ≥ 32–64` or unconstrained DP recover (`0.6021` `min_trunc` `v4`, `0.6302` `native_unequal` `w = 32`). The same split appears on `NISQA_TEST_P501` (`144` equal-length `w = 0` `0.8077` vs `0.7950`, vs `96` length-mismatched up to `4.00 s` / `341` frames where `w = 0` collapses to `0.2085` while `v4` reaches `0.5411` `min_trunc` / `0.5521` `native_unequal`).
3. **Length-normalized DP (`v6a`, `v6b`) rescues `ODAQ` anchors but harms held-out speech.** Both `v6a` (Dinkelbach min-mean-cost) and `v6b` (symmetric `2×`-diagonal) take `+84k–148k` excess cells on `ODAQ` (similar to forward-greedy's `+101k`), eliminate `v4`'s `-0.0157` `ODAQ` Spearman drop (`0.8377` / `0.8367` vs `0.8369`), and boost `ODAQ` P.1401 OOF `r` (`0.8165` `[+0.0025, +0.1538]` / `0.8239` `[+0.0010, +0.1736]` vs `0.7422`; non-anchor `v6a` OOF `r = 0.7422` `[+0.0035, +0.1756]`). On held-out speech, however, dividing path cost by length rewards repeating low-cost silent/stationary frames and degrades correlation significantly on `NISQA_TEST_FOR` (`-0.1432` / `-0.1942`), `NISQA_TEST_P501` (`-0.0618` / `-0.0997`), and `EARS-EMO-OpenACE` `v6a` (`-0.0654`, CI `[-0.1042, -0.0225]`), while `EARS-EMO-OpenACE` `v6b` shows a smaller non-significant drop (`-0.0132`, CI `[-0.0318, +0.0060]` crossing zero).

#### Held-out `NISQA_TEST_FOR` (`N = 240`, `K = 240` refs, `MEASURED`)

| Variant | `min_trunc` ALL `240` `\|ρ\|` (`Δ` [95% CI]) | `min_trunc` P.1401 OOF `r` (`Δ` [95% CI]) | `min_trunc` Eq-len `160` `\|ρ\|` | `min_trunc` Mismatch `80` `\|ρ\|` | `native_unequal` ALL `240` `\|ρ\|` (`Δ` [95% CI]) | `native_unequal` Mismatch `80` `\|ρ\|` |
| --- | --- | --- | ---: | ---: | --- | ---: |
| **(1) Forward-greedy (`bca3c9cd`)** | `0.6392` (base; `199` trunc, max `224`) | `0.6860` (base; RMSE `0.6305`) | `0.6638` | `0.6366` | `0.6402` (base; `199` trunc, max `243`) | `0.6188` |
| **(2) Greedy forced to edge** | `0.6311` (`-0.0081` `[-0.0160, -0.0013]`) | `0.6790` (`[-0.0117, -0.0031]`) | `0.6626` | `0.6309` | `0.6424` (`+0.0022` `[-0.0011, +0.0055]`) | `0.6245` |
| **(3) Opt bwd → greedy end** | `0.6562` (`+0.0170` `[-0.0216, +0.0551]`) | **`0.7167`** (`[+0.0047, +0.0584]`) | `0.6742` | `0.5913` | `0.6534` (`+0.0132` `[-0.0251, +0.0501]`) | `0.5764` |
| **(4) Opt bwd → `(M-1,N-1)`** | **`0.6576`** (`+0.0184` `[-0.0094, +0.0473]`) | **`0.7138`** (`[+0.0106, +0.0467]`) | `0.6857` | `0.6021` | `0.6488` (`+0.0086` `[-0.0321, +0.0475]`) | `0.5386` |
| **(5) Sakoe-Chiba `w = 0` (diag)** | `0.4075` (`-0.2317` `[-0.3471, -0.1241]`) | `0.5232` (`[-0.2575, -0.0800]`) | **`0.7079`** | `0.0482` | — (`M ≠ N`) | — |
| **(5) Sakoe-Chiba `w = 16` (`188 ms`)** | `0.5670` (`-0.0722` `[-0.1342, -0.0162]`) | `0.6516` (`[-0.0813, +0.0024]`) | `0.6857` | `0.4860` | `0.6403` (`+0.0000` `[-0.0454, +0.0410]`) | `0.5960` |
| **(5) Sakoe-Chiba `w = 32` (`376 ms`)** | `0.5862` (`-0.0530` `[-0.1037, -0.0066]`) | `0.6670` (`[-0.0527, +0.0102]`) | `0.6857` | `0.5012` | **`0.6719`** (`+0.0317` **`[+0.0032, +0.0617]`**) | **`0.6302`** |
| **(5) Sakoe-Chiba `w = 64` (`752 ms`)** | `0.6319` (`-0.0073` `[-0.0370, +0.0217]`) | `0.6942` (`[-0.0113, +0.0280]`) | `0.6857` | `0.5828` | `0.6651` (`+0.0249` `[-0.0102, +0.0601]`) | `0.5735` |
| **(6a) Len-norm DP (Dinkelbach)** | `0.4961` (`-0.1432` `[-0.1984, -0.0940]`) | `0.6275` (`[-0.0920, -0.0296]`) | `0.4973` | `0.4845` | `0.4918` (`-0.1484` `[-0.2113, -0.0920]`) | `0.4505` |
| **(6b) Len-norm DP (sym `2×` diag)** | `0.4450` (`-0.1942` `[-0.2531, -0.1401]`) | `0.5765` (`[-0.1557, -0.0714]`) | `0.4316` | `0.4627` | `0.4366` (`-0.2037` `[-0.2711, -0.1426]`) | `0.4244` |

#### Held-out `NISQA_TEST_P501` (`N = 240`, `K = 60` conditions / `K = 4` refs, `MEASURED`)

| Variant | `min_trunc` ALL `240` `\|ρ\|` (`Δ` [`K=60` CI]) | `min_trunc` LORO `r` / RMSE | `min_trunc` Eq-len `144` `\|ρ\|` | `min_trunc` Mismatch `96` `\|ρ\|` | `native_unequal` ALL `240` `\|ρ\|` (`Δ` [`K=60` CI]) | `native_unequal` Mismatch `96` `\|ρ\|` |
| --- | --- | --- | ---: | ---: | --- | ---: |
| **(1) Forward-greedy (`bca3c9cd`)** | `0.7007` (base; `219` trunc, max `193`) | `0.7541` / `0.6687` | `0.7950` | `0.5241` | `0.7007` (base; `219` trunc, max `260`) | `0.5244` |
| **(2) Greedy forced to edge** | `0.7024` (`+0.0016` `[-0.0016, +0.0049]`) | `0.7562` / `0.6662` | `0.7956` | `0.5242` | **`0.7097`** (`+0.0090` **`[+0.0033, +0.0171]`**) | `0.5355` |
| **(3) Opt bwd → greedy end** | `0.7104` (`+0.0097` `[-0.0267, +0.0449]`) | `0.7478` / `0.6760` | `0.7780` | `0.5568` | `0.7075` (`+0.0068` `[-0.0303, +0.0423]`) | `0.5463` |
| **(4) Opt bwd → `(M-1,N-1)`** | `0.7111` (`+0.0104` `[-0.0272, +0.0466]`) | `0.7493` / `0.6743` | `0.7858` | `0.5411` | **`0.7116`** (`+0.0109` `[-0.0292, +0.0484]`) | **`0.5521`** |
| **(5) Sakoe-Chiba `w = 0` (diag)** | `0.4788` (`-0.2219` `[-0.3906, -0.0718]`) | `0.5734` / `0.8342` | **`0.8077`** | `0.2085` | — (`M ≠ N`) | — |
| **(5) Sakoe-Chiba `w = 16` (`188 ms`)** | `0.5687` (`-0.1320` `[-0.2623, -0.0256]`) | `0.6223` / `0.7972` | `0.7858` | `0.2987` | `0.5465` (`-0.1542` `[-0.2895, -0.0418]`) | `0.2651` |
| **(5) Sakoe-Chiba `w = 32` (`376 ms`)** | `0.6596` (`-0.0411` `[-0.1193, +0.0198]`) | `0.7067` / `0.7204` | `0.7858` | `0.4171` | `0.6304` (`-0.0703` `[-0.1637, +0.0025]`) | `0.3626` |
| **(5) Sakoe-Chiba `w = 64` (`752 ms`)** | **`0.7155`** (`+0.0147` `[-0.0170, +0.0482]`) | **`0.7567`** / **`0.6656`** | `0.7858` | **`0.5430`** | `0.6931` (`-0.0076` `[-0.0403, +0.0212]`) | `0.4762` |
| **(6a) Len-norm DP (Dinkelbach)** | `0.6389` (`-0.0618` `[-0.1254, -0.0087]`) | `0.7150` / `0.7123` | `0.7070` | `0.4902` | `0.6385` (`-0.0622` `[-0.1275, -0.0068]`) | `0.4919` |
| **(6b) Len-norm DP (sym `2×` diag)** | `0.6010` (`-0.0997` `[-0.1692, -0.0417]`) | `0.6761` / `0.7503` | `0.6957` | `0.4191` | `0.5995` (`-0.1012` `[-0.1718, -0.0411]`) | `0.4129` |

#### Length-normalized DP (`v6a`, `v6b`) cross-corpus trade-off (`EARS-EMO-OpenACE` & `ODAQ`, `MEASURED`)

| Corpus (`N`, `K` refs) | `(1)` Forward-greedy | `(4)` Opt bwd full (`Δ` [95% CI]) | `(6a)` Len-norm Dinkelbach (`Δ` [95% CI]) | `(6b)` Len-norm sym `2×` (`Δ` [95% CI]) |
| --- | --- | --- | --- | --- |
| **`EARS-EMO-OpenACE`** (`144`, `K=36`) | `\|ρ\|=0.7437`, OOF `r=0.7845` | `0.7210` (`-0.0227` `[-0.0540, +0.0060]`), `r=0.7537` | `0.6783` (`-0.0654` `[-0.1042, -0.0225]`), `r=0.7057` | `0.7305` (`-0.0132` `[-0.0318, +0.0060]`), `r=0.7757` |
| **`ODAQ` with anchors** (`210`, `K=22`) | `\|ρ\|=0.8369`, OOF `r=0.7422` | `0.8211` (`-0.0157` `[-0.0321, +0.0105]`), `r=0.7496` | **`0.8377`** (`+0.0008` `[-0.0074, +0.0134]`), **`r=0.8165`** (`[+0.0025, +0.1538]`) | **`0.8367`** (`-0.0002` `[-0.0309, +0.0611]`), **`r=0.8239`** (`[+0.0010, +0.1736]`) |
| **`ODAQ` no anchors** (`150`, `K=22`) | `\|ρ\|=0.7676`, OOF `r=0.6175` | `0.7758` (`+0.0082` `[-0.0023, +0.0303]`), `r=0.4511` | `0.7727` (`+0.0051` `[-0.0113, +0.0280]`), **`r=0.7422`** (`[+0.0035, +0.1756]`) | `0.7579` (`-0.0096` `[-0.0251, +0.0231]`), `r=0.6967` |

### Part B: 2×2 differentiable co-adaptation factorial (`MEASURED`)

To directly test whether Zimtohrli's frozen `google_bca3c9cd` parameters are co-adapted to forward-greedy DTW, we ran a symmetric 2×2 factorial (`{forward_greedy, exact_dp}` × `{frozen, jointly refitted}`, plus `sakoe_chiba_w32` reference control) across all four corpora (`ODAQ`, `EARS-EMO-OpenACE`, `NISQA_TEST_FOR`, `NISQA_TEST_P501`) on 4-way parallel Modal NVIDIA H100/H200 containers (app [`ap-B2cp2qSZedG3fFSQx4RzwO`](https://modal.com/apps/turian/main/ap-B2cp2qSZedG3fFSQx4RzwO), `torchzimtohrli==0.9.3`, `3,086.4` GPU-s combined / `1,049.6 s` client wall, script SHA-256 `6a29ee9fe2c18dfc604e55bd3e2f37902b416e1c2be37f710ac1452b018e700c`; full receipt in [verifyzimtohrli#368 comment `7857019069`](https://github.com/turian/verifyzimtohrli/issues/368#issuecomment-7857019069)). Fixed `torchzimtohrli==0.9.3` `drive → frame_energy` (`85 Hz`) features feed an exact differentiable `perceptual → scale_pair → NSIM` graph whose frozen initialization matches `torchzimtohrli==0.9.3` within max `|Δ| = 1.51e-7` (`ODAQ`), `1.19e-7` (`EARS`), `5.36e-7` (`NISQA_TEST_FOR`), and `1.85e-6` (`NISQA_TEST_P501`).

All aligners share one loss and L2 prior, `0.75 × (1 − SoftSpearman(-d, y; τ=0.25)) + 0.25 × (1 − Pearson(-log(d), y))` + `λ ||θ − θ_bca3c9cd||_2^2` + `2λ ||Δ d_band16||_2^2`, with primary `λ = 0.01` and sensitivity `λ ∈ {0.002, 0.05}`. We compared three nested parameter tiers.

- **Tier 1** (`8` params) fits the NSIM, pair-scaling and noise-floor scalars.
- **Tier 2** (`24` params) adds `16` smooth Bark/ERB band weights across `128` bands to Tier 1, with `2` EM re-alignment rounds.
- **Tier 3** (`26` params) adds to Tier 2 a training-fold-only selection of DTW local cost exponent `p` and diagonal discount `μ` from 8 candidates.

#### Macro-average across all 4 corpora (`MEASURED`)

| CV Regime & Parameter Tier | `forward_greedy` `\|ρ\|` / `\|τ_b\|` / OOF `r` | `exact_dp` (`v4`) `\|ρ\|` / `\|τ_b\|` / OOF `r` | `sakoe_chiba_w32` `\|ρ\|` | `Δ` (`exact_dp − fg`) `\|ρ\|` | Co-adaptation `DiD` (`Δ_refit − Δ_frozen`) |
| --- | --- | --- | ---: | ---: | ---: |
| **Frozen `google_bca3c9cd` (0 params)** | `0.7301` / `0.5410` / `0.7417` | `0.7277` / `0.5359` / `0.7416` | `0.6970` | `-0.0024` | (base) |
| **4-Fold Multi-Domain · Tier 1 (`8`, `λ=0.01`)** | `0.7390` / `0.5471` / `0.7632` | **`0.7472`** / **`0.5519`** / `0.6946` | `0.7070` | **`+0.0082`** | **`+0.0106`** |
| **4-Fold Multi-Domain · Tier 2 (`24`, `λ=0.01`)** | `0.7530` / `0.5585` / `0.7623` | **`0.7670`** / **`0.5712`** / **`0.7740`** | `0.7208` | **`+0.0140`** | **`+0.0164`** |
| **4-Fold Multi-Domain · Tier 3 (`26`, `λ=0.01`)** | `0.7507` / `0.5558` / `0.7602` | **`0.7681`** / **`0.5717`** / **`0.7775`** | `0.7234` | **`+0.0175`** | **`+0.0198`** |
| **4-Fold Multi-Domain · Tier 2 (`24`, `λ=0.05`)** | `0.7482` / `0.5544` / `0.7656` | **`0.7602`** / **`0.5635`** / **`0.7718`** | `0.7140` | **`+0.0119`** | **`+0.0143`** |
| **4-Fold Multi-Domain · Tier 2 (`24`, `λ=0.002`)** | `0.7429` / `0.5532` / `0.7409` | `0.7387` / `0.5463` / `0.7358` | `0.6999` | `-0.0042` | `-0.0018` *(overfit)* |
| **Strict LOCO · Tier 1 (`8`, `λ=0.01`)** | `0.7330` / `0.5421` / `0.7613` | **`0.7396`** / **`0.5439`** / `0.7128` | `0.6963` | **`+0.0067`** | **`+0.0090`** |
| **Strict LOCO · Tier 2 (`24`, `λ=0.01`)** | `0.7376` / `0.5435` / `0.7521` | **`0.7408`** / `0.5411` / `0.7252` | `0.7016` | **`+0.0032`** | **`+0.0056`** |
| **Strict LOCO · Tier 3 (`26`, `λ=0.01`)** | `0.7370` / `0.5429` / `0.7530` | **`0.7428`** / **`0.5434`** / `0.7383` | `0.7024` | **`+0.0058`** | **`+0.0082`** |
| **Strict LOFO · Tier 1 (`8`, `λ=0.01`)** | **`0.7045`** / — / — | `0.7005` / — / — | `0.6749` | `-0.0040` | `-0.0017` *(domain shift)* |
| **Strict LOFO · Tier 2 (`24`, `λ=0.01`)** | `0.6914` / — / — | **`0.6934`** / — / — | `0.6754` | **`+0.0020`** | **`+0.0044`** *(domain shift)* |
| **Strict LOFO · Tier 3 (`26`, `λ=0.01`)** | **`0.6935`** / — / — | `0.6808` / — / — | `0.6667` | `-0.0127` | `-0.0103` *(domain shift)* |

#### Per-corpus 4-fold multi-domain CV (`λ = 0.01`, `B = 10,000` paired cluster bootstrap 95% CIs, `MEASURED`)

| Corpus (`K` clusters) | Tier | `fg` Frozen → Refit `\|ρ\|` | `exact_dp` Frozen → Refit `\|ρ\|` | `Δ_frozen` (`dp − fg`) [95% CI] | `Δ_refit` (`dp − fg`) [95% CI] | Co-adaptation `DiD` [95% CI] (`p>0`) | P.1401 OOF `r` (`fg` / `dp` Refit) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`ODAQ` all `210`** (`K=22`) | Tier 2 | `0.8369 → 0.8298` | `0.8212 → 0.8296` | `-0.0157` `[-0.0321, +0.0105]` | `-0.0002` `[-0.0185, +0.0276]` | **`+0.0155` `[+0.0027, +0.0271]`** (`98.9%`) | `0.8090` / **`0.8103`** |
| **`ODAQ` all `210`** (`K=22`) | Tier 3 | `0.8369 → 0.8293` | `0.8212 → 0.8280` | `-0.0157` `[-0.0321, +0.0105]` | `-0.0013` `[-0.0173, +0.0195]` | `+0.0144` `[-0.0017, +0.0255]` (`96.1%`) | `0.8076` / **`0.8113`** |
| **`ODAQ` no anchors `150`** (`K=22`) | Tier 2 | `0.7676 → 0.7671` | `0.7758 → 0.7785` | `+0.0082` `[-0.0023, +0.0303]` | `+0.0114` `[-0.0018, +0.0398]` | `+0.0032` `[-0.0091, +0.0196]` (`74.7%`) | `0.6833` / `0.5403` |
| **`EARS-EMO-OpenACE` `144`** (`K=36`) | Tier 2 | `0.7437 → 0.7404` | `0.7210 → 0.7333` | `-0.0227` `[-0.0540, +0.0060]` | `-0.0071` `[-0.0327, +0.0196]` | `+0.0156` `[-0.0082, +0.0433]` (`87.3%`) | `0.7547` / `0.7508` |
| **`EARS-EMO-OpenACE` `144`** (`K=36`) | Tier 3 | `0.7437 → 0.7393` | `0.7210 → 0.7338` | `-0.0227` `[-0.0540, +0.0060]` | `-0.0055` `[-0.0292, +0.0188]` | `+0.0172` `[-0.0067, +0.0444]` (`90.0%`) | `0.7537` / `0.7470` |
| **`NISQA_TEST_FOR` `240`** (`K=240`) | Tier 1 | `0.6392 → 0.6700` | `0.6576 → 0.7066` | `+0.0184` `[-0.0095, +0.0473]` | **`+0.0365` `[+0.0068, +0.0682]`** | **`+0.0181` `[+0.0020, +0.0363]`** (`98.8%`) | `0.7085` / **`0.7379`** |
| **`NISQA_TEST_FOR` `240`** (`K=240`) | Tier 2 | `0.6392 → 0.6795` | `0.6576 → 0.7171` | `+0.0184` `[-0.0095, +0.0473]` | **`+0.0376` `[+0.0078, +0.0691]`** | `+0.0192` `[-0.0013, +0.0406]` (`96.8%`) | `0.7147` / **`0.7418`** |
| **`NISQA_TEST_FOR` `240`** (`K=240`) | Tier 3 | `0.6392 → 0.6799` | `0.6576 → 0.7266` | `+0.0184` `[-0.0095, +0.0473]` | **`+0.0467` `[+0.0196, +0.0768]`** | **`+0.0283` `[+0.0065, +0.0517]`** (`99.3%`) | `0.7146` / **`0.7520`** |
| **`NISQA_TEST_P501` `240`** (`K=60`) | Tier 1 | `0.7006 → 0.7241` | `0.7111 → 0.7503` | `+0.0105` `[-0.0272, +0.0468]` | `+0.0263` `[-0.0133, +0.0705]` | **`+0.0158` `[+0.0004, +0.0372]`** (`97.7%`) | `0.7590` / **`0.7739`** |
| **`NISQA_TEST_P501` `240`** (`K=60`) | Tier 2 | `0.7006 → 0.7621` | `0.7111 → 0.7880` | `+0.0105` `[-0.0272, +0.0468]` | `+0.0259` `[-0.0097, +0.0641]` | `+0.0153` `[-0.0055, +0.0419]` (`93.0%`) | `0.7710` / **`0.7933`** |
| **`NISQA_TEST_P501` `240`** (`K=60`) | Tier 3 | `0.7006 → 0.7542` | `0.7111 → 0.7842` | `+0.0105` `[-0.0272, +0.0468]` | **`+0.0300` `[+0.0007, +0.0628]`** | `+0.0194` `[-0.0011, +0.0457]` (`96.9%`) | `0.7651` / **`0.7997`** |

#### Per-corpus strict LOCO & LOFO-NISQA (`λ = 0.01`, `MEASURED`)

| Held-out Corpus (Training Set) | Tier | `fg` Frozen → Refit `\|ρ\|` | `exact_dp` Frozen → Refit `\|ρ\|` | `Δ_refit` (`dp − fg`) [95% CI] | Co-adaptation `DiD` [95% CI] (`p>0`) |
| --- | --- | --- | --- | --- | --- |
| **`ODAQ`** (speech-only: `EARS + NISQA_FOR + P501`) | Tier 1 | `0.8369 → 0.8248` | `0.8212 → 0.8090` | `-0.0158` `[-0.0358, +0.0156]` | `-0.0001` `[-0.0126, +0.0122]` (`55.9%`) |
| **`ODAQ`** (speech-only: `EARS + NISQA_FOR + P501`) | Tier 2 | `0.8369 → 0.7984` | `0.8212 → 0.7790` | `-0.0194` `[-0.0369, +0.0139]` | `-0.0037` `[-0.0207, +0.0169]` (`35.4%`) |
| **`ODAQ`** (speech-only: `EARS + NISQA_FOR + P501`) | Tier 3 | `0.8369 → 0.7982` | `0.8212 → 0.7761` | `-0.0221` `[-0.0353, +0.0063]` | `-0.0064` `[-0.0225, +0.0120]` (`23.5%`) |
| **`ODAQ` no anchors** (speech-only) | Tier 2 | `0.7676 → 0.7553` | `0.7758 → 0.7390` | `-0.0163` `[-0.0352, +0.0086]` | **`-0.0245` `[-0.0407, -0.0096]`** (`0.0%`) |
| **`ODAQ` no anchors** (speech-only) | Tier 3 | `0.7676 → 0.7567` | `0.7758 → 0.7406` | `-0.0161` `[-0.0368, +0.0104]` | **`-0.0244` `[-0.0437, -0.0080]`** (`0.3%`) |
| **`EARS`** (`ODAQ + NISQA_FOR + P501`) | Tier 1 | `0.7437 → 0.7322` | `0.7210 → 0.7135` | `-0.0186` `[-0.0417, +0.0038]` | `+0.0041` `[-0.0097, +0.0193]` (`71.6%`) |
| **`EARS`** (`ODAQ + NISQA_FOR + P501`) | Tier 2 | `0.7437 → 0.7300` | `0.7210 → 0.7156` | `-0.0144` `[-0.0373, +0.0081]` | `+0.0083` `[-0.0133, +0.0331]` (`70.4%`) |
| **`EARS`** (`ODAQ + NISQA_FOR + P501`) | Tier 3 | `0.7437 → 0.7305` | `0.7210 → 0.7179` | `-0.0125` `[-0.0354, +0.0103]` | `+0.0102` `[-0.0111, +0.0344]` (`76.3%`) |
| **`NISQA_TEST_FOR`** (`ODAQ + EARS + P501`) | Tier 1 | `0.6392 → 0.6554` | `0.6576 → 0.6892` | **`+0.0337` `[+0.0045, +0.0658]`** | **`+0.0153` `[+0.0035, +0.0290]`** (`99.6%`) |
| **`NISQA_TEST_FOR`** (`ODAQ + EARS + P501`) | Tier 2 | `0.6392 → 0.6845` | `0.6576 → 0.7096` | `+0.0252` `[-0.0082, +0.0586]` | `+0.0068` `[-0.0144, +0.0289]` (`73.2%`) |
| **`NISQA_TEST_FOR`** (`ODAQ + EARS + P501`) | Tier 3 | `0.6392 → 0.6823` | `0.6576 → 0.7230` | **`+0.0408` `[+0.0122, +0.0720]`** | **`+0.0224` `[+0.0019, +0.0448]`** (`98.4%`) |
| **`NISQA_TEST_P501`** (`ODAQ + EARS + FOR`) | Tier 1 | `0.7006 → 0.7195` | `0.7111 → 0.7468` | `+0.0273` `[-0.0123, +0.0698]` | **`+0.0168` `[+0.0030, +0.0360]`** (`99.2%`) |
| **`NISQA_TEST_P501`** (`ODAQ + EARS + FOR`) | Tier 2 | `0.7006 → 0.7376` | `0.7111 → 0.7590` | `+0.0214` `[-0.0209, +0.0649]` | `+0.0109` `[-0.0111, +0.0436]` (`79.1%`) |
| **`NISQA_TEST_P501`** (`ODAQ + EARS + FOR`) | Tier 3 | `0.7006 → 0.7370` | `0.7111 → 0.7540` | `+0.0170` `[-0.0130, +0.0477]` | `+0.0065` `[-0.0147, +0.0297]` (`75.7%`) |
| **Strict LOFO `NISQA_TEST_FOR`** (`ODAQ + EARS` only) | Tier 1 | `0.6392 → 0.5871` | `0.6576 → 0.6047` | `+0.0176` `[-0.0054, +0.0410]` | `-0.0008` `[-0.0151, +0.0135]` (`45.3%`) |
| **Strict LOFO `NISQA_TEST_P501`** (`ODAQ + EARS` only) | Tier 1 | `0.7006 → 0.6739` | `0.7111 → 0.6745` | `+0.0006` `[-0.0268, +0.0267]` | `-0.0099` `[-0.0299, +0.0102]` (`15.8%`) |
| **Strict LOFO `NISQA_TEST_FOR`** (`ODAQ + EARS` only) | Tier 2 | `0.6392 → 0.5823` | `0.6576 → 0.6066` | `+0.0243` `[-0.0035, +0.0537]` | `+0.0059` `[-0.0145, +0.0260]` (`71.3%`) |
| **Strict LOFO `NISQA_TEST_P501`** (`ODAQ + EARS` only) | Tier 2 | `0.7006 → 0.6547` | `0.7111 → 0.6723` | `+0.0176` `[-0.0127, +0.0492]` | `+0.0071` `[-0.0140, +0.0316]` (`72.5%`) |
| **Strict LOFO `NISQA_TEST_FOR`** (`ODAQ + EARS` only) | Tier 3 | `0.6392 → 0.5882` | `0.6576 → 0.5695` | `-0.0188` `[-0.0497, +0.0113]` | **`-0.0372` `[-0.0604, -0.0152]`** (`0.1%`) |
| **Strict LOFO `NISQA_TEST_P501`** (`ODAQ + EARS` only) | Tier 3 | `0.7006 → 0.6572` | `0.7111 → 0.6599` | `+0.0027` `[-0.0288, +0.0339]` | `-0.0079` `[-0.0283, +0.0145]` (`23.3%`) |

- **Parameter-level evidence consistent with co-adaptation under 4-fold multi-domain CV (`MEASURED`):** In Tier 3 4-fold multi-domain CV, `forward_greedy` re-selects Google's exact published DTW parameters `(p = 0.32264, μ = 0.90395)` in **4/4 folds**, whereas `exact_dp` moves away from the published pair in **4/4 folds**, selecting `(p = 0.20, μ = 0.80)` in **3/4 folds** and `(p = 0.20, μ = 1.05)` in `1/4` fold.
- **Per-corpus recovery & regularization check (`MEASURED`):** Under 4-fold multi-domain CV (`λ = 0.01`), Tier 2 refitting eliminates **99%** of `ODAQ`'s frozen `-0.0157` gap (`0.8296` vs `0.8298`, `DiD = +0.0155`, 95% CI `[+0.0027, +0.0271]`, `p = 98.9%`), shows **69%** (`Tier 2`, `DiD = +0.0156`, CI `[-0.0082, +0.0433]`, `p = 87.3%`) to **76%** (`Tier 3`, `DiD = +0.0172`, CI `[-0.0067, +0.0444]`, `p = 90.0%`) point-estimate recovery of `EARS-EMO-OpenACE`'s frozen `-0.0227` drop (both EARS DiD CIs cross zero), and widens `exact_dp`'s lead on `NISQA_TEST_FOR` (`Tier 3` `+0.0467`, CI `[+0.0196, +0.0768]`, `DiD = +0.0283`, CI `[+0.0065, +0.0517]`) and `NISQA_TEST_P501` (`Tier 3` `+0.0300`, CI `[+0.0007, +0.0628]`). Stronger regularization (`λ = 0.05`) reproduces the full reversal (`0.7602` vs `0.7482`, `Δ = +0.0119`, `DiD = +0.0143`), whereas under-regularization (`λ = 0.002`) overfits the 24-parameter model on both aligners and eliminates the effect (`0.7387` vs `0.7429`, `DiD = -0.0018`).
- **Contrary single-domain holdout DiDs, macro-LOFO, & canonical default (`MEASURED`, [addendum `7860709235`](https://github.com/turian/verifyzimtohrli/issues/368#issuecomment-7860709235)):** Taken together, the 2×2 factorial **supports co-adaptation under multi-domain refitting at `λ ∈ {0.01, 0.05}`. The effect disappears at `λ = 0.002` and reverses significantly under single-domain holdouts**. When an entire acoustic domain is withheld from training (zero music in LOCO `holdout_ODAQ`, or zero VoIP in `LOFO-NISQA`), both aligners degrade below Google's 10-dataset frozen baseline, and **the DiD itself turns significantly negative** on three contrasts.
  - LOCO `ODAQ` no anchors Tier 2: `fg 0.7676 → 0.7553`, `dp 0.7758 → 0.7390`, `DiD = -0.0245 [-0.0407, -0.0096]`, `p(DiD > 0) = 0.000`.
  - LOCO `ODAQ` no anchors Tier 3: `fg 0.7676 → 0.7567`, `dp 0.7758 → 0.7406`, `DiD = -0.0244 [-0.0437, -0.0080]`, `p = 0.003`.
  - LOFO `NISQA_TEST_FOR` Tier 3: `fg 0.6392 → 0.5882`, `dp 0.6576 → 0.5695`, `DiD = -0.0372 [-0.0604, -0.0152]`, `p = 0.001`.

  LOCO `ODAQ` all Tier 3 also has a negative DiD point estimate (`DiD = -0.0064`), and under macro-LOFO `forward_greedy` beats `exact_dp` at Tier 1 (`0.7045` vs `0.7005`) and Tier 3 (`0.6935` vs `0.6808`). We therefore keep `google_bca3c9cd` as the canonical default profile unless parameters are jointly refitted across domains.

---

## 3. Out-of-range amplitudes, C++ OOM cliff, and `±32768` hazard

Full raw report: [verifyzimtohrli#366 comment](https://github.com/turian/verifyzimtohrli/issues/366#issuecomment-7835854823). Binary32 `[-1, 1]` boundary contract formalized in Lean 4 (`VerifyZimtohrli.unit_interval_f32_boundary_contract`) and Rust ([`tests/jasa_claims.rs`](https://github.com/turian/verifyzimtohrli/blob/ca445260ac8ced28b73a8e9133dd28a3904472cc/tests/jasa_claims.rs#L633)) in [verifyzimtohrli#373](https://github.com/turian/verifyzimtohrli/pull/373).

### Environment (`MEASURED`)

Ephemeral Ubuntu 24.04 Modal containers (`8` vCPU / `16 GiB`, `g++-14` `14.2.0-4ubuntu2~24.04.2`, `-O3 -march=x86-64 -ffp-contract=off -DHWY_COMPILE_ONLY_STATIC`, GNU Octave `8.4.0`, `ffmpeg 6.1.1-3ubuntu5`, `torch 2.16.0+cu132`, `torchzimtohrli==0.9.2`, `torch2fmodel==0.9.3`; Modal apps [`ap-8wrA8zrxjrybmoeWgehPFE`](https://modal.com/apps/turian/main/ap-8wrA8zrxjrybmoeWgehPFE), [`ap-NwoKS3gch7YBC0k2bbS8fI`](https://modal.com/apps/turian/main/ap-NwoKS3gch7YBC0k2bbS8fI), and [`ap-VqX4l5rKjP4yg9zKNRxny4`](https://modal.com/apps/turian/main/ap-VqX4l5rKjP4yg9zKNRxny4)).

### Full-scale `±1.0` safety and C++ OOM cliff `|x|_crit` (`MEASURED`)

- **In-domain `±1.0` adversarial safety:** The `10` adversarial `48 kHz` stereo pairs cover square `1 kHz`, Nyquist `+1/-1`, DC `±1.0`, uniform `U(-1, 1)` noise hitting exact `±1.0`, and resonant `1 kHz` sine, at `8 s` (`384,000` samples/ch) and `17 s` (`816,000` samples/ch). Pinned `google/zimtohrli@bca3c9cd` returned finite distances on all of them (`10/10` under `RLIMIT_AS = 4 GiB` + `30 s` timeout). It matched `torchzimtohrli==0.9.2` to `0.0` on `9/10` pairs and to `5.9605e-8` (`1` ULP) on the `17 s` sine.
- **Exact OOM cliff bisection (`1 s` mono `48 kHz`, `RLIMIT_AS = 4 GiB`, `15 s` timeout, `18` geometric steps, `< 0.0003%` bracket width):**

| Signal family | Scaling mode | At `32768.0` (`int16`-as-`f32`) | Max finite `\|x\|` | Min failing `\|x\|_crit` (`log2`) | Failure mode |
| --- | --- | --- | ---: | ---: | --- |
| `sine_1khz` vs `1050 Hz` | `both_scaled` | `finite` (`0.000331223`) | `3.803031e12` | `3.803042e12` (`2^41.7903`) | `std::bad_alloc` OOM |
| `sine_1khz` vs `1050 Hz` | `est_only_scaled` | `finite` (`0.003052175`) | `8.069210e12` | `8.069231e12` (`2^42.8756`) | `std::bad_alloc` OOM |
| `speech_like_noise` (`100–4k Hz`) | `both_scaled` | `finite` (`0.007002950`) | `4.067543e12` | `4.067554e12` (`2^41.8873`) | `std::bad_alloc` OOM |
| `speech_like_noise` (`100–4k Hz`) | `est_only_scaled` | `finite` (`0.012183487`) | `4.134436e12` | `4.134447e12` (`2^41.9108`) | `std::bad_alloc` OOM |
| `nyquist_alt` (`+1/-1` vs flip) | `both_scaled` | `finite` (`0.011433303`) | `7.738532e12` | `7.738552e12` (`2^42.8152`) | `std::bad_alloc` OOM |
| `nyquist_alt` (`+1/-1` vs flip) | `est_only_scaled` | `finite` (`0.022717714`) | `7.738532e12` | `7.738552e12` (`2^42.8152`) | `std::bad_alloc` OOM |

### Mild overshoot (`1.001×`–`2.0×` & `32768×`), Go CLI `ffmpeg`, and sibling `PQevalAudio` (`MEASURED`)

- **Why silent clipping is hazardous:** Across `5` peak-normalized signals (`3` ODAQ clips + speech-like noise + `1 kHz` sine), `torchzimtohrli==0.9.2` rejected `raw` with `ValueError` on `80/80` cases and matched `Pyohrli(clip(raw))` to `≤ 1.19e-7` (`≤ 2` ULP). Meanwhile, hard clipping distorted `Pyohrli` far more than small uniform gain overshoot because clipping adds sharp harmonics whereas Zimtohrli's level rescaling largely absorbs small uniform gain. Percentages in the table below are relative to the clipped score (`|raw − clip| / clip`):

| Gain `g` | `est_only` max `\|Pyohrli(raw) − Pyohrli(clip)\|` (`\|raw − clip\| / clip`) | `est_only` max `\|Pyohrli(raw) − Pyohrli(1.0)\|` | `both_scaled` max `\|Pyohrli(raw) − Pyohrli(clip)\|` (`\|raw − clip\| / clip`) | `both_scaled` max `\|Pyohrli(raw) − Pyohrli(1.0)\|` |
| ---: | ---: | ---: | ---: | ---: |
| `1.001` | `0.000249` (`28.5%`) | `0.000001` | `0.000301` (`32.6%`) | `0.000002` |
| `1.01` | `0.009502` (`93.9%`) | `0.000024` | `0.010689` (`94.5%`) | `0.000018` |
| `1.05` | `0.012003` (`95.1%`) | `0.000408` | `0.012789` (`95.3%`) | `0.000353` |
| `1.10` | `0.014246` (`95.8%`) | `0.000758` | `0.012719` (`94.9%`) | `0.000395` |
| `1.50` | `0.024775` (`223.5%`) | `0.004132` | `0.024797` (`206.0%`) | `0.000814` |
| `2.00` | `0.022831` (`187.1%`) | `0.005741` | `0.022498` (`161.7%`) | `0.001063` |
| `32768.0` | `0.020208` (`86.3%`) | `0.013947` | `0.021486` (`435.4%`) | `0.011485` |

- **Strict fail-closed boundary contract:** Both `torchzimtohrli==0.9.2` and `torch2fmodel==0.9.3` accepted `8/8` valid boundary values (`±1.0`, `±0.0`, `±2^-149`, `1 - 2^-24`, `32767/32768`) and rejected `5/5` out-of-range/non-finite values (`±(1 + 2^-23)`, `NaN`, `±Inf`) with `ValueError`. `torch2fmodel==0.9.3` additionally satisfies same-sign saturation identities `two_f_model(+1.0, +1.0) = two_f_model(-1.0, -1.0) = 100.0` (same-sign pairs only) and `score(int16(-32768), int16(-32768)).clipped = 100.0`.
- **Go CLI `ffmpeg` (`7:6.1.1-3ubuntu5`) `WAV → FLAC → pcm_s16le / 32768`:** `ffmpeg` saturates without wraparound (`+1.0, +1.5 → +32767`; `-1.0, -1.5 → -32768`). This introduces score deltas vs float `[-1, 1]` of up to `7.736e-4` across the tested ODAQ clips, with the second largest at `8.231e-5`. We omit individual ODAQ trial identifiers and scores under our [ODAQ disclosure policy](odaq.md#inputs-and-permissions). We infer (`INFERRED`) that these deltas are consistent with greedy DTW branch-perturbation amplification ([Section 5](#5-real-corpus-branch-margin-census-and-counterfactual-dtw-tie-break-flip-replay)), but we did not replay the `ffmpeg`-perturbed input.
- **McGill Octave `PQevalAudio-v1r0` (`GNU Octave 8.4.0`):** `audioread()` returns IEEE float32 WAV samples with `|x| > 1` (`1.05`, `1.5`, `32768.0`) verbatim without clipping. Our strict `verify2fmodel` `wavread.m` shim (`assert(bits == 16)`) fails closed (`rc = 1`). Under a permissive shim, `PQevalAudio` silently returns corrupted scores (`ODG = -3.845` at `32768.0` both-scaled vs `-0.513` at `1.0`, and clipped `2f = 0.000` / `raw = -19.47` at `32768.0` test-only).

---

## 4. Psychoacoustic blind spots, cross-corpus listening validation, and speed/memory frontier

Full raw report: [verifyzimtohrli#370 comment](https://github.com/turian/verifyzimtohrli/issues/370#issuecomment-7838735948). The paired report is on [verify2fmodel#295](https://github.com/turian/verify2fmodel/issues/295), and the operational caps inform [torchzimtohrli#332](https://github.com/turian/torchzimtohrli/issues/332).

### Environment (`MEASURED`)

Ephemeral Modal containers (`NVIDIA L4 sm_89`, `8` allocated vCPU / `16 GiB` RAM, `torch 2.16.0+cu132`, CUDA `13.2`, `numpy 2.5.5`, `scipy 1.18.1`, `g++ 13.3.0`, GNU Octave `8.4.0`; Modal apps [`ap-mg1PFp1lGGFFEMkfb60GxQ`](https://modal.com/apps/turian/main/ap-mg1PFp1lGGFFEMkfb60GxQ), [`ap-C7dLkF0ELwKcWRkFKc3Vpd`](https://modal.com/apps/turian/main/ap-C7dLkF0ELwKcWRkFKc3Vpd), and [`ap-fQWF9x4y5tqbqSvknQBa3n`](https://modal.com/apps/turian/main/ap-fQWF9x4y5tqbqSvknQBa3n); `SEBASS-DB` runs `ap-ZY2ArvZhi0BGgsf3jVqo1r` and `ap-sDYABFvfEvHILdZ2NJOfw9`).

### Deterministic 69-probe psychoacoustic sanity & blind-spot suite (`MEASURED`)

Evaluated on `48 kHz`, `3.0 s` harmonic+chirp+transient probes at `-6 dBFS` (plus `10 s` late-corruption probes). Across all `69` probes, `torchzimtohrli==0.9.2` CPU matched pinned C++ `Pyohrli` `bca3c9cd` SSE2 to `0.00e+00` on `65/69` probes (max `5.96e-08`, `1` ULP `f32`), and L4 CUDA `cuda_fused` matched CPU to `0.00e+00` on all `69/69` probes.

| Behavior | Representative probe(s) | `torchzimtohrli` (`0.9.2`, lower = closer) | `torch2fmodel` (`0.9.3`, `[0, 100]`, higher = better) | Takeaway |
| --- | --- | --- | --- | --- |
| Identity & silent reference | `(x, x)` / `(0, 0)` / `(0, x)` / `(x, 0)` | `0.0` / `0.0` / `0.050722` / `0.050722` | `100.0` / `100.0` / `100.0` / `6.6693` | `torchzimtohrli` catches silent-reference injection where `torch2fmodel` returns `100.0` |
| Polarity & stereo polarity blindness | `(x, -x)` and stereo `(L, -R)` | **`0.000000`** / **`0.000000`** | **`100.0000`** / **`100.0000`** | Both models are blind to polarity inversion and single-channel stereo polarity flip |
| Pure sample delay | `16` / `48` / `240` (`5 ms`) / `480` (`10 ms`) / `4800` (`100 ms`) samp | `0.000005` / `0.000048` / **`0.000862`** / **`0.000223`** / `0.003392` | `97.40` / `87.36` / `74.30` / `60.98` / `16.26` | Non-monotonic in `torchzimtohrli` (`480` samp drops `3.9×` vs `240` samp near one `564`-sample / `11.75 ms` frame stride); monotonic collapse in `torch2fmodel` |
| Monotonic degradations | AWGN `60 → 0 dB`; LPF `16 → 3.5 kHz`; clip `-9 → -18 dBFS` | `0.000014 → 0.033669`; `0.000013 → 0.019881`; `0.002229 → 0.020945` | `100.0 → 3.77`; `100.0 → 38.81`; `43.46 → 16.99` | Both models are strictly monotonic on SNR, LPF cutoff, and hard clipping |
| Simultaneous masking | `1 kHz` masker + `1.05 kHz` in-band vs `4.0 kHz` out-of-band (`-36 dBFS`) | `0.000004` vs `0.011692` (`~2,900×`) | `100.0000` vs `42.5818` | Strong in-band masking selectivity in both models |
| Joint SPL / level dependence | Fixed `20 dB` SNR scaled `-12` / `-36` / `-48 dBFS` | `0.014614` / `0.007133` / `0.000872` (`17×` drop) | `23.50` / `50.82` / `100.0` | Not level-invariant: quieter playback pushes distortion toward the loudness bias floor |
| Late corruption (`10 s`) | `3 s` clean + `7 s` noise (aligned / `2.55 s` drift) | `0.021358` / `0.025449` (`0–1` unvisited of `852` frames) | `0.0000` / `0.0000` | Sustained late corruption is detected (`1,494` / `1,590` forward-greedy steps reach frame `851`) |
| Triangle-inequality violations | `tri2_snr`: `d(x,20)+d(20,10)` vs `d(x,10)`; `tri3_gain`: `d(x,0.9x)+d(0.9x,0.5x)` vs `d(x,0.5x)` | `0.018883 < 0.023715` (`+25.6%`); `0.000346 < 0.000414` (`+19.7%`) | `23.51 / 32.73 / 12.76`; `71.24 / 41.75 / 38.86` | Concrete subadditivity violations confirmed identically on CPU, L4 CUDA, and C++ `Pyohrli` |

### Open cross-corpus human listening validation (`MEASURED` & explicit `UNMEASURED`)

Metrics are sign-aligned so positive values indicate agreement with human ratings (`-ρ`, `-τ_b`, `-r` for `torchzimtohrli`). ITU-T P.1401 fits use globally monotonic cubic polynomials (in-sample and out-of-fold LORO / `10`-fold group CV); `95%` CIs use source-clustered bootstrap (`B = 2,000` rank/linear, `200–400` P.1401, seed `42`).

| Corpus (domain, `N`, `K` clusters) | Exposure (`tz` / `2f`) | Metric | Global `\|ρ\|` [95% CI] | Within-trial `\|ρ\|` | Global `\|τ_b\|` [95% CI] | Raw `\|r\|` | P.1401 `r` (LORO) | P.1401 RMSE (LORO) | Paired `Δ\|ρ\|` (`tz − 2f`) [95% CI] |
| --- | --- | --- | --- | ---: | --- | ---: | --- | --- | --- |
| **`mcernak/EARS-EMO-OpenACE`** (`48 kHz` emotional speech codecs, `N=144`, `K=36`, no anchors) | held-out / held-out | `torchzimtohrli` | `0.7437` `[0.677, 0.802]` | `0.7000` | `0.5215` `[0.462, 0.586]` | `0.7850` | `0.7949` (`0.7845`) | `14.27` (`14.60`) | `-0.0001` `[-0.070, +0.058]` |
| | | `torch2fmodel` | `0.7437` `[0.698, 0.791]` | `0.7889` | `0.5338` `[0.486, 0.594]` | `0.7569` | `0.7929` (`0.7842`) | `14.34` (`14.60`) | |
| **`NISQA_TEST_FOR`** (`48 kHz` VoIP/noise/codecs, `N=240`, `K=240`, `80` len mismatches) | held-out / held-out | `torchzimtohrli` | `0.6392` `[0.548, 0.716]` | `0.0833` | `0.4611` `[0.390, 0.528]` | `0.6348` | `0.7004` (`0.6860`) | `0.618` (`0.630`) | **`+0.3064` `[+0.180, +0.432]`** |
| | | `torch2fmodel` | `0.3328` `[0.200, 0.462]` | `0.0203` | `0.2438` `[0.152, 0.340]` | `0.4499` | `0.4589` (`0.4429`) | `0.769` (`0.777`) | |
| **`NISQA_TEST_P501`** (`48 kHz` P.501 speech/VoIP, `N=240`, `K=4`, `96` len mismatches) | held-out / held-out | `torchzimtohrli` | `0.7007` `[0.697, 0.705]` | `0.2899` | `0.5173` `[0.508, 0.528]` | `0.6378` | `0.7585` (`0.7541`) | `0.663` (`0.669`) | **`+0.3111` `[+0.258, +0.401]`** |
| | | `torch2fmodel` | `0.3896` `[0.300, 0.442]` | `0.0842` | `0.2873` `[0.228, 0.333]` | `0.5252` | `0.5328` (`0.5265`) | `0.862` (`0.866`) | |

- **`SEBASS-DB` (`audiolabs-erlangen.de`, source separation, global `|ρ|` `MEASURED`; Kendall/P.1401/CIs `UNMEASURED` due to worker timeout before JSON return):** Two Modal runs (`ap-ZY2ArvZhi0BGgsf3jVqo1r`, `ap-sDYABFvfEvHILdZ2NJOfw9`) gave identical global `|ρ|` values.
  - `SEBASS_SASSEC` (`N = 168`, exposed calibration for `torch2fmodel`, overlap-marked for `torchzimtohrli`): `tz 0.8797 / 2f 0.8999`.
  - `SEBASS_SiSEC08` (`N = 140`, overlap-marked `tz` / held-out `2f`): `tz 0.8414 / 2f 0.8737`.
  - `SEBASS_SiSEC18` (`N = 120`): `tz 0.6858 / 2f 0.7957`.
  - `SEBASS_SAOC` (`N = 276`): `tz 0.8044 / 2f 0.7838`.
  - `SEBASS_PEASS-DB` (`N = 70`): `tz 0.5202 / 2f 0.4393`.
- **Explicit `UNMEASURED` scope:**
  - **`WASPAA 2025 Metrics Bake-Off`** (Zenodo `15843080` / `24332144`): `UNMEASURED`. Zenodo returned `HTTP 403 Forbidden` to Modal cloud egress IPs, and per policy we attempted no anti-bot workaround.
  - **Full 4-cohort `ODAQ-Collection` sweep** (`2024-icassp` `210`, `2025-aes` `182`, `2025-lanzendorfer` `176`, `proposed-addition` `148`): `UNMEASURED` in this sweep. We scored `692` pairs before the timeout and found `24` real stereo items exceeding `torchzimtohrli==0.9.2`'s `816,000`-sample / `17.0 s` 2-channel guard. We halted retries to respect the spend cap. Section 2 reports the `210`-trial baseline.
  - **Remaining probes:** Temporal forward/backward masking offsets and resampler variance (`soxr` vs `torchaudio` vs `scipy`) remain `UNMEASURED`. [Section 5](#5-real-corpus-branch-margin-census-and-counterfactual-dtw-tie-break-flip-replay) reports the targeted DTW tie-break margin and counterfactual flip audits, which are now `MEASURED`.

### Speed, memory, and operational caps (`48 kHz` mono, Modal L4 + `8` vCPU, `MEASURED`)

Warm median latency (`ms`), throughput (`RTF = B × D / wall_s`), and peak CUDA allocation (`torch.cuda.max_memory_allocated()`, MiB).

| Implementation / Device | `B=1, 1 s` | `B=1, 5 s` | `B=1, 10 s` | `B=8, 5 s` | `B=32, 5 s` | `B=64, 1 s` | `B=64, 5 s` | `B=64, 10 s` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`torchzimtohrli` L4 CUDA (`cuda_fused`)** | `55.8 ms` (`17.9x`, `2.6 MiB`) | `205.8 ms` (`24.3x`, `13.1 MiB`) | `396.6 ms` (`25.2x`, `26.3 MiB`) | `284.7 ms` (`140.5x`, `103.5 MiB`) | `313.0 ms` (`511.3x`, `413.0 MiB`) | **`73.2 ms` (`874.5x`, `165.7 MiB`)** | **`374.2 ms` (`855.2x`, `823.9 MiB`)** | **`ValueError`** (`>384k` samp/ch cap) |
| **`torchzimtohrli` CPU (`8` thr)** | `3,578 ms` (`0.28x`) | `18,168 ms` (`0.28x`) | `36,583 ms` (`0.27x`) | `20,046 ms` (`2.00x`) | `25,184 ms` (`6.35x`) | `6,818 ms` (`9.39x`) | `36,318 ms` (`8.81x`) | **`ValueError`** (`>384k` samp/ch cap) |
| **`torchzimtohrli` CPU (`1` thr)** | `3,537 ms` (`0.28x`) | `18,047 ms` (`0.28x`) | `36,160 ms` (`0.28x`) | — | — | — | — | — |
| **C++ `Pyohrli` SSE2 (`1` thr)** | `24.5 ms` (`40.9x`) | `135.9 ms` (`36.8x`) | `293.2 ms` (`34.1x`) | — | — | — | — | — |
| **C++ `Pyohrli` Highway SIMD (`1` thr)** | **`8.96 ms` (`111.6x`)** | **`55.3 ms` (`90.5x`)** | **`143.8 ms` (`69.6x`)** | — | — | — | — | — |
| **`torch2fmodel` L4 CUDA (FP64 internal)** | `58.9 ms` (`17.0x`, `7.1 MiB`) | `289.8 ms` (`17.3x`, `15.3 MiB`) | `569.7 ms` (`17.6x`, `25.8 MiB`) | `283.8 ms` (`141.0x`, `118.8 MiB`) | `304.8 ms` (`525.0x`, `470.0 MiB`) | `110.7 ms` (`577.9x`, `436.5 MiB`) | `492.5 ms` (`649.8x`, `939.6 MiB`) | `974.8 ms` (`656.5x`, `1,566.6 MiB`) |
| **`torch2fmodel` CPU (`8` thr)** | `43.8 ms` (`22.8x`) | `209.1 ms` (`23.9x`) | `428.9 ms` (`23.3x`) | `489.9 ms` (`81.6x`) | `2,092 ms` (`76.5x`) | `698.4 ms` (`91.6x`) | `3,828 ms` (`83.6x`) | `7,703 ms` (`83.1x`) |
| **`torch2fmodel` CPU (`1` thr)** | `77.3 ms` (`13.0x`) | `353.9 ms` (`14.1x`) | `733.0 ms` (`13.6x`) | — | — | — | — | — |
| **McGill `PQevalAudio-v1r0` Octave (`1` thr)** | `7,982 ms` (`0.13x`) | `40,934 ms` (`0.12x`) | `80,695 ms` (`0.12x`) | — | — | — | — | — |

- **Speed takeaways:** Batched L4 GPU (`cuda_fused`) beats single-core Highway SIMD C++ `Pyohrli` by `7.8–9.5×` (`874.5x` RTF at `B = 64 × 1 s`, `855.2x` RTF at `B = 64 × 5 s`). Conversely, unbatched `B = 1` L4 GPU (`17.9x–25.2x` RTF) is `2.8–6.2×` slower than native Highway C++, and PyTorch CPU (`0.28x` RTF at `B = 1`) is `~326×` slower than native Highway C++ (`18,047 ms` vs `55.3 ms` at `5 s`).
- **Operational caps & autograd (`MEASURED`, tracked in [torchzimtohrli#332](https://github.com/turian/torchzimtohrli/issues/332)):**
  - `check_extent` rejects `B = 32 × 10 s` and `B = 64 × 10 s` (`at most 384000 samples per channel`) and rejects `24` real stereo clips exceeding `17.0 s` (`816,000` samples/ch) in `turian/ODAQ-Collection`.
  - Forward+backward autograd on L4 CUDA (`48 kHz` mono) was hard-capped at `B*C*T <= 16384` (`0.341 s` at `48 kHz`) and took `12,560 ms` (`0.027x` RTF, `49.7 MiB` VRAM) in `torchzimtohrli==0.9.2` due to un-fused PyTorch fallback (`B = 1 × 5 s` and `B = 8 × 5 s` raised `ValueError`). That cap held through 0.9.6. From 0.9.7, ordinary reverse mode accepts `B*C*T <= 960,000`, and derivatives that PyTorch records operation by operation keep the lower cap. For comparison, `torch2fmodel==0.9.3` runs `B = 1, T = 16,384` in `51.8 ms` (`6.59x` RTF, `11.7 MiB`), `B = 1 × 5 s` in `631.2 ms` (`7.92x` RTF, `120.6 MiB`), and `B = 8 × 5 s` in `633.8 ms` (`63.1x` RTF, `979.1 MiB` VRAM).

---

## 5. Real-corpus branch-margin census and counterfactual DTW tie-break flip replay

Full raw receipt: [verifyzimtohrli#396 comment](https://github.com/turian/verifyzimtohrli/issues/396#issuecomment-7860849748). Offline executable receipt invariants: [`tests/margins_and_jasa_ablation_receipt.rs`](../tests/margins_and_jasa_ablation_receipt.rs).

### Environment and exact parity gate (`MEASURED`)

We measured every discrete branch margin across canonical `torchzimtohrli==0.9.3` (`google_bca3c9cd`) on **ODAQ** (`420` trial-channels / `388` unique channels from `194` distinct decoded pairs, `turian/ODAQ-Collection@64f2f2e7f8bc43a788d534a6c95a1372eacccf3b`, XML totals SHA-256 `5cfb5d7993f47a19…`), strictly held-out **`mcernak/EARS-EMO-OpenACE`** (`144` mono channels, `@31acd607eb4fb1d136677fab2aa6ced0af0e1194`, `metadata.csv` SHA-256 `ea296ebe5d339a57…`), strictly held-out **`NISQA_TEST_FOR`** (`240` channels, CSV SHA-256 `93fd9162c1568a7b…`), and strictly held-out **`NISQA_TEST_P501`** (`240` channels, CSV SHA-256 `1114f779b8adb9bd…`) inside a single batched ephemeral Modal container (`NVIDIA L4 sm_89`, `8` vCPU / `16 GiB`, `torch 2.16.0+cu132`, CUDA `13.2`, `numpy 2.5.5`, `scipy 1.18.1`, `numba 0.68.1`, app [`ap-VxFHGct8FhV5LdX2wn2Jwt`](https://modal.com/apps/turian/main/ap-VxFHGct8FhV5LdX2wn2Jwt), `696.8 s` remote wall, script SHA-256 `36701201826cb052125e3f70276887bef99b77ac31d49db6495d22f6521405a7`). Baseline parity verified **`0` path mismatches** across all `1,012` unique channels and **`0.000e+00`** max `|Δ|` against `torchzimtohrli.distance()` on all four corpora (`ODAQ |ρ| = 0.836879`, `EARS |ρ| = 0.743688`, `NISQA_TEST_FOR |ρ| = 0.639208`, `NISQA_TEST_P501 |ρ| = 0.700723`).

### Key findings (`MEASURED`, with `INFERRED` mechanistic links labelled explicitly)

1. **Zero exact or sub-`1e-6` DTW ties across `1,199,286` real forward-greedy steps, yet counterfactual single-step flips amplify into `3.402e-4`–`2.074e-3` macroscopic jumps on the 1% tail (`MEASURED`).** Across `574,235` ODAQ (`420` trial-ch), `89,208` EARS (`144` ch), `278,746` `NISQA_TEST_FOR` (`240` ch), and `257,097` `NISQA_TEST_P501` (`240` ch) steps (`1,199,286` total; `1,127,882` using `388` unique ODAQ channels), there are **`0` exact ties**, **`0` `≤ 1 ULP` near-ties**, **`0` `≤ 1e-12`**, and **`0` `< 1e-6`** margins. The tightest positive margin anywhere is `1.360e-6` (`2.99 × 10^6` binary64 ULPs) on `NISQA_TEST_P501`. Replaying a single counterfactual tie-break flip (forcing the runner-up move) at each channel's tightest DTW step usually reconverges in **`2` steps** (`412/420` ODAQ, `144/144` EARS, median `|Δscore|` `2.74e-6` ODAQ / `5.72e-6` EARS). The 1% tail behaves differently. On the worst ODAQ 1%-tail channel (`min_margin = 2.59e-3`), a *single* forced flip takes **`24` steps** to reconverge and produces a **`3.402e-4`** jump (other-channel top-5 flip `3.425e-4`; ODAQ stereo RMS flip max `1.894e-4`). `NISQA_TEST_FOR`/`P501` reach **`1.142e-3`** / **`2.074e-3`** with up to `54` / `56` detour steps. We omit the individual ODAQ trial identifier, pair index, and score under our [ODAQ disclosure policy](odaq.md#inputs-and-permissions). We infer (`INFERRED`) that this detour amplification is consistent with accumulated `float32` filterbank perturbations (`ffmpeg` PCM16 quantization or `Verificarlo` stochastic rounding) crossing `~1e-3`–`1e-2` margins to produce the `7.736e-4` worst ODAQ shift recorded in [Section 3](#3-out-of-range-amplitudes-c-oom-cliff-and-32768-hazard). We did not replay the `ffmpeg`-perturbed input, and the `3.402e-4` jump is `~2.3×` smaller than `7.736e-4` and was observed on a different ODAQ pair.
2. **The NSIM `C_8 = 0.6325126` (`f32`) structural clamp kink is heavily active on real audio (`MEASURED`).** On ODAQ (`420` trial-ch, `73.56M` cells), **`1,231,470` cells (`1.674%`)** hit `structure_base ≤ C_8` across `306/420` channels (`72.9%`), including **`52,716` strictly negative cells (`0.072%`)** that would evaluate to `NaN` without the clamp. On held-out EARS (`11.44M` cells), **`15,076` cells (`0.132%`)** are clamped (`12` negative). On held-out VoIP (`NISQA_TEST_FOR` & `P501`, `68.65M` cells combined), **`5.754%`–`5.765%`** (`3,953,836` cells) hit the clamp, including **`245,540` strictly negative cells** (`100,263` FOR + `145,277` P501) and **`3` exact `== C_8_f32` hits** (`2` FOR + `1` P501).
3. **`RescaleToMatchEnergy` hits exact peak equality (`2/420` ODAQ channels) and `< 1e-4` near-ties (`93/420` ODAQ channels), while intra-spectrogram peak argmax has `0` ties (`MEASURED`).** `RescaleToMatchEnergy` is value-continuous at `max_a == max_b` with an `8.3%` slope kink (`_DOWN = 0.5828` vs `_UP = 0.6310`). Across all `2,024` unique spectrograms (`776 + 288 + 480 + 480`), intra-spectrogram argmax has `0` exact ties and `0` `≤ 1 ULP` near-ties (min relative margin `1.155e-5` on `NISQA_TEST_FOR`).
4. **`WindowMean` `float32` prefix sums reach cancellation ratios up to `2^40` on quiet post-transient frames, yet `0` variance cells dip negative and end-to-end drift stays `≤ 5.96e-7` (`MEASURED`; `C_3 = 1.952` damping `INFERRED`).** Peak prefix sums reach `442,010.72` (`db2` on ODAQ, `ulp = 0.03125`, internal window error `0.146240`, `floor(log2(|prefix|/|window|)) = 38`). On `NISQA_TEST_FOR` and `NISQA_TEST_P501`, `floor(log2(|prefix|/|window|))` reaches `40` (`da*db`). That is beyond binary32's 24-bit significand, so the window value is pure rounding residue. Even so, `0` negative variance cells occur across all four corpora, and the controlled `F1` ablation ([Section 6](#6-single-factor-and-joint-windowmean-and-jasa-oct-2026-rank-flip-ablation)) measures end-to-end score drift `≤ 5.96e-7` with `0` rank flips. We propose damping by NSIM's `C_3 = 1.952` stabilization constant as the `INFERRED` mechanism. We have not ablated it independently.

### Forward-greedy DTW margins & counterfactual tie-break flip replay (`MEASURED`)

| Corpus (`channels`) | Total DTW steps | Exact ties | `≤ 1 ULP` | `< 1e-6` | `< 1e-3` | Min pos. margin (`log2`, ULPs) | Median ch tightest margin | Counterfactual flip `\|Δscore\|` med / p95 / max | Reconverged (med / max steps) | Endpoint changed |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | --- | ---: |
| **ODAQ (`420` trial-ch)** | `574,235` | **`0`** | **`0`** | **`0`** | `208` | `2.126e-6` (`-19`, `9.35e6` ULP) | `1.571e-3` | `2.74e-6` / `1.81e-5` / **`3.402e-4`** | `412/420` (`2` / `24`) | `8/420` |
| **ODAQ (`388` unique ch)** | `502,831` | **`0`** | **`0`** | **`0`** | `180` | `2.126e-6` (`-19`, `9.35e6` ULP) | `1.691e-3` | `2.74e-6` / `1.72e-5` / **`3.402e-4`** | `380/388` (`2` / `24`) | `8/388` |
| **EARS-EMO-OpenACE (`144` ch)** | `89,208` | **`0`** | **`0`** | **`0`** | `82` | `1.458e-5` (`-17`, `1.28e8` ULP) | `1.382e-3` | `5.72e-6` / `2.12e-5` / `3.427e-5` | `144/144` (`2` / `2`) | `0/144` |
| **`NISQA_TEST_FOR` (`240` ch)** | `278,746` | **`0`** | **`0`** | **`0`** | `99` | `7.733e-6` (`-17`, `3.40e7` ULP) | `2.030e-3` | `6.79e-6` / `3.46e-5` / **`1.142e-3`** | `239/240` (`2` / `54`) | `1/240` |
| **`NISQA_TEST_P501` (`240` ch)** | `257,097` | **`0`** | **`0`** | **`0`** | `129` | **`1.360e-6`** (`-20`, `2.99e6` ULP) | `1.429e-3` | `7.42e-6` / `4.31e-5` / **`2.074e-3`** | `237/240` (`2` / `56`) | `3/240` |

### NSIM `C_8 = 0.632512629` (`f32`) clamp kink, `RescaleToMatchEnergy`, and `WindowMean` census (`MEASURED`)

| Corpus | Total `(t, c)` cells | `C_8` clamped `≤ C_8` (`%`) | Strictly neg. `< 0` (`%`) | Exact `== C_8` | `Rescale` ties (`== 0` / `< 1e-4`) | `WindowMean` peak `\|prefix\|` (`ulp`) | Max internal window err (`f32` / `f64`) | Max `floor(log2(\|prefix\|/\|win\|))` (`tensor`) | Neg. `var` cells |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ODAQ (`420` trial-ch)** | `73,555,840` | **`1,231,470` (`1.674%`)** | **`52,716` (`0.072%`)** | `0` | **`2`** / `93` | — *(388-ch below)* | — | — | — |
| **ODAQ (`388` unique ch)** | `64,412,032` | **`945,106` (`1.467%`)** | **`49,016` (`0.076%`)** | `0` | **`2`** / `77` | **`442,011`** (`0.03125`, `db2`) | **`0.1462`** / `0.1462` | **`38`** (`db2`; `37` `dadb`) | **`0`** |
| **EARS-EMO-OpenACE (`144` ch)** | `11,437,056` | **`15,076` (`0.132%`)** | `12` (`0.0001%`) | `0` | `0` / `0` | `90,687` (`7.81e-3`, `da2`) | `0.0208` / `0.0208` (`a`) | `32` (`dadb`) | **`0`** |
| **`NISQA_TEST_FOR` (`240` ch)** | `35,710,208` | **`2,054,759` (`5.754%`)** | **`100,263` (`0.281%`)** | **`2`** | `0` / `1` | `298,701` (`0.03125`, `db2`) | `0.0854` / `0.0854` (`dadb`) | **`40`** (`dadb`, `1.26e12`) | **`0`** |
| **`NISQA_TEST_P501` (`240` ch)** | `32,939,136` | **`1,899,077` (`5.765%`)** | **`145,277` (`0.441%`)** | **`1`** | `0` / `0` | `172,422` (`0.0156`, `db2`) | `0.0771` / `0.0773` (`db2`) | **`40`** (`dadb`, `1.13e12`) | **`0`** |

---

## 6. Single-factor and joint `WindowMean` and *JASA* (Oct 2026) rank-flip ablation

Full raw receipt: [verifyzimtohrli#397 comment](https://github.com/turian/verifyzimtohrli/issues/397#issuecomment-7860849946). Offline executable receipt invariants: [`tests/margins_and_jasa_ablation_receipt.rs`](../tests/margins_and_jasa_ablation_receipt.rs).

### Protocol and ablation factors (`MEASURED`)

In the same batched Modal container (`ap-VxFHGct8FhV5LdX2wn2Jwt`, `torchzimtohrli==0.9.3`), we ran controlled single-factor and joint ablations across all four public listening corpora (`834` trials / `1,044` channels) relative to canonical `base_bca3c9cd`, with sign-aligned human correlations and source/condition-clustered paired bootstrap 95% CIs (`B = 10,000`, seed `42`):

- **`F1_direct_win_f32` (`F1b_direct_win_f64`):** Replace `WindowMean` `float32` prefix-sum subtraction with direct active-window summation (Class B cancellation fix).
- **`F2_jasa_5x5`:** *JASA* Oct 2026 `5 × 5` NSIM patch vs `bca3c9cd` `8 × 5` patch.
- **`F3a` / `F3b` / `F3c` (3-way *JASA* `$L_p$` DTW local cost disambiguation vs `bca3c9cd` `‖a - b‖_2^(2p)`):** `F3a_jasa_lp_sum` (`∑|a_k - b_k|^p = ‖a - b‖_p^p`), `F3b_jasa_lp_quasi` (`(∑|a_k - b_k|^p)^(1/p) = ‖a - b‖_p`), and `F3c_jasa_l2_p` (`‖a - b‖_2^p`).
- **`F4_jasa_82pct_lin` (`F4b_jasa_82pct_pow`):** *JASA* Oct 2026 `82%` partial linear level-gap contraction (`w = 0.41`, preserving peak order) vs `bca3c9cd` overcorrected peak reversal (`cora + corb = 1.21385 > 1`), plus a log-space power-contraction control (`F4b`).

### Executive takeaways (`MEASURED`)

1. **Class B `WindowMean` cancellation fix (`F1`) is ranking-inert on real corpora (`0 / 8,286` within-group flips, `0 / 89,601` global flips, `0` tie collapses/breaks, `Δ|ρ| = 0.000000 [0.0, 0.0]` everywhere).** Identically for `F1_direct_win_f32` and `F1b_direct_win_f64`, end-to-end trial score shifts stay `≤ 9.01e-8` (ODAQ-all), `≤ 5.96e-8` (EARS), `≤ 3.58e-7` (`NISQA_TEST_FOR`), and `≤ 5.96e-7` (`NISQA_TEST_P501`), with OOF P.1401 `r` shifting `< 1.1e-6`. Keeping `prefix_f32` canonical preserves `0 ULP` C++ parity at zero perceptual ranking cost.
2. ***JASA* 2026 `82%` linear level contraction (`F4`) significantly improves both held-out VoIP corpora while mildly lowering ODAQ-all and non-significantly lowering EARS.** Replacing peak reversal with `F4_jasa_82pct_lin` boosts `NISQA_TEST_FOR` **`|ρ| +0.0361 [+0.0138, +0.0609]`** (OOF `r +0.0257 [+0.0136, +0.0395]`) and `NISQA_TEST_P501` **`|ρ| +0.0347 [+0.0029, +0.0759]`** (10-fold OOF `r +0.0103 [-0.0089, +0.0318]` crossing zero; 4-fold LORO `r 0.7541 → 0.7661`), with `F4b` matching within `0.00151` `|ρ|` everywhere. Conversely, `F4` mildly lowers `ODAQ`-all (`-0.0072 [-0.0137, -0.0017]`, strictly negative CI, although LORO P.1401 `r` rises `0.7422 → 0.8072`, `+0.0650 [-0.0130, +0.1507]`; ODAQ non-anchor `-0.0060 [-0.0142, +0.0009]`) and non-significantly lowers `EARS-EMO-OpenACE` (`-0.0124 [-0.0391, +0.0070]`, LORO `r -0.0041 [-0.0244, +0.0146]`).
3. **`F3a` significantly degrades all four corpora under frozen parameters, while `F3b` and `F3c` have negative point estimates on all four (with `NISQA_TEST_P501` and `EARS` `F3c` crossing zero) and `F3` dominates joint *JASA* shifts.** `F3a` (`‖a - b‖_p^p`) has strictly negative 95% CIs on **all four corpora** (`-0.0370` ODAQ-all, `-0.0405` EARS, **`-0.1176`** `NISQA_TEST_FOR`, `-0.0366` `NISQA_TEST_P501`), flipping `5.2%–8.5%` of global pairs (`τ_b` vs base `0.831–0.897`). `F3b` (`‖a - b‖_p`) drops `-0.0349` to **`-0.0954`** (strictly negative CIs on ODAQ-all, EARS `-0.0689`, and FOR `-0.0954`; P501 `-0.0377 [-0.0918, +0.0088]` crosses zero), flipping up to `11.4%` of global pairs (`τ_b = 0.772`). `F3c` (`‖a - b‖_2^p`) drops `-0.0191` ODAQ-all and `-0.0398` FOR (both CIs `< 0`), while `NISQA_TEST_P501` (`-0.0275 [-0.0650, +0.0016]`) and `EARS` (`-0.0008 [-0.0099, +0.0080]`, neutral) cross zero. On the ODAQ non-anchor subset (`N = 150`), excluding anchors removes the `F3a`/`F3b` Spearman drops (`+0.0014 [-0.0276, +0.0185]` / `+0.0045 [-0.0360, +0.0257]`), while `F2`, `F3c`, `F4`, and all joint *JASA* arms stay mildly negative (`-0.0042` to `-0.0147`).
4. ***JASA* 2026 `5 × 5` NSIM patch (`F2`) is neutral on ODAQ/EARS (`-0.0011` / `-0.0008`) but significantly degrades both VoIP corpora (`-0.0322 [-0.0454, -0.0205]` on `NISQA_TEST_FOR`, `-0.0140 [-0.0297, -0.0015]` on `NISQA_TEST_P501`).**
5. **Joint *JASA* 2026 (`F2 + F3* + F4`, with or without `F1`) yields negative `|ρ|` point estimates across all four corpora (`-0.0102` to `-0.1016`).** The CIs are strictly negative on ODAQ-all and `NISQA_TEST_FOR` across all three DTW variants and on EARS for `lp_sum`/`lp_quasi`. `NISQA_TEST_P501` crosses zero on all six joint arms (`J_jasa_lp_sum`, `J_jasa_lp_quasi`, and `J_jasa_l2_p`, each with and without `F1`), and `EARS` crosses zero on `J_jasa_l2_p` and `J_jasa_l2_p_F1`. In contrast, **`J_F2_F4_lin`** (preserving Google's `‖a - b‖_2^(2p)` DTW) is neutral-to-positive on VoIP (`+0.0042` FOR, `+0.0200` P501, CIs crossing zero) and mildly negative on ODAQ/EARS (`-0.0057` / `-0.0103`, CIs crossing zero), isolating `F3` (`$L_p$` DTW) as the primary breaking delta under frozen parameters.

### Cross-corpus single-factor and joint ablation summary (`MEASURED`, exact raw JSON values)

| Arm | ODAQ-all (`N=210`) `\|ρ\|` (`Δ` [95% CI]) · LORO `r` | EARS (`N=144`) `\|ρ\|` (`Δ` [95% CI]) · LORO `r` | `NISQA_TEST_FOR` (`N=240`) `\|ρ\|` (`Δ` [95% CI]) · OOF `r` | `NISQA_TEST_P501` (`N=240`) `\|ρ\|` (`Δ` [95% CI]) · OOF `r` / 4-LORO | Within / Global rank flips (4-corpus sum) |
| --- | --- | --- | --- | --- | ---: |
| `base_bca3c9cd` | `0.8369` (base) · `0.7422` | `0.7437` (base) · `0.7845` | `0.6392` (base) · `0.6860` | `0.7007` (base) · `0.7433` / `0.7541` | `0/8,286` · `0/89,601` |
| **`F1_direct_win_f32`** | `0.8369` (`+0.0000 [0, 0]`) · `0.7422` | `0.7437` (`+0.0000 [0, 0]`) · `0.7845` | `0.6392` (`+0.0000 [0, 0]`) · `0.6860` | `0.7007` (`+0.0000 [0, 0]`) · `0.7433` / `0.7541` | **`0/8,286`** · **`0/89,601`** |
| `F1b_direct_win_f64` | `0.8369` (`+0.0000 [0, 0]`) · `0.7422` | `0.7437` (`+0.0000 [0, 0]`) · `0.7845` | `0.6392` (`+0.0000 [0, 0]`) · `0.6860` | `0.7007` (`+0.0000 [0, 0]`) · `0.7433` / `0.7541` | **`0/8,286`** · **`0/89,601`** |
| `F2_jasa_5x5` | `0.8358` (`-0.0011 [-0.0094, +0.0045]`) · `0.6664` | `0.7429` (`-0.0008 [-0.0132, +0.0117]`) · `0.7780` | `0.6070` (**`-0.0322 [-0.0454, -0.0205]`**) · `0.6569` | `0.6868` (**`-0.0140 [-0.0297, -0.0015]`**) · `0.7355` / `0.7446` | `153/8,286` · `2,119/89,601` |
| `F3a_jasa_lp_sum` | `0.7999` (**`-0.0370 [-0.0624, -0.0121]`**) · `0.7271` | `0.7032` (**`-0.0405 [-0.0728, -0.0072]`**) · `0.7261` | `0.5216` (**`-0.1176 [-0.1592, -0.0792]`**) · `0.6363` | `0.6642` (**`-0.0366 [-0.0693, -0.0095]`**) · `0.7254` / `0.7295` | `447/8,286` · `6,164/89,601` |
| `F3b_jasa_lp_quasi` | `0.8020` (**`-0.0349 [-0.0655, -0.0026]`**) · `0.7722` | `0.6748` (**`-0.0689 [-0.1172, -0.0220]`**) · `0.6964` | `0.5438` (**`-0.0954 [-0.1503, -0.0452]`**) · `0.6670` | `0.6631` (`-0.0377 [-0.0918, +0.0088]`) · `0.7340` / `0.7460` | `663/8,286` · `8,108/89,601` |
| `F3c_jasa_l2_p` | `0.8178` (**`-0.0191 [-0.0340, -0.0074]`**) · `0.6673` | `0.7429` (`-0.0008 [-0.0099, +0.0080]`) · `0.7829` | `0.5994` (**`-0.0398 [-0.0749, -0.0080]`**) · `0.6493` | `0.6732` (`-0.0275 [-0.0650, +0.0016]`) · `0.7256` / `0.7344` | `394/8,286` · `3,933/89,601` |
| **`F4_jasa_82pct_lin`** | `0.8297` (**`-0.0072 [-0.0137, -0.0017]`**) · `0.8072` | `0.7313` (`-0.0124 [-0.0391, +0.0070]`) · `0.7804` | **`0.6753` (`+0.0361 [+0.0138, +0.0609]`)** · **`0.7117`** | **`0.7354` (`+0.0347 [+0.0029, +0.0759]`)** · `0.7537` / **`0.7661`** | `401/8,286` · `3,622/89,601` |
| `F4b_jasa_82pct_pow` | `0.8294` (**`-0.0075 [-0.0138, -0.0019]`**) · `0.8070` | `0.7313` (`-0.0124 [-0.0391, +0.0070]`) · `0.7804` | **`0.6744` (`+0.0352 [+0.0110, +0.0619]`)** · **`0.7121`** | **`0.7369` (`+0.0362 [+0.0034, +0.0789]`)** · `0.7548` / **`0.7667`** | `424/8,286` · `3,804/89,601` |
| `J_F2_F4_lin` | `0.8311` (`-0.0057 [-0.0155, +0.0014]`) · `0.8079` | `0.7334` (`-0.0103 [-0.0380, +0.0118]`) · `0.7741` | `0.6434` (`+0.0042 [-0.0169, +0.0256]`) · `0.6840` | `0.7208` (`+0.0200 [-0.0131, +0.0598]`) · `0.7384` / `0.7539` | `427/8,286` · `4,127/89,601` |
| **`J_jasa_lp_sum`** | `0.8021` (**`-0.0348 [-0.0633, -0.0144]`**) · `0.7975` | `0.7104` (**`-0.0333 [-0.0580, -0.0079]`**) · `0.7354` | `0.5377` (**`-0.1015 [-0.1373, -0.0678]`**) · `0.6347` | `0.6851` (`-0.0156 [-0.0450, +0.0112]`) · `0.7319` / `0.7388` | `512/8,286` · `6,091/89,601` |
| **`J_jasa_lp_quasi`** | `0.8003` (**`-0.0366 [-0.0687, -0.0097]`**) · `0.7866` | `0.6891` (**`-0.0546 [-0.0886, -0.0217]`**) · `0.7165` | `0.5732` (**`-0.0660 [-0.1143, -0.0196]`**) · `0.6765` | `0.6790` (`-0.0217 [-0.0732, +0.0196]`) · `0.7541` / `0.7595` | `684/8,286` · `7,573/89,601` |
| **`J_jasa_l2_p`** | `0.8157` (**`-0.0212 [-0.0465, -0.0090]`**) · `0.7280` | `0.7334` (`-0.0103 [-0.0407, +0.0132]`) · `0.7644` | `0.5966` (**`-0.0426 [-0.0862, -0.0021]`**) · `0.6452` | `0.6905` (`-0.0102 [-0.0626, +0.0414]`) · `0.7160` / `0.7340` | `666/8,286` · `6,196/89,601` |
| `J_jasa_lp_sum_F1` | `0.8021` (**`-0.0348 [-0.0633, -0.0144]`**) · `0.7975` | `0.7104` (**`-0.0333 [-0.0580, -0.0079]`**) · `0.7354` | `0.5376` (**`-0.1016 [-0.1375, -0.0679]`**) · `0.6347` | `0.6851` (`-0.0156 [-0.0450, +0.0112]`) · `0.7319` / `0.7388` | `512/8,286` · `6,092/89,601` |

*Per-corpus `F1_direct_win_f32` score-shift bounds:* ODAQ-all max `9.01e-8` (med `2.92e-8`, `127/210` trials changed, `0` DTW ch), ODAQ non-anchor max `8.95e-8` (`0/300` within, `0/11,175` global flips), EARS max `5.96e-8` (med `0.0`, `35/144` trials changed, `0` DTW ch), `NISQA_TEST_FOR` max `3.58e-7` (med `5.96e-8`, `142/240` trials changed, `0` DTW ch), `NISQA_TEST_P501` max `5.96e-7` (med `5.96e-8`, `158/240` trials changed, `0` DTW ch). Full per-corpus flip, tightest-gap, and `F1` interaction tables are recorded in [verifyzimtohrli#397 comment `7860849946`](https://github.com/turian/verifyzimtohrli/issues/397#issuecomment-7860849946).

---

## 7. Nonzero binary32 NSIM self-distance on identical supplied spectrograms and 128-band waveform reachability

Issue, receipt digests, and executable claims: [verifyzimtohrli#417](https://github.com/turian/verifyzimtohrli/issues/417), [receipt comment `7864232734`](https://github.com/turian/verifyzimtohrli/issues/417#issuecomment-7864232734), [verifyzimtohrli#430](https://github.com/turian/verifyzimtohrli/issues/430) (frontend cell-count disagreement follow-up and witness bytes), [`tests/nsim_sqrt.rs`](../tests/nsim_sqrt.rs), [`tests/alignment.rs`](../tests/alignment.rs), and [reference bugs](reference-bugs.md#nonzero-binary32-nsim-self-distance-on-identical-supplied-spectrograms).

### Environment (`MEASURED`)

- **Pinned Google C++ (`google/zimtohrli@bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94`, `google/highway@7fff3c667fb62475cdfb2b6c441452c8223c1a67`):** Compiled inside `docker.io/library/gcc:14.2.0-bookworm@sha256:82549aa8f90ada3236a8be70c74543132a76662ef33f0c3271ed802b81584a82` (GCC `14.2.0`, glibc `2.36`, `-std=c++17 -O3 -march=x86-64 -ffp-contract=off -DHWY_COMPILE_ONLY_STATIC`, `HWY_STATIC_TARGET == SSE2`, uncontracted FMA canary `0x00000000`).
- **Pinned `torchzimtohrli==0.9.3`:** `torch 2.16.0+cu132`, CUDA `13.2`, `NVIDIA L4`, CPU (`ATEN_CPU_CAPABILITY=<unset>`), `cuda_fused_available = true`.
- **Receipted ephemeral Modal runs:** [`ap-gkO1w4Re2OPBQq3qt1vrxV`](https://modal.com/apps/turian/main/ap-gkO1w4Re2OPBQq3qt1vrxV) (receipt [`probe_417_results.json`](../fixtures/alignment/nsim/probe_417_results.json) SHA-256 `d5873211…`: bidirectional supplied-feature probe + parametric & hill-climbing CUDA search + pinned C++ re-score of `t2_L25`) and [`ap-Jdz7Yvj3I55sEskKzQFLUu`](https://modal.com/apps/turian/main/ap-Jdz7Yvj3I55sEskKzQFLUu) (receipt [`probe_417_coord_results.json`](../fixtures/alignment/nsim/probe_417_coord_results.json) SHA-256 `2b3c2687…`: per-band binade-targeted coordinate CUDA search + pinned C++ re-score of `coord_fused_N1128` and `coord_torch_N1128`). An additional differentiable Adam run (`ap-jzExgYb9JMZKhpL9iOKxoK`) timed out at `300 s` before saving a receipt JSON and is excluded as `UNMEASURED`.

### Supplied-feature counterexample (`MEASURED`, unanimous `0 ULP` across all implementations)

For identical supplied spectrograms with `x = 11589/512 = 22.634765625` (`0x41b51400`, inside the `[6.29, 58.72]` `LoudnessDb` range of valid `[-1, 1]` waveforms), evaluating `sqrt(var_a) * sqrt(var_b) + C_3` in IEEE-754 `binary32` rounds `sqrt(0x4280154a) = 0x41000aa5` upward so its binary32 square `0x4280154b` exceeds `var` by `+1 ULP`. Because `ulp(1.0 - eps) = 2^-24` is half of `ulp(1.0) = 2^-23`, `structure_base = 0x3f7ffffe = 1 - 2^-23` raised to `P_1 = 0.25808223975919764` sits `0.01616 ULP` below the `1 - 2^-25` midpoint and rounds down to `0x3f7fffff = 1 - 2^-24`, yielding **`distance = 0x33800000 = 2^-24 = 5.960464477539063e-8 > 0`**. On pinned Google C++, `zimtohrli::NSIM`, `Zimtohrli::Distance`, and `Zimtohrli::DistanceWithoutDtw` are direct API calls, while per-cell operand chains and counts below are recomputed by `inspect_self_nsim` (calling pinned `zimtohrli::WindowMean` + Highway SSE2 ops, verified to match the direct API output in every case):

| Implementation | `2 × 1` `[[x], [x]]` (`NSIM` / `distance`) | `2 × 128` `[[x]*128, [x]*128]` (`distance` · cells `< 1` / `== 1` / `> 1`) | `pow(0x3f7ffffe, P_1)` |
| --- | --- | --- | --- |
| **Pinned Google C++ `bca3c9cd` SSE2** | Direct API `0x3f7fffff` / **`0x33800000`** (recomputed `2/2` cells: `var = 0x4280154a -> sb = 0x3f7ffffe -> st = 0x3f7fffff`) | Direct `Zimtohrli::Distance` = **`0x33800000`**, `DistanceWithoutDtw` = **`0x33800000`** · recomputed `222` / `34` / `0` (cell `(1,127)` `var = 0x42801580 -> 0x3f7fffff`) | `0x3f7fffff` (`hn::Pow`, glibc `2.36` `powf`, `f64` `pow`) |
| **`torchzimtohrli==0.9.3` CPU** | `0x3f7fffff` / **`0x33800000`** (`2/2` cells, `0 ULP` on logged fields vs C++) | `scale_pair -> align -> nsim` = **`0x33800000`** · `222` / `34` / `0` (`0 ULP` vs C++) | `0x3f7fffff` |
| **`torchzimtohrli==0.9.3` NVIDIA L4 CUDA** | `0x3f7fffff` / **`0x33800000`** (`2/2` cells, `0 ULP` on logged fields vs C++) | `scale_pair -> align -> nsim` = **`0x33800000`** · `222` / `34` / `0` (`0 ULP` vs C++) | `0x3f7fffff` |
| **`verifyzimtohrli::alignment::nsim`** | `0x3f7fffff` / **`0x33800000`** (`2/2` cells, `0 ULP` vs C++) | Direct active-window sum = **`0x33800000`** · `242` / `14` / `0` (`0` `> 1.0`) | `0x3f7fffff` (`f32::powf`, `f64` `pow`) |

We [reconstructed both prefix sums](../tests/nsim_sqrt.rs) in Rust and obtained the same `222 / 34 / 0` counts as the C++ and Torch probes. On arm64 macOS 27.3, Rust 1.100.1 with runtime `f32::powf` operands returned `0x3f7fffff` at `0x3f7ffffe` for both the pinned NSIM exponent and the separate quarter-power check. The binary64 estimates of the margins below the midpoint were respectively `0.0161645` and `2.24 × 10^-8` ULP. The original Highway and glibc receipts used the NSIM exponent.

Across all `10` binary32 inputs `0x3f7ffff0..0x3f800003` around `1.0`, Highway SSE2 `hn::Pow`, glibc `2.36` `std::powf`, binary64 `pow`, Rust `f32::powf`, and PyTorch CPU/CUDA `pow` agree bit-for-bit (`0x3f7ffffe -> 0x3f7fffff`, `0x3f800001 -> 0x3f800000`).

### 128-band valid 48 kHz waveform reachability search (strictly separate from supplied features; bounded CUDA search & 3-waveform C++ re-score `MEASURED`, global existence `UNMEASURED`)

NSIM narrows the binary64 average of `intensity * structure` to binary32. The [Lean threshold](../VerifyZimtohrli.lean) assumes that every product is either `1` or `1 - 2^-24`. Under that assumption the exact mean falls below the midpoint `1 - 2^-25` if and only if strictly more than half the cells are low. At the midpoint ties-to-even selects `1`. We check all 257 possible counts for 256 cells in Rust, where the binary64 mean is exact. For other products we need the net deficit rather than just the low-cell count.

The first sweep logged `0.1484375` for `wnoise_26_N565`. Its two frames of 128 bands give a derived net deficit of `0.1484375 × 256 = 38` units of `2^-24`. We cannot recover separate low and high counts from that ratio. The original receipts omit the NumPy version and an explicit GPU architecture code. We retain the raw records and make no retrospective inference about those fields.

We ran a receipted bounded search of **`470,783`** valid `[-1, 1]` 48 kHz waveforms scored by **`torchzimtohrli==0.9.3` on NVIDIA L4 CUDA** (separate from the `48,000` Google C++ self-comparisons in [issue #212](https://github.com/turian/verifyzimtohrli/issues/212)), and then re-scored **only** the `3` top near-miss waveforms (`t2_L25`, `coord_fused_N1128`, `coord_torch_N1128`) on pinned Google C++ `bca3c9cd` SSE2:

| Search stage (scorer & Modal app) | Valid `[-1, 1]` waveforms evaluated | Exact lengths tested | End-to-end `d(w, w) > 0` hits | Peak cell-level `structure < 1.0` (`torchzimtohrli` CUDA · pinned C++ SSE2 re-score on `3` waveforms only) |
| --- | ---: | --- | ---: | --- |
| Broad parametric sweep (`torchzimtohrli` CUDA `_cuda_fused.frontend`, `ap-gkO1w4Re2OPBQq3qt1vrxV`: silence, DC, impulses, Nyquist, sines, chirps, white noise, 128-tone ERB combs) | `1,496` | `{1, 2, 16, 64, 256, 564, 565, 846, 1128, 1692, 2256, 4512, 9024}` | **`0`** | `deficit_ratio = 0.1484375` (`= 38/256`, separate `n_lt`/`n_gt` not logged) on `wnoise_26_N565` · not sent to C++ |
| Multi-length GPU hill-climbing (`torchzimtohrli` CUDA `_cuda_fused.frontend`, `ap-gkO1w4Re2OPBQq3qt1vrxV`) | `337,817` | `{564, 1128, 1692, 4512}` (`T ∈ {1, 2, 3, 8}`) | **`0`** | **`55 / 256` (`21.48%`, `0` `> 1.0`)** on `t2_L25` (`157 / 1,024` = `15.33%` at full `8 × 5` `T = 8`) · pinned C++ re-score on `t2_L25`: recomputed **`47 / 256` (`18.36%`, `0` `> 1.0`)**, direct API `0x00000000` |
| Per-band binade-targeted coordinate sweep (`torchzimtohrli` CUDA: `15` `_cuda_fused.frontend` passes + `3` CUDA `torch` polish passes, `ap-Jdz7Yvj3I55sEskKzQFLUu`) | `131,470` | `{1128}` (`T = 2`, `256` cells; starting `init_in_any_good_count = 99/256`) | **`0`** | `47 / 256` (`18.36%`, `0` `> 1.0`) on both `_cuda_fused.frontend` and CUDA `torch` (`coord_fused_N1128`, `coord_torch_N1128`) · pinned C++ re-score on both: recomputed **`33 / 256` (`12.89%`, `0` `> 1.0`)**, direct API `0x00000000` |
| **Total receipted bounded search** | **`470,783`** (`torchzimtohrli` CUDA; `3` waveforms re-scored on C++) | The `13` lengths listed above | **`0`** | Peak **`21.48%`** fused CUDA / **`18.36%`** recomputed pinned C++ SSE2 (`0` cells `> 1.0`; `< 50%` rounding threshold) |

Three distinct findings follow:

1. **Cell-level reachability (`MEASURED`):** Real 48 kHz `[-1, 1]` waveforms **do** reach the underlying cell-level `fl(sqrt(v) * sqrt(v)) > v` rounding defect on both implementations. They reach up to `47/256` (`18.36%`) cells recomputed on pinned Google C++ `bca3c9cd` SSE2 and `55/256` (`21.48%`) on `torchzimtohrli==0.9.3` CUDA `_cuda_fused.frontend`. No compensating cells exceed `1.0`, so the `binary64` pre-narrowing similarity is strictly `< 1.0`.
2. **Observed CUDA-vs-C++ interior cell-count disagreement on identical waveforms (`MEASURED`, classification `INFERRED`):** On the `3` near-miss waveforms re-scored by pinned Google C++ `bca3c9cd` SSE2, every backend that scored each waveform returned `distance = 0x00000000`. On `t2_L25` these were CUDA `_cuda_fused.frontend` and pinned C++ SSE2 (`Zimtohrli::Distance`, `DistanceWithoutDtw`). We did not score `t2_L25` on `torchzimtohrli` CPU or CUDA `torch`. On `coord_fused_N1128` and `coord_torch_N1128` they were pinned C++ SSE2 plus all five `torchzimtohrli` public checks (`zimtohrli` CPU, `distance` CPU, CUDA `torch`, CUDA `cuda_fused`, and `PCM16`-quantized CPU). However, interior `structure < 1.0` counts differed between CUDA and pinned C++ SSE2 (`t2_L25`: `55/256` fused CUDA vs `47/256` recomputed C++ SSE2; `coord_fused_N1128`: `47/256` fused CUDA and CUDA `torch` vs `33/256` recomputed C++ SSE2; `coord_torch_N1128`: `47/256` CUDA `torch` vs `33/256` recomputed C++ SSE2; witness `f32le` SHA-256 digests in [#417 receipt comment](https://github.com/turian/verifyzimtohrli/issues/417#issuecomment-7864232734) and exact `samples_hex` bytes in [verifyzimtohrli#430](https://github.com/turian/verifyzimtohrli/issues/430)). In the original search we classified this interior cell-count disagreement as consistent (`INFERRED`) with the documented frontend SIMD, FMA, and glibc trig rounding floor ([`docs/budgets.md`](budgets.md#frontend-simd-fma-and-glibc-trig-rounding-floor), [torchzimtohrli#317](https://github.com/turian/torchzimtohrli/issues/317), [`tests/frontend_rounding_drift.rs`](../tests/frontend_rounding_drift.rs)). We track the first differing frontend operand in [verifyzimtohrli#430](https://github.com/turian/verifyzimtohrli/issues/430).
3. **Why no full-waveform `d(w, w) > 0` appeared (`MEASURED` binade statistics, `INFERRED` filterbank mechanism; global existence `UNMEASURED`):** Across every `97`th `binary32` value in binades `[16, 512)`, `fl(sqrt(v) * sqrt(v)) > v` holds on `29.11%` of the values in each even binade `[2^(2k), 2^(2k+1))` and `20.48%` of the values in each odd binade `[2^(2k+1), 2^(2k+2))`, while the fraction actually yielding `structure < 1.0` (`structure_base <= 0x3f7ffffe`) is only `5.35%–8.88%` per full binade (`7.40%` on `[16, 32)`, `5.35%` on `[32, 64)`, `8.56%` on `[64, 128)`, `5.67%` on `[128, 256)`, `8.88%` on `[256, 512)`; at most `~10%` per full binade across `[16, 512)`). We infer (`INFERRED`) that overlapping ERB gammatone filters and per-band `LoudnessDb` gains (`0.4645..1.7663`; measured silence floor `[6.289, 23.889]`, single-band peak `[12.615, 56.914]`) couple adjacent bands and spread cell variances across binades, making simultaneous alignment of `> 50%` of cells onto the `< 10%` `structure < 1.0` subset difficult. Existence of a valid 48 kHz waveform with `d(w, w) > 0` outside this bounded `470,783`-waveform CUDA search remains `UNMEASURED`.

## 8. Waveform boundaries and FIR reduction

**MEASURED.** We compared 28 synthetic pairs at 48 kHz on [Google C++](reference-bugs.md#pinned-reference-identity)
(`bca3c9cd`, GCC 14.2.0, static Highway SSE2 with contraction disabled)
and torchzimtohrli 0.9.3 (Torch 2.16.0+cu132 on CPU and NVIDIA L4).
For each pair, we passed identical binary32 inputs to all three implementations.
All 28 routes agreed. Distances differed by at most $2^{-24}$ in absolute terms.
These are observations on these inputs. Listener judgments remain `UNMEASURED`.

### Why a shared zero can move the score

At a full block of 564 samples, the analyzer emits the current frame and
keeps the overlap for the next frame. A partial final block folds its
remaining overlap into the last frame. One more sample can therefore
change which frame gets the energy, even when both recordings end in silence.

We put a 0.25 impulse at sample zero in both signals. Only the reference
has a second impulse, amplitude 0.875 at sample $B-h$ (zero-based). Each
row keeps both impulses fixed and varies only trailing silence. We report
the native distances and the sum over 128 bands of the unscaled energy
carried into the next block at $B$. We observed the same carry for $B+1$
at the first $B$ samples on each implementation. The native and both
Torch sums agreed to within one part per million.

| Boundary B | Offset h | Distance at B−1 / B / B+1 | Change B → B+1 | Carry at B, reference / estimate |
| ---: | ---: | ---: | ---: | ---: |
| 564 | 48 | 0.00921685 / 0.00096160 / 0.01702070 | 0.01605910 | 7.58501e+12 / 8.31557e+7 |
| 564 | 282 | 0.00662267 / 0.00746715 / 0.00715089 | -0.00031626 | 4.18150e+12 / 8.31557e+7 |
| 1128 | 48 | 0.02052134 / 0.00241423 / 0.01496172 | 0.01254749 | 7.58493e+12 / 1.48828e+6 |
| 1128 | 282 | 0.02185172 / 0.01752204 / 0.01672465 | -0.00079739 | 4.18144e+12 / 1.48828e+6 |
| 2256 | 48 | 0.01459956 / 0.00043511 / 0.01311308 | 0.01267797 | 7.58493e+12 / 8.25140e+3 |
| 2256 | 282 | 0.01553732 / 0.01235723 / 0.01460040 | 0.00224316 | 4.18144e+12 / 8.25140e+3 |

For $B=564k$, the frame counts were $k,k,k+1$. All paths were diagonal
except at exactly 2,256 samples with $h=48$. The path
`(0,0) (1,1) (1,2) (2,2) (2,3)` skipped the final reference frame.
Placing the transient nearer the center reduced or reversed the jump.
The [receipt](../verification/waveform-boundaries.json) includes both
signals' carry sums before the final fold at $B-1$, and the exact distances,
frame counts and routes for each length.

### When unvisited samples matter

We used the [two shifted fixtures](https://github.com/turian/torchzimtohrli/blob/48a4e14c4a4e316028f788af061aa69871c6b938/tests/test_gradient_direction.py)
of length 4,096. The baseline paths ended at frame pair `(7,5)`. Estimate
frame 5 ends at step 3,383. From the source we derive its last contributing
drive index as 3,382 and the final FIR input index as 3,413. In a
[single-sample control](../verification/frontend-operands.json), zeroing
3,413 first changed the eager CPU and CUDA drive at 3,382. Zeroing 3,414
first changed it at 3,383. Both changes preserved the first six unscaled
frames and distance on SSE2 and both Torch runs. Thus the individual read
is visible in the drive even though we see no score change. Subsequent
samples can still affect global scaling and route selection. All three
implementations gave these results.

* For shifted noise, replacing samples from 3,414 onward with zeros preserved
  the route and distance (0.00134182). Zeroing the preceding 564 samples
  instead gave 0.00134873.
* A 5,745.49 Hz burst starting at 3,978 preserved the first seven unscaled
  estimate frames bit for bit and moved the estimate peak from frame 2 to
  frame 7. Replaying NSIM on the **original route** gave 0.00163597, isolating
  the scaling effect. The new route ended at `(7,6)` and gave 0.00438839.
* For shifted tones, replacing only samples from 3,414 onward preserved
  the first six unscaled estimate frames, the maximum and its index. The
  walk changed only its final step to `(7,6)`, changing the distance from
  0.00306880 to 0.00297928 without changing the scale.

### Which polarity changes disappear

We generated 1,128 samples $x_i=((37i\bmod 257)-128)/256$. For
`[x,x]` against `[x,−x]`, both native single-channel distances and the
two Torch stereo means were zero. The estimate downmixed to exact silence.
Comparing $x$ to silence gave 0.01223719, including the actual Torch mono
downmix. Halving the inverted channel yielded a positive channel distance
on every build. In [Lean](../VerifyZimtohrli.lean), `polarity_energy`
proves that if a sign flip negates both analyzer components, the sum of their
squares is unchanged. A linear real analyzer satisfies this hypothesis.
The statement assumes the displayed scalar sign laws and makes no assertion
about rounding or the full nonlinear pipeline.

### Where the filters first differ

We replayed [five input generators](https://github.com/turian/torchzimtohrli/blob/48a4e14c4a4e316028f788af061aa69871c6b938/tools/probe_resonator.py)
through `ChunkedAnalyzer::Process` inside `Analyze` and through the eager Torch
resonator on CPU and CUDA. Static SSE2 accumulates four lanes and combines
them as $(a+d)+(b+c)$. Torch folds eight lanes by halves. On 2,464 samples
these different associations first changed the **linear FIR** as follows.
The counts compare binary32 words for each FIR before feedback or addition.

| Input | Samples | First differing sample | Native / Torch linear words | Resonator / linear mismatches |
| --- | ---: | ---: | --- | ---: |
| Cross-group impulses | 64 | 9 | `3f9c16f8` / `3f9c16f9` | 7 / 8 |
| Broadband | 96 | 0 | `bf709307` / `bf709308` | 63 / 49 |
| Alternating signs | 96 | 0 | `3f926786` / `3f926788` | 37 / 70 |
| Near cancellation | 96 | 0 | `b8d14000` / `b8d10000` | 64 / 59 |
| Across sample 2,048 | 2,112 | 0 | `c00c21ff` / `c00c21fe` | 1,371 / 1,242 |

The [Rust tests](../verification/waveform_boundaries.rs) independently
reconstruct both reduction trees and the two feedback states. We compare
the complete row-major streams of 12,320 little-endian words per schedule
by SHA-256. Each row contains resonator FIR, linear FIR, updated first and
second states, and drive. The three Torch schedules were whole input,
2,048-sample blocks and the irregular split in the linked generator.
We planted a wrong reduction and a chunk reset. The latter first drops a
lookahead operand at sample 2,017.

### Replaying the evidence

We captured [CPU and L4 outputs](https://modal.com/apps/turian/main/ap-zVyTmzIO8BKHWvo9u9vLpT)
with the installed public distance function, then used a separate
`_diagnose` replay for paths and peaks, checking that scores agreed.
For the overlap we replayed `_filterbank._process` on the diagnostic drive.
We [replayed the exact inputs on Google](https://modal.com/apps/turian/main/ap-o5SacyX8Be3Olyc2gmEZ5h),
recording FIR operands, pending overlap before the swap and the walk inside
`Distance`. We checked the reported path against a fresh DTW call on the
rescaled features, and compared the scores, routes and unscaled estimate
frames with an uninstrumented build.

In the [fused CUDA run](https://modal.com/apps/turian/main/ap-UcC0zQZRDul0bGmp7ZVWpG)
we paired each signal with its reversal. We copied the output buffer of
the actual FIR launch in `_cuda_fused.frontend` before the next kernel,
then collected its returned drive. Both lanes matched the eight-lane
model at **0 ULP** on every sample. The four-lane model failed on all ten
lanes. Each [fused digest](../verification/frontend-operands.json) covers
interleaved resonator FIR, linear FIR and drive words, with separate digests
for the forward and reversed inputs. We did not observe fused feedback
states or test streaming schedules on the fused frontend. We also
[compared three self-comparisons through NSIM](budgets.md#first-differing-operands-on-three-self-comparisons).

The [input file](../fixtures/filter/waveform-boundaries.f32le) concatenates
the five FIR inputs in table order, followed by the shifted-noise reference
and estimate (4,096 each), burst replacement (118), shifted-tone reference
and estimate (4,096 each), and aligned replacement (682). Each sample is
little-endian binary32. We regenerate the polarity and padding inputs in Rust.
The mono silence control uses $0 \times x_i$. We observed 565 negative zeros
in that product and none in the actual stereo mean on both CPU and CUDA.
The two vectors agree numerically but differ in their bytes. Pair digests
hash the reference then the estimate. Scores, overlap, fixed-route scores,
peak indices and values, and unscaled prefix digests follow the order
native, CPU, CUDA. We store one common path after comparing all three.
The stereo rows record Torch mean distance, peak absolute downmix sample
and mono distance. PR checks validate frozen measurements and rerun the
filter arithmetic. They do not launch GPU work or qualify another wheel.

[Research guide](omnibus.md) · [Reference bugs](reference-bugs.md) · [Source audit](source-audit.md) · [Back to the project](../README.md)
