# Scientific findings and benchmark characterization

We synthesize four headline scientific and benchmark studies conducted across pinned Google C++ `google/zimtohrli` (`bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94`), [torchzimtohrli](https://github.com/turian/torchzimtohrli) (`0.9.2`), sibling [torch2fmodel](https://github.com/turian/torch2fmodel) (`0.9.3`), and McGill `PQevalAudio-v1r0`. Every claim is explicitly labelled `MEASURED` (from executed runs), `OBSERVED` (from byte-verified source or metadata inspection), or `UNMEASURED` (untested or blocked).

All third-party audio corpora were staged strictly inside ephemeral cloud containers; no third-party audio or raw listening ratings are committed to this repository. Links to Modal app runs below require workspace login. Our SHA-256-frozen [publication specification](publication/specification.md) remains pinned to `arXiv:2509.26133v1` and is unchanged by this summary.

| Study | Headline finding | Primary evidence & claims |
| --- | --- | --- |
| [1. *JASA Express Letters* (Oct 2026) blind audit](#1-jasa-express-letters-oct-2026-blind-audit) | Identifies 4 specification deltas vs `arXiv:2509.26133v1` and pinned C++ `bca3c9cd` (nonlinear resonator Eqs. 3–4, `L_p` vs `‖·‖_2^(2p)` DTW cost, `5 × 5` vs `8 × 5` NSIM patch, 82% level contraction vs peak reversal); 5 claims + binary32 boundary contract encoded in Lean 4 + Rust, 3 nonlinear-resonator claims `UNMEASURED` pending VoR PDF | [verifyzimtohrli#367](https://github.com/turian/verifyzimtohrli/issues/367#issuecomment-7834709769), [verifyzimtohrli#373](https://github.com/turian/verifyzimtohrli/pull/373), [`tests/jasa_claims.rs`](../tests/jasa_claims.rs), [`VerifyZimtohrli.lean`](../VerifyZimtohrli.lean) |
| [2. DTW correlation-drop paradox & Sakoe-Chiba refutation](#2-dtw-correlation-drop-paradox-and-sakoe-chiba-refutation) | Endpoint truncation explains `~0%` of the backward-DTW correlation drop; suboptimal forward-greedy axial detours explain `~100%`. Optimal backward DTW is nearly diagonal (`w = 1..16` identical on `EARS-EMO-OpenACE`), improves non-anchor ODAQ (`\|ρ\| +0.0082`, 95% CI `[-0.0023, +0.0303]`), yet drops held-out `EARS-EMO-OpenACE` (`\|ρ\| -0.0227`, 95% CI `[-0.0540, +0.0060]`; LORO `r -0.0308`), consistent with the hypothesis that frozen `bca3c9cd` parameters are co-adapted to forward-greedy detours (inferred; refit test `UNMEASURED`) | [verifyzimtohrli#368](https://github.com/turian/verifyzimtohrli/issues/368#issuecomment-7835767822), [google/zimtohrli#223](https://github.com/google/zimtohrli/issues/223) |
| [3. Out-of-range amplitudes, C++ OOM cliff, and `±32768` hazard](#3-out-of-range-amplitudes-c-oom-cliff-and-32768-hazard) | `±1.0` adversarial inputs are safe (`10/10` finite, `≤ 1` ULP); exact C++ OOM cliff lies at `3.80×10^12`–`8.07×10^12` (`2^41.79`–`2^42.88`). Unnormalized `int16`-as-`float32` (`±32768.0`) silently corrupts finite `Pyohrli` scores by up to `0.013947` (`est_only`) / `0.011485` (`both_scaled`) absolute vs normalized `[-1, 1]` (and diverges up to `435.4%` relative vs its hard-clipped `[-1, 1]` copy), while silent clipping distorts `1.01×` overshoot by up to `94.5%` relative (`\|raw − clip\| / clip`) | [verifyzimtohrli#366](https://github.com/turian/verifyzimtohrli/issues/366#issuecomment-7835854823), [verifyzimtohrli#373](https://github.com/turian/verifyzimtohrli/pull/373) |
| [4. Psychoacoustic blind spots, cross-corpus listening validation, and speed/memory frontier](#4-psychoacoustic-blind-spots-cross-corpus-listening-validation-and-speedmemory-frontier) | `69/69` probes match C++ `Pyohrli` (`65/69` exact `0.0`, max `1` ULP) and L4 CUDA (`69/69` exact `0.0`); uncovers polarity blindness, non-monotonic delay, `17×` SPL dependence, and triangle violations. Ties `torch2fmodel` on held-out `EARS-EMO-OpenACE` (`\|ρ\| = 0.7437`), leads by `+0.306`/`+0.311` Spearman on held-out VoIP (`NISQA_TEST_FOR`/`P501`). Batched L4 GPU reaches `874.5x` RTF (`7.8–9.5×` faster than Highway C++), while `B = 1` L4 and PyTorch CPU lag native C++ | [verifyzimtohrli#370](https://github.com/turian/verifyzimtohrli/issues/370#issuecomment-7838735948), [verify2fmodel#295](https://github.com/turian/verify2fmodel/issues/295), [torchzimtohrli#332](https://github.com/turian/torchzimtohrli/issues/332) |

---

## 1. *JASA Express Letters* (Oct 2026) blind audit

Full raw report: [verifyzimtohrli#367 comment](https://github.com/turian/verifyzimtohrli/issues/367#issuecomment-7834709769). Formalized Rust and Lean claims: [verifyzimtohrli#373](https://github.com/turian/verifyzimtohrli/pull/373) (merged; follow-up polish tracked in [verifyzimtohrli#374](https://github.com/turian/verifyzimtohrli/issues/374)).

### Audit protocol and access boundary

- **Blind reading (`OBSERVED`):** A read-only auditor inspected Crossref metadata and indexed `pubs.aip.org` passages for the peer-reviewed journal article (*JASA Express Letters* 6(10), 105205, [`doi:10.1121/10.0046909`](https://doi.org/10.1121/10.0046909), Gold Open Access CC BY 4.0, published online `2026-10-27`, `PMID: 42937451`) without inspecting any source code, traces, tests, or source-audit notes, consulting our frozen [publication specification](publication/specification.md) (`arXiv:2509.26133v1`) only afterward to construct the delta table.
- **Version-of-Record (VoR) MathML boundary (`UNMEASURED`):** Direct HTTP fetch to `pubs.aip.org` returned `HTTP/2 403` (`cf-mitigated: challenge`, Cloudflare). Per policy no anti-bot workaround was attempted, so full MathML display equations (in particular Eqs. 3–4) remain `UNMEASURED` until a human downloads the open-access CC-BY VoR PDF.

### Specification deltas vs `arXiv:2509.26133v1` and pinned C++ `bca3c9cd` (`OBSERVED` from search-indexed passages; VoR MathML `UNMEASURED`)

| Component | *JASA Express Letters* 6(10), 105205 (Oct 2026) | Pinned C++ `google/zimtohrli@bca3c9cd` | Verification status |
| --- | --- | --- | --- |
| Prepend resonator topology (Sec. 3.1) | Sliding `32`-sample window drives parallel resonator-driving FIR and linear-bypass FIR whose outputs sum into the `128`-channel ERB gammatone filterbank | Linear 2nd-order `Resonator::Update` ([`zimtohrli.h:67-81`](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L67-L81)) without nonlinear Duffing/saturation terms ([google/zimtohrli#218](https://github.com/google/zimtohrli/issues/218)) | `UNMEASURED` — awaiting exact VoR PDF MathML (Eqs. 3–4) |
| Nonlinear 2nd-order IIR resonator (Sec. 3.1, Eqs. 3–4) | Cubic term (`kappa = -0.3`) + soft saturation (`s = 0.8`), fixed (excluded from Sec. 3.4 search), underdamped (`f_0 ≈ 500 Hz`, `Q ≈ 1.2`, stated condition `\|mu_0\| + \|mu_1\| < 1`—mathematical tension vs standard direct-form 2nd-order recurrence where `\|a_1\| ≈ 1.94 > 1`); `kappa = s = 0` recovers linear resonator. Sec. 4.2 ablation across `NISQA-TEST-FOR` (`n=240`), `NISQA-TEST-P501` (`n=240`), `EARS-EMO-OpenACE` (`n=216`), and `SQAM-POP-MUSIC` (`n=30`) reports mean `+0.0033` Spearman (`+1.33%` on `NISQA-TEST-P501`, near zero on emotional speech and music); Table 2 adds `aPEAQ` | Linear resonator only | `UNMEASURED` — awaiting exact VoR PDF MathML (Eqs. 3–4) |
| Adaptive gammatone bandwidth & ERB ordering | `128` channels with Glasberg–Moore ERB / ERB-rate ordering and `0.9996^(0.7323 * b)` bandwidth monotonicity | Matches pinned `K_FREQ`, `kWindow`, `kBandwidthMagic` | `OBSERVED` / `MEASURED` — Lean + Rust in [`tests/jasa_claims.rs`](../tests/jasa_claims.rs) & [`VerifyZimtohrli.lean`](../VerifyZimtohrli.lean) ([PR #373](https://github.com/turian/verifyzimtohrli/pull/373)) |
| Level normalization (Sec. 3.3) | `82%` partial linear gap contraction (explicitly clarified as numerically optimized), preserving strict peak order with exact `0.18 \|a - b\|` gap | `RescaleToMatchEnergy` ([`zimtohrli.cc:636-657`](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L636-L657)) applies overcorrected powers (`cora + corb = 0.5828 + 0.6310 > 1`), strictly **reversing** unequal positive peaks (`(H/L)^-0.21385`) | `OBSERVED` / `MEASURED` — [`level_norm_contraction_vs_reversal`](https://github.com/turian/verifyzimtohrli/blob/ca445260ac8ced28b73a8e9133dd28a3904472cc/VerifyZimtohrli.lean#L638) & [`tests/jasa_claims.rs`](https://github.com/turian/verifyzimtohrli/blob/ca445260ac8ced28b73a8e9133dd28a3904472cc/tests/jasa_claims.rs#L170) ([PR #373](https://github.com/turian/verifyzimtohrli/pull/373)) |
| DTW local frame cost & diagonal discount (Sec. 3.3) | `L_p` local cost with `p = 0.323` (compared to Stevens' 1955 loudness exponent `0.3`) and diagonal discount `mu_00 = 0.904` | `delta_norm` raises squared Euclidean frame difference to `p = f32(0.32264042946823823)`, giving `‖a_i - b_j‖_2^(2p)` (`2p ≈ 0.64528`), plus `kMul00 = 0.90394786214451761` | `OBSERVED` / `MEASURED` — 4-way norm separation, `p` vs `2p` distinctness, and diagonal-discount cost excess in [`VerifyZimtohrli.lean`](../VerifyZimtohrli.lean) & [`tests/jasa_claims.rs`](../tests/jasa_claims.rs) ([PR #373](https://github.com/turian/verifyzimtohrli/pull/373)) |
| Modified NSIM patch & structural clamp (Sec. 3.3) | Default **`5 × 5` patch**; structural term clamped at `C_8 = 0.633` then raised to `P_1 = 0.258` (non-differentiable kink at `s = C_8`) | Default **`8 × 5` patch** with matching clamp/power structure | `OBSERVED` / `MEASURED` — structural clamp kink in [`VerifyZimtohrli.lean`](../VerifyZimtohrli.lean) (`nsim_structural_clamp_kink`) and Rust [`tests/jasa_claims.rs`](../tests/jasa_claims.rs#L503); `5 × 5` vs `8 × 5` patch-support observability in Rust [`tests/jasa_claims.rs`](../tests/jasa_claims.rs#L503) ([PR #373](https://github.com/turian/verifyzimtohrli/pull/373)) |

---

## 2. DTW correlation-drop paradox and Sakoe-Chiba refutation

Full raw report: [verifyzimtohrli#368 comment](https://github.com/turian/verifyzimtohrli/issues/368#issuecomment-7835767822). Background defect record: [reference bugs](reference-bugs.md#dtw-forward-greedy-walk-instead-of-backward-traceback) and [google/zimtohrli#223](https://github.com/google/zimtohrli/issues/223).

### Experimental setup (`MEASURED`)

We evaluated five alignment variants (plus a zero-warp `w = 0` pure-diagonal control) on identical frozen `torchzimtohrli==0.9.2` scaled perceptual spectrograms (`Modal` NVIDIA L4 + `8` vCPU, app [`ap-7Eoh3gyLqeqwUgpvmvxn63`](https://modal.com/apps/turian/main/ap-7Eoh3gyLqeqwUgpvmvxn63), `torch 2.16.0+cu132`, `scipy 1.18.1`, `numba 0.68.1`, `190.9 s` remote wall). On both corpora, our forward-greedy baseline **(1)** reproduced `torchzimtohrli==0.9.2` `_alignment.align` with `0` path mismatches and `0.000e+00` max `|Δ RMS|` across all channels.

- **ODAQ** (`turian/ODAQ-Collection@64f2f2e7f8bc43a788d534a6c95a1372eacccf3b`; exposed to upstream tuning): `210` trials (`30` trials × `7` conditions, `194` distinct pairs / `388` unique channels, `22` distinct source references, `42` pooled MUSHRA ratings per trial), stereo `float64` RMS pooling; `60` anchor rows (`LP35.wav`, `LP70.wav`) and `150` non-anchor coded rows. ITU-T P.1401 mapping uses `22`-fold leave-one-reference-out (LORO) globally monotonically non-increasing cubic fits; `95%` CIs use source-clustered paired bootstrap (`K = 22`, `B = 10,000`, seed `42`).
- **Held-out `mcernak/EARS-EMO-OpenACE`** (`@31acd607eb4fb1d136677fab2aa6ced0af0e1194`, public MIT, ungated, never in Google's training set): `144` rated trials (`6` speakers × `6` emotions = `36` distinct references × `4` codecs: `EVS`, `LC3`, `LC3Plus`, `Opus`; `metadata.csv` SHA-256 `ea296ebe5d339a57…`; all `144` rated rows are non-anchor coded items, `48 kHz` mono `PCM_24`, exact `6.00 s` equal-length pairs, `max |x| = 0.990784`). Reference-clustered paired bootstrap (`K = 36`, `B = 10,000`; speaker-clustered `K = 6` CIs are nearly identical).

### Key findings (`MEASURED`)

1. **Endpoint truncation explains `~0%` of the correlation drop; suboptimal path selection explains `~100%`.** Forcing forward-greedy to complete along the remaining edge **(2)** eliminates all truncation (`174/388` unique ODAQ channels, up to `628` frames / `7.38 s`; `24/144` EARS channels, max `1` frame) while changing `|ρ|` by only `+0.000060` on ODAQ-all and `+0.000012` on `EARS-EMO-OpenACE` (`0.000000` within-trial on both). Replacing only the path with optimal backward traceback to the *same* truncated greedy endpoint **(3)** reproduces `98.1%` of the ODAQ-all `|ρ|` drop (`-0.015425` of `-0.015730`), `108%` of the ODAQ-all raw `|r|` drop (`-0.070996` vs `-0.065643`), and `99.4%` of the held-out `EARS-EMO-OpenACE` `|ρ|` drop (`-0.022551` of `-0.022695`).
2. **Optimal backward DTW does not over-warp—Sakoe-Chiba banding cannot rescue the frozen-parameter drop.** Across `w ∈ {1, 2, 4, 8, 16}` frames (`±11.75 ms` to `±188 ms`), optimal backward DTW stays nearly diagonal: on `EARS-EMO-OpenACE`, `w = 1..16` are `100%` identical to unconstrained optimal backward DTW **(4)** (`73,605` total cells vs `73,584` pure diagonal—only `21` excess cells over the diagonal path, i.e., `42` axial moves on equal-length pairs, across `144` six-second utterances). On ODAQ, `w = 16` is identical to **(4)** (`403,080` total cells vs `402,024` diagonal), and even `w = 1` (`±11.75 ms`) gives `|ρ| = 0.821463` vs `0.821149`. Instead, forward-greedy **(1)** takes `~25%` more **total** steps on ODAQ (`503,219` vs `403,080`, `+55.1%` higher DTW cost) and `21.4%` more **total** steps on `EARS-EMO-OpenACE` (`89,352` vs `73,605`, `+27.4%` higher DTW cost)—an excess over the diagonal path of `101,195` vs `1,056` cells (`~96×`) on ODAQ and `15,768` vs `21` cells (`~750×`) on `EARS-EMO-OpenACE`—repeating frames on axial detours as an accidental distortion amplifier, consistent with the hypothesis that frozen `bca3c9cd` parameters are co-adapted to forward-greedy detours (inferred; refit test `UNMEASURED`).
3. **Anchor reversal on ODAQ vs consistent drop on held-out `EARS-EMO-OpenACE`.** Excluding `LP35.wav` and `LP70.wav` anchors on ODAQ (`150` coded items), optimal backward DTW **(4)** *improves* over forward-greedy on rank and linear metrics (global `|ρ| +0.008239` with 95% CI `[-0.0023, +0.0303]`, within-trial `|ρ| +0.026667`, global `|τ_b| +0.014676` with strictly positive 95% CI `[+0.0007, +0.0357]`, raw `|r| +0.065725`), except the non-anchor LORO P.1401 cubic fit (which drops `0.6173 → 0.4511` due to cubic-tail extrapolation, while in-sample `r_in` rises `0.7476 → 0.7528`). However, on held-out `EARS-EMO-OpenACE` (zero anchors), optimal backward DTW **(4)** and all bands `w ≥ 1` drop consistently (`|ρ| -0.022695` with 95% CI `[-0.0540, +0.0060]`, raw `|r| -0.028144` `[-0.0507, -0.0050]`, LORO P.1401 `r -0.030761` `[-0.0591, -0.0015]`, LORO RMSE `+0.881` `[+0.078, +1.758]`). Note that the `|ρ|` CIs cross zero on both ODAQ non-anchor and `EARS-EMO-OpenACE`, while the `EARS-EMO-OpenACE` linear and LORO CIs exclude zero; taken together, these results are consistent with the hypothesis that frozen `bca3c9cd` parameters are co-adapted to forward-greedy detours (inferred; refit test `UNMEASURED`), supporting keeping forward-greedy as the canonical default profile unless parameters are jointly refitted (`UNMEASURED`).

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

---

## 3. Out-of-range amplitudes, C++ OOM cliff, and `±32768` hazard

Full raw report: [verifyzimtohrli#366 comment](https://github.com/turian/verifyzimtohrli/issues/366#issuecomment-7835854823). Binary32 `[-1, 1]` boundary contract formalized in Lean 4 (`VerifyZimtohrli.unit_interval_f32_boundary_contract`) and Rust ([`tests/jasa_claims.rs`](https://github.com/turian/verifyzimtohrli/blob/ca445260ac8ced28b73a8e9133dd28a3904472cc/tests/jasa_claims.rs#L633)) in [verifyzimtohrli#373](https://github.com/turian/verifyzimtohrli/pull/373).

### Environment (`MEASURED`)

Ephemeral Ubuntu 24.04 Modal containers (`8` vCPU / `16 GiB`, `g++-14` `14.2.0-4ubuntu2~24.04.2`, `-O3 -march=x86-64 -ffp-contract=off -DHWY_COMPILE_ONLY_STATIC`, GNU Octave `8.4.0`, `ffmpeg 6.1.1-3ubuntu5`, `torch 2.16.0+cu132`, `torchzimtohrli==0.9.2`, `torch2fmodel==0.9.3`; Modal apps [`ap-8wrA8zrxjrybmoeWgehPFE`](https://modal.com/apps/turian/main/ap-8wrA8zrxjrybmoeWgehPFE), [`ap-NwoKS3gch7YBC0k2bbS8fI`](https://modal.com/apps/turian/main/ap-NwoKS3gch7YBC0k2bbS8fI), and [`ap-VqX4l5rKjP4yg9zKNRxny4`](https://modal.com/apps/turian/main/ap-VqX4l5rKjP4yg9zKNRxny4)).

### Full-scale `±1.0` safety and C++ OOM cliff `|x|_crit` (`MEASURED`)

- **In-domain `±1.0` adversarial safety:** Across all `10` adversarial `48 kHz` stereo pairs at `8 s` (`384,000` samples/ch) and `17 s` (`816,000` samples/ch)—square `1 kHz`, Nyquist `+1/-1`, DC `±1.0`, uniform `U(-1, 1)` noise hitting exact `±1.0`, and resonant `1 kHz` sine—pinned `google/zimtohrli@bca3c9cd` returned finite distances (`10/10` under `RLIMIT_AS = 4 GiB` + `30 s` timeout) and matched `torchzimtohrli==0.9.2` to `0.0` on `9/10` pairs and `5.9605e-8` (`1` ULP) on `17 s` sine.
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
- **Go CLI `ffmpeg` (`7:6.1.1-3ubuntu5`) `WAV → FLAC → pcm_s16le / 32768`:** `ffmpeg` saturates without wraparound (`+1.0, +1.5 → +32767`; `-1.0, -1.5 → -32768`), introducing score deltas vs float `[-1, 1]` up to `7.736e-4` on `odaq_clapping` (`0.035466` vs `0.036240`, amplified by greedy DTW branch perturbation) and `8.231e-5` on `odaq_castanets`.
- **McGill Octave `PQevalAudio-v1r0` (`GNU Octave 8.4.0`):** `audioread()` returns IEEE float32 WAV samples with `|x| > 1` (`1.05`, `1.5`, `32768.0`) verbatim without clipping. Our strict `verify2fmodel` `wavread.m` shim (`assert(bits == 16)`) fails closed (`rc = 1`); under a permissive shim, `PQevalAudio` silently returns corrupted scores (`ODG = -3.845` at `32768.0` both-scaled vs `-0.513` at `1.0`, and clipped `2f = 0.000` / `raw = -19.47` at `32768.0` test-only).

---

## 4. Psychoacoustic blind spots, cross-corpus listening validation, and speed/memory frontier

Full raw report: [verifyzimtohrli#370 comment](https://github.com/turian/verifyzimtohrli/issues/370#issuecomment-7838735948); paired report on [verify2fmodel#295](https://github.com/turian/verify2fmodel/issues/295); operational caps informing [torchzimtohrli#332](https://github.com/turian/torchzimtohrli/issues/332).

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

- **`SEBASS-DB` (`audiolabs-erlangen.de`, source separation, global `|ρ|` `MEASURED`; Kendall/P.1401/CIs `UNMEASURED` due to worker timeout before JSON return):** Reproduced identically across two Modal runs (`ap-ZY2ArvZhi0BGgsf3jVqo1r`, `ap-sDYABFvfEvHILdZ2NJOfw9`): `SEBASS_SASSEC` (`N = 168`, exposed calibration for `torch2fmodel`, overlap-marked for `torchzimtohrli`: `tz 0.8797 / 2f 0.8999`), `SEBASS_SiSEC08` (`N = 140`, overlap-marked `tz` / held-out `2f`: `tz 0.8414 / 2f 0.8737`), `SEBASS_SiSEC18` (`N = 120`: `tz 0.6858 / 2f 0.7957`), `SEBASS_SAOC` (`N = 276`: `tz 0.8044 / 2f 0.7838`), and `SEBASS_PEASS-DB` (`N = 70`: `tz 0.5202 / 2f 0.4393`).
- **Explicit `UNMEASURED` scope:**
  - **`WASPAA 2025 Metrics Bake-Off`** (Zenodo `15843080` / `24332144`): `UNMEASURED` — Zenodo returned `HTTP 403 Forbidden` to Modal cloud egress IPs; per policy no anti-bot workaround was attempted.
  - **Full 4-cohort `ODAQ-Collection` sweep** (`2024-icassp` `210`, `2025-aes` `182`, `2025-lanzendorfer` `176`, `proposed-addition` `148`): `UNMEASURED` in this sweep (`692` pairs scored before timeout, uncovering `24` real stereo items exceeding `torchzimtohrli==0.9.2`'s `816,000`-sample / `17.0 s` 2-channel guard; retries halted to respect the spend cap; `210`-trial baseline is reported in Section 2).
  - **Remaining probes:** Temporal forward/backward masking offsets, resampler variance (`soxr` vs `torchaudio` vs `scipy`), and targeted 1-ULP DTW tie-break discontinuity audits remain `UNMEASURED`.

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
  - Forward+backward autograd on L4 CUDA (`48 kHz` mono) is hard-capped at `B*C*T <= 16384` (`0.341 s` at `48 kHz`) and takes `12,560 ms` (`0.027x` RTF, `49.7 MiB` VRAM) in `torchzimtohrli==0.9.2` due to un-fused PyTorch fallback (`B = 1 × 5 s` and `B = 8 × 5 s` raise `ValueError`). For comparison, `torch2fmodel==0.9.3` runs `B = 1, T = 16,384` in `51.8 ms` (`6.59x` RTF, `11.7 MiB`), `B = 1 × 5 s` in `631.2 ms` (`7.92x` RTF, `120.6 MiB`), and `B = 8 × 5 s` in `633.8 ms` (`63.1x` RTF, `979.1 MiB` VRAM).

[Research guide](omnibus.md) · [Reference bugs](reference-bugs.md) · [Source audit](source-audit.md) · [Back to the project](../README.md)
