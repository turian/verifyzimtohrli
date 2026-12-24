# Freeze forward score budgets before the ODAQ replay

## Which limits apply?

For the [1.x compatibility contract](https://github.com/turian/torchzimtohrli/blob/main/COMPATIBILITY.md)
we compare the installed wheel with pinned Google `bca3c9cd` on each
registered execution profile. The [0.9.4 registration](https://github.com/turian/verifyzimtohrli/issues/17#issuecomment-7877575915)
sets the ODAQ baseline. We require a fresh registration and replay for
each candidate. The [0.9.4 result](https://github.com/turian/verifyzimtohrli/issues/9#issuecomment-7878203306)
covers one AVX512 CPU thread and an A100 with the specified deterministic
settings. We have no universal error bound for arbitrary waveforms or hardware.

| Quantity | Required result on each registered device |
| --- | --- |
| 420 channel distances | Absolute error at most `2^-24`, zero relative tolerance |
| 210 stereo RMS distances | Absolute error at most `2^-24`, zero relative tolerance |
| Repeatability | Two fresh processes agree exactly on each device and two reference runs agree exactly |
| Reference separation | Minimum positive RMS gap greater than `1.48e-7` |
| All 21,945 trial pairs | Zero reversals, new ties, split ties or changed midranks |

The two error allowances together consume at most `2^-23` of a positive
gap. With the registered separation, more than `2.87e-8` remains.
This argument only covers distinct scores. We check ties directly. The
[comparison](../src/bin/odaq.rs) reports changes in rank even when all
residuals pass. The [release reader](../scripts/reviewed.rs) requires
zero changes and checks the recorded scaling branches, guards, peak
indices, shape pairs and Torch repeat flags. We review the reference
repeats and minimum gap separately. A diagnostic run without the approved policy cannot
qualify an archive.

We use the [CPU dispatch observations](https://github.com/turian/verifyzimtohrli/issues/17#issuecomment-7734300558)
and the [cross-device smoke proposal](https://github.com/turian/verifyzimtohrli/issues/17#issuecomment-7733235755)
as development evidence. We never infer an allowance from a candidate’s
errors on [ODAQ](odaq.md). We have used this benchmark for development.
An independent holdout remains follow-up research.

## What we register

We keep six files together in immutable private storage. We copy the
exact `manifest.json` from the verified ODAQ stage and retain the reviewed
permissions for this use in `grants.json`.
We retain the reviewed [repeatability](repeatability.md) evidence as
`variability`, including the development inputs, environments, varying
factors, worst cases and first differing operands.

We write `cpu.json` and `cuda.json` as [comparison policies](comparison.md).
Each contains `version` 1, a nonempty `id` and `budgets`. We include one
`channel_distance` rule and optionally a `distance` rule for the declared
fold. We leave unlisted operands exact. Each rule names its `field`, uses
`units` equal to `dimensionless` and supplies finite nonnegative `absolute`
and `relative` numbers and rejects negative zero. For Google value $x$ we allow $a+r|x|$, so only
$a$ contributes at zero. A zero allowance requires the exact word,
including the sign of zero. Different policy bytes require different IDs.
These files cannot grant tolerances for branches, paths or other stages.

We review the following fields in `registration.json`. Each SHA-256 is
lowercase hexadecimal over the entire file, including whitespace.

| Field | Reviewed value |
| --- | --- |
| `schema`, `profile` | `forward-budgets-v1`, `google_latest` |
| `pins_sha256` | Digest of the verifier's [native build pins](../adapters/reference/pins.json) |
| `manifest_sha256`, `grants_sha256`, `variability_sha256` | Digests of the three private inputs above |
| `cpu_vs_google`, `cuda_vs_google` | Each object has `status` equal to `approved`, `environment`, `justification` and the corresponding `policy_sha256` |

In each decision we identify the execution configuration and justify the
allowances from independent variability and downstream sensitivity. We
include near-zero cases, just-inside and just-outside controls and evidence
that a wrong discrete decision still fails. If either justification is
missing, we stop before scoring.

## Which channel bounds would preserve the ranks? (proposal)

Before candidate scoring we would constrain each device's $(a,r)$ from
two directions. For each pinned Google development score $x$ we would
retain the largest absolute departure $d$ from $x$ across the declared
reference repeats and single-factor changes, with the responsible run
and channel. Covering those observations requires $a+r|x| \ge d$.
Lossless words give the returned values exactly. To assess rounding of
a finite interior binary32 result we would bracket it by the midpoints
to its two neighbours under round-to-nearest. This bounds only the last
rounding step. Neither zero observed spread nor the word spacing bounds
accumulated error. We would leave unsupported configurations unmeasured.

For the upper constraint we would sort all 210 [ODAQ](odaq.md) rows by
Google's binary64 stereo RMS, keeping repeated audio from distinct trials
as separate rows. For each channel let $b=a+r|x|$. The reverse triangle
inequality bounds the real RMS change by $E_i=\mathrm{RMS}(b_L,b_R)$.
Thus in exact arithmetic adjacent distinct scores need a gap greater
than $E_i+E_j$ for this certificate. With a uniform absolute bound the
critical radius is half the smallest positive gap. At that radius two
mono-equivalent stereo scores $(u,u)$ and $(v,v)$ with $0<u<v$ can
meet at their midpoint. Just below it they stay ordered.

For fixed $x$ the [rounded comparison](../src/compare.rs) is monotone
on each side of $x$. We would use binary search over finite words on
each side to find the acceptance endpoints, including subtraction rounding.
We would fold the smallest and largest attainable magnitudes per channel
through the same monotone binary64 RMS operations to obtain $[L_i,U_i]$.
For adjacent distinct score groups we require the lower group's maximum
$U_i$ to be strictly below the next group's minimum $L_i$. Within each
tie we also need proof of equal outputs, for example a shared score or
identical singleton intervals. Together these preserve average ranks and
hence signed Spearman correlation for fixed nonconstant rankings.

We would retain the least separation, its trial keys and endpoints, and
any unresolved ties privately with the reference digest. Overlap leaves
rank stability unproved. If no bounds cover the independent measurements
and certify the ranks, we would report the conflict before replay. This
analysis remains **UNMEASURED** and gives no allowance for path changes.

## When the pin becomes authoritative

Before testing the retained wheel, we record the reviewed
registration SHA-256, verifier revision, approval and date in the independent
[budget record](https://github.com/turian/verifyzimtohrli/issues/17). We
retrieve the pin from that record for each replay. We keep restricted
material private. We run the [reader](../src/bin/budgets.rs) before scoring.

```sh
cargo run --locked --offline --bin budgets -- "$DIR" "$REGISTRATION_SHA256"
```

We stop on `BLOCKED` (exit 2). A `MATCH` (exit 0) authenticates the files
against the supplied pin. The reader cannot establish when we recorded
the pin, the independence of the review or the validity of the evidence.
We check those separately. We reuse the [ODAQ reader’s checks](../src/odaq.rs)
for 30 trials with seven distinct non-reference files each, stereo metadata
and 42 ratings per row. These checks establish structure only. We compare
the returned `manifest_sha256` with the independently frozen stage digest,
verify the [decoder receipt](odaq.md#replay-privately) and use that same
digest for both scoring runs. We bind each expected bundle to its device’s
policy ID and exact digest. We retain the pin with the [wheel qualification](https://github.com/turian/verifyzimtohrli/issues/9).
We require a new policy ID, review, pin and a fresh replay
after a revision. The reader always reports qualification as `UNMEASURED`.

On a staged worker we run `cargo test --locked --offline --test budgets`.
The [controls](../tests/budgets.rs) use the analytical fixture and synthetic
trial metadata. They change a rule and its local digest, exercise provisional
decisions and invalid rules, remove evidence and change a trial key.
We reject the duplicate even with a matching digest, then restore the baseline.

## Apply a reviewed device policy

We match the registration to the study manifest, including 22 distinct
reference digests and 194 ordered PCM pairs. We supply the reviewed registration
digest and select `cpu` or `cuda` as `DEVICE`. The reader checks the entire
registration again and selects the policy by device. We require the same
device in the Torch predictions. On the private worker we run

```sh
cargo run --locked --offline --bin odaq -- compare "$MANIFEST" "$MANIFEST_SHA256" \
  "$GOOGLE" "$TORCH" "$PRIVATE_LOCATOR" "$DIR" "$REGISTRATION_SHA256" "$DEVICE"
```

We check all 420 channel residuals against the channel rule, and we always check
all 210 stereo RMS residuals. If the policy specifies `distance`, we apply that
rule (`rms_budget: "policy"`). If `distance` is omitted, we leave the unlisted
RMS operand exact with zero tolerance (`rms_budget: "exact"`), matching
[the generic comparator](../src/compare.rs). A difference equal to a positive
allowance passes. A zero allowance requires the exact word, including the sign
of zero. We reject a changed policy or an exceeded allowance. For the installed
run we add the
[device and wheel receipt](odaq.md#compare-the-installed-implementations)
before the policy arguments. Omitting the final three arguments
runs the diagnostic comparison without a budget (`rms_checked: false`).

We use a fresh path in a private directory for each comparison. Both the public
summary and private locator record `rms_checked` (`true` in budgeted mode,
`false` in diagnostic mode). Budgeted runs also record `device`,
`rms_budget` (`"policy"` or `"exact"`), `registration_sha256` and
`policy_sha256` in both outputs. The private locator alone records the first
violation for each rule in manifest order (`first_channel_over_budget` and
`first_rms_over_budget`, including the values, limit and channel index when
applicable). The public failure reports counts. The RMS here is specific to
ODAQ. We check the [application arithmetic mean](application.md) separately.

## Reference noise floor, stock cross-ISA dispersion and prefix-sum parity

Our reference characterization trials
([verifyzimtohrli#307](https://github.com/turian/verifyzimtohrli/issues/307))
establish three calibration boundaries that we encode directly in
[the budget module](../src/budgets.rs) and
[the reference characterization checks](../tests/reference_claims.rs):

- **Silence-cancellation quantum (`2^-24`, `0x33800000`).** Because
  `Zimtohrli::Distance` computes `1.0f - NSIM` in binary32, a single ULP shift
  below `1.0_f32` quantizes near-zero distances in steps of
  `2^-24 ≈ 5.9604645e-8_f32` (`SILENCE_CANCELLATION_FLOOR`). Both stock
  cross-ISA/FMA sweeps and stochastic rounding on identical silence hit this
  exact floor.
- **Stock cross-ISA dispersion vs pinned `0 ULP` SSE2 parity.** Unpinned
  Highway builds across `EMU128`, `AVX2`, `AVX3`, and `-ffp-contract=fast`
  diverge from `gcc` static `SSE2` (`-ffp-contract=off`) by `1` to `2` steps of
  `2^-24` (up to `100%` relative on near-zero pairs and `1.0%` on the canonical
  2 s 440 vs 445 Hz benchmark pair). We keep that stock dispersion separate
  from our pinned `HWY_STATIC_TARGET == HWY_SSE2`, `-ffp-contract=off` build,
  which measured `0 ULP` dispersion across repeated runs and across `SSE2`,
  `SSSE3`, and `SSE4` under both GCC and Clang.
- **Shared prefix-sum cancellation (`T ≈ R` and `R ≠ O`).** Both Google C++
  `WindowMean` and `torchzimtohrli`'s `_TrailingSum` compute sliding window
  sums by subtracting an expired binary32 prefix sum
  ([torchzimtohrli#289](https://github.com/turian/torchzimtohrli/issues/289)).
  After a leading `1e4` spike, post-spike active-window variance collapses to
  `0.0` where the exact active-window oracle gives `0.25`. On public 17 s
  unit-range waveforms the same mechanism shifts `distance` by up to `4.77e-7`
  relative to a direct active-window oracle while matching Google C++ to
  `0 ULP`. Replacing `_TrailingSum` with a direct window sum would break strict
  reference parity. We therefore record `T == R` and `R != O` explicitly as a
  permanent characterization check of this shared behavior, which is not an
  implementation-only error.

### Frontend SIMD, FMA, and glibc trig rounding floor

In the same-path NSIM drift investigation
([torchzimtohrli#317](https://github.com/turian/torchzimtohrli/issues/317)),
the 2,000-case `cpu/torch` and `cuda/torch` discovery sweeps exhibited `1` to
`4` steps of `2^-24` (`5.96e-8` to `2.38e-7`) on `~19–20%` of channel
evaluations against pinned static `SSE2` C++, while `cuda/cuda_fused` reached
up to `3.58e-7` (`6` steps of `2^-24`; per-stage attribution on
`cuda/cuda_fused` remains `UNMEASURED`). In our stage-by-stage `cpu/torch`
ablation across the 150-case discovery smoke suite, supplying pinned Google
C++ `bca3c9cd` `SSE2` scaled spectrograms directly to `torchzimtohrli`'s
`_nsim.py` produced `0 / 198` distance differences, so none of that suite’s
drift came from NSIM. All `37 / 198` (`18.7%`) `cpu/torch` non-bit-exact channels
originate in three frontend arithmetic differences encoded with
planted-mistake controls in
[the frontend rounding characterization checks](../tests/frontend_rounding_drift.rs):

1. **8-lane vs static `SSE2` 4-lane `Dot32` reduction** (`_resonator._dot32`
   and `_cuda_fused._FIR` vs Highway `HWY_SSE2` `Reverse4`+`Reverse2`
   `(l0 + l3) + (l1 + l2)`). This accounts for `12 / 37` distance differences
   (`37 -> 25`, and `drive` mismatches drop `138 -> 0`). We keep the fixed 8-lane
   reduction tree for vectorization alignment across `_resonator._dot32`,
   `_cuda_fused._FIR`, and AVX/AVX2-width SIMD rather than hardcoding static
   128-bit `SSE2`.
2. **Rotator accumulator/energy FMA contraction** (`torch.addcmul` /
   `__fmaf_rn` vs static `SSE2` `-ffp-contract=off` unfused `MulAdd`).
   This accounts for another `12 / 37` distance differences (`25 -> 13`).
   Unfusing the six per-sample updates in eager `_filterbank._process`
   slows CPU scoring by `26%–32%` (`1.82 s -> 2.30–2.41 s` on `4 × 1 × 48,000`).
3. **glibc 2.36 `cosf`/`sinf` `1 ULP` deviations on three of 128 filterbank
   bands** (`band 46 -sinf`, `band 80 -sinf`, `band 123 cosf`), where
   `torchzimtohrli`'s binary64-rounded `cos`/`sin` is strictly closer to the
   exact mathematical value. Matching all three frontend differences eliminates
   the remaining `13 / 37` `cpu/torch` distance differences (`0 / 198` across
   `drive`, `energy`, and `distance`).

**A CPU score can differ by five steps.** The `1` to `4` steps above are the
result of that sweep, not a limit. On a [271-sample pair](https://github.com/turian/verifyzimtohrli/issues/518)
CPU `torch` returns `0x3c966420` and Google's SSE2 build `0x3c9664c0`, a gap of
`5` steps (`2.98e-7`) on the same path (**MEASURED**). Using Google's filter sums
closes four of the five. Also separating the multiply-adds gives Google's score,
and Google's sines and cosines then give every bin. The check stores both
builds' frames, and one similarity calculation reproduces both scores from them.

**Two rarer differences.** On other inputs we found two more causes, each one
binary32 step on identical operands (**MEASURED**, witnesses in the same test
file):

| Function | Input | torchzimtohrli, correctly rounded | Google SSE2 with glibc |
| --- | --- | --- | --- |
| `logf` for loudness | `0x49384ddf` | `0x41588cb6` | `0x41588cb7` |
| Highway `Pow`, exponent 1.0500187 | `0x3f4afa9e` | `0x3f48a2eb` | `0x3f48a2ea` |
| Highway `Pow`, exponent 0.2580822 | `0x3eec494c` | `0x3f51af6b` | `0x3f51af6c` |

glibc's `logf` missed the rounded word on 10,764 of 113,836,032 consecutive
inputs. With it and the three causes above matched, every bin agreed on 4,672
generated pairs, and 8 scores still differed by one step. Highway's `Pow` is
inside NSIM, so it can explain them. On Google's own frames and paths for 768
pairs, 2 scores differed, and using Highway's `Pow` removed both.

**Which Google build we ran.** For this section's results after the first sweep
we compiled Google's source with Clang (through Zig 0.13.0) and glibc's math
functions, not with the pinned GCC 14.2 image. The SSE2 build reproduced the
paths and scores of all 28 pairs recorded from that image (**MEASURED**).

**What the reference must link.** These results hold for a Google build that
imports `cosf`, `sinf`, `logf`, `expf` and `pow` from glibc. One of our own
builds linked Zig's bundled copies of the first four. On 4,096 pairs constructed
to tie, 72 then took a different path from the glibc build, with score gaps up
to `0.0031` (**MEASURED**). glibc 2.31, 2.36, 2.39, 2.41 and 2.44 agreed on
every bin, path and score on those pairs and 576 ordinary ones. musl and macOS
are **UNMEASURED**. The [native build](../adapters/reference/README.md) now
fails unless these functions are glibc imports.

We keep `torchzimtohrli`'s frontend unchanged and record these `cpu/torch` and
`cuda/torch` differences here. Eliminating the first three would abandon AVX/CUDA
8-lane vectorization alignment, degrade CPU eager throughput by `~30%`, or
hardcode glibc 2.36 `1 ULP` trig errors.

### First differing operands on three self-comparisons

We [replayed the exact 48 kHz mono inputs](https://github.com/turian/verifyzimtohrli/issues/430)
on pinned Google SSE2 and torchzimtohrli 0.9.3 with CPU `torch`, CUDA `torch`
and CUDA `cuda_fused`. **MEASURED** on 1,128 samples, two frames and 128
bands, all twelve self-distances were positive zero on the diagonal path.
The three Torch runs agreed bit for bit on every stage below, including
the fused FIR. The first disagreement with SSE2 was the **linear FIR at
sample zero**. The resonator FIR first differed at sample 2 for `t2_L25`
and sample 1 for both coordinate searches.

| Witness | Linear FIR, SSE2 / Torch | Drive, SSE2 / Torch | Structure below one, SSE2 / CPU / CUDA / fused |
| --- | --- | --- | --- |
| `t2_L25` | `becabe18` / `becabe14` | `bec68b7f` / `bec68b7b` | 47 / 55 / 55 / 55 |
| `coord_fused_N1128` | `be4b0a8a` / `be4b0a8c` | `be465057` / `be465059` | 33 / 47 / 47 / 47 |
| `coord_torch_N1128` | `be4b0a8a` / `be4b0a8c` | `be465057` / `be465059` | 33 / 47 / 47 / 47 |

We counted differing binary32 words, using zero-based frame-major indices.
Each entry gives the count and the first index in parentheses. The two
coordinate searches have different input hashes and the same statistics.

| Stage | `t2_L25` | Each coordinate search |
| --- | ---: | ---: |
| Drive | 882 (0) | 942 (0) |
| Frame energy | 232 (0) | 237 (0) |
| `LoudnessDb` | 80 (0) | 75 (5) |
| `WindowMean` | 41 (0) | 33 (8) |
| Structure | 18 (0) | 16 (20) |

**All cell differences disappear when we match the three choices above.**
We made cumulative changes in the eager filterbank on CPU and CUDA,
starting with the observed SSE2 drive. The columns count cells below one
out of 256. The only observed structure words were `3f7fffff` and `3f800000`.

| Input | SSE2 drive | Also separate multiply and add | Also match all three trig entries |
| --- | ---: | ---: | ---: |
| `t2_L25` | 44 | 47 | 47 |
| Each coordinate search | 41 | 35 | 33 |

The middle column still has **two** misplaced cells in every case, even
when the count is already 47. The last column matches every SSE2 energy,
window mean, variance, structure base and structure word. Feeding SSE2
energy or its spectrogram directly gave the same cell results. We changed
only the eager bank for these interventions. The direct fused runs matched
the eager runs at every recorded stage on these inputs. Attribution for the
larger discovery sweep remains unmeasured on the fused backend.

#### A loudness difference that survives matching the energy

On `t2_L25` we found one remaining difference, at frame 1, band 108.
In [the pinned caller](https://modal.com/apps/turian/main/ap-LBX9UdCbEqhqHwZmyebzKu)
energy `4c01b606` plus noise `493659dd` gave power `4c048f6d`.
The binary32 log gave `418ae8d4`. A binary64 log narrowed to binary32 gave
`418ae8d5`. Multiplication by gain `3fad042e` gave `41bbc338` on SSE2 versus
`41bbc339` on Torch CPU and CUDA given that same energy. This fourth
rounding difference did not change a window mean or a structure cell.
We retain the measured native log word only at this power. The
[Rust check](../verification/frontend_operands.rs) rejects substituting the
rounded binary64 result in the native observation. We draw no general
bound on log accuracy or listening scores from this sample.

#### How we replay the operands

We instrumented [Google](https://modal.com/apps/turian/main/ap-VotjpD7FEWJREFBRziiU4G)
at `Analyze`, `LoudnessDb` entry and the vector NSIM loop. We used the
[pinned source and Highway](reference-bugs.md#pinned-reference-identity)
with GCC 14.2.0, `-O3 -march=x86-64 -ffp-contract=off -DHWY_COMPILE_ONLY_STATIC`.
We checked the spectrogram, route and score against an uninstrumented build.
In the [Torch run](https://modal.com/apps/turian/main/ap-UcC0zQZRDul0bGmp7ZVWpG)
we used PyTorch 2.16.0+cu132, one CPU thread and an NVIDIA L4. We captured
drive, energy and spectrogram from `_score` diagnostics, copied the fused
FIR buffer after launch, and replayed the eager FIR with `trace_drive`.
We replayed `_nsim.nsim` with tracing on the observed diagonal and checked
its returned score against the caller. These are finite observations.
We rely on the capture and on the measured filterbank energies.

The [binary32 file](../fixtures/filter/frontend-operands.f32le) stores three
records in table order, each with 1,128 waveform samples and four 256-word
energy matrices (SSE2, Torch, SSE2 drive, then separate multiply and add).
The [receipt](../verification/frontend-operands.json) binds each run via
SHA-256 over little-endian words in stage order. `direct` follows SSE2,
CPU, CUDA, fused. We concatenate the resonator FIR, linear FIR, drive,
energy, loudness, mean, variance, structure base and structure. Both
`cpu` and `cuda` list the three cumulative interventions followed by
injected native energy and injected native spectrogram. Their digests
start at energy, or at loudness for the final injection. We reconstruct
all cells from the stored inputs and compare each full stream with its
digest. We check the [dense FIR and read controls](scientific-findings.md#8-waveform-boundaries-and-fir-reduction)
against their own independent observations in the same receipt.
