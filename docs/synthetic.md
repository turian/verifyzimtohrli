# Synthetic waveform pairs

We pin 129 ordered input pairs in [the v1 inventory](../fixtures/synthetic/v1.json).
We use 104 mono and 25 stereo pairs spanning 22 families. We prepared the SHA-256
values with a separate encoder using a full sine table, a closed-form phase and
little-endian binary32 packing. The [Rust generator](../src/synthetic.rs) uses
a quarter table and a phase accumulator. We compare both hashes of every pair
and reject duplicate bytes, reordered or missing cases and changes to the shape
or recipe. The inventory SHA-256 is
`bfb6fba02f9cb89e24056236aeb1bb56ff3b5e3b26c291d0da29339f16042bee`.

In the [native replay](https://github.com/turian/verifyzimtohrli/actions/runs/49495131498),
Google scored 154 channels. The historical proxy scored 88 and reported 66
as unsupported. Both runs matched their [pinned baselines](repeatability.md).
We use these controls for regression testing. They contribute zero pairs
to the [listening benchmark](odaq.md).

## Compare the installed Torch scorer

We can run [Native references](../.github/workflows/reference.yml) with
`torch_controls` enabled and `full_odaq` disabled. We rebuild the native
observations and check their repeatability before staging the
[earlier pinned Torch package](https://github.com/turian/torchzimtohrli/tree/5b5c3fb92dcda5988163187390eb6ed8ea4bea3c).
We run the installed public scorer offline from the worker’s temporary
directory. We pass the inventory and the observed native rows so the
[reader](https://github.com/turian/torchzimtohrli/blob/5b5c3fb92dcda5988163187390eb6ed8ea4bea3c/tools/replay_controls.py)
must reproduce the native digest before comparing channel words.

We report the number of different channel words and the candidate digest.
We discard the detailed diagnostic with the worker. Differences remain
observations until we have an independent [numerical policy](https://github.com/turian/verifyzimtohrli/issues/17).
The separate resonator check requires exact agreement on its supplied
operands. Neither check qualifies the [release wheel](candidate.md).

## Reproduction

We can check or export the inputs without keeping a checkout. On a build
worker with the [pinned Rust toolchain](../rust-toolchain.toml), we select
only the fixture generator and install it into a fresh directory. This
example uses the current development version. For an exact replay we add
`--rev` with the revision from the measurement record.

```sh
prefix=$(mktemp -d)
cargo install --git https://github.com/turian/verifyzimtohrli.git --locked --bin synthetic --root "$prefix"
"$prefix/bin/synthetic" check
```

The binary embeds the inventory. A passing check covers the generated
inputs only. In CI we install from the revision under test with
`--path .` and run the check from the temporary installation directory.

On a build worker with the locked dependencies staged, we run

```sh
cargo run --locked --offline --bin synthetic -- check
cargo run --locked --offline --bin synthetic -- export staged-v1
cargo test --locked --offline --test synthetic
```

Export creates a new directory containing one [fixture](../src/schema.rs)
per file named `<id>.json`. We read files in inventory order and require every
ID, even if a previous export stopped early. Each ID joins its family and
sample count with a hyphen. The recipe is `synthetic-v1/<id>`. Each input
contains normalized 48 kHz samples with axes `[channel, sample]`, both
zero-based. We hash the full contiguous channels in order as little-endian
binary32, with no header or padding. We report counts by **ordered pair of
waveform hashes**, independent of the IDs. We version incompatible changes
to the inputs separately.

We can replay any pair in chunks by ending consecutive slices at the following
exclusive offsets strictly below the length, then at the length itself. We
flush once at the end. The interior offsets are 1, 7, 31, 32, 63, 557, 563,
564, 565, 901, 1127, 1129, 3967 and 4097. We chose cuts around the
[32-sample lookahead and 564-sample clock](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L460-L530)
and the sample-buffer compaction threshold. We keep empty-input and
supplied-intermediate probes outside the 129 scored pairs.

## Is an empty clip silent?

We distinguish an absent frame from a frame whose values are zero.
In [§§3.2–3.3 of the preprint](https://arxiv.org/pdf/2509.26133v1#page=3)
the noise floor acts on existing energy values. It cannot create a frame.
If either side has no frames, it has no real maximum and there is no pair of indices from which to start alignment.
We therefore cannot derive a score from the published operations alone.

We compare the [frozen predictions](publication/predictions.md) with the
[pinned Google waveform calls](../adapters/reference/observe.py) on mono
float32 zeros at 48 kHz. The comparison below follows the source audit.

| Probe | Prediction before inspecting code | What we check in Google |
| --- | --- | --- |
| P2.1 · No samples against one zero | Reject the input or pad it to one zero | Neither prediction anticipated the fallback. We get zero frames on the empty side and distance 1 in either order. |
| R1.4 · One sample | Drop an incomplete block or pad it to produce one frame | We get one frame. This rules out dropping the block. Frame count alone cannot establish padding. |

We also check that two empty clips give distance 1, while two one-sample
silent clips give 0. We check one frame at 564 samples and two at 565,
each with 128 bands. The [Google guard](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.cc#L659-L669)
returns before normalization, alignment and patch comparison. Its 1 is
a fallback. Interpreting it as evidence of audible dissimilarity would be
unjustified. The [publication](publication/specification.md) leaves this
case open, so we find no contradiction with the paper.

We preserve that result for Google compatibility. For [Torch](https://github.com/turian/torchzimtohrli/issues/2)
and [scored fixtures](../tests/schema.rs) we reject missing audio so a
missing clip cannot change an average. We do score nonempty silence.
We leave the historical challenge proxy unmeasured for these short clips
because its eight-frame window may exceed the available data.

## Recipes and distinctions

We index samples from zero. For the first four families we take lengths
1, 31, 32, 33, 563, 564, 565, 1127, 1128 and 1129. We run `silence` at
1, 563, 564 and 565. Impulses have zero elsewhere.

| Family | Reference → estimate | Distinction |
| --- | --- | --- |
| `first` | +0.75 at 0 → silence | Initial state and leading edge |
| `final` | Silence → −0.75 at the final sample | Polarity, lookahead padding and missing final flush |
| `alternating` | +0.5 and −0.5 alternately → final sign flipped | Sample indexing and loss of a single terminal change |
| `dc` | Constant 2⁻¹⁸ → constant 2⁻²⁰ | Low-level bias and floor |
| `silence` | All zeros → all zeros | Equal maxima and finite empty-energy behavior |

We take the remaining families at 3948, 4512, 5075, 5076 and 5077 samples.
We include both neighbors of a nine-block boundary and 68 pairs longer than
seven blocks to exercise the
[default NSIM window](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L548-L557).
The [challenge adapter](../adapters/reference/observe.py) marks the other
61 pairs unsupported for that profile because it cannot ensure eight frames.
The observed path length and actual number of frames still require measurement.

We use B = 564. C is a sinusoidal approximation at the nominal
[band center](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/cpp/zimt/zimtohrli.h#L83-L108)
1001.04 Hz. M is at 1022.535 Hz, midway to 1044.03 Hz. For a tone with
starting frequency f in millihertz and slope s in millihertz per sample,
we use phase `(f i + s i(i−1)/2) mod 48000000`. We linearly interpolate
between neighboring entries of `round(16384 sin(2πk/256))` at that phase
in a 256-interval cycle, round the interpolated value to the nearest integer
with half ties away from zero, and divide by 32768. We encode integer zero
as +0. Tones have zero slope unless specified.

A and D are separate generator streams seeded by `0x1a2b3c4d` and
`0x8192a3b4`. For each sample, starting with the seed, we update an unsigned
32-bit word sequentially using `x ^= x << 13`, `x ^= x >> 17`, `x ^= x << 5`.
We discard overflow after each operation and emit `((x >> 16) − 32768) / 65536`.

| Family | Reference → estimate | Distinction |
| --- | --- | --- |
| `center` | C → C | Identity at the temporal window limits |
| `between` | C → M | Band placement and leakage |
| `sweep` | f = 125000, s = 2000 → same f, s = 1980 | Time-varying band occupancy |
| `noise` | A → D | Broadband mismatch |
| `gain`, `louder` | C → 0.5 C or 1.5 C | Reusing the same reference across opposite scale branches |
| `delay` | A → A delayed by B, zero fill and truncate | Alignment and endpoint behavior |
| `split` | +0.75 at B−1, −0.75 at B → first impulse only | Carry across a frame boundary |
| `repeat` | First B samples of A tiled → circular right shift by three samples | Repeated alignment options |
| `stretch` | A → A indexed at i − floor(max(0, B − abs(i − 3B))/4) | Local expansion and recovery |
| `drop` | A → zeros on [3B,4B), A elsewhere | One missing block and recovery |
| `tail` | C → C until 2B, then silence | Sustained activity versus decay |
| `dual` | [C,C] → [0.5 C,0.5 C] | Duplicated mono versus a channel norm |
| `exchange` | [C,A] → [A,C] | Incorrect channel association |
| `channel-gain` | [C,A] → [0.5 C,0.25 A] | Cross-channel normalization |
| `asymmetric` | [C,A] → [C,D] | Unequal channel errors and fold semantics |
| `permuted` | [A,C] → [D,C] | Joint permutation of both stereo signals |

For independent mono calls, each channel in `dual` must reproduce the
corresponding `gain` pair. Joint channel permutation exchanges the two
channel outputs of `asymmetric` and preserves mean and RMS. These predictions
assume the same execution profile and reduction policy. Exchanging just the
estimate channels has no such guarantee. We make no general assumption of
gain invariance, sign invariance, symmetry under pair reversal or exact zero
for identity.
