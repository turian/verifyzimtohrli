//! Frontend rounding, SIMD reduction, and glibc trig characterization claims
//! with planted-mistake negative controls.
//!
//! Authority: pinned `google/zimtohrli` (`bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94`,
//! `cpp/zimt/zimtohrli.{h,cc}`) with `google/highway`
//! (`7fff3c667fb62475cdfb2b6c441452c8223c1a67`), built in the pinned reference
//! image (`adapters/reference/pins.json`: `gcc:14.2.0-bookworm`, glibc 2.36,
//! `-O3 -march=x86-64 -ffp-contract=off -DHWY_COMPILE_ONLY_STATIC`,
//! `HWY_STATIC_TARGET == HWY_SSE2`).
//!
//! Companion claim for https://github.com/turian/torchzimtohrli/issues/317.
//! Explains why `torchzimtohrli` exhibits 1-4 ULP (`5.96e-8` to `2.38e-7`)
//! same-path distance differences on ~19-20% of channel evaluations against
//! pinned static SSE2 C++ while `_nsim.py` itself matches C++ to `0 ULP` on
//! `198/198` channels when supplied identical scaled spectrograms: all measured
//! distance drift originates in three frontend arithmetic differences
//! (8-lane vs SSE2 4-lane `Dot32`, fused `addcmul`/`__fmaf_rn` vs unfused SSE2
//! `MulAdd`, and binary64-rounded `cos`/`sin` vs glibc 2.36 `cosf`/`sinf` on
//! bands 46, 80, and 123).
//!
//! That range describes one sweep. A later pair differs by five steps, and glibc's
//! `logf` and Highway's `Pow` are two rarer causes. See `docs/budgets.md`.

use sha2::{Digest, Sha256};
use verifyzimtohrli::hex::to_hex;

// Pinned 32-tap FIR kernels from google/zimtohrli@bca3c9cd cpp/zimt/zimtohrli.h:335-368.
const RESO_KERNEL: [f32; 32] = [
    -0.0076247065632976318_f32,
    0.0039104155534537069_f32,
    0.0006684663662401936_f32,
    0.0071559704794996589_f32,
    -0.0027931528839390098_f32,
    0.0001368658992949717_f32,
    -0.0065802540559526824_f32,
    -0.006574266432654235_f32,
    0.0034740030608061525_f32,
    0.0030263702264320012_f32,
    -0.0029378401470635364_f32,
    0.0034368516858611412_f32,
    0.0020915727560313845_f32,
    -0.001541122014895714_f32,
    0.0033152434154573407_f32,
    0.0015489639154823477_f32,
    -0.012691890416423556_f32,
    -0.00027840484849307723_f32,
    -0.0010427818083574192_f32,
    -0.0087889956707155811_f32,
    -0.0066266333272295289_f32,
    -0.00080043637110705163_f32,
    -0.0072998536521213225_f32,
    0.0036816757141278035_f32,
    -0.00031555808271841742_f32,
    0.00099264355318687508_f32,
    -0.0012897138783731826_f32,
    0.0013771982014390573_f32,
    0.0070121198631592861_f32,
    -0.0016488166452599629_f32,
    -0.00727301918260589_f32,
    0.010964231292090421_f32,
];

const LINEAR_KERNEL: [f32; 32] = [
    -0.19947158175459692_f32,
    0.020092596724127186_f32,
    -0.065549345816240306_f32,
    0.059315467827374985_f32,
    0.24679907672434401_f32,
    -0.14582584331716622_f32,
    -0.083626881941168935_f32,
    0.31874018187263292_f32,
    0.22397287387339976_f32,
    0.036279108994617872_f32,
    -0.13919343535956649_f32,
    0.04950990842192754_f32,
    -0.027271514202057801_f32,
    -0.00099846257278084238_f32,
    -0.10798654028268029_f32,
    -0.10489917207275569_f32,
    -0.095906755569884164_f32,
    -0.21168952706515187_f32,
    0.83249555081867532_f32,
    0.58484205043268755_f32,
    -0.21828800943250842_f32,
    0.080106893472851701_f32,
    0.93016317182367492_f32,
    -0.49663918345960828_f32,
    -1.6197347842868257_f32,
    -0.18383066061195377_f32,
    0.6236802270978099_f32,
    1.1976849288800944_f32,
    -0.70212522492743401_f32,
    0.90598962344860279_f32,
    -0.0018858573753579057_f32,
    -0.41452533138089309_f32,
];

// Pinned 130-entry frequency table from google/zimtohrli@bca3c9cd cpp/zimt/zimtohrli.h:88-106.
const FREQUENCIES_HZ: [f32; 130] = [
    17.858, 24.349, 33.199, 42.359, 51.839, 61.651, 71.805, 82.315, 93.192, 104.449, 116.099,
    128.157, 140.636, 153.552, 166.919, 180.754, 195.072, 209.890, 225.227, 241.099, 257.527,
    274.528, 292.124, 310.336, 329.183, 348.690, 368.879, 389.773, 411.398, 433.778, 456.941,
    480.914, 505.725, 531.403, 557.979, 585.484, 613.950, 643.411, 673.902, 705.459, 738.119,
    771.921, 806.905, 843.111, 880.584, 919.366, 959.503, 1001.04, 1044.03, 1088.53, 1134.58,
    1182.24, 1231.57, 1282.62, 1335.46, 1390.14, 1446.73, 1505.31, 1565.93, 1628.67, 1693.60,
    1760.80, 1830.35, 1902.34, 1976.84, 2053.94, 2133.74, 2216.33, 2301.81, 2390.27, 2481.83,
    2576.58, 2674.65, 2776.15, 2881.19, 2989.91, 3102.43, 3218.88, 3339.40, 3464.14, 3593.23,
    3726.84, 3865.12, 4008.23, 4156.35, 4309.64, 4468.30, 4632.49, 4802.43, 4978.31, 5160.34,
    5348.72, 5543.70, 5745.49, 5954.34, 6170.48, 6394.18, 6625.70, 6865.32, 7113.31, 7369.97,
    7635.61, 7910.53, 8195.06, 8489.53, 8794.30, 9109.73, 9436.18, 9774.04, 10123.7, 10485.6,
    10860.1, 11247.8, 11648.9, 12064.2, 12493.9, 12938.7, 13399.0, 13875.3, 14368.4, 14878.7,
    15406.8, 15953.4, 16519.1, 17104.5, 17710.4, 18337.6, 18986.6, 19658.3, 20352.7,
];

// First 32 reference samples of recorded witness `short_4` (near_identical,
// samples=229, pair SHA-256 5d10e3ee391851c49ba52eb0f668fe60fb5414c14964b886b7c684011cf3bf79).
const SHORT4_REF_WINDOW0_BITS: [u32; 32] = [
    0xbd17_4b28,
    0xbbc2_d048,
    0xbd1e_4f20,
    0x3d25_8c7c,
    0x3b08_028b,
    0x3d13_2b6d,
    0x3d4b_4273,
    0xbd0f_b3ed,
    0x3bba_a7c6,
    0x3cec_229f,
    0x3d1e_3756,
    0xbc48_bb79,
    0x3d59_e59a,
    0x3d01_7862,
    0x3cb8_b336,
    0x3d19_07b3,
    0xbc6d_ba41,
    0x3ba0_d51d,
    0x3d43_247e,
    0x3cfb_dd49,
    0x3cf6_1c73,
    0x3d67_e3a9,
    0x3d53_707f,
    0x3cd5_8d3b,
    0x3d58_d35d,
    0x399b_8819,
    0xbc1d_a59b,
    0x3d8b_7f7d,
    0x3c73_2503,
    0x3d9a_f00e,
    0x3d88_4898,
    0x3d97_e9f0,
];

// First 3 SSE2-exact combined drive samples of `short_4`.
const SHORT4_SSE2_DRIVE_0_3_BITS: [u32; 3] = [0x3db6_45f4, 0x3d9f_0baf, 0x3e7b_aada];

// Pinned band-1 rotator parameters and first 3 overlap weights.
const BAND1_DECAY_BITS: u32 = 0x3f7f_554f;
const BAND1_GAIN_BITS: u32 = 0x3b2c_4ee8;
const BAND1_COS_BITS: u32 = 0x3f7f_ff62;
const BAND1_NSIN_BITS: u32 = 0xbb8e_6696;
const WEIGHT_0_3_BITS: [u32; 3] = [0x3f7f_ea40, 0x3f7f_e9a0, 0x3f7f_e8fa];

// Mechanism 1 pinned words on `short_4` sample t = 0.
const SHORT4_T0_RESO_SSE2_BITS: u32 = 0x39a1_51f8;
const SHORT4_T0_RESO_8LANE_BITS: u32 = 0x39a1_51fc;
const SHORT4_T0_LIN_SSE2_BITS: u32 = 0x3db5_a4a2;
const SHORT4_T0_LIN_8LANE_BITS: u32 = 0x3db5_a4a1;
const SHORT4_T0_DRIVE_SSE2_BITS: u32 = 0x3db6_45f4;
const SHORT4_T0_DRIVE_8LANE_BITS: u32 = 0x3db6_45f3;

// Mechanism 2 pinned words on `short_4` band 1 at sample t = 2 (first
// differing energy step; t = 1 already has nonzero energy 0x3369f48c where
// both fused and unfused produce cur = 0x3369e019).
const SHORT4_T2_BAND1_UNFUSED_SSE2_BITS: u32 = 0x3568_f114;
const SHORT4_T2_BAND1_FMA_BITS: u32 = 0x3568_f10f;

// Mechanism 3 pinned 128-band trig table digests and the exact 3 glibc 2.36 1-ULP diffs.
const KHZ_TO_RAD_BITS: u32 = 0x3909_421e;
const SHA256_F64_ROUNDED_COS: &str =
    "9b6408637c0be0c65af7ac44c3d65355c5d73f32c8d5b3bf0f373a050c14e35f";
const SHA256_F64_ROUNDED_NSIN: &str =
    "362c4984a4e097bf56038f8a435394d97f2be7d98c594919fa66b5551cd1a3c9";
const SHA256_GLIBC_2_36_COSF: &str =
    "8e42083c6acd636dd190eee6cb6ced394cfd2b4648ebca8cb918c53a8dbfbb85";
const SHA256_GLIBC_2_36_NSINF: &str =
    "3af6d313b52b853b7e2fa161551cf1c6244962d1a68de8f69678bdb485973d07";

// Exact 3 bands (out of 256 trig evaluations) where glibc 2.36 cosf/sinf differs
// by 1 ULP from correctly rounded binary64 -> binary32 cos/sin.
const BAND46_ANGLE_BITS: u32 = 0x3e06_2e41;
const BAND46_NSIN_F64_BITS: u32 = 0xbe05_cc09;
const BAND46_NSIN_GLIBC_BITS: u32 = 0xbe05_cc0a;

const BAND80_ANGLE_BITS: u32 = 0x3ef9_c674;
const BAND80_NSIN_F64_BITS: u32 = 0xbeef_fc30;
const BAND80_NSIN_GLIBC_BITS: u32 = 0xbeef_fc2f;

const BAND123_ANGLE_BITS: u32 = 0x400f_4b58;
const BAND123_COS_F64_BITS: u32 = 0xbf1e_9b3d;
const BAND123_COS_GLIBC_BITS: u32 = 0xbf1e_9b3e;

// Recorded same-path distance witnesses from torchzimtohrli#317 (all 0 ULP on
// cpu/torch when all three frontend differences above are matched).
const RECORDED_SAME_PATH_WITNESSES: [(&str, u32, u32, u32); 4] = [
    ("short_4", 0x0000_0000, 0x3380_0000, 1),
    ("short_8", 0x3ac7_8800, 0x3ac7_8a00, 1),
    ("short_31", 0x3787_0000, 0x3788_0000, 2),
    ("short_34", 0x38a1_0000, 0x38a1_2000, 1),
];

const QUANTUM_2_MINUS_24: f32 = f32::from_bits(0x3380_0000); // 2^-24
const MAX_CPU_CUDA_TORCH_STEPS: u32 = 4;

fn reduce4_sse2(lanes: [f32; 4]) -> f32 {
    // Highway 7fff3c66 generic_ops-inl.h Reverse4 + Reverse2 horizontal sum.
    (lanes[0] + lanes[3]) + (lanes[1] + lanes[2])
}

fn dot32_sse2_4lane(window: &[f32; 32], taps: &[f32; 32]) -> f32 {
    let mut lanes = [0.0_f32; 4];
    for chunk in 0..8 {
        for lane in 0..4 {
            let idx = chunk * 4 + lane;
            lanes[lane] = window[idx] * taps[idx] + lanes[lane];
        }
    }
    reduce4_sse2(lanes)
}

fn dot32_torch_8lane(window: &[f32; 32], taps: &[f32; 32]) -> f32 {
    let mut lanes = [0.0_f32; 8];
    for lane in 0..8 {
        let s0 = window[lane] * taps[lane] + window[lane + 8] * taps[lane + 8];
        let s1 = s0 + window[lane + 16] * taps[lane + 16];
        lanes[lane] = s1 + window[lane + 24] * taps[lane + 24];
    }
    let q = [
        lanes[0] + lanes[4],
        lanes[1] + lanes[5],
        lanes[2] + lanes[6],
        lanes[3] + lanes[7],
    ];
    (q[0] + q[2]) + (q[1] + q[3])
}

fn rotator_band_cur_after_3_samples(
    drive: &[f32; 3],
    decay: f32,
    gain: f32,
    cosine: f32,
    negative_sine: f32,
    weights: &[f32; 3],
    use_fma: bool,
) -> f32 {
    let mac = |a: f32, b: f32, c: f32| -> f32 {
        if use_fma {
            a.mul_add(b, c)
        } else {
            a * b + c
        }
    };
    let sine = -negative_sine;
    let (mut re, mut im) = (gain, 0.0_f32);
    let (mut r1, mut i1) = (0.0_f32, 0.0_f32);
    let (mut r2, mut i2) = (0.0_f32, 0.0_f32);
    let (mut r3, mut i3) = (0.0_f32, 0.0_f32);
    let mut cur = 0.0_f32;
    for t in 0..3 {
        let s = drive[t];
        let dr = r1 * decay;
        let di = i1 * decay;
        r2 = mac(r2, decay, dr);
        i2 = mac(i2, decay, di);
        r3 = mac(r3, decay, r2);
        i3 = mac(i3, decay, i2);
        r1 = mac(re, s, dr);
        i1 = mac(im, s, di);
        // Phase recurrence stays unfused in both implementations (torchzimtohrli#180).
        let next_re = cosine * re + sine * im;
        let next_im = cosine * im + negative_sine * re;
        re = next_re;
        im = next_im;
        let energy = mac(r3, r3, i3 * i3);
        cur = mac(weights[t], energy, cur);
    }
    cur
}

fn sha256_f32_le(values: &[f32]) -> String {
    let mut hasher = Sha256::new();
    for &v in values {
        hasher.update(v.to_le_bytes());
    }
    to_hex(hasher.finalize())
}

fn verify_trig_digests(
    cos_f64: &[f32; 128],
    nsin_f64: &[f32; 128],
    cos_glibc: &[f32; 128],
    nsin_glibc: &[f32; 128],
) -> Result<(), String> {
    let checks = [
        ("f64_cos", sha256_f32_le(cos_f64), SHA256_F64_ROUNDED_COS),
        ("f64_nsin", sha256_f32_le(nsin_f64), SHA256_F64_ROUNDED_NSIN),
        ("glibc_cos", sha256_f32_le(cos_glibc), SHA256_GLIBC_2_36_COSF),
        ("glibc_nsin", sha256_f32_le(nsin_glibc), SHA256_GLIBC_2_36_NSINF),
    ];
    for (label, got, expected) in checks {
        if got != expected {
            return Err(format!("{label} digest mismatch: expected {expected}, got {got}"));
        }
    }
    Ok(())
}

fn verify_same_path_witness(
    label: &str,
    torch_bits: u32,
    cpp_bits: u32,
    expected_steps: u32,
) -> Result<(), String> {
    let torch_dist = f32::from_bits(torch_bits);
    let cpp_dist = f32::from_bits(cpp_bits);
    let diff = (torch_dist - cpp_dist).abs();
    let max_bound = (MAX_CPU_CUDA_TORCH_STEPS as f32) * QUANTUM_2_MINUS_24;
    if !(diff <= max_bound) {
        return Err(format!(
            "{label} exceeds {MAX_CPU_CUDA_TORCH_STEPS} * 2^-24 bound: diff={diff:e} > bound={max_bound:e}"
        ));
    }
    let steps = diff / QUANTUM_2_MINUS_24;
    if steps.fract() != 0.0_f32 || steps != expected_steps as f32 {
        return Err(format!(
            "{label} quantization mismatch: diff={diff:e} is {steps} steps of 2^-24, expected exact integer {expected_steps}"
        ));
    }
    Ok(())
}

#[test]
fn dot32_eight_lane_vs_sse2_four_lane_reproduces_short4_drive_drift_and_rejects_wrong_order() {
    // The `short_4` t = 0 witness separates torchzimtohrli's 8-lane tree from
    // the 4-lane SSE2 family (not horizontal reduction orderings within the
    // 4-lane family, which all agree on this sample).
    let window = SHORT4_REF_WINDOW0_BITS.map(f32::from_bits);
    let reso_sse2 = dot32_sse2_4lane(&window, &RESO_KERNEL);
    let reso_8lane = dot32_torch_8lane(&window, &RESO_KERNEL);
    let lin_sse2 = dot32_sse2_4lane(&window, &LINEAR_KERNEL);
    let lin_8lane = dot32_torch_8lane(&window, &LINEAR_KERNEL);

    assert_eq!(reso_sse2.to_bits(), SHORT4_T0_RESO_SSE2_BITS);
    assert_eq!(reso_8lane.to_bits(), SHORT4_T0_RESO_8LANE_BITS);
    assert_eq!(reso_8lane.to_bits() - reso_sse2.to_bits(), 4);

    assert_eq!(lin_sse2.to_bits(), SHORT4_T0_LIN_SSE2_BITS);
    assert_eq!(lin_8lane.to_bits(), SHORT4_T0_LIN_8LANE_BITS);
    assert_eq!(lin_sse2.to_bits() - lin_8lane.to_bits(), 1);

    // At sample t = 0, Resonator starts at (0, 0), so acc0 = reso_fir and
    // drive[0] = reso_fir + linear_fir.
    let drive_sse2 = reso_sse2 + lin_sse2;
    let drive_8lane = reso_8lane + lin_8lane;
    assert_eq!(drive_sse2.to_bits(), SHORT4_T0_DRIVE_SSE2_BITS);
    assert_eq!(drive_8lane.to_bits(), SHORT4_T0_DRIVE_8LANE_BITS);
    assert_eq!(drive_sse2.to_bits() - drive_8lane.to_bits(), 1);

    // Planted-mistake negative control 1: substituting 8-lane dot32 fails
    // exact SSE2 drive parity on short_4 sample t = 0.
    assert_ne!(drive_8lane.to_bits(), SHORT4_T0_DRIVE_SSE2_BITS);

    // Planted-mistake negative control 2: exercise `reduce4_sse2` and
    // `dot32_sse2_4lane` directly on a synthetic 4-lane accumulator
    // `[1.0, 2^-24, 2^-24, -1.0]`. The helper's Reverse4+Reverse2 order
    // `(l0 + l3) + (l1 + l2)` keeps `2^-23` (`0x34000000`). Adjacent pairs
    // `(l0 + l1) + (l2 + l3)` and halves `(l0 + l2) + (l1 + l3)` both give
    // `2^-24` (`0x33800000`), and sequential addition gives zero.
    let syn_lanes = [
        1.0_f32,
        QUANTUM_2_MINUS_24,
        QUANTUM_2_MINUS_24,
        -1.0_f32,
    ];
    let mut syn_window = [0.0_f32; 32];
    let mut syn_taps = [0.0_f32; 32];
    syn_window[..4].copy_from_slice(&syn_lanes);
    syn_taps[..4].fill(1.0_f32);

    let [l0, l1, l2, l3] = syn_lanes;
    let sse2_from_helper = reduce4_sse2(syn_lanes);
    let sse2_from_dot32 = dot32_sse2_4lane(&syn_window, &syn_taps);
    assert_eq!(sse2_from_helper.to_bits(), 0x3400_0000);
    assert_eq!(sse2_from_dot32.to_bits(), 0x3400_0000);
    assert_eq!(((l0 + l1) + (l2 + l3)).to_bits(), 0x3380_0000);
    assert_eq!(((l0 + l2) + (l1 + l3)).to_bits(), 0x3380_0000);
    assert_eq!((((l0 + l1) + l2) + l3).to_bits(), 0);
}

#[test]
fn rotator_muladd_fma_vs_sse2_unfused_diverges_at_first_differing_energy_step() {
    // At t = 1 energy is already nonzero (0x3369f48c) with identical fused and
    // unfused cur (0x3369e019); t = 2 is the first step where combined FMA
    // contraction diverges from unfused SSE2 (5 ULP in band 1). This compact
    // witness checks combined contraction across the six addcmul sites rather
    // than separating first- and third-stage updates individually.
    let drive = SHORT4_SSE2_DRIVE_0_3_BITS.map(f32::from_bits);
    let weights = WEIGHT_0_3_BITS.map(f32::from_bits);
    let decay = f32::from_bits(BAND1_DECAY_BITS);
    let gain = f32::from_bits(BAND1_GAIN_BITS);
    let cosine = f32::from_bits(BAND1_COS_BITS);
    let negative_sine = f32::from_bits(BAND1_NSIN_BITS);

    let cur_unfused =
        rotator_band_cur_after_3_samples(&drive, decay, gain, cosine, negative_sine, &weights, false);
    let cur_fma =
        rotator_band_cur_after_3_samples(&drive, decay, gain, cosine, negative_sine, &weights, true);

    assert_eq!(cur_unfused.to_bits(), SHORT4_T2_BAND1_UNFUSED_SSE2_BITS);
    assert_eq!(cur_fma.to_bits(), SHORT4_T2_BAND1_FMA_BITS);
    assert_eq!(cur_unfused.to_bits() - cur_fma.to_bits(), 5);

    // Planted-mistake negative control: expecting unfused SSE2 output while
    // running FMA contraction fails immediately at sample t = 2.
    assert_ne!(cur_fma.to_bits(), SHORT4_T2_BAND1_UNFUSED_SSE2_BITS);
}

#[test]
fn filterbank_trig_table_isolates_exact_three_glibc_2_36_one_ulp_deviations() {
    let khz_to_rad = (std::f64::consts::TAU / 48_000.0_f64) as f32;
    assert_eq!(khz_to_rad.to_bits(), KHZ_TO_RAD_BITS);

    let mut angles = [0.0_f32; 128];
    let mut cos_f64 = [0.0_f32; 128];
    let mut nsin_f64 = [0.0_f32; 128];
    for i in 0..128 {
        let angle = FREQUENCIES_HZ[i + 1] * khz_to_rad;
        angles[i] = angle;
        cos_f64[i] = f64::from(angle).cos() as f32;
        nsin_f64[i] = -(f64::from(angle).sin() as f32);
    }

    assert_eq!(angles[46].to_bits(), BAND46_ANGLE_BITS);
    assert_eq!(nsin_f64[46].to_bits(), BAND46_NSIN_F64_BITS);
    assert_eq!(angles[80].to_bits(), BAND80_ANGLE_BITS);
    assert_eq!(nsin_f64[80].to_bits(), BAND80_NSIN_F64_BITS);
    assert_eq!(angles[123].to_bits(), BAND123_ANGLE_BITS);
    assert_eq!(cos_f64[123].to_bits(), BAND123_COS_F64_BITS);

    // Construct the pinned glibc 2.36 cosf/sinf table by applying the exact
    // 3 single-ULP deviations measured on gcc:14.2.0-bookworm (glibc 2.36).
    let mut cos_glibc = cos_f64;
    let mut nsin_glibc = nsin_f64;
    cos_glibc[123] = f32::from_bits(BAND123_COS_GLIBC_BITS);
    nsin_glibc[46] = f32::from_bits(BAND46_NSIN_GLIBC_BITS);
    nsin_glibc[80] = f32::from_bits(BAND80_NSIN_GLIBC_BITS);

    assert_eq!(BAND123_COS_GLIBC_BITS - BAND123_COS_F64_BITS, 1);
    assert_eq!(BAND46_NSIN_GLIBC_BITS - BAND46_NSIN_F64_BITS, 1);
    assert_eq!(BAND80_NSIN_F64_BITS - BAND80_NSIN_GLIBC_BITS, 1);
    assert_eq!(
        verify_trig_digests(&cos_f64, &nsin_f64, &cos_glibc, &nsin_glibc),
        Ok(())
    );

    // Verify binary64-rounded values are strictly closer to true cos/sin than
    // glibc 2.36's 1-ULP-shifted words on all three bands.
    let err_cos123_f64 = (f64::from(cos_f64[123]) - f64::from(angles[123]).cos()).abs();
    let err_cos123_glibc = (f64::from(cos_glibc[123]) - f64::from(angles[123]).cos()).abs();
    assert!(err_cos123_f64 < err_cos123_glibc);

    let err_nsin46_f64 = (f64::from(nsin_f64[46]) - (-f64::from(angles[46]).sin())).abs();
    let err_nsin46_glibc = (f64::from(nsin_glibc[46]) - (-f64::from(angles[46]).sin())).abs();
    assert!(err_nsin46_f64 < err_nsin46_glibc);

    let err_nsin80_f64 = (f64::from(nsin_f64[80]) - (-f64::from(angles[80]).sin())).abs();
    let err_nsin80_glibc = (f64::from(nsin_glibc[80]) - (-f64::from(angles[80]).sin())).abs();
    assert!(err_nsin80_f64 < err_nsin80_glibc);

    // Planted-mistake negative controls: omitting any of the three 1-ULP glibc
    // deviations or perturbing a clean band breaks the pinned table digests.
    let mut missing_band123 = cos_glibc;
    missing_band123[123] = cos_f64[123];
    assert!(verify_trig_digests(&cos_f64, &nsin_f64, &missing_band123, &nsin_glibc).is_err());

    let mut perturbed_clean_band = cos_f64;
    perturbed_clean_band[0] = f32::from_bits(cos_f64[0].to_bits() + 1);
    assert!(verify_trig_digests(&perturbed_clean_band, &nsin_f64, &cos_glibc, &nsin_glibc).is_err());
}

#[test]
fn recorded_same_path_witnesses_quantize_in_steps_of_two_to_the_minus_24() {
    for (label, torch_bits, cpp_bits, expected_steps) in RECORDED_SAME_PATH_WITNESSES {
        assert_eq!(
            verify_same_path_witness(label, torch_bits, cpp_bits, expected_steps),
            Ok(()),
            "{label} failed same-path witness validation"
        );
    }

    // Planted-mistake negative control 1 (bound check): short_8 with cpp shifted
    // to 5 steps of 2^-24 (0x3ac7_9200 - 0x3ac7_8800 = 0x0a00 = 5 * 2^-24) must
    // be rejected by the <= 4 * 2^-24 bound check even when expected_steps = 5.
    let bound_err = verify_same_path_witness("short_8_5steps", 0x3ac7_8800, 0x3ac7_9200, 5)
        .expect_err("5-step witness must fail the 4 * 2^-24 bound check");
    assert!(
        bound_err.contains("exceeds 4 * 2^-24 bound"),
        "unexpected bound error: {bound_err}"
    );

    // Planted-mistake negative control 2 (quantization check): short_8 with cpp
    // shifted by 1 ULP at 2^-10 (0x3ac7_8a01, diff = 2^-24 + 2^-33) stays inside
    // the 4 * 2^-24 bound yet must fail exact 2^-24 quantization.
    let quant_err = verify_same_path_witness("short_8_nonquantum", 0x3ac7_8800, 0x3ac7_8a01, 1)
        .expect_err("non-quantum 2^-24 + 2^-33 witness must fail quantization check");
    assert!(
        quant_err.contains("quantization mismatch"),
        "unexpected quantization error: {quant_err}"
    );

    // Planted-mistake negative control 3 (step-count check): short_8 with the
    // wrong integer step count must also be rejected.
    let step_err = verify_same_path_witness("short_8_wrong_steps", 0x3ac7_8800, 0x3ac7_8a00, 2)
        .expect_err("mismatched integer step count must fail quantization check");
    assert!(
        step_err.contains("quantization mismatch"),
        "unexpected step-count error: {step_err}"
    );
}

#[derive(serde::Deserialize)]
struct FiveSteps {
    estimate_runs: String,
    waveform_sha256: [String; 2],
    google: Scored,
    torch: Scored,
}

#[derive(serde::Deserialize)]
struct Scored {
    distance: String,
    frames: [String; 2],
}

fn word(hex: &str) -> f32 {
    f32::from_bits(u32::from_str_radix(hex, 16).unwrap())
}

/// Google's similarity for one frame against one frame, with correctly rounded powers.
fn one_frame_distance(frames: &[String; 2]) -> f32 {
    fn mean(value: &dyn Fn(usize) -> f32) -> [f32; 128] {
        let mut prefix = [0.0_f32; 128];
        let mut sum = 0.0;
        for (k, slot) in prefix.iter_mut().enumerate() {
            sum += value(k);
            *slot = sum;
        }
        let window = |k: usize| if k < 5 { prefix[k] } else { prefix[k] - prefix[k - 5] };
        std::array::from_fn(|k| window(k) * 0.2)
    }
    let power = |x: f32, p: f32| f64::from(x).powf(f64::from(p)) as f32;
    let [a, b] = frames.each_ref().map(|hex| {
        assert_eq!(hex.len(), 128 * 8);
        std::array::from_fn::<f32, 128, _>(|k| word(&hex[8 * k..8 * k + 8]))
    });
    let (u, v) = (mean(&|k| a[k]), mean(&|k| b[k]));
    let da = |k: usize| a[k] - u[k];
    let db = |k: usize| b[k] - v[k];
    let (var_a, var_b) = (mean(&|k| da(k) * da(k)), mean(&|k| db(k) * db(k)));
    let covariance = mean(&|k| da(k) * db(k));
    let (c1, c3) = (26.426389124321354_f32, 1.9522719384622791_f32);
    let mut sum = 0.0_f64;
    for k in 0..128 {
        let intensity = (2.0 * (u[k] * v[k]).sqrt() + c1) / (u[k].abs() + v[k].abs() + c1);
        let structure = (covariance[k] + c3) / (var_a[k].sqrt() * var_b[k].sqrt() + c3);
        sum += f64::from(power(intensity, INTENSITY_POWER))
            * f64::from(power(structure.max(0.6325126087671703), STRUCTURE_POWER));
    }
    1.0 - (sum / 128.0) as f32
}

/// https://github.com/turian/verifyzimtohrli/issues/518
#[test]
fn recorded_frames_reproduce_the_five_step_score_difference() {
    let case: FiveSteps =
        serde_json::from_str(include_str!("../fixtures/alignment/five-steps.json")).unwrap();
    // The reference is all ones. The estimate alternates between +1 and -1 in these runs.
    let estimate: Vec<f32> = case
        .estimate_runs
        .bytes()
        .enumerate()
        .flat_map(|(i, run)| {
            std::iter::repeat_n(if i % 2 == 0 { 1.0 } else { -1.0 }, usize::from(run - b'0'))
        })
        .collect();
    assert_eq!(sha256_f32_le(&[1.0; 271]), case.waveform_sha256[0]);
    assert_eq!(sha256_f32_le(&estimate), case.waveform_sha256[1]);

    // Each clip is one frame, so the only path is (0, 0). The same similarity code gives
    // both scores, so the whole difference is already in the frames.
    let [google, torch] = [&case.google, &case.torch].map(|scored| {
        let distance = one_frame_distance(&scored.frames);
        assert_eq!(distance.to_bits(), word(&scored.distance).to_bits());
        distance
    });
    assert_eq!((google - torch) / QUANTUM_2_MINUS_24, 5.0);

    // Planted mistake: with Google's estimate frame, PyTorch's score is not reproduced.
    let mixed = [case.torch.frames[0].clone(), case.google.frames[1].clone()];
    assert_ne!(one_frame_distance(&mixed).to_bits(), torch.to_bits());
}

const INTENSITY_POWER: f32 = 1.0500187278772866;
const STRUCTURE_POWER: f32 = 0.25808223975919764;

/// PyTorch returns the correctly rounded word on these inputs. glibc's `logf` and
/// Highway's `Pow` return its neighbor.
#[test]
fn glibc_logf_and_highway_pow_miss_the_rounded_word_by_one_step() {
    let ln = |x: f64| x.ln();
    let intensity = |x: f64| x.powf(f64::from(INTENSITY_POWER));
    let structure = |x: f64| x.powf(f64::from(STRUCTURE_POWER));
    let witnesses: [(&dyn Fn(f64) -> f64, u32, u32, u32); 3] = [
        (&ln, 0x4938_4ddf, 0x4158_8cb6, 0x4158_8cb7),
        (&intensity, 0x3f4a_fa9e, 0x3f48_a2eb, 0x3f48_a2ea),
        (&structure, 0x3eec_494c, 0x3f51_af6b, 0x3f51_af6c),
    ];
    for (function, input, torch, google) in witnesses {
        let exact = function(f64::from(f32::from_bits(input)));
        let error = |bits: u32| (f64::from(f32::from_bits(bits)) - exact).abs();
        assert_eq!((exact as f32).to_bits(), torch);
        assert_eq!(torch.abs_diff(google), 1);
        // Planted mistake: Google's word is not the closest one.
        assert!(error(google) > error(torch));
    }
}
