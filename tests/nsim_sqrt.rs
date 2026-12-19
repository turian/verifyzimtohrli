//! Binary32 NSIM and stereo RMS square-root claims and planted-mistake controls.
//!
//! Authority: pinned `google/zimtohrli` (`bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94`,
//! `cpp/zimt/zimtohrli.h:483-489` and `cpp/zimt/zimtohrli.cc`), built in the
//! pinned reference image (`adapters/reference/pins.json`: `gcc:14.2.0-bookworm`,
//! glibc 2.36, `-O3 -march=x86-64 -ffp-contract=off -DHWY_COMPILE_ONLY_STATIC`).
//!
//! Companion claims for https://github.com/turian/torchzimtohrli/issues/304 and
//! https://github.com/turian/verifyzimtohrli/issues/417.

use verifyzimtohrli::alignment::{align, nsim};

const C1: f32 = 26.426389124321354_f32;
const C3: f32 = 1.9522719384622791_f32;
const INTENSITY_POWER: f32 = 1.0500187278772866_f32;
const STRUCTURE_POWER: f32 = 0.25808223975919764_f32;
const STRUCTURE_FLOOR: f32 = 0.6325126087671703_f32;

// Witness 1: 1x2 spectrogram NSIM (step_window = 1, channel_window = 1).
// With exact IEEE sqrt(0x421e40f1) = 0x40c9473d, cell (0, 0) intensity is
// 0x3f800001 and NSIM is 0x3f7f376c (matching pinned Google C++ bca3c9cd SSE2).
// Perturbing sqrt down by 1 ULP to 0x40c9473c (CPU MKL-VML) shifts cell (0, 0)
// intensity to 0x3f800000. On cell (0, 1), pinned glibc powf yields 0x3f7e6ed5
// (making the half-way average round to even 0x3f7f376a, a 2-ULP shift), while
// PyTorch CPU powf yields 0x3f7e6ed6 (making the exact average 0x3f7f376b, a
// 1-ULP shift). Both agree on 0x3f7f376c when sqrt is IEEE-rounded and both
// fail the claim check under the 1-ULP sqrt drift.
const NSIM_LA_BITS: [u32; 2] = [0x40c9_472e, 0x3f80_0000];
const NSIM_LB_BITS: [u32; 2] = [0x40c9_474b, 0x4000_0000];
const NSIM_PROD0_BITS: u32 = 0x421e_40f1;
const NSIM_SQRT0_IEEE_BITS: u32 = 0x40c9_473d;
const NSIM_SQRT0_DRIFT_BITS: u32 = 0x40c9_473c;
const NSIM_INTENSITY0_IEEE_BITS: u32 = 0x3f80_0001;
const NSIM_INTENSITY0_DRIFT_BITS: u32 = 0x3f80_0000;
const NSIM_INTENSITY1_GLIBC_BITS: u32 = 0x3f7e_6ed5;
const NSIM_INTENSITY1_PYTORCH_BITS: u32 = 0x3f7e_6ed6;
const PINNED_NSIM_SIM_BITS: u32 = 0x3f7f_376c;
const DRIFTED_NSIM_SIM_GLIBC_BITS: u32 = 0x3f7f_376a;
const DRIFTED_NSIM_SIM_PYTORCH_BITS: u32 = 0x3f7f_376b;

// Witness 2: NSIM structure term at identical variance (cov = var_a = var_b).
const VAR_WITNESS_BITS: u32 = 0x4100_0006;
const VAR_SQRT_IEEE_BITS: u32 = 0x4035_04f7;
const VAR_SQRT_DRIFT_BITS: u32 = 0x4035_04f8;
const PINNED_STRUCTURE_BASE_BITS: u32 = 0x3f80_0002;
const DRIFTED_STRUCTURE_BASE_BITS: u32 = 0x3f80_0000;
const PINNED_STRUCTURE_BITS: u32 = 0x3f80_0001;
const DRIFTED_STRUCTURE_BITS: u32 = 0x3f80_0000;

// Witness 3: stereo RMS channel reduction pair.
const RMS_PAIR_BITS: [u32; 2] = [0x3e00_0002, 0x3e80_0000];
const RMS_MEAN_SQUARE_BITS: u32 = 0x3d20_0001;
const PINNED_RMS_BITS: u32 = 0x3e4a_62c2;
const DRIFTED_RMS_BITS: u32 = 0x3e4a_62c3;

// Witness 4: Nonzero binary32 NSIM self-distance on identical supplied spectrograms
// (https://github.com/turian/verifyzimtohrli/issues/417).
// For x = 11589/512 = 22.634765625 (0x41b51400), a = [[x], [x]], path = [(0, 0), (1, 1)]:
// fl(sqrt(var) * sqrt(var)) = 0x4280154b exceeds var = 0x4280154a by +1 ULP, making
// structure_base = 0x3f7ffffe (1 - 2^-23), structure = 0x3f7fffff (1 - 2^-24, sitting
// 0.01616 ULP below the binary32 midpoint 1 - 2^-25), and distance = 0x33800000 = 2^-24 > 0.
// Bidirectionally measured at 0 ULP across pinned Google C++ bca3c9cd SSE2
// (Zimtohrli::Distance, DistanceWithoutDtw, NSIM), torchzimtohrli==0.9.3 (CPU & NVIDIA L4
// CUDA), and verifyzimtohrli::alignment::nsim on both 2x1 and 2x128 tiled spectrograms.
const SELF_DIST_X: f32 = 11589.0_f32 / 512.0_f32;
const SELF_DIST_X_BITS: u32 = 0x41b5_1400;
const SELF_DIST_MEAN0_BITS: u32 = 0x4135_1400;
const SELF_DIST_MEAN1_BITS: u32 = 0x41b5_1400;
const SELF_DIST_VAR_BITS: u32 = 0x4280_154a;
const SELF_DIST_SQRT_BITS: u32 = 0x4100_0aa5;
const SELF_DIST_SQRT_DRIFT_DOWN_BITS: u32 = 0x4100_0aa4;
const SELF_DIST_SQRT_SQ_BITS: u32 = 0x4280_154b;
const SELF_DIST_SQRT_DRIFT_SQ_BITS: u32 = 0x4280_1549;
const SELF_DIST_COV_PLUS_C3_BITS: u32 = 0x4283_fcda;
const SELF_DIST_DENOM_BITS: u32 = 0x4283_fcdb;
const SELF_DIST_STRUCTURE_BASE_BITS: u32 = 0x3f7f_fffe;
const SELF_DIST_STRUCTURE_BITS: u32 = 0x3f7f_ffff;
const SELF_DIST_INTENSITY_BITS: u32 = 0x3f80_0000;
const SELF_DIST_SIM_BITS: u32 = 0x3f7f_ffff;
const SELF_DIST_DISTANCE_BITS: u32 = 0x3380_0000;

// Measured cell (1, 127) on 2x128 tiled [[x]*128, [x]*128] under WindowMean float32
// prefix-sum rounding (identical across pinned Google C++ bca3c9cd SSE2 and
// torchzimtohrli==0.9.3 CPU & CUDA L4, where 222/256 cells hit structure = 0x3f7fffff,
// 34/256 hit 0x3f800000, and 0/256 exceed 1.0, giving Distance(a, a) = 0x33800000).
const SELF_DIST_2X128_PREFIX_LAST_VAR_BITS: u32 = 0x4280_1580;
const SELF_DIST_2X128_PREFIX_LAST_SQRT_BITS: u32 = 0x4100_0ac0;
const SELF_DIST_2X128_PREFIX_LAST_SQRT_SQ_BITS: u32 = 0x4280_1581;
const SELF_DIST_2X128_PREFIX_LAST_COV_C3_BITS: u32 = 0x4283_fd10;
const SELF_DIST_2X128_PREFIX_LAST_DENOM_BITS: u32 = 0x4283_fd11;

// Pinned binary32 powf(..., STRUCTURE_POWER) neighborhood around 1.0, measured bit-identical
// across pinned Google C++ bca3c9cd Highway SSE2 hn::Pow, glibc 2.36 std::powf, binary64
// pow, and torchzimtohrli==0.9.3 CPU & NVIDIA L4 CUDA.
const PINNED_STRUCTURE_POW_TABLE: [(u32, u32); 10] = [
    (0x3f7f_fff0, 0x3f7f_fffc),
    (0x3f7f_fff8, 0x3f7f_fffe),
    (0x3f7f_fffc, 0x3f7f_ffff),
    (0x3f7f_fffd, 0x3f7f_ffff),
    (0x3f7f_fffe, 0x3f7f_ffff),
    (0x3f7f_ffff, 0x3f80_0000),
    (0x3f80_0000, 0x3f80_0000),
    (0x3f80_0001, 0x3f80_0000),
    (0x3f80_0002, 0x3f80_0001),
    (0x3f80_0003, 0x3f80_0001),
];

fn sqrt_f64_to_f32(x: f32) -> f32 {
    f64::from(x).sqrt() as f32
}

fn nsim_1x2_window1(sqrt_fn: impl Fn(f32) -> f32) -> ([f32; 2], f32) {
    let mut sum = 0.0_f64;
    let mut intensities = [0.0_f32; 2];
    for k in 0..2 {
        let a = f32::from_bits(NSIM_LA_BITS[k]);
        let b = f32::from_bits(NSIM_LB_BITS[k]);
        // With step_window = 1 and channel_window = 1, mean = sample and
        // variance = covariance = 0, so structure_base = structure = 1.
        let numerator = 2.0_f32 * sqrt_fn(a * b) + C1;
        let denominator = a.abs() + b.abs() + C1;
        let intensity = (numerator / denominator).powf(INTENSITY_POWER);
        intensities[k] = intensity;
        sum += f64::from(intensity) * 1.0_f64;
    }
    let sim = ((sum / 2.0_f64) as f32).clamp(0.0_f32, 1.0_f32);
    (intensities, sim)
}

fn structure_identical_var(var: f32, sqrt_fn: impl Fn(f32) -> f32) -> (f32, f32) {
    let root = sqrt_fn(var);
    let structure_base = (var + C3) / (root * root + C3);
    let structure = structure_base.max(STRUCTURE_FLOOR).powf(STRUCTURE_POWER);
    (structure_base, structure)
}

fn rms_pair(pair: [f32; 2], sqrt_fn: impl Fn(f32) -> f32) -> (f32, f32) {
    let mean_square = (pair[0] * pair[0] + pair[1] * pair[1]) * 0.5_f32;
    (mean_square, sqrt_fn(mean_square))
}

fn verify_witness_words(
    nsim_sim: f32,
    structure_base: f32,
    structure: f32,
    rms: f32,
) -> Result<(), String> {
    if nsim_sim.to_bits() != PINNED_NSIM_SIM_BITS {
        return Err(format!(
            "nsim similarity mismatch: expected 0x{PINNED_NSIM_SIM_BITS:08x}, observed 0x{:08x}",
            nsim_sim.to_bits()
        ));
    }
    if structure_base.to_bits() != PINNED_STRUCTURE_BASE_BITS {
        return Err(format!(
            "structure_base mismatch: expected 0x{PINNED_STRUCTURE_BASE_BITS:08x}, observed 0x{:08x}",
            structure_base.to_bits()
        ));
    }
    if structure.to_bits() != PINNED_STRUCTURE_BITS {
        return Err(format!(
            "structure mismatch: expected 0x{PINNED_STRUCTURE_BITS:08x}, observed 0x{:08x}",
            structure.to_bits()
        ));
    }
    if rms.to_bits() != PINNED_RMS_BITS {
        return Err(format!(
            "rms mismatch: expected 0x{PINNED_RMS_BITS:08x}, observed 0x{:08x}",
            rms.to_bits()
        ));
    }
    Ok(())
}

#[test]
fn binary64_rounded_sqrt_matches_ieee_nsim_and_rms_and_rejects_one_ulp_drift() {
    // IEEE-754 binary64 sqrt rounded to binary32 has no double-rounding error
    // for binary32 inputs, so it agrees bit-for-bit with IEEE f32::sqrt.
    for bits in [NSIM_PROD0_BITS, VAR_WITNESS_BITS, RMS_MEAN_SQUARE_BITS] {
        let x = f32::from_bits(bits);
        assert_eq!(sqrt_f64_to_f32(x).to_bits(), x.sqrt().to_bits());
    }
    for i in 0_u32..10_000 {
        let a = f32::from_bits(0x3e00_0000 + i);
        let b = f32::from_bits(0x3e80_0000);
        let ms = (a * a + b * b) * 0.5_f32;
        assert_eq!(sqrt_f64_to_f32(ms).to_bits(), ms.sqrt().to_bits());
    }

    // 1. Direct 1x2 NSIM witness against pinned Google C++ bca3c9cd SSE2.
    let prod0 = f32::from_bits(NSIM_LA_BITS[0]) * f32::from_bits(NSIM_LB_BITS[0]);
    assert_eq!(prod0.to_bits(), NSIM_PROD0_BITS);
    assert_eq!(prod0.sqrt().to_bits(), NSIM_SQRT0_IEEE_BITS);
    let (intensities_ieee, sim_ieee) = nsim_1x2_window1(f32::sqrt);
    let (intensities_f64, sim_f64) = nsim_1x2_window1(sqrt_f64_to_f32);
    assert_eq!(intensities_ieee[0].to_bits(), NSIM_INTENSITY0_IEEE_BITS);
    assert!(matches!(
        intensities_ieee[1].to_bits(),
        NSIM_INTENSITY1_GLIBC_BITS | NSIM_INTENSITY1_PYTORCH_BITS
    ));
    assert_eq!(sim_ieee.to_bits(), PINNED_NSIM_SIM_BITS);
    assert_eq!(intensities_f64[0].to_bits(), intensities_ieee[0].to_bits());
    assert_eq!(intensities_f64[1].to_bits(), intensities_ieee[1].to_bits());
    assert_eq!(sim_f64.to_bits(), sim_ieee.to_bits());

    // 2. Structure variance witness at var = 0x41000006.
    let var = f32::from_bits(VAR_WITNESS_BITS);
    assert_eq!(var.sqrt().to_bits(), VAR_SQRT_IEEE_BITS);
    let (sb_ieee, st_ieee) = structure_identical_var(var, f32::sqrt);
    let (sb_f64, st_f64) = structure_identical_var(var, sqrt_f64_to_f32);
    assert_eq!(sb_ieee.to_bits(), PINNED_STRUCTURE_BASE_BITS);
    assert_eq!(st_ieee.to_bits(), PINNED_STRUCTURE_BITS);
    assert_eq!(sb_f64.to_bits(), sb_ieee.to_bits());
    assert_eq!(st_f64.to_bits(), st_ieee.to_bits());

    // 3. Stereo RMS witness at [0x3e000002, 0x3e800000].
    let pair = [
        f32::from_bits(RMS_PAIR_BITS[0]),
        f32::from_bits(RMS_PAIR_BITS[1]),
    ];
    let (ms, rms_ieee) = rms_pair(pair, f32::sqrt);
    let (_, rms_f64) = rms_pair(pair, sqrt_f64_to_f32);
    assert_eq!(ms.to_bits(), RMS_MEAN_SQUARE_BITS);
    assert_eq!(rms_ieee.to_bits(), PINNED_RMS_BITS);
    assert_eq!(rms_f64.to_bits(), rms_ieee.to_bits());

    assert_eq!(verify_witness_words(sim_f64, sb_f64, st_f64, rms_f64), Ok(()));

    // Planted-mistake negative controls matching CPU MKL-VML 1-ULP sqrt drift:
    // - NSIM prod0 sqrt shifted down by 1 ULP (0x40c9473d -> 0x40c9473c)
    // - Variance sqrt shifted up by 1 ULP (0x403504f7 -> 0x403504f8)
    // - RMS mean-square sqrt shifted up by 1 ULP (0x3e4a62c2 -> 0x3e4a62c3)
    let perturbed_sqrt = |x: f32| match x.to_bits() {
        NSIM_PROD0_BITS => f32::from_bits(NSIM_SQRT0_DRIFT_BITS),
        VAR_WITNESS_BITS => f32::from_bits(VAR_SQRT_DRIFT_BITS),
        RMS_MEAN_SQUARE_BITS => f32::from_bits(DRIFTED_RMS_BITS),
        _ => sqrt_f64_to_f32(x),
    };

    let (intensities_bad, sim_bad) = nsim_1x2_window1(perturbed_sqrt);
    assert_eq!(intensities_bad[0].to_bits(), NSIM_INTENSITY0_DRIFT_BITS);
    let expected_drifted_sim = if intensities_bad[1].to_bits() == NSIM_INTENSITY1_GLIBC_BITS {
        DRIFTED_NSIM_SIM_GLIBC_BITS
    } else {
        DRIFTED_NSIM_SIM_PYTORCH_BITS
    };
    assert_eq!(sim_bad.to_bits(), expected_drifted_sim);
    assert!(verify_witness_words(sim_bad, sb_f64, st_f64, rms_f64).is_err());

    // Also explicitly verify the exact PyTorch MKL-VML drifted word (0x3f7f376b)
    // is rejected by the claim verifier.
    let sim_pytorch_drifted =
        ((f64::from(f32::from_bits(NSIM_INTENSITY0_DRIFT_BITS))
            + f64::from(f32::from_bits(NSIM_INTENSITY1_PYTORCH_BITS)))
            / 2.0_f64) as f32;
    assert_eq!(sim_pytorch_drifted.to_bits(), DRIFTED_NSIM_SIM_PYTORCH_BITS);
    assert!(verify_witness_words(sim_pytorch_drifted, sb_f64, st_f64, rms_f64).is_err());

    let (sb_bad, st_bad) = structure_identical_var(var, perturbed_sqrt);
    assert_eq!(sb_bad.to_bits(), DRIFTED_STRUCTURE_BASE_BITS);
    assert_eq!(PINNED_STRUCTURE_BASE_BITS - sb_bad.to_bits(), 2);
    assert_eq!(st_bad.to_bits(), DRIFTED_STRUCTURE_BITS);
    assert_eq!(PINNED_STRUCTURE_BITS - st_bad.to_bits(), 1);
    assert!(verify_witness_words(sim_f64, sb_bad, st_f64, rms_f64).is_err());
    assert!(verify_witness_words(sim_f64, sb_f64, st_bad, rms_f64).is_err());

    let (_, rms_bad) = rms_pair(pair, perturbed_sqrt);
    assert_eq!(rms_bad.to_bits(), DRIFTED_RMS_BITS);
    assert_eq!(rms_bad.to_bits() - PINNED_RMS_BITS, 1);
    assert!(verify_witness_words(sim_f64, sb_f64, st_f64, rms_bad).is_err());

    // Restoring exact binary64-rounded sqrt recovers every pinned word.
    let (_, sim_restored) = nsim_1x2_window1(sqrt_f64_to_f32);
    let (sb_restored, st_restored) = structure_identical_var(var, sqrt_f64_to_f32);
    let (_, rms_restored) = rms_pair(pair, sqrt_f64_to_f32);
    assert_eq!(
        verify_witness_words(sim_restored, sb_restored, st_restored, rms_restored),
        Ok(())
    );
}

fn verify_self_distance_witness(
    structure_base: f32,
    structure: f32,
    distance: f32,
) -> Result<(), String> {
    if structure_base.to_bits() != SELF_DIST_STRUCTURE_BASE_BITS {
        return Err(format!(
            "self-distance structure_base mismatch: expected 0x{SELF_DIST_STRUCTURE_BASE_BITS:08x}, observed 0x{:08x}",
            structure_base.to_bits()
        ));
    }
    if structure.to_bits() != SELF_DIST_STRUCTURE_BITS {
        return Err(format!(
            "self-distance structure mismatch: expected 0x{SELF_DIST_STRUCTURE_BITS:08x}, observed 0x{:08x}",
            structure.to_bits()
        ));
    }
    if distance.to_bits() != SELF_DIST_DISTANCE_BITS {
        return Err(format!(
            "self-distance mismatch: expected 0x{SELF_DIST_DISTANCE_BITS:08x}, observed 0x{:08x}",
            distance.to_bits()
        ));
    }
    Ok(())
}

#[test]
fn identical_supplied_spectrogram_produces_nonzero_binary32_nsim_self_distance() {
    assert_eq!(SELF_DIST_X.to_bits(), SELF_DIST_X_BITS);

    // 1. Minimal 2x1 supplied-feature witness through verifyzimtohrli::alignment::{align, nsim}.
    let a = [vec![SELF_DIST_X], vec![SELF_DIST_X]];
    let trace = align(&a, &a).unwrap();
    assert_eq!(trace.path, [(0, 0), (1, 1)]);
    let score = nsim(&a, &a, &trace.path).unwrap();
    assert_eq!(score.shape, [2, 1]);
    assert_eq!(score.window, [2, 1]);
    assert_eq!(score.cells.len(), 2);

    let expected_means = [SELF_DIST_MEAN0_BITS, SELF_DIST_MEAN1_BITS];
    for (cell, expected_mean) in score.cells.iter().zip(expected_means) {
        assert_eq!(cell.mean[0].to_bits(), expected_mean);
        assert_eq!(cell.mean[1].to_bits(), expected_mean);
        assert_eq!(cell.variance[0].to_bits(), SELF_DIST_VAR_BITS);
        assert_eq!(cell.variance[1].to_bits(), SELF_DIST_VAR_BITS);
        assert_eq!(cell.covariance.to_bits(), SELF_DIST_VAR_BITS);
        let root = cell.variance[0].sqrt();
        assert_eq!(root.to_bits(), SELF_DIST_SQRT_BITS);
        assert_eq!(sqrt_f64_to_f32(cell.variance[0]).to_bits(), SELF_DIST_SQRT_BITS);
        assert_eq!((root * root).to_bits(), SELF_DIST_SQRT_SQ_BITS);
        assert_eq!((cell.covariance + C3).to_bits(), SELF_DIST_COV_PLUS_C3_BITS);
        assert_eq!(cell.structure_denominator.to_bits(), SELF_DIST_DENOM_BITS);
        assert_eq!(cell.structure_base.to_bits(), SELF_DIST_STRUCTURE_BASE_BITS);
        assert_eq!(cell.structure.to_bits(), SELF_DIST_STRUCTURE_BITS);
        assert_eq!(cell.intensity.to_bits(), SELF_DIST_INTENSITY_BITS);
    }
    assert_eq!(score.similarity.to_bits(), SELF_DIST_SIM_BITS);
    assert_eq!(score.distance.to_bits(), SELF_DIST_DISTANCE_BITS);
    assert_eq!(score.distance, 2.0_f32.powi(-24));
    assert!(score.distance > 0.0);
    assert_eq!(
        verify_self_distance_witness(
            score.cells[0].structure_base,
            score.cells[0].structure,
            score.distance,
        ),
        Ok(())
    );

    // 2. Tiled 2x128 supplied-feature witness matching Zimtohrli's exact 128-band width.
    let a128 = [vec![SELF_DIST_X; 128], vec![SELF_DIST_X; 128]];
    let trace128 = align(&a128, &a128).unwrap();
    assert_eq!(trace128.path, [(0, 0), (1, 1)]);
    let score128 = nsim(&a128, &a128, &trace128.path).unwrap();
    assert_eq!(score128.shape, [2, 128]);
    assert_eq!(score128.window, [2, 5]);
    assert_eq!(score128.similarity.to_bits(), SELF_DIST_SIM_BITS);
    assert_eq!(score128.distance.to_bits(), SELF_DIST_DISTANCE_BITS);
    assert_eq!(score128.cells.iter().filter(|c| c.structure > 1.0).count(), 0);
    // Because WindowMean runs twice (for mean and then for variance), the 5-channel causal
    // window has an 8-column transient edge (k < 8). In direct active-window summation, all
    // 240 steady-state interior cells (k >= 8) evaluate to variance 0x4280154a -> structure
    // 0x3f7fffff, and 2 edge cells also drop below 1.0, giving exactly 242/256 cells < 1.0,
    // 14/256 == 1.0, and 0/256 > 1.0 (while prefix-sum WindowMean in pinned Google C++
    // bca3c9cd and torchzimtohrli==0.9.3 yields 222/256 cells < 1.0, 34/256 == 1.0, 0 > 1.0,
    // and identical Distance(a, a) = 0x33800000).
    let lt_count = score128.cells.iter().filter(|c| c.structure < 1.0).count();
    let eq_count = score128.cells.iter().filter(|c| c.structure == 1.0).count();
    assert_eq!(lt_count, 242);
    assert_eq!(eq_count, 14);
    for t in 0..2 {
        for k in 8..128 {
            let cell = &score128.cells[t * 128 + k];
            assert_eq!(cell.variance[0].to_bits(), SELF_DIST_VAR_BITS);
            assert_eq!(cell.structure_base.to_bits(), SELF_DIST_STRUCTURE_BASE_BITS);
            assert_eq!(cell.structure.to_bits(), SELF_DIST_STRUCTURE_BITS);
        }
    }

    // Also lock the exact cell (1, 127) operand chain measured under WindowMean prefix-sum
    // rounding on pinned Google C++ bca3c9cd SSE2 and torchzimtohrli==0.9.3 CPU & CUDA L4.
    let prefix_var = f32::from_bits(SELF_DIST_2X128_PREFIX_LAST_VAR_BITS);
    let prefix_root = prefix_var.sqrt();
    assert_eq!(prefix_root.to_bits(), SELF_DIST_2X128_PREFIX_LAST_SQRT_BITS);
    assert_eq!(
        (prefix_root * prefix_root).to_bits(),
        SELF_DIST_2X128_PREFIX_LAST_SQRT_SQ_BITS
    );
    assert_eq!(
        (prefix_var + C3).to_bits(),
        SELF_DIST_2X128_PREFIX_LAST_COV_C3_BITS
    );
    assert_eq!(
        (prefix_root * prefix_root + C3).to_bits(),
        SELF_DIST_2X128_PREFIX_LAST_DENOM_BITS
    );
    let (prefix_sb, prefix_st) = structure_identical_var(prefix_var, f32::sqrt);
    assert_eq!(prefix_sb.to_bits(), SELF_DIST_STRUCTURE_BASE_BITS);
    assert_eq!(prefix_st.to_bits(), SELF_DIST_STRUCTURE_BITS);

    // 3. Planted-mistake negative controls isolating fl(sqrt(v) * sqrt(v)) > v as the mechanism.
    let var = f32::from_bits(SELF_DIST_VAR_BITS);

    // Control A: replacing sqrt(v) * sqrt(v) with sqrt(v * v) eliminates the +1 ULP excess
    // and collapses self-distance to 0.0, which our claim verifier must reject.
    let denom_sqrt_of_sq = (var * var).sqrt() + C3;
    assert_eq!(denom_sqrt_of_sq.to_bits(), SELF_DIST_COV_PLUS_C3_BITS);
    let sb_sqrt_of_sq = (var + C3) / denom_sqrt_of_sq;
    let st_sqrt_of_sq = sb_sqrt_of_sq.max(STRUCTURE_FLOOR).powf(STRUCTURE_POWER);
    let dist_sqrt_of_sq = 1.0_f32 - st_sqrt_of_sq;
    assert_eq!(sb_sqrt_of_sq.to_bits(), 0x3f80_0000);
    assert_eq!(st_sqrt_of_sq.to_bits(), 0x3f80_0000);
    assert_eq!(dist_sqrt_of_sq.to_bits(), 0x0000_0000);
    assert!(verify_self_distance_witness(sb_sqrt_of_sq, st_sqrt_of_sq, dist_sqrt_of_sq).is_err());

    // Control B: clamping denom = cov + C3 (or evaluating exact variance in the denominator)
    // collapses self-distance to 0.0 and must be rejected.
    let sb_clamped = (var + C3) / (var + C3);
    let st_clamped = sb_clamped.max(STRUCTURE_FLOOR).powf(STRUCTURE_POWER);
    let dist_clamped = 1.0_f32 - st_clamped;
    assert_eq!(dist_clamped.to_bits(), 0x0000_0000);
    assert!(verify_self_distance_witness(sb_clamped, st_clamped, dist_clamped).is_err());

    // Control C: perturbing sqrt(var) down by 1 ULP (0x41000aa5 -> 0x41000aa4) flips the
    // rounding excess negative (sqrt * sqrt = 0x42801549 < var), pushing structure_base to
    // 0x3f800001 and structure back to 1.0 (distance = 0.0), which must be rejected.
    let drifted_root = f32::from_bits(SELF_DIST_SQRT_DRIFT_DOWN_BITS);
    assert_eq!((drifted_root * drifted_root).to_bits(), SELF_DIST_SQRT_DRIFT_SQ_BITS);
    let (sb_drifted, st_drifted) = structure_identical_var(var, |_| drifted_root);
    let dist_drifted = 1.0_f32 - st_drifted.clamp(0.0_f32, 1.0_f32);
    assert_eq!(sb_drifted.to_bits(), 0x3f80_0001);
    assert_eq!(st_drifted.to_bits(), 0x3f80_0000);
    assert_eq!(dist_drifted.to_bits(), 0x0000_0000);
    assert!(verify_self_distance_witness(sb_drifted, st_drifted, dist_drifted).is_err());

    // Restoring exact binary32 sqrt(v) * sqrt(v) + C3 recovers the pinned 0x33800000 witness.
    let (sb_restored, st_restored) = structure_identical_var(var, f32::sqrt);
    let dist_restored = 1.0_f32 - st_restored;
    assert_eq!(
        verify_self_distance_witness(sb_restored, st_restored, dist_restored),
        Ok(())
    );
}

#[test]
fn self_distance_pow_rounding_neighborhood_matches_pinned_implementations() {
    // Verify that Rust/libm f32::powf and binary64-rounded pow both agree bit-for-bit with
    // the pinned 10-word table measured identically on Google C++ bca3c9cd Highway SSE2
    // hn::Pow, glibc 2.36 std::powf, and torchzimtohrli==0.9.3 CPU & CUDA L4.
    for &(input_bits, expected_bits) in &PINNED_STRUCTURE_POW_TABLE {
        let base = f32::from_bits(input_bits);
        let pow_f32 = base.powf(STRUCTURE_POWER);
        let pow_f64 = f64::from(base).powf(f64::from(STRUCTURE_POWER)) as f32;
        assert_eq!(
            pow_f32.to_bits(),
            expected_bits,
            "f32::powf mismatch at 0x{input_bits:08x}: expected 0x{expected_bits:08x}, got 0x{:08x}",
            pow_f32.to_bits()
        );
        assert_eq!(
            pow_f64.to_bits(),
            expected_bits,
            "binary64 pow mismatch at 0x{input_bits:08x}: expected 0x{expected_bits:08x}, got 0x{:08x}",
            pow_f64.to_bits()
        );
    }

    // Confirm binary32 asymmetry around 1.0:
    // (1 - 2^-23)^P1 rounds down to 1 - 2^-24 (0.01616 ULP below midpoint 1 - 2^-25),
    // whereas (1 + 2^-23)^P1 rounds back to 1.0 because ulp(1.0) = 2^-23 = 2 * ulp(1.0 - eps).
    let exact_below = f64::from(f32::from_bits(SELF_DIST_STRUCTURE_BASE_BITS))
        .powf(f64::from(STRUCTURE_POWER));
    let midpoint_below = 1.0_f64 - 2.0_f64.powi(-25);
    assert!(exact_below < midpoint_below);
    let ulp_margin = (midpoint_below - exact_below) / 2.0_f64.powi(-24);
    assert!(
        (ulp_margin - 0.01616).abs() < 0.0005,
        "expected ~0.01616 ULP below midpoint, got {ulp_margin}"
    );

    // Planted-mistake negative control: a +1 ULP upward powf drift on 0x3f7ffffe -> 0x3f800000
    // masks the self-distance counterexample and must be rejected.
    let drifted_structure = f32::from_bits(0x3f80_0000);
    let drifted_distance = 1.0_f32 - drifted_structure;
    assert!(
        verify_self_distance_witness(
            f32::from_bits(SELF_DIST_STRUCTURE_BASE_BITS),
            drifted_structure,
            drifted_distance,
        )
        .is_err()
    );
}
