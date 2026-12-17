//! Binary32 NSIM and stereo RMS square-root claim and planted-mistake controls.
//!
//! Authority: pinned `google/zimtohrli` (`bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94`,
//! `cpp/zimt/zimtohrli.h:483-489` and `cpp/zimt/zimtohrli.cc`), built in the
//! pinned reference image (`adapters/reference/pins.json`: `gcc:14.2.0-bookworm`,
//! glibc 2.36, `-O3 -march=x86-64 -ffp-contract=off -DHWY_COMPILE_ONLY_STATIC`).
//!
//! Companion claim for https://github.com/turian/torchzimtohrli/issues/304.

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
