#![forbid(unsafe_code)]
//! Deterministic executable claim and planted-mistake negative controls for the
//! pinned approximate MOS logistic mapping in `cpp/zimt/mos.h`.
//!
//! Authority:
//! - Pinned `google/zimtohrli` `bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94`
//!   (`cpp/zimt/mos.h`: `mos_params = {1.000e+00, -6.799e-09, 6.487e+01}`,
//!   `sigmoid(x) = mos_params[0] / (mos_params[1] + std::exp(mos_params[2] * x))`,
//!   `zero_crossing_reciprocal = 1.0 / sigmoid(0)`,
//!   `MOSFromZimtohrli(d) = 1.0 + 4.0 * sigmoid(d) * zero_crossing_reciprocal`).
//! - Companion PyTorch mapping `torchzimtohrli::zimtohrli_to_mos`
//!   (`src/torchzimtohrli/functional.py`, tracked in
//!   https://github.com/turian/torchzimtohrli/issues/345).

const MOS_A_F32: f32 = 1.000e+00_f32;
const MOS_B_F32: f32 = -6.799e-09_f32;
const MOS_C_F32: f32 = 6.487e+01_f32;

const MOS_B_F64: f64 = -6.799e-9_f64;
const MOS_C_F64: f64 = 64.87_f64;

const ACTIVE_GRID: [f32; 14] = [
    0.0, 0.001, 0.002, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25,
];

// Extends past the binary32 exp(64.87 * d) overflow threshold (~1.368) to 100.0.
const TAIL_GRID: [f32; 6] = [0.5, 1.0, 1.37, 2.0, 10.0, 100.0];

fn sigmoid_cpp_f32(x: f32, a: f32, b: f32, c: f32) -> f32 {
    a / (b + (c * x).exp())
}

fn mos_from_zimtohrli_cpp_f32(d: f32, a: f32, b: f32, c: f32) -> f32 {
    let zcr = (1.0_f64 / f64::from(sigmoid_cpp_f32(0.0_f32, a, b, c))) as f32;
    (1.0_f64 + 4.0_f64 * f64::from(sigmoid_cpp_f32(d, a, b, c)) * f64::from(zcr)) as f32
}

fn mos_positive_exp_f64(d: f64, b: f64, c: f64) -> f64 {
    let s0 = 1.0_f64 / (b + 1.0_f64);
    let sd = 1.0_f64 / (b + (c * d).exp());
    1.0_f64 + 4.0_f64 * sd / s0
}

fn zimtohrli_to_mos_f64(d: f64, b: f64, c: f64) -> f64 {
    let exp_neg = (-c * d).exp();
    1.0_f64 + 4.0_f64 * ((1.0_f64 + b) * exp_neg) / (1.0_f64 + b * exp_neg)
}

fn zimtohrli_to_mos_f32(d: f32, b: f64, c: f64) -> f32 {
    zimtohrli_to_mos_f64(f64::from(d), b, c) as f32
}

fn check_mos_mapping(eval_f32: impl Fn(f32) -> f32) -> Result<(), String> {
    for zero in [0.0_f32, -0.0_f32] {
        let y = eval_f32(zero);
        if y.to_bits() != 5.0_f32.to_bits() {
            return Err(format!("expected exact 5.0 at d={zero:?}, got {y}"));
        }
    }

    let mut prev = f32::INFINITY;
    for d in ACTIVE_GRID {
        let y = eval_f32(d);
        if !y.is_finite() || !(1.0_f32..=5.0_f32).contains(&y) {
            return Err(format!("out-of-range MOS {y} at d={d}"));
        }
        if y >= prev {
            return Err(format!(
                "expected strict decrease across active grid at d={d}: {y} vs prev {prev}"
            ));
        }
        let cpp_ref = mos_from_zimtohrli_cpp_f32(d, MOS_A_F32, MOS_B_F32, MOS_C_F32);
        let diff = (y - cpp_ref).abs();
        if diff > 1e-6_f32 {
            return Err(format!(
                "float32 mismatch against cpp/zimt/mos.h at d={d}: got {y}, ref {cpp_ref}, diff {diff}"
            ));
        }
        prev = y;
    }

    for d in TAIL_GRID {
        let y = eval_f32(d);
        if !y.is_finite() || !(1.0_f32..=5.0_f32).contains(&y) || y > prev {
            return Err(format!("invalid tail MOS {y} at d={d} (prev {prev})"));
        }
        let cpp_ref = mos_from_zimtohrli_cpp_f32(d, MOS_A_F32, MOS_B_F32, MOS_C_F32);
        let diff = (y - cpp_ref).abs();
        if diff > 1e-6_f32 {
            return Err(format!(
                "float32 tail mismatch against cpp/zimt/mos.h at d={d}: got {y}, ref {cpp_ref}, diff {diff}"
            ));
        }
        prev = y;
    }

    for far in [1.0_f32, 100.0_f32] {
        let y = eval_f32(far);
        if y.to_bits() != 1.0_f32.to_bits() {
            return Err(format!("expected exact 1.0 saturation at d={far}, got {y}"));
        }
    }

    // Independent closed-form midpoint check: at d = ln(2) / c, exp(-c*d) = 0.5 -> MOS ~= 3.0.
    let half_d = (2.0_f64.ln() / MOS_C_F64) as f32;
    let half_y = eval_f32(half_d);
    if (half_y - 3.0_f32).abs() > 1e-5_f32 {
        return Err(format!(
            "expected midpoint MOS ~= 3.0 at d={half_d}, got {half_y}"
        ));
    }

    Ok(())
}

#[test]
fn mos_h_constants_agreement_bounds_and_planted_controls() {
    // Pin exact mos_params constants and document the binary32 zero-crossing absorption:
    // |-6.799e-9| < 2^-25, so (b + 1.0f) rounds to exact 1.0f in binary32, whereas f64 preserves b.
    assert_eq!(MOS_A_F32.to_bits(), 0x3f80_0000);
    assert_eq!((MOS_B_F32 + 1.0_f32).to_bits(), 1.0_f32.to_bits());
    assert_ne!(1.0_f64 + MOS_B_F64, 1.0_f64);
    assert_eq!(
        (1.0_f64 / f64::from(sigmoid_cpp_f32(0.0_f32, MOS_A_F32, MOS_B_F32, MOS_C_F32))) as f32,
        1.0_f32
    );

    // Algebraic equivalence between positive-exponent mos.h and overflow-safe negative-exponent form
    // across [0.0, 1.0] in binary64.
    for d in ACTIVE_GRID.into_iter().chain([0.5_f32, 1.0_f32]) {
        let d64 = f64::from(d);
        let pos = mos_positive_exp_f64(d64, MOS_B_F64, MOS_C_F64);
        let neg = zimtohrli_to_mos_f64(d64, MOS_B_F64, MOS_C_F64);
        assert!(
            (pos - neg).abs() < 1e-14,
            "algebraic mismatch at d={d}: pos={pos}, neg={neg}"
        );
    }

    // Both the overflow-safe torchzimtohrli formulation and direct cpp/zimt/mos.h pass.
    check_mos_mapping(|d| zimtohrli_to_mos_f32(d, MOS_B_F64, MOS_C_F64)).unwrap();
    check_mos_mapping(|d| mos_from_zimtohrli_cpp_f32(d, MOS_A_F32, MOS_B_F32, MOS_C_F32)).unwrap();

    // Planted-mistake negative controls: mutating sign, slope, offset, or scale must be rejected.
    assert!(
        check_mos_mapping(|d| zimtohrli_to_mos_f32(d, MOS_B_F64, -MOS_C_F64)).is_err(),
        "sign-flipped slope unexpectedly passed"
    );
    assert!(
        check_mos_mapping(|d| zimtohrli_to_mos_f32(d, MOS_B_F64, MOS_C_F64 * 1.001)).is_err(),
        "0.1% perturbed slope unexpectedly passed"
    );
    assert!(
        check_mos_mapping(|d| zimtohrli_to_mos_f32(d, -0.01_f64, MOS_C_F64)).is_err(),
        "perturbed offset b unexpectedly passed"
    );
    assert!(
        check_mos_mapping(|d| {
            let exp_neg = (-MOS_C_F64 * f64::from(d)).exp();
            (1.0_f64 + 3.9_f64 * ((1.0_f64 + MOS_B_F64) * exp_neg) / (1.0_f64 + MOS_B_F64 * exp_neg))
                as f32
        })
        .is_err(),
        "perturbed 1..5 amplitude scale unexpectedly passed"
    );
}
