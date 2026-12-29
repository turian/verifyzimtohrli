//! A fixed scalar study of Resonator::Update. See docs/resonator-stability.md.
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use verifyzimtohrli::hex::to_hex;

const A: f32 = f32::from_bits(0x3f78_5e2d);
const B: f32 = f32::from_bits(0xbcb4_fca2);
// Binary32 encoding of reso_kernel in Google's pinned zimtohrli.h.
// Copyright 2025 The Zimtohrli Authors. Apache-2.0. See scripts/resonator.py.
const FIR: [u32; 32] = [
    0xbbf9_d8ad,
    0x3b80_22f1,
    0x3a2f_3c05,
    0x3bea_7ca2,
    0xbb37_0d54,
    0x390f_83a9,
    0xbbd7_9f2c,
    0xbbd7_6cf2,
    0x3b63_ac1a,
    0x3b46_5611,
    0xbb40_88c7,
    0x3b61_3cce,
    0x3b09_12c5,
    0xbac9_ff79,
    0x3b59_448e,
    0x3acb_069b,
    0xbc4f_f1a6,
    0xb991_f6de,
    0xba88_adf4,
    0xbc0f_ffb8,
    0xbbd9_243b,
    0xba51_d460,
    0xbbef_339c,
    0x3b71_4845,
    0xb9a5_717d,
    0x3a82_1b97,
    0xbaa9_0b9e,
    0x3ab4_831a,
    0x3be5_c5ed,
    0xbad8_1d1b,
    0xbbee_5282,
    0x3c33_a352,
];
const LEVEL: f32 = 0.125;
const D: i128 = 1 << 29;

fn input_bound(taps: [u32; 32]) -> Value {
    const SCALE: u64 = 1 << 36;
    let mut numerator = 0_u64;
    let mut hash = Sha256::new();
    for word in taps {
        hash.update(word.to_le_bytes());
        // A power-of-two shift is exact for these binary32 values in binary64.
        let scaled = f64::from(f32::from_bits(word)).abs() * SCALE as f64;
        assert!(scaled.is_finite() && scaled == scaled.trunc() && scaled <= SCALE as f64);
        numerator += scaled as u64;
    }
    json!({
        "taps": taps.len(),
        "first_tap_word": format!("{:08x}", taps[0]),
        "taps_sha256": to_hex(hash.finalize()),
        "bound_numerator": numerator,
        "bound_denominator": SCALE,
    })
}

// D * Q(x,y) for integer coordinates. All operands below are fixed dyadics.
// On the three test vectors the largest intermediate is below 2^96.
fn certificate(a: f32) -> Value {
    let scaled = |v: f32| {
        let n = f64::from(v) * D as f64;
        assert_eq!(n, n.trunc());
        n as i128
    };
    let (p, q) = (scaled(a), scaled(B));
    let cross = D + q - p;
    let form = |x: i128, y: i128| p * x * x + cross * x * y - q * y * y;
    let four_det = -4 * p * q - cross * cross;
    assert!(p > 0 && four_det > 0);
    assert_eq!(form(1, 1), D);
    // Equality on these three vectors fixes every coefficient of a
    // homogeneous quadratic. We clear the two denominators of M first.
    for (x, y) in [(1, 0), (0, 1), (1, 1)] {
        let next = p * x + q * y;
        assert_eq!(form(next, D * y + next), p * D * form(x, y));
    }
    json!({
        "a_word": format!("{:08x}", a.to_bits()),
        "b_word": format!("{:08x}", B.to_bits()),
        "denominator": D as i64,
        "a_numerator": p as i64,
        "b_numerator": q as i64,
        "four_det_numerator": four_det.to_string(),
        "contracting": p < D,
    })
}

fn words(state: [f32; 2]) -> [String; 2] {
    state.map(|v| format!("{:08x}", v.to_bits()))
}

fn replay(id: &str, a: f32, inputs: &[f32]) -> Value {
    let (mut x, mut y) = (0.0_f32, 0.0_f32);
    let (mut prev, mut older) = (0.0_f64, 0.0_f64);
    let (alpha, beta) = (f64::from(a), f64::from(B));
    let mut input_hash = Sha256::new();
    let mut state_hash = Sha256::new();
    let mut first = None;
    let mut max_abs = [0.0; 2];
    let mut worst_sample = [0; 2];
    for (i, &u) in inputs.iter().enumerate() {
        let before = [x, y];
        // The second assignment consumes the NEW first coordinate.
        x = (a * x + B * y) + u;
        y += x;
        input_hash.update(u.to_le_bytes());
        state_hash.update(x.to_le_bytes());
        state_hash.update(y.to_le_bytes());

        // Eliminate x. This predictor carries only two successive y values.
        let next = (1.0 + alpha + beta) * prev - alpha * older + f64::from(u);
        let scalar = [next - prev, next];
        let rounded = scalar.map(|v| v as f32);
        for j in 0..2 {
            let delta = (f64::from([x, y][j]) - scalar[j]).abs();
            assert!(delta.is_finite() && rounded[j].is_finite(), "{id}[{i}]");
            if delta > max_abs[j] {
                max_abs[j] = delta;
                worst_sample[j] = i;
            }
        }
        if first.is_none() && [x, y] != rounded {
            first = Some(json!({
                "sample": i, "u": format!("{:08x}", u.to_bits()),
                "before": words(before), "after": words([x, y]),
                "scalar_y_history": [prev, older], "scalar_rounded": words(rounded),
            }));
        }
        (older, prev) = (prev, next);
    }
    json!({
        "id": id, "samples": inputs.len(), "a_word": format!("{:08x}", a.to_bits()),
        "u_sha256": to_hex(input_hash.finalize()),
        "xy_sha256": to_hex(state_hash.finalize()),
        "final_xy": words([x, y]), "first_rounded_difference": first,
        "max_abs_xy": max_abs, "worst_sample_xy": worst_sample,
    })
}

fn main() {
    if std::env::args_os().len() != 1 {
        eprintln!("usage: resonator");
        std::process::exit(2);
    }
    let mut leading = [0.0; 565];
    leading[0] = f32::from_bits(FIR[0]);
    let mut decay = [0.0; 1024];
    decay[..128].fill(LEVEL);
    let mut alternating = [LEVEL; 1024];
    for u in alternating.iter_mut().skip(1).step_by(2) {
        *u = -LEVEL;
    }
    let mut impulse = [0.0; 1024];
    impulse[0] = LEVEL;
    let unstable = 1.0625;
    let report = json!({
        "format": "resonator-study/1",
        "authority": "predicted",
        "source_revision": "bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94",
        "fir": input_bound(FIR),
        "pinned": certificate(A),
        "unstable": certificate(unstable),
        "cases": [
            replay("leading", A, &leading),
            replay("sustained", A, &[LEVEL; 1024]),
            replay("alternating", A, &alternating),
            replay("decay", A, &decay),
            replay("impulse", A, &impulse),
            replay("unstable", unstable, &impulse),
        ],
    });
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
}

#[test]
fn swapped_tail_preserves_bound_but_changes_kernel_digest() {
    let original = input_bound(FIR);
    let mut taps = FIR;
    taps.swap(30, 31);
    let altered = input_bound(taps);
    assert_eq!(original["first_tap_word"], altered["first_tap_word"]);
    assert_eq!(original["bound_numerator"], altered["bound_numerator"]);
    assert_ne!(original["taps_sha256"], altered["taps_sha256"]);
    taps.swap(30, 31);
    assert_eq!(original, input_bound(taps));
}
