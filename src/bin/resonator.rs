//! A fixed scalar study of Resonator::Update. See docs/resonator-stability.md.
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const A: f32 = f32::from_bits(0x3f78_5e2d);
const B: f32 = f32::from_bits(0xbcb4_fca2);
const FIRST_TAP: f32 = f32::from_bits(0xbbf9_d8ad);
const LEVEL: f32 = 0.125;
const D: i128 = 1 << 29;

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
        "u_sha256": format!("{:x}", input_hash.finalize()),
        "xy_sha256": format!("{:x}", state_hash.finalize()),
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
    leading[0] = FIRST_TAP;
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
