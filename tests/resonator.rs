use serde_json::{Value, json};
use std::process::Command;

fn study() -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_resonator"))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn pinned_quadratic_contracts_and_a_single_changed_coefficient_expands() {
    let report = study();
    let pinned = &report["pinned"];
    let altered = &report["unstable"];
    assert_eq!(pinned["denominator"], 1 << 29);
    assert_eq!(pinned["a_numerator"], 520865184);
    assert_eq!(pinned["b_numerator"], -11861154);
    assert_eq!(pinned["four_det_numerator"], "24695071149007868");
    assert_eq!(pinned["contracting"], true);
    assert_eq!(altered["contracting"], false);
    assert_eq!(altered["b_word"], pinned["b_word"]);
    assert_eq!(altered["a_numerator"], 17 << 25);
    let stable = &report["cases"][4];
    let unstable = &report["cases"][5];
    assert_eq!(stable["u_sha256"], unstable["u_sha256"]);
    assert_eq!(stable["a_word"], pinned["a_word"]);
    assert_eq!(unstable["a_word"], altered["a_word"]);
    let final_y = |case: &Value| {
        let word = case["final_xy"][1].as_str().unwrap();
        f32::from_bits(u32::from_str_radix(word, 16).unwrap()).abs()
    };
    assert!(final_y(stable) < 0.125 && final_y(unstable) > 0.125);
}

#[test]
fn leading_input_and_bound_use_the_complete_pinned_kernel() {
    let report = study();
    assert_eq!(report["authority"], "predicted");
    let mut fir = report["fir"].clone();
    let fields = fir.as_object_mut().unwrap();
    let n = fields.remove("bound_numerator").unwrap().as_u64().unwrap();
    let d = fields
        .remove("bound_denominator")
        .unwrap()
        .as_u64()
        .unwrap();
    assert!(d > 0);
    assert_eq!(u128::from(n) << 36, 8_857_943_235 * u128::from(d));
    assert_eq!(
        fir,
        json!({
            "taps": 32,
            "first_tap_word": "bbf9d8ad",
            "taps_sha256": "d195a8464bb8e0ed2d4a6a69ad4506ca869ddda0ce6479cabf6b95d81cd21f4d",
        })
    );
    assert_eq!(
        report["cases"][0]["first_rounded_difference"]["before"][0],
        report["fir"]["first_tap_word"]
    );
}

#[test]
fn header_reader_distinguishes_double_rounding_and_compares_exact_fractions() {
    let status = Command::new("python3")
        .args([
            "-I",
            "-B",
            "-c",
            r#"
import runpy
r = runpy.run_path("scripts/resonator.py")
trace = runpy.run_path("fixtures/filter/trace.py")
for convert in (r["direct_tap"], trace["tap_word"]):
    for zero in ("0.0", "-0.0"):
        try:
            convert(zero)
        except ValueError:
            continue
        raise AssertionError("accepted a zero FIR coefficient")
assert r["word"](r["direct_tap"]("-1.0")) == "bf800000"
# Just above the midpoint between 0.5 and the next higher binary32 value.
token = "0.5000000298023223876953125000001"
assert r["word"](r["direct_tap"](token)) == "3f000001"
assert r["word"](float(token)) == "3f000000"
def evidence(n, d):
    return r["fir_evidence"]({"bound_numerator":n, "bound_denominator":d})
assert evidence(3, 4) == evidence(6, 8)
assert evidence(3, 4) != evidence(7, 8)
"#,
        ])
        .status()
        .unwrap();
    assert!(status.success());
}

#[test]
fn separate_rounding_needs_headroom_in_the_real_invariant() {
    let status = Command::new("python3")
        .args([
            "-I",
            "-B",
            "-c",
            r#"
from fractions import Fraction as F
import runpy
r = runpy.run_path("scripts/resonator.py")
bound = r["rounding_envelope"]
a, b = F(520865184, 1 << 29), F(-11861154, 1 << 29)
limit = F(8857943235, 1 << 36)
# Independently expand the three rounding levels on each product.
eps, tiny = F(1, 1 << 24), F(1, 1 << 150)
c = 1 + eps
p = 10*a - 61*b
eta = p*(c**3 - 1) + eps*limit + tiny*(2*c**2 + c + 1)
zeta = eps*(61 + p + limit + eta) + tiny
expected = (eta + F(3, 20)*zeta) / F(3, 200)
assert bound(a, b, limit) == expected < F(1, 5000)
# This forcing bound uses all the headroom in the real radius-nine check.
try:
    bound(a, b, 9*F(3, 200))
except ValueError as error:
    assert str(error) == "rounding exceeds resonator enclosure"
else:
    raise AssertionError("accepted an enclosure with no rounding allowance")
assert bound(a, b, limit) == expected

# Expand (1 + eps)^32 - 1 as a sum over the rounding levels.
fir = r["fir_roundoff"]
error = limit*eps*sum(c**i for i in range(32)) + 63*tiny*c**31
assert fir(limit) == error
# Perturbing the input affects both state additions and the exact forcing.
propagated = expected + (error + eps*error + F(3, 20)*eps*c*error) / F(3, 200)
assert bound(a, b, limit, input_error=error) == propagated < F(1, 5000)
# Reserve less than one FIR error. Only the same-input argument still fits.
edge = 9*F(3, 200) - eta - F(3, 20)*zeta - error/2
assert bound(a, b, edge) > 0
try:
    bound(a, b, edge, input_error=fir(edge))
except ValueError as exc:
    assert str(exc) == "rounding exceeds resonator enclosure"
else:
    raise AssertionError("forgot the filter's contribution to the rounded input")
assert bound(a, b, limit, input_error=error) == propagated
"#,
        ])
        .status()
        .unwrap();
    assert!(status.success());
}

#[test]
fn independent_scalar_replay_distinguishes_rounding_and_state_order() {
    // scripts/resonator.py derives these from the pinned header alone.
    let expected = [
        (
            "leading",
            1,
            [60, 51],
            "e0833767f52b2163992ebc485bf08b53723e71f955b51486436ccf99bbf09626",
        ),
        (
            "sustained",
            3,
            [394, 384],
            "8137517e2a8ddd1d573c56dd285f933cb59da63774395cd6d8a6eab188dce1f6",
        ),
        (
            "alternating",
            1,
            [338, 181],
            "b7f7a0c732b1f5a8b2a377f081e57554909810a44fc2007edf71f80c27b745d5",
        ),
        (
            "decay",
            3,
            [156, 15],
            "3e87495bab27f6045487f02ef14740b2e46bf5e4afced4b73805eb7afa21e5eb",
        ),
        (
            "impulse",
            2,
            [27, 34],
            "e32f2194466bd1ac7025215a3f34f3343f153469e24904c95b19b497871f9a3f",
        ),
        (
            "unstable",
            1,
            [1013, 1023],
            "e30d292127976df99c48cb70dd1d608527df7784cf7c0c48a8af992fe78208ed",
        ),
    ];
    let report = study();
    let cases = report["cases"].as_array().unwrap();
    assert_eq!(cases.len(), expected.len());
    for (case, (id, first, worst, hash)) in cases.iter().zip(expected) {
        assert_eq!(case["id"], id);
        assert_eq!(case["xy_sha256"], hash, "{id}");
        assert_eq!(case["first_rounded_difference"]["sample"], first, "{id}");
        assert_eq!(case["worst_sample_xy"], json!(worst), "{id}");
    }
    // A leading impulse makes y' = y + old_x predict zero at sample 0.
    let difference = &cases[0]["first_rounded_difference"];
    assert_eq!(difference["before"], json!(["bbf9d8ad", "bbf9d8ad"]));
    assert_eq!(difference["u"], "00000000");
    assert_eq!(difference["after"], json!(["bbece0ba", "bc735cb4"]));
    assert_eq!(
        difference["scalar_rounded"],
        json!(["bbece0ba", "bc735cb3"])
    );
}
