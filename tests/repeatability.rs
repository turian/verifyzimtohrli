use serde_json::{Value, json};
use std::io::Write;
use std::process::{Command, Output, Stdio};

fn run(pairs: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_repeatability"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(pairs.as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

fn measure(pairs: &str) -> Value {
    let output = run(pairs);
    assert!(output.status.success() && output.stderr.is_empty());
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn rounded_tie_hides_a_later_larger_gap() {
    let tiny = 2.0_f64.powi(-149);
    assert_eq!(1.0 - tiny, 1.0 + tiny);
    assert_eq!(measure("3f800000 00000001")["max_abs"], json!([1.0, -tiny]));
    let original = "3f800000 00000001\n00000000 3f800000\n";
    let restored = measure(original);
    assert_eq!(restored["max_abs"], json!([1.0, 0.0]));
    assert_eq!(restored["max_abs_at"], 1);
    assert_eq!(restored["rounded_max_abs_at"], 0);
    assert_eq!(restored["max_abs"][1].as_f64().unwrap().to_bits(), 0);
    let larger = measure(&format!("{original}80000001 3f800000\n3f800000 80000001\n"));
    assert_eq!(larger["max_abs"], json!([1.0, tiny]));
    assert_eq!(larger["max_abs_at"], 2);
    assert_eq!(measure(original), restored);
}

#[test]
fn public_witnesses_have_different_ulp_counts_at_the_same_absolute_gap() {
    // final-31 and first-31 in that order.
    let stats = measure("3c6e37c0 3c6e3800\n3b9dca00 3b9dc980\n");
    assert_eq!(stats["pairs"], 2);
    assert_eq!(stats["changed"], 2);
    assert_eq!(stats["first_difference"], 0);
    assert_eq!(stats["max_abs"], json!([2.0_f64.powi(-24), 0.0]));
    assert_eq!(stats["max_abs_at"], 0);
    assert_eq!(stats["rounded_max_abs_at"], 0);
    assert_eq!(stats["max_ulp"], 128);
    assert_eq!(stats["max_ulp_at"], 1);
    assert_eq!(measure("3c6e37c0 3c6e3800")["max_ulp"], 64);
    let state = measure("bc735cb3 bc735cb4");
    assert_eq!(state["max_ulp"], 1);
    assert_eq!(state["max_abs"], json!([2.0_f64.powi(-30), 0.0]));
}

#[test]
fn signs_and_extremes_preserve_word_counts_and_finite_gaps() {
    let identical = measure("80000000 80000000");
    assert_eq!(identical["changed"], 0);
    assert!(identical["first_difference"].is_null());
    assert!(identical["first_words"].is_null());
    let zero = measure("00000000 00000000\n80000000 00000000\n");
    assert_eq!(zero["first_difference"], 1);
    assert_eq!(zero["changed"], 1);
    assert_eq!(zero["first_words"], json!(["80000000", "00000000"]));
    assert!(zero["rounded_max_abs_at"].is_null());
    assert_eq!(zero["max_ulp"], 0);
    assert!(zero["max_abs_at"].is_null() && zero["max_ulp_at"].is_null());
    let extremes = measure("7f7fffff ff7fffff");
    assert_eq!(extremes["max_abs"], json!([2.0 * f64::from(f32::MAX), 0.0]));
    assert_eq!(extremes["max_ulp"], 2 * 0x7f7f_ffff_u64);
}

#[test]
fn incomplete_or_nonfinite_input_never_yields_a_partial_result() {
    for invalid in [
        "",
        "7f800000",
        "ffc00001",
        "1",
        "3F800000",
        "00000000 00000000",
    ] {
        let output = run(&format!("00000000 00000001\n00000000 {invalid}\n"));
        assert_eq!(output.status.code(), Some(2));
        assert!(output.stdout.is_empty());
    }
    assert_eq!(run("").status.code(), Some(2));
}

#[test]
fn earlier_one_ulp_change_is_visible_even_when_both_maxima_are_unchanged() {
    let input = "3c6e37c0 3c6e37c0\n3b9dca00 3b9dc980\n";
    let baseline = measure(input);
    assert_eq!(baseline["first_difference"], 1);
    let altered = measure(&input.replace(" 3c6e37c0", " 3c6e37c1"));
    assert_eq!(altered["first_difference"], 0);
    assert_eq!(altered["first_words"], json!(["3c6e37c0", "3c6e37c1"]));
    for key in ["max_abs", "max_abs_at", "max_ulp", "max_ulp_at"] {
        assert_eq!(altered[key], baseline[key]);
    }
    assert_eq!(measure(input), baseline);
}
