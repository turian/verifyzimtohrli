//! Mechanical controls only. No score observations or released policy.
mod support;

use serde_json::{Value, json};
#[path = "support/registration.rs"]
mod registration;
use registration::{hash, write};
use std::{fs, path::Path, process::Command};
use support::Scratch;

fn run(dir: &Path, pin: &str, error: Option<&str>) -> Value {
    let out = Command::new(env!("CARGO_BIN_EXE_budgets"))
        .arg(dir)
        .arg(pin)
        .output()
        .unwrap();
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(out.stderr.is_empty());
    assert!(!report.to_string().contains("private-marker"));
    assert_eq!(report["qualification"], "UNMEASURED");
    if let Some(reason) = error {
        assert_eq!(out.status.code(), Some(2));
        assert_eq!(report["registration"], "BLOCKED");
        assert_eq!(report["detail"], reason);
    } else {
        assert!(out.status.success());
        assert_eq!(report["registration"], "MATCH");
        assert_eq!(report["registration_sha256"], pin);
    }
    report
}

#[test]
fn a_replacement_policy_and_registration_cannot_supply_their_own_pin() {
    let scratch = Scratch::new();
    let dir = &scratch.0;
    let (registration, mut manifest, policy, cpu_id) = registration::fixture(dir);
    let cpu = &registration["cpu_vs_google"];
    let cuda = &registration["cuda_vs_google"];
    let pin = write(dir, "registration.json", &registration);
    let baseline = run(dir, &pin, None);
    assert_eq!(baseline["manifest_sha256"], registration["manifest_sha256"]);
    assert_eq!(baseline["cuda_policy_sha256"], cuda["policy_sha256"]);
    assert_eq!(baseline["cpu_policy_sha256"], cpu["policy_sha256"]);

    let mut changed = policy.clone();
    changed["budgets"][0]["relative"] = json!(0);
    let mut replacement = registration.clone();
    replacement["cuda_vs_google"]["policy_sha256"] = json!(write(dir, "cuda.json", &changed));
    run(dir, &pin, Some("missing or changed score policy"));
    write(dir, "registration.json", &replacement);
    run(dir, &pin, Some("missing or changed registration"));
    changed["id"] = cpu_id;
    replacement["cuda_vs_google"]["policy_sha256"] = json!(write(dir, "cuda.json", &changed));
    let reused_pin = write(dir, "registration.json", &replacement);
    run(dir, &reused_pin, Some("different policies reuse an ID"));

    // Even a trailing newline changes the registered bytes without changing the rules.
    let mut padded = fs::read(dir.join("cpu.json")).unwrap();
    padded.push(b'\n');
    fs::write(dir.join("cuda.json"), &padded).unwrap();
    replacement["cuda_vs_google"]["policy_sha256"] = json!(hash(&padded));
    let padded_pin = write(dir, "registration.json", &replacement);
    run(dir, &padded_pin, Some("different policies reuse an ID"));
    write(dir, "cuda.json", &policy);

    for (field, value) in [
        ("schema", json!("forward-budgets-v2")),
        ("profile", json!("google_v1")),
        ("pins_sha256", json!(hash(b"other reference"))),
    ] {
        let mut wrong = registration.clone();
        wrong[field] = value;
        let wrong_pin = write(dir, "registration.json", &wrong);
        run(
            dir,
            &wrong_pin,
            Some("wrong schema, Google profile or reference build"),
        );
    }
    for device in ["cpu_vs_google", "cuda_vs_google"] {
        let mut draft = registration.clone();
        draft.as_object_mut().unwrap().remove(device);
        let missing_pin = write(dir, "registration.json", &draft);
        run(dir, &missing_pin, Some("invalid registration"));
        for (field, value) in [
            ("status", "provisional"),
            ("environment", ""),
            ("environment", " \t"),
            ("justification", ""),
            ("justification", " \t"),
            ("justification", "\u{a0}"),
            ("environment", "\u{feff}"),
            ("justification", "\u{feff}"),
        ] {
            draft[device] = registration[device].clone();
            draft[device][field] = json!(value);
            let draft_pin = write(dir, "registration.json", &draft);
            run(dir, &draft_pin, Some("missing approved device decision"));
        }
    }
    for (field, value, error) in [
        ("absolute", json!(-1), "invalid score units or allowance"),
        ("units", json!("dB"), "invalid score units or allowance"),
        ("field", json!("path"), "unexpected or duplicate score rule"),
        ("field", json!("distance"), "missing channel_distance rule"),
    ] {
        let mut bad = policy.clone();
        bad["budgets"][0][field] = value;
        replacement["cuda_vs_google"]["policy_sha256"] = json!(write(dir, "cuda.json", &bad));
        let bad_pin = write(dir, "registration.json", &replacement);
        run(dir, &bad_pin, Some(error));
    }
    let channel = &policy["budgets"][0];
    let mut distance = channel.clone();
    distance["field"] = json!("distance");
    let mut conflicting = distance.clone();
    conflicting["relative"] = json!(0);
    for rules in [
        json!([channel, channel]),
        json!([channel, distance, distance]),
        json!([distance, channel, conflicting]),
    ] {
        let mut bad = policy.clone();
        bad["budgets"] = rules;
        replacement["cuda_vs_google"]["policy_sha256"] = json!(write(dir, "cuda.json", &bad));
        let bad_pin = write(dir, "registration.json", &replacement);
        run(dir, &bad_pin, Some("unexpected or duplicate score rule"));
    }
    write(dir, "cuda.json", &policy);
    write(dir, "registration.json", &registration);
    for (file, field) in [
        ("grants.json", "grants_sha256"),
        ("variability", "variability_sha256"),
    ] {
        let evidence = fs::read(dir.join(file)).unwrap();
        fs::remove_file(dir.join(file)).unwrap();
        run(dir, &pin, Some("missing or changed registration input"));
        for blank in [" \t\n", "\u{a0}", "\u{feff}"] {
            fs::write(dir.join(file), blank).unwrap();
            let mut empty = registration.clone();
            empty[field] = json!(hash(blank.as_bytes()));
            let empty_pin = write(dir, "registration.json", &empty);
            run(dir, &empty_pin, Some("empty registration input"));
        }
        fs::write(dir.join(file), evidence).unwrap();
        write(dir, "registration.json", &registration);
    }

    assert_eq!(baseline["distinct_pcm_references"], 22);
    assert_eq!(baseline["distinct_pcm_pairs"], 194);
    for (field, reason) in [
        (
            "reference_sha256",
            "expected 22 distinct ODAQ PCM references",
        ),
        (
            "estimate_sha256",
            "expected 194 distinct ordered ODAQ PCM pairs",
        ),
    ] {
        let mut wrong = manifest.clone();
        for i in 154..161 {
            wrong["pairs"][i][field] = json!("f".repeat(64));
        }
        let mut changed = registration.clone();
        changed["manifest_sha256"] = json!(write(dir, "manifest.json", &wrong));
        let bad_pin = write(dir, "registration.json", &changed);
        run(dir, &bad_pin, Some(reason));
    }
    write(dir, "registration.json", &registration);
    let original = manifest["pairs"][0]["id"].clone();
    manifest["pairs"][0]["id"] = manifest["pairs"][1]["id"].clone();
    let mut duplicate = registration.clone();
    duplicate["manifest_sha256"] = json!(write(dir, "manifest.json", &manifest));
    run(dir, &pin, Some("missing or changed ODAQ manifest"));
    let duplicate_pin = write(dir, "registration.json", &duplicate);
    run(dir, &duplicate_pin, Some("invalid ODAQ manifest"));

    manifest["pairs"][0]["id"] = original;
    write(dir, "manifest.json", &manifest);
    write(dir, "registration.json", &registration);
    assert_eq!(run(dir, &pin, None), baseline);
}

#[test]
fn silence_cancellation_floor_and_stock_cross_isa_dispersion_stay_distinct_from_pinned_sse2() {
    use verifyzimtohrli::budgets::{
        SILENCE_CANCELLATION_FLOOR, SILENCE_CANCELLATION_FLOOR_BITS, STOCK_CROSS_ISA_DISPERSION,
    };

    assert_eq!(SILENCE_CANCELLATION_FLOOR_BITS, 0x3380_0000);
    assert_eq!(SILENCE_CANCELLATION_FLOOR, 2.0_f32.powi(-24));
    assert_eq!(1.0_f32 - 1.0_f32.next_down(), SILENCE_CANCELLATION_FLOOR);

    // Pinned static SSE2 (-ffp-contract=off) has 0 ULP spread, separate from stock cross-ISA dispersion.
    assert_eq!(STOCK_CROSS_ISA_DISPERSION.pinned_baseline_target, "SSE2");
    assert_eq!(STOCK_CROSS_ISA_DISPERSION.pinned_sse2_ulp_spread, 0);
    assert_eq!(STOCK_CROSS_ISA_DISPERSION.stock_quantum_bits, SILENCE_CANCELLATION_FLOOR_BITS);
    assert_eq!(STOCK_CROSS_ISA_DISPERSION.stock_max_quantum_steps, 2);
}

#[test]
fn prefix_sum_leading_spike_characterizes_strict_parity_against_exact_window_oracle() {
    use verifyzimtohrli::budgets::characterize_prefix_sum_spike;

    // 16x1 leading-spike witness from torchzimtohrli#289 / verifyzimtohrli#307:
    // step 0 = 1e4f, quiet alternating {0.0f, 1.0f} tail, window = 8.
    let mut values = [0.0_f32; 16];
    values[0] = 1.0e4_f32;
    for (i, slot) in values.iter_mut().enumerate().skip(1) {
        *slot = if i % 2 == 1 { 1.0_f32 } else { 0.0_f32 };
    }

    let obs = characterize_prefix_sum_spike(&values, 8);
    // Exact active-window oracle O and direct binary32 summation yield 0.25 at step 15.
    assert!((obs.exact_f64_variance - 0.25).abs() < 1e-12);
    assert_eq!(obs.direct_window_variance, 0.25_f32);
    // Prefix-sum subtraction (Google C++ WindowMean R and torchzimtohrli _TrailingSum T)
    // collapses step-15 variance to exact 0.0 (T == R and R != O).
    assert_eq!(obs.prefix_sum_variance, 0.0_f32);
    assert!((f64::from(obs.prefix_sum_variance) - obs.exact_f64_variance).abs() >= 0.25);

    // Planted-mistake negative control: removing the expired leading spike removes the R != O gap,
    // proving the divergence is caused specifically by prefix-sum absorption of the expired spike.
    let mut no_spike = values;
    no_spike[0] = 0.0_f32;
    let clean = characterize_prefix_sum_spike(&no_spike, 8);
    assert_eq!(clean.prefix_sum_variance, 0.25_f32);
    assert_eq!(clean.direct_window_variance, 0.25_f32);
    assert!((clean.exact_f64_variance - 0.25).abs() < 1e-12);
}
