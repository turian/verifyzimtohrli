//! Millisecond PR CI checks for pinned Google C++ characterization claims,
//! runtime FMA-contraction canary, pin-keyed summary gate, and adapter safety
//! guards (<https://github.com/turian/verifyzimtohrli/issues/320>).

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::time::Duration;
use verifyzimtohrli::reference_claims::{
    FMA_CANARY_CONTRACTED_BITS, FMA_CANARY_UNCONTRACTED_BITS, GuardedOutcome, check_pin_summary,
    evaluate_fma_canary, run_guarded, validate_reference_pair, validate_reference_waveform,
};

const PINS_BYTES: &[u8] = include_bytes!("../adapters/reference/pins.json");
const SUMMARY_BYTES: &[u8] = include_bytes!("../adapters/reference/characterization-summary.json");
const BUILD_RS: &str = include_str!("../adapters/reference/build.rs");

#[test]
fn pin_keyed_summary_matches_pins_json_and_rejects_stale_bumps() {
    let checked = check_pin_summary(PINS_BYTES, SUMMARY_BYTES)
        .expect("committed characterization-summary.json must match adapters/reference/pins.json");
    assert_eq!(checked.pins_sha256, format!("{:x}", Sha256::digest(PINS_BYTES)));
    assert_eq!(checked.lanes.cross_isa_and_fma.finite_pairs_without_traps, 95);
    assert_eq!(checked.lanes.cross_isa_and_fma.fpe_traps_on_remaining_finite_pairs, 0);
    assert_eq!(checked.lanes.sanitizer_fuzz.guarded_domain_executions, 303_878);
    assert_eq!(checked.lanes.sanitizer_fuzz.guarded_domain_crashes, 0);
    assert_eq!(checked.lanes.numerical_stability_sanitizer.invalid_shadow_loads, 0);
    assert_eq!(checked.lanes.bidirectional_torch_mirror.cases_total, 60);
    assert_eq!(checked.lanes.bidirectional_torch_mirror.public_hangs_or_ooms, 0);

    // Planted-mistake negative control 1: any single-byte bump to pins.json fails immediately.
    let mut bumped_pins = PINS_BYTES.to_vec();
    bumped_pins.push(b'\n');
    let err = check_pin_summary(&bumped_pins, SUMMARY_BYTES).unwrap_err();
    assert!(err.contains("pins.json SHA-256 mismatch"), "unexpected error: {err}");

    // Planted-mistake negative control 2: changing cxxflags without updating summary fields fails
    // even if pins_sha256 is recomputed.
    let mut mutated_pins: Value = serde_json::from_slice(PINS_BYTES).unwrap();
    mutated_pins["cxxflags"] = json!("-O3 -march=haswell -ffp-contract=fast -DHWY_COMPILE_ONLY_STATIC");
    let mutated_pins_bytes = serde_json::to_vec(&mutated_pins).unwrap();
    let mut forged_summary: Value = serde_json::from_slice(SUMMARY_BYTES).unwrap();
    forged_summary["pins_sha256"] = json!(format!("{:x}", Sha256::digest(&mutated_pins_bytes)));
    let forged_bytes = serde_json::to_vec(&forged_summary).unwrap();
    assert_eq!(
        check_pin_summary(&mutated_pins_bytes, &forged_bytes).unwrap_err(),
        "summary pin metadata disagrees with adapters/reference/pins.json"
    );

    // Planted-mistake negative control 3: dropping -ffp-contract=off in both pins and summary fails.
    forged_summary["cxxflags"] = mutated_pins["cxxflags"].clone();
    let bad_flags_bytes = serde_json::to_vec(&forged_summary).unwrap();
    assert_eq!(
        check_pin_summary(&mutated_pins_bytes, &bad_flags_bytes).unwrap_err(),
        "pins.json cxxflags missing required static SSE2 / no-FMA flag"
    );

    // Planted-mistake negative control 4: stale lane status fails.
    let mut stale_lane: Value = serde_json::from_slice(SUMMARY_BYTES).unwrap();
    stale_lane["lanes"]["cross_isa_and_fma"]["status"] = json!("stale");
    assert_eq!(
        check_pin_summary(PINS_BYTES, &serde_json::to_vec(&stale_lane).unwrap()).unwrap_err(),
        "cross-ISA / FMA characterization lane did not pass"
    );

    // Planted-mistake negative control 5: missing/invalid per-lane evidence or GPU receipt URL fails.
    for lane in [
        "cross_isa_and_fma",
        "sanitizer_fuzz",
        "stochastic_rounding",
        "numerical_stability_sanitizer",
        "bidirectional_torch_mirror",
    ] {
        let mut bad_evidence: Value = serde_json::from_slice(SUMMARY_BYTES).unwrap();
        bad_evidence["lanes"][lane]["evidence"] =
            json!("https://github.com/turian/verifyzimtohrli/issues/307");
        assert_eq!(
            check_pin_summary(PINS_BYTES, &serde_json::to_vec(&bad_evidence).unwrap()).unwrap_err(),
            "characterization lane missing valid GitHub evidence comment URL"
        );
    }

    let mut bad_receipt: Value = serde_json::from_slice(SUMMARY_BYTES).unwrap();
    bad_receipt["lanes"]["bidirectional_torch_mirror"]["gpu_receipt"] =
        json!("https://example.com/not-a-receipt");
    assert_eq!(
        check_pin_summary(PINS_BYTES, &serde_json::to_vec(&bad_receipt).unwrap()).unwrap_err(),
        "bidirectional torchzimtohrli mirror lane missing valid GPU receipt URL"
    );

    let mut bad_case_count: Value = serde_json::from_slice(SUMMARY_BYTES).unwrap();
    bad_case_count["lanes"]["bidirectional_torch_mirror"]["cases_total"] = json!(59);
    assert_eq!(
        check_pin_summary(PINS_BYTES, &serde_json::to_vec(&bad_case_count).unwrap()).unwrap_err(),
        "bidirectional torchzimtohrli mirror lane did not pass"
    );

    // Planted-mistake negative control 6: unknown fields (including removed advisory flag) fail.
    let mut extra_field: Value = serde_json::from_slice(SUMMARY_BYTES).unwrap();
    extra_field["private_advisory_findings_withheld"] = json!(true);
    assert_eq!(
        check_pin_summary(PINS_BYTES, &serde_json::to_vec(&extra_field).unwrap()).unwrap_err(),
        "invalid characterization summary"
    );
}

#[test]
fn fma_contraction_canary_distinguishes_uncontracted_zero_from_fused_tail() {
    let (uncontracted, contracted) = evaluate_fma_canary();
    assert_eq!(
        uncontracted.to_bits(),
        FMA_CANARY_UNCONTRACTED_BITS,
        "uncontracted (1 + 2^-12)^2 - (1 + 2^-11) must round to exact +0.0_f32"
    );
    // Planted-mistake positive control: fused multiply-add retains the exact 2^-24 tail.
    assert_eq!(
        contracted.to_bits(),
        FMA_CANARY_CONTRACTED_BITS,
        "fused multiply-add must retain exact 2^-24 (0x33800000)"
    );
    assert_ne!(uncontracted.to_bits(), contracted.to_bits());

    // Confirm the native reference builder wires both TargetName(HWY_STATIC_TARGET)
    // and the identical production-flag FMA canary.
    assert!(BUILD_RS.contains("hwy::TargetName(HWY_STATIC_TARGET)"));
    assert!(BUILD_RS.contains("std::fmaf(a, b, c)"));
    assert!(BUILD_RS.contains("prlimit"));
}

#[test]
fn public_ffi_waveform_precondition_guards_reject_out_of_domain_inputs() {
    let valid = [0.0_f32, -0.0_f32, 1.0_f32, -1.0_f32, 0.25_f32];
    validate_reference_waveform(&valid).unwrap();
    validate_reference_pair(&valid, &valid, 48_000).unwrap();

    // Planted-mistake negative controls: empty, non-finite, out-of-range, invalid rate.
    assert_eq!(
        validate_reference_waveform(&[]).unwrap_err(),
        "reference waveform must be nonempty"
    );
    for nonfinite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            validate_reference_waveform(&[0.0, nonfinite]).unwrap_err(),
            "reference waveform must contain only finite binary32 samples"
        );
    }
    for extreme in [1.000_001_f32, -1.000_001_f32, 1e15_f32, 1e20_f32] {
        assert_eq!(
            validate_reference_waveform(&[extreme, 0.0]).unwrap_err(),
            "reference waveform samples must lie in [-1, 1]"
        );
    }
    for bad_rate in [-85, -48_000, 0, 44_100] {
        assert_eq!(
            validate_reference_pair(&valid, &valid, bad_rate).unwrap_err(),
            "reference sample rate must be 48000 Hz"
        );
    }
}

#[test]
#[ignore]
fn planted_allocate_until_fail_child() {
    if std::env::var_os("VERIFYZIMTOHRLI_ALLOC_CANARY").is_none() {
        return;
    }
    let mut blocks: Vec<Vec<u8>> = Vec::new();
    let chunk = 16 * 1024 * 1024;
    for _ in 0..64 {
        let mut buf: Vec<u8> = Vec::new();
        if buf.try_reserve_exact(chunk).is_err() {
            std::process::exit(42);
        }
        buf.resize(chunk, 1);
        blocks.push(buf);
    }
    std::process::exit(0);
}

#[test]
fn guarded_subprocess_enforces_timeout_and_rlimit_as_canary() {
    // Reject invalid zero limits immediately.
    let exe = std::env::current_exe().unwrap();
    assert_eq!(
        run_guarded(&exe, &[], &[], 0, Duration::from_secs(1)).unwrap_err(),
        "guard limits must be positive"
    );
    assert_eq!(
        run_guarded(&exe, &[], &[], 1024, Duration::ZERO).unwrap_err(),
        "guard limits must be positive"
    );

    // Planted-mistake negative control 1: wall-clock timeout kills hung subprocess.
    let timeout_outcome = run_guarded(
        Path::new("/bin/sleep"),
        &["5"],
        &[],
        512 * 1024 * 1024,
        Duration::from_millis(120),
    )
    .unwrap();
    assert!(
        matches!(timeout_outcome, GuardedOutcome::TimedOut),
        "expected wall-clock timeout to kill sleeping child, got {timeout_outcome:?}"
    );

    // Planted-mistake negative control 2 (Linux): RLIMIT_AS via prlimit terminates
    // an allocate-until-fail child cleanly well before reaching 1 GiB.
    if cfg!(target_os = "linux") {
        let outcome = run_guarded(
            &exe,
            &["--exact", "planted_allocate_until_fail_child", "--ignored", "--nocapture"],
            &[("VERIFYZIMTOHRLI_ALLOC_CANARY", "1")],
            256 * 1024 * 1024,
            Duration::from_secs(5),
        )
        .unwrap();
        match outcome {
            GuardedOutcome::Exited(output) => {
                assert!(
                    !output.status.success(),
                    "RLIMIT_AS canary unexpectedly allocated 1 GiB under 256 MiB cap"
                );
            }
            GuardedOutcome::TimedOut => {
                panic!("RLIMIT_AS allocate-until-fail canary timed out instead of failing fast");
            }
        }
    }
}
