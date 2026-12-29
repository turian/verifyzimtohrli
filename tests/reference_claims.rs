//! Millisecond PR CI checks for pinned Google C++ characterization claims,
//! runtime FMA-contraction canary, pin-keyed summary gate, and adapter safety
//! guards (<https://github.com/turian/verifyzimtohrli/issues/320>).

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::io::Write;
use std::path::Path;
use std::time::Duration;
use verifyzimtohrli::hex::to_hex;
use verifyzimtohrli::reference_claims::{
    FMA_CANARY_CONTRACTED_BITS, FMA_CANARY_UNCONTRACTED_BITS, GuardedOutcome, check_pin_summary,
    evaluate_fma_canary, run_guarded, run_guarded_with_output_limit, validate_reference_pair,
    validate_reference_waveform,
};

const PINS_BYTES: &[u8] = include_bytes!("../adapters/reference/pins.json");
const SUMMARY_BYTES: &[u8] = include_bytes!("../adapters/reference/characterization-summary.json");
const BUILD_RS: &str = include_str!("../adapters/reference/build.rs");
const OBSERVE_PY: &str = include_str!("../adapters/reference/observe.py");
const SSSE3_PY: &str = include_str!("../adapters/reference/ssse3.py");
const TRIANGLE_RS: &str = include_str!("triangle.rs");
const PROFILE_REFERENCE_RS: &str = include_str!("../scripts/profile_reference.rs");

#[test]
fn pin_keyed_summary_matches_pins_json_and_rejects_stale_bumps() {
    let checked = check_pin_summary(PINS_BYTES, SUMMARY_BYTES)
        .expect("committed characterization-summary.json must match adapters/reference/pins.json");
    assert_eq!(checked.pins_sha256, to_hex(Sha256::digest(PINS_BYTES)));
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
    forged_summary["pins_sha256"] = json!(to_hex(Sha256::digest(&mutated_pins_bytes)));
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
        "pins.json cxxflags differ from the reviewed static SSE2 / no-FMA flags"
    );

    // Planted-mistake negative control: GCC lets a later flag override an earlier one, so an
    // appended flag fails even with every reviewed flag present and both files in agreement.
    let reviewed = serde_json::from_slice::<Value>(PINS_BYTES).unwrap()["cxxflags"]
        .as_str()
        .unwrap()
        .to_owned();
    for extra in ["-ffp-contract=fast", "-march=haswell", "-ffast-math", "-Ofast"] {
        let mut pins: Value = serde_json::from_slice(PINS_BYTES).unwrap();
        pins["cxxflags"] = json!(format!("{reviewed} {extra}"));
        let pins_bytes = serde_json::to_vec(&pins).unwrap();
        let mut summary: Value = serde_json::from_slice(SUMMARY_BYTES).unwrap();
        summary["cxxflags"] = pins["cxxflags"].clone();
        summary["pins_sha256"] = json!(to_hex(Sha256::digest(&pins_bytes)));
        assert_eq!(
            check_pin_summary(&pins_bytes, &serde_json::to_vec(&summary).unwrap()).err(),
            Some("pins.json cxxflags differ from the reviewed static SSE2 / no-FMA flags"),
            "{extra}"
        );
    }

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
fn summary_counts_must_match_the_recorded_evidence() {
    let base: Value = serde_json::from_slice(SUMMARY_BYTES).unwrap();
    // Each edit keeps the lane passing and well formed.
    for (lane, edits) in [
        ("cross_isa_and_fma", json!({"identical_pair_zero_count": 11, "identical_pair_total": 11})),
        ("cross_isa_and_fma", json!({"max_finite_step_ulp_of_one": 1})),
        ("cross_isa_and_fma", json!({"finite_pairs_without_traps": 96})),
        ("cross_isa_and_fma", json!({"verified_targets": ["EMU128", "SSE2", "SSSE3", "SSE4", "AVX2"]})),
        // Same length and all known, but AVX3 is missing.
        ("cross_isa_and_fma", json!({
            "verified_targets": ["EMU128", "SSE2", "SSSE3", "SSE4", "AVX2", "AVX2"]
        })),
        ("cross_isa_and_fma", json!({"expected_compile_fail_targets": []})),
        ("cross_isa_and_fma", json!({
            "fma_only_divergence_counts": {"SSE2": 0, "SSSE3": 0, "SSE4": 0, "AVX2": 2, "AVX3": 5}
        })),
        ("cross_isa_and_fma", json!({
            "evidence": "https://github.com/turian/verifyzimtohrli/issues/307#issuecomment-1"
        })),
        ("sanitizer_fuzz", json!({"guarded_domain_executions": 303_879})),
        ("sanitizer_fuzz", json!({"planted_controls_caught": 4, "planted_controls_total": 4})),
        ("stochastic_rounding", json!({"highway_sse2_ops_matched_emu128_within_pct": 0.0})),
        ("numerical_stability_sanitizer", json!({"planted_controls_caught": 3, "planted_controls_total": 3})),
        ("numerical_stability_sanitizer", json!({"bit_exact_cases": 9, "bit_exact_total": 9})),
        ("numerical_stability_sanitizer", json!({"compile_seconds": 3.72})),
        ("numerical_stability_sanitizer", json!({
            "evidence": "https://github.com/turian/verifyzimtohrli/actions/runs/1"
        })),
        ("bidirectional_torch_mirror", json!({"cpu_cases": 29, "cuda_cases": 31})),
        ("bidirectional_torch_mirror", json!({"cpu_cases": 29, "cases_total": 61})),
    ] {
        let mut edited = base.clone();
        for (field, value) in edits.as_object().unwrap() {
            assert_ne!(edited["lanes"][lane][field], *value, "{lane}.{field}");
            edited["lanes"][lane][field] = value.clone();
        }
        assert_eq!(
            check_pin_summary(PINS_BYTES, &serde_json::to_vec(&edited).unwrap()).unwrap_err(),
            "characterization counts disagree with the recorded evidence",
            "{lane} {edits}"
        );
    }
    check_pin_summary(PINS_BYTES, SUMMARY_BYTES).unwrap();
}

#[test]
fn check_pin_summary_rejects_case_count_overflow_and_single_field_mutations() {
    let base: Value = serde_json::from_slice(SUMMARY_BYTES).unwrap();
    let assert_rejects = |mutated: &Value, expected_err: &str, label: &str| {
        let bytes = serde_json::to_vec(mutated).unwrap();
        let actual = check_pin_summary(PINS_BYTES, &bytes)
            .expect_err(&format!("{label} unexpectedly passed"));
        assert_eq!(actual, expected_err, "unexpected error for {label}");
    };

    // Regression test for cargo-fuzz addition overflow in mirror.cpu_cases + mirror.cuda_cases:
    // both overflow-checked (panic) and unchecked release (wraparound) paths must fail closed.
    let mut overflow_zero = base.clone();
    overflow_zero["lanes"]["bidirectional_torch_mirror"]["cpu_cases"] = json!(1_u64 << 63);
    overflow_zero["lanes"]["bidirectional_torch_mirror"]["cuda_cases"] = json!(1_u64 << 63);
    overflow_zero["lanes"]["bidirectional_torch_mirror"]["cases_total"] = json!(0_u64);
    assert_rejects(
        &overflow_zero,
        "bidirectional torchzimtohrli mirror lane did not pass",
        "mirror_case_count_overflow_to_zero",
    );

    let mut overflow_wrap = base.clone();
    overflow_wrap["lanes"]["bidirectional_torch_mirror"]["cpu_cases"] = json!(u64::MAX);
    overflow_wrap["lanes"]["bidirectional_torch_mirror"]["cuda_cases"] = json!(2_u64);
    overflow_wrap["lanes"]["bidirectional_torch_mirror"]["cases_total"] = json!(1_u64);
    assert_rejects(
        &overflow_wrap,
        "bidirectional torchzimtohrli mirror lane did not pass",
        "mirror_case_count_overflow_wraparound",
    );

    // One empty device whose counts still add up: only the zero check can reject it here.
    let total = &base["lanes"]["bidirectional_torch_mirror"]["cases_total"];
    for (empty, full) in [("cpu_cases", "cuda_cases"), ("cuda_cases", "cpu_cases")] {
        let mut m = base.clone();
        m["lanes"]["bidirectional_torch_mirror"][empty] = json!(0);
        m["lanes"]["bidirectional_torch_mirror"][full] = total.clone();
        assert_rejects(
            &m,
            "bidirectional torchzimtohrli mirror lane did not pass",
            &format!("mirror {empty} empty with a consistent sum"),
        );
    }

    // Hex digest validation (length + lowercase hex character class).
    for (field, bad_val) in [
        ("pins_sha256", "ABCD"),
        ("google_archive_sha256", &"Z".repeat(64)),
        ("highway_archive_sha256", &"a".repeat(63)),
    ] {
        let mut m = base.clone();
        m[field] = json!(bad_val);
        assert_rejects(&m, "summary digest must be 64-character lowercase hex", field);
    }

    // Issue URL validation (empty suffix, non-digit suffix, wrong prefix).
    for (field, bad_url) in [
        ("source_issue", "https://github.com/turian/verifyzimtohrli/issues/"),
        ("source_issue", "https://github.com/turian/verifyzimtohrli/issues/307x"),
        ("pin_bump_lanes_issue", "https://github.com/turian/verifyzimtohrli/issues/abc"),
    ] {
        let mut m = base.clone();
        m[field] = json!(bad_url);
        assert_rejects(&m, "summary issue link must be a GitHub issue URL", field);
    }

    // Comment URL validation (empty/non-digit issue number or comment id).
    for bad_url in [
        "https://github.com/turian/verifyzimtohrli/issues/#issuecomment-123",
        "https://github.com/turian/verifyzimtohrli/issues/307x#issuecomment-123",
        "https://github.com/turian/verifyzimtohrli/issues/307#issuecomment-",
        "https://github.com/turian/verifyzimtohrli/issues/307#issuecomment-123x",
    ] {
        let mut m = base.clone();
        m["lanes"]["cross_isa_and_fma"]["evidence"] = json!(bad_url);
        assert_rejects(
            &m,
            "characterization lane missing valid GitHub evidence comment URL",
            bad_url,
        );
    }
    // One lane cites its workflow run instead of a comment.
    for run in ["", "1x"] {
        let bad_url = format!("https://github.com/turian/verifyzimtohrli/actions/runs/{run}");
        let mut m = base.clone();
        m["lanes"]["numerical_stability_sanitizer"]["evidence"] = json!(bad_url);
        assert_rejects(
            &m,
            "characterization lane missing valid GitHub evidence comment URL",
            &bad_url,
        );
    }

    // Pin metadata field mismatches (highway_archive_sha256).
    let mut bad_hwy = base.clone();
    bad_hwy["highway_archive_sha256"] = json!("0".repeat(64));
    assert_rejects(
        &bad_hwy,
        "summary pin metadata disagrees with adapters/reference/pins.json",
        "highway_archive_sha256_mismatch",
    );

    // Single-field negative controls across all five characterization lanes.
    let lane_cases: Vec<(&str, &str, Value, &str)> = vec![
        ("cross_isa_and_fma", "baseline", json!("gcc_AVX2"), "cross-ISA / FMA characterization lane did not pass"),
        ("cross_isa_and_fma", "verified_targets", json!(["AVX2"]), "cross-ISA / FMA characterization lane did not pass"),
        ("cross_isa_and_fma", "identical_pair_zero_count", json!(9), "cross-ISA / FMA characterization lane did not pass"),
        ("cross_isa_and_fma", "identical_pair_total", json!(0), "cross-ISA / FMA characterization lane did not pass"),
        ("cross_isa_and_fma", "sse2_to_sse4_divergence_count", json!(1), "cross-ISA / FMA characterization lane did not pass"),
        ("cross_isa_and_fma", "silence_cancellation_quantum_bits", json!("00000000"), "cross-ISA / FMA characterization lane did not pass"),
        ("cross_isa_and_fma", "fpe_traps_on_remaining_finite_pairs", json!(1), "cross-ISA / FMA characterization lane did not pass"),
        ("cross_isa_and_fma", "finite_pairs_without_traps", json!(0), "cross-ISA / FMA characterization lane did not pass"),
        ("sanitizer_fuzz", "status", json!("failed"), "sanitizer fuzz characterization lane did not pass"),
        ("sanitizer_fuzz", "single_target_compile_seconds", json!(0.0), "sanitizer fuzz characterization lane did not pass"),
        ("sanitizer_fuzz", "planted_controls_caught", json!(2), "sanitizer fuzz characterization lane did not pass"),
        ("sanitizer_fuzz", "planted_controls_total", json!(0), "sanitizer fuzz characterization lane did not pass"),
        ("sanitizer_fuzz", "guarded_domain_executions", json!(0), "sanitizer fuzz characterization lane did not pass"),
        ("sanitizer_fuzz", "guarded_domain_crashes", json!(1), "sanitizer fuzz characterization lane did not pass"),
        ("stochastic_rounding", "status", json!("failed"), "stochastic rounding characterization lane did not pass"),
        ("stochastic_rounding", "planted_controls_passed", json!(false), "stochastic rounding characterization lane did not pass"),
        ("stochastic_rounding", "highway_sse2_ops_matched_emu128_within_pct", json!(-0.1), "stochastic rounding characterization lane did not pass"),
        ("stochastic_rounding", "silence_zero_max_distance_bits", json!("00000000"), "stochastic rounding characterization lane did not pass"),
        ("numerical_stability_sanitizer", "status", json!("failed"), "numerical stability sanitizer lane did not pass"),
        ("numerical_stability_sanitizer", "compile_seconds", json!(0.0), "numerical stability sanitizer lane did not pass"),
        ("numerical_stability_sanitizer", "planted_controls_caught", json!(1), "numerical stability sanitizer lane did not pass"),
        ("numerical_stability_sanitizer", "planted_controls_total", json!(0), "numerical stability sanitizer lane did not pass"),
        ("numerical_stability_sanitizer", "invalid_shadow_loads", json!(1), "numerical stability sanitizer lane did not pass"),
        ("numerical_stability_sanitizer", "bit_exact_cases", json!(0), "numerical stability sanitizer lane did not pass"),
        ("numerical_stability_sanitizer", "bit_exact_total", json!(0), "numerical stability sanitizer lane did not pass"),
        ("bidirectional_torch_mirror", "status", json!("failed"), "bidirectional torchzimtohrli mirror lane did not pass"),
        ("bidirectional_torch_mirror", "modal_app", json!("bad-123"), "bidirectional torchzimtohrli mirror lane did not pass"),
        ("bidirectional_torch_mirror", "modal_app", json!("ap-"), "bidirectional torchzimtohrli mirror lane did not pass"),
        ("bidirectional_torch_mirror", "modal_function", json!("bad-123"), "bidirectional torchzimtohrli mirror lane did not pass"),
        ("bidirectional_torch_mirror", "modal_function", json!("fu-"), "bidirectional torchzimtohrli mirror lane did not pass"),
        ("bidirectional_torch_mirror", "torchzimtohrli_commit", json!("not-a-sha"), "bidirectional torchzimtohrli mirror lane did not pass"),
        ("bidirectional_torch_mirror", "devices", json!(["cuda"]), "bidirectional torchzimtohrli mirror lane did not pass"),
        ("bidirectional_torch_mirror", "devices", json!(["cpu"]), "bidirectional torchzimtohrli mirror lane did not pass"),
        ("bidirectional_torch_mirror", "backends", json!(["cuda_fused"]), "bidirectional torchzimtohrli mirror lane did not pass"),
        ("bidirectional_torch_mirror", "backends", json!(["torch"]), "bidirectional torchzimtohrli mirror lane did not pass"),
        ("bidirectional_torch_mirror", "cpu_cases", json!(0), "bidirectional torchzimtohrli mirror lane did not pass"),
        ("bidirectional_torch_mirror", "cuda_cases", json!(0), "bidirectional torchzimtohrli mirror lane did not pass"),
        ("bidirectional_torch_mirror", "public_cases_rejected_or_bounded", json!(false), "bidirectional torchzimtohrli mirror lane did not pass"),
        ("bidirectional_torch_mirror", "public_hangs_or_ooms", json!(1), "bidirectional torchzimtohrli mirror lane did not pass"),
        ("bidirectional_torch_mirror", "public_unexpected_nans", json!(1), "bidirectional torchzimtohrli mirror lane did not pass"),
    ];
    for (lane, field, val, err) in lane_cases {
        let mut m = base.clone();
        m["lanes"][lane][field] = val;
        assert_rejects(&m, err, &format!("{lane}.{field}"));
    }

    // Zero-total edge cases where caught == total == 0 must still fail.
    for (lane, caught_field, total_field, err) in [
        ("cross_isa_and_fma", "identical_pair_zero_count", "identical_pair_total", "cross-ISA / FMA characterization lane did not pass"),
        ("sanitizer_fuzz", "planted_controls_caught", "planted_controls_total", "sanitizer fuzz characterization lane did not pass"),
        ("numerical_stability_sanitizer", "planted_controls_caught", "planted_controls_total", "numerical stability sanitizer lane did not pass"),
        ("numerical_stability_sanitizer", "bit_exact_cases", "bit_exact_total", "numerical stability sanitizer lane did not pass"),
    ] {
        let mut m = base.clone();
        m["lanes"][lane][caught_field] = json!(0);
        m["lanes"][lane][total_field] = json!(0);
        assert_rejects(&m, err, &format!("{lane}.zero_total"));
    }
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
#[ignore = "another test starts it as a child process"]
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
#[ignore = "another test starts it as a child process"]
fn planted_pipe_burst_child() {
    let stdout_len: usize = match std::env::var("VERIFYZIMTOHRLI_PIPE_STDOUT_BYTES") {
        Ok(val) => val.parse().expect("valid stdout byte count"),
        Err(_) => return,
    };
    let stderr_len: usize = std::env::var("VERIFYZIMTOHRLI_PIPE_STDERR_BYTES")
        .ok()
        .map_or(0, |val| val.parse().expect("valid stderr byte count"));

    std::thread::scope(|scope| {
        let out_writer = scope.spawn(move || {
            let mut out = std::io::stdout().lock();
            let block = [b'O'; 4096];
            let mut remaining = stdout_len;
            while remaining > 0 {
                let n = remaining.min(block.len());
                if out.write_all(&block[..n]).is_err() {
                    return;
                }
                remaining -= n;
            }
            let _ = out.flush();
        });
        let err_writer = scope.spawn(move || {
            let mut err = std::io::stderr().lock();
            let block = [b'E'; 4096];
            let mut remaining = stderr_len;
            while remaining > 0 {
                let n = remaining.min(block.len());
                if err.write_all(&block[..n]).is_err() {
                    return;
                }
                remaining -= n;
            }
            let _ = err.flush();
        });
        let _ = out_writer.join();
        let _ = err_writer.join();
    });
    std::process::exit(0);
}

#[test]
fn guarded_subprocess_drains_large_stdout_stderr_and_simultaneous_output() {
    let exe = std::env::current_exe().unwrap();
    let burst_bytes: usize = 256 * 1024; // > 128 KiB, exceeds typical 64 KiB OS pipe buffer.
    let burst_str = burst_bytes.to_string();

    for (label, out_bytes, err_bytes) in [
        ("large_stdout", burst_bytes, 0_usize),
        ("large_stderr", 0_usize, burst_bytes),
        ("simultaneous_stdout_and_stderr", burst_bytes, burst_bytes),
    ] {
        let out_str = if out_bytes == burst_bytes {
            burst_str.as_str()
        } else {
            "0"
        };
        let err_str = if err_bytes == burst_bytes {
            burst_str.as_str()
        } else {
            "0"
        };
        let outcome = run_guarded(
            &exe,
            &["--exact", "planted_pipe_burst_child", "--ignored", "--nocapture"],
            &[
                ("VERIFYZIMTOHRLI_PIPE_STDOUT_BYTES", out_str),
                ("VERIFYZIMTOHRLI_PIPE_STDERR_BYTES", err_str),
            ],
            512 * 1024 * 1024,
            Duration::from_secs(5),
        )
        .unwrap();

        match outcome {
            GuardedOutcome::Exited(output) => {
                assert!(
                    output.status.success(),
                    "{label}: child failed with {:?}",
                    output.status
                );
                let expected_out_tail = vec![b'O'; out_bytes];
                assert!(
                    output.stdout.ends_with(&expected_out_tail),
                    "{label}: stdout missing expected {out_bytes}-byte payload (len={})",
                    output.stdout.len()
                );
                assert_eq!(
                    output.stderr.len(),
                    err_bytes,
                    "{label}: stderr length mismatch"
                );
                assert!(
                    output.stderr.iter().all(|&b| b == b'E'),
                    "{label}: unexpected stderr payload byte"
                );
            }
            other => panic!("{label}: expected Exited without pipe deadlock, got {other:?}"),
        }
    }
}

#[test]
fn guarded_subprocess_enforces_exact_and_over_cap_output_limits() {
    let exe = std::env::current_exe().unwrap();
    assert_eq!(
        run_guarded_with_output_limit(&exe, &[], &[], 1024, Duration::from_secs(1), 0).unwrap_err(),
        "guard limits must be positive"
    );

    // Exact stdout cap passes; single-byte overage fails closed with OutputLimitExceeded.
    let exact_stdout = run_guarded_with_output_limit(
        Path::new("head"),
        &["-c", "1024", "/dev/zero"],
        &[],
        256 * 1024 * 1024,
        Duration::from_secs(5),
        1024,
    )
    .unwrap();
    match exact_stdout {
        GuardedOutcome::Exited(output) => {
            assert!(output.status.success());
            assert_eq!(output.stdout.len(), 1024);
            assert!(output.stderr.is_empty());
        }
        other => panic!("exact stdout cap unexpectedly failed: {other:?}"),
    }

    let over_stdout = run_guarded_with_output_limit(
        Path::new("head"),
        &["-c", "1025", "/dev/zero"],
        &[],
        256 * 1024 * 1024,
        Duration::from_secs(5),
        1024,
    )
    .unwrap();
    match over_stdout {
        GuardedOutcome::OutputLimitExceeded {
            stream,
            stdout,
            limit_bytes,
            ..
        } => {
            assert_eq!(stream, "stdout");
            assert_eq!(limit_bytes, 1024);
            assert!(stdout.len() <= 1024);
        }
        other => panic!("over-cap stdout expected OutputLimitExceeded, got {other:?}"),
    }

    // Exact stderr cap passes; single-byte overage fails closed with OutputLimitExceeded.
    let exact_stderr = run_guarded_with_output_limit(
        &exe,
        &["--exact", "planted_pipe_burst_child", "--ignored", "--nocapture"],
        &[
            ("VERIFYZIMTOHRLI_PIPE_STDOUT_BYTES", "0"),
            ("VERIFYZIMTOHRLI_PIPE_STDERR_BYTES", "1024"),
        ],
        512 * 1024 * 1024,
        Duration::from_secs(5),
        1024,
    )
    .unwrap();
    match exact_stderr {
        GuardedOutcome::Exited(output) => {
            assert!(output.status.success());
            assert_eq!(output.stderr.len(), 1024);
        }
        other => panic!("exact stderr cap unexpectedly failed: {other:?}"),
    }

    let over_stderr = run_guarded_with_output_limit(
        &exe,
        &["--exact", "planted_pipe_burst_child", "--ignored", "--nocapture"],
        &[
            ("VERIFYZIMTOHRLI_PIPE_STDOUT_BYTES", "0"),
            ("VERIFYZIMTOHRLI_PIPE_STDERR_BYTES", "1025"),
        ],
        512 * 1024 * 1024,
        Duration::from_secs(5),
        1024,
    )
    .unwrap();
    match over_stderr {
        GuardedOutcome::OutputLimitExceeded {
            stream,
            stderr,
            limit_bytes,
            ..
        } => {
            assert_eq!(stream, "stderr");
            assert_eq!(limit_bytes, 1024);
            assert!(stderr.len() <= 1024);
        }
        other => panic!("over-cap stderr expected OutputLimitExceeded, got {other:?}"),
    }
}

#[test]
#[cfg(unix)]
fn guarded_subprocess_closes_inherited_pipes_after_leader_exit() {
    // The leader exits first. Without group cleanup the reader of the
    // inherited pipe cannot finish until the background sleep ends.
    for overflow in [false, true] {
        let command = if overflow {
            "sleep 8 & printf 'too much'; exit 0"
        } else {
            "sleep 8 & exit 0"
        };
        let start = std::time::Instant::now();
        let outcome = run_guarded_with_output_limit(
            Path::new("/bin/sh"),
            &["-c", command],
            &[],
            1024 * 1024 * 1024,
            Duration::from_millis(500),
            4,
        )
        .unwrap();
        assert!(start.elapsed() < Duration::from_secs(4));
        if overflow {
            assert!(matches!(
                outcome,
                GuardedOutcome::OutputLimitExceeded { stream: "stdout", ref stdout, .. }
                    if stdout == b"too "
            ));
        } else {
            assert!(matches!(outcome, GuardedOutcome::TimedOut));
        }
    }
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
    // an allocate-until-fail child cleanly with exit 42 or SIGKILL/SIGABRT.
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::ExitStatusExt;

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
                let expected = matches!(output.status.code(), Some(42))
                    || matches!(output.status.signal(), Some(9 | 6));
                assert!(
                    expected,
                    "RLIMIT_AS canary returned unexpected status {:?} (expected exit 42, SIGKILL, or SIGABRT)",
                    output.status
                );
            }
            GuardedOutcome::TimedOut => {
                panic!("RLIMIT_AS allocate-until-fail canary timed out instead of failing fast");
            }
            GuardedOutcome::OutputLimitExceeded { .. } => {
                panic!("RLIMIT_AS allocate-until-fail canary exceeded output limit");
            }
        }
    }
}

// Check complete adjacent statements within a named production function.
// A timeout in another worker or a commented-out limit cannot satisfy this check.
fn guarded_call(source: &str, function: &str, call: &str) -> bool {
    let mut lines = source.lines().skip_while(|line| *line != function);
    if lines.next().is_none() {
        return false;
    }
    let body: Vec<_> = lines
        .take_while(|line| line.is_empty() || line.starts_with(' '))
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    let expected: Vec<_> = call.trim().lines().map(str::trim).collect();
    body.windows(expected.len()).any(|window| window == expected)
}

#[test]
fn native_scoring_entry_points_enforce_rlimit_as_and_timeouts() {
    const ODAQ: &str = r#"cmd = [sys.executable, "-I", "-B", __file__, "--odaq-worker", str(directory), expected]
        child = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            check=False,
            timeout=ODAQ_TIMEOUT_SECS,
            preexec_fn=rlimit_as_preexec(WORKER_RLIMIT_AS_BYTES),
        )"#;
    const SSSE3: &str = r#"child = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            __file__,
            "--score-worker",
            pin,
            hashes["pyohrli.py"],
            hashes[observe.EXT],
        ],
        stdout=subprocess.PIPE,
        check=False,
        timeout=observe.ODAQ_TIMEOUT_SECS,
        preexec_fn=observe.rlimit_as_preexec(observe.WORKER_RLIMIT_AS_BYTES),
    )"#;
    let odaq = |source| guarded_call(source, "def measure_odaq(directory, expected):", ODAQ);
    let ssse3 = |source| guarded_call(source, "def main(pin):", SSSE3);
    assert!(odaq(OBSERVE_PY));
    assert!(ssse3(SSSE3_PY));
    assert!(guarded_call(
        OBSERVE_PY, "def odaq_worker(directory, expected):",
        "apply_rlimit_as(WORKER_RLIMIT_AS_BYTES)",
    ));
    assert!(guarded_call(
        SSSE3_PY, "def score_worker(pin, pyohrli_sha, ext_sha):",
        "observe.apply_rlimit_as(observe.WORKER_RLIMIT_AS_BYTES)",
    ));

    // Retain every identifier, but disconnect one limit from each call.
    let no_timeout = OBSERVE_PY.replace("timeout=ODAQ_TIMEOUT_SECS,", "# timeout=ODAQ_TIMEOUT_SECS,");
    let no_limit = SSSE3_PY.replace("preexec_fn=observe.", "# preexec_fn=observe.");
    assert!(!odaq(&no_timeout));
    assert!(!ssse3(&no_limit));

    // The embedded C++ sources contain unindented lines. Anchor each check
    // at the first statement after the source block before it.
    assert!(guarded_call(
        BUILD_RS, "    let alloc_status = run_guarded_status(",
        r#"&mut guarded_command("/tmp/alloc-canary", CANARY_RLIMIT_AS_BYTES),
            Duration::from_secs(CANARY_TIMEOUT_SECS),
        );
        if !alloc_canary_outcome_ok(alloc_status) {"#,
    ));
    const FILTER: &str = r#"run_guarded(
        &mut guarded_adapter_command(
            &["/filter/trace.py", "--check", "/stage/v07-v08.json"],
            WORKER_RLIMIT_AS_BYTES,
        ),
        Duration::from_secs(WORKER_TIMEOUT_SECS),
    );"#;
    let filter = |source| {
        let anchor = r#"    run(compile().args(["/tmp/own-logf.cc", "-o", "/tmp/own-logf"]));"#;
        guarded_call(source, anchor, FILTER)
    };
    assert!(filter(BUILD_RS));
    let no_limit = BUILD_RS.replace("WORKER_RLIMIT_AS_BYTES,", "// WORKER_RLIMIT_AS_BYTES,");
    assert!(!filter(&no_limit));

    // Separate executable tests exercise each Rust command builder. Here
    // we check the production caller, outside those test modules.
    assert!(guarded_call(
        TRIANGLE_RS, "fn worker_args() -> Vec<String> {",
        r#""timeout".to_owned(),
            "--kill-after=5s".to_owned(),
            format!("{WORKER_TIMEOUT_SECS}s"),
            "prlimit".to_owned(),
            format!("--as={WORKER_RLIMIT_AS_BYTES}"),
            "--".to_owned(),"#,
    ));
    assert!(guarded_call(
        PROFILE_REFERENCE_RS, "fn inside() -> io::Result<()> {",
        r#"let score_args = guarded_native_args("/tmp/score", &[], PROFILE_TIMEOUT_SECS);
           let code = profile_cpu::run(&score_args);"#,
    ));
    assert!(guarded_call(
        PROFILE_REFERENCE_RS, "fn inside() -> io::Result<()> {",
        r#"let framing_args =
               guarded_native_args("/stage/native", &["--framing"], FRAMING_TIMEOUT_SECS);
           checked(Command::new(&framing_args[0]).args(&framing_args[1..]))?;"#,
    ));
    assert!(guarded_call(
        PROFILE_REFERENCE_RS,
        "fn guarded_native_args(program: &str, extra_args: &[&str], timeout_secs: u64) -> Vec<OsString> {",
        r#"OsString::from("prlimit"),
            OsString::from(format!("--as={NATIVE_RLIMIT_AS_BYTES}")),"#,
    ));
}
