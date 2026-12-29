mod support;

use serde_json::Value;
use sha2::{Digest, Sha256};
use std::process::Command;
use verifyzimtohrli::compare::{Budget, compare, Report, Verdict};
use verifyzimtohrli::hex::to_hex;
use verifyzimtohrli::schema::{Authority, Bundle};

const EXPECTED: &[u8] = include_bytes!("../fixtures/comparison/expected.json");
const POLICY: &[u8] = include_bytes!("../fixtures/comparison/policy.json");
const PIN: &str = include_str!("../fixtures/comparison/expected.sha256");

fn submitted(mutate: impl FnOnce(&mut Bundle), explore: bool) -> Report {
    let mut bundle: Bundle = serde_json::from_slice(EXPECTED).unwrap();
    mutate(&mut bundle);
    let bytes = serde_json::to_vec(&bundle).unwrap();
    compare(PIN.trim(), EXPECTED, POLICY, &bytes, explore)
}

#[test]
fn cli_detects_a_changed_path_despite_equal_scores_then_accepts_the_restored_control() {
    for (file, exit, verdict) in [
        ("expected.json", 0, "PASS"),
        ("changed-path.json", 1, "FAIL"),
        ("expected.json", 0, "PASS"),
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_compare"))
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/comparison"))
            .args([PIN.trim(), "expected.json", "policy.json", file])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(exit), "{}", String::from_utf8_lossy(&out.stderr));
        let report: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(report["verdict"], verdict);
        assert!(report["replay"].as_str().unwrap().contains(file));
        if exit == 1 {
            let first = &report["first"];
            assert_eq!(first["field"], "path");
            assert_eq!(first["index"], serde_json::json!([1, 1]));
            assert_eq!(first["expected_word"], "00000001");
            assert_eq!(first["actual_word"], "00000000");
            assert_eq!(first["path_margin"], 0.0);
            let route = &report["path_difference"];
            assert_eq!(route["step"], 1);
            assert_eq!(route["expected"], serde_json::json!([1, 1]));
            assert_eq!(route["actual"], serde_json::json!([1, 0]));
            assert_eq!(route["expected_margin"], 0.0);
            assert_eq!(route["actual_margin"], 0.0);
            assert!(String::from_utf8_lossy(&out.stderr).contains("path step 1"));
        } else {
            assert!(report["path_difference"].is_null());
        }
    }
}

#[test]
fn both_policy_links_and_expected_bundle_are_pinned() {
    assert_eq!(compare("bad", EXPECTED, POLICY, EXPECTED, false).verdict, Verdict::Blocked);
    assert_eq!(compare(PIN.trim(), EXPECTED, b"{}", EXPECTED, false).verdict, Verdict::Blocked);
    let stale = submitted(|b| b.policy_sha256 = "0".repeat(64), false);
    assert_eq!(stale.verdict, Verdict::Fail);
    assert!(stale.detail.contains("policy"));
}

#[test]
fn validate_all_rows_before_comparing_any_operands() {
    let report = submitted(|b| {
        let case = &mut b.cases[0];
        case.fixture.reference.words[0] = "80000000".into();
        case.fixture.reference.rehash().unwrap();
        case.result[0].data.as_mut().unwrap().sha256 = "0".repeat(64);
    }, false);
    assert_eq!(report.verdict, Verdict::Fail);
    assert_eq!(report.compared_words, 0);
    for change in 0..7 {
        let report = submitted(|b| {
            match change {
                0 => b.cases[0].trace.swap(0, 1),
                1 => b.cases.push(b.cases[0].clone()),
                2 => b.cases[0].trace.clear(),
                3 => b.cases[0].trace[0].required = false,
                4 => b.cases[0].trace[0].data.as_mut().unwrap().axes.swap(0, 1),
                5 => b.profile.push_str("-different"),
                _ => b.cases[0].id.push_str("-different"),
            }
        }, false);
        assert_eq!(report.verdict, Verdict::Fail, "mutation {change}");
        assert_eq!(report.compared_words, 0);
    }
}

#[test]
fn missing_evidence_is_never_a_pass_and_failed_submission_controls_always_fail() {
    for (authority, strict, exploratory) in [
        (Authority::Unavailable, Verdict::Blocked, Verdict::Unmeasured),
        (Authority::Unsupported, Verdict::Blocked, Verdict::Unsupported),
        (Authority::Skipped, Verdict::Blocked, Verdict::Skipped),
        (Authority::Failed, Verdict::Fail, Verdict::Fail),
    ] {
        for (explore, verdict) in [(false, strict), (true, exploratory)] {
            let report = submitted(|b| {
                let field = &mut b.cases[0].trace[1];
                field.data = None;
                field.authority = authority.clone();
                field.reason = Some("control".into());
            }, explore);
            assert_eq!(report.verdict, verdict);
            assert_eq!(report.gaps[0].field, "path");
            assert!(report.compared_words > 0);
        }
    }
}

#[test]
fn exact_words_preserve_signed_zero_and_execution_order() {
    let report = submitted(|b| {
        let case = &mut b.cases[0];
        for arr in [&mut case.fixture.estimate, &mut case.fixture.reference] {
            arr.words[1] = "80000000".into();
            arr.rehash().unwrap();
        }
    }, false);
    let first = report.first.unwrap();
    assert_eq!(first.field, "fixture.reference");
    assert_eq!(first.index, [0, 1]);
    assert_eq!(first.actual_word, "80000000");
}

#[test]
fn zero_tolerance_matches_exact_mode_on_signed_zero() {
    let set_distance = |b: &mut Bundle, word: &str| {
        let arr = b.cases[0].result[0].data.as_mut().unwrap();
        arr.words[0] = word.into();
        arr.rehash().unwrap();
    };
    let judge = |policy: &[u8], expected_word: &str, actual_word: &str| {
        let mut expected: Bundle = serde_json::from_slice(EXPECTED).unwrap();
        expected.policy_sha256 = to_hex(Sha256::digest(policy));
        set_distance(&mut expected, expected_word);
        let expected_bytes = serde_json::to_vec(&expected).unwrap();
        let pin = to_hex(Sha256::digest(&expected_bytes));
        set_distance(&mut expected, actual_word);
        let actual_bytes = serde_json::to_vec(&expected).unwrap();
        compare(&pin, &expected_bytes, policy, &actual_bytes, false)
    };
    let exact_policy = br#"{"version":1,"id":"analytical-grid-v1","budgets":[]}"#;
    let zero_policy = br#"{"version":1,"id":"analytical-grid-v1","budgets":[{"field":"distance","units":"synthetic units","absolute":0.0,"relative":0.0}]}"#;
    let rel_only_policy = br#"{"version":1,"id":"analytical-grid-v1","budgets":[{"field":"distance","units":"synthetic units","absolute":0.0,"relative":0.5}]}"#;

    for policy in [
        exact_policy.as_slice(),
        zero_policy.as_slice(),
        rel_only_policy.as_slice(),
    ] {
        let report = judge(policy, "0000000000000000", "8000000000000000");
        assert_eq!(report.verdict, Verdict::Fail);
        let first = report.first.unwrap();
        assert_eq!(first.field, "distance");
        assert_eq!(first.expected_word, "0000000000000000");
        assert_eq!(first.actual_word, "8000000000000000");
        assert_eq!(first.allowed_error, 0.0);
        assert_eq!(
            judge(policy, "8000000000000000", "8000000000000000").verdict,
            Verdict::Pass
        );
    }
    // Positive tolerance still accepts signed zero within its nonzero budget.
    assert_eq!(
        judge(POLICY, "0000000000000000", "8000000000000000").verdict,
        Verdict::Pass
    );

    // Unified helper semantics: omitted budget enforces exact 0.0 tolerance.
    assert_eq!(Budget::effective_tolerance(None, 0.0), Ok(0.0));
    assert_eq!(Budget::effective_tolerance(None, 1.0), Ok(0.0));
    let explicit = Budget {
        field: "distance".into(),
        units: "dimensionless".into(),
        absolute: 0.125,
        relative: 0.5,
    };
    assert_eq!(Budget::effective_tolerance(Some(&explicit), -2.0), Ok(1.125));
    let overflowing = Budget {
        field: "distance".into(),
        units: "dimensionless".into(),
        absolute: 0.0,
        relative: 2.0,
    };
    assert_eq!(
        Budget::effective_tolerance(Some(&overflowing), f64::MAX),
        Err("budget overflow")
    );
}

#[test]
fn negative_zero_budget_is_blocked_and_never_leaks_negative_zero_allowed_error() {
    let set_distance = |b: &mut Bundle, value: f64| {
        let arr = b.cases[0].result[0].data.as_mut().unwrap();
        arr.words[0] = format!("{:016x}", value.to_bits());
        arr.rehash().unwrap();
    };
    let judge = |policy: &[u8], expected_val: f64, actual_val: f64| {
        let mut expected: Bundle = serde_json::from_slice(EXPECTED).unwrap();
        expected.policy_sha256 = to_hex(Sha256::digest(policy));
        set_distance(&mut expected, expected_val);
        let expected_bytes = serde_json::to_vec(&expected).unwrap();
        let pin = to_hex(Sha256::digest(&expected_bytes));
        set_distance(&mut expected, actual_val);
        let actual_bytes = serde_json::to_vec(&expected).unwrap();
        compare(&pin, &expected_bytes, policy, &actual_bytes, false)
    };
    let make_policy = |absolute: &str, relative: &str| {
        format!(
            r#"{{"version":1,"id":"analytical-grid-v1","budgets":[{{"field":"distance","units":"synthetic units","absolute":{absolute},"relative":{relative}}}]}}"#
        )
        .into_bytes()
    };

    for (abs, rel) in [
        ("5e-324", "-0.0"),
        ("-0.0", "0.0"),
        ("-0.0", "-0.0"),
        ("-1.0", "0.0"),
        ("0.0", "-1.0"),
    ] {
        let policy = make_policy(abs, rel);
        let report = judge(&policy, 0.0, 1.0);
        assert_eq!(report.verdict, Verdict::Blocked, "abs={abs}, rel={rel}");
        assert!(report.detail.contains("invalid or duplicate budget"));
        assert!(report.first.is_none());
        let json = serde_json::to_string(&report).unwrap();
        assert!(!json.contains("\"allowed_error\":-0.0"));
    }

    // Positive control: +0.0/+0.0 is accepted and emits positive zero allowed_error.
    let zero_policy = make_policy("0.0", "0.0");
    let fail = judge(&zero_policy, 0.0, 1.0);
    assert_eq!(fail.verdict, Verdict::Fail);
    assert_eq!(fail.first.unwrap().allowed_error.to_bits(), 0x0000_0000_0000_0000);
    assert_eq!(judge(&zero_policy, 0.0, 0.0).verdict, Verdict::Pass);
}

// Each clause of the budget check must block on its own. A nonfinite number
// cannot reach it: the parser refuses the policy first.
#[test]
fn duplicate_unitless_and_nonfinite_budgets_are_blocked() {
    let rule = |units: &str, absolute: &str| {
        format!(r#"{{"field":"distance","units":"{units}","absolute":{absolute},"relative":0.0}}"#)
    };
    let judge = |rules: &str| {
        let policy =
            format!(r#"{{"version":1,"id":"analytical-grid-v1","budgets":[{rules}]}}"#).into_bytes();
        let mut expected: Bundle = serde_json::from_slice(EXPECTED).unwrap();
        expected.policy_sha256 = to_hex(Sha256::digest(&policy));
        let bytes = serde_json::to_vec(&expected).unwrap();
        let pin = to_hex(Sha256::digest(&bytes));
        compare(&pin, &bytes, &policy, &bytes, false)
    };
    let good = rule("synthetic units", "0.0");
    assert_eq!(judge(&good).verdict, Verdict::Pass);
    for (rules, detail) in [
        (format!("{good},{}", rule("synthetic units", "1.0")), "invalid or duplicate budget"),
        (rule(" ", "0.0"), "invalid or duplicate budget"),
        // `str::trim` keeps a byte order mark, which nobody can see.
        (rule("\u{feff}", "0.0"), "invalid or duplicate budget"),
        (rule("synthetic units", "1e999"), "policy: number out of range"),
    ] {
        let report = judge(&rules);
        assert_eq!(report.verdict, Verdict::Blocked, "{rules}");
        assert!(report.detail.starts_with(detail), "{}", report.detail);
    }
}

#[test]
fn compare_absolute_and_relative_boundaries_including_zero() {
    for reference in [0.0_f64, 1.0] {
        let mut expected: Bundle = serde_json::from_slice(EXPECTED).unwrap();
        let set = |b: &mut Bundle, value: f64| {
            let arr = b.cases[0].result[0].data.as_mut().unwrap();
            arr.words[0] = format!("{:016x}", value.to_bits());
            arr.rehash().unwrap();
        };
        set(&mut expected, reference);
        let bytes = serde_json::to_vec(&expected).unwrap();
        let pin = to_hex(Sha256::digest(&bytes));
        let boundary = reference + 1.0 / 1024.0 + reference / 512.0;
        for (bits, verdict) in [
            (boundary.to_bits() - 1, Verdict::Pass),
            (boundary.to_bits(), Verdict::Pass),
            (boundary.to_bits() + 1, Verdict::Fail),
        ] {
            set(&mut expected, f64::from_bits(bits));
            let actual = serde_json::to_vec(&expected).unwrap();
            let report = compare(&pin, &bytes, POLICY, &actual, false);
            assert_eq!(report.verdict, verdict, "{report:?}");
        }
    }
}

#[test]
fn a_matching_prediction_or_empty_reference_cannot_pass() {
    let predicted = submitted(|b| b.cases[0].result[0].authority = Authority::Predicted, false);
    assert_eq!(predicted.verdict, Verdict::Blocked);
    let mut expected: Bundle = serde_json::from_slice(EXPECTED).unwrap();
    expected.cases[0].trace.clear();
    expected.cases[0].result.clear();
    let bytes = serde_json::to_vec(&expected).unwrap();
    let pin = to_hex(Sha256::digest(&bytes));
    let report = compare(&pin, &bytes, POLICY, &bytes, false);
    assert_eq!(report.verdict, Verdict::Blocked);
    assert!(report.detail.contains("no required observations"));
}

#[test]
fn a_wrong_policy_version_or_id_is_blocked_on_its_own() {
    let judge = |policy: &[u8]| {
        let mut expected: Bundle = serde_json::from_slice(EXPECTED).unwrap();
        expected.policy_sha256 = to_hex(Sha256::digest(policy));
        let bytes = serde_json::to_vec(&expected).unwrap();
        let pin = to_hex(Sha256::digest(&bytes));
        compare(&pin, &bytes, policy, &bytes, false)
    };
    let policy: Value = serde_json::from_slice(POLICY).unwrap();
    assert_eq!(judge(policy.to_string().as_bytes()).verdict, Verdict::Pass);
    for (field, wrong) in [("version", Value::from(2)), ("id", Value::from("another-policy"))] {
        let mut changed = policy.clone();
        changed[field] = wrong;
        let report = judge(changed.to_string().as_bytes());
        assert_eq!(report.verdict, Verdict::Blocked, "{field}");
        assert_eq!(report.detail, "wrong policy version or ID", "{field}");
    }
}

#[test]
fn a_policy_cannot_relax_discrete_paths() {
    let policy = String::from_utf8(POLICY.to_vec()).unwrap().replace("distance", "path");
    let mut expected: Bundle = serde_json::from_slice(EXPECTED).unwrap();
    expected.policy_sha256 = to_hex(Sha256::digest(policy.as_bytes()));
    let bytes = serde_json::to_vec(&expected).unwrap();
    let pin = to_hex(Sha256::digest(&bytes));
    let report = compare(&pin, &bytes, policy.as_bytes(), &bytes, false);
    assert_eq!(report.verdict, Verdict::Blocked);
    assert!(report.detail.contains("exact integer"));
}

#[test]
fn a_rehashed_nonfinite_word_still_fails_preflight() {
    let report = submitted(|b| {
        let distance = b.cases[0].result[0].data.as_mut().unwrap();
        distance.words[0] = "7ff0000000000000".into();
        distance.rehash().unwrap();
    }, false);
    assert_eq!(report.verdict, Verdict::Fail);
    assert!(report.detail.contains("nonfinite"));
    assert_eq!(report.compared_words, 0);
}

#[test]
fn a_failed_reference_blocks_before_judging_the_submission() {
    let mut bundle: Bundle = serde_json::from_slice(EXPECTED).unwrap();
    let path = &mut bundle.cases[0].trace[1];
    path.authority = Authority::Failed;
    path.data = None;
    path.reason = Some("observer failed".into());
    let bytes = serde_json::to_vec(&bundle).unwrap();
    let pin = to_hex(Sha256::digest(&bytes));
    for explore in [false, true] {
        for actual in [EXPECTED, b"{}".as_slice()] {
            let report = compare(&pin, &bytes, POLICY, actual, explore);
            assert_eq!(report.verdict, Verdict::Blocked);
            assert_eq!(report.compared_words, 0);
            let gap = &report.gaps[0];
            assert_eq!(gap.side, "expected");
            assert_eq!(gap.status, Verdict::Blocked);
            assert_eq!(gap.field, "path");
            assert_eq!(gap.reason, "observer failed");
        }
        let report = compare(PIN.trim(), EXPECTED, POLICY, &bytes, explore);
        assert_eq!(report.verdict, Verdict::Fail);
        assert_eq!(report.gaps[0].side, "submission");
    }
}

#[test]
fn cli_attributes_a_malformed_bundle_to_the_correct_side() {
    // The policy is valid JSON but cannot be decoded as a bundle.
    let policy_pin = to_hex(Sha256::digest(POLICY));
    for (pin, expected, submitted, code, verdict, side) in [
        (policy_pin.as_str(), "policy.json", "expected.json", 2, "BLOCKED", "expected bundle"),
        (PIN.trim(), "expected.json", "policy.json", 1, "FAIL", "submission"),
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_compare"))
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/comparison"))
            .args([pin, expected, "policy.json", submitted])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(code));
        let report: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(report["verdict"], verdict);
        assert_eq!(report["compared_words"], 0);
        assert!(report["detail"].as_str().unwrap().starts_with(side));
        assert!(String::from_utf8_lossy(&out.stderr).starts_with(verdict));
    }
}

#[test]
fn first_difference_preserves_later_gaps_and_failed_controls() {
    let mut expected: Bundle = serde_json::from_slice(EXPECTED).unwrap();
    let mut second = expected.cases[0].clone();
    second.id = "second".into();
    expected.cases.push(second);
    let bytes = serde_json::to_vec(&expected).unwrap();
    let pin = to_hex(Sha256::digest(&bytes));
    let mut actual = expected.clone();
    let run = |b: &Bundle, explore| {
        compare(&pin, &bytes, POLICY, &serde_json::to_vec(b).unwrap(), explore)
    };
    assert_eq!(run(&actual, false).verdict, Verdict::Pass);

    let changed: Bundle = serde_json::from_slice(
        include_bytes!("../fixtures/comparison/changed-path.json"),
    ).unwrap();
    actual.cases[0] = changed.cases[0].clone();
    let mismatch = run(&actual, false);
    assert_eq!(mismatch.verdict, Verdict::Fail);
    assert_eq!(mismatch.first.as_ref().unwrap().index, [1, 1]);
    assert_eq!(mismatch.compared_words, 6 + 9 + 4); // samples, costs, then path

    for (i, authority) in [Authority::Unavailable, Authority::Failed].into_iter().enumerate() {
        let result = &mut actual.cases[i].result[0];
        result.data = None;
        result.authority = authority;
        result.reason = Some("control".into());
    }
    for explore in [false, true] {
        let report = run(&actual, explore);
        assert_eq!(report.verdict, Verdict::Fail);
        assert_eq!(report.compared_words, mismatch.compared_words);
        let first = report.first.unwrap();
        assert_eq!(first.field, "path");
        assert_eq!(first.index, [1, 1]);
        assert_eq!(report.gaps.len(), 2);
        assert_eq!(report.gaps[0].status, Verdict::Unmeasured);
        assert_eq!(report.gaps[1].case, "second");
        assert_eq!(report.gaps[1].status, Verdict::Fail);
    }
    assert_eq!(run(&expected, false).verdict, Verdict::Pass);
}

#[test]
fn path_length_failure_preserves_the_first_changed_pair_and_excludes_padding() {
    for (valid, change, step) in [(0, false, 0), (2, false, 2), (2, true, 1)] {
        let report = submitted(
            |b| {
                let trace = &mut b.cases[0].trace;
                let path = trace[1].data.as_mut().unwrap();
                path.valid[0] = valid;
                path.words[2 * valid..].fill("00000000".into());
                if change {
                    path.words[3] = "00000000".into();
                }
                path.rehash().unwrap();
                let margins = trace[2].data.as_mut().unwrap();
                margins.valid[0] = valid;
                if change {
                    margins.words[1] = "3e800000".into(); // 0.25
                }
                margins.rehash().unwrap();
            },
            false,
        );
        assert_eq!(report.verdict, Verdict::Fail);
        assert_eq!(report.compared_words, 0);
        assert!(report.first.is_none());
        let route = report.path_difference.unwrap();
        assert_eq!((route.expected_length, route.actual_length), (3, valid));
        assert_eq!(route.step, step);
        assert_eq!(route.expected, Some([step as u32; 2]));
        assert_eq!(route.actual, change.then_some([1, 0]));
        assert_eq!(route.expected_margin, Some(0.0));
        assert_eq!(route.actual_margin, change.then_some(0.25));
    }
    assert_eq!(submitted(|_| {}, false).verdict, Verdict::Pass);
}

#[test]
fn extra_channel_path_step_has_no_reference_operand_or_margin() {
    let mut b: Bundle = serde_json::from_slice(EXPECTED).unwrap();
    let trace = &mut b.cases[0].trace;
    trace[1].name = "channel.1.path".into();
    trace[2].name = "channel.1.path_margin".into();
    let expected = serde_json::to_vec(&b).unwrap();
    let pin = to_hex(Sha256::digest(&expected));
    let path = b.cases[0].trace[1].data.as_mut().unwrap();
    path.shape[0] = 4;
    path.valid[0] = 4;
    path.words
        .extend(["00000002".to_string(), "00000003".to_string()]);
    path.rehash().unwrap();
    let report = compare(
        &pin,
        &expected,
        POLICY,
        &serde_json::to_vec(&b).unwrap(),
        true,
    );
    assert_eq!(report.verdict, Verdict::Fail);
    let route = report.path_difference.unwrap();
    assert_eq!(route.field, "channel.1.path");
    assert_eq!(route.step, 3);
    assert_eq!(route.expected, None);
    assert_eq!(route.actual, Some([2, 3]));
    assert_eq!(route.expected_margin, None);
    assert_eq!(route.actual_margin, None); // The old three-step vector cannot describe step 3.
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Fault {
    Clean,
    Late,
    Reset,
    Inclusive,
    Floor,
    StaleSuccessor,
    Axial,
    ShiftMargin,
}

// Recompute every observation from the sample words. The hand-derived fixture
// supplies the wire layout, never an intermediate or result of the computation.
fn staged(fault: Fault) -> Bundle {
    use verifyzimtohrli::alignment::{align, nsim};
    use verifyzimtohrli::schema::Dtype;
    let mut b: Bundle =
        serde_json::from_slice(include_bytes!("../fixtures/comparison/staged.json")).unwrap();
    b.execution = format!("Rust running sum and one-band scalar probe {fault:?}");
    let case = &mut b.cases[0];
    assert_eq!(case.fixture.reference, case.fixture.estimate);
    let samples = case.fixture.reference.values().unwrap();
    let mut state = samples[0];
    let (mut before, mut after, mut positive, mut frames) = (vec![], vec![], vec![], vec![]);
    for (i, sample) in samples.iter().enumerate().skip(1) {
        if fault == Fault::Reset && i == 3 {
            state = 0.;
        }
        before.push(state);
        state += sample;
        after.push(state);
        let pass = if fault == Fault::Inclusive {
            state >= 0.
        } else {
            state > 0.
        };
        positive.push(if pass { 1. } else { 0. });
        let floor = if fault == Fault::Floor { 0.5 } else { 0. };
        frames.push(vec![if pass { state as f32 } else { floor }]);
    }

    let mut trace = align(&frames, &frames).unwrap();
    if fault == Fault::StaleSuccessor {
        // Record the previous reference-only cost at the last decision.
        trace.walk[2].costs[1] = trace.walk[1].costs[1];
    }
    let [d, r, e] = trace.walk[2].costs;
    if fault == Fault::Axial && r <= d && r <= e {
        let (i, j) = trace.walk[2].at;
        trace.path[3] = (i + 1, j);
    }
    let mut margins = vec![0.];
    margins.extend(trace.walk.iter().map(|step| step.margin));
    if fault == Fault::ShiftMargin {
        margins.swap(2, 3);
    }
    let score = nsim(&frames, &frames, &trace.path).unwrap();
    assert_eq!(score.distance, 0., "{fault:?}");
    // For this four-step, one-band window each causal sum has divisor four.
    let mut sums = [0.0_f32; 2];
    assert_eq!(score.cells.len(), 4);
    for (&(i, j), cell) in trace.path.iter().zip(&score.cells) {
        sums[0] += frames[i][0];
        sums[1] += frames[j][0];
        assert_eq!(cell.mean, sums.map(|sum| sum / 4.0), "{fault:?}");
    }
    let mut clock: Vec<_> = (1..samples.len()).map(|n| n as f64).collect();
    if fault == Fault::Late {
        *clock.last_mut().unwrap() += 1.;
    }
    let observations = [
        clock,
        before,
        after,
        positive,
        frames.iter().map(|f| f64::from(f[0])).collect(),
        trace.walk.iter().flat_map(|step| step.costs).collect(),
        trace
            .path
            .iter()
            .flat_map(|&(i, j)| [i as f64, j as f64])
            .collect(),
        margins,
        score.cells.iter().map(|c| f64::from(c.mean[0])).collect(),
        vec![score.distance.into()],
        vec![score.distance.into()],
    ];
    assert_eq!(case.trace.len() + case.result.len(), observations.len());
    for (field, values) in case
        .trace
        .iter_mut()
        .chain(&mut case.result)
        .zip(observations)
    {
        let a = field.data.as_mut().unwrap();
        a.words = values
            .into_iter()
            .map(|v| match a.dtype {
                Dtype::U32 => format!("{:08x}", v as u32),
                Dtype::F32 => format!("{:08x}", (v as f32).to_bits()),
                Dtype::F64 => format!("{:016x}", v.to_bits()),
                Dtype::I32 => unreachable!(),
            })
            .collect();
        a.rehash().unwrap();
    }
    b
}

#[test]
fn staged_cli_stops_at_the_first_changed_operand_with_equal_outputs() {
    use Fault::*;
    use serde_json::json;
    let scratch = support::Scratch::new();
    let submission = scratch.0.join("submission.json");
    let pin = include_str!("../fixtures/comparison/staged.sha256").trim();
    let run = |fault| {
        std::fs::write(&submission, serde_json::to_vec(&staged(fault)).unwrap()).unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_compare"))
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/comparison"))
            .args([pin, "staged.json", "staged-policy.json"])
            .arg(&submission)
            .output()
            .unwrap();
        assert_eq!(
            output.status.code(),
            Some(i32::from(fault != Clean)),
            "{output:?}"
        );
        if fault == StaleSuccessor {
            let text = String::from_utf8(output.stderr).unwrap();
            assert!(text.contains("index [2, 1]"));
            assert!(text.contains("coordinate [step=3, candidate=1]"));
        }
        serde_json::from_slice::<Value>(&output.stdout).unwrap()
    };
    let baseline = run(Clean);
    assert_eq!(baseline["verdict"], "PASS");
    assert_eq!(baseline["compared_words"], 57);
    for (fault, field, index, coordinate, count, x, y) in [
        (Late, "frame_sample", json!([3]), json!([3]), 14, 4., 5.),
        (Reset, "sum.before", json!([2]), json!([3]), 17, 1., 0.),
        (Inclusive, "positive", json!([0]), json!([1]), 23, 0., 1.),
        (Floor, "feature", json!([0, 0]), json!([0, 0]), 27, 0., 0.5),
        (
            StaleSuccessor,
            "successors",
            json!([2, 1]),
            json!([3, 1]),
            38,
            0.,
            1.,
        ),
        (Axial, "path", json!([3, 1]), json!([3, 1]), 47, 3., 2.),
        (
            ShiftMargin,
            "path_margin",
            json!([2]),
            json!([2]),
            50,
            1.,
            0.,
        ),
    ] {
        let report = run(fault);
        assert_eq!(report["verdict"], "FAIL");
        assert_eq!(report["compared_words"], count, "{report}");
        let first = &report["first"];
        assert_eq!(first["field"], field);
        assert_eq!(first["index"], index);
        assert_eq!(first["coordinate"], coordinate);
        assert_eq!(first["expected"], x);
        assert_eq!(first["actual"], y);
        assert_eq!(first["allowed_error"], 0.);
        if fault == Reset {
            assert_eq!(first["axes"], json!(["sample"]));
        }
        if fault == StaleSuccessor {
            assert_eq!(first["axes"], json!(["step", "candidate"]));
        }
        if fault == Axial {
            assert_eq!(first["path_margin"], 0.);
            assert_eq!(report["path_difference"]["actual_margin"], 0.);
        }
        assert_eq!(run(Clean), baseline);
    }
}

#[test]
fn staged_cli_preserves_negative_frame_coordinates() {
    use serde_json::json;
    use std::fs;

    let scratch = support::Scratch::new();
    let mut reference: Bundle =
        serde_json::from_slice(include_bytes!("../fixtures/comparison/staged.json")).unwrap();
    let feature = reference.cases[0]
        .trace
        .iter()
        .position(|f| f.name == "feature")
        .unwrap();
    let array = reference.cases[0].trace[feature].data.as_mut().unwrap();
    array.origin = vec![-4, 7];
    let bytes = serde_json::to_vec(&reference).unwrap();
    let pin = to_hex(Sha256::digest(&bytes));
    fs::write(scratch.0.join("expected.json"), bytes).unwrap();
    fs::write(
        scratch.0.join("policy.json"),
        include_bytes!("../fixtures/comparison/staged-policy.json"),
    )
    .unwrap();

    let run = |bundle: &Bundle, code| {
        let bytes = serde_json::to_vec(bundle).unwrap();
        fs::write(scratch.0.join("actual.json"), bytes).unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_compare"))
            .current_dir(&scratch.0)
            .args([pin.as_str(), "expected.json", "policy.json", "actual.json"])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(code));
        let report: Value = serde_json::from_slice(&output.stdout).unwrap();
        (report, String::from_utf8(output.stderr).unwrap())
    };
    let baseline = run(&reference, 0);
    assert_eq!(baseline.0["verdict"], "PASS");
    let mut changed = reference.clone();
    let data = changed.cases[0].trace[feature].data.as_mut().unwrap();
    data.words[2] = "3f800000".into();
    data.rehash().unwrap();
    let (report, text) = run(&changed, 1);
    assert_eq!(report["verdict"], "FAIL");
    let first = &report["first"];
    assert_eq!(first["field"], "feature");
    assert_eq!(first["expected_word"], "00000000");
    assert_eq!(first["actual_word"], "3f800000");
    assert_eq!(first["index"], json!([2, 0]));
    assert_eq!(first["axes"], json!(["frame", "band"]));
    assert_eq!(first["coordinate"], json!([-2, 7]));
    assert!(text.contains("index [2, 0]"));
    assert!(text.contains("coordinate [frame=-2, band=7]"));
    assert!(!text.contains(reference.execution.as_str()));
    assert_eq!(run(&reference, 0), baseline);
}
