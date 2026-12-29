//! Can a special value, an ambiguous record or a late divergence make a checker say PASS?
use serde_json::Value;
use sha2::{Digest, Sha256};
use verifyzimtohrli::compare::{Report, Verdict, compare};
use verifyzimtohrli::hex::to_hex;
use verifyzimtohrli::odaq::{Manifest, score_policy, valid_distance};
use verifyzimtohrli::schema::{Array, Authority, Bundle, Dtype};

const EXPECTED: &[u8] = include_bytes!("../fixtures/comparison/expected.json");
const POLICY: &[u8] = include_bytes!("../fixtures/comparison/policy.json");
const PIN: &str = include_str!("../fixtures/comparison/expected.sha256");

fn sha(bytes: &[u8]) -> String {
    to_hex(Sha256::digest(bytes))
}

fn bundle() -> Bundle {
    serde_json::from_slice(EXPECTED).unwrap()
}

fn submit(actual: &[u8]) -> Report {
    compare(PIN.trim(), EXPECTED, POLICY, actual, false)
}

fn float_arrays(b: &mut Bundle) -> Vec<(String, &mut Array)> {
    let case = &mut b.cases[0];
    let mut out = vec![
        ("fixture.reference".to_string(), &mut case.fixture.reference),
        ("fixture.estimate".to_string(), &mut case.fixture.estimate),
    ];
    for field in case.trace.iter_mut().chain(case.result.iter_mut()) {
        if let Some(a) = field.data.as_mut().filter(|a| matches!(a.dtype, Dtype::F32 | Dtype::F64)) {
            out.push((field.name.clone(), a));
        }
    }
    out
}

// Quiet and signaling NaN of both signs, both infinities, then two finite specials.
fn special(dtype: Dtype) -> [(&'static str, String); 8] {
    let wide = dtype == Dtype::F64;
    let w = |single: u32, double: u64| {
        if wide { format!("{double:016x}") } else { format!("{single:08x}") }
    };
    [
        ("nan", w(0x7fc0_0000, 0x7ff8_0000_0000_0000)),
        ("-nan", w(0xffc0_0000, 0xfff8_0000_0000_0000)),
        ("snan", w(0x7f80_0001, 0x7ff0_0000_0000_0001)),
        ("-snan", w(0xff80_0001, 0xfff0_0000_0000_0001)),
        ("inf", w(0x7f80_0000, 0x7ff0_0000_0000_0000)),
        ("-inf", w(0xff80_0000, 0xfff0_0000_0000_0000)),
        ("-0", w(0x8000_0000, 0x8000_0000_0000_0000)),
        ("subnormal", w(1, 1)),
    ]
}

#[test]
fn special_words_never_pass_on_either_side() {
    assert_eq!(submit(EXPECTED).verdict, Verdict::Pass);
    let count = float_arrays(&mut bundle()).len();
    assert_eq!(count, 5);
    let mut checked = 0;
    for k in 0..count {
        let base = bundle();
        let (dtype, words) = {
            let mut b = base.clone();
            let arrays = float_arrays(&mut b);
            (arrays[k].1.dtype, arrays[k].1.words.len())
        };
        assert!(words > 0);
        let positions = if words == 1 {
            vec![0]
        } else {
            vec![0, words - 1]
        };
        for position in positions {
            for (label, word) in special(dtype) {
                let mut b = base.clone();
                let (name, x) = {
                    let mut arrays = float_arrays(&mut b);
                    let (name, a) = &mut arrays[k];
                    let x = a.values().unwrap()[position];
                    a.words[position] = word.clone();
                    a.rehash().unwrap();
                    (name.clone(), x)
                };
                let bytes = serde_json::to_vec(&b).unwrap();
                let at = format!("{name}[{position}] = {label}");
                let finite = label == "-0" || label == "subnormal";
                for explore in [false, true] {
                    let report = compare(PIN.trim(), EXPECTED, POLICY, &bytes, explore);
                    if finite {
                        // Exact words by default. The policy budgets only `distance`.
                        let y = if label == "-0" { 0.0 } else { f64::from_bits(1) };
                        let y = if dtype == Dtype::F32 && label == "subnormal" {
                            f64::from(f32::from_bits(1))
                        } else {
                            y
                        };
                        let pass = name == "distance"
                            && (y - x).abs() <= 1.0 / 1024.0 + x.abs() / 512.0;
                        let verdict = if pass { Verdict::Pass } else { Verdict::Fail };
                        assert_eq!(report.verdict, verdict, "{at}");
                        if !pass {
                            let first = report.first.as_ref().unwrap();
                            assert_eq!((first.field.as_str(), first.actual_word.as_str()), (name.as_str(), word.as_str()));
                        }
                    } else {
                        assert_eq!(report.verdict, Verdict::Fail, "{at}");
                        assert_eq!(report.compared_words, 0, "{at}");
                        assert!(report.detail.contains("nonfinite"), "{at}: {}", report.detail);
                        // The same word in a re-pinned reference blocks even an identical submission.
                        let pin = sha(&bytes);
                        let blocked = compare(&pin, &bytes, POLICY, &bytes, explore);
                        assert_eq!(blocked.verdict, Verdict::Blocked, "{at}");
                        assert!(blocked.detail.contains("nonfinite"), "{at}");
                    }
                    checked += 1;
                }
            }
        }
    }
    // 4 multi-word arrays * 2 positions + 1 scalar distance * 1 position = 9 positions,
    // 8 special words each, checked in both strict and explore modes (9 * 8 * 2 = 144).
    assert_eq!(checked, (4 * 2 + 1) * 8 * 2);
}

fn policy(budgets: &str) -> String {
    format!(r#"{{"version":1,"id":"analytical-grid-v1","budgets":[{budgets}]}}"#)
}

fn budget(field: &str, absolute: &str, relative: &str) -> String {
    format!(r#"{{"field":"{field}","units":"u","absolute":{absolute},"relative":{relative}}}"#)
}

fn set_word(b: &mut Bundle, word: &str) {
    let distance = b.cases[0].result[0].data.as_mut().unwrap();
    distance.words[0] = word.into();
    distance.rehash().unwrap();
}

// Re-pin the policy and the reference so only the budget rule can decide.
fn judged(policy: &str, expected: impl Fn(&mut Bundle), actual: impl Fn(&mut Bundle)) -> Report {
    let mut b = bundle();
    expected(&mut b);
    b.policy_sha256 = sha(policy.as_bytes());
    let reference = serde_json::to_vec(&b).unwrap();
    actual(&mut b);
    let submission = serde_json::to_vec(&b).unwrap();
    compare(&sha(&reference), &reference, policy.as_bytes(), &submission, false)
}

#[test]
fn budgets_reject_invalid_allowances_and_overflow() {
    let same = |_: &mut Bundle| {};
    let control = policy(&budget("distance", "0.0009765625", "0.001953125"));
    assert_eq!(judged(&control, same, same).verdict, Verdict::Pass);
    for (absolute, relative, detail) in [
        ("-0.0009765625", "0", "invalid or duplicate budget"),
        ("-0", "0", "invalid or duplicate budget"),
        ("0", "-0.0", "invalid or duplicate budget"),
        ("0", "-1e-300", "invalid or duplicate budget"),
        ("1e999", "0", "policy:"),
        ("NaN", "0", "policy:"),
        ("Infinity", "0", "policy:"),
        ("0", "\"0\"", "policy:"),
    ] {
        let report = judged(&policy(&budget("distance", absolute, relative)), same, same);
        assert_eq!(report.verdict, Verdict::Blocked, "{absolute} {relative}");
        assert!(report.detail.starts_with(detail), "{}", report.detail);
    }
    let twice = format!("{},{}", budget("distance", "0", "0"), budget("distance", "0", "0"));
    let unknown = budget("nonexistent", "0", "0");
    let repeated = r#"{"field":"distance","units":"u","absolute":0,"absolute":1,"relative":0}"#;
    for rules in [twice.as_str(), unknown.as_str(), repeated] {
        assert_eq!(judged(&policy(rules), same, same).verdict, Verdict::Blocked, "{rules}");
    }
    // A relative allowance that overflows at the reference value blocks the comparison.
    let overflow = policy(&budget("distance", "0", "1e308"));
    let four = |b: &mut Bundle| set_word(b, "4010000000000000");
    let report = judged(&overflow, four, same);
    assert_eq!(report.verdict, Verdict::Blocked);
    assert!(report.detail.ends_with("budget overflow"));
    assert_eq!(judged(&overflow, same, same).verdict, Verdict::Pass);

    // A zero budget matches exact mode: it rejects a sign flip on zero and a subnormal.
    for absolute in ["0", "0.0"] {
        let zero = policy(&budget("distance", absolute, "0"));
        let negative = |b: &mut Bundle| set_word(b, "8000000000000000");
        let tiny = |b: &mut Bundle| set_word(b, "0000000000000001");
        assert_eq!(judged(&zero, same, negative).verdict, Verdict::Fail, "{absolute}");
        assert_eq!(judged(&zero, negative, negative).verdict, Verdict::Pass, "{absolute}");
        assert_eq!(judged(&zero, same, tiny).verdict, Verdict::Fail, "{absolute}");
    }
}

#[test]
fn ambiguous_or_extended_json_is_rejected_on_both_sides() {
    let compact = serde_json::to_string(&bundle()).unwrap();
    assert_eq!(submit(compact.as_bytes()).verdict, Verdict::Pass);
    let doc: Value = serde_json::from_slice(EXPECTED).unwrap();
    let mut variants: Vec<(&str, Vec<u8>)> = vec![
        ("trailing byte", [EXPECTED, b"x"].concat()),
        ("trailing NUL", [EXPECTED, b"\0"].concat()),
        ("second document", [EXPECTED, b"{}"].concat()),
        ("byte order mark", [b"\xef\xbb\xbf".as_slice(), EXPECTED].concat()),
        ("raw NUL in a string", compact.replacen("supplied-grid", "supplied-grid\u{0}", 1).into_bytes()),
        ("repeated root key", compact.replacen(r#""profile":"#, r#""profile":"supplied-grid","profile":"#, 1).into_bytes()),
        ("repeated array key", compact.replacen(r#""dtype":"#, r#""dtype":"f32","dtype":"#, 1).into_bytes()),
        ("version 1.0", compact.replacen(r#""version":1,"#, r#""version":1.0,"#, 1).into_bytes()),
        ("version -0", compact.replacen(r#""version":1,"#, r#""version":-0,"#, 1).into_bytes()),
        ("version 1e999", compact.replacen(r#""version":1,"#, r#""version":1e999,"#, 1).into_bytes()),
        ("version 2^32 + 1", compact.replacen(r#""version":1,"#, r#""version":4294967297,"#, 1).into_bytes()),
        ("leading zero", compact.replacen(r#""version":1,"#, r#""version":01,"#, 1).into_bytes()),
        ("sample rate 48000.0", compact.replacen(r#""sample_rate":48000"#, r#""sample_rate":48000.0"#, 1).into_bytes()),
    ];
    let mut invalid = compact.replacen("supplied-grid", "supplied-grid~", 1).into_bytes();
    let at = invalid.iter().position(|&c| c == b'~').unwrap();
    invalid[at] = 0xff;
    variants.push(("invalid UTF-8 in a string", invalid));
    let deep = format!(r#"{{"version":1,"cases":{}{}}}"#, "[".repeat(100_000), "]".repeat(100_000));
    variants.push(("deep nesting", deep.into_bytes()));
    for (label, bytes) in &variants {
        assert_ne!(bytes.as_slice(), EXPECTED, "{label}");
        let report = submit(bytes);
        assert_eq!(report.verdict, Verdict::Fail, "{label}: {}", report.detail);
        assert!(report.detail.starts_with("submission: "), "{label}");
        let blocked = compare(&sha(bytes), bytes, POLICY, EXPECTED, false);
        assert_eq!(blocked.verdict, Verdict::Blocked, "{label}");
    }
    // Typed readers stop at the first wrong type. A dynamically typed reader stops at the depth limit.
    let deep = &variants.last().unwrap().1;
    let error = serde_json::from_slice::<Value>(deep).unwrap_err().to_string();
    assert!(error.contains("recursion limit"), "{error}");
    // JSON whitespace, a CRLF layout and a key order change keep the same meaning.
    let crlf = std::str::from_utf8(EXPECTED).unwrap().replace('\n', "\r\n");
    for bytes in [[EXPECTED, b" \r\n\t"].concat(), crlf.into_bytes(), serde_json::to_vec(&doc).unwrap()] {
        assert_eq!(submit(&bytes).verdict, Verdict::Pass);
    }

    // https://github.com/turian/verifyzimtohrli/issues/186: derived readers accept
    // positional arrays, but the JSON Schema requires objects.
    let order = [
        "version", "profile", "source_revision", "policy_id", "policy_sha256",
        "execution", "redistribution", "cases",
    ];
    let positional = Value::Array(order.iter().map(|k| doc[*k].clone()).collect());
    let mut nested = doc.clone();
    let reference = &mut nested["cases"][0]["fixture"]["reference"];
    *reference = Value::Array(
        ["dtype", "axes", "shape", "origin", "valid", "words", "sha256"]
            .iter()
            .map(|k| reference[*k].clone())
            .collect(),
    );
    for substitute in [positional, nested] {
        let bytes = serde_json::to_vec(&substitute).unwrap();
        assert!(serde_json::from_slice::<Bundle>(&bytes).is_ok(), "serde control");
        let report = submit(&bytes);
        assert_eq!(report.verdict, Verdict::Fail, "{substitute}");
        assert!(report.detail.starts_with("submission: "), "{}", report.detail);
    }
}

#[test]
fn score_policy_and_manifest_readers_on_edge_numbers() {
    let rule = |absolute: &str| {
        format!(
            r#"{{"version":1,"id":"p","budgets":[{{"field":"channel_distance","units":"dimensionless","absolute":{absolute},"relative":0}}]}}"#
        )
    };
    let read = |text: &str| score_policy(text.as_bytes());
    assert_eq!(read(&rule("0.5")).unwrap().channel.absolute, 0.5);
    // Integers above 2^53 round to nearest, ties to even, like any decimal.
    assert_eq!(read(&rule("9007199254740993")).unwrap().channel.absolute, 9007199254740992.0);
    // Negative zero is rejected alongside negative and non-finite allowances.
    for bad in ["-0", "-0.0", "1e999", "-1e-320", "NaN", "\"0\"", "0, \"absolute\": 0"] {
        assert!(read(&rule(bad)).is_err(), "{bad}");
    }
    let good = rule("0");
    for bytes in [format!("{good}x"), format!("\u{feff}{good}"), format!("{good}{good}")] {
        assert!(read(&bytes).is_err(), "{bytes}");
    }

    // The ODAQ manifest reader is pinned by digest. It ignores unknown keys
    // but still rejects a repeated known key.
    let manifest = |extra: &str| {
        serde_json::from_str::<Manifest>(&format!(
            r#"{{"version":"odaq-v1-bsu","sample_rate":48000,"pairs":[]{extra}}}"#
        ))
    };
    assert!(manifest("").is_ok());
    assert!(manifest(r#","provider_note":"ignored""#).is_ok());
    assert!(manifest(r#","sample_rate":44100"#).is_err());

    // Distances: a signed zero is accepted by both profiles. A binary32
    // subnormal is a Torch distance but not a Google multiple of 2^-24.
    let tiny = f64::from(f32::from_bits(1));
    for google in [false, true] {
        assert!(valid_distance(-0.0, google));
        assert_eq!(valid_distance(tiny, google), !google);
        for v in [f64::NAN, -f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::from_bits(1)] {
            assert!(!valid_distance(v, google), "{v:e}");
        }
    }
}

fn changed(edit: impl Fn(&mut Bundle)) -> Report {
    let mut b = bundle();
    edit(&mut b);
    submit(&serde_json::to_vec(&b).unwrap())
}

fn put(a: &mut Array, index: usize, word: &str) {
    a.words[index] = word.into();
    a.rehash().unwrap();
}

#[test]
fn first_divergence_is_the_earliest_operand_in_execution_order() {
    // Index zero of the first compared array.
    let report = changed(|b| put(&mut b.cases[0].fixture.reference, 0, "3f800000"));
    let first = report.first.unwrap();
    assert_eq!((first.field.as_str(), first.index.as_slice()), ("fixture.reference", [0, 0].as_slice()));
    assert_eq!(report.compared_words, 1);

    // Two changes in one array: report the earlier storage offset.
    let report = changed(|b| {
        let cost = b.cases[0].trace[0].data.as_mut().unwrap();
        put(cost, 7, "3f800000");
        put(cost, 4, "40000000");
    });
    let first = report.first.unwrap();
    assert_eq!((first.field.as_str(), first.index.as_slice()), ("cost", [1, 1].as_slice()));
    assert_eq!(first.actual_word, "40000000");
    assert_eq!(report.compared_words, 6 + 5);

    // Changes in two fields: the trace precedes the result.
    let report = changed(|b| {
        put(b.cases[0].result[0].data.as_mut().unwrap(), 0, "3ff0000000000000");
        put(b.cases[0].trace[2].data.as_mut().unwrap(), 2, "3f800000");
    });
    let first = report.first.unwrap();
    assert_eq!((first.field.as_str(), first.index.as_slice()), ("path_margin", [2].as_slice()));
    assert_eq!(first.coordinate, [2]);
    assert!(report.path_difference.is_none());
    assert_eq!(report.compared_words, 6 + 9 + 6 + 3);

    // The last operand is the scalar result, with an empty index.
    let report = changed(|b| put(b.cases[0].result[0].data.as_mut().unwrap(), 0, "3ff0000000000000"));
    assert_eq!(report.verdict, Verdict::Fail);
    let first = report.first.unwrap();
    assert_eq!(first.field, "distance");
    assert!(first.index.is_empty() && first.coordinate.is_empty());
    assert_eq!((first.expected, first.actual, first.allowed_error), (0.0, 1.0, 1.0 / 1024.0));
    assert_eq!(report.compared_words, 6 + 9 + 6 + 3 + 1);

    // A longer non-path array fails its layout without numerical operands.
    let report = changed(|b| {
        let margin = b.cases[0].trace[2].data.as_mut().unwrap();
        margin.shape[0] = 4;
        margin.valid[0] = 4;
        margin.words.push("00000000".into());
        margin.rehash().unwrap();
    });
    assert_eq!(report.verdict, Verdict::Fail);
    assert!(report.first.is_none() && report.path_difference.is_none());
    assert_eq!(report.compared_words, 0);
}

#[test]
fn each_coverage_branch_has_its_own_verdict() {
    let gap = |b: &mut Bundle, trace: bool, authority: Authority| {
        let field = if trace { &mut b.cases[0].trace[0] } else { &mut b.cases[0].result[0] };
        field.data = None;
        field.authority = authority;
        field.reason = Some("control".into());
    };
    let mut b = bundle();
    gap(&mut b, true, Authority::Unsupported);
    gap(&mut b, false, Authority::Skipped);
    let bytes = serde_json::to_vec(&b).unwrap();
    for (explore, verdict) in [(false, Verdict::Blocked), (true, Verdict::Unmeasured)] {
        let report = compare(PIN.trim(), EXPECTED, POLICY, &bytes, explore);
        assert_eq!(report.verdict, verdict);
        let statuses: Vec<_> = report.gaps.iter().map(|g| g.status).collect();
        assert_eq!(statuses, [Verdict::Unsupported, Verdict::Skipped]);
    }

    // A derived value cannot stand in for a measured reference observation.
    let measured = |b: &mut Bundle| b.cases[0].result[0].authority = Authority::Measured;
    let mut reference = bundle();
    measured(&mut reference);
    let bytes = serde_json::to_vec(&reference).unwrap();
    let pin = sha(&bytes);
    for (explore, verdict) in [(false, Verdict::Blocked), (true, Verdict::Unmeasured)] {
        let report = compare(&pin, &bytes, POLICY, EXPECTED, explore);
        assert_eq!(report.verdict, verdict);
        assert_eq!(report.gaps[0].reason, "derived value in place of measurement");
    }
    assert_eq!(compare(&pin, &bytes, POLICY, &bytes, false).verdict, Verdict::Pass);
}
