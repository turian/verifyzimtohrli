//! Fuzz targets for the readers that decide a verdict: no malformed input may pass.
//!
//! Each function takes raw fuzzer bytes, runs the reader we ship, and when the reader
//! accepts, checks the accepted document with rules written here. A broken rule panics
//! with a message that starts with `oracle:`. `planted` replaces the reader by one with
//! a single deliberate mistake, which the seeds in `fuzz/seeds` must expose.
//! `tests/fuzz_harness.rs` runs the same functions with stable cargo.
//!
//! Alignment decisions belong to the weekly differential target and are not repeated here.
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use verifyzimtohrli::{
    compare::{Verdict, compare},
    reference_claims::check_pin_summary,
};

#[allow(dead_code)]
#[path = "../scripts/devbox_receipt.rs"]
mod devbox_receipt;

#[allow(dead_code)]
#[path = "../scripts/rust_tests.rs"]
mod rust_tests;

const EXPECTED: &str = include_str!("../fixtures/comparison/expected.json");
const POLICY: &str = include_str!("../fixtures/comparison/policy.json");
const PINS: &str = include_str!("../adapters/reference/pins.json");
const SUMMARY: &str = include_str!("../adapters/reference/characterization-summary.json");

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Turn fuzzer bytes into a document near `seed`, so that mutants get past the parser.
///
/// `=DOCUMENT` replaces the seed. `~OLD|NEW` replaces the first `OLD`. `@` starts a list of
/// splices, each a little-endian offset, a deleted length, an inserted length and the bytes.
/// Any other non-empty input is the document itself.
pub fn mutate(seed: &[u8], data: &[u8]) -> Vec<u8> {
    let Some((&mode, mut rest)) = data.split_first() else {
        return seed.to_vec();
    };
    let mut out = seed.to_vec();
    match mode {
        b'=' => rest.to_vec(),
        b'~' => {
            let Some(bar) = rest.iter().position(|&b| b == b'|') else {
                return out;
            };
            let (old, new) = (&rest[..bar], &rest[bar + 1..]);
            if !old.is_empty()
                && let Some(at) = out.windows(old.len()).position(|w| w == old)
            {
                out.splice(at..at + old.len(), new.iter().copied());
            }
            out
        }
        b'@' => {
            while let [low, high, delete, insert, tail @ ..] = rest {
                let at = usize::from(u16::from_le_bytes([*low, *high])) % (out.len() + 1);
                let end = (at + usize::from(*delete)).min(out.len());
                let take = usize::from(*insert).min(tail.len());
                out.splice(at..end, tail[..take].iter().copied());
                rest = &tail[take..];
            }
            out
        }
        _ => data.to_vec(),
    }
}

/// Look for a repeated object key without the reader's own JSON code. `text` must be valid JSON.
fn repeated_key(text: &[u8]) -> bool {
    let mut objects: Vec<HashSet<String>> = Vec::new();
    let mut at = 0;
    while at < text.len() {
        match text[at] {
            b'{' => objects.push(HashSet::new()),
            b'}' => {
                objects.pop();
            }
            b'"' => {
                let start = at;
                at += 1;
                while text[at] != b'"' {
                    at += if text[at] == b'\\' { 2 } else { 1 };
                }
                let next = text[at + 1..].iter().find(|b| !b.is_ascii_whitespace());
                if next == Some(&b':') {
                    let key = serde_json::from_slice(&text[start..=at]).expect("oracle: key");
                    let object = objects.last_mut().expect("oracle: key outside an object");
                    if !object.insert(key) {
                        return true;
                    }
                }
            }
            _ => {}
        }
        at += 1;
    }
    false
}

fn accepted_json(bytes: &[u8]) -> Value {
    let value: Value = serde_json::from_slice(bytes).expect("oracle: accepted text is not JSON");
    assert!(!repeated_key(bytes), "oracle: accepted a repeated key");
    value
}

/// Replace one data word of the submission and keep its array digest consistent,
/// from the text `|FIELD|INDEX|HEXWORD`.
fn replace_word(text: &[u8]) -> Option<String> {
    let mut parts = std::str::from_utf8(text).ok()?.split('|').skip(1);
    let (name, index, word) = (parts.next()?, parts.next()?.parse::<usize>().ok()?, parts.next()?);
    let mut bundle: Value = serde_json::from_str(EXPECTED).ok()?;
    for part in ["trace", "result"] {
        for field in bundle["cases"][0][part].as_array_mut()? {
            if field["name"] != name {
                continue;
            }
            let data = &mut field["data"];
            let width = if data["dtype"] == "f64" { 8 } else { 4 };
            *data["words"].get_mut(index)? = Value::from(word);
            let mut hash = Sha256::new();
            for word in data["words"].as_array()? {
                let bits = u64::from_str_radix(word.as_str()?, 16).ok()?;
                hash.update(&bits.to_le_bytes()[..width]);
            }
            data["sha256"] = Value::from(format!("{:x}", hash.finalize()));
            return Some(bundle.to_string());
        }
    }
    None
}

fn number(dtype: &str, word: &str) -> f64 {
    let bits = u64::from_str_radix(word, 16).expect("oracle: accepted a word that is not hex");
    match dtype {
        "f32" => f64::from(f32::from_bits(u32::try_from(bits).expect("oracle: wide f32"))),
        "f64" => f64::from_bits(bits),
        "u32" => f64::from(bits as u32),
        "i32" => f64::from(bits as u32 as i32),
        other => panic!("oracle: accepted dtype {other}"),
    }
}

/// What a comparison PASS must mean, from the three accepted documents alone.
fn check_pass(expected: &Value, policy: &Value, actual: &Value) {
    let mut budgets = HashMap::new();
    for rule in policy["budgets"].as_array().expect("oracle: budgets") {
        let allowance = ["absolute", "relative"].map(|key| {
            let v = rule[key].as_f64().expect("oracle: allowance is not a number");
            assert!(v.is_finite() && !v.is_sign_negative(), "oracle: accepted allowance {v}");
            v
        });
        let name = rule["field"].as_str().expect("oracle: budget field");
        assert!(budgets.insert(name, allowance).is_none(), "oracle: two budgets for {name}");
    }
    for key in ["profile", "source_revision", "policy_id", "policy_sha256"] {
        assert_eq!(expected[key], actual[key], "oracle: PASS with a changed {key}");
    }
    let cases = |v: &Value| v["cases"].as_array().expect("oracle: cases").clone();
    let (left, right) = (cases(expected), cases(actual));
    assert!(!left.is_empty(), "oracle: PASS with no case");
    assert_eq!(left.len(), right.len(), "oracle: PASS with a changed case count");
    for (a, b) in left.iter().zip(&right) {
        assert_eq!(a["id"], b["id"], "oracle: PASS with a changed case");
        assert_eq!(a["fixture"], b["fixture"], "oracle: PASS with a changed fixture");
        for part in ["trace", "result"] {
            let fields = |v: &Value| v[part].as_array().expect("oracle: fields").clone();
            let (x, y) = (fields(a), fields(b));
            assert_eq!(x.len(), y.len(), "oracle: PASS with a changed field count");
            for (x, y) in x.iter().zip(&y) {
                assert_eq!(x["name"], y["name"], "oracle: PASS with a changed field");
                assert_eq!(x["required"], y["required"], "oracle: PASS with a changed field");
                assert!(
                    y["authority"] == "measured" || y["authority"] == "derived",
                    "oracle: PASS without an observation"
                );
                let (x_data, y_data) = (&x["data"], &y["data"]);
                for key in ["dtype", "axes", "shape", "origin", "valid"] {
                    assert_eq!(x_data[key], y_data[key], "oracle: PASS with a changed {key}");
                }
                let dtype = x_data["dtype"].as_str().expect("oracle: PASS without data");
                let words = |v: &Value| v["words"].as_array().expect("oracle: words").clone();
                let (p, q) = (words(x_data), words(y_data));
                assert_eq!(p.len(), q.len(), "oracle: PASS with a changed word count");
                let [absolute, relative] = x["name"]
                    .as_str()
                    .and_then(|name| budgets.get(name).copied())
                    .unwrap_or([0.0, 0.0]);
                for (p, q) in p.iter().zip(&q) {
                    let (p, q) = (p.as_str().expect("oracle: word"), q.as_str().expect("oracle: word"));
                    let (u, v) = (number(dtype, p), number(dtype, q));
                    assert!(u.is_finite() && v.is_finite(), "oracle: PASS on a non-finite word");
                    let tolerance = absolute + relative * u.abs();
                    assert!(
                        p == q || (tolerance > 0.0 && (u - v).abs() <= tolerance),
                        "oracle: PASS on {p} against {q} with tolerance {tolerance}"
                    );
                }
            }
        }
    }
}

/// The trace comparison. `a` mutates the submission, `w` replaces one of its words and
/// `p` mutates the policy. Returns whether the reader passed the input.
pub fn comparison(data: &[u8], planted: bool) -> bool {
    let Some((&what, rest)) = data.split_first() else {
        return false;
    };
    let mut expected = EXPECTED.to_owned();
    let mut policy = POLICY.as_bytes().to_vec();
    let actual = match what {
        b'a' => mutate(EXPECTED.as_bytes(), rest),
        b'w' => match replace_word(rest) {
            Some(text) => text.into_bytes(),
            None => return false,
        },
        b'p' => {
            policy = mutate(POLICY.as_bytes(), rest);
            // The verifier owns the expected bundle, so it may name the new policy.
            expected = expected.replace(&sha(POLICY.as_bytes()), &sha(&policy));
            expected.clone().into_bytes()
        }
        _ => return false,
    };
    let report = compare(&sha(expected.as_bytes()), expected.as_bytes(), &policy, &actual, false);
    let mut verdict = report.verdict;
    // Planted mistake: a located numerical difference no longer fails.
    if planted && report.first.is_some() {
        verdict = Verdict::Pass;
    }
    if verdict != Verdict::Pass {
        return false;
    }
    check_pass(
        &accepted_json(expected.as_bytes()),
        &accepted_json(&policy),
        &accepted_json(&actual),
    );
    true
}

const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

fn receipt_pins() -> devbox_receipt::RepoPins {
    devbox_receipt::RepoPins::parse(
        include_str!("../rust-toolchain.toml"),
        include_str!("../lean-toolchain"),
        include_str!("../extraction.toml"),
        PINS,
        "{}",
    )
    .expect("oracle: repository pins")
}

/// A receipt that the verifier accepts, built by the writer the release run uses.
fn passing_receipt(pins: &devbox_receipt::RepoPins) -> Vec<u8> {
    use devbox_receipt::*;
    let steps = REQUIRED_STEPS
        .map(|name| StepRecord {
            name,
            status: "passed",
            duration_s: 1.0,
            exit_code: Some(0),
            signal: None,
        })
        .to_vec();
    let value = build_receipt_value(&ReceiptInput {
        archive_receipt: None,
        commit: COMMIT.into(),
        os: "linux".into(),
        arch: "x86_64".into(),
        run_id: "run-1".into(),
        sandbox: SandboxInfo {
            binary: "/usr/bin/bwrap".into(),
            mode: SANDBOX_MODE.into(),
            sha256: "a".repeat(64),
        },
        toolchains: Toolchains {
            rustc: format!("rustc {} (fixture)", pins.rust_channel),
            cargo: format!("cargo {} (fixture)", pins.rust_channel),
            lean: format!("Lean (version {}, fixture)", pins.lean_version),
            lake: format!("Lake (Lean version {})", pins.lean_version),
        },
        pins: pins.clone(),
        started_utc: "2026-01-01T00:00:00Z".into(),
        finished_utc: "2026-01-01T00:00:06Z".into(),
        setup_duration_s: 1.0,
        run_duration_s: 5.0,
        total_duration_s: 6.0,
        verdict: "PASS",
        steps,
    })
    .expect("oracle: the writer refused the fixture");
    format!("{value}\n").into_bytes()
}

struct Scratch(std::path::PathBuf);

impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("vz-fuzz-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&path).expect("oracle: scratch directory");
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// What a passing or structurally valid devbox receipt must say.
fn check_receipt(bytes: &[u8]) {
    let value = accepted_json(bytes);
    let stripped = bytes.strip_suffix(b"\n").unwrap_or(bytes);
    assert_eq!(stripped, value.to_string().as_bytes(), "oracle: accepted a non-canonical receipt");
    assert_eq!(value["verdict"], "PASS", "oracle: passed another verdict");
    assert_eq!(value["commit"], COMMIT, "oracle: passed another commit");
    assert_eq!(value["schema"], devbox_receipt::SCHEMA, "oracle: passed another schema");
    assert_eq!(value["repository"], devbox_receipt::REPOSITORY, "oracle: passed another repository");
    let steps = value["steps"].as_array().expect("oracle: steps");
    let names: Vec<_> = steps.iter().filter_map(|s| s["name"].as_str()).collect();
    assert_eq!(names, devbox_receipt::REQUIRED_STEPS, "oracle: passed other steps");
    for step in steps {
        assert!(
            step["status"] == "passed" && step["exit_code"] == 0 && step["signal"].is_null(),
            "oracle: passed a step that did not pass: {step}"
        );
    }
}

/// The devbox release receipt. `h` mutates it under the pin of the original, `m` under a
/// pin of the mutant, and `s` mutates the sidecar. Returns whether the reader passed it.
pub fn receipt(data: &[u8], planted: bool) -> bool {
    use devbox_receipt::*;
    let Some((&what, rest)) = data.split_first() else {
        return false;
    };
    let pins = receipt_pins();
    let original = passing_receipt(&pins);
    let mut json = original.clone();
    let mut sidecar = None;
    match what {
        b'h' | b'm' => json = mutate(&original, rest),
        b's' => {
            let good = format_sidecar(&sha(&original), RECEIPT_FILE);
            sidecar = Some(mutate(good.as_bytes(), rest));
        }
        _ => return false,
    }
    let external = sha(if what == b'm' { &json } else { &original });
    // Planted mistake: the reader takes its pin from the receipt it is checking.
    let pin = if planted { sha(&json) } else { external.clone() };
    let dir = Scratch::new();
    let sidecar = sidecar.unwrap_or_else(|| format_sidecar(&sha(&json), RECEIPT_FILE).into_bytes());
    std::fs::write(dir.0.join(RECEIPT_FILE), &json).expect("oracle: write receipt");
    std::fs::write(dir.0.join(SIDECAR_FILE), sidecar).expect("oracle: write sidecar");
    let verified = verify_receipt(&dir.0, COMMIT, &pins, &pin, Some("run-1"));
    let structure = check_receipt_structure(&dir.0, COMMIT, &pins, Some(&pin), None);
    let passed = verified.verdict == devbox_receipt::Verdict::Pass;
    if passed || structure.verdict == StructureVerdict::Valid {
        check_receipt(&json);
        assert_eq!(sha(&json), external, "oracle: passed bytes that differ from the pin");
    }
    passed
}

/// Every record of the original must still be an object, not a positional array.
fn same_records(original: &Value, accepted: &Value) {
    match original {
        Value::Object(fields) => {
            assert!(accepted.is_object(), "oracle: accepted a record without field names");
            for (key, child) in fields {
                if let Some(other) = accepted.get(key) {
                    same_records(child, other);
                }
            }
        }
        Value::Array(items) => {
            let other = accepted.as_array().expect("oracle: accepted a list that is not a list");
            for (child, other) in items.iter().zip(other) {
                same_records(child, other);
            }
        }
        _ => {}
    }
}

/// The reference characterization summary. `s` mutates it and `p` mutates the pins it
/// names. Returns whether the reader accepted it.
pub fn reference_summary(data: &[u8], planted: bool) -> bool {
    let Some((&what, rest)) = data.split_first() else {
        return false;
    };
    let (mut pins, mut summary) = (PINS.as_bytes().to_vec(), SUMMARY.as_bytes().to_vec());
    match what {
        b's' => summary = mutate(&summary, rest),
        b'p' => {
            pins = mutate(&pins, rest);
            summary = SUMMARY.replace(&sha(PINS.as_bytes()), &sha(&pins)).into_bytes();
        }
        _ => return false,
    }
    // Planted mistake: the reader ignores that a lane failed.
    let read = match (planted, std::str::from_utf8(&summary)) {
        (true, Ok(text)) => text.replace("\"failed\"", "\"passed\"").into_bytes(),
        _ => summary.clone(),
    };
    if check_pin_summary(&pins, &read).is_err() {
        return false;
    }
    let accepted = accepted_json(&summary);
    same_records(&accepted_json(SUMMARY.as_bytes()), &accepted);
    // Of the pins, the reader reads only these records and ignores the others.
    let read_pins = serde_json::json!({"downloads": {"google": {}, "highway": {}}});
    same_records(&read_pins, &accepted_json(&pins));
    assert_eq!(accepted["pins_sha256"], sha(&pins), "oracle: accepted other pins");
    let lanes = accepted["lanes"].as_object().expect("oracle: lanes");
    assert_eq!(lanes.len(), 5, "oracle: accepted a missing lane");
    for (name, lane) in lanes {
        assert_eq!(lane["status"], "passed", "oracle: accepted lane {name} that did not pass");
    }
    true
}

/// The verdict `make rust-tests` draws from the output of a successful `cargo test`.
/// Returns whether the reader passed it.
pub fn test_tally(data: &[u8], planted: bool) -> bool {
    let text = String::from_utf8_lossy(data);
    // Planted mistake: the reader ignores the word that reports a failed binary.
    let read = if planted {
        text.replace("test result: FAILED.", "test result: ok.")
    } else {
        text.clone().into_owned()
    };
    let tally = rust_tests::read_results(read.as_bytes(), std::io::sink()).expect("oracle: read");
    if tally.verdict(true).is_err() {
        return false;
    }
    let (mut started, mut finished, mut passed) = (0u64, 0u64, 0u128);
    for line in text.split('\n').map(str::trim_end) {
        let words: Vec<_> = line.split(' ').collect();
        if let ["running", count, "test" | "tests"] = words[..]
            && count.parse::<u64>().is_ok()
        {
            started += 1;
        }
        let Some(result) = line.strip_prefix("test result: ") else {
            continue;
        };
        finished += 1;
        let counts = result.strip_prefix("ok. ").expect("oracle: passed a result that is not ok");
        let count = |label: &str| {
            let mut found = counts.split("; ").filter_map(|part| {
                let (n, name) = part.split_once(' ')?;
                (name == label).then(|| n.parse::<u64>().expect("oracle: unreadable count"))
            });
            let n = found.next().expect("oracle: passed a result without a count");
            assert!(found.next().is_none(), "oracle: passed a repeated count");
            n
        };
        assert_eq!(count("failed"), 0, "oracle: passed a failed test");
        passed += u128::from(count("passed"));
    }
    assert_eq!(started, finished, "oracle: passed a binary without a result");
    assert!(passed > 0, "oracle: passed although no test ran");
    true
}
