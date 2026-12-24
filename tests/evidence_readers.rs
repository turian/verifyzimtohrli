//! Every reader that decides a verdict must refuse repeated keys and positional records.
//! We edit one object at a time in a document that the same reader accepts unedited.
mod support;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, process::Command};
use support::Scratch;
use verifyzimtohrli::{
    compare::{Verdict, compare},
    holdout::check_bundle,
    odaq::score_policy,
    reference_claims::check_pin_summary,
};

const EXPECTED: &str = include_str!("../fixtures/comparison/expected.json");
const POLICY: &str = include_str!("../fixtures/comparison/policy.json");
const PINS: &str = include_str!("../adapters/reference/pins.json");
const SUMMARY: &str = include_str!("../adapters/reference/characterization-summary.json");

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn objects(value: &Value, at: String, found: &mut Vec<String>) {
    match value {
        Value::Object(fields) => {
            for (key, child) in fields {
                objects(child, format!("{at}/{key}"), found);
            }
            found.push(at);
        }
        Value::Array(items) => {
            for (i, child) in items.iter().enumerate() {
                objects(child, format!("{at}/{i}"), found);
            }
        }
        _ => {}
    }
}

fn splice(doc: &Value, at: &str, raw: &str) -> String {
    let mut edited = doc.clone();
    *edited.pointer_mut(at).unwrap() = json!("@edit@");
    let text = edited.to_string();
    assert_eq!(text.matches(r#""@edit@""#).count(), 1);
    text.replace(r#""@edit@""#, raw)
}

/// `records` gives the declared field order of each record we rewrite as an array.
/// Serde would decode that array as if the names were present.
fn check(
    reader: &str,
    text: &str,
    records: &[(&str, &str)],
    accepts: impl Fn(&str) -> bool,
) -> Vec<String> {
    let doc: Value = serde_json::from_str(text).unwrap();
    assert!(accepts(&doc.to_string()), "{reader} control");
    let mut wrong = Vec::new();
    let mut at = Vec::new();
    objects(&doc, String::new(), &mut at);
    let mut edits = 0;
    for at in &at {
        let object = doc.pointer(at).unwrap();
        let object_text = object.to_string();
        let rest = &object_text[1..];
        for key in object.as_object().unwrap().keys() {
            // Spell the first copy with an escape so only the decoded names repeat.
            let escaped = format!("\\u{:04x}{}", key.as_bytes()[0], &key[1..]);
            let last = object[key].to_string();
            for name in [key, &escaped] {
                edits += 1;
                if accepts(&splice(&doc, at, &format!(r#"{{"{name}":{last},{rest}"#))) {
                    wrong.push(format!("{reader}: repeated {at}/{name}"));
                }
            }
        }
    }
    for (at, fields) in records {
        let record = doc.pointer(at).unwrap();
        let fields: Vec<_> = fields.split(' ').collect();
        assert_eq!(fields.len(), record.as_object().unwrap().len(), "{reader} {at}");
        let items: Vec<_> = fields.iter().map(|f| record.get(f).unwrap()).collect();
        edits += 1;
        if accepts(&splice(&doc, at, &json!(items).to_string())) {
            wrong.push(format!("{reader}: positional {at}"));
        }
    }
    assert!(edits > 0, "{reader} had nothing to edit");
    println!("{reader}: {edits} edits");
    wrong
}

#[test]
fn readers_refuse_repeated_keys_and_positional_records() {
    let mut wrong = Vec::new();
    let array = "dtype axes shape origin valid words sha256";
    wrong.extend(check(
        "comparison submission",
        EXPECTED,
        &[
            ("", "version profile source_revision policy_id policy_sha256 execution redistribution cases"),
            ("/cases/0", "id fixture trace result"),
            ("/cases/0/fixture", "recipe sample_rate units reference estimate"),
            ("/cases/0/fixture/reference", array),
        ],
        |text| {
            let pin = sha(EXPECTED.as_bytes());
            compare(&pin, EXPECTED.as_bytes(), POLICY.as_bytes(), text.as_bytes(), false).verdict
                == Verdict::Pass
        },
    ));
    wrong.extend(check(
        "comparison policy",
        POLICY,
        &[("", "version id budgets"), ("/budgets/0", "field units absolute relative")],
        |text| {
            let mut bundle: Value = serde_json::from_str(EXPECTED).unwrap();
            bundle["policy_sha256"] = json!(sha(text.as_bytes()));
            let bundle = bundle.to_string();
            let pin = sha(bundle.as_bytes());
            compare(&pin, bundle.as_bytes(), text.as_bytes(), bundle.as_bytes(), false).verdict
                == Verdict::Pass
        },
    ));
    wrong.extend(check(
        "reference summary",
        SUMMARY,
        &[(
            "/lanes/sanitizer_fuzz",
            "status evidence compiler single_target_compile_seconds planted_controls_caught \
             planted_controls_total guarded_domain_executions guarded_domain_crashes",
        )],
        |text| check_pin_summary(PINS.as_bytes(), text.as_bytes()).is_ok(),
    ));
    let scores = json!({"version": 1, "id": "control", "budgets": [
        {"field": "channel_distance", "units": "dimensionless", "absolute": 0.0, "relative": 0.0}
    ]});
    wrong.extend(check(
        "score policy",
        &scores.to_string(),
        &[("", "version id budgets"), ("/budgets/0", "field units absolute relative")],
        |text| score_policy(text.as_bytes()).is_ok(),
    ));

    let scratch = Scratch::new();
    let bundle = scratch.0.join("bundle");
    fs::create_dir(&bundle).unwrap();
    fs::write(bundle.join("LICENSE"), "license").unwrap();
    fs::write(bundle.join("NOTICE"), "notice").unwrap();
    let allowlist = json!({"destination": "wheel", "files": [
        {"path": "LICENSE", "sha256": sha(b"license"), "kind": "license"},
        {"path": "NOTICE", "sha256": sha(b"notice"), "kind": "notice"},
    ]});
    wrong.extend(check(
        "bundle allowlist",
        &allowlist.to_string(),
        &[("", "destination files"), ("/files/0", "path sha256 kind")],
        |text| check_bundle(&bundle, "wheel", text.as_bytes()).is_ok(),
    ));

    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_odaq"))
            .current_dir(&scratch.0)
            .args(args)
            .output()
            .unwrap()
            .status
            .success()
    };
    let ids = (0..210).map(|i| format!("trial{}/file{}.wav", i / 7, i % 7));
    let pairs: Vec<_> = ids.clone().enumerate().map(|(i, id)| json!({
        "id": id, "reference_sha256": "a".repeat(64), "estimate_sha256": format!("{i:064x}"),
        "channels": 2, "samples_per_channel": 48_000, "ratings": 42, "mos": i % 100,
    })).collect();
    let manifest = json!({"version": "odaq-v1-bsu", "sample_rate": 48_000, "pairs": pairs});
    let pin = sha(manifest.to_string().as_bytes());
    fs::write(scratch.0.join("manifest"), manifest.to_string()).unwrap();
    let rows: Vec<_> = ids.enumerate()
        .map(|(i, id)| json!([id, [i as f64 / 256.0, 0.0]])).collect();
    let named = |row: &Value| json!({"id": row[0], "distances": row[1]});
    // One named row keeps the edit list short. The control needs all rows named.
    let scores = |rows: Vec<Value>| json!({
        "version": "odaq-v1-bsu", "manifest_sha256": pin, "profile": "torch", "rows": rows,
    }).to_string();
    let accepts = |text: &str| {
        fs::write(scratch.0.join("scores"), text).unwrap();
        run(&["manifest", &pin, "scores"])
    };
    let good = scores(rows.iter().map(named).collect());
    assert!(accepts(&good), "ODAQ control");
    let mut mixed: Vec<_> = rows.iter().map(named).collect();
    mixed[0] = rows[0].clone();
    if accepts(&scores(mixed)) {
        wrong.push("ODAQ scores: positional /rows/0".into());
    }
    let positional = json!(["odaq-v1-bsu", pin, "torch", null, rows]).to_string();
    if accepts(&positional) {
        wrong.push("ODAQ scores: positional document".into());
    }
    let repeated = good.replacen(r#""profile":"#, r#""profile":"google","profile":"#, 1);
    assert_ne!(repeated, good);
    if accepts(&repeated) {
        wrong.push("ODAQ scores: repeated /profile".into());
    }
    assert!(wrong.is_empty(), "accepted malformed evidence:\n{}", wrong.join("\n"));
}
