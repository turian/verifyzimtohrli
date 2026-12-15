mod support;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, process::Command};
use support::Scratch;

#[test]
fn cli_requires_bound_repeat_and_frozen_inputs_before_reporting_scores() {
    let scratch = Scratch::new();
    let inventory = include_bytes!("../fixtures/synthetic/v1.json");
    let pins = include_bytes!("../adapters/reference/pins.json");
    let google = "570a4b78aec9c0845194a13c75705f237cf953e69531d3c2b7e9f1d15e0974be";
    let sha = |b: &[u8]| format!("{:x}", Sha256::digest(b));
    let mut rows = Vec::new();
    for pair in verifyzimtohrli::synthetic::generate().unwrap() {
        let fixture = &pair.fixture;
        let n = fixture.reference.shape[1];
        let samples = |a: &verifyzimtohrli::schema::Array| {
            a.values()
                .unwrap()
                .into_iter()
                .flat_map(|v| (v as f32).to_le_bytes())
                .collect::<Vec<_>>()
        };
        let x = samples(&fixture.reference);
        let y = samples(&fixture.estimate);
        for (i, (a, b)) in x.chunks(4 * n).zip(y.chunks(4 * n)).enumerate() {
            rows.push(json!({
                "id":pair.id, "channel":i, "samples":n,
                "reference_sha256":sha(a), "estimate_sha256":sha(b), "distance":0.0,
            }));
        }
    }
    let native = json!({
        "schema":"native-smoke-v1", "sample_rate":48000, "dtype":"f32le",
        "build":{"inputs":serde_json::from_slice::<Value>(pins).unwrap(), "google_dispatch":"Highway static SSE2"},
        "profiles":{"google_latest":{"rows":rows,"exit_status":0}},
    });
    let native = serde_json::to_vec(&native).unwrap();
    let repeat = json!({
        "schema":"native-repeat-v1","result":"PASS","pins_sha256":sha(pins),
        "inventory_sha256":sha(inventory), "receipt_sha256":[sha(&native),sha(&native)],
        "score_version":"synthetic-scores-v1",
        "baseline_revision":"217f45e2ec3a92c26873258f1630d1dab09da94d",
        "cross_run":{"status":"MATCH","changed_profiles":[]}, "first_difference":null,
        "profiles":{"google_latest":{"scored":154,"unsupported":0,"changed":0,
            "max_abs":0,"max_ulp":0,"score_sha256":google}},
    });
    let cpu = json!({
        "schema":"torch-cpu-controls-v1","inventory_sha256":sha(inventory),
        "sample_rate":48000,"dtype":"f32le","pairs":129,"channels":154,"benchmark_pairs":0,
        "environment":{"machine":"x86_64","threads":1,"python":"3.13.18","torch":"2.14.1+cpu"},
        "rows":rows, "comparison":{"target_profile":"google_latest","target_score_sha256":google,
            "candidate_score_sha256":google,"exact_digest_match":true,"channel_differences":[]},
    });
    let root = &scratch.0;
    fs::write(root.join("native"), &native).unwrap();
    let reject = |proof: &Value, candidate: &Value, reason: &str| {
        fs::write(root.join("repeat"), proof.to_string()).unwrap();
        fs::write(root.join("candidate"), candidate.to_string()).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_controls"))
            .args(["native", "repeat", "candidate"])
            .current_dir(root)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2));
        assert!(out.stdout.is_empty());
        assert_eq!(
            String::from_utf8(out.stderr).unwrap().trim(),
            format!("BLOCKED {reason}")
        );
    };
    let mut stale = repeat.clone();
    stale["receipt_sha256"][1] = json!("private/path");
    reject(&stale, &cpu, "native repeatability receipt");
    let mut wrong = cpu.clone();
    wrong["rows"][0]["id"] = json!("private/path");
    reject(&repeat, &wrong, "control identity, order or samples");
    wrong = cpu.clone();
    wrong["rows"].as_array_mut().unwrap().pop();
    reject(&repeat, &wrong, "control coverage");
    let mut duplicate = cpu.clone();
    duplicate["rows"][153] = cpu["rows"][152].clone();
    reject(&repeat, &duplicate, "control identity, order or samples");
    let mut reversed = cpu.clone();
    reversed["rows"].as_array_mut().unwrap().swap(152, 153);
    reject(&repeat, &reversed, "control identity, order or samples");
    let mut changed = cpu.clone();
    changed["rows"][153]["estimate_sha256"] = json!("private/path");
    reject(&repeat, &changed, "control identity, order or samples");
    // A plausible-looking success receipt cannot promote all-zero dummy scores.
    reject(&repeat, &cpu, "native score digest");
}
