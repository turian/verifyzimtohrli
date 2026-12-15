//! Mechanical controls only. No score observations or released policy.
mod support;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, path::Path, process::Command};
use support::Scratch;

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn write(dir: &Path, file: &str, value: &Value) -> String {
    let bytes = serde_json::to_vec(value).unwrap();
    fs::write(dir.join(file), &bytes).unwrap();
    hash(&bytes)
}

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
    let mut policy: Value =
        serde_json::from_str(include_str!("../fixtures/comparison/policy.json")).unwrap();
    policy["budgets"][0]["field"] = json!("channel_distance");
    policy["budgets"][0]["units"] = json!("dimensionless");
    let decision = |pin: String| json!({
        "status": "approved", "environment": "private-marker", "justification": "codec control",
        "policy_sha256": pin,
    });
    let cpu = decision(write(dir, "cpu.json", &policy));
    policy["id"] = json!("analytical-grid-cuda-v1");
    let cuda = decision(write(dir, "cuda.json", &policy));
    let registration = json!({
        "schema": "forward-budgets-v1", "profile": "google_latest",
        "pins_sha256": hash(include_bytes!("../adapters/reference/pins.json")),
        "plan_sha256": write(dir, "plan.json", &json!("opaque plan")),
        "grants_sha256": write(dir, "grants.json", &json!("opaque grants")),
        "variability_sha256": write(dir, "variability", &json!("opaque receipt")),
        "cpu_vs_google": cpu, "cuda_vs_google": cuda,
    });
    let pin = write(dir, "registration.json", &registration);
    let baseline = run(dir, &pin, None);
    assert_eq!(baseline["cuda_policy_sha256"], cuda["policy_sha256"]);
    assert_eq!(baseline["cpu_policy_sha256"], cpu["policy_sha256"]);

    let mut changed = policy.clone();
    changed["budgets"][0]["relative"] = json!(0);
    let mut replacement = registration.clone();
    replacement["cuda_vs_google"]["policy_sha256"] = json!(write(dir, "cuda.json", &changed));
    run(dir, &pin, Some("missing or changed score policy"));
    write(dir, "registration.json", &replacement);
    run(dir, &pin, Some("missing or changed registration"));
    write(dir, "cuda.json", &policy);

    let mut wrong_build = registration.clone();
    wrong_build["pins_sha256"] = json!(hash(b"other reference"));
    let wrong_pin = write(dir, "registration.json", &wrong_build);
    run(dir, &wrong_pin, Some("wrong schema, Google profile or reference build"));
    for device in ["cpu_vs_google", "cuda_vs_google"] {
        let mut draft = registration.clone();
        draft.as_object_mut().unwrap().remove(device);
        let missing_pin = write(dir, "registration.json", &draft);
        run(dir, &missing_pin, Some("invalid registration"));
        draft[device] = registration[device].clone();
        draft[device]["status"] = json!("provisional");
        let draft_pin = write(dir, "registration.json", &draft);
        run(dir, &draft_pin, Some("missing approved device decision"));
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
    write(dir, "cuda.json", &policy);
    write(dir, "registration.json", &registration);
    write(dir, "plan.json", &json!("changed plan"));
    run(dir, &pin, Some("missing or changed registration input"));
    write(dir, "plan.json", &json!("opaque plan"));
    assert_eq!(run(dir, &pin, None), baseline);
}
