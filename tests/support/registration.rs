use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, path::Path};
use verifyzimtohrli::hex::to_hex;

pub fn hash(bytes: &[u8]) -> String {
    to_hex(Sha256::digest(bytes))
}

pub fn write(dir: &Path, file: &str, value: &Value) -> String {
    let bytes = serde_json::to_vec(value).unwrap();
    fs::write(dir.join(file), &bytes).unwrap();
    hash(&bytes)
}

pub fn fixture(dir: &Path) -> (Value, Value, Value, Value) {
    let mut policy: Value =
        serde_json::from_str(include_str!("../../fixtures/comparison/policy.json")).unwrap();
    policy["budgets"][0]["field"] = json!("channel_distance");
    policy["budgets"][0]["units"] = json!("dimensionless");
    let decision = |pin: String| {
        json!({
            "status": "approved", "environment": "private-marker", "justification": "codec control",
            "policy_sha256": pin,
        })
    };
    let cpu = decision(write(dir, "cpu.json", &policy));
    let cpu_id = policy["id"].clone();
    policy["id"] = json!("analytical-grid-cuda-v1");
    let cuda = decision(write(dir, "cuda.json", &policy));
    let pairs: Vec<_> = (0..210).map(|i| json!({
        "id": format!("private-marker{}/file{}.wav", i / 7, i % 7),
        "reference_sha256": format!("{:064x}", 1000 + (i / 7) % 22),
        "estimate_sha256": format!("{:064x}", if i >= 154 && i % 7 < 2 { i - 154 } else { i }),
        "channels": 2, "samples_per_channel": 48_000, "ratings": 42, "mos": i % 100,
    })).collect();
    let manifest = json!({"version": "odaq-v1-bsu", "sample_rate": 48_000, "pairs": pairs});
    let registration = json!({
        "schema": "forward-budgets-v1", "profile": "google_latest",
        "pins_sha256": hash(include_bytes!("../../adapters/reference/pins.json")),
        "manifest_sha256": write(dir, "manifest.json", &manifest),
        "grants_sha256": write(dir, "grants.json", &json!("opaque grants")),
        "variability_sha256": write(dir, "variability", &json!("opaque receipt")),
        "cpu_vs_google": cpu, "cuda_vs_google": cuda,
    });
    (registration, manifest, policy, cpu_id)
}
