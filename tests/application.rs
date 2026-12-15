mod support;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, process::Command};
use support::Scratch;

const CHALLENGE: &str = "zimtohrli_challenge_era";
const GOOGLE: &str = "zimtohrli_google_latest";
const TORCH: &str = "torchzimtohrli_0_9_0_bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94";

// One stereo frame in the application writer's float32 RIFF layout.
fn wave(left: f32) -> Vec<u8> {
    let mut bytes = b"RIFF\x3a\0\0\0WAVEfmt \x12\0\0\0\x03\0\x02\0".to_vec();
    bytes.extend(48_000u32.to_le_bytes());
    bytes.extend(384_000u32.to_le_bytes());
    bytes.extend_from_slice(b"\x08\0\x20\0\0\0fact\x04\0\0\0\x01\0\0\0data\x08\0\0\0");
    bytes.extend(left.to_le_bytes());
    bytes.extend(0.0f32.to_le_bytes());
    bytes
}

fn jsonl(rows: &[Value]) -> String {
    rows.iter().map(|row| format!("{row}\n")).collect()
}

#[test]
fn recount_worker_blocks_in_manifest_order_and_preserve_unequal_channels() {
    let scratch = Scratch::new();
    let root = &scratch.0;
    let digest = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
    let input = wave(1.0);
    let outside = wave(-1.25);
    fs::write(root.join("a.wav"), &input).unwrap();
    fs::write(root.join("b.wav"), &outside).unwrap();
    let pair = |key: &str, reference: &str, estimate: &str| {
        let hash = |path: &str| digest(&fs::read(root.join(path)).unwrap());
        json!({
            "pair_key":key, "item_key":null, "role":null,
            "reference_path":reference, "reference_sha256":hash(reference),
            "output_path":estimate, "output_sha256":hash(estimate),
        })
    };
    let pairs = [
        pair("private/key", "a.wav", "a.wav"),
        pair("both", "b.wav", "b.wav"),
        pair("estimate", "a.wav", "b.wav"),
    ];
    let manifest = jsonl(&pairs);
    for name in ["native-pairs", "torch-pairs"] {
        fs::write(root.join(name), &manifest).unwrap();
    }
    let block = |metric: &str, values: [f64; 2]| {
        let mut rows = Vec::new();
        for (i, pair) in pairs.iter().enumerate() {
            let channels = values.map(|x| match i {
                0 => json!({"status":"scored", "value":x, "reason":null}),
                _ => json!({"status":"ineligible", "value":null,
                    "reason":if i == 1 { "reference_samples_outside_unit_range" }
                             else { "estimate_samples_outside_unit_range" }}),
            });
            rows.push(json!({"pair_key":pair["pair_key"], "metric_name":metric,
                             "outputs":{"channel_distances":channels}}));
        }
        rows
    };
    let mut native = block(CHALLENGE, [0.0, 0.0]);
    native.extend(block(GOOGLE, [0.0, 1.0]));
    let torch = block(TORCH, [0.0, 1.0]);
    fs::write(root.join("native"), jsonl(&native)).unwrap();
    let run = || {
        Command::new(env!("CARGO_BIN_EXE_application"))
            .current_dir(root)
            .arg(digest(manifest.as_bytes()))
            .args(["native-pairs", "native", "torch-pairs", "torch"])
            .output()
            .unwrap()
    };
    let compare = |rows: &[Value]| {
        fs::write(root.join("torch"), jsonl(rows)).unwrap();
        let out = run();
        assert!(out.status.success(), "{:?}", out.stderr);
        assert!(out.stderr.is_empty());
        assert!(!String::from_utf8_lossy(&out.stdout).contains("private"));
        serde_json::from_slice::<Value>(&out.stdout).unwrap()
    };
    let clean = compare(&torch);
    assert_eq!(clean["ineligible_pairs"], 2);
    assert_eq!(clean["scored_channels"], 2);
    assert_eq!(clean[GOOGLE]["channel_distances"]["different"], 0);
    assert_eq!(clean[CHALLENGE]["distance"]["max_abs"], 0.5);
    assert_eq!(clean[CHALLENGE]["channel_rms"]["max_abs"], 0.5f64.sqrt());
    let swapped = compare(&block(TORCH, [1.0, 0.0]));
    assert_eq!(swapped[GOOGLE]["channel_distances"]["different"], 2);
    assert_eq!(swapped[GOOGLE]["distance"]["different"], 0);
    assert_eq!(swapped[GOOGLE]["channel_rms"]["different"], 0);
    assert_eq!(compare(&torch), clean);

    let reject = |name: &str, changed: &[u8], reason: &str| {
        let path = root.join(name);
        let original = fs::read(&path).unwrap();
        fs::write(&path, changed).unwrap();
        let out = run();
        assert_eq!(out.status.code(), Some(2));
        assert!(out.stdout.is_empty());
        assert_eq!(out.stderr, format!("BLOCKED {reason}\n").as_bytes());
        fs::write(&path, original).unwrap();
        assert_eq!(compare(&torch), clean);
    };
    reject("torch-pairs", b"{}\n", "staged manifest identity");
    reject("a.wav", &outside, "staged WAV identity");
    reject("torch", jsonl(&torch[1..]).as_bytes(), "worker pair coverage");
    let repeated = jsonl(&torch).replacen(r#""value":0.0"#, r#""value":1.0,"value":0.0"#, 1);
    reject("torch", repeated.as_bytes(), "invalid worker JSONL");
    native.swap(0, 3);
    reject("native", jsonl(&native).as_bytes(), "worker key, order or profile");
    let mut duplicate = torch.clone();
    duplicate[1] = torch[0].clone();
    reject("torch", jsonl(&duplicate).as_bytes(), "worker key, order or profile");
    for (pointer, value, reason) in [
        ("/metric_name", json!(GOOGLE), "worker key, order or profile"),
        ("/outputs/channel_distances", json!([]), "worker channel count"),
        ("/outputs/channel_distances/0/value", json!(null), "invalid worker distance"),
        ("/outputs/channel_distances/0/status", json!("failed"), "missing worker measurement"),
    ] {
        let mut bad = torch.clone();
        *bad[0].pointer_mut(pointer).unwrap() = value;
        reject("torch", jsonl(&bad).as_bytes(), reason);
    }
    let mut bad = torch.clone();
    bad[1]["outputs"] = torch[2]["outputs"].clone();
    reject("torch", jsonl(&bad).as_bytes(), "worker eligibility");
}
