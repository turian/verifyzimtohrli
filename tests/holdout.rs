//! Mechanical controls only. None of this generated audio belongs to the real corpus.
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use verifyzimtohrli::holdout::{Counts, check_bundle, check_stage, read_pinned};

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let name = format!("holdout-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed));
        let dir = std::env::temp_dir().join(name);
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn sha(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn stage(root: &Path, words: &[f32]) -> String {
    let data: Vec<_> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
    let hash = sha(&data);
    fs::write(root.join(format!("{hash}.f32le")), data).unwrap();
    hash
}

fn controls(root: &Path) -> (Value, Value) {
    let mut recordings = vec![];
    let mut grants = vec![];
    for i in 0usize..32 {
        let original = sha(format!("original-{i}").as_bytes());
        grants.push(json!({
            "original_sha256": original, "source": format!("recording-{i}"),
            "group": format!("group-{i}"), "credit": "test control",
            "terms": "test-only", "scope": "private-verification", "tuning_overlap": "clear"
        }));
        let channels = if i == 2 { 2 } else { 1 };
        let mut pairs = vec![];
        for (j, condition) in ["identity", "gain", "timing", "coding", "dropout", "reconstruction"]
            .iter()
            .enumerate()
        {
            let x = (6 * i + j + 1) as f32 / 256.0;
            let hash = stage(root, &[x, -x, -x, x][..channels * 2]);
            pairs.push(json!({
                "id": format!("{i}-{j}"), "estimate_sha256": hash,
                "condition": condition, "recipe": "test-only"
            }));
        }
        grants[i]["reference_sha256"] = pairs[0]["estimate_sha256"].clone();
        recordings.push(json!({
            "original_sha256": original, "reference_sha256": pairs[0]["estimate_sha256"],
            "acquisition": "test-only", "preprocessing": "generated",
            "channels": channels, "samples_per_channel": 2,
            "split": if i == 0 { "holdout" } else { "development" },
            "material": if i == 0 { "speech" } else { "music" },
            "density": if i == 0 { "quiet" } else { "dense" },
            "envelope": if i == 0 { "sustained" } else { "transient" },
            "pairs": pairs
        }));
    }
    (json!({"version": "real-v1", "sample_rate": 48000, "recordings": recordings}), json!(grants))
}

fn check(root: &Path, plan: &Value, grants: &Value) -> Result<Counts, String> {
    check_stage(root, &serde_json::to_vec(plan).unwrap(), &serde_json::to_vec(grants).unwrap())
}

#[test]
fn check_counts_grants_and_leakage() {
    let dir = Scratch::new();
    let (mut plan, grants) = controls(&dir.0);
    assert_eq!(
        check(&dir.0, &plan, &grants).unwrap(),
        Counts { sources: 32, pairs: 192, held_groups: 1, held_pairs: 6 }
    );
    let plan_bytes = serde_json::to_vec(&plan).unwrap();
    let grant_bytes = serde_json::to_vec(&grants).unwrap();
    let plan_file = dir.0.join("plan.json");
    let grant_file = dir.0.join("grants.json");
    fs::write(&plan_file, &plan_bytes).unwrap();
    fs::write(&grant_file, &grant_bytes).unwrap();
    let run = |pin: String| {
        Command::new(env!("CARGO_BIN_EXE_holdout"))
            .arg("stage")
            .arg(&dir.0)
            .arg(&plan_file)
            .arg(sha(&plan_bytes))
            .arg(&grant_file)
            .arg(pin)
            .output()
            .unwrap()
    };
    assert!(run(sha(&grant_bytes)).status.success());
    let stale = run(sha(b"stale"));
    assert!(!stale.status.success());
    assert!(String::from_utf8_lossy(&stale.stderr).contains("SHA-256 mismatch"));

    let rejects = |v: &Value, msg: &str| {
        let error = check(&dir.0, &plan, v).unwrap_err();
        assert!(error.contains(msg), "{error}");
    };
    rejects(&json!([]), "no reviewed grant");
    let mut bad = grants.clone();
    bad[0]["scope"] = json!("unresolved");
    rejects(&bad, "invalid or duplicate grant");
    bad = grants.clone();
    bad[0]["tuning_overlap"] = json!("unknown");
    rejects(&bad, "uncleared tuning overlap");
    bad = grants.clone();
    bad[0]["reference_sha256"] = json!(sha(b"unapproved bytes"));
    rejects(&bad, "unreviewed reference bytes");
    bad = grants.clone();
    bad[1]["group"] = json!("group-0");
    rejects(&bad, "split leakage");
    bad = grants.clone();
    bad[1]["source"] = json!("recording-0");
    rejects(&bad, "duplicate source");
    plan["recordings"][0]["pairs"].as_array_mut().unwrap().pop();
    assert!(check(&dir.0, &plan, &grants).unwrap_err().contains("insufficient inventory"));
}

#[test]
fn detect_byte_reuse_and_substitution() {
    let dir = Scratch::new();
    let (plan, grants) = controls(&dir.0);
    let mut bad = plan.clone();
    let reference = plan["recordings"][0]["reference_sha256"].clone();
    let estimate = plan["recordings"][0]["pairs"][1]["estimate_sha256"].clone();
    bad["recordings"][1]["reference_sha256"] = reference.clone();
    let rejects = |v: &Value, msg: &str| {
        let error = check(&dir.0, v, &grants).unwrap_err();
        assert!(error.contains(msg), "{error}");
    };
    rejects(&bad, "duplicate source or reference");
    bad = plan.clone();
    bad["recordings"][1]["pairs"][2]["estimate_sha256"] = estimate.clone();
    rejects(&bad, "audio crosses splits");
    bad = plan.clone();
    bad["recordings"][0]["pairs"][2]["estimate_sha256"] = estimate;
    rejects(&bad, "duplicate pair");
    for (words, msg) in [
        ([0.0, -0.0], "silent"), ([1.1, 0.0], "invalid sample"), ([f32::NAN, 0.0], "invalid sample")
    ] {
        bad["recordings"][0]["pairs"][2]["estimate_sha256"] = json!(stage(&dir.0, &words));
        rejects(&bad, msg);
    }
    let path = dir.0.join(format!("{}.f32le", reference.as_str().unwrap()));
    fs::write(&path, [0; 8]).unwrap();
    rejects(&plan, "SHA-256 mismatch");
    fs::remove_file(&path).unwrap();
    rejects(&plan, reference.as_str().unwrap());
}

#[test]
fn check_reviewed_notice_inventory_and_reject_unlisted_material() {
    let dir = Scratch::new();
    let list = include_bytes!("../rights/notices.json");
    for name in ["LICENSE", "THIRD_PARTY_NOTICES.md"] {
        fs::copy(name, dir.0.join(name)).unwrap();
    }
    assert_eq!(check_bundle(&dir.0, "suite", list), Ok(2));
    assert!(check_bundle(&dir.0, "wheel", list).is_err());
    assert!(check_bundle(&dir.0, "pages", list).is_err());
    let mut altered: Value = serde_json::from_slice(list).unwrap();
    altered["files"][1]["kind"] = json!("restricted");
    let bad = serde_json::to_vec(&altered).unwrap();
    assert!(check_bundle(&dir.0, "suite", &bad).unwrap_err().contains("restricted entry"));
    let nested = dir.0.join("extra");
    fs::create_dir(&nested).unwrap();
    let audio = nested.join("restricted.wav");
    fs::write(&audio, b"RIFF").unwrap();
    let err = check_bundle(&dir.0, "suite", list).unwrap_err();
    assert!(err.contains("unlisted file: extra/restricted.wav"), "{err}");
    fs::remove_file(audio).unwrap();
    assert_eq!(check_bundle(&dir.0, "suite", list), Ok(2));
    fs::write(dir.0.join("LICENSE"), b"modified").unwrap();
    assert!(check_bundle(&dir.0, "suite", list).unwrap_err().contains("SHA-256 mismatch"));
    assert!(read_pinned(Path::new("rights/notices.json"), &sha(b"other inventory")).is_err());
}
