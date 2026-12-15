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
        loop {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("holdout-{}-{n}", std::process::id()));
            match fs::create_dir(&dir) {
                Ok(()) => return Self(dir),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("cannot create holdout scratch directory: {e}"),
            }
        }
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

fn supplied(root: &Path, id: &str, staged: &str) -> Value {
    let raw = format!("test input {id}");
    let original = sha(raw.as_bytes());
    fs::write(root.join(format!("{original}.original")), raw).unwrap();
    json!({
        "original_sha256": original, "staged_sha256": staged, "member": id,
        "source_url": "https://example.invalid/archive", "archive_sha256": sha(b"archive"),
        "credit": "test control", "terms": "test-only", "scope": "private-verification"
    })
}

fn controls(root: &Path) -> (Value, Value) {
    let mut recordings = vec![];
    let mut grants = vec![];
    let mapping = sha(b"test mapping");
    fs::write(root.join(format!("{mapping}.mapping")), b"test mapping").unwrap();
    for i in 0usize..32 {
        let channels = if i == 2 { 2 } else { 1 };
        let mut pairs = vec![];
        let mut variants = vec![];
        // Uneven provider inventories, plus a control with identical PCM per source.
        let reference = stage(root, &[-0.5, (i + 1) as f32 / 64.0, 0.5, 0.0][..channels * 2]);
        let a = supplied(root, &format!("a-{i}"), &reference);
        let changes = if i % 2 == 0 { 5 } else { 7 };
        for j in 0..=changes {
            let x = (8 * i + j) as f32 / 256.0;
            let hash = if j == 0 { reference.clone() } else {
                stage(root, &[x, -x, -x, x][..channels * 2])
            };
            let id = format!("{i}-{j}");
            let condition = ["studio", "variant α", "reverb B"][j % 3];
            let b = supplied(root, &format!("b-{id}"), &hash);
            pairs.push(json!({
                "id": id, "estimate_sha256": hash, "condition": condition,
                "original_sha256": b["original_sha256"]
            }));
            variants.push(json!({
                "id": id, "condition": condition, "evidence": format!("row {id}"), "estimate": b
            }));
        }
        grants.push(json!({
            "source": format!("recording-{i}"), "group": format!("group-{i}"),
            "tuning_overlap": "clear", "provider_release": "test-only 1",
            "mapping_url": "https://example.invalid/mapping", "mapping_sha256": mapping,
            "preprocessing": "test-only", "channels": channels, "samples_per_channel": 2,
            "reference": a, "variants": variants
        }));
        recordings.push(json!({
            "original_sha256": a["original_sha256"], "reference_sha256": reference,
            "split": if i == 0 { "holdout" } else { "development" },
            "material": match i { 0 => "speech", 1 => "music", 2 => "effects", _ => "mixed" },
            "density": if i == 0 { "quiet" } else { "dense" },
            "envelope": if i == 0 { "sustained" } else { "transient" },
            "pairs": pairs
        }));
    }
    (json!({"version": "real-v2", "sample_rate": 48000, "recordings": recordings}), json!(grants))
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
        Counts { sources: 32, pairs: 192, held_groups: 1, held_pairs: 5, identities: 32, conditions: 3 }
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
    bad[0]["reference"]["scope"] = json!("unresolved");
    rejects(&bad, "invalid or duplicate grant");
    bad = grants.clone();
    bad[0]["variants"][1]["estimate"]["scope"] = json!("unresolved");
    rejects(&bad, "invalid or duplicate grant");
    bad = grants.clone();
    bad[0]["variants"][1]["evidence"] = json!("");
    rejects(&bad, "invalid or duplicate grant");
    bad = grants.clone();
    bad[0]["variants"][1]["estimate"]["original_sha256"] = json!(sha(b"other original"));
    rejects(&bad, "unreviewed provider pair");
    bad = grants.clone();
    bad[0]["tuning_overlap"] = json!("unknown");
    rejects(&bad, "uncleared tuning overlap");
    bad = grants.clone();
    bad[0]["reference"]["staged_sha256"] = json!(sha(b"unapproved bytes"));
    rejects(&bad, "unreviewed reference bytes");
    bad = grants.clone();
    bad[1]["group"] = json!("group-0");
    rejects(&bad, "split leakage");
    bad = grants.clone();
    bad[1]["source"] = json!("recording-0");
    rejects(&bad, "duplicate source");
    let mut gap = plan.clone();
    gap["recordings"][1]["material"] = json!("environment");
    assert!(check(&dir.0, &gap, &grants).unwrap_err().contains("missing coverage: music"));
    gap = plan.clone();
    gap["recordings"][0]["split"] = json!("development");
    assert!(check(&dir.0, &gap, &grants).unwrap_err().contains("held_groups: 0"));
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
    rejects(&bad, "unreviewed provider pair");
    let mut cross = grants.clone();
    cross[1]["variants"][2]["estimate"]["staged_sha256"] = estimate.clone();
    assert!(check(&dir.0, &bad, &cross).unwrap_err().contains("audio crosses splits"));
    bad = plan.clone();
    bad["recordings"][0]["pairs"][2]["estimate_sha256"] = estimate;
    rejects(&bad, "duplicate pair");
    for (words, msg) in [
        ([0.0, -0.0], "silent"), ([1.1, 0.0], "invalid sample"), ([f32::NAN, 0.0], "invalid sample")
    ] {
        let hash = stage(&dir.0, &words);
        let mut altered = grants.clone();
        altered[0]["variants"][2]["estimate"]["staged_sha256"] = json!(hash);
        bad["recordings"][0]["pairs"][2]["estimate_sha256"] = json!(hash);
        let error = check(&dir.0, &bad, &altered).unwrap_err();
        assert!(error.contains(msg), "{error}");
    }
    let path = dir.0.join(format!("{}.f32le", reference.as_str().unwrap()));
    fs::write(&path, [0; 8]).unwrap();
    rejects(&plan, "SHA-256 mismatch");
    fs::remove_file(&path).unwrap();
    rejects(&plan, reference.as_str().unwrap());
}

#[test]
fn require_provider_evidence_and_both_originals() {
    let dir = Scratch::new();
    let (plan, grants) = controls(&dir.0);
    for (pin, suffix) in [
        (&grants[0]["mapping_sha256"], "mapping"),
        (&grants[0]["reference"]["original_sha256"], "original"),
        (&grants[0]["variants"][1]["estimate"]["original_sha256"], "original"),
    ] {
        let file = dir.0.join(format!("{}.{suffix}", pin.as_str().unwrap()));
        let bytes = fs::read(&file).unwrap();
        fs::write(&file, b"substitution").unwrap();
        assert!(check(&dir.0, &plan, &grants).unwrap_err().contains("SHA-256 mismatch"));
        fs::write(file, bytes).unwrap();
    }
    let mut bad = plan.clone();
    bad["version"] = json!("real-v1");
    assert!(check(&dir.0, &bad, &grants).unwrap_err().contains("expected real-v2"));
    bad = plan.clone();
    bad["recordings"][0]["pairs"][1]["condition"] = json!("invented");
    assert!(check(&dir.0, &bad, &grants).unwrap_err().contains("unreviewed provider pair"));
    bad["recordings"][0]["pairs"][1]["id"] = json!("made-up");
    assert!(check(&dir.0, &bad, &grants).unwrap_err().contains("no supplied pair mapping"));
    bad["recordings"][0]["pairs"][1]["recipe"] = json!("manufacture B");
    assert!(check(&dir.0, &bad, &grants).unwrap_err().contains("unknown field"));
    assert_eq!(check(&dir.0, &plan, &grants).unwrap().pairs, 192);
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
