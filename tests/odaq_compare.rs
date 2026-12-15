mod support;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::Path,
    process::{Command, Output},
};
use support::Scratch;

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn estimate_id(i: usize) -> usize {
    if i >= 154 && i % 7 < 2 { i - 154 } else { i }
}

fn study(root: &Path) -> (String, Value, Value) {
    let mut pairs = Vec::new();
    let mut rows = Vec::new();
    for i in 0..210 {
        let id = format!("private{}/file{}.wav", i / 7, i % 7);
        pairs.push(json!({
            "id": id, "reference_sha256": format!("{:064x}", 1000 + (i / 7) % 22),
            "estimate_sha256": format!("{:064x}", estimate_id(i)),
            "channels": 2, "samples_per_channel": 48_000, "ratings": 42, "mos": i % 100,
        }));
        let distances = if i == 0 { [0., 1.] } else { [0.25, 0.25] };
        rows.push(json!({"id": id, "distances": distances}));
    }
    let manifest = json!({"version": "odaq-v1-bsu", "sample_rate": 48_000, "pairs": pairs});
    let bytes = serde_json::to_vec(&manifest).unwrap();
    let pin = hash(&bytes);
    fs::write(root.join("manifest"), bytes).unwrap();
    let google = json!({
        "version": "odaq-v1-bsu", "profile": "google", "manifest_sha256": pin, "rows": rows,
    });
    let mut torch = google.clone();
    torch["profile"] = "torch".into();
    torch["rows"].as_array_mut().unwrap().reverse();

    (pin, google, torch)
}

fn compare(root: &Path, a: &Value, b: &Value, digest: &str, extra: &[&str]) -> Output {
    fs::write(root.join("a"), a.to_string()).unwrap();
    fs::write(root.join("b"), b.to_string()).unwrap();
    Command::new(env!("CARGO_BIN_EXE_odaq"))
        .current_dir(root)
        .args(["compare", "manifest", digest, "a", "b", "locator"])
        .args(extra)
        .output()
        .unwrap()
}

fn assert_delta(ranks: &Value, signed: f64, absolute: f64) {
    for (key, expected) in [("signed", signed), ("absolute", absolute)] {
        let actual = ranks["spearman_delta"][key].as_f64().unwrap();
        assert!(
            (actual - expected).abs() < 1e-12,
            "{key} delta was {actual}, expected {expected}"
        );
    }
}

#[test]
fn scaled_scores_preserve_the_exact_pcm_partition() {
    let scratch = Scratch::new();
    let root = &scratch.0;
    let (pin, mut google, mut torch) = study(root);
    // Each estimate uniquely identifies its ordered PCM pair in this fixture.
    for i in 0..210 {
        let d = (estimate_id(i) + 1) as f64 / 512.0;
        google["rows"][i]["distances"] = json!([d, d]);
        torch["rows"][209 - i]["distances"] = json!([2.0 * d, 2.0 * d]);
    }
    let out = compare(root, &google, &torch, &pin, &[]);
    assert!(out.status.success());
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["different_rms"], 210);
    assert_eq!(
        report["ranks"],
        json!({
            "same_pcm_pairs": 16, "google_tie_pcm_disagreements": 0,
            "torch_tie_pcm_disagreements": 0, "split_ties": 0, "new_ties": 0,
            "reversals": 0, "changed_midranks": 0,
            "spearman_delta": {"signed": 0., "absolute": 0.},
        })
    );
}

#[test]
fn private_comparison_aligns_channels_and_rejects_incomplete_or_misbound_inputs() {
    let scratch = Scratch::new();
    let root = &scratch.0;
    let (pin, google, torch) = study(root);
    let locator = root.join("locator");
    let run = |a: &Value, b: &Value, digest: &str| compare(root, a, b, digest, &[]);
    let read = |scores: &Value| {
        let output = run(&google, scores, &pin);
        assert!(output.status.success() && output.stderr.is_empty());
        let report: Value = serde_json::from_slice(&output.stdout).unwrap();
        let private: Value = serde_json::from_slice(&fs::read(&locator).unwrap()).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(&locator).unwrap().permissions().mode() & 0o077,
                0
            );
        }
        fs::remove_file(&locator).unwrap();
        (report, private)
    };
    let original = read(&torch);
    // 209 equal scores, of which 15 pairs are repeated PCM. One repeated
    // PCM pair has different scores. The Google and Torch partitions agree.
    let expected_ranks = json!({
        "same_pcm_pairs": 16, "google_tie_pcm_disagreements": 21722,
        "torch_tie_pcm_disagreements": 21722, "split_ties": 0, "new_ties": 0,
        "reversals": 0, "changed_midranks": 0,
        "spearman_delta": {"signed": 0., "absolute": 0.},
    });
    assert_eq!(
        original.0,
        json!({
            "pairs": 210, "channels": 420, "different_channels": 0, "different_rms": 0,
            "max_abs_channel": 0.0, "max_abs_rms": 0.0, "ranks": expected_ranks,
        })
    );
    assert_eq!(
        original.1,
        json!({"manifest_sha256": pin, "channel": null, "rms": null})
    );

    // A channel exchange changes both raw values while preserving RMS.
    let mut altered = torch.clone();
    altered["rows"][209]["distances"] = json!([1., 0.]);
    altered["rows"][208]["distances"] = json!([0.75, 0.75]);
    let (mut report, private) = read(&altered);
    let ranks = report.as_object_mut().unwrap().remove("ranks").unwrap();
    assert_eq!(ranks["google_tie_pcm_disagreements"], 21722);
    assert_eq!(ranks["torch_tie_pcm_disagreements"], 21516);
    assert_eq!(ranks["split_ties"], 208);
    assert_eq!(ranks["new_ties"], 0);
    assert_eq!(ranks["reversals"], 1);
    assert_eq!(ranks["changed_midranks"], 210);
    // Centered rank sums of squares are (210³ - 210 - Σ(t³ - t))/12 for tie sizes t.
    // MOS has 10 triples and 90 doubles. Rows 0, 1 and 80 center at -103.5, -100.5 and 66.
    let mos_ss = 771_667.5_f64;
    // Google's maximum sits 105 ranks above the tied 209. Torch places
    // rows 0 and 1 respectively 104.5 and 105.5 ranks above the tied 208.
    let single = 105.0 / (10_972.5 * mos_ss).sqrt();
    let g = -103.5 * single;
    let t = (-103.5 * 104.5 - 100.5 * 105.5) / (21_840.5 * mos_ss).sqrt();
    assert_delta(&ranks, t - g, g - t);

    let mut flat = torch.clone();
    flat["rows"][209]["distances"] = json!([0.25, 0.25]);
    let ranks = &read(&flat).0["ranks"];
    assert_eq!(ranks["new_ties"], 209);
    assert_eq!(ranks["spearman_delta"], Value::Null);

    // Moving the lone maximum to row 80 flips the sign and reduces the magnitude.
    let mut flipped = flat;
    flipped["rows"][209 - 80]["distances"] = json!([0.75, 0.75]);
    let positive = 66.0 * single;
    assert_delta(&read(&flipped).0["ranks"], positive - g, positive + g);

    assert_eq!(
        report,
        json!({
            "pairs": 210, "channels": 420, "different_channels": 4, "different_rms": 1,
            "max_abs_channel": 1.0, "max_abs_rms": 0.5,
        })
    );
    assert_eq!(
        private,
        json!({
            "manifest_sha256": pin, "channel": {"id": "private0/file0.wav", "index": 0},
            "rms": {"id": "private0/file1.wav"},
        })
    );

    for fault in 0..9 {
        let mut b = torch.clone();
        match fault {
            0 => {
                b["rows"].as_array_mut().unwrap().pop();
            }
            1 => b["rows"][0]["id"] = b["rows"][1]["id"].clone(),
            2 => b["rows"][0]["id"] = "private_unknown/file.wav".into(),
            3 => b["rows"][0]["distances"] = json!([0.25]),
            4 => b["rows"][0]["distances"] = json!([1e300, 0.25]),
            5 => b["manifest_sha256"] = "b".repeat(64).into(),
            6 => b["profile"] = "google".into(),
            _ => {}
        }
        let output = match fault {
            7 => run(&torch, &google, &pin),
            8 => run(&google, &torch, &"0".repeat(64)),
            _ => run(&google, &b, &pin),
        };
        assert!(
            !output.status.success() && output.stdout.is_empty(),
            "fault {fault}"
        );
        assert!(!String::from_utf8_lossy(&output.stderr).contains("private"));
        assert!(!locator.exists());
    }
    assert_eq!(read(&torch), original);
    fs::write(&locator, b"existing").unwrap();
    let output = run(&google, &torch, &pin);
    assert!(!output.status.success() && output.stdout.is_empty());
    assert_eq!(fs::read(locator).unwrap(), b"existing");
}

// CPU permits a small RMS change. CUDA requires exact RMS on the same inputs.
fn register(root: &Path, pin: &str) -> (String, Value) {
    fs::copy(root.join("manifest"), root.join("manifest.json")).unwrap();
    let write = |name: &str, bytes: &[u8]| {
        fs::write(root.join(name), bytes).unwrap();
        hash(bytes)
    };
    let decision = |device: &str, rms: f64| {
        let policy = json!({"version": 1, "id": device, "budgets": [
            {"field": "distance", "units": "dimensionless", "absolute": rms, "relative": 0.},
            {"field": "channel_distance", "units": "dimensionless", "absolute": 0.125, "relative": 0.5}
        ]});
        json!({
            "status": "approved", "environment": "private-worker", "justification": "fixture",
            "policy_sha256": write(&format!("{device}.json"), policy.to_string().as_bytes()),
        })
    };
    let registration = json!({
        "schema": "forward-budgets-v1", "profile": "google_latest",
        "pins_sha256": hash(include_bytes!("../adapters/reference/pins.json")),
        "manifest_sha256": pin,
        "grants_sha256": write("grants.json", b"{}"),
        "variability_sha256": write("variability", b"receipt"),
        "cpu_vs_google": decision("cpu", 0.5), "cuda_vs_google": decision("cuda", 0.0),
    });
    let digest = write("registration.json", registration.to_string().as_bytes());
    (digest, registration)
}

#[test]
fn requires_the_registered_manifest_policies_and_observed_device() {
    let scratch = Scratch::new();
    let root = &scratch.0;
    let (pin, google, mut torch) = study(root);
    let (digest, registration) = register(root, &pin);
    let cpu = [".", digest.as_str(), "cpu"];
    let policy = registration["cpu_vs_google"]["policy_sha256"]
        .as_str()
        .unwrap();
    let reject = |out: Output| {
        assert_eq!(out.status.code(), Some(1));
        assert!(out.stdout.is_empty());
        assert!(!String::from_utf8_lossy(&out.stderr).contains("private"));
        assert!(!root.join("locator").exists());
    };
    reject(compare(root, &google, &torch, &pin, &cpu));
    torch["device"] = json!({"invalid": "private-marker"});
    reject(compare(root, &google, &torch, &pin, &cpu));
    torch["device"] = json!("cpu");
    let mut wrong_google = google.clone();
    wrong_google["device"] = json!("cuda");
    reject(compare(root, &wrong_google, &torch, &pin, &cpu));
    reject(compare(root, &google, &torch, &pin, &["cpu.json", policy]));
    reject(compare(root, &google, &torch, &pin, &[".", &digest, "cuda"]));
    reject(compare(root, &google, &torch, &pin, &[".", &digest, "auto"]));
    reject(compare(root, &google, &torch, &pin, &[".", &"0".repeat(64), "cpu"]));

    // Both policies must match, including the unselected device.
    for file in ["cpu.json", "cuda.json"] {
        let original = fs::read_to_string(root.join(file)).unwrap();
        fs::write(root.join(file), original.replace("0.125", "0.25")).unwrap();
        reject(compare(root, &google, &torch, &pin, &cpu));
        fs::write(root.join(file), original).unwrap();
    }

    // Both score receipts agree with a valid but unregistered manifest.
    let original = fs::read(root.join("manifest")).unwrap();
    let mut changed = original.clone();
    changed.push(b'\n');
    let other = hash(&changed);
    fs::write(root.join("manifest"), changed).unwrap();
    let (mut a, mut b) = (google.clone(), torch.clone());
    a["manifest_sha256"] = json!(other);
    b["manifest_sha256"] = json!(other);
    reject(compare(root, &a, &b, &other, &cpu));
    fs::write(root.join("manifest"), original).unwrap();

    let out = compare(root, &google, &torch, &pin, &cpu);
    assert!(out.status.success() && out.stderr.is_empty());
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["device"], "cpu");
    assert_eq!(report["registration_sha256"], digest);
    assert_eq!(report["policy_sha256"], policy);
}

#[test]
fn retains_first_private_violations_in_manifest_order_and_refuses_overwrite() {
    let scratch = Scratch::new();
    let root = &scratch.0;
    let (pin, google, mut edge) = study(root);
    let (digest, registration) = register(root, &pin);
    let locator = root.join("locator");
    let run = |b: &Value, device: &str| compare(root, &google, b, &pin, &[".", &digest, device]);
    edge["device"] = json!("cpu");
    edge["rows"][209]["distances"] = json!([0.125, 1.5]);
    edge["rows"][0]["distances"][1] = json!(0.5_f64.next_down());
    let check_failure = |out: Output, channels: usize, rms: usize| {
        assert_eq!(out.status.code(), Some(1));
        assert!(out.stdout.is_empty());
        let message = format!(
            "ODAQ comparison failed: channels over budget: {channels}, RMS over budget: {rms}\n"
        );
        assert_eq!(out.stderr, message.as_bytes());
        serde_json::from_slice::<Value>(&fs::read(&locator).unwrap()).unwrap()
    };
    let baseline = run(&edge, "cpu");
    assert!(baseline.status.success());
    fs::remove_file(&locator).unwrap();

    // The largest gap passes at Google 1. A smaller gap exceeds its own limit.
    let mut failed = edge.clone();
    failed["rows"][0]["distances"][1] = json!(0.5_f64.next_up());
    let witness = check_failure(run(&failed, "cpu"), 1, 0);
    let saved = fs::read(&locator).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(fs::metadata(&locator).unwrap().permissions().mode() & 0o777, 0o600);
    }
    assert_eq!(witness["channel"]["id"], "private0/file0.wav");
    assert_eq!(witness["first_channel_over_budget"], json!({
        "id": "private29/file6.wav", "index": 1, "google": 0.25,
        "torch": 0.5_f64.next_up(), "absolute_difference": 0.5_f64.next_up() - 0.25, "limit": 0.25,
    }));
    assert!(witness["first_rms_over_budget"].is_null());

    failed["rows"][208]["distances"] = json!([0.75, 0.75]);
    assert!(!run(&failed, "cpu").status.success());
    assert!(!run(&edge, "cpu").status.success());
    assert_eq!(fs::read(&locator).unwrap(), saved);
    fs::remove_file(&locator).unwrap();
    let witness = check_failure(run(&failed, "cpu"), 3, 0);
    assert_eq!(witness["first_channel_over_budget"]["id"], "private0/file1.wav");
    assert_eq!(witness["first_channel_over_budget"]["index"], 0);
    fs::remove_file(&locator).unwrap();

    let mut cuda = edge.clone();
    cuda["device"] = json!("cuda");
    cuda["rows"][0]["distances"][1] = json!(0.25);
    let witness = check_failure(run(&cuda, "cuda"), 0, 1);
    assert_eq!(witness["registration_sha256"], digest);
    assert_eq!(witness["policy_sha256"], registration["cuda_vs_google"]["policy_sha256"]);
    assert_eq!(witness["device"], "cuda");
    assert!(witness["first_channel_over_budget"].is_null());
    assert_eq!(witness["first_rms_over_budget"]["id"], "private0/file0.wav");
    assert_eq!(witness["first_rms_over_budget"]["google"], 0.5_f64.sqrt());
    assert_eq!(witness["first_rms_over_budget"]["limit"], 0.0);
    fs::remove_file(&locator).unwrap();
    let restored = run(&edge, "cpu");
    assert!(restored.status.success());
    assert_eq!(restored.stdout, baseline.stdout);
}

#[test]
fn installed_replay_binds_the_wheel_to_the_prediction_bytes() {
    let scratch = Scratch::new();
    let root = &scratch.0;
    let (pin, google, mut torch) = study(root);
    torch["device"] = json!("cpu");
    let wheel = "a".repeat(64);
    let session = json!({
        "schema":"installed-odaq-v1", "qualification":"UNMEASURED", "channels":420,
        "manifest_sha256":pin, "wheel_sha256":wheel, "device":"cpu",
        "predictions_sha256":hash(torch.to_string().as_bytes()),
    }).to_string();
    let digest = hash(session.as_bytes());
    fs::write(root.join("session"), session).unwrap();
    let run = |rows: &Value, proof: &str, archive: &str, device: &str| {
        compare(root, &google, rows, &pin, &["--installed", "session", proof, archive, device])
    };
    let mut other = torch.clone();
    other["rows"][0]["distances"] = json!([0.5, 0.5]);
    for failure in [
        run(&other, &digest, &wheel, "cpu"),
        run(&torch, &digest, &pin, "cpu"),
        run(&torch, &digest, &wheel, "cuda"),
        run(&torch, &pin, &wheel, "cpu"),
    ] {
        assert_eq!(failure.status.code(), Some(1));
        assert!(failure.stdout.is_empty() && !root.join("locator").exists());
    }
    assert!(run(&torch, &digest, &wheel, "cpu").status.success());
}

#[test]
fn crosscheck_keeps_missing_paths_and_pair_ids_private() {
    let dir = Scratch::new();
    let root = &dir.0;
    let failure = || {
        let out = Command::new(env!("CARGO_BIN_EXE_check_adapters"))
            .arg("crosscheck")
            .env("RUNNER_TEMP", root)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(1));
        assert!(out.stdout.is_empty());
        assert_eq!(out.stderr, b"Private ODAQ cross-check failed\n");
    };
    failure();
    fs::create_dir(root.join("odaq")).unwrap();
    fs::create_dir(root.join("zimt")).unwrap();
    fs::write(
        root.join("odaq/manifest.json"),
        r#"{"pairs":[{"id":"private","mos":1}]}"#,
    )
    .unwrap();
    fs::write(root.join("zimt/odaq.json"), r#"{"rows":[]}"#).unwrap();
    fs::write(root.join("google-summary.json"), b"{}").unwrap();
    failure();
}
