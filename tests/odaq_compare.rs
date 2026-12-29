mod support;
#[path = "support/odaq_hosted.rs"]
mod hosted;

#[test]
fn hosted_odaq_failures_keep_both_streams_private() {
    hosted::failures_keep_both_streams_private();
}

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::Path,
    process::{Command, Output},
};
use support::Scratch;
use verifyzimtohrli::hex::to_hex;

fn hash(bytes: &[u8]) -> String {
    to_hex(Sha256::digest(bytes))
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

fn odaq(root: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_odaq"))
        .current_dir(root)
        .args(args)
        .output()
        .unwrap()
}

fn compare(root: &Path, a: &Value, b: &Value, digest: &str, extra: &[&str]) -> Output {
    fs::write(root.join("a"), a.to_string()).unwrap();
    fs::write(root.join("b"), b.to_string()).unwrap();
    let mut args = vec!["compare", "manifest", digest, "a", "b", "locator"];
    args.extend_from_slice(extra);
    odaq(root, &args)
}

fn public_report(out: Output) -> Value {
    assert!(out.status.success() && out.stderr.is_empty());
    assert!(!String::from_utf8_lossy(&out.stdout).contains("private"));
    serde_json::from_slice(&out.stdout).unwrap()
}

fn private_failure(out: Output) {
    assert_eq!(out.status.code(), Some(1));
    assert!(out.stdout.is_empty());
    let error = String::from_utf8_lossy(&out.stderr);
    assert!(error.starts_with("ODAQ comparison failed: "));
    assert!(!error.contains("private"));
}

#[test]
fn rejects_impossible_channels_before_reduction_and_restores_reports() {
    let scratch = Scratch::new();
    let root = &scratch.0;
    let (pin, mut google, mut torch) = study(root);
    let step = 1.0 / (1_u32 << 24) as f64;
    google["rows"][1]["distances"] = json!([step, 1.0]);
    torch["rows"][208]["distances"] = json!([step / 2.0, 1.0]);
    let evaluate = |scores: &Value| {
        fs::write(root.join("private-scores"), scores.to_string()).unwrap();
        odaq(root, &["manifest", &pin, "private-scores"])
    };
    let baseline = || {
        let a = public_report(evaluate(&google));
        let b = public_report(evaluate(&torch));
        let paired = public_report(compare(root, &google, &torch, &pin, &[]));
        assert_eq!(paired["different_channels"], 1);
        assert_eq!(paired["max_abs_channel"], step / 2.0);
        fs::remove_file(root.join("locator")).unwrap();
        (a, b, paired)
    };
    let original = baseline();
    // A sign flip preserves RMS. The binary64 neighbor would round back to 0.25.
    for (channel, bad) in [
        (0_usize, -0.25),
        (1, f64::from(1.0_f32.next_up())),
        (0, 0.25_f64.next_up()),
        (1, step / 2.0),
    ] {
        let mut a = google.clone();
        a["rows"][2]["distances"][channel] = json!(bad);
        private_failure(evaluate(&a));
        private_failure(compare(root, &a, &torch, &pin, &[]));
        assert!(!root.join("locator").exists());
        if bad != step / 2.0 {
            let mut b = torch.clone();
            b["rows"][207]["distances"][channel] = json!(bad);
            private_failure(evaluate(&b));
            private_failure(compare(root, &google, &b, &pin, &[]));
            assert!(!root.join("locator").exists());
        }
    }
    assert_eq!(baseline(), original);
}

#[test]
fn variation_distinguishes_google_numerators_before_binary32_rounding() {
    let scratch = Scratch::new();
    let root = &scratch.0;
    let (pin, mut tied, _) = study(root);
    // Squared numerators 2^48 and 2^48 + 1 tie if reduced in binary32.
    let step = 1.0 / (1_u32 << 24) as f64;
    tied["rows"][1]["distances"] = json!([0.0, 1.0]);
    fs::write(root.join("private-tied"), tied.to_string()).unwrap();
    let run = |left: f64| {
        let mut first = tied.clone();
        first["rows"][1]["distances"][0] = json!(left);
        fs::write(root.join("private-first"), first.to_string()).unwrap();
        odaq(
            root,
            &["variation", "manifest", &pin, "private-first", "private-tied"],
        )
    };
    let original = public_report(run(step));
    assert_eq!(original["first"]["rms"]["adjacent_ties"], 207);
    assert_eq!(original["second"]["rms"]["adjacent_ties"], 208);
    assert_eq!(original["changed_rms_midranks"], 2);
    private_failure(run(step / 2.0));
    assert_eq!(public_report(run(step)), original);
}

#[test]
fn standalone_failures_keep_trial_ids_and_paths_private() {
    let scratch = Scratch::new();
    let root = &scratch.0;
    let (pin, google, _) = study(root);
    let manifest = fs::read(root.join("manifest")).unwrap();
    let run = |bytes: &[u8], scores: &Value| {
        let digest = hash(bytes);
        let mut bound = scores.clone();
        bound["manifest_sha256"] = json!(digest);
        fs::write(root.join("private-manifest"), bytes).unwrap();
        fs::write(root.join("private-scores"), bound.to_string()).unwrap();
        odaq(root, &["private-manifest", &digest, "private-scores"])
    };
    let original = public_report(run(&manifest, &google));
    assert_eq!(original["manifest_sha256"], pin);
    let mut malformed: Value = serde_json::from_slice(&manifest).unwrap();
    malformed["pairs"][0]["ratings"] = json!(0);
    private_failure(run(&serde_json::to_vec(&malformed).unwrap(), &google));
    private_failure(run(b"{", &google));
    let mut malformed_scores = google.clone();
    malformed_scores["rows"][0]["distances"][0] = json!("private-canary");
    private_failure(run(&manifest, &malformed_scores));
    let mut rows = google.clone();
    rows["rows"][0]["id"] = rows["rows"][1]["id"].clone();
    private_failure(run(&manifest, &rows));
    // Keep the denominator intact so the join reaches the missing trial ID.
    rows["rows"][0]["id"] = json!("private-unknown/file.wav");
    private_failure(run(&manifest, &rows));
    fs::remove_file(root.join("private-scores")).unwrap();
    private_failure(odaq(root, &["private-manifest", &pin, "private-scores"]));
    assert_eq!(public_report(run(&manifest, &google)), original);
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
            "max_abs_channel": 0.0, "max_abs_rms": 0.0, "rms_checked": false,
            "ranks": expected_ranks,
        })
    );
    assert_eq!(
        original.1,
        json!({"manifest_sha256": pin, "channel": null, "rms": null, "rms_checked": false,
               "first_split": null, "first_reversal": null})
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
            "max_abs_channel": 1.0, "max_abs_rms": 0.5, "rms_checked": false,
        })
    );
    assert_eq!(
        private,
        json!({
            "manifest_sha256": pin, "channel": {"id": "private0/file0.wav", "index": 0},
            "rms": {"id": "private0/file1.wav"}, "rms_checked": false,
            // The locator alone names the rows: one of Google's ties that Torch
            // splits, and the exchanged pair that reverses.
            "first_split": {
                "ids": ["private0/file1.wav", "private0/file2.wav"],
                "google": [0.25, 0.25], "torch": [0.75, 0.25],
            },
            "first_reversal": {
                "ids": ["private0/file0.wav", "private0/file1.wav"],
                "google": [0.5_f64.sqrt(), 0.25], "torch": [0.5_f64.sqrt(), 0.75],
            },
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
    assert_eq!(report["rms_checked"], true);
    assert_eq!(report["rms_budget"], "policy");
}

#[test]
fn omitted_rms_budget_enforces_exact_zero_tolerance_and_reports_gating_status() {
    let scratch = Scratch::new();
    let root = &scratch.0;
    let (pin, google, mut torch) = study(root);
    fs::copy(root.join("manifest"), root.join("manifest.json")).unwrap();
    let write = |name: &str, bytes: &[u8]| {
        fs::write(root.join(name), bytes).unwrap();
        hash(bytes)
    };
    let decision = |device: &str| {
        // Deliberately omit the `distance` rule while allowing generous per-channel error.
        let policy = json!({
            "version": 1,
            "id": format!("{device}-channel-only"),
            "budgets": [
                {"field": "channel_distance", "units": "dimensionless", "absolute": 1.0, "relative": 0.0}
            ]
        });
        json!({
            "status": "approved",
            "environment": "private-worker",
            "justification": "omitted rms control",
            "policy_sha256": write(&format!("{device}.json"), policy.to_string().as_bytes()),
        })
    };
    let registration = json!({
        "schema": "forward-budgets-v1",
        "profile": "google_latest",
        "pins_sha256": hash(include_bytes!("../adapters/reference/pins.json")),
        "manifest_sha256": pin,
        "grants_sha256": write("grants.json", b"{}"),
        "variability_sha256": write("variability", b"receipt"),
        "cpu_vs_google": decision("cpu"),
        "cuda_vs_google": decision("cuda"),
    });
    let digest = write("registration.json", registration.to_string().as_bytes());
    let locator = root.join("locator");
    torch["device"] = json!("cpu");

    // Positive control 1: swapping channels [0, 1] -> [1, 0] passes the channel budget
    // and preserves bit-exact stereo RMS under omitted `distance` (rms_budget == "exact").
    let mut exact_rms = torch.clone();
    exact_rms["rows"][209]["distances"] = json!([1.0, 0.0]);
    let ok_report = public_report(compare(root, &google, &exact_rms, &pin, &[".", &digest, "cpu"]));
    assert_eq!(ok_report["different_channels"], 2);
    assert_eq!(ok_report["different_rms"], 0);
    assert_eq!(ok_report["rms_checked"], true);
    assert_eq!(ok_report["rms_budget"], "exact");
    let ok_locator: Value = serde_json::from_slice(&fs::read(&locator).unwrap()).unwrap();
    assert_eq!(ok_locator["rms_checked"], true);
    assert_eq!(ok_locator["rms_budget"], "exact");
    assert!(ok_locator["first_channel_over_budget"].is_null());
    assert!(ok_locator["first_rms_over_budget"].is_null());
    fs::remove_file(&locator).unwrap();

    // Planted-mistake negative control: per-channel distances stay well within the
    // channel_distance budget (0.125 <= 1.0), while stereo RMS drifts. Omitted `distance`
    // must enforce exact 0.0 tolerance rather than silently skipping RMS gating.
    let mut rms_drift = torch.clone();
    rms_drift["rows"][208]["distances"] = json!([0.375, 0.25]);
    let failed = compare(root, &google, &rms_drift, &pin, &[".", &digest, "cpu"]);
    assert_eq!(failed.status.code(), Some(1));
    assert!(failed.stdout.is_empty());
    assert_eq!(
        failed.stderr,
        b"ODAQ comparison failed: channels over budget: 0, RMS over budget: 1\n"
    );
    let witness: Value = serde_json::from_slice(&fs::read(&locator).unwrap()).unwrap();
    assert_eq!(witness["rms_checked"], true);
    assert_eq!(witness["rms_budget"], "exact");
    assert!(witness["first_channel_over_budget"].is_null());
    assert_eq!(witness["first_rms_over_budget"]["id"], "private0/file1.wav");
    assert_eq!(witness["first_rms_over_budget"]["google"], 0.25);
    assert_eq!(witness["first_rms_over_budget"]["limit"], 0.0);
    fs::remove_file(&locator).unwrap();

    // Restoring exact RMS recovers cleanly.
    let restored = public_report(compare(root, &google, &torch, &pin, &[".", &digest, "cpu"]));
    assert_eq!(restored["rms_checked"], true);
    assert_eq!(restored["rms_budget"], "exact");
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
    edge["rows"][209]["distances"] = json!([0.125, 0.5]);
    edge["rows"][0]["distances"][1] = json!(f64::from(0.5_f32.next_down()));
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
    let above = f64::from(0.5_f32.next_up());
    failed["rows"][0]["distances"][1] = json!(above);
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
        "torch": above, "absolute_difference": above - 0.25, "limit": 0.25,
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
    fs::write(root.join("session"), &session).unwrap();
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
    fs::remove_file(root.join("locator")).unwrap();
    // Repeated key (failing value first, passing value last) in an installed replay receipt.
    let ambiguous = session.replacen(r#""device":"cpu""#, r#""device":"cuda","device":"cpu""#, 1);
    assert_ne!(ambiguous, session);
    let bad_digest = hash(ambiguous.as_bytes());
    fs::write(root.join("session"), ambiguous).unwrap();
    let rejected = run(&torch, &bad_digest, &wheel, "cpu");
    assert_eq!(rejected.status.code(), Some(1));
    assert!(rejected.stdout.is_empty() && !root.join("locator").exists());
    assert_eq!(
        rejected.stderr,
        b"ODAQ comparison failed: invalid installed replay\n"
    );
    fs::write(root.join("session"), &session).unwrap();
    assert!(run(&torch, &digest, &wheel, "cpu").status.success());
}

#[test]
fn blind_replay_rejects_repeated_keys_in_join_and_installed_receipt() {
    let scratch = Scratch::new();
    let root = &scratch.0;
    let (pin, google, mut torch) = study(root);
    torch["device"] = json!("cpu");
    torch["rows"].as_array_mut().unwrap().reverse();
    let wheel = "a".repeat(64);
    fs::create_dir(root.join("odaq")).unwrap();
    fs::create_dir(root.join("blind-input")).unwrap();
    let manifest_bytes = fs::read(root.join("manifest")).unwrap();
    fs::write(root.join("odaq/manifest.json"), &manifest_bytes).unwrap();

    let mut blind: Value = serde_json::from_slice(&manifest_bytes).unwrap();
    let mut pending = torch.clone();
    for i in 0..210 {
        let id = json!(format!("trial{}/row{i}.wav", i / 7));
        blind["pairs"][i]["id"] = id.clone();
        blind["pairs"][i]["mos"] = json!(0);
        pending["rows"][i]["id"] = id;
    }
    let blind_bytes = serde_json::to_vec(&blind).unwrap();
    let blind_pin = hash(&blind_bytes);
    fs::write(root.join("blind-input/manifest.json"), &blind_bytes).unwrap();
    pending["manifest_sha256"] = json!(blind_pin);
    let pending_bytes = serde_json::to_vec(&pending).unwrap();
    fs::write(root.join("torch.pending"), &pending_bytes).unwrap();

    let pairs = blind["pairs"].as_array().unwrap();
    let rows = pending["rows"].as_array().unwrap();
    let calls = Value::Array(
        pairs
            .chunks(14)
            .zip(rows.chunks(14))
            .map(|(batch, scores)| {
                json!({
                    "fs": 48000,
                    "dtype": "torch.float32",
                    "preds": batch.iter().map(|p| &p["estimate_sha256"]).collect::<Vec<_>>(),
                    "target": batch.iter().map(|p| &p["reference_sha256"]).collect::<Vec<_>>(),
                    "distances": scores.iter().map(|r| &r["distances"]).collect::<Vec<_>>(),
                })
            })
            .collect(),
    );
    let calls_bytes = serde_json::to_vec(&calls).unwrap();
    fs::write(root.join("torch.pending.calls.json"), &calls_bytes).unwrap();

    let installed = json!({
        "schema": "installed-odaq-v1",
        "qualification": "UNMEASURED",
        "manifest_sha256": blind_pin,
        "wheel_sha256": wheel,
        "device": "cpu",
        "channels": 420,
        "predictions_sha256": hash(&pending_bytes),
    });
    let installed_text = installed.to_string();
    fs::write(root.join("torch.pending.installed.json"), &installed_text).unwrap();

    let torch_bytes = serde_json::to_vec(&torch).unwrap();
    let join = json!({
        "schema": "blind-odaq-join-v1",
        "manifest_sha256": pin,
        "blind_manifest_sha256": blind_pin,
        "installed_sha256": hash(installed_text.as_bytes()),
        "calls_sha256": hash(&calls_bytes),
        "joined_sha256": hash(&torch_bytes),
    });
    let join_text = join.to_string();
    fs::write(root.join("torch-join.json"), &join_text).unwrap();

    let run = || compare(root, &google, &torch, &pin, &["--blind", ".", &wheel, "cpu"]);
    let clean = run();
    assert!(clean.status.success() && clean.stderr.is_empty());
    fs::remove_file(root.join("locator")).unwrap();

    // Repeated key (failing value first, passing value last) in torch-join.json.
    let bad_join = join_text.replacen(
        r#""blind_manifest_sha256":"#,
        &format!(
            r#""blind_manifest_sha256":"{}","blind_manifest_sha256":"#,
            "0".repeat(64)
        ),
        1,
    );
    assert_ne!(bad_join, join_text);
    fs::write(root.join("torch-join.json"), bad_join).unwrap();
    let out = run();
    assert_eq!(out.status.code(), Some(1));
    assert!(out.stdout.is_empty() && !root.join("locator").exists());
    assert_eq!(out.stderr, b"ODAQ comparison failed: invalid blind join\n");

    // Repeated key in torch.pending.installed.json, even when torch-join.json matches its digest.
    let bad_installed = installed_text.replacen(
        r#""device":"cpu""#,
        r#""device":"cuda","device":"cpu""#,
        1,
    );
    assert_ne!(bad_installed, installed_text);
    fs::write(root.join("torch.pending.installed.json"), &bad_installed).unwrap();
    let mut rehashed = join.clone();
    rehashed["installed_sha256"] = json!(hash(bad_installed.as_bytes()));
    fs::write(root.join("torch-join.json"), rehashed.to_string()).unwrap();
    let out = run();
    assert_eq!(out.status.code(), Some(1));
    assert!(out.stdout.is_empty() && !root.join("locator").exists());
    assert_eq!(
        out.stderr,
        b"ODAQ comparison failed: cannot verify blind replay\n"
    );

    fs::write(root.join("torch.pending.installed.json"), &installed_text).unwrap();
    fs::write(root.join("torch-join.json"), &join_text).unwrap();
    let restored = run();
    assert!(restored.status.success() && restored.stderr.is_empty());
    assert_eq!(restored.stdout, clean.stdout);
    fs::remove_file(root.join("locator")).unwrap();

    // Even if every blind receipt and join pin is consistently recomputed for a
    // non-canonical blind-input/manifest.json (extra field, leaked original ID,
    // reordered rows, or non-placeholder MOS), `odaq compare --blind` must reject it.
    let mut extra_field = blind.clone();
    extra_field["pairs"][0]["leak"] = json!("private");
    let mut leaked_id = blind.clone();
    for i in 0..7 {
        leaked_id["pairs"][i]["id"] = json!(format!("private0/row{i}.wav"));
    }
    let mut reordered = blind.clone();
    reordered["pairs"].as_array_mut().unwrap().swap(0, 1);
    let mut leaked_mos = blind.clone();
    leaked_mos["pairs"][0]["mos"] = json!(50);

    for tampered in [extra_field, leaked_id, reordered, leaked_mos] {
        let bad_blind_bytes = serde_json::to_vec(&tampered).unwrap();
        let bad_blind_pin = hash(&bad_blind_bytes);
        fs::write(root.join("blind-input/manifest.json"), &bad_blind_bytes).unwrap();
        let bad_pairs = tampered["pairs"].as_array().unwrap();
        let mut bad_pending = torch.clone();
        bad_pending["manifest_sha256"] = json!(bad_blind_pin);
        for (i, pair) in bad_pairs.iter().enumerate() {
            bad_pending["rows"][i]["id"] = pair["id"].clone();
        }
        let bad_pending_bytes = serde_json::to_vec(&bad_pending).unwrap();
        fs::write(root.join("torch.pending"), &bad_pending_bytes).unwrap();
        let bad_rows = bad_pending["rows"].as_array().unwrap();
        let bad_calls = Value::Array(
            bad_pairs
                .chunks(14)
                .zip(bad_rows.chunks(14))
                .map(|(batch, scores)| {
                    json!({
                        "fs": 48000,
                        "dtype": "torch.float32",
                        "preds": batch.iter().map(|p| &p["estimate_sha256"]).collect::<Vec<_>>(),
                        "target": batch.iter().map(|p| &p["reference_sha256"]).collect::<Vec<_>>(),
                        "distances": scores.iter().map(|r| &r["distances"]).collect::<Vec<_>>(),
                    })
                })
                .collect(),
        );
        let bad_calls_bytes = serde_json::to_vec(&bad_calls).unwrap();
        fs::write(root.join("torch.pending.calls.json"), &bad_calls_bytes).unwrap();
        let bad_installed = json!({
            "schema": "installed-odaq-v1",
            "qualification": "UNMEASURED",
            "manifest_sha256": bad_blind_pin,
            "wheel_sha256": wheel,
            "device": "cpu",
            "channels": 420,
            "predictions_sha256": hash(&bad_pending_bytes),
        })
        .to_string();
        fs::write(root.join("torch.pending.installed.json"), &bad_installed).unwrap();
        let bad_join = json!({
            "schema": "blind-odaq-join-v1",
            "manifest_sha256": pin,
            "blind_manifest_sha256": bad_blind_pin,
            "installed_sha256": hash(bad_installed.as_bytes()),
            "calls_sha256": hash(&bad_calls_bytes),
            "joined_sha256": hash(&torch_bytes),
        })
        .to_string();
        fs::write(root.join("torch-join.json"), &bad_join).unwrap();

        let rejected = run();
        assert_eq!(rejected.status.code(), Some(1));
        assert!(rejected.stdout.is_empty() && !root.join("locator").exists());
        assert_eq!(
            rejected.stderr,
            b"ODAQ comparison failed: cannot verify blind replay\n"
        );
    }

    // Restore canonical blind artifacts and confirm `--blind` succeeds again.
    fs::write(root.join("blind-input/manifest.json"), &blind_bytes).unwrap();
    fs::write(root.join("torch.pending"), &pending_bytes).unwrap();
    fs::write(root.join("torch.pending.calls.json"), &calls_bytes).unwrap();
    fs::write(root.join("torch.pending.installed.json"), &installed_text).unwrap();
    fs::write(root.join("torch-join.json"), &join_text).unwrap();
    let final_restored = run();
    assert!(final_restored.status.success() && final_restored.stderr.is_empty());
    assert_eq!(final_restored.stdout, clean.stdout);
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

#[test]
fn signed_zero_channel_counts_as_different_and_fails_zero_tolerance() {
    let scratch = Scratch::new();
    let root = &scratch.0;
    let (pin, google, mut torch) = study(root);
    // Row 0 in google is [0.0, 1.0]; row 209 in reversed torch matches row 0.
    torch["rows"][209]["distances"] = json!([-0.0, 1.0]);

    // Both `odaq variation` and `odaq compare` count a sign flip on zero as 1 different channel.
    let mut google_neg = google.clone();
    google_neg["rows"][0]["distances"] = json!([-0.0, 1.0]);
    fs::write(root.join("g1"), google.to_string()).unwrap();
    fs::write(root.join("g2"), google_neg.to_string()).unwrap();
    let variation_report = public_report(odaq(root, &["variation", "manifest", &pin, "g1", "g2"]));
    assert_eq!(variation_report["different_channels"], 1);
    assert_eq!(variation_report["max_abs_channel"], 0.0);

    let compare_report = public_report(compare(root, &google, &torch, &pin, &[]));
    assert_eq!(compare_report["different_channels"], 1);
    assert_eq!(compare_report["different_rms"], 0);
    assert_eq!(compare_report["max_abs_channel"], 0.0);
    let locator: Value = serde_json::from_slice(&fs::read(root.join("locator")).unwrap()).unwrap();
    assert_eq!(
        locator["channel"],
        json!({"id": "private0/file0.wav", "index": 0})
    );
    fs::remove_file(root.join("locator")).unwrap();

    // Under a zero-tolerance channel budget, +0.0 vs -0.0 fails; under a positive budget, it passes.
    fs::copy(root.join("manifest"), root.join("manifest.json")).unwrap();
    let write = |name: &str, bytes: &[u8]| {
        fs::write(root.join(name), bytes).unwrap();
        hash(bytes)
    };
    let decision = |device: &str, channel_abs: f64| {
        let policy = json!({"version": 1, "id": device, "budgets": [
            {"field": "distance", "units": "dimensionless", "absolute": 0.0, "relative": 0.0},
            {"field": "channel_distance", "units": "dimensionless", "absolute": channel_abs, "relative": 0.0}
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
        "cpu_vs_google": decision("cpu", 0.125),
        "cuda_vs_google": decision("cuda", 0.0),
    });
    let digest = write("registration.json", registration.to_string().as_bytes());

    torch["device"] = json!("cpu");
    let cpu_report = public_report(compare(root, &google, &torch, &pin, &[".", &digest, "cpu"]));
    assert_eq!(cpu_report["different_channels"], 1);
    fs::remove_file(root.join("locator")).unwrap();

    torch["device"] = json!("cuda");
    let cuda_out = compare(root, &google, &torch, &pin, &[".", &digest, "cuda"]);
    assert_eq!(cuda_out.status.code(), Some(1));
    assert!(cuda_out.stdout.is_empty());
    assert_eq!(
        cuda_out.stderr,
        b"ODAQ comparison failed: channels over budget: 1, RMS over budget: 0\n"
    );
    let locator: Value = serde_json::from_slice(&fs::read(root.join("locator")).unwrap()).unwrap();
    assert_eq!(locator["first_channel_over_budget"]["id"], "private0/file0.wav");
    assert_eq!(locator["first_channel_over_budget"]["index"], 0);
    assert!(locator["first_rms_over_budget"].is_null());
}
