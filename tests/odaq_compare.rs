mod support;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, process::Command};
use support::Scratch;

#[test]
fn private_comparison_aligns_channels_and_rejects_incomplete_or_misbound_inputs() {
    let scratch = Scratch::new();
    let root = &scratch.0;
    let mut pairs = Vec::new();
    let mut rows = Vec::new();
    for i in 0..210 {
        let id = format!("private{}/file{}.wav", i / 7, i % 7);
        pairs.push(json!({
            "id": id, "reference_sha256": "a".repeat(64), "estimate_sha256": format!("{i:064x}"),
            "channels": 2, "samples_per_channel": 48_000, "ratings": 42, "mos": i % 100,
        }));
        let distances = if i == 0 { [0., 1.] } else { [0.25, 0.25] };
        rows.push(json!({"id": id, "distances": distances}));
    }
    let manifest = json!({"version": "odaq-v1-bsu", "sample_rate": 48_000, "pairs": pairs});
    let bytes = serde_json::to_vec(&manifest).unwrap();
    let pin = format!("{:x}", Sha256::digest(&bytes));
    fs::write(root.join("manifest"), bytes).unwrap();
    let google = json!({
        "version": "odaq-v1-bsu", "profile": "google", "manifest_sha256": pin, "rows": rows,
    });
    let mut torch = google.clone();
    torch["profile"] = "torch".into();
    torch["rows"].as_array_mut().unwrap().reverse();

    let locator = root.join("locator");
    let compare = |a: &Value, b: &Value, digest: &str, extra: &[&str]| {
        fs::write(root.join("a"), a.to_string()).unwrap();
        fs::write(root.join("b"), b.to_string()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_odaq"))
            .current_dir(root)
            .args(["compare", "manifest", digest, "a", "b", "locator"])
            .args(extra)
            .output()
            .unwrap()
    };
    let run = |a: &Value, b: &Value, digest: &str| compare(a, b, digest, &[]);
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
    assert_eq!(
        original.0,
        json!({
            "pairs": 210, "channels": 420, "different_channels": 0, "different_rms": 0,
            "max_abs_channel": 0.0, "max_abs_rms": 0.0,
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
    let (report, private) = read(&altered);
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

    let policy = json!({"version": 1, "id": "fixture", "budgets": [
        {"field": "distance", "units": "dimensionless", "absolute": 0.5, "relative": 0.},
        {"field": "channel_distance", "units": "dimensionless", "absolute": 0.125, "relative": 0.5}
    ]}).to_string();
    let hash = format!("{:x}", Sha256::digest(policy.as_bytes()));
    fs::write(root.join("cpu.json"), &policy).unwrap();
    let checked = |b: &Value| compare(&google, b, &pin, &["cpu.json", &hash]);

    // The largest gap passes at Google 1. The last channel has a tighter limit.
    let mut edge = torch.clone();
    edge["rows"][209]["distances"] = json!([0.125, 1.5]);
    edge["rows"][0]["distances"][1] = json!(0.5_f64.next_down());
    assert!(checked(&edge).status.success());
    fs::remove_file(&locator).unwrap();
    edge["rows"][0]["distances"][1] = json!(0.5_f64.next_up());
    let failure = checked(&edge);
    assert!(!failure.status.success() && failure.stdout.is_empty());
    assert!(String::from_utf8_lossy(&failure.stderr).contains("channels over budget: 1"));
    assert!(!locator.exists());
    let strict = policy.replacen(r#""absolute":0.5"#, r#""absolute":0.0"#, 1);
    let strict_hash = format!("{:x}", Sha256::digest(strict.as_bytes()));
    fs::write(root.join("cpu.json"), strict).unwrap();
    edge["rows"][0]["distances"][1] = json!(0.25);
    let failure = compare(&google, &edge, &pin, &["cpu.json", &strict_hash]);
    assert!(String::from_utf8_lossy(&failure.stderr).contains("RMS over budget: 1"));
    assert!(!locator.exists());
    assert!(!checked(&torch).status.success());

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
