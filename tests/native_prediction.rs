mod support;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs;
use std::os::unix::fs::symlink;
use std::process::Command;
use verifyzimtohrli::hex::to_hex;

fn sha(bytes: &[u8]) -> String {
    to_hex(Sha256::digest(bytes))
}

#[test]
fn replay_requires_original_scores_build_and_independent_receipt_pin() {
    let scratch = support::Scratch::new();
    let root = &scratch.0;
    let write = |name: &str, data: &[u8]| fs::write(root.join(name), data).unwrap();
    let save = |name: &str, value: &Value| write(name, value.to_string().as_bytes());
    fs::create_dir_all(root.join("zimt/google_latest")).unwrap();
    fs::create_dir(root.join("odaq")).unwrap();
    let ext = "_pyohrli.cpython-313-x86_64-linux-gnu.so";
    write(&format!("zimt/google_latest/{ext}"), b"extension");
    write("zimt/google_latest/pyohrli.py", b"wrapper");
    write("zimt/native", b"probe");
    let pins: Value = serde_json::from_str(include_str!("../adapters/reference/pins.json")).unwrap();
    let mut build = json!({
        "inputs": pins, "native": sha(b"probe"), "google_dispatch": "Highway static SSE2",
        "files": {"google_latest": {(ext): sha(b"extension"), "pyohrli.py": sha(b"wrapper")}}
    });
    save("zimt/built.json", &build);
    let dispatch = json!({
        "version": "highway-dispatch-v1", "extension": "SSE2", "probe": "SSE2",
        "sha256": {(ext): sha(b"extension"), "native": sha(b"probe")}
    });
    save("zimt/dispatch.json", &dispatch);
    let mut pairs = Vec::new();
    let mut rows = Vec::new();
    let pcm = |i: usize| {
        let bytes = (i as f32 / 256.0).to_le_bytes().repeat(2);
        let digest = sha(&bytes);
        write(&format!("odaq/{digest}.f32le"), &bytes);
        digest
    };
    for i in 0..210 {
        let id = format!("private{}/file{}.wav", i / 7, i % 7);
        pairs.push(json!({
            "id": id, "reference_sha256": pcm(i / 7),
            "estimate_sha256": pcm(i), "samples_per_channel": 1,
            "ratings": 42, "channels": 2, "mos": i % 100
        }));
        rows.push(json!({"id": id, "distances": [0.25, i as f64 / 256.0]}));
    }
    let manifest = json!({"version": "odaq-v1-bsu", "sample_rate": 48000, "pairs": pairs});
    save("odaq/manifest.json", &manifest);
    let pin = sha(manifest.to_string().as_bytes());
    write("manifest.sha256", pin.as_bytes());
    let decoder = json!({"version": "odaq-decoder-v1"});
    write("decoder.sha256", sha(b"{\n  \"version\": \"odaq-decoder-v1\"\n}\n").as_bytes());
    save("odaq/decoder.json", &json!({
        "version": "odaq-receipt-v1", "decoder": decoder, "manifest_sha256": pin
    }));
    let mut google = json!({
        "version": "odaq-v1-bsu", "manifest_sha256": pin, "profile": "google", "rows": rows
    });
    save("zimt/odaq.json", &google);
    let mut torch = google.clone();
    torch["profile"] = json!("torch");
    torch["device"] = json!("cpu");
    let wheel = sha(b"wheel");
    save("match.json", &json!({"wheel_sha256": wheel}));

    // The installed observer only sees opaque IDs and placeholder ratings.
    fs::create_dir(root.join("observer")).unwrap();
    let mut blind = manifest.clone();
    let mut pending = torch.clone();
    for i in 0..210 {
        let id = json!(format!("trial{}/row{i}.wav", i / 7));
        blind["pairs"][i]["id"] = id.clone();
        blind["pairs"][i]["mos"] = json!(0);
        pending["rows"][i]["id"] = id;
    }
    let hash = |value: &Value| sha(value.to_string().as_bytes());
    let blind_pin = hash(&blind);
    pending["manifest_sha256"] = json!(blind_pin);
    save("observer/torch.pending", &pending);
    let pairs = blind["pairs"].as_array().unwrap();
    let rows = pending["rows"].as_array().unwrap();
    let calls = Value::Array(pairs.chunks(14).zip(rows.chunks(14)).map(|(batch, scores)| json!({
        "fs": 48000, "dtype": "torch.float32",
        "preds": batch.iter().map(|p| &p["estimate_sha256"]).collect::<Vec<_>>(),
        "target": batch.iter().map(|p| &p["reference_sha256"]).collect::<Vec<_>>(),
        "distances": scores.iter().map(|r| &r["distances"]).collect::<Vec<_>>()
    })).collect());
    save("observer/torch.pending.calls.json", &calls);
    let installed = json!({
        "schema": "installed-odaq-v1", "qualification": "UNMEASURED", "device": "cpu",
        "manifest_sha256": blind_pin, "wheel_sha256": wheel, "channels": 420,
        "predictions_sha256": hash(&pending)
    });
    save("observer/torch.pending.installed.json", &installed);
    let join = json!({
        "schema": "blind-odaq-join-v1", "manifest_sha256": pin,
        "blind_manifest_sha256": blind_pin, "installed_sha256": hash(&installed),
        "calls_sha256": hash(&calls), "joined_sha256": hash(&torch)
    });

    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_native_prediction"))
            .env("RUNNER_TEMP", root)
            .args(args)
            .output()
            .unwrap()
    };
    let sealed = run(&["seal"]);
    assert!(sealed.status.success());
    let receipt = fs::read(root.join("native-odaq.json")).unwrap();
    let expected = sha(&receipt);
    assert_eq!(sealed.stdout, format!("sha256={expected}\n").as_bytes());
    assert!(run(&["check", &expected]).status.success());

    // Capture the whole hosted command, including the file-access progress line.
    // Supply offline observer outputs through the existing child fixture.
    fs::create_dir_all(root.join("candidate-wheel/bin")).unwrap();
    fs::create_dir_all(root.join("target/debug")).unwrap();
    symlink(env!("CARGO_BIN_EXE_odaq"), root.join("target/debug/odaq")).unwrap();
    let child = root.join("candidate-wheel/bin/python");
    assert!(Command::new("rustc")
        .args(["--edition=2024", "tests/support/odaq_child.rs", "-o"])
        .arg(&child)
        .status().unwrap().success());
    for tool in ["id", "uv", "docker"] {
        symlink(&child, root.join("candidate-wheel/bin").join(tool)).unwrap();
    }
    let replay = || {
        Command::new(env!("CARGO_BIN_EXE_check_adapters"))
            .args(["torch", &sha(b"pinned scorer")])
            .current_dir(root)
            .env_clear()
            .env("PATH", root.join("candidate-wheel/bin"))
            .env("RUNNER_TEMP", root)
            .env("FAULT", "")
            .output().unwrap()
    };
    // A scorer that changed after checkout is refused before any container sees it.
    fs::create_dir_all(root.join("input-observers/benchmarks")).unwrap();
    write("input-observers/benchmarks/odaq.py", b"changed scorer");
    let changed = replay();
    assert!(!changed.status.success());
    assert_eq!(changed.stderr, b"Private ODAQ replay failed during scorer pin\n");
    assert!(!root.join("blind-output").exists());
    fs::remove_dir_all(root.join("blind-input")).unwrap();
    write("input-observers/benchmarks/odaq.py", b"pinned scorer");
    let adapter = replay();
    assert!(adapter.status.success(), "{adapter:?}");
    assert_eq!(adapter.stderr, b"ODAQ cpu file access controls passed. Network configured off, denial not measured.\n");
    assert_eq!(serde_json::from_slice::<Value>(&adapter.stdout).unwrap()["channels"], 420);
    assert_eq!(fs::read(root.join("torch-join.json")).unwrap(), join.to_string().as_bytes());
    let reject = || {
        let out = run(&["compare", &expected]);
        assert_eq!(out.status.code(), Some(2));
        assert!(out.stdout.is_empty() && !root.join("bound-worst.json").exists());
    };
    google["rows"][0]["distances"][0] = json!(0.5);
    save("zimt/odaq.json", &google);
    reject();
    // A replacement receipt consistent with the changed scores still lacks the original pin.
    assert!(!run(&["seal"]).status.success());
    fs::remove_file(root.join("native-odaq.json")).unwrap();
    assert!(run(&["seal"]).status.success());
    reject();
    write("native-odaq.json", &receipt);
    google["rows"][0]["distances"][0] = json!(0.25);
    save("zimt/odaq.json", &google);
    build["google_dispatch"] = json!("Highway static SSSE3");
    save("zimt/built.json", &build);
    reject();
    build["google_dispatch"] = json!("Highway static SSE2");
    save("zimt/built.json", &build);
    for name in [
        "zimt/native",
        "zimt/built.json",
        "zimt/dispatch.json",
        "odaq/decoder.json",
        "odaq/manifest.json",
        "blind-input/manifest.json",
        "torch.pending",
        "torch.pending.installed.json",
        "torch.pending.calls.json",
        "torch-join.json",
        "torch.json",
    ] {
        let original = fs::read(root.join(name)).unwrap();
        write(name, &[original.as_slice(), b" "].concat());
        reject();
        write(name, &original);
    }
    // Rehashing the join cannot turn changed channel values into observed ones.
    let mut changed = torch.clone();
    changed["rows"][0]["distances"][0] = json!(0.5);
    let mut replacement = join.clone();
    replacement["joined_sha256"] = json!(hash(&changed));
    save("torch.json", &changed);
    save("torch-join.json", &replacement);
    reject();
    save("torch.json", &torch);
    save("torch-join.json", &join);

    // Even a matching join digest cannot move the attestation to the restored IDs.
    let mut wrong = installed.clone();
    wrong["manifest_sha256"] = json!(pin);
    wrong["predictions_sha256"] = json!(hash(&torch));
    replacement = join.clone();
    replacement["installed_sha256"] = json!(hash(&wrong));
    save("torch.pending.installed.json", &wrong);
    save("torch-join.json", &replacement);
    reject();
    save("torch.pending.installed.json", &installed);
    save("torch-join.json", &join);

    // Repeated keys (failing value first, passing value last) in any dynamically
    // typed receipt must be rejected during sealing or bound comparison.
    fs::remove_file(root.join("native-odaq.json")).unwrap();
    for (name, old, new) in [
        (
            "zimt/built.json",
            r#""google_dispatch":"Highway static SSE2""#,
            r#""google_dispatch":"Highway static SSSE3","google_dispatch":"Highway static SSE2""#,
        ),
        (
            "zimt/built.json",
            r#""cxxflags":"#,
            r#""cxxflags":"wrong","cxxflags":"#,
        ),
        (
            "zimt/dispatch.json",
            r#""extension":"SSE2""#,
            r#""extension":"SSSE3","extension":"SSE2""#,
        ),
        (
            "odaq/decoder.json",
            r#""version":"odaq-receipt-v1""#,
            r#""version":"wrong","version":"odaq-receipt-v1""#,
        ),
        (
            "odaq/decoder.json",
            r#""version":"odaq-decoder-v1""#,
            r#""version":"wrong","version":"odaq-decoder-v1""#,
        ),
        (
            "zimt/odaq.json",
            r#""profile":"google""#,
            r#""profile":"torch","profile":"google""#,
        ),
    ] {
        let original = fs::read_to_string(root.join(name)).unwrap();
        let ambiguous = original.replacen(old, new, 1);
        assert_ne!(ambiguous, original, "{name}: {old}");
        write(name, ambiguous.as_bytes());
        let out = run(&["seal"]);
        assert_eq!(out.status.code(), Some(2), "{name}: {old}");
        assert!(out.stdout.is_empty() && !root.join("native-odaq.json").exists());
        write(name, original.as_bytes());
    }
    write("native-odaq.json", &receipt);

    let original_match = fs::read_to_string(root.join("match.json")).unwrap();
    let ambiguous_match = original_match.replacen(
        r#""wheel_sha256":"#,
        &format!(r#""wheel_sha256":"{}","wheel_sha256":"#, "0".repeat(64)),
        1,
    );
    assert_ne!(ambiguous_match, original_match);
    write("match.json", ambiguous_match.as_bytes());
    reject();
    write("match.json", original_match.as_bytes());

    let diagnostic = Command::new(env!("CARGO_BIN_EXE_odaq"))
        .current_dir(root)
        .args([
            "compare", "odaq/manifest.json", &pin, "zimt/odaq.json", "torch.json", "direct-worst.json",
        ])
        .output()
        .unwrap();
    assert!(diagnostic.status.success());
    let restored = run(&["compare", &expected]);
    assert!(restored.status.success());
    assert_eq!(restored.stdout, diagnostic.stdout);
    assert_eq!(restored.stdout, adapter.stdout);
    let report: Value = serde_json::from_slice(&restored.stdout).unwrap();
    assert_eq!(report["channels"], 420);
    assert_eq!(report["different_channels"], 0);
}
