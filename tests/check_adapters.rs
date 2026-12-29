mod support;

use serde_json::json;
use sha2::{Digest, Sha256};
use std::{fs, process::Command};
use support::Scratch;
use verifyzimtohrli::hex::to_hex;

#[test]
fn cli_receipts_subcommand_accepts_matching_bundle_and_blocks_mismatches() {
    let dir = Scratch::new();
    let root = &dir.0;
    let sha = |b: &[u8]| to_hex(Sha256::digest(b));
    let files = [
        ("first.json", b"first".as_slice()),
        ("second.json", b"second".as_slice()),
        ("batched.json", b"batched".as_slice()),
        ("batched.json.batch-order.json", b"batch_order".as_slice()),
    ];
    for (name, content) in files {
        fs::write(root.join(format!("candidate-controls-{name}")), content).unwrap();
    }
    let archive = json!({"identity": "MATCH", "wheel_sha256": "wheel"});
    let replay = json!({
        "schema": "installed-wheel-replay-v1",
        "archive": archive,
        "receipts_sha256": {
            "first": sha(b"first"),
            "second": sha(b"second"),
            "batched": sha(b"batched"),
            "batch_order": sha(b"batch_order"),
        },
    });
    fs::write(root.join("match.json"), archive.to_string()).unwrap();
    fs::write(root.join("candidate-wheel-replay.json"), replay.to_string()).unwrap();

    let run = || {
        Command::new(env!("CARGO_BIN_EXE_check_adapters"))
            .arg("receipts")
            .env("RUNNER_TEMP", root)
            .output()
            .unwrap()
    };

    let ok = run();
    assert!(
        ok.status.success(),
        "{}",
        String::from_utf8_lossy(&ok.stderr)
    );
    assert!(ok.stderr.is_empty());

    // Tampered file content -> receipts() returns Ok(false) -> exit 2.
    fs::write(root.join("candidate-controls-first.json"), b"tampered").unwrap();
    let mismatch = run();
    assert_eq!(mismatch.status.code(), Some(2));
    assert_eq!(
        mismatch.stderr,
        b"BLOCKED CPU replay archive or receipt mismatch\n"
    );

    // Missing match.json -> receipts() returns Err(_) -> exit 2.
    fs::write(root.join("candidate-controls-first.json"), b"first").unwrap();
    fs::remove_file(root.join("match.json")).unwrap();
    let missing = run();
    assert_eq!(missing.status.code(), Some(2));
    assert_eq!(
        missing.stderr,
        b"BLOCKED CPU replay archive or receipt mismatch\n"
    );

    // Restoring match.json recovers cleanly.
    fs::write(root.join("match.json"), archive.to_string()).unwrap();
    assert!(run().status.success());
}
