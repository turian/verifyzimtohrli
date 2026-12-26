//! A release verification that stops before it writes a receipt must not leave an earlier
//! run's PASS where the runbook tells us to read the result.
#![cfg(target_os = "linux")]

use std::fs;
use std::path::Path;
use std::process::Command;

mod support;

const FILES: [&str; 2] = ["release-verify.json", "release-verify.sha256"];

/// Put an earlier run's receipt in the output directory, run `program` where it must stop,
/// and require that only the unrelated file remains.
fn blocked_run_leaves_no_receipt(program: &Path) {
    let work = support::Scratch::new();
    let out = work.0.join("out");
    fs::create_dir(&out).unwrap();
    for name in FILES.into_iter().chain(["unrelated.log"]) {
        fs::write(out.join(name), "an earlier PASS").unwrap();
    }
    // The bootstrap refuses an empty data directory, and release_verify refuses to run
    // outside a Git checkout.
    let run = Command::new(program)
        .current_dir(&work.0)
        .env("OUT_DIR", &out)
        .env("DEVBOX_DATA_DIR", "")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert_eq!(run.status.code(), Some(2), "{stderr}");
    assert!(stderr.contains("BLOCKED"), "{stderr}");
    for name in FILES {
        assert!(!out.join(name).exists(), "an earlier {name} survived");
    }
    assert!(out.join("unrelated.log").exists());
}

#[test]
fn blocked_verification_removes_the_earlier_receipt() {
    blocked_run_leaves_no_receipt(Path::new(env!("CARGO_BIN_EXE_release_verify")));
}

#[test]
fn blocked_bootstrap_removes_the_earlier_receipt() {
    let work = support::Scratch::new();
    let program = work.0.join("bootstrap");
    let source = concat!(env!("CARGO_MANIFEST_DIR"), "/scripts/release_bootstrap.rs");
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let built = Command::new(rustc)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args(["--edition=2024", source, "-o"])
        .arg(&program)
        .status()
        .unwrap();
    assert!(built.success());
    blocked_run_leaves_no_receipt(&program);
}
