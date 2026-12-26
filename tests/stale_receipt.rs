//! A release verification that stops before it writes a receipt must not leave an earlier
//! run's PASS where the runbook tells us to read the result.
#![cfg(target_os = "linux")]

use std::fs;
use std::path::Path;
use std::process::Command;

#[allow(dead_code)]
#[path = "../scripts/receipt_dir.rs"]
mod receipt_dir;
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

/// `make release-verify` can stop before it starts any of our Rust code: off Linux, without a
/// working rustc, or when the build fails. It must find the directory as the Rust code does.
#[test]
fn make_removes_the_earlier_receipt_before_it_can_stop() {
    use std::os::unix::fs::PermissionsExt;

    let work = support::Scratch::new();
    let tools = work.0.join("tools");
    fs::create_dir(&tools).unwrap();
    fs::write(tools.join("uname"), "#!/bin/sh\necho Darwin\n").unwrap();
    fs::set_permissions(tools.join("uname"), fs::Permissions::from_mode(0o755)).unwrap();
    let path = std::env::var("PATH").unwrap();
    let not_linux = format!("{}:{path}", tools.display());

    // Shell syntax in a name must stay text.
    let odd = work.0.join("a  b\"c'd;e$(touch ran)`touch ran`$HOME*");
    let [first, second, third] = ["first", "second", "third"].map(|name| work.0.join(name));
    let dirs = [&odd, &first, &second, &third];
    let text = |path: &Path| path.to_str().unwrap().to_owned();
    let padded = format!(" \t{} ", text(&first));
    for (path, rustc, reason) in [
        (&not_linux, "rustc", "not Darwin"),
        (&path, "no-such-rustc", "cannot build the bootstrap"),
        (&path, "false", "cannot build the bootstrap"),
    ] {
        for values in [
            [Some(text(&odd)), Some(text(&second)), None],
            [Some(padded.clone()), Some(text(&second)), Some(text(&third))],
            [Some("  ".into()), Some(text(&second)), Some(text(&third))],
            [None, Some(String::new()), Some(text(&third))],
        ] {
            for dir in dirs {
                fs::create_dir_all(dir).unwrap();
                for name in FILES.into_iter().chain(["unrelated.log"]) {
                    fs::write(dir.join(name), "an earlier PASS").unwrap();
                }
            }
            let mut make = Command::new("make");
            make.args(["-C", env!("CARGO_MANIFEST_DIR"), "release-verify"])
                .arg(format!("RUSTC={rustc}"))
                .env("PATH", path);
            for (name, value) in ["OUT_DIR", "DEVBOX_OUT_DIR", "DEVBOX_DATA_OUT"].iter().zip(&values) {
                match value {
                    Some(value) => make.env(name, value),
                    None => make.env_remove(name),
                };
            }
            let run = make.output().unwrap();
            let stderr = String::from_utf8_lossy(&run.stderr);
            assert_eq!(run.status.code(), Some(2), "{stderr}");
            assert!(stderr.contains("BLOCKED") && stderr.contains(reason), "{stderr}");
            let [a, b, c] = values.each_ref().map(Option::as_deref);
            let chosen = receipt_dir::resolve_out_dir(None, a, b, c);
            for dir in dirs {
                for name in FILES {
                    assert_eq!(dir.join(name).exists(), *dir != chosen, "{values:?}: {dir:?} {name}");
                }
                assert!(dir.join("unrelated.log").exists());
            }
        }
    }
    assert!(!Path::new(env!("CARGO_MANIFEST_DIR")).join("ran").exists());
}
