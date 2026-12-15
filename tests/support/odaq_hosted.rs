//! Run the private steps with only local commands on PATH. No downloads, real
//! archives, container builds or privileged processes are needed for these faults.
use super::{Scratch, public_report, study};
use serde_json::{Value, json};
use std::{
    env, fs,
    os::unix::fs::{PermissionsExt, symlink},
    path::{Path, PathBuf},
    process::{Command, Output},
};

fn step(name: &str) -> String {
    let workflow: Value =
        serde_yaml_ng::from_str(include_str!("../../.github/workflows/reference.yml")).unwrap();
    let job = &workflow["jobs"]["smoke"];
    assert_eq!(job["defaults"]["run"]["shell"], "bash");
    job["steps"].as_array().unwrap().iter()
        .find(|s| s["name"] == name).unwrap()["run"]
        .as_str().unwrap().to_owned()
}

fn executable(name: &str) -> PathBuf {
    env::split_paths(&env::var_os("PATH").unwrap())
        .map(|dir| dir.join(name))
        .find(|file| file.is_file()).unwrap().canonicalize().unwrap()
}

fn run(root: &Path, script: &str, fault: &str) -> Output {
    Command::new("/bin/bash")
        .args(["--noprofile", "--norc", "-eo", "pipefail", "-c", script])
        .env_clear()
        .env("PATH", root.join("bin"))
        .env("HOME", root)
        .env("RUNNER_TEMP", root)
        .env("GITHUB_WORKSPACE", env!("CARGO_MANIFEST_DIR"))
        .env("FAULT", fault)
        .current_dir(root)
        .output().unwrap()
}

fn quiet(out: Output, code: i32) {
    assert_eq!(out.status.code(), Some(code));
    assert!(out.stdout.is_empty() && out.stderr.is_empty());
}

fn private_log(root: &Path, name: &str, marker: &str) {
    let file = root.join(name);
    assert_eq!(file.metadata().unwrap().permissions().mode() & 0o077, 0);
    assert!(fs::read_to_string(file).unwrap().contains(marker), "{name}");
}

fn staging(root: &Path, child: &Path) {
    symlink(executable("true"), root.join("bin/curl")).unwrap();
    symlink(executable("python3"), root.join("bin/python3")).unwrap();
    // The importer resolves the decoder path before calling it.
    fs::copy(child, root.join("bin/ffmpeg")).unwrap();
    fs::write(root.join("ODAQ.zip"), b"private-archive").unwrap();

    let script = step("Stage both original archives on this worker only");
    let (pin, _) = script.split_once("python3 -I \"$importer\" ODAQ.zip").unwrap();
    quiet(run(root, pin, ""), 0);
    let digest = fs::read_to_string(root.join("decoder.sha256")).unwrap();
    assert_eq!(digest.trim().len(), 64);
    assert!(digest.trim().bytes().all(|b| b.is_ascii_hexdigit()));

    quiet(run(root, &script, ""), 1);
    private_log(root, "stage.stderr", "wrong SHA-256 for ODAQ.zip");
    assert!(!root.join("odaq").exists());

    // Use the existing two-pass fixture in place of the pinned publisher ZIPs.
    // Keep the workflow's descriptor setup and the real stage.decode call.
    let decode = format!(
        "{pin}python3 -I -B \"$GITHUB_WORKSPACE/adapters/odaq/test_stage.py\" \
         Study.test_two_pass_control_preserves_the_shared_manifest"
    );
    quiet(run(root, &decode, "ffmpeg"), 1);
    private_log(root, "stage.stdout", "private-ffmpeg-stdout");
    private_log(root, "stage.stderr", "private-ffmpeg-stderr");
    private_log(root, "stage.stderr", "returned non-zero exit status 37");
    quiet(run(root, pin, ""), 0);
    assert_eq!(fs::read_to_string(root.join("decoder.sha256")).unwrap(), digest);
}

fn native(root: &Path, child: &Path) {
    let google = step("Check all full-length Google observations");
    let variation = step("Repeat the sealed reference and change only the static vector target");
    fs::create_dir(root.join("zimt")).unwrap();
    fs::create_dir(root.join("odaq")).unwrap();
    let (pin, scores, _) = study(root);
    fs::rename(root.join("manifest"), root.join("odaq/manifest.json")).unwrap();
    fs::write(root.join("manifest.sha256"), &pin).unwrap();
    let path = root.join("zimt/odaq.json");
    fs::write(&path, scores.to_string()).unwrap();
    symlink(env!("CARGO_BIN_EXE_odaq"), root.join("target/debug/odaq")).unwrap();
    symlink(child, root.join("target/debug/reference_ssse3")).unwrap();
    fs::remove_file(root.join("bin/python3")).unwrap();
    symlink(child, root.join("bin/python3")).unwrap();

    quiet(run(root, &google, "python3"), 37);
    private_log(root, "native-study.stdout", "private-python3-stdout");
    private_log(root, "google.stderr", "private-python3-stderr");
    assert!(!root.join("google-summary.json").exists());

    let mut bad = scores.clone();
    bad["rows"][0]["id"] = json!("private-unknown/file.wav");
    fs::write(&path, bad.to_string()).unwrap();
    quiet(run(root, &google, ""), 1);
    private_log(root, "google.stderr", "ODAQ comparison failed: missing score");
    fs::write(&path, scores.to_string()).unwrap();
    quiet(run(root, &google, ""), 0);
    private_log(root, "google-summary.json", &pin);

    let failed = run(root, &variation, "reference_ssse3");
    assert_eq!(failed.status.code(), Some(37));
    assert_eq!(failed.stdout, b"Identical Google SSE2 replay on 210 stereo trials\n");
    assert!(failed.stderr.is_empty());
    private_log(root, "variation.stdout", "private-reference_ssse3-stdout");
    private_log(root, "variation.stderr", "private-reference_ssse3-stderr");
    let mut restored = run(root, &variation, "");
    restored.stdout = restored.stdout.strip_prefix(&failed.stdout[..]).unwrap().to_vec();
    assert_eq!(public_report(restored)["different_channels"], 0);
}

fn torch(root: &Path, child: &Path) {
    symlink(child, root.join("bin/sudo")).unwrap();
    symlink(env!("CARGO_BIN_EXE_check_adapters"), root.join("target/debug/check_adapters")).unwrap();
    fs::write(root.join("match.json"), json!({"wheel_sha256": "a".repeat(64)}).to_string()).unwrap();
    let script = step("Check the same full trials on CPU and cross-check both rank statistics");
    for (fault, message) in [
        ("sudo", "Private Torch replay failed"),
        ("", "Private Torch replay was not silent"),
    ] {
        let out = run(root, &script, fault);
        assert_eq!(out.status.code(), Some(1));
        assert!(out.stdout.is_empty());
        assert_eq!(out.stderr, format!("Error: \"{message}\"\n").as_bytes());
        for stream in ["stdout", "stderr"] {
            let name = format!("torch-{stream}");
            private_log(root, &name, &format!("private-sudo-{stream}"));
            fs::remove_file(root.join(name)).unwrap();
        }
        assert!(!root.join("torch.json").exists());
    }
}

#[test]
fn hosted_odaq_failures_keep_both_streams_private() {
    let scratch = Scratch::new();
    let root = scratch.0.join("private-canary");
    fs::create_dir_all(root.join("bin")).unwrap();
    fs::create_dir_all(root.join("target/debug")).unwrap();
    for tool in ["cat", "cp", "cmp", "id"] {
        symlink(executable(tool), root.join("bin").join(tool)).unwrap();
    }
    let child = root.join("child");
    assert!(Command::new("rustc")
        .args(["--edition=2024", "tests/support/odaq_child.rs", "-o"])
        .arg(&child).status().unwrap().success());
    staging(&root, &child);
    native(&root, &child);
    torch(&root, &child);
}
