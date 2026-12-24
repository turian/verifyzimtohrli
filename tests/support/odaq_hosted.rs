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

fn step(command: &str) -> String {
    let workflow: Value =
        serde_yaml_ng::from_str(include_str!("../../.github/workflows/reference.yml")).unwrap();
    let job = &workflow["jobs"]["smoke"];
    assert_eq!(job["defaults"]["run"]["shell"], "bash");
    let mut steps = job["steps"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|s| s["run"].as_str().is_some_and(|body| body.contains(command)));
    let found = steps.next().expect("missing hosted command");
    assert!(steps.next().is_none(), "ambiguous hosted command");
    // `run` below uses the job's bash in one directory. A step that overrides
    // either would be replayed differently from how the worker runs it.
    assert!(matches!(found["shell"].as_str(), None | Some("bash")), "{command}");
    if command != "python3 -I collection.py" {
        assert!(found["working-directory"].is_null(), "{command}");
    }
    found["run"].as_str().unwrap().to_owned()
}

fn executable(name: &str) -> PathBuf {
    env::split_paths(&env::var_os("PATH").unwrap())
        .map(|dir| dir.join(name))
        .find(|file| file.is_file())
        .unwrap()
        .canonicalize()
        .unwrap()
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
        .output()
        .unwrap()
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
    symlink(child, root.join("bin/curl")).unwrap();
    symlink(executable("python3"), root.join("bin/python3")).unwrap();
    symlink(env!("CARGO_BIN_EXE_wav-guard"), root.join("bin/wav-guard")).unwrap();
    symlink(env!("CARGO_BIN_EXE_check_stage"), root.join("bin/check_stage")).unwrap();
    // The importer resolves the decoder path before calling it.
    fs::copy(child, root.join("bin/ffmpeg")).unwrap();
    fs::write(root.join("ODAQ.zip"), b"private-archive").unwrap();

    let script = step("ODAQ.zip BSU.zip odaq");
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
    private_log(root, "stage.stderr", "private-ffmpeg-stdout");
    private_log(root, "stage.stderr", "private-ffmpeg-stderr");
    private_log(root, "stage.stderr", "returned non-zero exit status 37");
    // The Hub step leaves stdout public for the reader's progress and redirects
    // only stderr. A decoder that writes to stdout must not reach the public log.
    let hub = step("python3 -I collection.py");
    assert!(hub.contains("2>stage.stderr") && !hub.contains(">stage.stdout"));
    let hub_like = String::from(
        "umask 077 && python3 -I -B \"$GITHUB_WORKSPACE/adapters/odaq/test_stage.py\" \
         Study.test_two_pass_control_preserves_the_shared_manifest 2>stage.stderr"
    );
    quiet(run(root, &hub_like, "ffmpeg"), 1);
    private_log(root, "stage.stderr", "private-ffmpeg-stdout");
    quiet(run(root, pin, ""), 0);
    assert_eq!(fs::read_to_string(root.join("decoder.sha256")).unwrap(), digest);
}

fn native(root: &Path, child: &Path) {
    // Stop at the summary. Sealing a real build requires separate native evidence.
    let marker = "google-summary.json";
    let script = step(marker);
    let last = script.lines().position(|line| line.contains(marker)).unwrap();
    let google: String = script.split_inclusive('\n').take(last + 1).collect();
    let variation = step("target/debug/odaq variation");
    fs::create_dir(root.join("zimt")).unwrap();
    fs::create_dir(root.join("odaq")).unwrap();
    let (pin, scores, torch) = study(root);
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
    let mut duplicate = scores.clone();
    duplicate["rows"][1] = duplicate["rows"][0].clone();
    for text in [duplicate.to_string(), "{\"private-canary\"".to_owned()] {
        fs::write(&path, text).unwrap();
        quiet(run(root, &google, ""), 1);
        private_log(root, "google.stderr", "ODAQ comparison failed: ");
    }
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
    fs::write(root.join("torch.json"), torch.to_string()).unwrap();
}

fn crosscheck(root: &Path, child: &Path) {
    fs::create_dir_all(root.join("candidate/.venv/bin")).unwrap();
    symlink(child, root.join("candidate/.venv/bin/python")).unwrap();
    symlink(env!("CARGO_BIN_EXE_check_adapters"), root.join("target/debug/check_adapters")).unwrap();
    // Control the observer protocol only. These canned values are not rank evidence.
    for (profile, rho) in [("google", 0.5), ("torch", -0.5)] {
        let summary = json!({
            "profile": profile, "pairs": 210, "spearman_signed": rho, "spearman_abs": 0.5,
        });
        fs::write(root.join(format!("{profile}-summary.json")), summary.to_string()).unwrap();
    }
    let marker = "target/debug/check_adapters crosscheck";
    let script = step(marker);
    let command = script.lines().find(|s| s.contains(marker)).unwrap();
    let out = run(root, command, "python");
    assert_eq!(out.status.code(), Some(1));
    assert!(out.stdout.is_empty());
    assert_eq!(out.stderr, b"Private ODAQ cross-check failed\n");
    assert_eq!(fs::read(root.join("observer-exit")).unwrap(), b"37");
    let out = run(root, command, "");
    assert!(out.status.success() && out.stderr.is_empty());
    assert_eq!(out.stdout, b"google 210 complete stereo rows, signed and absolute rank checks passed\n\
                             torch 210 complete stereo rows, signed and absolute rank checks passed\n");
}

fn source_guard(root: &Path) {
    let script = step("ODAQ acquisition failed: bad_revision");
    let out_file = root.join("odaq-source.github-output");
    let check = |event_name: &str, study_enabled: &str, odaq_source: &str| {
        fs::write(&out_file, b"").unwrap();
        let out = Command::new("/bin/bash")
            .args(["--noprofile", "--norc", "-eo", "pipefail", "-c", &script])
            .env_clear()
            .env("LC_ALL", "C")
            .env("EVENT_NAME", event_name)
            .env("STUDY_ENABLED", study_enabled)
            .env("ODAQ_SOURCE", odaq_source)
            .env("GITHUB_OUTPUT", &out_file)
            .current_dir(root)
            .output()
            .unwrap();
        let emitted = fs::read_to_string(&out_file).unwrap();
        (out, emitted)
    };
    let (ok, emitted) = check("pull_request", "", "");
    assert!(ok.status.success() && ok.stdout.is_empty() && ok.stderr.is_empty());
    assert_eq!(emitted, "source=none\n");

    let (ok, emitted) = check(
        "workflow_dispatch",
        "true",
        verifyzimtohrli::odaq::DEFAULT_HUB_REVISION,
    );
    assert!(ok.status.success() && ok.stdout.is_empty() && ok.stderr.is_empty());
    assert_eq!(
        emitted,
        format!(
            "source=hub\nrevision={}\n",
            verifyzimtohrli::odaq::DEFAULT_HUB_REVISION
        )
    );

    let (ok, emitted) = check(
        "workflow_dispatch",
        "true",
        verifyzimtohrli::odaq::EXPLICIT_ZENODO_SOURCE,
    );
    assert!(ok.status.success() && ok.stdout.is_empty() && ok.stderr.is_empty());
    assert_eq!(emitted, "source=zenodo\n");

    let short = &verifyzimtohrli::odaq::DEFAULT_HUB_REVISION[..39];
    let long = format!("{}0", verifyzimtohrli::odaq::DEFAULT_HUB_REVISION);
    let upper = verifyzimtohrli::odaq::DEFAULT_HUB_REVISION.to_uppercase();
    let newline = format!("{}\n", verifyzimtohrli::odaq::DEFAULT_HUB_REVISION);
    for bad in [
        "",
        "main",
        verifyzimtohrli::odaq::DEFAULT_HUB_TAG,
        "ZENODO",
        "Zenodo",
        "zEnOdO",
        "zenodo ",
        " zenodo",
        "zenodo\n",
        short,
        &long,
        &upper,
        &newline,
    ] {
        let (out, emitted) = check("workflow_dispatch", "true", bad);
        assert_eq!(out.status.code(), Some(2), "unexpected exit for {bad:?}");
        assert!(out.stdout.is_empty());
        assert!(emitted.is_empty(), "must not emit output for {bad:?}");
        assert_eq!(out.stderr, b"ODAQ acquisition failed: bad_revision\n");
    }
    fs::remove_file(&out_file).unwrap();
}

pub fn failures_keep_both_streams_private() {
    let scratch = Scratch::new();
    let root = scratch.0.join("private-canary");
    fs::create_dir_all(root.join("bin")).unwrap();
    fs::create_dir_all(root.join("target/debug")).unwrap();
    for tool in ["cat", "cp", "cmp"] {
        symlink(executable(tool), root.join("bin").join(tool)).unwrap();
    }
    let child = root.join("child");
    assert!(Command::new("rustc")
        .arg("--edition=2024")
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/support/odaq_child.rs"))
        .arg("-o")
        .arg(&child)
        .status()
        .unwrap()
        .success());
    source_guard(&root);
    staging(&root, &child);
    native(&root, &child);
    crosscheck(&root, &child);
}
