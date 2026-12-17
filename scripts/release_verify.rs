//! Run release verification on a Linux devbox or worker and emit a SHA-256-pinned receipt.
#[allow(dead_code)]
mod devbox_receipt;

use devbox_receipt::{
    ReceiptInput, REQUIRED_STEPS, StepRecord, Toolchains, format_utc, is_sha1, write_receipt,
};
use serde_json::Value;
use std::env;
use std::fs;
use std::io::{self, Write};
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{self, Command, ExitCode, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const DEFAULT_OUT_DIR: &str = "target/release-verify";
const USAGE: &str = "usage: release_verify [--out-dir DIR]";

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(prefix: &str) -> Result<Self, String> {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|e| format!("system clock error: {e}"))?
            .as_nanos();
        let path = env::temp_dir().join(format!("{prefix}-{}-{nonce}", process::id()));
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&path)
            .map_err(|e| format!("create {}: {e}", path.display()))?;
        Ok(Self(path))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct StepFailure {
    exit_code: i64,
    message: String,
}

impl StepFailure {
    fn new(exit_code: i64, message: impl Into<String>) -> Self {
        let code = if exit_code == 0 { 1 } else { exit_code };
        Self {
            exit_code: code,
            message: message.into(),
        }
    }
}

fn check_platform(os: &str) -> Result<(), String> {
    if os != "linux" {
        return Err(format!(
            "BLOCKED make release-verify runs on a Linux devbox or CI worker, not {os}; run it through devbox run or use make verify"
        ));
    }
    Ok(())
}

fn non_empty(value: Option<&str>) -> Option<&str> {
    value.map(str::trim).filter(|s| !s.is_empty())
}

fn resolve_out_dir(
    cli: Option<&str>,
    out_dir: Option<&str>,
    devbox_out_dir: Option<&str>,
    devbox_data_out: Option<&str>,
) -> PathBuf {
    for candidate in [cli, out_dir, devbox_out_dir, devbox_data_out] {
        if let Some(dir) = non_empty(candidate) {
            return PathBuf::from(dir);
        }
    }
    PathBuf::from(DEFAULT_OUT_DIR)
}

fn duration_seconds(elapsed: Duration) -> f64 {
    (elapsed.as_millis() as f64) / 1000.0
}

fn now_utc() -> Result<String, String> {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| format!("system clock error: {e}"))?
        .as_secs();
    Ok(format_utc(secs))
}

fn capture_stdout(cmd: &mut Command) -> Result<String, StepFailure> {
    let output = cmd.stderr(Stdio::inherit()).output().map_err(|e| {
        let code = match e.kind() {
            io::ErrorKind::NotFound => 127,
            io::ErrorKind::PermissionDenied => 126,
            _ => 1,
        };
        StepFailure::new(code, format!("{cmd:?}: {e}"))
    })?;
    if !output.status.success() {
        return Err(StepFailure::new(
            i64::from(output.status.code().unwrap_or(1)),
            format!("{cmd:?} exited with {}", output.status),
        ));
    }
    String::from_utf8(output.stdout)
        .map_err(|e| StepFailure::new(1, format!("{cmd:?} produced non-UTF-8 stdout: {e}")))
}

fn run_status(cmd: &mut Command) -> Result<(), StepFailure> {
    let status = cmd.status().map_err(|e| {
        let code = match e.kind() {
            io::ErrorKind::NotFound => 127,
            io::ErrorKind::PermissionDenied => 126,
            _ => 1,
        };
        StepFailure::new(code, format!("{cmd:?}: {e}"))
    })?;
    if !status.success() {
        return Err(StepFailure::new(
            i64::from(status.code().unwrap_or(1)),
            format!("{cmd:?} exited with {status}"),
        ));
    }
    Ok(())
}

fn first_line(cmd: &mut Command, tool: &str) -> Result<String, String> {
    let text = capture_stdout(cmd).map_err(|e| format!("missing or failing {tool}: {}", e.message))?;
    let line = text.lines().next().map(str::trim).unwrap_or_default();
    if line.is_empty() {
        return Err(format!("empty version output from {tool}"));
    }
    Ok(line.to_owned())
}

fn git_clean_head() -> Result<String, String> {
    let head = capture_stdout(Command::new("git").args(["rev-parse", "--verify", "HEAD"]))
        .map_err(|e| format!("git rev-parse HEAD failed: {}", e.message))?;
    let head = head.trim();
    if !is_sha1(head) {
        return Err(format!("expected 40-character HEAD commit SHA, got {head:?}"));
    }
    let status = capture_stdout(
        Command::new("git").args(["status", "--porcelain", "--untracked-files=normal"]),
    )
    .map_err(|e| format!("git status failed: {}", e.message))?;
    if !status.is_empty() {
        return Err("working tree is dirty; commit or clean changes before release verification".into());
    }
    Ok(head.to_owned())
}

fn is_executable(path: &Path) -> bool {
    fs::metadata(path)
        .is_ok_and(|m| m.is_file() && (m.permissions().mode() & 0o111) != 0)
}

fn detect_bwrap() -> Option<PathBuf> {
    if let Some(configured) = env::var_os("COMPARATOR_BWRAP").filter(|s| !s.is_empty()) {
        return Some(PathBuf::from(configured));
    }
    let staged = Path::new("/opt/lean-check/bin/bwrap");
    if is_executable(staged) {
        return Some(staged.to_path_buf());
    }
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let candidate = dir.join("bwrap");
        if is_executable(&candidate) {
            return Some(candidate);
        }
    }
    None
}

fn offline_already_requested() -> bool {
    env::var("CARGO_NET_OFFLINE")
        .ok()
        .is_some_and(|v| matches!(v.as_str(), "true" | "1"))
}

fn run_rust_tests(scratch: &Path) -> Result<(), StepFailure> {
    if !offline_already_requested() {
        run_status(Command::new("cargo").args(["fetch", "--locked"]))?;
    }
    run_status(
        Command::new("cargo")
            .env("CARGO_NET_OFFLINE", "true")
            .args(["build", "--locked", "--offline", "--bins"]),
    )?;
    run_status(
        Command::new("make")
            .env("CARGO_NET_OFFLINE", "true")
            .arg("help"),
    )?;
    let context_test = scratch.join("context-test");
    run_status(
        Command::new("rustc")
            .args(["--edition=2024", "--test", "scripts/context.rs", "-o"])
            .arg(&context_test),
    )?;
    run_status(&mut Command::new(&context_test))?;
    let _ = capture_stdout(Command::new("./context").arg("--repo"))?;
    run_status(
        Command::new("cargo")
            .env("CARGO_NET_OFFLINE", "true")
            .args(["test", "--workspace", "--locked", "--offline"]),
    )?;
    let fixtures = scratch.join("fixtures");
    run_status(
        Command::new("cargo")
            .env("CARGO_NET_OFFLINE", "true")
            .args([
                "install",
                "--locked",
                "--offline",
                "--debug",
                "--path",
                ".",
                "--bin",
                "synthetic",
                "--root",
            ])
            .arg(&fixtures),
    )?;
    run_status(
        Command::new(fixtures.join("bin/synthetic"))
            .current_dir(&fixtures)
            .arg("check"),
    )?;
    run_status(Command::new("git").args([
        "diff",
        "--exit-code",
        "--",
        "Cargo.lock",
        "lake-manifest.json",
    ]))
}

fn run_lean_build(scratch: &Path) -> Result<(), StepFailure> {
    run_status(Command::new("lean").arg("--version"))?;
    run_status(Command::new("lake").arg("build"))?;
    run_status(Command::new("lake").args(["build", "Stress"]))?;
    let walks = capture_stdout(
        Command::new("cargo")
            .env("CARGO_NET_OFFLINE", "true")
            .args(["run", "--locked", "--offline", "--bin", "walk_bridge"]),
    )?;
    let walks_path = scratch.join("walks.txt");
    fs::write(&walks_path, walks.as_bytes())
        .map_err(|e| StepFailure::new(1, format!("write {}: {e}", walks_path.display())))?;
    run_status(
        Command::new("lake")
            .args([
                "env",
                "lean",
                "-DautoImplicit=false",
                "-DrelaxedAutoImplicit=false",
                "--run",
                "scripts/WalkBridge.lean",
            ])
            .arg(&walks_path),
    )?;
    run_status(Command::new("git").args([
        "diff",
        "--exit-code",
        "--",
        "Cargo.lock",
        "lake-manifest.json",
    ]))
}

fn run_lean_checks() -> Result<(), StepFailure> {
    let bwrap = detect_bwrap();
    run_status(&mut Command::new("target/debug/check_axioms"))?;

    let mut check_lake = Command::new("target/debug/check_lake");
    check_lake.env("CARGO_NET_OFFLINE", "true");
    if let Some(path) = &bwrap {
        check_lake.env("COMPARATOR_BWRAP", path);
    }
    run_status(&mut check_lake)?;

    let mut check_statement = Command::new("target/debug/check_statement");
    if let Some(path) = &bwrap {
        check_statement.env("COMPARATOR_BWRAP", path);
    }
    run_status(&mut check_statement)
}

fn run_extraction() -> Result<(), StepFailure> {
    run_status(
        Command::new("target/debug/check_extraction").env("CARGO_NET_OFFLINE", "true"),
    )
}

fn run_native_smoke(scratch: &Path, head: &str) -> Result<(), StepFailure> {
    let mut citation = Command::new("target/debug/citation");
    citation.arg("--check");
    if let Ok(schema) = env::var("CFF_SCHEMA")
        && !schema.trim().is_empty()
    {
        citation.arg("--schema").arg(schema);
    }
    run_status(&mut citation)?;

    let bibtex = capture_stdout(
        Command::new("make")
            .env("CARGO_NET_OFFLINE", "true")
            .env("UV_OFFLINE", "1")
            .arg("cite"),
    )?;
    let expected_tree = format!("/tree/{head}");
    if !bibtex.contains(&expected_tree) {
        return Err(StepFailure::new(
            1,
            format!("make cite output did not contain {expected_tree}"),
        ));
    }

    run_status(
        Command::new("make")
            .env("CARGO_NET_OFFLINE", "true")
            .env("UV_OFFLINE", "1")
            .arg("check-deps"),
    )?;
    run_status(Command::new("python3").args(["-I", "-B", "adapters/odaq/test_stage.py"]))?;

    let zimt = scratch.join("zimt");
    run_status(
        Command::new("python3")
            .args(["-I", "adapters/reference/stage.py"])
            .arg(&zimt),
    )?;
    run_status(
        Command::new("cargo")
            .env("CARGO_NET_OFFLINE", "true")
            .env("RUNNER_TEMP", scratch)
            .args([
                "test",
                "--locked",
                "--offline",
                "--test",
                "triangle",
                "--",
                "--ignored",
                "--nocapture",
            ]),
    )?;

    let cpu_out = Command::new("target/debug/profile_cpu")
        .args(["--", "/usr/bin/true"])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| StepFailure::new(1, format!("profile_cpu: {e}")))?;
    if !cpu_out.status.success() {
        return Err(StepFailure::new(
            i64::from(cpu_out.status.code().unwrap_or(1)),
            format!("profile_cpu exited with {}", cpu_out.status),
        ));
    }
    let cpu_json: Value = serde_json::from_slice(&cpu_out.stderr)
        .map_err(|e| StepFailure::new(1, format!("invalid profile_cpu JSON: {e}")))?;
    if cpu_json["schema"] != "CPU_PROFILE" || cpu_json["returncode"] != 0 {
        return Err(StepFailure::new(
            1,
            format!("unexpected profile_cpu receipt: {cpu_json}"),
        ));
    }

    let header = zimt.join("source/cpp/zimt/zimtohrli.h");
    run_status(
        Command::new("python3")
            .args(["-I", "-B", "fixtures/filter/trace.py", "--taps"])
            .arg(&header),
    )?;
    run_status(Command::new("target/debug/profile_reference").arg(&zimt))?;

    let resonator_output = capture_stdout(&mut Command::new("target/debug/resonator"))?;
    let mut checker = Command::new("python3")
        .args(["-I", "-B", "scripts/resonator.py"])
        .arg(&header)
        .args(["--check", "--stage"])
        .arg(&zimt)
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|e| StepFailure::new(1, format!("scripts/resonator.py: {e}")))?;
    let write_res = checker
        .stdin
        .take()
        .expect("piped stdin")
        .write_all(resonator_output.as_bytes());
    let status = checker
        .wait()
        .map_err(|e| StepFailure::new(1, format!("wait scripts/resonator.py: {e}")))?;
    write_res.map_err(|e| StepFailure::new(1, format!("write resonator pipe: {e}")))?;
    if !status.success() {
        return Err(StepFailure::new(
            i64::from(status.code().unwrap_or(1)),
            format!("scripts/resonator.py exited with {status}"),
        ));
    }

    let inputs = scratch.join("inputs");
    run_status(
        Command::new("target/debug/synthetic")
            .arg("export")
            .arg(&inputs),
    )?;
    run_status(
        Command::new("python3")
            .args(["-I", "adapters/reference/stage.py"])
            .arg(&zimt)
            .args(["--replay", "--fixtures"])
            .arg(&inputs),
    )?;
    run_status(
        Command::new("cargo")
            .env("CARGO_NET_OFFLINE", "true")
            .args(["test", "--locked", "--offline", "--bin", "native_repeat"]),
    )?;
    fs::rename(zimt.join("fixtures.json"), zimt.join("first.json"))
        .map_err(|e| StepFailure::new(1, format!("rename fixtures.json: {e}")))?;
    run_status(
        Command::new("python3")
            .args(["-I", "adapters/reference/stage.py"])
            .arg(&zimt)
            .args(["--replay", "--fixtures"])
            .arg(&inputs),
    )?;
    run_status(
        Command::new("target/debug/native_repeat")
            .arg(&zimt)
            .arg(&inputs),
    )
}

fn parse_cli<'a>(argv: &[&'a str]) -> Result<Option<Option<&'a str>>, &'static str> {
    let mut out_dir = None;
    let mut iter = argv.iter().copied();
    while let Some(arg) = iter.next() {
        if arg == "-h" || arg == "--help" {
            return Ok(None);
        }
        if let Some(value) = arg.strip_prefix("--out-dir=") {
            if value.is_empty() || out_dir.replace(value).is_some() {
                return Err("duplicate or empty --out-dir");
            }
            continue;
        }
        if arg == "--out-dir" {
            let value = iter
                .next()
                .filter(|s| !s.is_empty() && !s.starts_with('-'))
                .ok_or("expected directory after --out-dir")?;
            if out_dir.replace(value).is_some() {
                return Err("duplicate --out-dir");
            }
            continue;
        }
        return Err("unrecognized argument");
    }
    Ok(Some(out_dir))
}

fn run(cli_out_dir: Option<&str>) -> ExitCode {
    if let Err(msg) = check_platform(env::consts::OS) {
        eprintln!("{msg}");
        return ExitCode::from(2);
    }

    let head = match git_clean_head() {
        Ok(head) => head,
        Err(err) => {
            eprintln!("BLOCKED {err}");
            return ExitCode::from(2);
        }
    };

    let toolchains = match (|| -> Result<Toolchains, String> {
        Ok(Toolchains {
            rustc: first_line(Command::new("rustc").arg("--version"), "rustc")?,
            cargo: first_line(Command::new("cargo").arg("--version"), "cargo")?,
            lean: first_line(Command::new("lean").arg("--version"), "lean")?,
            lake: first_line(Command::new("lake").arg("--version"), "lake")?,
        })
    })() {
        Ok(tc) => tc,
        Err(err) => {
            eprintln!("BLOCKED {err}");
            return ExitCode::from(2);
        }
    };

    let scratch = match ScratchDir::new("verifyzimtohrli-release-verify") {
        Ok(dir) => dir,
        Err(err) => {
            eprintln!("BLOCKED {err}");
            return ExitCode::from(2);
        }
    };

    let out_dir_env = env::var("OUT_DIR").ok();
    let devbox_out_env = env::var("DEVBOX_OUT_DIR").ok();
    let devbox_data_out_env = env::var("DEVBOX_DATA_OUT").ok();
    let out_dir = resolve_out_dir(
        cli_out_dir,
        out_dir_env.as_deref(),
        devbox_out_env.as_deref(),
        devbox_data_out_env.as_deref(),
    );

    let started_utc = match now_utc() {
        Ok(ts) => ts,
        Err(err) => {
            eprintln!("BLOCKED {err}");
            return ExitCode::from(2);
        }
    };
    let total_start = Instant::now();
    let mut steps = Vec::with_capacity(REQUIRED_STEPS.len());
    let mut failed = false;

    for name in REQUIRED_STEPS {
        if failed {
            steps.push(StepRecord {
                name,
                status: "skipped",
                duration_s: 0.0,
                exit_code: None,
            });
            continue;
        }
        eprintln!("release-verify: starting phase {name}");
        let phase_start = Instant::now();
        let outcome = match name {
            "rust_tests" => run_rust_tests(scratch.path()),
            "lean_build" => run_lean_build(scratch.path()),
            "lean_checks" => run_lean_checks(),
            "extraction" => run_extraction(),
            "native_smoke" => run_native_smoke(scratch.path(), &head),
            _ => unreachable!("all required phases are handled"),
        };
        let elapsed_s = duration_seconds(phase_start.elapsed());
        match outcome {
            Ok(()) => {
                eprintln!("release-verify: phase {name} PASSED ({elapsed_s:.3}s)");
                steps.push(StepRecord {
                    name,
                    status: "passed",
                    duration_s: elapsed_s,
                    exit_code: Some(0),
                });
            }
            Err(err) => {
                eprintln!(
                    "release-verify: phase {name} FAILED ({elapsed_s:.3}s, exit {}): {}",
                    err.exit_code, err.message
                );
                failed = true;
                steps.push(StepRecord {
                    name,
                    status: "failed",
                    duration_s: elapsed_s,
                    exit_code: Some(err.exit_code),
                });
            }
        }
    }

    let (verdict, code) = if failed {
        ("FAIL", 1u8)
    } else {
        match git_clean_head() {
            Ok(after) if after == head => ("PASS", 0u8),
            Ok(after) => {
                eprintln!("BLOCKED HEAD moved during verification ({head} -> {after})");
                ("BLOCKED", 2u8)
            }
            Err(err) => {
                eprintln!("BLOCKED checkout became dirty during verification: {err}");
                ("BLOCKED", 2u8)
            }
        }
    };

    let finished_utc = match now_utc() {
        Ok(ts) => ts,
        Err(err) => {
            eprintln!("BLOCKED {err}");
            return ExitCode::from(2);
        }
    };
    let total_duration_s = duration_seconds(total_start.elapsed());

    let receipt = ReceiptInput {
        commit: head.clone(),
        os: env::consts::OS.to_owned(),
        arch: env::consts::ARCH.to_owned(),
        toolchains,
        started_utc,
        finished_utc,
        total_duration_s,
        verdict,
        steps,
    };

    match write_receipt(&out_dir, &receipt) {
        Ok((json_path, sha_path, digest)) => {
            println!(
                "release-verify: {verdict} {code} ref={head} sha256={digest} receipt={} sidecar={} total_s={total_duration_s:.3}",
                json_path.display(),
                sha_path.display()
            );
            ExitCode::from(code)
        }
        Err(err) => {
            eprintln!("BLOCKED failed to write receipt: {err}");
            ExitCode::from(2)
        }
    }
}

fn main() -> ExitCode {
    let raw: Vec<String> = env::args().skip(1).collect();
    let argv: Vec<&str> = raw.iter().map(String::as_str).collect();
    match parse_cli(&argv) {
        Ok(None) => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        Ok(Some(out_dir)) => run(out_dir),
        Err(err) => {
            eprintln!("{USAGE}\nrelease_verify: error: {err}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
#[path = "../tests/support/mod.rs"]
mod support;

#[cfg(test)]
mod tests {
    use super::*;
    use devbox_receipt::{Verdict, verify_receipt};

    const REF: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    #[test]
    fn platform_guard_blocks_macos_and_allows_linux() {
        assert!(check_platform("linux").is_ok());
        for os in ["macos", "windows", "freebsd"] {
            let err = check_platform(os).unwrap_err();
            assert!(err.starts_with("BLOCKED "), "{err}");
            assert!(err.contains(os), "{err}");
        }
    }

    #[test]
    fn out_dir_resolution_precedence() {
        assert_eq!(
            resolve_out_dir(Some("/cli"), Some("/out"), Some("/devbox"), Some("/data")),
            PathBuf::from("/cli")
        );
        assert_eq!(
            resolve_out_dir(None, Some("/out"), Some("/devbox"), Some("/data")),
            PathBuf::from("/out")
        );
        assert_eq!(
            resolve_out_dir(None, Some("  "), Some("/devbox"), Some("/data")),
            PathBuf::from("/devbox")
        );
        assert_eq!(
            resolve_out_dir(None, None, Some(""), Some("/data")),
            PathBuf::from("/data")
        );
        assert_eq!(
            resolve_out_dir(None, None, None, None),
            PathBuf::from(DEFAULT_OUT_DIR)
        );
    }

    #[test]
    fn utc_formatting_and_receipt_round_trip() {
        assert_eq!(format_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_utc(1_709_164_800), "2024-02-29T00:00:00Z");
        assert_eq!(format_utc(1_797_489_274), "2026-12-17T06:34:34Z");

        let tmp = support::Scratch::new();
        let input = ReceiptInput {
            commit: REF.into(),
            os: "linux".into(),
            arch: "x86_64".into(),
            toolchains: Toolchains {
                rustc: "rustc 1.100.1".into(),
                cargo: "cargo 1.100.1".into(),
                lean: "Lean (version 4.36.0)".into(),
                lake: "Lake version 5.0.0 (Lean version 4.36.0)".into(),
            },
            started_utc: "2026-12-17T06:00:00Z".into(),
            finished_utc: "2026-12-17T06:05:00Z".into(),
            total_duration_s: 300.0,
            verdict: "PASS",
            steps: REQUIRED_STEPS
                .iter()
                .map(|&name| StepRecord {
                    name,
                    status: "passed",
                    duration_s: 60.0,
                    exit_code: Some(0),
                })
                .collect(),
        };
        let (json_path, sha_path, digest) = write_receipt(&tmp.0, &input).unwrap();
        assert!(json_path.is_file());
        assert!(sha_path.is_file());
        let verified = verify_receipt(&tmp.0, REF, Some(&digest));
        assert_eq!(verified.verdict, Verdict::Pass);
        assert_eq!(verified.sha256.as_deref(), Some(digest.as_str()));
        let verified_file = verify_receipt(&json_path, REF, Some(&digest));
        assert_eq!(verified_file.verdict, Verdict::Pass);
    }

    #[test]
    fn cli_parsing() {
        assert_eq!(parse_cli(&[]).unwrap(), Some(None));
        assert_eq!(parse_cli(&["--help"]).unwrap(), None);
        assert_eq!(parse_cli(&["--out-dir", "/tmp/out"]).unwrap(), Some(Some("/tmp/out")));
        assert_eq!(parse_cli(&["--out-dir=/tmp/out"]).unwrap(), Some(Some("/tmp/out")));
        assert!(parse_cli(&["--out-dir"]).is_err());
        assert!(parse_cli(&["--out-dir="]).is_err());
        assert!(parse_cli(&["--unknown"]).is_err());
        assert!(parse_cli(&["--out-dir", "/a", "--out-dir", "/b"]).is_err());
    }
}
