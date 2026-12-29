//! Run release verification on a Linux devbox or worker and emit a SHA-256-pinned receipt.
#[allow(dead_code)]
mod devbox_receipt;
mod native_devbox;
mod output;
#[cfg(test)]
#[allow(dead_code, clippy::duplicate_mod)]
mod release_bootstrap;
mod scratch_dir;
mod staged_archives;

use devbox_receipt::receipt_dir::{non_empty, out_dir_from_env, remove_old_receipt};
use devbox_receipt::{
    CFF_SCHEMA_SHA256, CFF_SCHEMA_URL, JSONSCHEMA_CLI_SHA256, JSONSCHEMA_CLI_URL, REQUIRED_STEPS,
    ReceiptInput, RepoPins, SANDBOX_MODE, SandboxInfo, StepRecord, Toolchains, format_sidecar,
    format_utc, is_sha1, matches_cargo_version, matches_lake_version, matches_lean_version,
    matches_rustc_version, parse_sidecar, valid_run_id, write_receipt,
};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::env;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{self, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{self, Command, ExitCode, ExitStatus, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use scratch_dir::ScratchDir;
use verifyzimtohrli::hex::to_hex;
use verifyzimtohrli::json::parse_unique_value;

const USAGE: &str = "usage: release_verify [--out-dir DIR] [--run-id ID]";
const BACKEND_MANIFEST_FILE: &str = "lake-manifest.json";
const BACKEND_SHA256_FILE: &str = "backend.sha256";

#[derive(Debug)]
struct StepFailure {
    exit_code: Option<i64>,
    signal: Option<i64>,
    message: String,
}

impl StepFailure {
    fn from_exit(exit_code: i64, message: impl Into<String>) -> Self {
        let code = if exit_code == 0 { 1 } else { exit_code };
        Self {
            exit_code: Some(code),
            signal: None,
            message: message.into(),
        }
    }

    fn from_signal(signal: i64, message: impl Into<String>) -> Self {
        let sig = if signal > 0 { signal } else { 9 };
        Self {
            exit_code: None,
            signal: Some(sig),
            message: message.into(),
        }
    }

    fn from_status(status: ExitStatus, desc: &str) -> Self {
        if let Some(sig) = status.signal() {
            Self::from_signal(i64::from(sig), format!("{desc} terminated by signal {sig}"))
        } else {
            Self::from_exit(
                i64::from(status.code().unwrap_or(1)),
                format!("{desc} exited with {status}"),
            )
        }
    }

    fn summary(&self) -> String {
        match (self.exit_code, self.signal) {
            (_, Some(sig)) => format!("signal {sig}"),
            (Some(code), None) => format!("exit {code}"),
            (None, None) => "failed".into(),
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

fn resolve_run_id(
    cli: Option<&str>,
    devbox_run_id: Option<&str>,
    devbox_trace_id: Option<&str>,
    started_utc: &str,
) -> Result<String, String> {
    for candidate in [cli, devbox_run_id, devbox_trace_id] {
        if let Some(id) = non_empty(candidate) {
            if !valid_run_id(id) {
                return Err(format!("invalid run_id {id:?}"));
            }
            return Ok(id.to_owned());
        }
    }
    let host = fs::read_to_string("/etc/hostname")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "linux".to_owned());
    let sanitized_host: String = host
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '-'
            }
        })
        .collect();
    let derived = format!("box:{sanitized_host}:{started_utc}:{}", process::id());
    if !valid_run_id(&derived) {
        return Err(format!("derived run_id is invalid: {derived:?}"));
    }
    Ok(derived)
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

fn file_sha256(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    Ok(to_hex(Sha256::digest(&bytes)))
}

fn check_cpu_profile(receipt: &[u8]) -> Result<(), StepFailure> {
    let receipt = parse_unique_value(receipt)
        .map_err(|e| StepFailure::from_exit(1, format!("invalid profile_cpu JSON: {e}")))?;
    if receipt["schema"] != "CPU_PROFILE" || receipt["returncode"] != 0 {
        return Err(StepFailure::from_exit(
            1,
            format!("unexpected profile_cpu receipt: {receipt}"),
        ));
    }
    Ok(())
}

fn capture_stdout(cmd: &mut Command) -> Result<String, StepFailure> {
    let output = cmd.stderr(Stdio::inherit()).output().map_err(|e| {
        let code = match e.kind() {
            io::ErrorKind::NotFound => 127,
            io::ErrorKind::PermissionDenied => 126,
            _ => 1,
        };
        StepFailure::from_exit(code, format!("{cmd:?}: {e}"))
    })?;
    if !output.status.success() {
        return Err(StepFailure::from_status(output.status, &format!("{cmd:?}")));
    }
    String::from_utf8(output.stdout)
        .map_err(|e| StepFailure::from_exit(1, format!("{cmd:?} produced non-UTF-8 stdout: {e}")))
}

fn run_status(cmd: &mut Command) -> Result<(), StepFailure> {
    let status = cmd.status().map_err(|e| {
        let code = match e.kind() {
            io::ErrorKind::NotFound => 127,
            io::ErrorKind::PermissionDenied => 126,
            _ => 1,
        };
        StepFailure::from_exit(code, format!("{cmd:?}: {e}"))
    })?;
    if !status.success() {
        return Err(StepFailure::from_status(status, &format!("{cmd:?}")));
    }
    Ok(())
}

fn first_line(cmd: &mut Command, tool: &str) -> Result<String, String> {
    let text =
        capture_stdout(cmd).map_err(|e| format!("missing or failing {tool}: {}", e.message))?;
    let line = text.lines().next().map(str::trim).unwrap_or_default();
    if line.is_empty() {
        return Err(format!("empty version output from {tool}"));
    }
    Ok(line.to_owned())
}

fn git_clean_head(repo_dir: &Path) -> Result<String, String> {
    let head = capture_stdout(
        Command::new("git")
            .current_dir(repo_dir)
            .args(["rev-parse", "--verify", "HEAD"]),
    )
    .map_err(|e| format!("git rev-parse HEAD failed: {}", e.message))?;
    let head = head.trim();
    if !is_sha1(head) {
        return Err(format!("expected 40-character HEAD commit SHA, got {head:?}"));
    }
    let status = capture_stdout(Command::new("git").current_dir(repo_dir).args([
        "status",
        "--porcelain",
        "--untracked-files=normal",
    ]))
    .map_err(|e| format!("git status failed: {}", e.message))?;
    if !status.is_empty() {
        return Err(
            "working tree is dirty; commit or clean changes before release verification".into(),
        );
    }
    Ok(head.to_owned())
}

fn is_executable(path: &Path) -> bool {
    fs::metadata(path).is_ok_and(|m| m.is_file() && (m.permissions().mode() & 0o111) != 0)
}

const BWRAP_PROBE: &str = "--unshare-user --unshare-net --die-with-parent --new-session \
    --cap-drop ALL --ro-bind / / -- /usr/bin/true";

fn probe_command(bwrap: &Path) -> Command {
    let mut probe = Command::new(bwrap);
    probe.args(BWRAP_PROBE.split_whitespace());
    probe
}

fn probe_bwrap(bwrap: &Path) -> Result<(), String> {
    let output = probe_command(bwrap)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("execute {}: {e}", bwrap.display()))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "bubblewrap probe failed for {} ({}): {}",
            bwrap.display(),
            output.status,
            stderr.trim()
        ));
    }
    Ok(())
}

fn sandbox_info_for(path: &Path) -> Result<SandboxInfo, String> {
    let canonical = fs::canonicalize(path)
        .map_err(|e| format!("canonicalize {}: {e}", path.display()))?;
    let binary = canonical
        .to_str()
        .ok_or_else(|| "bwrap path is not valid UTF-8".to_owned())?
        .to_owned();
    let sha256 = file_sha256(&canonical)?;
    Ok(SandboxInfo {
        binary,
        mode: SANDBOX_MODE.to_owned(),
        sha256,
    })
}

fn detect_and_probe_bwrap_with(
    configured: Option<PathBuf>,
    fallbacks: &[PathBuf],
) -> Result<SandboxInfo, String> {
    // When COMPARATOR_BWRAP is explicitly set, refuse outright if it is unusable instead of falling through.
    if let Some(path) = configured {
        if !is_executable(&path) {
            return Err(format!(
                "configured COMPARATOR_BWRAP {} is missing or not executable",
                path.display()
            ));
        }
        probe_bwrap(&path).map_err(|err| format!("configured COMPARATOR_BWRAP failed: {err}"))?;
        return sandbox_info_for(&path);
    }

    let mut last_err =
        String::from("no executable bwrap found in /opt/lean-check/bin or PATH");
    for candidate in fallbacks {
        if !is_executable(candidate) {
            continue;
        }
        match probe_bwrap(candidate) {
            Ok(()) => return sandbox_info_for(candidate),
            Err(err) => last_err = err,
        }
    }
    Err(format!(
        "working bubblewrap sandbox required before Lean checks: {last_err}"
    ))
}

fn detect_and_probe_bwrap() -> Result<SandboxInfo, String> {
    let configured = env::var_os("COMPARATOR_BWRAP")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let mut fallbacks = vec![PathBuf::from("/opt/lean-check/bin/bwrap")];
    if let Some(path_var) = env::var_os("PATH") {
        for dir in env::split_paths(&path_var) {
            fallbacks.push(dir.join("bwrap"));
        }
    }
    detect_and_probe_bwrap_with(configured, &fallbacks)
}

fn charon_pin_matches(content: &str, expected: &str) -> bool {
    // Upstream charon-pin includes a leading comment line; match a whole line like extraction.yml (`grep -Fx`).
    content.lines().any(|line| line == expected)
}

fn verify_rust_toolchain(rustc: &str, cargo: &str, pins: &RepoPins) -> Result<(), String> {
    if !matches_rustc_version(rustc, &pins.rust_channel)
        || !matches_cargo_version(cargo, &pins.rust_channel)
    {
        return Err(format!(
            "active Rust toolchain ({rustc} / {cargo}) does not match rust-toolchain.toml ({})",
            pins.rust_channel
        ));
    }
    Ok(())
}

fn verify_lean_toolchain(lean: &str, lake: &str, pins: &RepoPins) -> Result<(), String> {
    if !matches_lean_version(lean, &pins.lean_version)
        || !matches_lake_version(lake, &pins.lean_version)
    {
        return Err(format!(
            "staged Lean/Lake ({lean} / {lake}) does not match pinned {}",
            pins.lean_version
        ));
    }
    Ok(())
}

fn verify_file_digest(path: &Path, expected: &str, label: &str) -> Result<String, String> {
    let actual = file_sha256(path)?;
    if actual != expected {
        return Err(format!(
            "{label} SHA-256 mismatch: expected {expected}, got {actual}"
        ));
    }
    Ok(actual)
}

fn prepend_path(dirs: &[&Path]) -> Result<OsString, String> {
    let mut all: Vec<PathBuf> = dirs.iter().map(|d| d.to_path_buf()).collect();
    if let Some(existing) = env::var_os("PATH") {
        all.extend(env::split_paths(&existing));
    }
    env::join_paths(all).map_err(|e| format!("join PATH: {e}"))
}

fn offline_already_requested() -> bool {
    env::var("CARGO_NET_OFFLINE")
        .ok()
        .is_some_and(|v| matches!(v.as_str(), "true" | "1"))
}

fn stage_file(archives: Option<&Path>, url: &str, dest: &Path) -> Result<(), String> {
    if let Some(root) = archives {
        let name = staged_archives::file_name(url)?;
        fs::copy(root.join(&name), dest).map_err(|e| format!("stage {name}: {e}"))?;
        return Ok(());
    }
    run_status(
        Command::new("curl")
            .args([
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "-fsSL",
                "--retry",
                "7",
                "--retry-max-time",
                "180",
                "-o",
            ])
            .arg(dest)
            .arg(url),
    )
    .map_err(|e| format!("download {url}: {}", e.message))
}

struct StagedEnv {
    archives: Option<PathBuf>,
    archive_receipt: Option<String>,
    sandbox: SandboxInfo,
    toolchains: Toolchains,
    lean_bin: PathBuf,
    cff_schema: PathBuf,
    validator_dir: Option<PathBuf>,
    extraction_temp: PathBuf,
    aeneas_release: PathBuf,
    aeneas_backend: PathBuf,
}

fn stage_pinned_lean(scratch: &Path, pins: &RepoPins, archives: Option<&Path>) -> Result<(PathBuf, String, String), String> {
    // The receipt states the pinned archive digest, so we only run Lean that we
    // unpacked from an archive with that digest, never a preinstalled tree.
    let lean_bin = if let Some(root) = archives {
        let name = format!("lean-{}-linux", pins.lean_version);
        let archive = root.join(format!("{name}.tar.zst"));
        verify_file_digest(&archive, &pins.lean_archive_sha256, "Lean archive")?;
        run_status(Command::new("tar").args(["--zstd", "-xf"]).arg(archive).arg("-C").arg(scratch))
            .map_err(|e| format!("unpack Lean: {}", e.message))?;
        scratch.join(name).join("bin")
    } else {
        let stage_dir = scratch.join("lean-stage");
        fs::create_dir_all(&stage_dir)
            .map_err(|e| format!("create {}: {e}", stage_dir.display()))?;
        let github_path = stage_dir.join("github_path");
        run_status(
            Command::new("target/debug/toolchains")
                .arg("lean")
                .env("RUNNER_TEMP", &stage_dir)
                .env("GITHUB_PATH", &github_path),
        )
        .map_err(|e| format!("stage pinned Lean via toolchains lean: {}", e.message))?;
        let bin = stage_dir
            .join(format!("lean-{}-linux", pins.lean_version))
            .join("bin");
        if !is_executable(&bin.join("lean")) || !is_executable(&bin.join("lake")) {
            return Err(format!("staged Lean binaries missing in {}", bin.display()));
        }
        bin
    };

    let lean_ver = first_line(Command::new(lean_bin.join("lean")).arg("--version"), "lean")?;
    let lake_ver = first_line(Command::new(lean_bin.join("lake")).arg("--version"), "lake")?;
    verify_lean_toolchain(&lean_ver, &lake_ver, pins)?;
    Ok((lean_bin, lean_ver, lake_ver))
}

fn stage_cff_validator(scratch: &Path, archives: Option<&Path>) -> Result<(PathBuf, Option<PathBuf>), String> {
    let validator_dir = scratch.join("validator");
    fs::create_dir_all(&validator_dir)
        .map_err(|e| format!("create {}: {e}", validator_dir.display()))?;
    let archive = scratch.join("validator.tar.gz");
    stage_file(archives, JSONSCHEMA_CLI_URL, &archive)?;
    verify_file_digest(&archive, JSONSCHEMA_CLI_SHA256, "jsonschema-cli archive")?;
    run_status(
        Command::new("tar")
            .args(["-xzf"])
            .arg(&archive)
            .arg("-C")
            .arg(&validator_dir)
            .arg("jsonschema-cli"),
    )
    .map_err(|e| format!("extract jsonschema-cli: {}", e.message))?;
    let _ = fs::remove_file(&archive);

    let cff_schema = scratch.join("cff.json");
    stage_file(archives, CFF_SCHEMA_URL, &cff_schema)?;
    verify_file_digest(&cff_schema, CFF_SCHEMA_SHA256, "CFF schema")?;
    Ok((cff_schema, Some(validator_dir)))
}

fn write_backend_manifest_sha256(
    extraction_temp: &Path,
    backend_dir: &Path,
) -> Result<(PathBuf, String), String> {
    let manifest_path = backend_dir.join(BACKEND_MANIFEST_FILE);
    let digest = file_sha256(&manifest_path)?;
    let sha_path = extraction_temp.join(BACKEND_SHA256_FILE);
    let content = format_sidecar(&digest, BACKEND_MANIFEST_FILE);
    fs::write(&sha_path, content.as_bytes())
        .map_err(|e| format!("write {}: {e}", sha_path.display()))?;
    Ok((sha_path, digest))
}

fn check_backend_manifest_sha256(
    extraction_temp: &Path,
    backend_dir: &Path,
) -> Result<String, String> {
    let sha_path = extraction_temp.join(BACKEND_SHA256_FILE);
    let raw = fs::read_to_string(&sha_path)
        .map_err(|e| format!("read {}: {e}", sha_path.display()))?;
    let expected = parse_sidecar(&raw, BACKEND_MANIFEST_FILE)
        .ok_or_else(|| format!("malformed {}", sha_path.display()))?
        .to_owned();
    let actual = file_sha256(&backend_dir.join(BACKEND_MANIFEST_FILE))?;
    if actual != expected {
        return Err(format!(
            "Aeneas backend {BACKEND_MANIFEST_FILE} SHA-256 mismatch: expected {expected}, got {actual}"
        ));
    }
    run_status(
        Command::new("sha256sum")
            .current_dir(backend_dir)
            .arg("--check")
            .arg(&sha_path),
    )
    .map_err(|e| format!("sha256sum --check {}: {}", sha_path.display(), e.message))?;
    Ok(actual)
}

fn stage_extraction(
    scratch: &Path,
    pins: &RepoPins,
    lean_bin: &Path,
    archives: Option<&Path>,
    mathlib_cache: Option<&Path>,
) -> Result<(PathBuf, PathBuf, PathBuf), String> {
    run_status(Command::new("target/debug/toolchains").arg("pins"))
        .map_err(|e| format!("toolchains pins: {}", e.message))?;

    let extraction_temp = fs::canonicalize(scratch)
        .map_err(|e| format!("canonicalize scratch: {e}"))?
        .join("extraction");
    let release_dir = extraction_temp.join("aeneas-release");
    fs::create_dir_all(&release_dir)
        .map_err(|e| format!("create {}: {e}", release_dir.display()))?;

    let charon_pin_path = release_dir.join("charon-pin");
    let charon_pin_url = format!(
        "https://raw.githubusercontent.com/AeneasVerif/aeneas/{}/charon-pin",
        pins.aeneas_revision
    );
    stage_file(archives, &charon_pin_url, &charon_pin_path)?;
    let charon_pin = fs::read_to_string(&charon_pin_path)
        .map_err(|e| format!("read charon-pin: {e}"))?;
    if !charon_pin_matches(&charon_pin, &pins.charon_revision) {
        return Err(format!(
            "charon-pin mismatch: expected line {}, got {:?}",
            pins.charon_revision,
            charon_pin.trim()
        ));
    }

    let archive = release_dir.join("aeneas.tar.gz");
    let aeneas_url = format!(
        "https://github.com/AeneasVerif/aeneas/releases/download/{}/aeneas-linux-x86_64.tar.gz",
        pins.aeneas_release
    );
    stage_file(archives, &aeneas_url, &archive)?;
    verify_file_digest(&archive, &pins.aeneas_sha256, "aeneas archive")?;
    run_status(
        Command::new("tar")
            .current_dir(&release_dir)
            .args(["-xzf", "aeneas.tar.gz"]),
    )
    .map_err(|e| format!("extract aeneas.tar.gz: {}", e.message))?;
    let _ = fs::remove_file(&archive);
    for bin in ["aeneas", "charon", "charon-driver"] {
        if !is_executable(&release_dir.join(bin)) {
            return Err(format!("missing executable {bin} in {}", release_dir.display()));
        }
    }

    let ext_path = prepend_path(&[release_dir.as_path(), lean_bin])?;
    // Offline, the preflight has checked that the toolchain is already installed.
    if mathlib_cache.is_none() {
        run_status(
            Command::new("rustup")
                .args([
                    "toolchain",
                    "install",
                    &pins.charon_rust,
                    "--no-self-update",
                    "--profile",
                    "minimal",
                    "--component",
                    "rustc-dev,rust-src,llvm-tools-preview",
                ])
                .env("PATH", &ext_path),
        )
        .map_err(|e| format!("install Charon nightly {}: {}", pins.charon_rust, e.message))?;
    }
    run_status(
        Command::new("charon")
            .arg("version")
            .env("PATH", &ext_path)
            .env("RUSTUP_TOOLCHAIN", &pins.charon_rust),
    )
    .map_err(|e| format!("charon version: {}", e.message))?;
    run_status(
        Command::new("target/debug/toolchains")
            .arg("versions")
            .env("PATH", &ext_path)
            .env("RUSTUP_TOOLCHAIN", &pins.charon_rust),
    )
    .map_err(|e| format!("toolchains versions: {}", e.message))?;

    let backend_dir = release_dir.join("backends/lean");
    run_status(
        Command::new("target/debug/toolchains")
            .arg("backend")
            .env("PATH", &ext_path)
            .env("AENEAS_BACKEND", &backend_dir),
    )
    .map_err(|e| format!("toolchains backend: {}", e.message))?;

    if let Some(root) = archives {
        staged_archives::install_packages(root, &backend_dir)?;
    }
    let (_, before_manifest) = write_backend_manifest_sha256(&extraction_temp, &backend_dir)?;
    // `get` downloads; `unpack` only reads MATHLIB_CACHE_DIR.
    let fetch = if mathlib_cache.is_some() { "unpack" } else { "get" };
    run_status(
        Command::new("lake")
            .current_dir(&backend_dir)
            .env("PATH", &ext_path)
            .args(["exe", "cache", fetch]),
    )
    .map_err(|e| format!("lake exe cache {fetch} in Aeneas backend: {}", e.message))?;
    if mathlib_cache.is_some() {
        // Otherwise an incomplete cache would rebuild Mathlib from source for hours.
        let modules = mathlib_imports(&backend_dir)?;
        run_status(
            Command::new("lake")
                .current_dir(&backend_dir)
                .env("PATH", &ext_path)
                .args(["build", "--no-build"])
                .args(modules.iter().map(|module| format!("+{module}"))),
        )
        .map_err(|e| format!("MATHLIB_CACHE_DIR does not cover the backend: {}", e.message))?;
    }
    run_status(
        Command::new("lake")
            .current_dir(&backend_dir)
            .env("PATH", &ext_path)
            .args(["build", "Aeneas"]),
    )
    .map_err(|e| format!("lake build Aeneas: {}", e.message))?;
    let after_manifest = check_backend_manifest_sha256(&extraction_temp, &backend_dir)?;
    if before_manifest != after_manifest {
        return Err("Aeneas backend lake-manifest.json changed during setup".into());
    }

    Ok((extraction_temp, release_dir, backend_dir))
}

/// Mathlib modules that the Aeneas backend's own sources import.
fn mathlib_imports(backend: &Path) -> Result<BTreeSet<String>, String> {
    fn visit(dir: &Path, found: &mut BTreeSet<String>) -> io::Result<()> {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if entry.file_type()?.is_dir() {
                if entry.file_name() != ".lake" {
                    visit(&path, found)?;
                }
            } else if path.extension().is_some_and(|ext| ext == "lean") {
                for line in fs::read_to_string(&path)?.lines() {
                    let mut words = line.split_whitespace();
                    let import = words.find(|word| !matches!(*word, "public" | "meta"));
                    if import == Some("import")
                        && let Some(module) = words.find(|word| *word != "all")
                        && module.starts_with("Mathlib.")
                    {
                        found.insert(module.to_owned());
                    }
                }
            }
        }
        Ok(())
    }
    let mut found = BTreeSet::new();
    visit(backend, &mut found).map_err(|e| format!("read backend imports: {e}"))?;
    if found.is_empty() {
        return Err("no Mathlib import in the Aeneas backend".into());
    }
    Ok(found)
}

/// Stage from the pinned export alone, then run the hosted extraction check.
/// Staging failures block (exit 2). A failed check of our code exits 1.
fn extraction_only(scratch: &Path) -> ExitCode {
    let setup = || -> Result<(StagedEnv, RepoPins), String> {
        check_platform(env::consts::OS)?;
        let pins = RepoPins::load_from_dir(Path::new("."))?;
        let head = git_clean_head(Path::new("."))?;
        let input = env::var_os("DEVBOX_DATA_DIR").ok_or("missing input DEVBOX_DATA_DIR")?;
        let cache = env::var_os("MATHLIB_CACHE_DIR").ok_or("missing input MATHLIB_CACHE_DIR")?;
        let sandbox = detect_and_probe_bwrap()?;
        let archives = scratch.join("verified-archives");
        let receipt = staged_archives::prepare(Path::new(&input), &archives, &head)?;
        let (lean_bin, lean, lake) = stage_pinned_lean(scratch, &pins, Some(&archives))?;
        let (extraction_temp, aeneas_release, aeneas_backend) = stage_extraction(
            scratch,
            &pins,
            &lean_bin,
            Some(&archives),
            Some(Path::new(&cache)),
        )?;
        let staged = StagedEnv {
            archives: Some(archives),
            archive_receipt: Some(receipt),
            sandbox,
            // Only a receipt records these, and this mode writes none.
            toolchains: Toolchains {
                rustc: String::new(),
                cargo: String::new(),
                lean,
                lake,
            },
            lean_bin,
            cff_schema: PathBuf::new(),
            validator_dir: None,
            extraction_temp,
            aeneas_release,
            aeneas_backend,
        };
        Ok((staged, pins))
    };
    let (staged, pins) = match setup() {
        Ok(ready) => ready,
        Err(reason) => {
            let reason = reason.strip_prefix("BLOCKED ").unwrap_or(&reason);
            output::note(format_args!("BLOCKED make extraction: {}", reason.replace('\n', " ")));
            return ExitCode::from(2);
        }
    };
    match run_extraction(&staged, &pins) {
        Ok(()) => {
            output::say(format_args!("make extraction passed"));
            ExitCode::from(output::exit_code(0))
        }
        Err(err) => {
            output::note(format_args!("make extraction FAILED ({}): {}", err.summary(), err.message));
            ExitCode::FAILURE
        }
    }
}

/// Name a missing tool before the phases, where it would count as a failure. `./context` reads its
/// pins with jq, and the ODAQ importer calls `hashlib.file_digest`, which Python 3.11 added. Only a
/// run without staged archives starts containers.
fn check_host_tools(path: &OsStr, containers: bool) -> Result<(), String> {
    let mut tools: Vec<(&str, &[&str], &str)> = vec![
        ("jq", &["--version"], "jq"),
        (
            "python3",
            &["-I", "-c", "import sys; sys.exit(sys.version_info < (3, 11))"],
            "Python 3.11 or newer as python3",
        ),
    ];
    if containers {
        tools.push(("docker", &["version"], "a running Docker, needed without DEVBOX_DATA_DIR"));
    }
    for (tool, args, need) in tools {
        let mut probe = Command::new(tool);
        probe.env("PATH", path).args(args).stdout(Stdio::null()).stderr(Stdio::null());
        if !probe.status().is_ok_and(|status| status.success()) {
            return Err(format!("missing {need}"));
        }
    }
    Ok(())
}

fn run_setup(scratch: &Path, pins: &RepoPins) -> Result<StagedEnv, String> {
    let path = env::var_os("PATH").unwrap_or_default();
    check_host_tools(&path, env::var_os("DEVBOX_DATA_DIR").is_none())?;
    let rustc = first_line(Command::new("rustc").arg("--version"), "rustc")?;
    let cargo = first_line(Command::new("cargo").arg("--version"), "cargo")?;
    verify_rust_toolchain(&rustc, &cargo, pins)?;

    if !offline_already_requested() {
        run_status(Command::new("cargo").args(["fetch", "--locked"]))
            .map_err(|e| format!("cargo fetch --locked: {}", e.message))?;
    }
    run_status(
        Command::new("cargo")
            .env("CARGO_NET_OFFLINE", "true")
            .args(["build", "--locked", "--offline", "--bins"]),
    )
    .map_err(|e| format!("cargo build --locked --offline --bins: {}", e.message))?;

    let sandbox = detect_and_probe_bwrap()?;
    let archive_root = scratch.join("verified-archives");
    let archive_receipt = env::var_os("DEVBOX_DATA_DIR").map(|input| {
        let head = git_clean_head(Path::new("."))?;
        staged_archives::prepare(Path::new(&input), &archive_root, &head)
    }).transpose()?;
    let archives = archive_receipt.as_ref().map(|_| archive_root.as_path());
    let (lean_bin, lean, lake) = stage_pinned_lean(scratch, pins, archives)?;
    let (cff_schema, validator_dir) = stage_cff_validator(scratch, archives)?;
    let (extraction_temp, aeneas_release, aeneas_backend) =
        stage_extraction(scratch, pins, &lean_bin, archives, None)?;

    Ok(StagedEnv {
        archives: archives.map(Path::to_owned),
        archive_receipt,
        sandbox,
        toolchains: Toolchains {
            rustc,
            cargo,
            lean,
            lake,
        },
        lean_bin,
        cff_schema,
        validator_dir,
        extraction_temp,
        aeneas_release,
        aeneas_backend,
    })
}

fn run_rust_tests(scratch: &Path) -> Result<(), StepFailure> {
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
    run_status(Command::new("target/debug/wav-guard").arg("--controls"))?;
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

fn run_lean_build(scratch: &Path, staged: &StagedEnv) -> Result<(), StepFailure> {
    let lean_path = prepend_path(&[staged.lean_bin.as_path()])
        .map_err(|e| StepFailure::from_exit(1, e))?;
    run_status(
        Command::new("lean")
            .env("PATH", &lean_path)
            .arg("--version"),
    )?;
    run_status(
        Command::new("lake")
            .env("PATH", &lean_path)
            .args(["--wfail", "build"]),
    )?;
    run_status(
        Command::new("lake")
            .env("PATH", &lean_path)
            .args(["--wfail", "build", "Stress"]),
    )?;
    let walks = capture_stdout(
        Command::new("cargo")
            .env("CARGO_NET_OFFLINE", "true")
            .args(["run", "--locked", "--offline", "--bin", "walk_bridge"]),
    )?;
    let walks_path = scratch.join("walks.txt");
    fs::write(&walks_path, walks.as_bytes())
        .map_err(|e| StepFailure::from_exit(1, format!("write {}: {e}", walks_path.display())))?;
    run_status(
        Command::new("lake")
            .env("PATH", &lean_path)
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

fn run_lean_checks(staged: &StagedEnv) -> Result<(), StepFailure> {
    let lean_path = prepend_path(&[staged.lean_bin.as_path()])
        .map_err(|e| StepFailure::from_exit(1, e))?;
    run_status(Command::new("target/debug/check_axioms").env("PATH", &lean_path))?;
    run_status(
        Command::new("target/debug/check_lake")
            .env("PATH", &lean_path)
            .env("COMPARATOR_BWRAP", &staged.sandbox.binary),
    )?;
    run_status(
        Command::new("target/debug/check_statement")
            .env("PATH", &lean_path)
            .env("COMPARATOR_BWRAP", &staged.sandbox.binary),
    )
}

fn run_extraction(staged: &StagedEnv, pins: &RepoPins) -> Result<(), StepFailure> {
    let ext_path = prepend_path(&[staged.aeneas_release.as_path(), staged.lean_bin.as_path()])
        .map_err(|e| StepFailure::from_exit(1, e))?;
    run_status(
        Command::new("target/debug/check_extraction")
            .env("PATH", &ext_path)
            .env("CARGO_NET_OFFLINE", "true")
            .env("RUNNER_TEMP", &staged.extraction_temp)
            .env("AENEAS_BACKEND", &staged.aeneas_backend)
            .env("COMPARATOR_BWRAP", &staged.sandbox.binary)
            .env("RUSTUP_TOOLCHAIN", &pins.charon_rust),
    )
}

fn run_native_smoke(scratch: &Path, head: &str, staged: &StagedEnv) -> Result<(), StepFailure> {
    let mut citation = Command::new("target/debug/citation");
    citation.arg("--check").arg("--schema").arg(&staged.cff_schema);
    if let Some(dir) = &staged.validator_dir {
        let validator_path = prepend_path(&[dir.as_path()])
            .map_err(|e| StepFailure::from_exit(1, e))?;
        citation.env("PATH", validator_path);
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
        return Err(StepFailure::from_exit(
            1,
            format!("make cite output did not contain {expected_tree}"),
        ));
    }

    let mut deps = Command::new("make");
    deps.env("CARGO_NET_OFFLINE", "true").env("UV_OFFLINE", "1").arg("check-deps");
    let mut adapters = Command::new("target/debug/check_adapters");
    adapters.env("RUNNER_TEMP", scratch).arg("python");
    let archives = staged.archives.as_deref();
    let bwrap = Path::new(&staged.sandbox.binary);
    if let Some(dir) = archives {
        native_devbox::tools(dir, scratch, &mut deps, &mut adapters)?;
    }
    run_status(&mut deps)?;
    run_status(&mut adapters)?;
    run_status(Command::new("python3").args(["-I", "-B", "adapters/odaq/test_stage.py"]))?;

    let zimt = scratch.join("zimt");
    let mut triangle = Command::new("cargo");
    let mut profile = Command::new("target/debug/profile_reference");
    if let Some(dir) = archives {
        native_devbox::build(dir, bwrap, &zimt)?;
        triangle.env("NATIVE_DEVBOX_BWRAP", bwrap);
        profile.env("NATIVE_DEVBOX_BWRAP", bwrap);
    } else {
        run_status(
            Command::new("python3")
                .args(["-I", "adapters/reference/stage.py"])
                .arg(&zimt),
        )?;
        triangle.env_remove("NATIVE_DEVBOX_BWRAP");
        profile.env_remove("NATIVE_DEVBOX_BWRAP");
    }
    run_status(
        triangle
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
        .map_err(|e| StepFailure::from_exit(1, format!("profile_cpu: {e}")))?;
    if !cpu_out.status.success() {
        return Err(StepFailure::from_status(cpu_out.status, "profile_cpu"));
    }
    check_cpu_profile(&cpu_out.stderr)?;

    let header = zimt.join("source/cpp/zimt/zimtohrli.h");
    run_status(
        Command::new("python3")
            .args(["-I", "-B", "fixtures/filter/trace.py", "--taps"])
            .arg(&header),
    )?;
    run_status(profile.arg(&zimt))?;

    let resonator_output = capture_stdout(&mut Command::new("target/debug/resonator"))?;
    let mut checker = Command::new("python3")
        .args(["-I", "-B", "scripts/resonator.py"])
        .arg(&header)
        .args(["--check", "--stage"])
        .arg(&zimt)
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|e| StepFailure::from_exit(1, format!("scripts/resonator.py: {e}")))?;
    let write_res = checker
        .stdin
        .take()
        .expect("piped stdin")
        .write_all(resonator_output.as_bytes());
    let status = checker
        .wait()
        .map_err(|e| StepFailure::from_exit(1, format!("wait scripts/resonator.py: {e}")))?;
    write_res.map_err(|e| StepFailure::from_exit(1, format!("write resonator pipe: {e}")))?;
    if !status.success() {
        return Err(StepFailure::from_status(status, "scripts/resonator.py"));
    }

    let inputs = scratch.join("inputs");
    run_status(
        Command::new("target/debug/synthetic")
            .arg("export")
            .arg(&inputs),
    )?;
    let replay = || {
        if archives.is_some() {
            native_devbox::observe(bwrap, &zimt, Some(&inputs))
        } else {
            run_status(
                Command::new("python3")
                    .args(["-I", "adapters/reference/stage.py"])
                    .arg(&zimt)
                    .args(["--replay", "--fixtures"])
                    .arg(&inputs),
            )
        }
    };
    replay()?;
    run_status(
        Command::new("cargo")
            .env("CARGO_NET_OFFLINE", "true")
            .args(["test", "--locked", "--offline", "--bin", "native_repeat"]),
    )?;
    fs::rename(zimt.join("fixtures.json"), zimt.join("first.json"))
        .map_err(|e| StepFailure::from_exit(1, format!("rename fixtures.json: {e}")))?;
    replay()?;
    run_status(
        Command::new("target/debug/native_repeat")
            .arg("--allow-non-hosted-baseline")
            .arg(&zimt)
            .arg(&inputs),
    )
}

#[derive(Default, Debug, PartialEq, Eq)]
struct CliArgs<'a> {
    out_dir: Option<&'a str>,
    run_id: Option<&'a str>,
}

fn parse_cli<'a>(argv: &[&'a str]) -> Result<Option<CliArgs<'a>>, &'static str> {
    let mut args = CliArgs::default();
    let mut iter = argv.iter().copied();
    while let Some(arg) = iter.next() {
        if arg == "-h" || arg == "--help" {
            return Ok(None);
        }
        let (flag, inline) = arg
            .split_once('=')
            .map_or((arg, None), |(k, v)| (k, Some(v)));
        let mut next = || {
            iter.next()
                .filter(|s| !s.is_empty() && !s.starts_with('-'))
                .ok_or("expected an argument")
        };
        match flag {
            "--out-dir" => {
                let value = match inline {
                    Some(v) if !v.is_empty() => v,
                    Some(_) => return Err("empty --out-dir"),
                    None => next()?,
                };
                if args.out_dir.replace(value).is_some() {
                    return Err("duplicate --out-dir");
                }
            }
            "--run-id" => {
                let value = match inline {
                    Some(v) if !v.is_empty() => v,
                    Some(_) => return Err("empty --run-id"),
                    None => next()?,
                };
                if !valid_run_id(value) {
                    return Err("invalid --run-id");
                }
                if args.run_id.replace(value).is_some() {
                    return Err("duplicate --run-id");
                }
            }
            _ => return Err("unrecognized argument"),
        }
    }
    Ok(Some(args))
}

struct RunConfig {
    build_commit: String,
    archive_receipt: Option<String>,
    os: String,
    arch: String,
    run_id: String,
    sandbox: SandboxInfo,
    toolchains: Toolchains,
    pins: RepoPins,
    setup_duration_s: f64,
    started_utc: String,
}

fn verify_with_runner<F>(
    repo_dir: &Path,
    out_dir: &Path,
    config: RunConfig,
    mut execute_phase: F,
) -> ExitCode
where
    F: FnMut(&str, &str) -> Result<(), StepFailure>,
{
    let head = match git_clean_head(repo_dir) {
        Ok(head) => head,
        Err(err) => {
            output::note(format_args!("BLOCKED {err}"));
            return ExitCode::from(2);
        }
    };
    if config.build_commit != head {
        output::note(format_args!(
            "BLOCKED binary was built from {}, but the checkout is at {head}; rebuild from a clean checkout",
            config.build_commit
        ));
        return ExitCode::from(2);
    }

    let run_start = Instant::now();
    let mut steps = Vec::with_capacity(REQUIRED_STEPS.len());
    let mut failed = false;

    for name in REQUIRED_STEPS {
        if failed {
            steps.push(StepRecord {
                name,
                status: "skipped",
                duration_s: 0.0,
                exit_code: None,
                signal: None,
            });
            continue;
        }
        output::note(format_args!("release-verify: starting phase {name}"));
        let phase_start = Instant::now();
        let outcome = execute_phase(name, &head);
        let elapsed_s = duration_seconds(phase_start.elapsed());
        match outcome {
            Ok(()) => {
                output::note(format_args!("release-verify: phase {name} PASSED ({elapsed_s:.3}s)"));
                steps.push(StepRecord {
                    name,
                    status: "passed",
                    duration_s: elapsed_s,
                    exit_code: Some(0),
                    signal: None,
                });
            }
            Err(err) => {
                output::note(format_args!(
                    "release-verify: phase {name} FAILED ({elapsed_s:.3}s, {}): {}",
                    err.summary(),
                    err.message
                ));
                failed = true;
                steps.push(StepRecord {
                    name,
                    status: "failed",
                    duration_s: elapsed_s,
                    exit_code: err.exit_code,
                    signal: err.signal,
                });
            }
        }
    }

    let run_duration_s = duration_seconds(run_start.elapsed());

    let (verdict, code) = if failed {
        ("FAIL", 1u8)
    } else {
        match git_clean_head(repo_dir) {
            Ok(after) if after == head => ("PASS", 0u8),
            Ok(after) => {
                output::note(format_args!("BLOCKED HEAD moved during verification ({head} -> {after})"));
                ("BLOCKED", 2u8)
            }
            Err(err) => {
                output::note(format_args!("BLOCKED checkout became dirty during verification: {err}"));
                ("BLOCKED", 2u8)
            }
        }
    };

    let finished_utc = match now_utc() {
        Ok(ts) => ts,
        Err(err) => {
            output::note(format_args!("BLOCKED {err}"));
            return ExitCode::from(2);
        }
    };
    let total_duration_s = config.setup_duration_s + run_duration_s;

    let receipt = ReceiptInput {
        archive_receipt: config.archive_receipt,
        commit: head.clone(),
        os: config.os,
        arch: config.arch,
        run_id: config.run_id.clone(),
        sandbox: config.sandbox,
        toolchains: config.toolchains,
        pins: config.pins,
        started_utc: config.started_utc,
        finished_utc,
        setup_duration_s: config.setup_duration_s,
        run_duration_s,
        total_duration_s,
        verdict,
        steps,
    };

    match write_receipt(out_dir, &receipt) {
        Ok((json_path, sha_path, digest)) => {
            output::say(format_args!(
                "release-verify: {verdict} {code} ref={head} run_id={} sha256={digest} receipt={} sidecar={} setup_s={:.3} run_s={run_duration_s:.3} total_s={total_duration_s:.3}",
                config.run_id,
                json_path.display(),
                sha_path.display(),
                config.setup_duration_s,
            ));
            ExitCode::from(output::exit_code(code))
        }
        Err(err) => {
            output::note(format_args!("BLOCKED failed to write receipt: {err}"));
            ExitCode::from(2)
        }
    }
}

fn run(cli: CliArgs<'_>) -> ExitCode {
    if let Err(msg) = check_platform(env::consts::OS) {
        output::note(format_args!("{msg}"));
        return ExitCode::from(2);
    }

    let out_dir = out_dir_from_env(cli.out_dir);
    if let Err(err) = remove_old_receipt(&out_dir) {
        output::note(format_args!("BLOCKED {err}"));
        return ExitCode::from(2);
    }

    let repo_dir = Path::new(".");
    if let Err(err) = git_clean_head(repo_dir) {
        output::note(format_args!("BLOCKED {err}"));
        return ExitCode::from(2);
    }

    let pins = match RepoPins::load_from_dir(repo_dir) {
        Ok(pins) => pins,
        Err(err) => {
            output::note(format_args!("BLOCKED failed to load repository pins: {err}"));
            return ExitCode::from(2);
        }
    };

    let started_utc = match now_utc() {
        Ok(ts) => ts,
        Err(err) => {
            output::note(format_args!("BLOCKED {err}"));
            return ExitCode::from(2);
        }
    };

    let devbox_run_env = env::var("DEVBOX_RUN_ID").ok();
    let devbox_trace_env = env::var("DEVBOX_TRACE_ID").ok();
    let run_id = match resolve_run_id(
        cli.run_id,
        devbox_run_env.as_deref(),
        devbox_trace_env.as_deref(),
        &started_utc,
    ) {
        Ok(id) => id,
        Err(err) => {
            output::note(format_args!("BLOCKED {err}"));
            return ExitCode::from(2);
        }
    };

    let scratch = match ScratchDir::new("verifyzimtohrli-release-verify") {
        Ok(dir) => dir,
        Err(err) => {
            output::note(format_args!("BLOCKED {err}"));
            return ExitCode::from(2);
        }
    };

    output::note(format_args!("release-verify: starting setup phase"));
    let setup_start = Instant::now();
    let staged = match run_setup(scratch.path(), &pins) {
        Ok(staged) => staged,
        Err(err) => {
            output::note(format_args!("BLOCKED setup failed: {err}"));
            return ExitCode::from(2);
        }
    };
    let setup_duration_s = duration_seconds(setup_start.elapsed());
    output::note(format_args!(
        "release-verify: setup PASSED ({setup_duration_s:.3}s, bwrap={})",
        staged.sandbox.binary
    ));

    let config = RunConfig {
        build_commit: env!("VERIFIER_BUILD_COMMIT").to_owned(),
        archive_receipt: staged.archive_receipt.clone(),
        os: env::consts::OS.to_owned(),
        arch: env::consts::ARCH.to_owned(),
        run_id,
        sandbox: staged.sandbox.clone(),
        toolchains: staged.toolchains.clone(),
        pins: pins.clone(),
        setup_duration_s,
        started_utc,
    };

    verify_with_runner(repo_dir, &out_dir, config, |phase, head| match phase {
        "rust_tests" => run_rust_tests(scratch.path()),
        "lean_build" => run_lean_build(scratch.path(), &staged),
        "lean_checks" => run_lean_checks(&staged),
        "extraction" => run_extraction(&staged, &pins),
        "native_smoke" => run_native_smoke(scratch.path(), head, &staged),
        _ => unreachable!("all required phases are handled"),
    })
}

fn main() -> ExitCode {
    let raw: Vec<String> = env::args().skip(1).collect();
    if raw == ["--extraction"] {
        return match ScratchDir::new("verifyzimtohrli-extraction") {
            Ok(scratch) => extraction_only(scratch.path()),
            Err(err) => {
                output::note(format_args!("BLOCKED make extraction: {err}"));
                ExitCode::from(2)
            }
        };
    }
    let argv: Vec<&str> = raw.iter().map(String::as_str).collect();
    match parse_cli(&argv) {
        Ok(None) => {
            output::say(format_args!("{USAGE}"));
            ExitCode::SUCCESS
        }
        Ok(Some(args)) => run(args),
        Err(err) => {
            output::note(format_args!("{USAGE}\nrelease_verify: error: {err}"));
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
    use devbox_receipt::receipt_dir::{DEFAULT_OUT_DIR, resolve_out_dir};
    use devbox_receipt::{
        RECEIPT_FILE, StructureVerdict, Verdict, check_receipt_structure, parse_utc_timestamp,
        verify_receipt,
    };
    use serde_json::Value;

    const REF: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    fn fixture_pins() -> RepoPins {
        RepoPins::load_from_dir(Path::new(env!("CARGO_MANIFEST_DIR"))).unwrap()
    }

    fn fixture_config(pins: &RepoPins, built: &str) -> RunConfig {
        let now_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();
        RunConfig {
            archive_receipt: None,
            build_commit: built.into(),
            os: "linux".into(),
            arch: "x86_64".into(),
            run_id: "devbox-run-20261217T070000Z-test".into(),
            sandbox: SandboxInfo {
                binary: "/opt/lean-check/bin/bwrap".into(),
                mode: SANDBOX_MODE.into(),
                sha256: "1".repeat(64),
            },
            toolchains: Toolchains {
                rustc: format!("rustc {} (fixture)", pins.rust_channel),
                cargo: format!("cargo {} (fixture)", pins.rust_channel),
                lean: format!("Lean (version {}, x86_64-unknown-linux-gnu)", pins.lean_version),
                lake: format!("Lake version 5.0.0 (Lean version {})", pins.lean_version),
            },
            pins: pins.clone(),
            setup_duration_s: 12.5,
            started_utc: format_utc(now_secs.saturating_sub(13)),
        }
    }

    fn init_temp_git_repo(dir: &Path) -> String {
        let git = |args: &[&str]| {
            let status = Command::new("git")
                .current_dir(dir)
                .args(args)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .unwrap();
            assert!(status.success(), "git {args:?} failed: {status}");
        };
        git(&["init", "-q"]);
        git(&["config", "user.name", "verifyzimtohrli-test"]);
        git(&["config", "user.email", "test@example.invalid"]);
        fs::write(dir.join("tracked.txt"), "v1\n").unwrap();
        git(&["add", "tracked.txt"]);
        git(&["commit", "-q", "-m", "initial"]);
        git_clean_head(dir).unwrap()
    }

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
    fn utc_parsing_follows_the_gregorian_calendar() {
        for (text, secs) in [
            ("2000-02-29T00:00:00Z", Some(951_782_400_u64)),
            ("2100-03-01T00:00:00Z", Some(4_107_542_400)),
            ("2100-02-29T00:00:00Z", None),
            ("1969-12-31T23:59:59Z", None),
            ("2026-12-17T06:34:60Z", None),
        ] {
            assert_eq!(parse_utc_timestamp(text), secs, "{text}");
        }
    }

    #[test]
    fn utc_formatting_and_receipt_round_trip() {
        for (secs, text) in [
            (0_u64, "1970-01-01T00:00:00Z"),
            (1_709_164_800, "2024-02-29T00:00:00Z"),
            (1_797_489_274, "2026-12-17T06:34:34Z"),
        ] {
            assert_eq!(format_utc(secs), text);
            assert_eq!(parse_utc_timestamp(text), Some(secs));
        }

        let pins = fixture_pins();
        let tmp = support::Scratch::new();
        let config = fixture_config(&pins, REF);
        let input = ReceiptInput {
            archive_receipt: Some("a".repeat(64)),
            commit: REF.into(),
            os: config.os,
            arch: config.arch,
            run_id: config.run_id.clone(),
            sandbox: config.sandbox,
            toolchains: config.toolchains,
            pins: pins.clone(),
            started_utc: "2026-12-17T07:00:00Z".into(),
            finished_utc: "2026-12-17T07:05:13Z".into(),
            setup_duration_s: 12.5,
            run_duration_s: 300.0,
            total_duration_s: 312.5,
            verdict: "PASS",
            steps: REQUIRED_STEPS
                .iter()
                .map(|&name| StepRecord {
                    name,
                    status: "passed",
                    duration_s: 60.0,
                    exit_code: Some(0),
                    signal: None,
                })
                .collect(),
        };
        let mut broken = input.clone();
        broken.archive_receipt = Some("invalid".to_owned());
        assert!(write_receipt(&tmp.0, &broken).is_err());
        let (json_path, sha_path, digest) = write_receipt(&tmp.0, &input).unwrap();
        let data: Value = serde_json::from_slice(&fs::read(&json_path).unwrap()).unwrap();
        assert_eq!(data["inputs"]["devbox"]["pinned_archives_receipt_sha256"], "a".repeat(64));
        assert_eq!(data["inputs"]["devbox"]["manifest_sha256"],
            file_sha256(Path::new(".devbox/pinned-archives.json")).unwrap());
        assert!(json_path.is_file());
        assert!(sha_path.is_file());
        let verified = verify_receipt(
            &tmp.0,
            REF,
            &pins,
            &digest,
            Some(&config.run_id),
        );
        assert_eq!(verified.verdict, Verdict::Pass, "{}", verified.detail);
        assert_eq!(verified.sha256.as_deref(), Some(digest.as_str()));
        let verified_file = verify_receipt(
            &json_path,
            REF,
            &pins,
            &digest,
            Some(&config.run_id),
        );
        assert_eq!(verified_file.verdict, Verdict::Pass);
        let mut other = pins.clone();
        other.archive_manifest_sha256 = "0".repeat(64);
        let mismatched = verify_receipt(
            &json_path, REF, &other, &digest, Some(&config.run_id)
        );
        assert_eq!(mismatched.verdict, Verdict::Blocked);
        let structural = check_receipt_structure(&tmp.0, REF, &pins, None, None);
        assert_eq!(structural.verdict, StructureVerdict::Valid, "{}", structural.detail);
    }

    /// The child of `a_finished_run_keeps_its_receipt_when_its_output_is_lost`.
    #[test]
    #[ignore = "the next test starts this in a child process"]
    fn finish_a_run_after_the_reader_left() {
        let Some(dir) = env::var_os(output::TEST_LOST_RUN).map(PathBuf::from) else { return };
        fs::write(dir.join("ready"), "").unwrap();
        while !dir.join("go").exists() {
            std::thread::sleep(Duration::from_millis(5));
        }
        let head = git_clean_head(&dir.join("repo")).unwrap();
        let config = fixture_config(&fixture_pins(), &head);
        let failing = dir.join("fail").exists();
        let code = verify_with_runner(&dir.join("repo"), &dir.join("out"), config, |_, _| {
            if failing { Err(StepFailure::from_exit(1, "planted")) } else { Ok(()) }
        });
        // `ExitCode` hides its number, and the test harness would replace it.
        let codes = [0, 1, output::OUTPUT_LOST];
        let code = codes.into_iter().find(|&n| code == ExitCode::from(n)).unwrap_or(99);
        process::exit(code.into());
    }

    #[test]
    fn a_finished_run_keeps_its_receipt_when_its_output_is_lost() {
        // Which stream closes, whether a phase fails, and the exit code.
        for (closed, failing, expected) in [
            ("neither", false, 0),
            ("stdout", false, output::OUTPUT_LOST),
            ("stderr", false, output::OUTPUT_LOST),
            ("stderr", true, 1),
        ] {
            let work = support::Scratch::new();
            for name in ["repo", "out"] {
                fs::create_dir(work.0.join(name)).unwrap();
            }
            let head = init_temp_git_repo(&work.0.join("repo"));
            if failing {
                fs::write(work.0.join("fail"), "").unwrap();
            }
            let mut child = Command::new(env::current_exe().unwrap())
                .args(["--exact", "tests::finish_a_run_after_the_reader_left"])
                .args(["--ignored", "--nocapture"])
                .env(output::TEST_LOST_RUN, &work.0)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            while !work.0.join("ready").exists() {
                assert!(child.try_wait().unwrap().is_none(), "the child stopped early");
                std::thread::sleep(Duration::from_millis(5));
            }
            match closed {
                "stdout" => drop(child.stdout.take()),
                "stderr" => drop(child.stderr.take()),
                _ => {}
            }
            fs::write(work.0.join("go"), "").unwrap();
            let run = child.wait_with_output().unwrap();
            let case = format!("{closed} closed, failing {failing}: {run:?}");
            assert_eq!(run.status.code(), Some(expected.into()), "{case}");
            let out = work.0.join("out");
            let digest = file_sha256(&out.join(RECEIPT_FILE)).expect(&case);
            let pins = fixture_pins();
            let run_id = fixture_config(&pins, &head).run_id;
            let seen = verify_receipt(&out, &head, &pins, &digest, Some(&run_id));
            let wanted = if failing { Verdict::Fail } else { Verdict::Pass };
            assert_eq!(seen.verdict, wanted, "{case} {}", seen.detail);
        }
    }

    #[test]
    fn runner_rejects_dirty_tree_detects_moved_head_and_records_exact_head_and_signal() {
        let pins = fixture_pins();
        let repo_tmp = support::Scratch::new();
        let head = init_temp_git_repo(&repo_tmp.0);

        // 1. Dirty working tree (untracked file, then tracked modification) blocks before any phase.
        let out_dirty = support::Scratch::new();
        fs::write(repo_tmp.0.join("untracked.txt"), "dirty\n").unwrap();
        let code = verify_with_runner(
            &repo_tmp.0,
            &out_dirty.0,
            fixture_config(&pins, &head),
            |_, _| panic!("phase must not run on dirty tree"),
        );
        assert_eq!(code, ExitCode::from(2));
        assert!(!out_dirty.0.join(RECEIPT_FILE).exists());
        fs::remove_file(repo_tmp.0.join("untracked.txt")).unwrap();

        fs::write(repo_tmp.0.join("tracked.txt"), "modified\n").unwrap();
        let code = verify_with_runner(
            &repo_tmp.0,
            &out_dirty.0,
            fixture_config(&pins, &head),
            |_, _| panic!("phase must not run on modified tracked file"),
        );
        assert_eq!(code, ExitCode::from(2));
        fs::write(repo_tmp.0.join("tracked.txt"), "v1\n").unwrap();

        // A binary built from another commit, or from a modified tree, signs nothing.
        for built in [REF, "unknown"] {
            let code = verify_with_runner(
                &repo_tmp.0,
                &out_dirty.0,
                fixture_config(&pins, built),
                |_, _| panic!("phase must not run in a binary built from {built}"),
            );
            assert_eq!(code, ExitCode::from(2));
            assert!(!out_dirty.0.join(RECEIPT_FILE).exists());
        }

        // 2. Clean repo records exact HEAD commit, separate setup/run timings, and passes verify_receipt.
        let out_pass = support::Scratch::new();
        let mut phases_seen = Vec::new();
        let cfg = fixture_config(&pins, &head);
        let expected_run_id = cfg.run_id.clone();
        let code = verify_with_runner(&repo_tmp.0, &out_pass.0, cfg, |phase, seen_head| {
            assert_eq!(seen_head, head);
            phases_seen.push(phase.to_owned());
            Ok(())
        });
        assert_eq!(code, ExitCode::SUCCESS);
        assert_eq!(phases_seen, REQUIRED_STEPS);
        let pass_digest = file_sha256(&out_pass.0.join(RECEIPT_FILE)).unwrap();
        let verified = verify_receipt(
            &out_pass.0,
            &head,
            &pins,
            &pass_digest,
            Some(&expected_run_id),
        );
        assert_eq!(verified.verdict, Verdict::Pass, "{}", verified.detail);
        let raw_receipt: Value =
            serde_json::from_slice(&fs::read(out_pass.0.join(RECEIPT_FILE)).unwrap()).unwrap();
        assert_eq!(raw_receipt["commit"], head);
        assert_eq!(raw_receipt["setup_duration_s"], 12.5);
        assert!(raw_receipt["run_duration_s"].as_f64().is_some_and(|v| v >= 0.0));

        // 3. Signal-terminated phase records signal distinctly (exit_code null, signal 9, verdict FAIL).
        let out_sig = support::Scratch::new();
        let sig_cfg = fixture_config(&pins, &head);
        let sig_run_id = sig_cfg.run_id.clone();
        let code = verify_with_runner(
            &repo_tmp.0,
            &out_sig.0,
            sig_cfg,
            |phase, _| {
                if phase == "lean_checks" {
                    Err(StepFailure::from_signal(9, "killed by SIGKILL"))
                } else {
                    Ok(())
                }
            },
        );
        assert_eq!(code, ExitCode::from(1));
        let sig_digest = file_sha256(&out_sig.0.join(RECEIPT_FILE)).unwrap();
        let sig_verified = verify_receipt(&out_sig.0, &head, &pins, &sig_digest, Some(&sig_run_id));
        assert_eq!(sig_verified.verdict, Verdict::Fail);
        assert!(
            sig_verified.detail.contains("signal 9"),
            "{}",
            sig_verified.detail
        );
        let sig_json: Value =
            serde_json::from_slice(&fs::read(out_sig.0.join(RECEIPT_FILE)).unwrap()).unwrap();
        assert_eq!(sig_json["steps"][2]["exit_code"], Value::Null);
        assert_eq!(sig_json["steps"][2]["signal"], 9);

        // 4. HEAD moving mid-run blocks the receipt (verdict BLOCKED, exit 2).
        let out_moved = support::Scratch::new();
        let moved_cfg = fixture_config(&pins, &head);
        let moved_run_id = moved_cfg.run_id.clone();
        let code = verify_with_runner(
            &repo_tmp.0,
            &out_moved.0,
            moved_cfg,
            |phase, _| {
                if phase == "lean_build" {
                    fs::write(repo_tmp.0.join("tracked.txt"), "v2\n").unwrap();
                    assert!(
                        Command::new("git")
                            .current_dir(&repo_tmp.0)
                            .args(["add", "tracked.txt"])
                            .status()
                            .unwrap()
                            .success()
                    );
                    assert!(
                        Command::new("git")
                            .current_dir(&repo_tmp.0)
                            .args(["commit", "-q", "-m", "moved-head"])
                            .status()
                            .unwrap()
                            .success()
                    );
                }
                Ok(())
            },
        );
        assert_eq!(code, ExitCode::from(2));
        let moved_digest = file_sha256(&out_moved.0.join(RECEIPT_FILE)).unwrap();
        let moved_verified =
            verify_receipt(&out_moved.0, &head, &pins, &moved_digest, Some(&moved_run_id));
        assert_eq!(moved_verified.verdict, Verdict::Blocked);
    }

    #[test]
    fn cli_parsing() {
        assert_eq!(parse_cli(&[]).unwrap(), Some(CliArgs::default()));
        assert_eq!(parse_cli(&["--help"]).unwrap(), None);
        assert_eq!(
            parse_cli(&["--out-dir", "/tmp/out", "--run-id", "run-123"]).unwrap(),
            Some(CliArgs {
                out_dir: Some("/tmp/out"),
                run_id: Some("run-123"),
            })
        );
        assert_eq!(
            parse_cli(&["--out-dir=/tmp/out", "--run-id=run-123"]).unwrap(),
            Some(CliArgs {
                out_dir: Some("/tmp/out"),
                run_id: Some("run-123"),
            })
        );
        assert!(parse_cli(&["--out-dir"]).is_err());
        assert!(parse_cli(&["--out-dir="]).is_err());
        assert!(parse_cli(&["--run-id", "bad id"]).is_err());
        assert!(parse_cli(&["--unknown"]).is_err());
        assert!(parse_cli(&["--out-dir", "/a", "--out-dir", "/b"]).is_err());
    }

    #[test]
    fn cpu_profile_names_one_successful_return_code() {
        let receipt = |code: &str| format!(r#"{{"schema":"CPU_PROFILE",{code}}}"#);
        check_cpu_profile(receipt(r#""returncode":0"#).as_bytes()).unwrap();
        for bad in [r#""returncode":1"#, r#""returncode":1,"returncode":0"#] {
            assert!(check_cpu_profile(receipt(bad).as_bytes()).is_err(), "{bad}");
        }
    }

    #[test]
    fn staged_sources_require_exact_filenames_and_never_fall_back() {
        let root = support::Scratch::new();
        let dest = root.0.join("output");
        let staged = Some(root.0.as_path());
        fs::write(root.0.join("schema.json"), b"wrong URL basename").unwrap();
        let err = stage_file(staged, CFF_SCHEMA_URL, &dest).unwrap_err();
        assert!(err.contains("stage citation-file-format-schema.json"), "{err}");
        assert!(!dest.exists());
        fs::write(root.0.join("citation-file-format-schema.json"), b"verified bytes").unwrap();
        assert!(stage_file(staged, "https://invalid.example/schema.json", &dest).is_err());
        stage_file(staged, CFF_SCHEMA_URL, &dest).unwrap();
        assert_eq!(fs::read(&dest).unwrap(), b"verified bytes");
    }

    #[test]
    fn mathlib_imports_skip_built_packages_and_other_libraries() {
        let backend = ScratchDir::new("mathlib-imports").unwrap();
        let dir = backend.path();
        assert!(mathlib_imports(dir).is_err());
        fs::create_dir_all(dir.join("Aeneas")).unwrap();
        fs::create_dir_all(dir.join(".lake")).unwrap();
        fs::write(
            dir.join("Aeneas/A.lean"),
            "module\nimport Mathlib.Data.List\npublic meta import Mathlib.Tactic\n\
             public import all Mathlib.Order\nimport Aeneas.Std\n-- import Mathlib.No\n",
        )
        .unwrap();
        fs::write(dir.join(".lake/B.lean"), "import Mathlib.Hidden\n").unwrap();
        let found: Vec<_> = mathlib_imports(dir).unwrap().into_iter().collect();
        assert_eq!(found, ["Mathlib.Data.List", "Mathlib.Order", "Mathlib.Tactic"]);
    }

    #[test]
    fn setup_names_a_host_tool_that_is_missing_or_too_old() {
        let dir = support::Scratch::new();
        let link = |tool: &str, to: &str| std::os::unix::fs::symlink(to, dir.0.join(tool)).unwrap();
        for tool in ["jq", "python3", "docker"] {
            link(tool, "/usr/bin/true");
        }
        let check = |containers| check_host_tools(dir.0.as_os_str(), containers);
        assert_eq!(check(true), Ok(()));
        for (tool, need) in [("jq", "missing jq"), ("python3", "3.11"), ("docker", "Docker")] {
            fs::remove_file(dir.0.join(tool)).unwrap();
            let error = check(true).unwrap_err();
            assert!(error.contains(need), "{error}");
            assert_eq!(check(false).is_ok(), tool == "docker", "{tool}");
            // An older Python, or a Docker client without its server, exits with an error.
            link(tool, "/usr/bin/false");
            assert_eq!(check(true), Err(error));
            fs::remove_file(dir.0.join(tool)).unwrap();
            link(tool, "/usr/bin/true");
        }
    }

    #[test]
    fn setup_checks_charon_pin_toolchains_digests_and_bwrap_refusal() {
        let pins = fixture_pins();

        // Real two-line upstream charon-pin format (comment line + 40-hex revision line).
        let upstream_pin = format!(
            "# This is the commit from https://github.com/AeneasVerif/charon that should be used with this version of aeneas.\n{}\n",
            pins.charon_revision
        );
        assert!(charon_pin_matches(&upstream_pin, &pins.charon_revision));
        assert!(charon_pin_matches(
            &format!("{}\n", pins.charon_revision),
            &pins.charon_revision
        ));
        assert!(!charon_pin_matches(
            &upstream_pin,
            "0000000000000000000000000000000000000000"
        ));
        assert!(!charon_pin_matches(
            &format!("# comment\n {} \n", pins.charon_revision),
            &pins.charon_revision
        ));
        assert!(!charon_pin_matches(
            &upstream_pin,
            &pins.charon_revision[..12]
        ));
        assert!(!charon_pin_matches(
            "# comment only\n",
            &pins.charon_revision
        ));

        // Rust and Lean toolchain pin verification.
        assert!(
            verify_rust_toolchain(
                &format!("rustc {} (abc 2026-12-01)", pins.rust_channel),
                &format!("cargo {} (abc 2026-12-01)", pins.rust_channel),
                &pins
            )
            .is_ok()
        );
        assert!(
            verify_rust_toolchain(
                "rustc 0.0.0",
                &format!("cargo {} (abc 2026-12-01)", pins.rust_channel),
                &pins
            )
            .is_err()
        );
        assert!(
            verify_rust_toolchain(
                &format!("rustc {} (abc 2026-12-01)", pins.rust_channel),
                "cargo 0.0.0",
                &pins
            )
            .is_err()
        );
        assert!(
            verify_lean_toolchain(
                &format!("Lean (version {}, x86_64-unknown-linux-gnu)", pins.lean_version),
                &format!("Lake version 5.0.0 (Lean version {})", pins.lean_version),
                &pins
            )
            .is_ok()
        );
        assert!(
            verify_lean_toolchain(
                "Lean (version 3.0.0, x86_64-unknown-linux-gnu)",
                &format!("Lake version 5.0.0 (Lean version {})", pins.lean_version),
                &pins
            )
            .is_err()
        );
        assert!(
            verify_lean_toolchain(
                &format!("Lean (version {}, x86_64-unknown-linux-gnu)", pins.lean_version),
                "Lake version 5.0.0 (Lean version 3.0.0)",
                &pins
            )
            .is_err()
        );

        // Staged file SHA-256 verification (Aeneas archive / CFF schema / validator).
        let tmp = support::Scratch::new();
        let artifact = tmp.0.join("aeneas.tar.gz");
        fs::write(&artifact, b"pinned-archive-bytes").unwrap();
        let expected_digest = to_hex(Sha256::digest(b"pinned-archive-bytes"));
        assert_eq!(
            verify_file_digest(&artifact, &expected_digest, "aeneas archive").unwrap(),
            expected_digest
        );
        let err = verify_file_digest(&artifact, &pins.aeneas_sha256, "aeneas archive").unwrap_err();
        assert!(err.contains("aeneas archive SHA-256 mismatch"), "{err}");

        // Bubblewrap probe refusal and non-fallthrough when COMPARATOR_BWRAP is explicitly set.
        // Avoid racing another test's fork while writing a new executable.
        for option in ["--unshare-net ", "--new-session ", "--cap-drop ALL "] {
            assert!(BWRAP_PROBE.contains(option), "{option}");
        }
        let probe = probe_command(Path::new("bwrap"));
        assert!(probe.get_args().eq(BWRAP_PROBE.split_whitespace()));
        let fake_fail = PathBuf::from("/usr/bin/false");
        let fake_pass = PathBuf::from("/usr/bin/true");

        // Explicit failing COMPARATOR_BWRAP refuses outright and must NOT fall through to fake_pass.
        let configured_err =
            detect_and_probe_bwrap_with(Some(fake_fail.clone()), std::slice::from_ref(&fake_pass))
                .unwrap_err();
        assert!(
            configured_err.contains("configured COMPARATOR_BWRAP failed"),
            "{configured_err}"
        );

        // Explicit missing COMPARATOR_BWRAP refuses outright without fallthrough.
        let missing_err = detect_and_probe_bwrap_with(
            Some(tmp.0.join("missing-bwrap")),
            std::slice::from_ref(&fake_pass),
        )
        .unwrap_err();
        assert!(
            missing_err.contains("missing or not executable"),
            "{missing_err}"
        );

        // No working fallback refuses with working bubblewrap error.
        let no_bwrap_err = detect_and_probe_bwrap_with(None, &[fake_fail]).unwrap_err();
        assert!(
            no_bwrap_err.contains("working bubblewrap sandbox required"),
            "{no_bwrap_err}"
        );

        // Working candidate records canonical path, mode and exact SHA-256.
        let info = detect_and_probe_bwrap_with(Some(fake_pass.clone()), &[]).unwrap();
        assert_eq!(info.mode, SANDBOX_MODE);
        assert_eq!(info.binary, fs::canonicalize(&fake_pass).unwrap().to_str().unwrap());
        assert_eq!(info.sha256, file_sha256(&fake_pass).unwrap());
    }

    /// The receipt states the pinned archive digests, so preset tools must not
    /// stand in for the archives. The child process gets fake presets that would
    /// satisfy a reuse path, and a `curl` that always fails.
    #[test]
    fn preset_tools_do_not_replace_the_digest_checked_archives() {
        const CHILD: &str = "PRESET_TOOLS_CHILD";
        const NAME: &str = "tests::preset_tools_do_not_replace_the_digest_checked_archives";
        let pins = fixture_pins();
        if let Some(root) = env::var_os(CHILD) {
            let root = PathBuf::from(root);
            let scratch = root.join("scratch");
            let err = stage_extraction(&scratch, &pins, &root.join("lean"), None, None).unwrap_err();
            assert!(err.starts_with("download ") && err.contains("/charon-pin: "), "{err}");
            // Call the charon-pin check where setup calls it. Upstream's file has a comment
            // line before the revision, so comparing the whole file would refuse it.
            let url = format!(
                "https://raw.githubusercontent.com/AeneasVerif/aeneas/{}/charon-pin",
                pins.aeneas_revision
            );
            let staged_pin = root.join(staged_archives::file_name(&url).unwrap());
            let other = "0".repeat(40);
            for (revision, refusal) in [
                // The right pin gets as far as the Aeneas archive, which is not staged.
                (&pins.charon_revision, "stage aeneas-linux-x86_64.tar.gz: "),
                (&other, "charon-pin mismatch: "),
            ] {
                fs::write(&staged_pin, format!("# comment\n{revision}\n")).unwrap();
                let err = stage_extraction(&scratch, &pins, &root.join("lean"), Some(&root), None)
                    .unwrap_err();
                assert!(err.starts_with(refusal), "{err}");
            }
            let err = stage_cff_validator(&scratch, None).unwrap_err();
            assert!(err.starts_with(&format!("download {JSONSCHEMA_CLI_URL}: ")), "{err}");
            // This one can only fail on a box that has a preinstalled Lean tree.
            let name = format!("lean-{}-linux.tar.zst", pins.lean_version);
            fs::write(root.join(name), b"not the pinned archive").unwrap();
            let err = stage_pinned_lean(&scratch, &pins, Some(&root)).unwrap_err();
            assert!(err.contains("Lean archive SHA-256 mismatch"), "{err}");
            return;
        }

        let tmp = support::Scratch::new();
        let root = fs::canonicalize(&tmp.0).unwrap();
        let release_dir = root.join("aeneas-release");
        let backend = release_dir.join("backends/lean");
        for dir in [&backend, &root.join("scratch"), &root.join("bin"), &root.join("target/debug")] {
            fs::create_dir_all(dir).unwrap();
        }
        fs::write(backend.join(BACKEND_MANIFEST_FILE), b"{}").unwrap();
        fs::write(root.join("cff.json"), b"{}").unwrap();
        // Links, not new scripts: executing a just-written file can race another test's fork.
        let link = |target: &str, path: PathBuf| std::os::unix::fs::symlink(target, path).unwrap();
        for bin in ["aeneas", "charon", "charon-driver"] {
            link("/usr/bin/true", release_dir.join(bin));
        }
        link("/usr/bin/true", root.join("target/debug/toolchains"));
        link("/usr/bin/false", root.join("bin/curl"));

        let out = Command::new(env::current_exe().unwrap())
            .args(["--exact", NAME, "--nocapture"])
            .current_dir(&root)
            .env(CHILD, &root)
            .env("RUNNER_TEMP", &root)
            .env("AENEAS_BACKEND", &backend)
            .env("CFF_SCHEMA", root.join("cff.json"))
            .env("PATH", env::join_paths([root.join("bin"), "/usr/bin".into(), "/bin".into()]).unwrap())
            .output()
            .unwrap();
        let log = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(out.status.success() && log.contains("1 passed"), "{log}");
    }

    #[test]
    fn extraction_backend_sha256_staging_to_receipt_verification_and_controls() {
        let pins = fixture_pins();
        let repo_tmp = support::Scratch::new();
        let head = init_temp_git_repo(&repo_tmp.0);

        // Stage a synthetic Aeneas backend layout matching extraction/check.rs and extraction/compare_step.rs.
        let stage_tmp = support::Scratch::new();
        let extraction_temp = stage_tmp.0.join("extraction");
        let backend_dir = extraction_temp.join("aeneas-release/backends/lean");
        fs::create_dir_all(&backend_dir).unwrap();
        let manifest_path = backend_dir.join(BACKEND_MANIFEST_FILE);
        let original_manifest = br#"{"version":"1.1.0","packages":[{"name":"mathlib"}]}"#;
        fs::write(&manifest_path, original_manifest).unwrap();

        // 1. Fresh staging writes backend.sha256 in GNU sha256sum format and passes sha256sum --check.
        let (sha_path, manifest_digest) =
            write_backend_manifest_sha256(&extraction_temp, &backend_dir).unwrap();
        assert_eq!(sha_path, extraction_temp.join(BACKEND_SHA256_FILE));
        assert_eq!(
            fs::read_to_string(&sha_path).unwrap(),
            format!("{manifest_digest}  {BACKEND_MANIFEST_FILE}\n")
        );
        assert_eq!(
            check_backend_manifest_sha256(&extraction_temp, &backend_dir).unwrap(),
            manifest_digest
        );

        // 2. Planted negative control: missing backend.sha256 fails closed.
        fs::remove_file(&sha_path).unwrap();
        let missing_err =
            check_backend_manifest_sha256(&extraction_temp, &backend_dir).unwrap_err();
        assert!(missing_err.contains("backend.sha256"), "{missing_err}");

        // 3. Planted negative control: tampered backend.sha256 fails closed.
        fs::write(
            &sha_path,
            format!("{}  {BACKEND_MANIFEST_FILE}\n", "0".repeat(64)),
        )
        .unwrap();
        let tampered_err =
            check_backend_manifest_sha256(&extraction_temp, &backend_dir).unwrap_err();
        assert!(tampered_err.contains("SHA-256 mismatch"), "{tampered_err}");

        // Malformed filename in backend.sha256 also fails closed.
        fs::write(&sha_path, format!("{manifest_digest}  other.json\n")).unwrap();
        let malformed_err =
            check_backend_manifest_sha256(&extraction_temp, &backend_dir).unwrap_err();
        assert!(malformed_err.contains("malformed"), "{malformed_err}");

        // 4. Planted negative control: mutated lake-manifest.json after writing backend.sha256 fails closed.
        write_backend_manifest_sha256(&extraction_temp, &backend_dir).unwrap();
        fs::write(&manifest_path, b"{\"mutated\":true}\n").unwrap();
        let mutated_err =
            check_backend_manifest_sha256(&extraction_temp, &backend_dir).unwrap_err();
        assert!(mutated_err.contains("SHA-256 mismatch"), "{mutated_err}");

        // Restore manifest and re-verify before end-to-end receipt run.
        fs::write(&manifest_path, original_manifest).unwrap();
        assert_eq!(
            check_backend_manifest_sha256(&extraction_temp, &backend_dir).unwrap(),
            manifest_digest
        );

        // 5. End-to-end devbox verification flow: extraction phase runs sha256sum --check backend.sha256,
        // writes canonical receipt + sidecar, and passes external SHA-256-pinned verification.
        let out_dir = support::Scratch::new();
        let mut cfg = fixture_config(&pins, &head);
        cfg.run_id = format!("box:devbox-test:{}:42", cfg.started_utc);
        let run_id = cfg.run_id.clone();
        let exit = verify_with_runner(&repo_tmp.0, &out_dir.0, cfg, |phase, _| {
            if phase == "extraction" {
                check_backend_manifest_sha256(&extraction_temp, &backend_dir)
                    .map(|_| ())
                    .map_err(|msg| StepFailure::from_exit(1, msg))
            } else {
                Ok(())
            }
        });
        assert_eq!(exit, ExitCode::SUCCESS);

        let receipt_digest = file_sha256(&out_dir.0.join(RECEIPT_FILE)).unwrap();
        let verified = verify_receipt(&out_dir.0, &head, &pins, &receipt_digest, Some(&run_id));
        assert_eq!(verified.verdict, Verdict::Pass, "{}", verified.detail);
        // Derived box: run_id also succeeds with externally supplied SHA-256 alone.
        let verified_box = verify_receipt(&out_dir.0, &head, &pins, &receipt_digest, None);
        assert_eq!(verified_box.verdict, Verdict::Pass, "{}", verified_box.detail);
        assert!(verified_box.detail.contains("run_id_auth=derived-box"));

        // Planted negative control: wrong external SHA-256 fails closed even with valid sidecar.
        let wrong_sha = "f".repeat(64);
        assert_ne!(wrong_sha, receipt_digest);
        let bad_pin = verify_receipt(&out_dir.0, &head, &pins, &wrong_sha, Some(&run_id));
        assert_eq!(bad_pin.verdict, Verdict::Blocked);

        // 6. Planted negative control: host mismatch fails platform guard and fails receipt verification.
        assert!(check_platform("macos").is_err());
        let mut wrong_host_cfg = fixture_config(&pins, &head);
        wrong_host_cfg.os = "macos".into();
        let wrong_host_run_id = wrong_host_cfg.run_id.clone();
        let wrong_host_out = support::Scratch::new();
        let code = verify_with_runner(&repo_tmp.0, &wrong_host_out.0, wrong_host_cfg, |_, _| {
            Ok(())
        });
        assert_eq!(code, ExitCode::SUCCESS);
        let wrong_host_digest = file_sha256(&wrong_host_out.0.join(RECEIPT_FILE)).unwrap();
        let wrong_host_verified = verify_receipt(
            &wrong_host_out.0,
            &head,
            &pins,
            &wrong_host_digest,
            Some(&wrong_host_run_id),
        );
        assert_eq!(wrong_host_verified.verdict, Verdict::Blocked);
        assert!(
            wrong_host_verified.detail.contains("Linux environment"),
            "{}",
            wrong_host_verified.detail
        );
    }
}
