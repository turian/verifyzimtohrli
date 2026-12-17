//! Canonical JSON receipt schema, writer and fail-closed verifier for devbox release runs.
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use verifyzimtohrli::json::parse_unique_value;

pub const SCHEMA: &str = "devbox-release-verify-v1";
pub const REPOSITORY: &str = "turian/verifyzimtohrli";
pub const RECEIPT_FILE: &str = "release-verify.json";
pub const SIDECAR_FILE: &str = "release-verify.sha256";
pub const REQUIRED_STEPS: [&str; 5] = [
    "rust_tests",
    "lean_build",
    "lean_checks",
    "extraction",
    "native_smoke",
];
const MAX_RECEIPT_BYTES: u64 = 1_048_576;
const MAX_SIDECAR_BYTES: u64 = 4_096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Pass,
    Fail,
    Blocked,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verification {
    pub verdict: Verdict,
    pub sha256: Option<String>,
    pub detail: String,
}

impl Verification {
    fn blocked(detail: impl Into<String>) -> Self {
        Self {
            verdict: Verdict::Blocked,
            sha256: None,
            detail: detail.into(),
        }
    }

    fn fail(detail: impl Into<String>, sha256: String) -> Self {
        Self {
            verdict: Verdict::Fail,
            sha256: Some(sha256),
            detail: detail.into(),
        }
    }

    fn pass(sha256: String) -> Self {
        let detail = format!("sha256={sha256}");
        Self {
            verdict: Verdict::Pass,
            sha256: Some(sha256),
            detail,
        }
    }
}

#[derive(Clone, Debug)]
pub struct StepRecord {
    pub name: &'static str,
    pub status: &'static str,
    pub duration_s: f64,
    pub exit_code: Option<i64>,
}

#[derive(Clone, Debug)]
pub struct Toolchains {
    pub rustc: String,
    pub cargo: String,
    pub lean: String,
    pub lake: String,
}

#[derive(Clone, Debug)]
pub struct ReceiptInput {
    pub commit: String,
    pub os: String,
    pub arch: String,
    pub toolchains: Toolchains,
    pub started_utc: String,
    pub finished_utc: String,
    pub total_duration_s: f64,
    pub verdict: &'static str,
    pub steps: Vec<StepRecord>,
}

pub fn is_sha1(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub fn is_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub fn valid_duration(seconds: f64) -> bool {
    seconds.is_finite() && seconds >= 0.0 && !seconds.is_sign_negative()
}

fn valid_duration_value(value: &Value) -> Option<f64> {
    let seconds = value.as_f64()?;
    valid_duration(seconds).then_some(seconds)
}

fn non_empty_text(value: &Value) -> Option<&str> {
    let text = value.as_str()?;
    (!text.is_empty() && text.trim() == text && !text.chars().any(char::is_control))
        .then_some(text)
}

pub fn format_utc(unix_secs: u64) -> String {
    let days = (unix_secs / 86_400) as i64;
    let rem = unix_secs % 86_400;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;
    // Howard Hinnant's civil_from_days (days since 1970-01-01).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}Z")
}

pub fn valid_utc_timestamp(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() != 20
        || bytes[4] != b'-'
        || bytes[7] != b'-'
        || bytes[10] != b'T'
        || bytes[13] != b':'
        || bytes[16] != b':'
        || bytes[19] != b'Z'
    {
        return false;
    }
    let digits = |range: std::ops::Range<usize>| -> Option<u32> {
        let slice = s.get(range)?;
        if !slice.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        slice.parse::<u32>().ok()
    };
    let (Some(year), Some(month), Some(day), Some(hour), Some(minute), Some(second)) = (
        digits(0..4),
        digits(5..7),
        digits(8..10),
        digits(11..13),
        digits(14..16),
        digits(17..19),
    ) else {
        return false;
    };
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let last_day = match month {
        2 if leap => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        _ => 0,
    };
    year > 0 && (1..=last_day).contains(&day) && hour <= 23 && minute <= 59 && second <= 59
}

pub fn build_receipt_value(input: &ReceiptInput) -> std::result::Result<Value, String> {
    if !is_sha1(&input.commit) {
        return Err("commit must be a 40-character lowercase SHA-1".into());
    }
    if !valid_utc_timestamp(&input.started_utc)
        || !valid_utc_timestamp(&input.finished_utc)
        || input.finished_utc < input.started_utc
    {
        return Err("invalid UTC timestamps".into());
    }
    if !valid_duration(input.total_duration_s) {
        return Err("total_duration_s must be finite and non-negative".into());
    }
    let mut steps = Vec::with_capacity(input.steps.len());
    for step in &input.steps {
        if !valid_duration(step.duration_s) {
            return Err(format!(
                "step {} duration_s must be finite and non-negative",
                step.name
            ));
        }
        steps.push(json!({
            "duration_s": step.duration_s,
            "exit_code": step.exit_code,
            "name": step.name,
            "status": step.status,
        }));
    }
    Ok(json!({
        "commit": input.commit,
        "environment": {
            "arch": input.arch,
            "os": input.os,
        },
        "finished_utc": input.finished_utc,
        "repository": REPOSITORY,
        "schema": SCHEMA,
        "started_utc": input.started_utc,
        "steps": steps,
        "toolchains": {
            "cargo": input.toolchains.cargo,
            "lake": input.toolchains.lake,
            "lean": input.toolchains.lean,
            "rustc": input.toolchains.rustc,
        },
        "total_duration_s": input.total_duration_s,
        "verdict": input.verdict,
    }))
}

pub fn format_sidecar(digest: &str, filename: &str) -> String {
    format!("{digest}  {filename}\n")
}

pub fn parse_sidecar<'a>(text: &'a str, expected_filename: &str) -> Option<&'a str> {
    let line = text.strip_suffix('\n').unwrap_or(text);
    if line.contains('\n') || line.contains('\r') {
        return None;
    }
    let (digest, filename) = line.split_once("  ")?;
    (is_sha256(digest) && filename == expected_filename).then_some(digest)
}

pub fn write_receipt(
    out_dir: &Path,
    input: &ReceiptInput,
) -> std::result::Result<(PathBuf, PathBuf, String), String> {
    let value = build_receipt_value(input)?;
    let canonical = format!("{value}\n");
    let digest = format!("{:x}", Sha256::digest(canonical.as_bytes()));
    fs::create_dir_all(out_dir).map_err(|e| format!("create {}: {e}", out_dir.display()))?;
    let json_path = out_dir.join(RECEIPT_FILE);
    let sha_path = out_dir.join(SIDECAR_FILE);
    fs::write(&json_path, canonical.as_bytes())
        .map_err(|e| format!("write {}: {e}", json_path.display()))?;
    fs::write(&sha_path, format_sidecar(&digest, RECEIPT_FILE).as_bytes())
        .map_err(|e| format!("write {}: {e}", sha_path.display()))?;
    Ok((json_path, sha_path, digest))
}

fn check_regular_file(path: &Path, max_bytes: u64, label: &str) -> std::result::Result<(), String> {
    let meta = fs::symlink_metadata(path).map_err(|_| format!("missing {label}"))?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(format!("{label} must be a regular non-symlink file"));
    }
    if meta.len() == 0 || meta.len() > max_bytes {
        return Err(format!("{label} size is out of bounds"));
    }
    Ok(())
}

fn resolve_paths(input: &Path) -> std::result::Result<(PathBuf, PathBuf, String), String> {
    let meta = fs::symlink_metadata(input).map_err(|_| "missing devbox receipt path".to_owned())?;
    if meta.file_type().is_symlink() {
        return Err("devbox receipt path must not be a symlink".into());
    }
    let (json_path, sha_path, file_name) = if meta.is_dir() {
        (
            input.join(RECEIPT_FILE),
            input.join(SIDECAR_FILE),
            RECEIPT_FILE.to_owned(),
        )
    } else if meta.is_file() {
        let name = input
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| s.ends_with(".json"))
            .ok_or_else(|| "devbox receipt file must have a .json filename".to_owned())?;
        (
            input.to_path_buf(),
            input.with_extension("sha256"),
            name.to_owned(),
        )
    } else {
        return Err("devbox receipt path must be a regular file or directory".into());
    };
    check_regular_file(&json_path, MAX_RECEIPT_BYTES, "devbox receipt JSON")?;
    check_regular_file(&sha_path, MAX_SIDECAR_BYTES, "devbox receipt SHA-256 sidecar")?;
    Ok((json_path, sha_path, file_name))
}

fn has_exact_keys(obj: &serde_json::Map<String, Value>, expected: &[&str]) -> bool {
    obj.len() == expected.len() && expected.iter().all(|k| obj.contains_key(*k))
}

pub fn verify_receipt(
    input: &Path,
    expected_commit: &str,
    expected_sha256: Option<&str>,
) -> Verification {
    if !is_sha1(expected_commit) {
        return Verification::blocked("expected commit must be a 40-character lowercase SHA-1");
    }
    if let Some(pin) = expected_sha256
        && !is_sha256(pin)
    {
        return Verification::blocked("expected SHA-256 pin must be 64 lowercase hex characters");
    }
    let (json_path, sha_path, file_name) = match resolve_paths(input) {
        Ok(paths) => paths,
        Err(reason) => return Verification::blocked(reason),
    };
    let Ok(raw_json) = fs::read(&json_path) else {
        return Verification::blocked("cannot read devbox receipt JSON");
    };
    let Ok(raw_sha) = fs::read_to_string(&sha_path) else {
        return Verification::blocked("cannot read devbox receipt SHA-256 sidecar");
    };
    let Some(sidecar_digest) = parse_sidecar(&raw_sha, &file_name) else {
        return Verification::blocked("malformed devbox receipt SHA-256 sidecar");
    };
    let actual_sha256 = format!("{:x}", Sha256::digest(&raw_json));
    if actual_sha256 != sidecar_digest {
        return Verification::blocked("devbox receipt SHA-256 mismatch against sidecar");
    }
    if let Some(pin) = expected_sha256
        && actual_sha256 != pin
    {
        return Verification::blocked("devbox receipt SHA-256 mismatch against --devbox-receipt-sha256");
    }
    let value = match parse_unique_value(&raw_json) {
        Ok(value) => value,
        Err(err) => {
            return Verification::blocked(format!("invalid devbox receipt JSON: {err}"));
        }
    };
    let stripped = raw_json.strip_suffix(b"\n").unwrap_or(&raw_json);
    if stripped != value.to_string().as_bytes() {
        return Verification::blocked("devbox receipt JSON is not canonical");
    }
    let Some(root) = value.as_object() else {
        return Verification::blocked("devbox receipt root must be a JSON object");
    };
    if !has_exact_keys(
        root,
        &[
            "commit",
            "environment",
            "finished_utc",
            "repository",
            "schema",
            "started_utc",
            "steps",
            "toolchains",
            "total_duration_s",
            "verdict",
        ],
    ) {
        return Verification::blocked("devbox receipt has missing or unexpected top-level keys");
    }
    if root["schema"].as_str() != Some(SCHEMA) {
        return Verification::blocked("unexpected devbox receipt schema");
    }
    if root["repository"].as_str() != Some(REPOSITORY) {
        return Verification::blocked("unexpected devbox receipt repository");
    }
    let Some(commit) = root["commit"].as_str().filter(|s| is_sha1(s)) else {
        return Verification::blocked("invalid commit SHA in devbox receipt");
    };
    if commit != expected_commit {
        return Verification::blocked(format!(
            "devbox receipt commit {commit} does not match --ref {expected_commit}"
        ));
    }
    let Some(env) = root["environment"].as_object() else {
        return Verification::blocked("invalid environment object in devbox receipt");
    };
    if !has_exact_keys(env, &["arch", "os"])
        || env["os"].as_str() != Some("linux")
        || non_empty_text(&env["arch"]).is_none()
    {
        return Verification::blocked("devbox receipt requires a Linux environment with non-empty arch");
    }
    let Some(toolchains) = root["toolchains"].as_object() else {
        return Verification::blocked("invalid toolchains object in devbox receipt");
    };
    if !has_exact_keys(toolchains, &["cargo", "lake", "lean", "rustc"])
        || ["cargo", "lake", "lean", "rustc"]
            .iter()
            .any(|k| non_empty_text(&toolchains[*k]).is_none())
    {
        return Verification::blocked("devbox receipt missing pinned toolchain versions");
    }
    let (Some(started), Some(finished)) = (
        root["started_utc"].as_str().filter(|s| valid_utc_timestamp(s)),
        root["finished_utc"].as_str().filter(|s| valid_utc_timestamp(s)),
    ) else {
        return Verification::blocked("invalid UTC timestamps in devbox receipt");
    };
    if finished < started {
        return Verification::blocked("devbox receipt finished_utc precedes started_utc");
    }
    if valid_duration_value(&root["total_duration_s"]).is_none() {
        return Verification::blocked("non-finite or negative total_duration_s in devbox receipt");
    }
    let Some(steps) = root["steps"].as_array() else {
        return Verification::blocked("devbox receipt steps must be an array");
    };

    let mut seen: BTreeMap<&str, (&str, Option<i64>)> = BTreeMap::new();
    for step in steps {
        let Some(obj) = step.as_object() else {
            return Verification::blocked("devbox receipt step entry must be an object");
        };
        if !has_exact_keys(obj, &["duration_s", "exit_code", "name", "status"]) {
            return Verification::blocked("devbox receipt step has missing or unexpected keys");
        }
        let Some(name) = obj["name"].as_str() else {
            return Verification::blocked("devbox receipt step missing name");
        };
        if !REQUIRED_STEPS.contains(&name) {
            return Verification::blocked(format!("unexpected devbox receipt step '{name}'"));
        }
        if seen.contains_key(name) {
            return Verification::blocked(format!("duplicate devbox receipt step '{name}'"));
        }
        if valid_duration_value(&obj["duration_s"]).is_none() {
            return Verification::blocked(format!(
                "non-finite or negative duration_s for step '{name}'"
            ));
        }
        let Some(status) = obj["status"].as_str() else {
            return Verification::blocked(format!("invalid status for step '{name}'"));
        };
        let exit_code = match &obj["exit_code"] {
            Value::Null => None,
            Value::Number(n) => match n.as_i64() {
                Some(code) => Some(code),
                None => {
                    return Verification::blocked(format!(
                        "non-integer exit_code for step '{name}'"
                    ));
                }
            },
            _ => {
                return Verification::blocked(format!("invalid exit_code for step '{name}'"));
            }
        };
        match status {
            "passed" if exit_code != Some(0) => {
                return Verification::blocked(format!(
                    "passed step '{name}' must record exit_code 0"
                ));
            }
            "failed" if exit_code.is_none_or(|code| code == 0) => {
                return Verification::blocked(format!(
                    "failed step '{name}' must record a non-zero exit_code"
                ));
            }
            "timed_out" if exit_code == Some(0) => {
                return Verification::blocked(format!(
                    "timed_out step '{name}' cannot record exit_code 0"
                ));
            }
            _ => {}
        }
        seen.insert(name, (status, exit_code));
    }

    // Report actual failures as FAIL (1) even if subsequent phases were skipped.
    for required in REQUIRED_STEPS {
        if let Some(&(status @ ("failed" | "timed_out"), exit_code)) = seen.get(required) {
            let suffix = exit_code.map_or(String::new(), |c| format!(" (exit {c})"));
            return Verification::fail(
                format!("step '{required}' {status}{suffix}"),
                actual_sha256,
            );
        }
    }

    for required in REQUIRED_STEPS {
        match seen.get(required) {
            None => {
                return Verification::blocked(format!(
                    "missing required step '{required}' in devbox receipt"
                ));
            }
            Some(&("passed", Some(0))) => {}
            Some(&(status, _)) => {
                return Verification::blocked(format!(
                    "required step '{required}' concluded '{status}'"
                ));
            }
        }
    }

    match root["verdict"].as_str() {
        Some("PASS") => Verification::pass(actual_sha256),
        Some("FAIL") => Verification::fail("devbox receipt recorded verdict FAIL", actual_sha256),
        _ => Verification::blocked("devbox receipt verdict is not PASS"),
    }
}
