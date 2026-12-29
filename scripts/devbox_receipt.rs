//! Canonical JSON receipt schema, pin checker, writer and fail-closed verifier for devbox release runs.
use serde::Deserialize;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use verifyzimtohrli::hex::to_hex;
use verifyzimtohrli::json::{is_blank, parse_unique_value};

#[path = "receipt_dir.rs"]
pub mod receipt_dir;
pub use receipt_dir::{RECEIPT_FILE, SIDECAR_FILE};

pub const SCHEMA: &str = "devbox-release-verify-v1";
pub const REPOSITORY: &str = "turian/verifyzimtohrli";
pub const SANDBOX_MODE: &str = "bubblewrap-userns-net";
pub const CFF_SCHEMA_URL: &str =
    "https://raw.githubusercontent.com/citation-file-format/citation-file-format/396f738fb025b1d8acdb02a56ffc923f95dc8999/schema.json";
pub const CFF_SCHEMA_SHA256: &str =
    "0b8d22140da702d766df318dcff3a91af2f39521298dcf36d76315fd99cc169b";
pub const JSONSCHEMA_CLI_URL: &str =
    "https://github.com/Stranger6667/jsonschema/releases/download/cli-v0.61.2/jsonschema-cli-x86_64-unknown-linux-gnu.tar.gz";
pub const JSONSCHEMA_CLI_SHA256: &str =
    "098f94604d32a7ef063079ea72b32e2c635b2929202dc69d827f8b0debf27640";
pub const REQUIRED_STEPS: [&str; 5] = [
    "rust_tests",
    "lean_build",
    "lean_checks",
    "extraction",
    "native_smoke",
];
pub const REFERENCE_DOWNLOAD_KEYS: [&str; 7] = [
    "challenge_era",
    "google",
    "highway",
    "numpy",
    "python",
    "scipy",
    "setuptools",
];
const MAX_RECEIPT_BYTES: u64 = 1_048_576;
const MAX_SIDECAR_BYTES: u64 = 4_096;
/// Tolerance for `total_duration_s == setup_duration_s + run_duration_s` floating-point rounding.
pub const TOTAL_DURATION_TOLERANCE_S: f64 = 0.01;
/// Tolerance allowing millisecond truncation across `REQUIRED_STEPS` when summing step durations.
pub const STEP_SUM_UNDERFLOW_TOLERANCE_S: f64 = 0.05;
/// Maximum allowed overhead between `run_duration_s` and the sum of individual step durations.
pub const STEP_SUM_OVERHEAD_TOLERANCE_S: f64 = 2.0;
/// Maximum allowed shortfall of whole-second UTC wall-clock window below monotonic `total_duration_s`.
pub const WALL_CLOCK_UNDERFLOW_TOLERANCE_S: f64 = 2.0;
/// Maximum allowed wall-clock overhead beyond monotonic `total_duration_s` (setup/teardown + rounding).
pub const WALL_CLOCK_OVERHEAD_TOLERANCE_S: f64 = 10.0;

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
    /// What a passing receipt says about its run, for comparison with devbox's record.
    pub run: Option<RunIdentity>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunIdentity {
    pub run_id: String,
    pub started_utc: String,
    pub finished_utc: String,
}

impl RunIdentity {
    /// The host name in a derived `box:HOST:STARTED:PID` run ID.
    pub fn host(&self) -> Option<&str> {
        self.run_id.strip_prefix("box:")?.split(':').next()
    }
}

impl Verification {
    fn blocked(detail: impl Into<String>) -> Self {
        Self {
            verdict: Verdict::Blocked,
            sha256: None,
            detail: detail.into(),
            run: None,
        }
    }

    fn fail(detail: impl Into<String>, sha256: String) -> Self {
        Self {
            verdict: Verdict::Fail,
            sha256: Some(sha256),
            detail: detail.into(),
            run: None,
        }
    }

    fn pass(sha256: String, run: RunIdentity, run_id_pinned: bool) -> Self {
        let auth = if run_id_pinned {
            "pinned"
        } else {
            "derived-box"
        };
        let detail = format!("sha256={sha256} run_id={} run_id_auth={auth}", run.run_id);
        Self {
            verdict: Verdict::Pass,
            sha256: Some(sha256),
            detail,
            run: Some(run),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StructureVerdict {
    Valid,
    Fail,
    Blocked,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructureCheck {
    pub verdict: StructureVerdict,
    pub sha256: Option<String>,
    pub detail: String,
}

impl StructureCheck {
    fn blocked(detail: impl Into<String>) -> Self {
        Self {
            verdict: StructureVerdict::Blocked,
            sha256: None,
            detail: detail.into(),
        }
    }

    fn fail(detail: impl Into<String>, sha256: String) -> Self {
        Self {
            verdict: StructureVerdict::Fail,
            sha256: Some(sha256),
            detail: detail.into(),
        }
    }

    fn valid(sha256: String, run_id: &str) -> Self {
        let detail = format!(
            "sha256={sha256} run_id={run_id} non_authoritative=structure_only"
        );
        Self {
            verdict: StructureVerdict::Valid,
            sha256: Some(sha256),
            detail,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepoPins {
    pub archive_manifest_sha256: String,
    pub rust_channel: String,
    pub lean_version: String,
    pub lean_archive_sha256: String,
    pub aeneas_release: String,
    pub aeneas_revision: String,
    pub aeneas_sha256: String,
    pub charon_revision: String,
    pub charon_rust: String,
    pub mathlib_revision: String,
    pub reference_image: String,
    pub reference_downloads_sha256: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct RustToolchainFile {
    toolchain: RustToolchainSection,
}

#[derive(Deserialize)]
struct RustToolchainSection {
    channel: String,
}

#[derive(Deserialize)]
struct ExtractionFile {
    aeneas: AeneasSection,
    charon: CharonSection,
    lean: LeanSection,
}

#[derive(Deserialize)]
struct AeneasSection {
    release: String,
    revision: String,
    linux_x86_64_sha256: String,
}

#[derive(Deserialize)]
struct CharonSection {
    revision: String,
    rust: String,
}

#[derive(Deserialize)]
struct LeanSection {
    version: String,
    linux_x86_64_sha256: String,
    mathlib_revision: String,
}

impl RepoPins {
    pub fn parse(
        rust_toolchain_toml: &str,
        lean_toolchain: &str,
        extraction_toml: &str,
        reference_pins_json: &str,
        archive_manifest: &str,
    ) -> std::result::Result<Self, String> {
        let rust: RustToolchainFile =
            toml::from_str(rust_toolchain_toml).map_err(|e| format!("rust-toolchain.toml: {e}"))?;
        let rust_channel = rust.toolchain.channel.trim().to_owned();
        if rust_channel.is_empty() || rust_channel.chars().any(|c| c.is_whitespace() || c.is_control()) {
            return Err("invalid rust-toolchain.toml channel".into());
        }

        let ext: ExtractionFile =
            toml::from_str(extraction_toml).map_err(|e| format!("extraction.toml: {e}"))?;
        let expected_lean_toolchain = format!("leanprover/lean4:v{}", ext.lean.version);
        if lean_toolchain.trim() != expected_lean_toolchain {
            return Err(format!(
                "lean-toolchain does not match extraction.toml ({expected_lean_toolchain})"
            ));
        }
        if !is_sha1(&ext.aeneas.revision)
            || !is_sha256(&ext.aeneas.linux_x86_64_sha256)
            || !is_sha1(&ext.charon.revision)
            || !is_sha256(&ext.lean.linux_x86_64_sha256)
            || !is_sha1(&ext.lean.mathlib_revision)
        {
            return Err("invalid digest or revision in extraction.toml".into());
        }

        let refs = parse_unique_value(reference_pins_json.as_bytes())
            .map_err(|e| format!("adapters/reference/pins.json: {e}"))?;
        let reference_image = non_empty_text(&refs["image"])
            .ok_or_else(|| "missing image in adapters/reference/pins.json".to_owned())?
            .to_owned();
        let downloads_obj = refs["downloads"]
            .as_object()
            .ok_or_else(|| "missing downloads in adapters/reference/pins.json".to_owned())?;
        if !has_exact_keys(downloads_obj, &REFERENCE_DOWNLOAD_KEYS) {
            return Err("unexpected downloads keys in adapters/reference/pins.json".into());
        }
        let mut reference_downloads_sha256 = BTreeMap::new();
        for key in REFERENCE_DOWNLOAD_KEYS {
            let digest = downloads_obj[key]["sha256"]
                .as_str()
                .filter(|s| is_sha256(s))
                .ok_or_else(|| format!("invalid sha256 for reference download '{key}'"))?;
            reference_downloads_sha256.insert(key.to_owned(), digest.to_owned());
        }

        Ok(Self {
            archive_manifest_sha256: to_hex(Sha256::digest(archive_manifest.as_bytes())),
            rust_channel,
            lean_version: ext.lean.version,
            lean_archive_sha256: ext.lean.linux_x86_64_sha256,
            aeneas_release: ext.aeneas.release,
            aeneas_revision: ext.aeneas.revision,
            aeneas_sha256: ext.aeneas.linux_x86_64_sha256,
            charon_revision: ext.charon.revision,
            charon_rust: ext.charon.rust,
            mathlib_revision: ext.lean.mathlib_revision,
            reference_image,
            reference_downloads_sha256,
        })
    }

    pub fn load_from_dir(root: &Path) -> std::result::Result<Self, String> {
        let read = |rel: &str| {
            fs::read_to_string(root.join(rel)).map_err(|e| format!("read {rel}: {e}"))
        };
        Self::parse(
            &read("rust-toolchain.toml")?,
            &read("lean-toolchain")?,
            &read("extraction.toml")?,
            &read("adapters/reference/pins.json")?,
            &read(".devbox/pinned-archives.json")?,
        )
    }

    pub fn extraction_pins_value(&self) -> Value {
        json!({
            "aeneas_release": self.aeneas_release,
            "aeneas_revision": self.aeneas_revision,
            "aeneas_sha256": self.aeneas_sha256,
            "charon_revision": self.charon_revision,
            "charon_rust": self.charon_rust,
            "mathlib_revision": self.mathlib_revision,
        })
    }

    pub fn inputs_value(&self) -> Value {
        let mut downloads = Map::new();
        for (k, v) in &self.reference_downloads_sha256 {
            downloads.insert(k.clone(), Value::String(v.clone()));
        }
        json!({
            "cff_schema_sha256": CFF_SCHEMA_SHA256,
            "jsonschema_cli_sha256": JSONSCHEMA_CLI_SHA256,
            "lean_archive_sha256": self.lean_archive_sha256,
            "reference_downloads_sha256": Value::Object(downloads),
            "reference_image": self.reference_image,
        })
    }
}

pub fn matches_rustc_version(actual: &str, channel: &str) -> bool {
    actual == format!("rustc {channel}") || actual.starts_with(&format!("rustc {channel} "))
}

pub fn matches_cargo_version(actual: &str, channel: &str) -> bool {
    actual == format!("cargo {channel}") || actual.starts_with(&format!("cargo {channel} "))
}

pub fn matches_lean_version(actual: &str, version: &str) -> bool {
    actual.contains(&format!("version {version},"))
        || actual.contains(&format!("version {version})"))
}

pub fn matches_lake_version(actual: &str, version: &str) -> bool {
    actual.contains(&format!("Lean version {version})"))
        || actual.contains(&format!("Lean version {version},"))
}

#[derive(Clone, Debug)]
pub struct SandboxInfo {
    pub binary: String,
    pub mode: String,
    pub sha256: String,
}

#[derive(Clone, Debug)]
pub struct StepRecord {
    pub name: &'static str,
    pub status: &'static str,
    pub duration_s: f64,
    pub exit_code: Option<i64>,
    pub signal: Option<i64>,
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
    pub archive_receipt: Option<String>,
    pub commit: String,
    pub os: String,
    pub arch: String,
    pub run_id: String,
    pub sandbox: SandboxInfo,
    pub toolchains: Toolchains,
    pub pins: RepoPins,
    pub started_utc: String,
    pub finished_utc: String,
    pub setup_duration_s: f64,
    pub run_duration_s: f64,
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

pub fn valid_run_id(s: &str) -> bool {
    !is_blank(s)
        && s.len() <= 256
        && s.trim() == s
        && !s.chars().any(|c| c.is_whitespace() || c.is_control())
}

pub fn is_derived_box_run_id(s: &str) -> bool {
    s.starts_with("box:")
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
    (!is_blank(text) && text.trim() == text && !text.chars().any(char::is_control))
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

pub fn parse_utc_timestamp(s: &str) -> Option<u64> {
    let bytes = s.as_bytes();
    if bytes.len() != 20
        || bytes[4] != b'-'
        || bytes[7] != b'-'
        || bytes[10] != b'T'
        || bytes[13] != b':'
        || bytes[16] != b':'
        || bytes[19] != b'Z'
    {
        return None;
    }
    let digits = |range: std::ops::Range<usize>| -> Option<u32> {
        let slice = s.get(range)?;
        if !slice.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        slice.parse::<u32>().ok()
    };
    let (year, month, day, hour, minute, second) = (
        digits(0..4)?,
        digits(5..7)?,
        digits(8..10)?,
        digits(11..13)?,
        digits(14..16)?,
        digits(17..19)?,
    );
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let last_day = match month {
        2 if leap => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        _ => 0,
    };
    if year < 1970 || !(1..=last_day).contains(&day) || hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    // Howard Hinnant's days_from_civil (days since 1970-01-01).
    let y = i64::from(year) - i64::from(month <= 2);
    let era = (if y >= 0 { y } else { y - 399 }) / 400;
    let yoe = (y - era * 400) as u64;
    let m = u64::from(month);
    let d = u64::from(day);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + (doe as i64) - 719_468;
    let days = u64::try_from(days).ok()?;
    days.checked_mul(86_400)?
        .checked_add(u64::from(hour) * 3_600)?
        .checked_add(u64::from(minute) * 60)?
        .checked_add(u64::from(second))
}

pub fn valid_utc_timestamp(s: &str) -> bool {
    parse_utc_timestamp(s).is_some()
}

pub fn validate_timing_consistency(
    started_secs: u64,
    finished_secs: u64,
    setup_duration_s: f64,
    run_duration_s: f64,
    total_duration_s: f64,
    step_sum_s: f64,
) -> std::result::Result<(), String> {
    if finished_secs < started_secs {
        return Err("devbox receipt finished_utc precedes started_utc".into());
    }
    let expected_total = setup_duration_s + run_duration_s;
    if !expected_total.is_finite()
        || (total_duration_s - expected_total).abs() > TOTAL_DURATION_TOLERANCE_S
    {
        return Err(format!(
            "devbox receipt total_duration_s ({total_duration_s:.3}s) contradicts setup_duration_s ({setup_duration_s:.3}s) + run_duration_s ({run_duration_s:.3}s)"
        ));
    }
    if !step_sum_s.is_finite() || step_sum_s > run_duration_s + STEP_SUM_UNDERFLOW_TOLERANCE_S {
        return Err(format!(
            "devbox receipt step durations sum ({step_sum_s:.3}s) exceeds run_duration_s ({run_duration_s:.3}s)"
        ));
    }
    if run_duration_s > step_sum_s + STEP_SUM_OVERHEAD_TOLERANCE_S {
        return Err(format!(
            "devbox receipt run_duration_s ({run_duration_s:.3}s) exceeds step durations sum ({step_sum_s:.3}s) beyond {STEP_SUM_OVERHEAD_TOLERANCE_S:.3}s overhead budget"
        ));
    }
    let wall_clock_s = (finished_secs - started_secs) as f64;
    if wall_clock_s + WALL_CLOCK_UNDERFLOW_TOLERANCE_S < total_duration_s {
        return Err(format!(
            "devbox receipt wall-clock window ({wall_clock_s:.3}s) is shorter than total_duration_s ({total_duration_s:.3}s)"
        ));
    }
    if wall_clock_s > total_duration_s + WALL_CLOCK_OVERHEAD_TOLERANCE_S {
        return Err(format!(
            "devbox receipt wall-clock window ({wall_clock_s:.3}s) exceeds total_duration_s ({total_duration_s:.3}s) beyond {WALL_CLOCK_OVERHEAD_TOLERANCE_S:.3}s overhead budget"
        ));
    }
    Ok(())
}

fn run_inputs(pins: &RepoPins, archive_receipt: Option<&str>) -> Result<Value, String> {
    let mut inputs = pins.inputs_value();
    if let Some(digest) = archive_receipt {
        if !is_sha256(digest) {
            return Err("invalid pinned-archives receipt digest".into());
        }
        // reference_image identifies the hosted comparison baseline, not the local compiler.
        inputs["devbox"] = json!({
            "pinned_archives_receipt_sha256": digest,
            "manifest_sha256": pins.archive_manifest_sha256,
            "native_runtime": "debian-13-gcc-14.2.0-bubblewrap",
        });
    }
    Ok(inputs)
}

pub fn build_receipt_value(input: &ReceiptInput) -> std::result::Result<Value, String> {
    if !is_sha1(&input.commit) {
        return Err("commit must be a 40-character lowercase SHA-1".into());
    }
    if !valid_run_id(&input.run_id) {
        return Err("run_id must be a non-empty identifier without whitespace".into());
    }
    if !input.sandbox.binary.starts_with('/')
        || input.sandbox.mode != SANDBOX_MODE
        || !is_sha256(&input.sandbox.sha256)
    {
        return Err("sandbox metadata must record an absolute binary path, mode and SHA-256".into());
    }
    let (Some(started_secs), Some(finished_secs)) = (
        parse_utc_timestamp(&input.started_utc),
        parse_utc_timestamp(&input.finished_utc),
    ) else {
        return Err("invalid UTC timestamps".into());
    };
    if finished_secs < started_secs {
        return Err("invalid UTC timestamps".into());
    }
    for (label, value) in [
        ("setup_duration_s", input.setup_duration_s),
        ("run_duration_s", input.run_duration_s),
        ("total_duration_s", input.total_duration_s),
    ] {
        if !valid_duration(value) {
            return Err(format!("{label} must be finite and non-negative"));
        }
    }
    let step_names: Vec<&str> = input.steps.iter().map(|s| s.name).collect();
    if step_names.as_slice() != REQUIRED_STEPS {
        return Err(format!(
            "steps must match REQUIRED_STEPS in exact order: expected {REQUIRED_STEPS:?}, got {step_names:?}"
        ));
    }
    let mut steps = Vec::with_capacity(input.steps.len());
    let mut step_sum_s = 0.0_f64;
    for step in &input.steps {
        if !valid_duration(step.duration_s) {
            return Err(format!(
                "step {} duration_s must be finite and non-negative",
                step.name
            ));
        }
        step_sum_s += step.duration_s;
        steps.push(json!({
            "duration_s": step.duration_s,
            "exit_code": step.exit_code,
            "name": step.name,
            "signal": step.signal,
            "status": step.status,
        }));
    }
    validate_timing_consistency(
        started_secs,
        finished_secs,
        input.setup_duration_s,
        input.run_duration_s,
        input.total_duration_s,
        step_sum_s,
    )?;
    Ok(json!({
        "commit": input.commit,
        "environment": {
            "arch": input.arch,
            "os": input.os,
        },
        "extraction_pins": input.pins.extraction_pins_value(),
        "finished_utc": input.finished_utc,
        "inputs": run_inputs(&input.pins, input.archive_receipt.as_deref())?,
        "repository": REPOSITORY,
        "run_duration_s": input.run_duration_s,
        "run_id": input.run_id,
        "sandbox": {
            "binary": input.sandbox.binary,
            "mode": input.sandbox.mode,
            "sha256": input.sandbox.sha256,
        },
        "schema": SCHEMA,
        "setup_duration_s": input.setup_duration_s,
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
    let digest = to_hex(Sha256::digest(canonical.as_bytes()));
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

fn has_exact_keys(obj: &Map<String, Value>, expected: &[&str]) -> bool {
    obj.len() == expected.len() && expected.iter().all(|k| obj.contains_key(*k))
}

enum InspectionOutcome {
    Passed {
        sha256: String,
        run: RunIdentity,
        run_id_pinned: bool,
    },
    Failed {
        sha256: String,
        detail: String,
    },
    Blocked(String),
}

fn inspect_receipt_core(
    input: &Path,
    expected_commit: &str,
    pins: &RepoPins,
    expected_sha256: Option<&str>,
    expected_run_id: Option<&str>,
    require_external_auth: bool,
) -> InspectionOutcome {
    if !is_sha1(expected_commit) {
        return InspectionOutcome::Blocked(
            "expected commit must be a 40-character lowercase SHA-1".into(),
        );
    }
    if require_external_auth && expected_sha256.is_none() {
        return InspectionOutcome::Blocked(
            "authoritative devbox verification requires an externally supplied --devbox-receipt-sha256"
                .into(),
        );
    }
    if let Some(pin) = expected_sha256
        && !is_sha256(pin)
    {
        return InspectionOutcome::Blocked(
            "expected SHA-256 pin must be 64 lowercase hex characters".into(),
        );
    }
    if let Some(run_id) = expected_run_id
        && !valid_run_id(run_id)
    {
        return InspectionOutcome::Blocked(
            "expected --devbox-run-id must be non-empty without whitespace".into(),
        );
    }
    let (json_path, sha_path, file_name) = match resolve_paths(input) {
        Ok(paths) => paths,
        Err(reason) => return InspectionOutcome::Blocked(reason),
    };
    let Ok(raw_json) = fs::read(&json_path) else {
        return InspectionOutcome::Blocked("cannot read devbox receipt JSON".into());
    };
    let Ok(raw_sha) = fs::read_to_string(&sha_path) else {
        return InspectionOutcome::Blocked("cannot read devbox receipt SHA-256 sidecar".into());
    };
    let Some(sidecar_digest) = parse_sidecar(&raw_sha, &file_name) else {
        return InspectionOutcome::Blocked("malformed devbox receipt SHA-256 sidecar".into());
    };
    let actual_sha256 = to_hex(Sha256::digest(&raw_json));
    if actual_sha256 != sidecar_digest {
        return InspectionOutcome::Blocked(
            "devbox receipt SHA-256 mismatch against sidecar".into(),
        );
    }
    if let Some(pin) = expected_sha256
        && actual_sha256 != pin
    {
        return InspectionOutcome::Blocked(
            "devbox receipt SHA-256 mismatch against --devbox-receipt-sha256".into(),
        );
    }
    let value = match parse_unique_value(&raw_json) {
        Ok(value) => value,
        Err(err) => {
            return InspectionOutcome::Blocked(format!("invalid devbox receipt JSON: {err}"));
        }
    };
    let stripped = raw_json.strip_suffix(b"\n").unwrap_or(&raw_json);
    if stripped != value.to_string().as_bytes() {
        return InspectionOutcome::Blocked("devbox receipt JSON is not canonical".into());
    }
    let Some(root) = value.as_object() else {
        return InspectionOutcome::Blocked("devbox receipt root must be a JSON object".into());
    };
    if !has_exact_keys(
        root,
        &[
            "commit",
            "environment",
            "extraction_pins",
            "finished_utc",
            "inputs",
            "repository",
            "run_duration_s",
            "run_id",
            "sandbox",
            "schema",
            "setup_duration_s",
            "started_utc",
            "steps",
            "toolchains",
            "total_duration_s",
            "verdict",
        ],
    ) {
        return InspectionOutcome::Blocked(
            "devbox receipt has missing or unexpected top-level keys".into(),
        );
    }
    if root["schema"].as_str() != Some(SCHEMA) {
        return InspectionOutcome::Blocked("unexpected devbox receipt schema".into());
    }
    if root["repository"].as_str() != Some(REPOSITORY) {
        return InspectionOutcome::Blocked("unexpected devbox receipt repository".into());
    }
    let Some(commit) = root["commit"].as_str().filter(|s| is_sha1(s)) else {
        return InspectionOutcome::Blocked("invalid commit SHA in devbox receipt".into());
    };
    if commit != expected_commit {
        return InspectionOutcome::Blocked(format!(
            "devbox receipt commit {commit} does not match --ref {expected_commit}"
        ));
    }
    let Some(run_id) = root["run_id"].as_str().filter(|s| valid_run_id(s)) else {
        return InspectionOutcome::Blocked("missing or invalid run_id in devbox receipt".into());
    };
    if let Some(want_run_id) = expected_run_id {
        if run_id != want_run_id {
            return InspectionOutcome::Blocked(format!(
                "devbox receipt run_id {run_id} does not match --devbox-run-id {want_run_id}"
            ));
        }
    } else if require_external_auth && !is_derived_box_run_id(run_id) {
        return InspectionOutcome::Blocked(format!(
            "devbox receipt records external run_id {run_id}; supply --devbox-run-id to pin it"
        ));
    }
    let Some(env) = root["environment"].as_object() else {
        return InspectionOutcome::Blocked("invalid environment object in devbox receipt".into());
    };
    if !has_exact_keys(env, &["arch", "os"])
        || env["os"].as_str() != Some("linux")
        || non_empty_text(&env["arch"]).is_none()
    {
        return InspectionOutcome::Blocked(
            "devbox receipt requires a Linux environment with non-empty arch".into(),
        );
    }
    let Some(sandbox) = root["sandbox"].as_object() else {
        return InspectionOutcome::Blocked("invalid sandbox object in devbox receipt".into());
    };
    if !has_exact_keys(sandbox, &["binary", "mode", "sha256"])
        || !non_empty_text(&sandbox["binary"]).is_some_and(|p| p.starts_with('/'))
        || sandbox["mode"].as_str() != Some(SANDBOX_MODE)
        || !sandbox["sha256"].as_str().is_some_and(is_sha256)
    {
        return InspectionOutcome::Blocked(
            "devbox receipt requires a probed bubblewrap sandbox path, mode and SHA-256".into(),
        );
    }
    let Some(toolchains) = root["toolchains"].as_object() else {
        return InspectionOutcome::Blocked("invalid toolchains object in devbox receipt".into());
    };
    if !has_exact_keys(toolchains, &["cargo", "lake", "lean", "rustc"]) {
        return InspectionOutcome::Blocked("devbox receipt missing toolchain keys".into());
    }
    let (Some(rustc), Some(cargo), Some(lean), Some(lake)) = (
        non_empty_text(&toolchains["rustc"]),
        non_empty_text(&toolchains["cargo"]),
        non_empty_text(&toolchains["lean"]),
        non_empty_text(&toolchains["lake"]),
    ) else {
        return InspectionOutcome::Blocked(
            "devbox receipt has empty or invalid toolchain strings".into(),
        );
    };
    if !matches_rustc_version(rustc, &pins.rust_channel)
        || !matches_cargo_version(cargo, &pins.rust_channel)
        || !matches_lean_version(lean, &pins.lean_version)
        || !matches_lake_version(lake, &pins.lean_version)
    {
        return InspectionOutcome::Blocked(format!(
            "devbox receipt toolchains do not match pinned Rust {} and Lean {}",
            pins.rust_channel, pins.lean_version
        ));
    }
    if root["extraction_pins"] != pins.extraction_pins_value() {
        return InspectionOutcome::Blocked(
            "devbox receipt extraction_pins do not match extraction.toml".into(),
        );
    }
    let archive_receipt = root["inputs"].get("devbox")
        .and_then(|staged| staged.get("pinned_archives_receipt_sha256"))
        .and_then(Value::as_str);
    let Ok(expected_inputs) = run_inputs(pins, archive_receipt) else {
        return InspectionOutcome::Blocked("invalid staged input receipt".into());
    };
    if root["inputs"] != expected_inputs {
        return InspectionOutcome::Blocked(
            "devbox receipt inputs do not match repository pins".into(),
        );
    }
    let [started_utc, finished_utc] =
        ["started_utc", "finished_utc"].map(|key| root[key].as_str().unwrap_or_default());
    let (Some(started_secs), Some(finished_secs)) =
        (parse_utc_timestamp(started_utc), parse_utc_timestamp(finished_utc))
    else {
        return InspectionOutcome::Blocked("invalid UTC timestamps in devbox receipt".into());
    };
    if finished_secs < started_secs {
        return InspectionOutcome::Blocked(
            "devbox receipt finished_utc precedes started_utc".into(),
        );
    }
    let Some(setup_duration_s) = valid_duration_value(&root["setup_duration_s"]) else {
        return InspectionOutcome::Blocked(
            "non-finite or negative setup_duration_s in devbox receipt".into(),
        );
    };
    let Some(run_duration_s) = valid_duration_value(&root["run_duration_s"]) else {
        return InspectionOutcome::Blocked(
            "non-finite or negative run_duration_s in devbox receipt".into(),
        );
    };
    let Some(total_duration_s) = valid_duration_value(&root["total_duration_s"]) else {
        return InspectionOutcome::Blocked(
            "non-finite or negative total_duration_s in devbox receipt".into(),
        );
    };
    let Some(steps) = root["steps"].as_array() else {
        return InspectionOutcome::Blocked("devbox receipt steps must be an array".into());
    };

    let mut seen_names: Vec<&str> = Vec::with_capacity(steps.len());
    let mut ordered_steps: Vec<(&str, &str, f64, Option<i64>, Option<i64>)> =
        Vec::with_capacity(steps.len());
    let mut step_sum_s = 0.0_f64;
    for step in steps {
        let Some(obj) = step.as_object() else {
            return InspectionOutcome::Blocked(
                "devbox receipt step entry must be an object".into(),
            );
        };
        if !has_exact_keys(obj, &["duration_s", "exit_code", "name", "signal", "status"]) {
            return InspectionOutcome::Blocked(
                "devbox receipt step has missing or unexpected keys".into(),
            );
        }
        let Some(name) = obj["name"].as_str() else {
            return InspectionOutcome::Blocked("devbox receipt step missing name".into());
        };
        if !REQUIRED_STEPS.contains(&name) {
            return InspectionOutcome::Blocked(format!("unexpected devbox receipt step '{name}'"));
        }
        if seen_names.contains(&name) {
            return InspectionOutcome::Blocked(format!("duplicate devbox receipt step '{name}'"));
        }
        let Some(step_duration_s) = valid_duration_value(&obj["duration_s"]) else {
            return InspectionOutcome::Blocked(format!(
                "non-finite or negative duration_s for step '{name}'"
            ));
        };
        let Some(status) = obj["status"].as_str() else {
            return InspectionOutcome::Blocked(format!("invalid status for step '{name}'"));
        };
        let exit_code = match &obj["exit_code"] {
            Value::Null => None,
            Value::Number(n) => match n.as_i64() {
                Some(code) => Some(code),
                None => {
                    return InspectionOutcome::Blocked(format!(
                        "non-integer exit_code for step '{name}'"
                    ));
                }
            },
            _ => {
                return InspectionOutcome::Blocked(format!("invalid exit_code for step '{name}'"));
            }
        };
        let signal = match &obj["signal"] {
            Value::Null => None,
            Value::Number(n) => match n.as_i64().filter(|&s| s > 0) {
                Some(sig) => Some(sig),
                None => {
                    return InspectionOutcome::Blocked(format!(
                        "invalid signal for step '{name}' (must be positive integer or null)"
                    ));
                }
            },
            _ => {
                return InspectionOutcome::Blocked(format!("invalid signal for step '{name}'"));
            }
        };
        match status {
            "passed" if exit_code != Some(0) || signal.is_some() => {
                return InspectionOutcome::Blocked(format!(
                    "passed step '{name}' must record exit_code 0 and signal null"
                ));
            }
            "failed" => {
                let normal_fail = exit_code.is_some_and(|code| code != 0) && signal.is_none();
                let signal_fail = exit_code.is_none() && signal.is_some();
                if !normal_fail && !signal_fail {
                    return InspectionOutcome::Blocked(format!(
                        "failed step '{name}' must record a non-zero exit_code or a signal"
                    ));
                }
            }
            "timed_out" if exit_code == Some(0) => {
                return InspectionOutcome::Blocked(format!(
                    "timed_out step '{name}' cannot record exit_code 0"
                ));
            }
            "skipped" if exit_code.is_some() || signal.is_some() || step_duration_s != 0.0 => {
                return InspectionOutcome::Blocked(format!(
                    "skipped step '{name}' must record duration_s 0.0, exit_code null and signal null"
                ));
            }
            "passed" | "timed_out" | "skipped" | "blocked" | "cancelled" => {}
            _ => {
                return InspectionOutcome::Blocked(format!(
                    "unrecognized status '{status}' for step '{name}'"
                ));
            }
        }
        step_sum_s += step_duration_s;
        seen_names.push(name);
        ordered_steps.push((name, status, step_duration_s, exit_code, signal));
    }

    for required in REQUIRED_STEPS {
        if !seen_names.contains(&required) {
            return InspectionOutcome::Blocked(format!(
                "missing required step '{required}' in devbox receipt"
            ));
        }
    }
    if seen_names.as_slice() != REQUIRED_STEPS {
        return InspectionOutcome::Blocked(format!(
            "devbox receipt steps are out of order: expected {REQUIRED_STEPS:?}, got {seen_names:?}"
        ));
    }

    if let Err(reason) = validate_timing_consistency(
        started_secs,
        finished_secs,
        setup_duration_s,
        run_duration_s,
        total_duration_s,
        step_sum_s,
    ) {
        return InspectionOutcome::Blocked(reason);
    }

    // Report actual failures as FAIL (1) even if subsequent phases were skipped.
    for &(name, status, _, exit_code, signal) in &ordered_steps {
        if matches!(status, "failed" | "timed_out") {
            let suffix = match (exit_code, signal) {
                (_, Some(sig)) => format!(" (signal {sig})"),
                (Some(code), None) => format!(" (exit {code})"),
                (None, None) => String::new(),
            };
            return InspectionOutcome::Failed {
                sha256: actual_sha256,
                detail: format!("step '{name}' {status}{suffix}"),
            };
        }
    }

    for &(name, status, _, exit_code, signal) in &ordered_steps {
        if status != "passed" || exit_code != Some(0) || signal.is_some() {
            return InspectionOutcome::Blocked(format!(
                "required step '{name}' concluded '{status}'"
            ));
        }
    }

    match root["verdict"].as_str() {
        Some("PASS") => InspectionOutcome::Passed {
            sha256: actual_sha256,
            run: RunIdentity {
                run_id: run_id.to_owned(),
                started_utc: started_utc.to_owned(),
                finished_utc: finished_utc.to_owned(),
            },
            run_id_pinned: expected_run_id.is_some(),
        },
        Some("FAIL") => InspectionOutcome::Failed {
            sha256: actual_sha256,
            detail: "devbox receipt recorded verdict FAIL".into(),
        },
        _ => InspectionOutcome::Blocked("devbox receipt verdict is not PASS".into()),
    }
}

/// Check a devbox receipt against an externally supplied SHA-256 pin (and `--devbox-run-id`
/// whenever the receipt records a non-derived external run identity).
/// A hand-written receipt passes with its own digest. The release command also requires
/// devbox's record of the run (`devbox_run::check`).
pub fn verify_receipt(
    input: &Path,
    expected_commit: &str,
    pins: &RepoPins,
    expected_sha256: &str,
    expected_run_id: Option<&str>,
) -> Verification {
    match inspect_receipt_core(
        input,
        expected_commit,
        pins,
        Some(expected_sha256),
        expected_run_id,
        true,
    ) {
        InspectionOutcome::Passed {
            sha256,
            run,
            run_id_pinned,
        } => Verification::pass(sha256, run, run_id_pinned),
        InspectionOutcome::Failed { sha256, detail } => Verification::fail(detail, sha256),
        InspectionOutcome::Blocked(detail) => Verification::blocked(detail),
    }
}

/// Non-authoritative structural validation of a devbox receipt.
/// Checks transfer sidecar, canonical JSON, pins, exact step ordering, timing consistency,
/// and step verdicts without claiming authenticated execution provenance.
pub fn check_receipt_structure(
    input: &Path,
    expected_commit: &str,
    pins: &RepoPins,
    expected_sha256: Option<&str>,
    expected_run_id: Option<&str>,
) -> StructureCheck {
    match inspect_receipt_core(
        input,
        expected_commit,
        pins,
        expected_sha256,
        expected_run_id,
        false,
    ) {
        InspectionOutcome::Passed { sha256, run, .. } => StructureCheck::valid(sha256, &run.run_id),
        InspectionOutcome::Failed { sha256, detail } => StructureCheck::fail(detail, sha256),
        InspectionOutcome::Blocked(detail) => StructureCheck::blocked(detail),
    }
}
