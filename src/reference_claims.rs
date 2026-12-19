//! Permanent Google C++ reference characterization claims, pin-keyed summary
//! gate, runtime FMA-contraction canary, and subprocess safety guards.

use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;
use std::process::{Command, ExitStatus, Output, Stdio};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::thread;
use std::time::{Duration, Instant};

/// Default per-stream capture limit (8 MiB) for `run_guarded`.
pub const DEFAULT_GUARDED_MAX_OUTPUT_BYTES: usize = 8 * 1024 * 1024;

/// Expected schema identifier for the pin-keyed reference characterization summary.
pub const SUMMARY_SCHEMA: &str = "reference-characterization-summary-v1";

/// Binary32 bit pattern of `2^-24` (`5.960464477539063e-8_f32`), the exact
/// nonzero result of `fmaf(1 + 2^-12, 1 + 2^-12, -(1 + 2^-11))`.
pub const FMA_CANARY_CONTRACTED_BITS: u32 = 0x3380_0000;

/// Binary32 bit pattern of `+0.0_f32`, the exact uncontracted result of
/// `(1 + 2^-12) * (1 + 2^-12) + (-(1 + 2^-11))` under `-ffp-contract=off`.
pub const FMA_CANARY_UNCONTRACTED_BITS: u32 = 0x0000_0000;

#[derive(Debug, Deserialize)]
struct ReferencePins {
    image: String,
    cxxflags: String,
    downloads: PinDownloads,
}

#[derive(Debug, Deserialize)]
struct PinDownloads {
    google: PinArchive,
    highway: PinArchive,
}

#[derive(Debug, Deserialize)]
struct PinArchive {
    sha256: String,
}

const VERIFY_ISSUES_PREFIX: &str = "https://github.com/turian/verifyzimtohrli/issues/";
const TORCH_ISSUES_PREFIX: &str = "https://github.com/turian/torchzimtohrli/issues/";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CharacterizationSummary {
    pub schema: String,
    pub pins_sha256: String,
    pub image: String,
    pub cxxflags: String,
    pub google_archive_sha256: String,
    pub highway_archive_sha256: String,
    pub source_issue: String,
    pub pin_bump_lanes_issue: String,
    pub lanes: ReferenceLanes,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReferenceLanes {
    pub cross_isa_and_fma: CrossIsaLane,
    pub sanitizer_fuzz: SanitizerFuzzLane,
    pub stochastic_rounding: StochasticRoundingLane,
    pub numerical_stability_sanitizer: NsanLane,
    pub bidirectional_torch_mirror: TorchMirrorLane,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CrossIsaLane {
    pub status: String,
    pub evidence: String,
    pub baseline: String,
    pub verified_targets: Vec<String>,
    pub expected_compile_fail_targets: Vec<String>,
    pub identical_pair_zero_count: usize,
    pub identical_pair_total: usize,
    pub sse2_to_sse4_divergence_count: usize,
    pub max_finite_step_ulp_of_one: u32,
    pub silence_cancellation_quantum_bits: String,
    pub fma_only_divergence_counts: BTreeMap<String, usize>,
    pub fpe_traps_on_remaining_finite_pairs: usize,
    pub finite_pairs_without_traps: usize,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SanitizerFuzzLane {
    pub status: String,
    pub evidence: String,
    pub compiler: String,
    pub single_target_compile_seconds: f64,
    pub planted_controls_caught: usize,
    pub planted_controls_total: usize,
    pub guarded_domain_executions: usize,
    pub guarded_domain_crashes: usize,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StochasticRoundingLane {
    pub status: String,
    pub evidence: String,
    pub tool: String,
    pub backend: String,
    pub planted_controls_passed: bool,
    pub highway_sse2_ops_matched_emu128_within_pct: f64,
    pub silence_zero_max_distance_bits: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NsanLane {
    pub status: String,
    pub evidence: String,
    pub host: String,
    pub compiler: String,
    pub compile_seconds: f64,
    pub planted_controls_caught: usize,
    pub planted_controls_total: usize,
    pub invalid_shadow_loads: usize,
    pub bit_exact_cases: usize,
    pub bit_exact_total: usize,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TorchMirrorLane {
    pub status: String,
    pub evidence: String,
    pub gpu_receipt: String,
    pub modal_app: String,
    pub modal_function: String,
    pub torchzimtohrli_commit: String,
    pub devices: Vec<String>,
    pub backends: Vec<String>,
    pub cases_total: usize,
    pub cpu_cases: usize,
    pub cuda_cases: usize,
    pub public_cases_rejected_or_bounded: bool,
    pub public_hangs_or_ooms: usize,
    pub public_unexpected_nans: usize,
}

fn is_lower_hex(value: &str, width: usize) -> bool {
    value.len() == width
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn is_github_issue_url(value: &str, repo_issues_prefix: &str) -> bool {
    let Some(rest) = value.strip_prefix(repo_issues_prefix) else {
        return false;
    };
    !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit())
}

fn is_github_comment_url(value: &str, repo_issues_prefix: &str) -> bool {
    let Some(rest) = value.strip_prefix(repo_issues_prefix) else {
        return false;
    };
    let Some((issue_num, comment_id)) = rest.split_once("#issuecomment-") else {
        return false;
    };
    !issue_num.is_empty()
        && issue_num.bytes().all(|b| b.is_ascii_digit())
        && !comment_id.is_empty()
        && comment_id.bytes().all(|b| b.is_ascii_digit())
}

/// Validate that the committed characterization summary matches the exact bytes
/// and key build pins of `adapters/reference/pins.json`, and that every recorded
/// public characterization lane carries a passing result backed by durable
/// GitHub evidence URLs.
pub fn check_pin_summary(
    pins_bytes: &[u8],
    summary_bytes: &[u8],
) -> Result<CharacterizationSummary, &'static str> {
    let pins: ReferencePins = serde_json::from_slice(pins_bytes).map_err(|_| "invalid pins.json")?;
    let summary: CharacterizationSummary =
        serde_json::from_slice(summary_bytes).map_err(|_| "invalid characterization summary")?;

    if summary.schema != SUMMARY_SCHEMA {
        return Err("unexpected characterization summary schema");
    }
    if !is_lower_hex(&summary.pins_sha256, 64)
        || !is_lower_hex(&summary.google_archive_sha256, 64)
        || !is_lower_hex(&summary.highway_archive_sha256, 64)
    {
        return Err("summary digest must be 64-character lowercase hex");
    }
    if !is_github_issue_url(&summary.source_issue, VERIFY_ISSUES_PREFIX)
        || !is_github_issue_url(&summary.pin_bump_lanes_issue, VERIFY_ISSUES_PREFIX)
    {
        return Err("summary issue link must be a GitHub issue URL");
    }

    let actual_pins_sha = format!("{:x}", Sha256::digest(pins_bytes));
    if summary.pins_sha256 != actual_pins_sha {
        return Err(
            "pins.json SHA-256 mismatch: re-run pin-bump reference lanes and update summary",
        );
    }
    if summary.image != pins.image
        || summary.cxxflags != pins.cxxflags
        || summary.google_archive_sha256 != pins.downloads.google.sha256
        || summary.highway_archive_sha256 != pins.downloads.highway.sha256
    {
        return Err("summary pin metadata disagrees with adapters/reference/pins.json");
    }

    let flags: Vec<&str> = pins.cxxflags.split_ascii_whitespace().collect();
    for required in ["-ffp-contract=off", "-march=x86-64", "-DHWY_COMPILE_ONLY_STATIC"] {
        if !flags.contains(&required) {
            return Err("pins.json cxxflags missing required static SSE2 / no-FMA flag");
        }
    }

    let cross = &summary.lanes.cross_isa_and_fma;
    if !is_github_comment_url(&cross.evidence, VERIFY_ISSUES_PREFIX) {
        return Err("characterization lane missing valid GitHub evidence comment URL");
    }
    if cross.status != "passed"
        || cross.baseline != "gcc_SSE2_fma-off"
        || !cross.verified_targets.iter().any(|t| t == "SSE2")
        || cross.identical_pair_zero_count != cross.identical_pair_total
        || cross.identical_pair_total == 0
        || cross.sse2_to_sse4_divergence_count != 0
        || cross.silence_cancellation_quantum_bits != "33800000"
        || cross.fpe_traps_on_remaining_finite_pairs != 0
        || cross.finite_pairs_without_traps == 0
    {
        return Err("cross-ISA / FMA characterization lane did not pass");
    }

    let fuzz = &summary.lanes.sanitizer_fuzz;
    if !is_github_comment_url(&fuzz.evidence, VERIFY_ISSUES_PREFIX) {
        return Err("characterization lane missing valid GitHub evidence comment URL");
    }
    if fuzz.status != "passed"
        || !fuzz.single_target_compile_seconds.is_finite()
        || fuzz.single_target_compile_seconds <= 0.0
        || fuzz.planted_controls_caught != fuzz.planted_controls_total
        || fuzz.planted_controls_total == 0
        || fuzz.guarded_domain_executions == 0
        || fuzz.guarded_domain_crashes != 0
    {
        return Err("sanitizer fuzz characterization lane did not pass");
    }

    let sr = &summary.lanes.stochastic_rounding;
    if !is_github_comment_url(&sr.evidence, VERIFY_ISSUES_PREFIX) {
        return Err("characterization lane missing valid GitHub evidence comment URL");
    }
    if sr.status != "passed"
        || !sr.planted_controls_passed
        || !sr.highway_sse2_ops_matched_emu128_within_pct.is_finite()
        || sr.highway_sse2_ops_matched_emu128_within_pct < 0.0
        || sr.silence_zero_max_distance_bits != "33800000"
    {
        return Err("stochastic rounding characterization lane did not pass");
    }

    let nsan = &summary.lanes.numerical_stability_sanitizer;
    if !is_github_comment_url(&nsan.evidence, VERIFY_ISSUES_PREFIX) {
        return Err("characterization lane missing valid GitHub evidence comment URL");
    }
    if nsan.status != "passed"
        || !nsan.compile_seconds.is_finite()
        || nsan.compile_seconds <= 0.0
        || nsan.planted_controls_caught != nsan.planted_controls_total
        || nsan.planted_controls_total == 0
        || nsan.invalid_shadow_loads != 0
        || nsan.bit_exact_cases != nsan.bit_exact_total
        || nsan.bit_exact_total == 0
    {
        return Err("numerical stability sanitizer lane did not pass");
    }

    let mirror = &summary.lanes.bidirectional_torch_mirror;
    if !is_github_comment_url(&mirror.evidence, VERIFY_ISSUES_PREFIX) {
        return Err("characterization lane missing valid GitHub evidence comment URL");
    }
    if !is_github_comment_url(&mirror.gpu_receipt, TORCH_ISSUES_PREFIX) {
        return Err("bidirectional torchzimtohrli mirror lane missing valid GPU receipt URL");
    }
    if mirror.status != "passed"
        || !mirror.modal_app.starts_with("ap-")
        || mirror.modal_app.len() <= 3
        || !mirror.modal_function.starts_with("fu-")
        || mirror.modal_function.len() <= 3
        || !is_lower_hex(&mirror.torchzimtohrli_commit, 40)
        || !mirror.devices.iter().any(|d| d == "cpu")
        || !mirror.devices.iter().any(|d| d == "cuda")
        || !mirror.backends.iter().any(|b| b == "torch")
        || !mirror.backends.iter().any(|b| b == "cuda_fused")
        || mirror.cpu_cases == 0
        || mirror.cuda_cases == 0
        || mirror.cpu_cases.checked_add(mirror.cuda_cases) != Some(mirror.cases_total)
        || !mirror.public_cases_rejected_or_bounded
        || mirror.public_hangs_or_ooms != 0
        || mirror.public_unexpected_nans != 0
    {
        return Err("bidirectional torchzimtohrli mirror lane did not pass");
    }

    Ok(summary)
}

/// Evaluate the runtime FMA-contraction canary operands:
/// `a = b = 1 + 2^-12`, `c = -(1 + 2^-11)`.
///
/// Returns `(uncontracted, contracted_fma)` where uncontracted `(a * b) + c`
/// rounds `a * b` to `1 + 2^-11` and yields exact `0.0_f32` (`0x00000000`),
/// while fused `a.mul_add(b, c)` retains the exact `2^-24` tail (`0x33800000`).
pub fn evaluate_fma_canary() -> (f32, f32) {
    let a = std::hint::black_box(1.0_f32 + 2.0_f32.powi(-12));
    let b = std::hint::black_box(1.0_f32 + 2.0_f32.powi(-12));
    let c = std::hint::black_box(-(1.0_f32 + 2.0_f32.powi(-11)));
    let product = std::hint::black_box(a * b);
    let uncontracted = std::hint::black_box(product + c);
    let contracted = std::hint::black_box(a.mul_add(b, c));
    (uncontracted, contracted)
}

/// Public FFI precondition guard for normalized 48 kHz mono waveforms passed to
/// the uninstrumented Google C++ reference.
pub fn validate_reference_waveform(samples: &[f32]) -> Result<(), &'static str> {
    if samples.is_empty() {
        return Err("reference waveform must be nonempty");
    }
    for &sample in samples {
        if !sample.is_finite() {
            return Err("reference waveform must contain only finite binary32 samples");
        }
        if sample.abs() > 1.0 {
            return Err("reference waveform samples must lie in [-1, 1]");
        }
    }
    Ok(())
}

/// Public FFI precondition guard for a reference waveform pair and sample rate.
pub fn validate_reference_pair(
    reference: &[f32],
    estimate: &[f32],
    sample_rate_hz: i64,
) -> Result<(), &'static str> {
    if sample_rate_hz != 48_000 {
        return Err("reference sample rate must be 48000 Hz");
    }
    validate_reference_waveform(reference)?;
    validate_reference_waveform(estimate)?;
    Ok(())
}

/// Outcome of running a child process under a virtual address-space cap
/// (`RLIMIT_AS`), wall-clock timeout, and bounded stdout/stderr capture.
#[derive(Debug)]
pub enum GuardedOutcome {
    Exited(Output),
    TimedOut,
    OutputLimitExceeded {
        stream: &'static str,
        stdout: Vec<u8>,
        stderr: Vec<u8>,
        limit_bytes: usize,
    },
}

struct FlagOnDrop(Arc<AtomicBool>);

impl Drop for FlagOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

fn drain_bounded_pipe<R: Read>(
    mut reader: R,
    max_bytes: usize,
    exceeded: Arc<AtomicBool>,
    done: Arc<AtomicBool>,
) -> Result<(Vec<u8>, bool), &'static str> {
    let _done_guard = FlagOnDrop(done);
    let mut buf = Vec::new();
    let mut chunk = [0_u8; 8192];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => return Ok((buf, false)),
            Ok(n) => {
                let remaining = max_bytes.saturating_sub(buf.len());
                if n <= remaining {
                    buf.extend_from_slice(&chunk[..n]);
                } else {
                    buf.extend_from_slice(&chunk[..remaining]);
                    exceeded.store(true, Ordering::Release);
                    return Ok((buf, true));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return Err("failed to read guarded subprocess output"),
        }
    }
}

fn wait_for_readers_briefly(
    stdout_done: &AtomicBool,
    stderr_done: &AtomicBool,
    grace: Duration,
) {
    let end = Instant::now() + grace;
    while !(stdout_done.load(Ordering::Acquire) && stderr_done.load(Ordering::Acquire)) {
        if Instant::now() >= end {
            break;
        }
        thread::sleep(Duration::from_millis(2));
    }
}

/// Run an uninstrumented subprocess with a wall-clock timeout, bounded concurrent
/// stdout/stderr capture (`DEFAULT_GUARDED_MAX_OUTPUT_BYTES` per stream), and (on Linux)
/// a `prlimit --as=<bytes>` address-space cap, without `unsafe` code.
pub fn run_guarded(
    program: &Path,
    args: &[&str],
    envs: &[(&str, &str)],
    max_address_space_bytes: u64,
    timeout: Duration,
) -> Result<GuardedOutcome, &'static str> {
    run_guarded_with_output_limit(
        program,
        args,
        envs,
        max_address_space_bytes,
        timeout,
        DEFAULT_GUARDED_MAX_OUTPUT_BYTES,
    )
}

/// Run an uninstrumented subprocess with a wall-clock timeout, an explicit per-stream
/// stdout/stderr byte cap drained concurrently under a single shared deadline, and
/// (on Linux) a `prlimit --as=<bytes>` address-space cap, without `unsafe` code.
pub fn run_guarded_with_output_limit(
    program: &Path,
    args: &[&str],
    envs: &[(&str, &str)],
    max_address_space_bytes: u64,
    timeout: Duration,
    max_output_bytes: usize,
) -> Result<GuardedOutcome, &'static str> {
    if max_address_space_bytes == 0 || timeout.is_zero() || max_output_bytes == 0 {
        return Err("guard limits must be positive");
    }
    let mut cmd = if cfg!(target_os = "linux") {
        let mut wrapped = Command::new("prlimit");
        wrapped
            .arg(format!("--as={max_address_space_bytes}"))
            .arg("--")
            .arg(program)
            .args(args);
        wrapped
    } else {
        let mut direct = Command::new(program);
        direct.args(args);
        direct
    };
    for &(key, value) in envs {
        cmd.env(key, value);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(|_| "failed to spawn guarded subprocess")?;
    let child_stdout = child
        .stdout
        .take()
        .ok_or("missing guarded subprocess stdout pipe")?;
    let child_stderr = child
        .stderr
        .take()
        .ok_or("missing guarded subprocess stderr pipe")?;

    let stdout_exceeded = Arc::new(AtomicBool::new(false));
    let stderr_exceeded = Arc::new(AtomicBool::new(false));
    let stdout_done = Arc::new(AtomicBool::new(false));
    let stderr_done = Arc::new(AtomicBool::new(false));

    let out_exceeded_bg = Arc::clone(&stdout_exceeded);
    let out_done_bg = Arc::clone(&stdout_done);
    let stdout_handle = thread::spawn(move || {
        drain_bounded_pipe(child_stdout, max_output_bytes, out_exceeded_bg, out_done_bg)
    });

    let err_exceeded_bg = Arc::clone(&stderr_exceeded);
    let err_done_bg = Arc::clone(&stderr_done);
    let stderr_handle = thread::spawn(move || {
        drain_bounded_pipe(child_stderr, max_output_bytes, err_exceeded_bg, err_done_bg)
    });

    let deadline = Instant::now() + timeout;
    let mut exit_status: Option<ExitStatus> = None;

    loop {
        let out_over = stdout_exceeded.load(Ordering::Acquire);
        let err_over = stderr_exceeded.load(Ordering::Acquire);
        if out_over || err_over {
            if exit_status.is_none() {
                let _ = child.kill();
                let _ = child.wait();
            }
            wait_for_readers_briefly(&stdout_done, &stderr_done, Duration::from_millis(100));
            let stdout = if stdout_done.load(Ordering::Acquire) {
                stdout_handle
                    .join()
                    .ok()
                    .and_then(|res| res.ok())
                    .map_or_else(Vec::new, |(b, _)| b)
            } else {
                Vec::new()
            };
            let stderr = if stderr_done.load(Ordering::Acquire) {
                stderr_handle
                    .join()
                    .ok()
                    .and_then(|res| res.ok())
                    .map_or_else(Vec::new, |(b, _)| b)
            } else {
                Vec::new()
            };
            let stream = if out_over { "stdout" } else { "stderr" };
            return Ok(GuardedOutcome::OutputLimitExceeded {
                stream,
                stdout,
                stderr,
                limit_bytes: max_output_bytes,
            });
        }

        if exit_status.is_none() {
            match child.try_wait() {
                Ok(Some(status)) => exit_status = Some(status),
                Ok(None) => {}
                Err(_) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err("failed while polling guarded subprocess");
                }
            }
        }

        if let Some(status) = exit_status
            && stdout_done.load(Ordering::Acquire)
            && stderr_done.load(Ordering::Acquire)
        {
            let (stdout, out_exceeded) = stdout_handle
                .join()
                .map_err(|_| "guarded stdout reader thread panicked")??;
            let (stderr, err_exceeded) = stderr_handle
                .join()
                .map_err(|_| "guarded stderr reader thread panicked")??;
            if out_exceeded || err_exceeded {
                let stream = if out_exceeded { "stdout" } else { "stderr" };
                return Ok(GuardedOutcome::OutputLimitExceeded {
                    stream,
                    stdout,
                    stderr,
                    limit_bytes: max_output_bytes,
                });
            }
            return Ok(GuardedOutcome::Exited(Output {
                status,
                stdout,
                stderr,
            }));
        }

        let now = Instant::now();
        if now >= deadline {
            if exit_status.is_none() {
                let _ = child.kill();
                let _ = child.wait();
            }
            wait_for_readers_briefly(&stdout_done, &stderr_done, Duration::from_millis(50));
            if stdout_done.load(Ordering::Acquire) {
                let _ = stdout_handle.join();
            }
            if stderr_done.load(Ordering::Acquire) {
                let _ = stderr_handle.join();
            }
            return Ok(GuardedOutcome::TimedOut);
        }

        let remaining = deadline.saturating_duration_since(now);
        thread::sleep(remaining.min(Duration::from_millis(2)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn drain_bounded_pipe_accepts_exact_cap_and_flags_single_byte_overage() {
        let exact = vec![b'x'; 64];
        let exceeded = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));
        let (buf, over) = drain_bounded_pipe(
            Cursor::new(&exact),
            64,
            Arc::clone(&exceeded),
            Arc::clone(&done),
        )
        .unwrap();
        assert_eq!(buf, exact);
        assert!(!over);
        assert!(!exceeded.load(Ordering::Acquire));
        assert!(done.load(Ordering::Acquire));

        let over_input = vec![b'y'; 65];
        let exceeded_over = Arc::new(AtomicBool::new(false));
        let done_over = Arc::new(AtomicBool::new(false));
        let (buf_over, over_flag) = drain_bounded_pipe(
            Cursor::new(&over_input),
            64,
            Arc::clone(&exceeded_over),
            Arc::clone(&done_over),
        )
        .unwrap();
        assert_eq!(buf_over.len(), 64);
        assert!(buf_over.iter().all(|&b| b == b'y'));
        assert!(over_flag);
        assert!(exceeded_over.load(Ordering::Acquire));
        assert!(done_over.load(Ordering::Acquire));
    }
}
