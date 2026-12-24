//! The four release cells beside the architecture sweep: driver-580 controls on H200,
//! isolation across two L40S, Compute Sanitizer and the 210-trial ODAQ replay on L40S.
//! A submitted record is always judged. The full sweep also requires all four.
//!
//! Each reader needs a reviewed observer, named by the SHA-256 of its script. Without
//! one the cell is BLOCKED, whatever the record says.
use super::super::gpu_loader;
use super::{Blocked, Check, Coverage, Failed, Index, Path, Value, digest, quiet};
use serde::Deserialize;
use std::cmp::Ordering;
use verifyzimtohrli::json::{parse_record, parse_unique_str, record_from_value};
use verifyzimtohrli::odaq::{Manifest, valid_distance, validate_manifest};

#[allow(dead_code)] // Its own program also runs the worker on a CUDA machine.
#[path = "../../src/bin/cuda_sanitizer.rs"]
mod sanitizer;

#[allow(dead_code)] // The ODAQ program also restores blind predictions.
#[path = "../odaq_calls.rs"]
mod odaq_calls;

pub(super) struct Reviewed<'a> {
    sanitizer: Option<&'a str>,
    driver_580: Option<&'a str>,
    isolation: Option<&'a str>,
    odaq: Option<&'a str>,
    /// The frozen decoded study, from `docs/odaq.md`.
    odaq_manifest: &'a str,
    /// Google's predictions for that study, which the candidate's worker must not supply.
    odaq_google: Option<&'a str>,
}

/// Only the sanitizer worker exists so far, `tools/cuda_audit.py` at torchzimtohrli
/// `e4e1283fb62617f704f12e3b3a2ed4f7867200e9`.
pub(super) const REVIEWED: Reviewed<'static> = Reviewed {
    sanitizer: Some("a4251050b92cf9dc66751408dab91af1a949f1710ba7f7a8516b8bf9cf7fad27"),
    driver_580: None,
    isolation: None,
    odaq: None,
    odaq_manifest: "42ad571d4e6d04da2bc067e900d860efbe989fd999d06a306703d695ffc5ab6d",
    odaq_google: None,
};

const DRIVER_580: &str = "H200.driver-580.json";
const ISOLATION: &str = "L40S-x2.isolation.json";
const SANITIZER: &str = "L40S.sanitizer.log";
const ODAQ: &str = "L40S.odaq.json";
const ODAQ_FILES: [&str; 4] = [
    "odaq-manifest.json",
    "odaq-google.json",
    "odaq-torch.json",
    "odaq-calls.json",
];
/// The channel and stereo RMS allowance in `docs/budgets.md`.
const ODAQ_LIMIT: f64 = 1.0 / 16_777_216.0;

/// Count the release-cell attachments, so that the index admits no other names.
pub(super) fn attachments(index: &Index) -> usize {
    [DRIVER_580, ISOLATION, SANITIZER, ODAQ]
        .iter()
        .chain(&ODAQ_FILES)
        .filter(|name| index.files.contains_key(**name))
        .count()
}

struct Submission<'a> {
    dir: &'a Path,
    index: &'a Index,
    policy: &'a Coverage,
    /// Whether the wheel ships the gradient kernels.
    gradients: bool,
}

/// Judge every submitted cell. An observed failure outranks missing evidence.
pub(super) fn check(
    dir: &Path,
    index: &Index,
    gradients: bool,
    full: bool,
    reviewed: &Reviewed,
    coverage: &mut Coverage,
) -> Check<()> {
    let submission = Submission {
        dir,
        index,
        policy: coverage,
        gradients,
    };
    let has = |name: &str| index.files.contains_key(name);
    let mut results = Vec::new();
    let mut absent = Vec::new();
    let mut warnings = Vec::new();
    if has(DRIVER_580) {
        results.push(submission.driver_580(reviewed).map(|w| warnings.extend(w)));
    } else {
        absent.push("H200 driver-580 controls");
    }
    if has(ISOLATION) {
        results.push(submission.isolation(reviewed));
    } else {
        absent.push("two-L40S device isolation");
    }
    if has(SANITIZER) {
        results.push(submission.sanitizer(reviewed));
    } else {
        absent.push("L40S sanitizer");
    }
    if has(ODAQ) || ODAQ_FILES.iter().any(|name| has(name)) {
        results.push(submission.odaq(reviewed));
    } else {
        absent.push("L40S 210-trial ODAQ");
    }
    coverage.warnings.extend(warnings);
    let mut blocked = None;
    for result in results {
        match result {
            Err(Failed(reason)) => return Err(Failed(reason)),
            Err(Blocked(reason)) => blocked = blocked.or(Some(reason)),
            Ok(()) => {}
        }
    }
    if let Some(reason) = blocked {
        return Err(Blocked(reason));
    }
    if full && !absent.is_empty() {
        return Err(Blocked(format!(
            "missing release cells: {}",
            absent.join(", ")
        )));
    }
    Ok(())
}

/// Whether the sanitizer worker itself reported a failed section or audit.
fn reports_failure(log: &str) -> bool {
    log.lines()
        .filter_map(|line| {
            line.strip_prefix("CUDA_AUDIT_SECTION ")
                .or_else(|| line.strip_prefix("CUDA_AUDIT_SUMMARY "))
        })
        .any(|raw| parse_unique_str(raw).is_ok_and(|row| row["ok"] == false))
}

fn record<T: serde::de::DeserializeOwned>(value: Value, cell: &str) -> Check<T> {
    record_from_value(value).map_err(|e| Blocked(format!("{cell} record: {e}")))
}

fn observer<'a>(pin: Option<&'a str>, cell: &str) -> Check<&'a str> {
    pin.ok_or_else(|| Blocked(format!("no reviewed observer for the {cell} cell")))
}

fn require(holds: bool, problem: impl FnOnce() -> super::Problem) -> Check<()> {
    if holds { Ok(()) } else { Err(problem()) }
}

/// A dotted release such as `580.95.05`, as `nvidia-smi` prints the driver package.
fn package_major(package: &str) -> Option<u32> {
    let parts: Vec<_> = package.split('.').map(str::parse::<u32>).collect();
    match parts.as_slice() {
        [Ok(major), _, ..] if parts.iter().all(Result::is_ok) => Some(*major),
        _ => None,
    }
}

impl Submission<'_> {
    fn json(&self, name: &str) -> Check<Value> {
        self.index.attachment(self.dir, name)
    }

    fn identity(&self, cell: &str, schema: [&str; 2], observer: [&str; 2], wheel: &str) -> Check<()> {
        require(schema[0] == schema[1] && observer[0] == observer[1], || {
            Blocked(format!("{cell} observer or schema changed"))
        })?;
        require(wheel == self.index.wheel_sha256, || {
            Blocked(format!("{cell} record names another wheel"))
        })
    }

    /// Require the matrix device. Return a warning for a declared substitution.
    fn device(&self, sku: &str, name: &str, cc: [u16; 2]) -> Check<Option<String>> {
        let cell = self
            .policy
            .policy
            .cells
            .iter()
            .find(|c| c.sku == sku)
            .ok_or_else(|| Blocked(format!("unknown requested cell {sku}")))?;
        let substitute = cell.substitutes.iter().any(|n| n == name);
        require(
            (substitute || cell.names.iter().any(|n| n == name))
                && cell.cc == format!("{}.{}", cc[0], cc[1]),
            || Failed(format!("unexpected device {name} {cc:?} for {sku}")),
        )?;
        Ok(substitute.then(|| format!("{name} substituted for {sku}")))
    }

    /// The host runs a 580 driver, older than the NVRTC it loads. The native binaries
    /// must work, PTX must be refused, and the gate must fall back to eager.
    fn driver_580(&self, reviewed: &Reviewed) -> Check<Option<String>> {
        const CELL: &str = "driver-580";

        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Record {
            schema: String,
            observer_sha256: String,
            wheel_sha256: String,
            driver_package: String,
            /// The architecture sweep's loader record with its quiet-band scores.
            native: Value,
            forced_ptx: ForcedPtx,
            gate_fallback: Fallback,
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct ForcedPtx {
            artifact_format: String,
            loaded: bool,
            error: String,
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fallback {
            fused_available: bool,
            completed_fused_launches: u32,
            warning: String,
            auto: quiet::Distances,
        }

        let raw = self.json(DRIVER_580)?;
        let pin = observer(reviewed.driver_580, CELL)?;
        let r: Record = record(raw, CELL)?;
        self.identity(
            CELL,
            [&r.schema, "torchzimtohrli-gpu-driver-580-v1"],
            [&r.observer_sha256, pin],
            &r.wheel_sha256,
        )?;
        let mut native = r.native;
        let scores = native
            .as_object_mut()
            .and_then(|map| map.remove("quiet_bands"))
            .ok_or_else(|| Blocked(format!("missing {CELL} quiet-band scores")))?;
        quiet::check(scores, CELL)?;
        match gpu_loader::verify(native.clone(), &self.index.wheel_sha256) {
            Ok(super::super::Status::Pass) => {}
            Ok(super::super::Status::Fail) => {
                return Err(Failed(format!("{CELL} GPU loader check failed")));
            }
            _ => return Err(Blocked(format!("invalid {CELL} GPU loader evidence"))),
        }
        require(
            native["modules"]
                .as_array()
                .is_some_and(|m| m.iter().all(|m| m["artifact_format"] == "cubin")),
            || Failed(format!("{CELL} missing native binary")),
        )?;
        // The loader reader checked these types.
        let version = |key: &str| -> Check<[u16; 2]> {
            Deserialize::deserialize(&native[key])
                .map_err(|_| Blocked(format!("{CELL} {key} is not a version")))
        };
        let warning = self.device(
            "H200",
            native["gpu_name"].as_str().unwrap_or_default(),
            version("compute_capability")?,
        )?;
        let (api, nvrtc) = (version("driver_version")?, version("nvrtc_version")?);
        require(
            package_major(&r.driver_package) == Some(580) && api == [13, 0],
            || {
                Failed(format!(
                    "{CELL} ran on driver {} (API {api:?})",
                    r.driver_package
                ))
            },
        )?;
        require(nvrtc[0] == api[0] && nvrtc > api, || {
            Failed(format!("{CELL} NVRTC {nvrtc:?} is not newer than the driver"))
        })?;
        let ptx = r.forced_ptx;
        require(
            ptx.artifact_format == "ptx"
                && !ptx.loaded
                && ptx.error.contains("CUDA_ERROR_UNSUPPORTED_PTX_VERSION"),
            || Failed(format!("{CELL} forced PTX was not refused")),
        )?;
        let fallback = r.gate_fallback;
        let reason = format!(
            "CUDA driver version 13.0 is older than NVRTC {}.{} and cannot JIT-compile PTX",
            nvrtc[0], nvrtc[1]
        );
        require(
            !fallback.fused_available
                && fallback.completed_fused_launches == 0
                && fallback.warning.contains(&reason),
            || Failed(format!("{CELL} PTX gate did not fall back")),
        )?;
        quiet::check_rows("driver-580 fallback", "auto", &fallback.auto)?;
        Ok(warning)
    }

    /// Each of two L40S runs every kernel on itself while the other is current.
    fn isolation(&self, reviewed: &Reviewed) -> Check<()> {
        const CELL: &str = "isolation";

        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Record {
            schema: String,
            observer_sha256: String,
            wheel_sha256: String,
            driver_package: String,
            gpus: Vec<Gpu>,
            runs: Vec<Run>,
            mixed_device: Mixed,
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Gpu {
            index: u32,
            name: String,
            compute_capability: [u16; 2],
            uuid: String,
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Run {
            device: u32,
            ambient_before: u32,
            ambient_after: u32,
            stream: u32,
            default_stream: u32,
            /// Every kernel CUPTI saw on either device.
            kernels: Vec<Kernel>,
            distances: quiet::Distances,
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Kernel {
            name: String,
            device: u32,
            stream: u32,
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Mixed {
            error: String,
            kernel_launches: u32,
        }

        let raw = self.json(ISOLATION)?;
        let pin = observer(reviewed.isolation, CELL)?;
        let r: Record = record(raw, CELL)?;
        self.identity(
            CELL,
            [&r.schema, "torchzimtohrli-gpu-isolation-v1"],
            [&r.observer_sha256, pin],
            &r.wheel_sha256,
        )?;
        require(package_major(&r.driver_package).is_some(), || {
            Blocked(format!("{CELL} driver package is not identified"))
        })?;
        let [first, second] = r.gpus.as_slice() else {
            return Err(Failed(format!("{CELL} needs exactly two devices")));
        };
        for (i, gpu) in (0..).zip([first, second]) {
            self.device("L40S", &gpu.name, gpu.compute_capability)?;
            require(gpu.index == i && gpu.uuid.starts_with("GPU-"), || {
                Blocked(format!("{CELL} device {i} is not identified"))
            })?;
        }
        require(first.uuid != second.uuid, || {
            Failed(format!("{CELL} counted one device twice"))
        })?;
        let [zero, one] = r.runs.as_slice() else {
            return Err(Blocked(format!("{CELL} needs one run per device")));
        };
        let mut expected = vec!["bank", "fir", "resonate", "walk"];
        if self.gradients {
            expected.extend(["bank_adjoint", "resonate_adjoint"]);
        }
        expected.sort_unstable();
        for (device, run) in (0..).zip([zero, one]) {
            require(run.device == device, || {
                Blocked(format!("{CELL} needs one run per device"))
            })?;
            require(
                run.ambient_before == 1 - device && run.ambient_after == run.ambient_before,
                || Failed(format!("{CELL} cuda:{device} run moved the current device")),
            )?;
            require(run.stream != run.default_stream, || {
                Blocked(format!("{CELL} cuda:{device} used the default stream"))
            })?;
            require(
                run.kernels
                    .iter()
                    .all(|k| k.device == device && k.stream == run.stream),
                || Failed(format!("{CELL} a cuda:{device} kernel ran elsewhere")),
            )?;
            let mut names: Vec<_> = run.kernels.iter().map(|k| k.name.as_str()).collect();
            names.sort_unstable();
            names.dedup();
            require(names == expected, || {
                Failed(format!("{CELL} cuda:{device} ran {names:?}"))
            })?;
            quiet::check_rows("isolation", "cuda_fused", &run.distances)?;
        }
        require(zero.distances == one.distances, || {
            Failed(format!("{CELL} the two devices disagree"))
        })?;
        require(
            r.mixed_device.kernel_launches == 0 && r.mixed_device.error.contains("same device"),
            || Failed(format!("{CELL} mixed devices were not refused before launch")),
        )
    }

    /// The raw worker rows, read by the same rules as `cuda_sanitizer replay`.
    fn sanitizer(&self, reviewed: &Reviewed) -> Check<()> {
        let bytes = self.index.bytes(self.dir, SANITIZER)?;
        let pin = observer(reviewed.sanitizer, "sanitizer")?;
        let text = std::str::from_utf8(&bytes)
            .map_err(|_| Blocked("sanitizer log is not text".into()))?;
        let receipt = sanitizer::evaluate(text, "sweep", &self.index.wheel_sha256, pin).map_err(
            |reason| {
                let reason = format!("L40S sanitizer: {reason}");
                // The worker's own verdict tells a failed audit from a broken capture.
                if reports_failure(text) {
                    Failed(reason)
                } else {
                    Blocked(reason)
                }
            },
        )?;
        let env = &receipt["environment"];
        let cc: [u16; 2] = Deserialize::deserialize(&env["capability"])
            .map_err(|_| Blocked("sanitizer capability is not a version".into()))?;
        self.device("L40S", env["gpu"].as_str().unwrap_or_default(), cc)?;
        Ok(())
    }

    /// All 210 trials on one L40S, within the registered allowance of Google and with
    /// the same order and ties.
    fn odaq(&self, reviewed: &Reviewed) -> Check<()> {
        const CELL: &str = "ODAQ";

        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Record {
            schema: String,
            observer_sha256: String,
            wheel_sha256: String,
            gpu_name: String,
            compute_capability: [u16; 2],
            driver_package: String,
            manifest_sha256: String,
            predictions_sha256: String,
            calls_sha256: String,
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Scores {
            version: String,
            manifest_sha256: String,
            profile: String,
            device: Option<String>,
            rows: Vec<Row>,
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Row {
            id: String,
            distances: [f64; 2],
        }

        let raw = self.json(ODAQ)?;
        let [manifest, google, torch, calls] =
            ODAQ_FILES.map(|name| self.index.bytes(self.dir, name));
        let (manifest, google, torch, calls) = (manifest?, google?, torch?, calls?);
        let pin = observer(reviewed.odaq, CELL)?;
        let google_pin = reviewed
            .odaq_google
            .ok_or_else(|| Blocked(format!("no reviewed Google predictions for {CELL}")))?;
        let r: Record = record(raw, CELL)?;
        self.identity(
            CELL,
            [&r.schema, "torchzimtohrli-gpu-odaq-v1"],
            [&r.observer_sha256, pin],
            &r.wheel_sha256,
        )?;
        let manifest_sha256 = digest(&manifest);
        require(
            manifest_sha256 == reviewed.odaq_manifest
                && r.manifest_sha256 == manifest_sha256
                && digest(&google) == google_pin,
            || Blocked(format!("{CELL} study or Google predictions changed")),
        )?;
        require(
            r.predictions_sha256 == digest(&torch) && r.calls_sha256 == digest(&calls),
            || Blocked(format!("{CELL} record names other predictions or calls")),
        )?;
        require(package_major(&r.driver_package).is_some(), || {
            Blocked(format!("{CELL} driver package is not identified"))
        })?;
        self.device("L40S", &r.gpu_name, r.compute_capability)?;
        // Every trial, its input digests, the batch shapes and each returned word.
        odaq_calls::verify(&manifest, &torch, &calls)
            .map_err(|e| Blocked(format!("{CELL}: {e}")))?;
        let study: Manifest = parse_record(&manifest)
            .map_err(|_| Blocked(format!("invalid {CELL} manifest")))?;
        validate_manifest(&study).map_err(|e| Blocked(format!("{CELL} manifest: {e}")))?;
        let scores = |bytes: &[u8]| {
            parse_record::<Scores>(bytes)
                .map_err(|_| Blocked(format!("invalid {CELL} predictions")))
        };
        let (google, torch) = (scores(&google)?, scores(&torch)?);
        require(torch.device.as_deref() == Some("cuda"), || {
            Failed(format!("{CELL} did not run on CUDA"))
        })?;
        require(
            google.version == study.version
                && google.manifest_sha256 == manifest_sha256
                && google.profile == "google"
                && google.device.as_deref().is_none_or(|d| d == "cpu")
                && google.rows.len() == study.pairs.len()
                && google.rows.iter().zip(&study.pairs).all(|(row, pair)| {
                    row.id == pair.id
                        && row.distances.iter().all(|&d| valid_distance(d, true))
                }),
            || Blocked(format!("wrong {CELL} Google predictions")),
        )?;
        let rms = |[a, b]: [f64; 2]| ((a * a + b * b) / 2.0).sqrt();
        let mut pairs = Vec::new();
        for (g, t) in google.rows.iter().zip(&torch.rows) {
            let (x, y) = (rms(g.distances), rms(t.distances));
            let channels = g.distances.iter().zip(&t.distances);
            require(
                channels
                    .chain([(&x, &y)])
                    .all(|(g, t)| (g - t).abs() <= ODAQ_LIMIT),
                || Failed(format!("{CELL} differs from Google beyond 2^-24")),
            )?;
            pairs.push((x, y));
        }
        // Equal order between neighbors in Google's order gives it for every pair.
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        let order = |a: f64, b: f64| a.partial_cmp(&b).unwrap_or(Ordering::Less);
        require(
            pairs
                .windows(2)
                .all(|w| order(w[0].0, w[1].0) == order(w[0].1, w[1].1)),
            || Failed(format!("{CELL} changed the order or ties of the trials")),
        )
    }
}

#[cfg(test)]
#[path = "release_cells/tests.rs"]
mod tests;
