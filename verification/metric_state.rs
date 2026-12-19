#![forbid(unsafe_code)]
//! Independent Rust verifier CLI and planted-mistake negative controls for
//! `Zimtohrli.load_state_dict` `float64`/`int64` dtype preservation and atomic
//! rejection of invalid checkpoints.
//!
//! Authority: `torchzimtohrli` `Zimtohrli` metric state contract
//! (<https://github.com/turian/torchzimtohrli/issues/303>, fixed in
//! <https://github.com/turian/torchzimtohrli/pull/305>, tracked in
//! <https://github.com/turian/verifyzimtohrli/issues/336> and
//! <https://github.com/turian/verifyzimtohrli/issues/398>).
//!
//! Reference probe: not applicable, because upstream C++ `google/zimtohrli` has
//! no PyTorch `state_dict` or TorchMetrics serialization interface.

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use verifyzimtohrli::json::parse_unique_str;

const RECIPE_SCHEMA: &str = "metric-state-recipe-v1";
const OBSERVATION_SCHEMA: &str = "metric-state-observation-v1";

const PINNED_VERSION: &str = "0.9.3";
const PINNED_WHEEL_SHA256: &str =
    "534aa7d8aeaeac8fae4766728e0e51cc10c85c2c3c3a1f3fb25385c9690f5a7c";
const PINNED_OBSERVER_SHA256: &str =
    "404b13d752766a28a11bc5b9bd4a663b4a31c7b03c9c4504c99abfab94e6eed7";
const PINNED_INSTALLATION_HELPER_SHA256: &str =
    "37378fab58afa182f42a425715e311781dd1d1f54ebcf235986147abe05658bd";
const PINNED_METRIC_MODULE_SHA256: &str =
    "a044bb952c9cb0d903f17f3bd1e59df09dd489149f8492fce5852e660fa2eeb4";

const WITNESS_A_NAME: &str = "witness_a_narrow_high_sum";
const WITNESS_B_NAME: &str = "witness_b_narrow_update_and_merge";
const WITNESS_C_NAME: &str = "witness_c_nan_and_negative_float_total";

const WITNESS_A_INPUT_F64: f64 = 65500.0;
const WITNESS_A_EXPECTED_WIDENED_F64: f64 = 65504.0;
const WITNESS_A_EXPECTED_BITS_HEX: &str = "40effc0000000000";
const WITNESS_A_EXPECTED_PY_HEX: &str = "0x1.ffc0000000000p+15";
const WITNESS_A_EXPECTED_TOTAL: i64 = 655;

const WITNESS_B_LOADED_F64: f64 = 2048.0;
const WITNESS_B_LOADED_BITS_HEX: &str = "40a0000000000000";
const WITNESS_B_LOADED_TOTAL: i64 = 1000;
const WITNESS_B_EXPECTED_TOTAL_AFTER_UPDATE: i64 = 1001;
const WITNESS_B_SAMPLE_RATE: i64 = 48_000;

const WITNESS_B_REFERENCE: [f32; 8] = [0.25, 0.5, 0.25, -0.25, -0.5, -0.25, 0.125, -0.125];
const WITNESS_B_ESTIMATE: [f32; 8] = [0.25, 0.375, 0.125, -0.125, -0.375, -0.25, 0.0, -0.125];

const WITNESS_C_INITIAL_SUM_F64: f64 = 0.5;
const WITNESS_C_INITIAL_SUM_BITS_HEX: &str = "3fe0000000000000";
const WITNESS_C_INITIAL_TOTAL: i64 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PinPolicy {
    PinnedRelease,
    CandidateFormat,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ProvenanceInput {
    wheel_sha256: Option<String>,
    observer_sha256: Option<String>,
    installation_helper_sha256: Option<String>,
}

#[derive(Clone, Debug)]
struct CheckCliOptions {
    wheel_path: Option<PathBuf>,
    wheel_sha256: Option<String>,
    observer_path: Option<PathBuf>,
    observer_sha256: Option<String>,
    installation_helper_path: Option<PathBuf>,
    installation_sha256: Option<String>,
    pin_policy: PinPolicy,
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|err| format!("read {}: {err}", path.display()))?;
    Ok(sha256_hex(&bytes))
}

fn sha256_f32_le(samples: &[f32]) -> String {
    let mut hasher = Sha256::new();
    for &sample in samples {
        hasher.update(sample.to_le_bytes());
    }
    format!("{:x}", hasher.finalize())
}

fn is_lower_hex_64(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn is_lower_hex_16(value: &str) -> bool {
    value.len() == 16 && value.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Round a positive normal binary64 value in `[1.0, 65504.0]` to IEEE-754 binary16
/// (round-to-nearest-even) and widen back to binary64.
fn round_normal_to_binary16_as_f64(x: f64) -> f64 {
    assert!(x.is_finite() && (1.0..=65504.0).contains(&x));
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let frac = bits & ((1_u64 << 52) - 1);
    let sig53 = (1_u64 << 52) | frac;
    let shift = 42_u32;
    let half = 1_u64 << (shift - 1);
    let mask = (1_u64 << shift) - 1;
    let low = sig53 & mask;
    let mut sig11 = sig53 >> shift;
    if low > half || (low == half && (sig11 & 1) == 1) {
        sig11 += 1;
    }
    let (final_exp, final_frac10) = if sig11 == (1_u64 << 11) {
        (exp + 1, 0_u64)
    } else {
        (exp, sig11 & 0x3ff)
    };
    let f64_bits = (((final_exp + 1023) as u64) << 52) | (final_frac10 << shift);
    f64::from_bits(f64_bits)
}

fn canonical_recipe_json() -> String {
    format!(
        r#"{{"schema":"{RECIPE_SCHEMA}","cases":[{{"name":"{WITNESS_A_NAME}","initial_state":null,"checkpoint":{{"sum_distance":{{"dtype":"float16","value":65500.0}},"total":{{"dtype":"int32","value":655}}}},"update":null,"merge_into_fresh":true}},{{"name":"{WITNESS_B_NAME}","initial_state":null,"checkpoint":{{"sum_distance":{{"dtype":"float16","value":2048.0}},"total":{{"dtype":"int32","value":1000}}}},"update":{{"sample_rate":48000,"reference":[0.25,0.5,0.25,-0.25,-0.5,-0.25,0.125,-0.125],"estimate":[0.25,0.375,0.125,-0.125,-0.375,-0.25,0.0,-0.125]}},"merge_into_fresh":true}},{{"name":"{WITNESS_C_NAME}","initial_state":{{"sum_distance":{{"dtype":"float64","value":0.5}},"total":{{"dtype":"int64","value":1}}}},"checkpoint":{{"sum_distance":{{"dtype":"float16","value":"nan"}},"total":{{"dtype":"float32","value":-1.5}}}},"update":null,"merge_into_fresh":true}}]}}"#
    )
}

fn canonical_recipe_sha256() -> String {
    sha256_hex(canonical_recipe_json().as_bytes())
}

fn parse_check_args(args: &[&str]) -> Result<CheckCliOptions, String> {
    let mut wheel_path: Option<PathBuf> = None;
    let mut wheel_sha256: Option<String> = None;
    let mut observer_path: Option<PathBuf> = None;
    let mut observer_sha256: Option<String> = None;
    let mut installation_helper_path: Option<PathBuf> = None;
    let mut installation_sha256: Option<String> = None;
    let mut allow_candidate_pins = false;

    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--wheel" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err("missing path after --wheel".into());
                };
                if wheel_path.is_some() || wheel_sha256.is_some() {
                    return Err("duplicate --wheel / --wheel-sha256 option".into());
                }
                wheel_path = Some(PathBuf::from(val));
            }
            "--wheel-sha256" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err("missing hex digest after --wheel-sha256".into());
                };
                if wheel_path.is_some() || wheel_sha256.is_some() {
                    return Err("duplicate --wheel / --wheel-sha256 option".into());
                }
                wheel_sha256 = Some((*val).to_owned());
            }
            "--observer" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err("missing path after --observer".into());
                };
                if observer_path.is_some() || observer_sha256.is_some() {
                    return Err("duplicate --observer / --observer-sha256 option".into());
                }
                observer_path = Some(PathBuf::from(val));
            }
            "--observer-sha256" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err("missing hex digest after --observer-sha256".into());
                };
                if observer_path.is_some() || observer_sha256.is_some() {
                    return Err("duplicate --observer / --observer-sha256 option".into());
                }
                observer_sha256 = Some((*val).to_owned());
            }
            "--installation-helper" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err("missing path after --installation-helper".into());
                };
                if installation_helper_path.is_some() || installation_sha256.is_some() {
                    return Err("duplicate --installation-helper / --installation-sha256 option".into());
                }
                installation_helper_path = Some(PathBuf::from(val));
            }
            "--installation-sha256" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err("missing hex digest after --installation-sha256".into());
                };
                if installation_helper_path.is_some() || installation_sha256.is_some() {
                    return Err("duplicate --installation-helper / --installation-sha256 option".into());
                }
                installation_sha256 = Some((*val).to_owned());
            }
            "--allow-candidate-pins" => {
                allow_candidate_pins = true;
            }
            other => {
                return Err(format!(
                    "unsupported check option {other:?}; usage: metric-state-claims check [--wheel <path>|--wheel-sha256 <hex>] [--observer <path>|--observer-sha256 <hex>] [--installation-helper <path>|--installation-sha256 <hex>] [--allow-candidate-pins]"
                ));
            }
        }
        i += 1;
    }

    Ok(CheckCliOptions {
        wheel_path,
        wheel_sha256,
        observer_path,
        observer_sha256,
        installation_helper_path,
        installation_sha256,
        pin_policy: if allow_candidate_pins {
            PinPolicy::CandidateFormat
        } else {
            PinPolicy::PinnedRelease
        },
    })
}

fn discover_installation_helper(observer_path: &Path) -> Option<PathBuf> {
    let parent = observer_path
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    for candidate in [
        parent.join("installation.py"),
        parent.join("verify_wheel.py"),
        parent.join("verification/verify_wheel.py"),
    ] {
        if candidate.exists() {
            return Some(candidate);
        }
    }
    None
}

fn resolve_cli_provenance(opts: &CheckCliOptions) -> Result<ProvenanceInput, String> {
    let wheel_sha256 = match (&opts.wheel_path, &opts.wheel_sha256) {
        (Some(path), None) => Some(sha256_file(path)?),
        (None, Some(hex)) => Some(hex.clone()),
        (None, None) => None,
        (Some(_), Some(_)) => {
            return Err("duplicate --wheel / --wheel-sha256 option".into());
        }
    };

    let observer_sha256 = match (&opts.observer_path, &opts.observer_sha256) {
        (Some(path), None) => Some(sha256_file(path)?),
        (None, Some(hex)) => Some(hex.clone()),
        (None, None) => None,
        (Some(_), Some(_)) => {
            return Err("duplicate --observer / --observer-sha256 option".into());
        }
    };

    let installation_helper_sha256 = match (
        &opts.installation_helper_path,
        &opts.installation_sha256,
        &opts.observer_path,
    ) {
        (Some(path), None, _) => Some(sha256_file(path)?),
        (None, Some(hex), _) => Some(hex.clone()),
        (None, None, Some(obs_path)) => {
            if let Some(helper) = discover_installation_helper(obs_path) {
                Some(sha256_file(&helper)?)
            } else if opts.pin_policy == PinPolicy::PinnedRelease {
                return Err(format!(
                    "missing sibling installation helper (installation.py or verify_wheel.py) beside observer {}",
                    obs_path.display()
                ));
            } else {
                None
            }
        }
        (None, None, None) => None,
        (Some(_), Some(_), _) => {
            return Err("duplicate --installation-helper / --installation-sha256 option".into());
        }
    };

    Ok(ProvenanceInput {
        wheel_sha256,
        observer_sha256,
        installation_helper_sha256,
    })
}

fn verify_provenance(
    obs_version: &str,
    obs_metric_module_sha256: &str,
    cli: &ProvenanceInput,
    pin_policy: PinPolicy,
) -> Result<(), String> {
    for (label, digest) in [
        ("wheel_sha256", cli.wheel_sha256.as_deref()),
        ("observer_sha256", cli.observer_sha256.as_deref()),
        (
            "installation helper sha256",
            cli.installation_helper_sha256.as_deref(),
        ),
    ] {
        if let Some(hex) = digest
            && !is_lower_hex_64(hex)
        {
            return Err(format!("invalid {label} (expected 64 lowercase hex): {hex:?}"));
        }
    }

    if pin_policy == PinPolicy::PinnedRelease {
        if obs_version != PINNED_VERSION {
            return Err(format!(
                "torchzimtohrli_version mismatch: expected pinned {PINNED_VERSION:?}, observed {obs_version:?}"
            ));
        }
        if obs_metric_module_sha256 != PINNED_METRIC_MODULE_SHA256 {
            return Err(format!(
                "metric_module_sha256 mismatch: expected pinned {PINNED_METRIC_MODULE_SHA256}, observed {obs_metric_module_sha256}"
            ));
        }
        let Some(wheel) = cli.wheel_sha256.as_deref() else {
            return Err(
                "missing CLI wheel_sha256 provenance (pass --wheel or --wheel-sha256, or --allow-candidate-pins)"
                    .into(),
            );
        };
        if wheel != PINNED_WHEEL_SHA256 {
            return Err(format!(
                "wheel_sha256 mismatch: expected pinned {PINNED_WHEEL_SHA256}, observed {wheel}"
            ));
        }
        let Some(observer) = cli.observer_sha256.as_deref() else {
            return Err(
                "missing CLI observer_sha256 provenance (pass --observer or --observer-sha256, or --allow-candidate-pins)"
                    .into(),
            );
        };
        if observer != PINNED_OBSERVER_SHA256 {
            return Err(format!(
                "observer_sha256 mismatch: expected pinned {PINNED_OBSERVER_SHA256}, observed {observer}"
            ));
        }
        let Some(helper) = cli.installation_helper_sha256.as_deref() else {
            return Err(
                "missing CLI installation helper sha256 provenance (pass --installation-helper, --installation-sha256, or sibling installation.py/verify_wheel.py)"
                    .into(),
            );
        };
        if helper != PINNED_INSTALLATION_HELPER_SHA256 {
            return Err(format!(
                "installation helper sha256 mismatch: expected pinned {PINNED_INSTALLATION_HELPER_SHA256}, observed {helper}"
            ));
        }
    }
    Ok(())
}

fn field<'a>(object: &'a Value, key: &str, context: &str) -> Result<&'a Value, String> {
    object
        .as_object()
        .ok_or_else(|| format!("{context}: expected JSON object"))?
        .get(key)
        .ok_or_else(|| format!("{context}: missing field '{key}'"))
}

fn req_str<'a>(object: &'a Value, key: &str, context: &str) -> Result<&'a str, String> {
    field(object, key, context)?
        .as_str()
        .ok_or_else(|| format!("{context}.{key}: expected string"))
}

fn req_bool(object: &Value, key: &str, context: &str) -> Result<bool, String> {
    field(object, key, context)?
        .as_bool()
        .ok_or_else(|| format!("{context}.{key}: expected boolean"))
}

fn req_i64(object: &Value, key: &str, context: &str) -> Result<i64, String> {
    let value = field(object, key, context)?;
    if value.is_f64() {
        return Err(format!("{context}.{key}: expected integer, got float {value}"));
    }
    value
        .as_i64()
        .ok_or_else(|| format!("{context}.{key}: expected i64 integer, got {value}"))
}

fn req_f64(object: &Value, key: &str, context: &str) -> Result<f64, String> {
    let value = field(object, key, context)?;
    let number = value
        .as_f64()
        .ok_or_else(|| format!("{context}.{key}: expected finite number, got {value}"))?;
    if !number.is_finite() {
        return Err(format!("{context}.{key}: expected finite f64"));
    }
    Ok(number)
}

fn check_empty_array(object: &Value, key: &str, context: &str) -> Result<(), String> {
    let items = field(object, key, context)?
        .as_array()
        .ok_or_else(|| format!("{context}.{key}: expected array"))?;
    if !items.is_empty() {
        return Err(format!("{context}.{key}: expected empty array, got {items:?}"));
    }
    Ok(())
}

fn check_float64_scalar(scalar: &Value, context: &str) -> Result<(f64, String), String> {
    let dtype = req_str(scalar, "dtype", context)?;
    if dtype != "torch.float64" {
        return Err(format!(
            "{context}: expected dtype torch.float64, observed {dtype}"
        ));
    }
    check_empty_array(scalar, "shape", context)?;
    if req_bool(scalar, "is_integer", context)? {
        return Err(format!(
            "{context}: expected floating-point scalar, observed is_integer=true"
        ));
    }
    if !req_bool(scalar, "is_finite", context)? {
        return Err(format!("{context}: expected finite float64 scalar"));
    }
    let value = req_f64(scalar, "value", context)?;
    let decimal = req_str(scalar, "decimal", context)?;
    if decimal.is_empty() {
        return Err(format!("{context}: empty decimal representation"));
    }
    let py_hex = req_str(scalar, "hex", context)?;
    if !py_hex.starts_with("0x") && !py_hex.starts_with("-0x") {
        return Err(format!(
            "{context}: invalid float hex representation {py_hex:?}"
        ));
    }
    let bits_hex = req_str(scalar, "f64_bits_hex", context)?;
    if !is_lower_hex_16(bits_hex) {
        return Err(format!("{context}: invalid f64_bits_hex {bits_hex:?}"));
    }
    let expected_bits = format!("{:016x}", value.to_bits());
    if bits_hex != expected_bits {
        return Err(format!(
            "{context}: f64_bits_hex {bits_hex} disagrees with numeric value {value} ({expected_bits})"
        ));
    }
    Ok((value, bits_hex.to_owned()))
}

fn check_int64_scalar(scalar: &Value, context: &str) -> Result<i64, String> {
    let dtype = req_str(scalar, "dtype", context)?;
    if dtype != "torch.int64" {
        return Err(format!(
            "{context}: expected dtype torch.int64, observed {dtype}"
        ));
    }
    check_empty_array(scalar, "shape", context)?;
    if !req_bool(scalar, "is_integer", context)? {
        return Err(format!(
            "{context}: expected integer scalar, observed is_integer=false"
        ));
    }
    if !req_bool(scalar, "is_finite", context)? {
        return Err(format!("{context}: expected finite int64 scalar"));
    }
    let value = req_i64(scalar, "value", context)?;
    let decimal = req_str(scalar, "decimal", context)?;
    if decimal != value.to_string() {
        return Err(format!(
            "{context}: decimal {decimal:?} disagrees with integer value {value}"
        ));
    }
    Ok(value)
}

fn check_canonical_snapshot(snapshot: &Value, context: &str) -> Result<(f64, String, i64), String> {
    let metric_dtype = req_str(snapshot, "metric_dtype", context)?;
    if metric_dtype != "torch.float64" {
        return Err(format!(
            "{context}.metric_dtype: expected torch.float64, observed {metric_dtype}"
        ));
    }
    let (sum_val, sum_bits) = check_float64_scalar(
        field(snapshot, "sum_distance", context)?,
        &format!("{context}.sum_distance"),
    )?;
    let total_val = check_int64_scalar(
        field(snapshot, "total", context)?,
        &format!("{context}.total"),
    )?;
    Ok((sum_val, sum_bits, total_val))
}

fn verify_witness_a(case: &Value) -> Result<(), String> {
    let ctx = WITNESS_A_NAME;
    let name = req_str(case, "name", ctx)?;
    if name != WITNESS_A_NAME {
        return Err(format!(
            "{ctx}: expected case name {WITNESS_A_NAME}, observed {name}"
        ));
    }

    let load = field(case, "load", ctx)?;
    if req_bool(load, "rejected", &format!("{ctx}.load"))? {
        return Err(format!(
            "{ctx}: expected valid narrow checkpoint load to succeed"
        ));
    }
    check_empty_array(load, "missing_keys", &format!("{ctx}.load"))?;
    check_empty_array(load, "unexpected_keys", &format!("{ctx}.load"))?;

    let after_load = field(case, "after_load", ctx)?;
    let (sum_val, sum_bits, total_val) =
        check_canonical_snapshot(after_load, &format!("{ctx}.after_load"))?;
    let expected_widened = round_normal_to_binary16_as_f64(WITNESS_A_INPUT_F64);
    if sum_val.to_bits() != expected_widened.to_bits() || sum_bits != WITNESS_A_EXPECTED_BITS_HEX {
        return Err(format!(
            "{ctx}.after_load.sum_distance: expected exact binary16-widened {expected_widened} ({WITNESS_A_EXPECTED_BITS_HEX}), observed {sum_val} ({sum_bits})"
        ));
    }
    let observed_hex = req_str(field(after_load, "sum_distance", ctx)?, "hex", ctx)?;
    if observed_hex != WITNESS_A_EXPECTED_PY_HEX {
        return Err(format!(
            "{ctx}.after_load.sum_distance.hex: expected {WITNESS_A_EXPECTED_PY_HEX}, observed {observed_hex}"
        ));
    }
    if total_val != WITNESS_A_EXPECTED_TOTAL {
        return Err(format!(
            "{ctx}.after_load.total: expected {WITNESS_A_EXPECTED_TOTAL}, observed {total_val}"
        ));
    }

    if !field(case, "update", ctx)?.is_null() {
        return Err(format!("{ctx}.update: expected null"));
    }

    let merge = field(case, "merge_state", ctx)?;
    if !req_bool(merge, "executed", &format!("{ctx}.merge_state"))?
        || !req_bool(merge, "succeeded", &format!("{ctx}.merge_state"))?
    {
        return Err(format!("{ctx}.merge_state: expected merge_state to succeed"));
    }
    let (recv_sum, recv_bits, recv_total) = check_canonical_snapshot(
        field(merge, "receiver", &format!("{ctx}.merge_state"))?,
        &format!("{ctx}.merge_state.receiver"),
    )?;
    if recv_sum.to_bits() != expected_widened.to_bits()
        || recv_bits != WITNESS_A_EXPECTED_BITS_HEX
        || recv_total != WITNESS_A_EXPECTED_TOTAL
    {
        return Err(format!(
            "{ctx}.merge_state.receiver: expected ({expected_widened}, {WITNESS_A_EXPECTED_TOTAL}), observed ({recv_sum}, {recv_total})"
        ));
    }
    Ok(())
}

fn verify_witness_b(case: &Value) -> Result<(), String> {
    let ctx = WITNESS_B_NAME;
    let name = req_str(case, "name", ctx)?;
    if name != WITNESS_B_NAME {
        return Err(format!(
            "{ctx}: expected case name {WITNESS_B_NAME}, observed {name}"
        ));
    }

    let load = field(case, "load", ctx)?;
    if req_bool(load, "rejected", &format!("{ctx}.load"))? {
        return Err(format!(
            "{ctx}: expected valid narrow checkpoint load to succeed"
        ));
    }
    check_empty_array(load, "missing_keys", &format!("{ctx}.load"))?;
    check_empty_array(load, "unexpected_keys", &format!("{ctx}.load"))?;

    let (loaded_sum, loaded_bits, loaded_total) =
        check_canonical_snapshot(field(case, "after_load", ctx)?, &format!("{ctx}.after_load"))?;
    if loaded_sum.to_bits() != WITNESS_B_LOADED_F64.to_bits()
        || loaded_bits != WITNESS_B_LOADED_BITS_HEX
        || loaded_total != WITNESS_B_LOADED_TOTAL
    {
        return Err(format!(
            "{ctx}.after_load: expected ({WITNESS_B_LOADED_F64}, {WITNESS_B_LOADED_TOTAL}), observed ({loaded_sum}, {loaded_total})"
        ));
    }

    let update = field(case, "update", ctx)?;
    let uctx = format!("{ctx}.update");
    if !req_bool(update, "executed", &uctx)? || req_bool(update, "rejected", &uctx)? {
        return Err(format!(
            "{uctx}: expected update(estimate, reference) to succeed"
        ));
    }
    if req_i64(update, "sample_rate", &uctx)? != WITNESS_B_SAMPLE_RATE {
        return Err(format!("{uctx}: unexpected sample_rate"));
    }

    let expected_ref_sha = sha256_f32_le(&WITNESS_B_REFERENCE);
    let expected_est_sha = sha256_f32_le(&WITNESS_B_ESTIMATE);
    let observed_ref_sha = req_str(update, "reference_sha256", &uctx)?;
    let observed_est_sha = req_str(update, "estimate_sha256", &uctx)?;
    if observed_ref_sha != expected_ref_sha {
        return Err(format!(
            "{uctx}.reference_sha256: expected {expected_ref_sha}, observed {observed_ref_sha}"
        ));
    }
    if observed_est_sha != expected_est_sha {
        return Err(format!(
            "{uctx}.estimate_sha256: expected {expected_est_sha}, observed {observed_est_sha}"
        ));
    }

    let (updated_sum, updated_bits, updated_total) = check_canonical_snapshot(
        field(update, "after_update", &uctx)?,
        &format!("{uctx}.after_update"),
    )?;
    if !(updated_sum > WITNESS_B_LOADED_F64 && updated_sum <= WITNESS_B_LOADED_F64 + 1.0) {
        return Err(format!(
            "{uctx}.after_update.sum_distance: expected value strictly in (2048.0, 2049.0], observed {updated_sum}"
        ));
    }
    if updated_total != WITNESS_B_EXPECTED_TOTAL_AFTER_UPDATE {
        return Err(format!(
            "{uctx}.after_update.total: expected {WITNESS_B_EXPECTED_TOTAL_AFTER_UPDATE}, observed {updated_total}"
        ));
    }
    if req_i64(update, "delta_total", &uctx)? != 1 {
        return Err(format!("{uctx}.delta_total: expected 1"));
    }

    let delta_obj = field(update, "delta_sum_distance", &uctx)?;
    if !req_bool(delta_obj, "is_finite", &format!("{uctx}.delta_sum_distance"))? {
        return Err(format!("{uctx}.delta_sum_distance: expected finite delta"));
    }
    let delta_val = req_f64(delta_obj, "value", &format!("{uctx}.delta_sum_distance"))?;
    let delta_bits = req_str(
        delta_obj,
        "f64_bits_hex",
        &format!("{uctx}.delta_sum_distance"),
    )?;
    if delta_bits != format!("{:016x}", delta_val.to_bits()) {
        return Err(format!(
            "{uctx}.delta_sum_distance: f64_bits_hex {delta_bits} disagrees with {delta_val}"
        ));
    }
    if !(delta_val > 0.0 && delta_val <= 1.0) {
        return Err(format!(
            "{uctx}.delta_sum_distance: expected strictly positive delta in (0.0, 1.0], observed {delta_val}"
        ));
    }
    let recomputed_delta = updated_sum - WITNESS_B_LOADED_F64;
    if delta_val.to_bits() != recomputed_delta.to_bits() {
        return Err(format!(
            "{uctx}.delta_sum_distance: observed {delta_val} disagrees with updated_sum - 2048.0 = {recomputed_delta}"
        ));
    }

    let merge = field(case, "merge_state", ctx)?;
    if !req_bool(merge, "executed", &format!("{ctx}.merge_state"))?
        || !req_bool(merge, "succeeded", &format!("{ctx}.merge_state"))?
    {
        return Err(format!("{ctx}.merge_state: expected merge_state to succeed"));
    }
    let (recv_sum, recv_bits, recv_total) = check_canonical_snapshot(
        field(merge, "receiver", &format!("{ctx}.merge_state"))?,
        &format!("{ctx}.merge_state.receiver"),
    )?;
    if recv_sum.to_bits() != updated_sum.to_bits()
        || recv_bits != updated_bits
        || recv_total != WITNESS_B_EXPECTED_TOTAL_AFTER_UPDATE
    {
        return Err(format!(
            "{ctx}.merge_state.receiver: expected ({updated_sum}, {WITNESS_B_EXPECTED_TOTAL_AFTER_UPDATE}), observed ({recv_sum}, {recv_total})"
        ));
    }
    Ok(())
}

fn verify_witness_c(case: &Value) -> Result<(), String> {
    let ctx = WITNESS_C_NAME;
    let name = req_str(case, "name", ctx)?;
    if name != WITNESS_C_NAME {
        return Err(format!(
            "{ctx}: expected case name {WITNESS_C_NAME}, observed {name}"
        ));
    }

    let before_load = field(case, "before_load", ctx)?;
    let (before_sum, before_bits, before_total) =
        check_canonical_snapshot(before_load, &format!("{ctx}.before_load"))?;
    if before_sum.to_bits() != WITNESS_C_INITIAL_SUM_F64.to_bits()
        || before_bits != WITNESS_C_INITIAL_SUM_BITS_HEX
        || before_total != WITNESS_C_INITIAL_TOTAL
    {
        return Err(format!(
            "{ctx}.before_load: expected ({WITNESS_C_INITIAL_SUM_F64}, {WITNESS_C_INITIAL_TOTAL}), observed ({before_sum}, {before_total})"
        ));
    }

    let load = field(case, "load", ctx)?;
    if !req_bool(load, "rejected", &format!("{ctx}.load"))? {
        return Err(format!(
            "{ctx}.load: expected invalid NaN/float32 checkpoint to be rejected"
        ));
    }
    let err_type = req_str(load, "error_type", &format!("{ctx}.load"))?;
    let err_msg = req_str(load, "error_message", &format!("{ctx}.load"))?;
    if err_type.is_empty() || err_msg.is_empty() {
        return Err(format!(
            "{ctx}.load: expected non-empty rejection error details"
        ));
    }

    let after_load = field(case, "after_load", ctx)?;
    let (after_sum, after_bits, after_total) =
        check_canonical_snapshot(after_load, &format!("{ctx}.after_load"))?;
    if after_sum.to_bits() != before_sum.to_bits()
        || after_bits != before_bits
        || after_total != before_total
        || after_load != before_load
    {
        return Err(format!(
            "{ctx}.after_load: rejected load mutated prior metric state"
        ));
    }

    if !field(case, "update", ctx)?.is_null() {
        return Err(format!("{ctx}.update: expected null"));
    }

    let merge = field(case, "merge_state", ctx)?;
    if !req_bool(merge, "executed", &format!("{ctx}.merge_state"))?
        || !req_bool(merge, "succeeded", &format!("{ctx}.merge_state"))?
    {
        return Err(format!(
            "{ctx}.merge_state: expected merge_state on untouched prior state to succeed"
        ));
    }
    let (recv_sum, recv_bits, recv_total) = check_canonical_snapshot(
        field(merge, "receiver", &format!("{ctx}.merge_state"))?,
        &format!("{ctx}.merge_state.receiver"),
    )?;
    if recv_sum.to_bits() != before_sum.to_bits()
        || recv_bits != before_bits
        || recv_total != before_total
    {
        return Err(format!(
            "{ctx}.merge_state.receiver: expected untouched prior state ({before_sum}, {before_total}), observed ({recv_sum}, {recv_total})"
        ));
    }
    Ok(())
}

fn verify_metric_state_observation(
    raw_json: &str,
    cli: &ProvenanceInput,
    pin_policy: PinPolicy,
) -> Result<(), String> {
    let root = parse_unique_str(raw_json).map_err(|e| format!("invalid observation JSON: {e}"))?;

    let schema = req_str(&root, "schema", "observation")?;
    if schema != OBSERVATION_SCHEMA {
        return Err(format!(
            "observation.schema: expected {OBSERVATION_SCHEMA}, observed {schema}"
        ));
    }

    let expected_recipe_sha = canonical_recipe_sha256();
    let observed_recipe_sha = req_str(&root, "recipe_sha256", "observation")?;
    if observed_recipe_sha != expected_recipe_sha {
        return Err(format!(
            "observation.recipe_sha256: expected {expected_recipe_sha}, observed {observed_recipe_sha}"
        ));
    }

    let obs_version = req_str(&root, "torchzimtohrli_version", "observation")?;
    for key in [
        "torchzimtohrli_version",
        "torch_version",
        "torchmetrics_version",
        "python_version",
    ] {
        if req_str(&root, key, "observation")?.is_empty() {
            return Err(format!(
                "observation.{key}: expected non-empty provenance string"
            ));
        }
    }
    let module_sha = req_str(&root, "metric_module_sha256", "observation")?;
    if !is_lower_hex_64(module_sha) {
        return Err(format!(
            "observation.metric_module_sha256: expected 64-hex SHA-256, observed {module_sha:?}"
        ));
    }

    verify_provenance(obs_version, module_sha, cli, pin_policy)?;

    let cases = field(&root, "cases", "observation")?
        .as_array()
        .ok_or_else(|| "observation.cases: expected array".to_owned())?;
    if cases.len() != 3 {
        return Err(format!(
            "observation.cases: expected 3 witnesses, observed {}",
            cases.len()
        ));
    }

    verify_witness_a(&cases[0])?;
    verify_witness_b(&cases[1])?;
    verify_witness_c(&cases[2])?;
    Ok(())
}

fn synthetic_valid_observation() -> Value {
    let delta: f64 = f64::from_bits(0x3f10_2000_0000_0000); // exact 129 * 2^-21
    let updated_sum: f64 = WITNESS_B_LOADED_F64 + delta;
    let zero_scalar = || {
        json!({
            "dtype": "torch.float64",
            "shape": [],
            "is_integer": false,
            "is_finite": true,
            "value": 0.0,
            "decimal": "0.0",
            "hex": "0x0.0p+0",
            "f64_bits_hex": "0000000000000000"
        })
    };
    let int_scalar = |v: i64| {
        json!({
            "dtype": "torch.int64",
            "shape": [],
            "is_integer": true,
            "is_finite": true,
            "value": v,
            "decimal": v.to_string(),
            "hex": Value::Null,
            "f64_bits_hex": Value::Null
        })
    };
    let f64_scalar = |v: f64, py_hex: &str| {
        json!({
            "dtype": "torch.float64",
            "shape": [],
            "is_integer": false,
            "is_finite": true,
            "value": v,
            "decimal": format!("{v}"),
            "hex": py_hex,
            "f64_bits_hex": format!("{:016x}", v.to_bits())
        })
    };
    let snap = |sum: Value, total: i64| {
        json!({
            "metric_dtype": "torch.float64",
            "sum_distance": sum,
            "total": int_scalar(total)
        })
    };

    let after_a = snap(
        f64_scalar(WITNESS_A_EXPECTED_WIDENED_F64, WITNESS_A_EXPECTED_PY_HEX),
        WITNESS_A_EXPECTED_TOTAL,
    );
    let after_b_load = snap(
        f64_scalar(WITNESS_B_LOADED_F64, "0x1.0000000000000p+11"),
        WITNESS_B_LOADED_TOTAL,
    );
    let after_b_update = snap(
        f64_scalar(updated_sum, "0x1.0000008100000p+11"),
        WITNESS_B_EXPECTED_TOTAL_AFTER_UPDATE,
    );
    let prior_c = snap(
        f64_scalar(WITNESS_C_INITIAL_SUM_F64, "0x1.0000000000000p-1"),
        WITNESS_C_INITIAL_TOTAL,
    );

    json!({
        "schema": OBSERVATION_SCHEMA,
        "recipe_sha256": canonical_recipe_sha256(),
        "torchzimtohrli_version": PINNED_VERSION,
        "torch_version": "2.14.1+cpu",
        "torchmetrics_version": "1.9.0",
        "python_version": "3.13.18",
        "metric_module_sha256": PINNED_METRIC_MODULE_SHA256,
        "cases": [
            {
                "name": WITNESS_A_NAME,
                "before_load": snap(zero_scalar(), 0),
                "load": {
                    "rejected": false,
                    "error_type": Value::Null,
                    "error_message": Value::Null,
                    "missing_keys": [],
                    "unexpected_keys": []
                },
                "after_load": after_a.clone(),
                "update": Value::Null,
                "merge_state": {
                    "executed": true,
                    "succeeded": true,
                    "error_type": Value::Null,
                    "error_message": Value::Null,
                    "receiver": after_a
                }
            },
            {
                "name": WITNESS_B_NAME,
                "before_load": snap(zero_scalar(), 0),
                "load": {
                    "rejected": false,
                    "error_type": Value::Null,
                    "error_message": Value::Null,
                    "missing_keys": [],
                    "unexpected_keys": []
                },
                "after_load": after_b_load,
                "update": {
                    "executed": true,
                    "rejected": false,
                    "error_type": Value::Null,
                    "error_message": Value::Null,
                    "sample_rate": WITNESS_B_SAMPLE_RATE,
                    "reference_sha256": sha256_f32_le(&WITNESS_B_REFERENCE),
                    "estimate_sha256": sha256_f32_le(&WITNESS_B_ESTIMATE),
                    "after_update": after_b_update.clone(),
                    "delta_sum_distance": {
                        "is_finite": true,
                        "value": delta,
                        "decimal": format!("{delta}"),
                        "hex": "0x1.0200000000000p-14",
                        "f64_bits_hex": format!("{:016x}", delta.to_bits())
                    },
                    "delta_total": 1
                },
                "merge_state": {
                    "executed": true,
                    "succeeded": true,
                    "error_type": Value::Null,
                    "error_message": Value::Null,
                    "receiver": after_b_update
                }
            },
            {
                "name": WITNESS_C_NAME,
                "before_load": prior_c.clone(),
                "load": {
                    "rejected": true,
                    "error_type": "ValueError",
                    "error_message": "Expected finite non-negative loaded 'sum_distance' state, got nan",
                    "missing_keys": Value::Null,
                    "unexpected_keys": Value::Null
                },
                "after_load": prior_c.clone(),
                "update": Value::Null,
                "merge_state": {
                    "executed": true,
                    "succeeded": true,
                    "error_type": Value::Null,
                    "error_message": Value::Null,
                    "receiver": prior_c
                }
            }
        ]
    })
}

fn pinned_provenance() -> ProvenanceInput {
    ProvenanceInput {
        wheel_sha256: Some(PINNED_WHEEL_SHA256.to_owned()),
        observer_sha256: Some(PINNED_OBSERVER_SHA256.to_owned()),
        installation_helper_sha256: Some(PINNED_INSTALLATION_HELPER_SHA256.to_owned()),
    }
}

fn run_controls() -> Result<(usize, usize), String> {
    let mut positive = 0usize;
    let mut negative = 0usize;

    // Positive 1: independent binary16 rounding math for Witness A and Witness B.
    let widened_a = round_normal_to_binary16_as_f64(WITNESS_A_INPUT_F64);
    if widened_a.to_bits() != WITNESS_A_EXPECTED_WIDENED_F64.to_bits() {
        return Err("binary16 rounding oracle mismatch on Witness A".into());
    }
    let live_delta: f64 = 6.151199340820312e-05;
    if round_normal_to_binary16_as_f64(WITNESS_B_LOADED_F64 + live_delta) != WITNESS_B_LOADED_F64 {
        return Err("binary16 collapse oracle mismatch on Witness B".into());
    }
    positive += 1;

    // Positive 2: valid synthetic 0.9.3 observation passes under both PinnedRelease and CandidateFormat.
    let baseline = synthetic_valid_observation();
    let baseline_str = baseline.to_string();
    let prov = pinned_provenance();
    verify_metric_state_observation(&baseline_str, &prov, PinPolicy::PinnedRelease)?;
    verify_metric_state_observation(&baseline_str, &ProvenanceInput::default(), PinPolicy::CandidateFormat)?;
    positive += 1;

    let mut expect_err = |label: &str, raw: &str, cli: &ProvenanceInput, policy: PinPolicy, needle: &str| -> Result<(), String> {
        match verify_metric_state_observation(raw, cli, policy) {
            Ok(()) => Err(format!("planted negative control '{label}' unexpectedly passed")),
            Err(err) => {
                if !needle.is_empty() && !err.contains(needle) {
                    return Err(format!(
                        "planted negative control '{label}' failed with unexpected error {err:?} (expected substring {needle:?})"
                    ));
                }
                negative += 1;
                Ok(())
            }
        }
    };

    // Negative 1: Witness A float16/int32 downgrade.
    let mut bad = baseline.clone();
    bad["cases"][0]["after_load"]["sum_distance"]["dtype"] = json!("torch.float16");
    expect_err("witness_a_f16", &bad.to_string(), &prov, PinPolicy::PinnedRelease, "torch.float64")?;

    // Negative 2: Witness A int32 total downgrade.
    let mut bad = baseline.clone();
    bad["cases"][0]["after_load"]["total"]["dtype"] = json!("torch.int32");
    expect_err("witness_a_i32", &bad.to_string(), &prov, PinPolicy::PinnedRelease, "torch.int64")?;

    // Negative 3: Witness A unrounded 65500.0.
    let mut bad = baseline.clone();
    bad["cases"][0]["after_load"]["sum_distance"]["value"] = json!(65500.0);
    bad["cases"][0]["after_load"]["sum_distance"]["f64_bits_hex"] =
        json!(format!("{:016x}", 65500.0_f64.to_bits()));
    expect_err("witness_a_unrounded", &bad.to_string(), &prov, PinPolicy::PinnedRelease, "binary16-widened")?;

    // Negative 4: Witness B float16 zero-delta collapse.
    let mut bad = baseline.clone();
    bad["cases"][1]["update"]["after_update"]["sum_distance"]["value"] = json!(2048.0);
    bad["cases"][1]["update"]["after_update"]["sum_distance"]["f64_bits_hex"] =
        json!(WITNESS_B_LOADED_BITS_HEX);
    bad["cases"][1]["update"]["delta_sum_distance"]["value"] = json!(0.0);
    bad["cases"][1]["update"]["delta_sum_distance"]["f64_bits_hex"] = json!("0000000000000000");
    expect_err("witness_b_zero_delta", &bad.to_string(), &prov, PinPolicy::PinnedRelease, "2048.0")?;

    // Negative 5: Witness B merge_state receiver downgrade.
    let mut bad = baseline.clone();
    bad["cases"][1]["merge_state"]["receiver"]["total"]["dtype"] = json!("torch.int32");
    expect_err("witness_b_merge_i32", &bad.to_string(), &prov, PinPolicy::PinnedRelease, "torch.int64")?;

    // Negative 6: Witness C silent acceptance of NaN/float32 checkpoint.
    let mut bad = baseline.clone();
    bad["cases"][2]["load"]["rejected"] = json!(false);
    expect_err("witness_c_silent_accept", &bad.to_string(), &prov, PinPolicy::PinnedRelease, "rejected")?;

    // Negative 7: Witness C non-atomic rejection (prior state mutated).
    let mut bad = baseline.clone();
    bad["cases"][2]["after_load"]["sum_distance"]["value"] = json!(0.0);
    bad["cases"][2]["after_load"]["sum_distance"]["f64_bits_hex"] = json!("0000000000000000");
    expect_err("witness_c_non_atomic", &bad.to_string(), &prov, PinPolicy::PinnedRelease, "mutated prior metric state")?;

    // Negative 8: Tampered recipe digest.
    let mut bad = baseline.clone();
    bad["recipe_sha256"] = json!("0".repeat(64));
    expect_err("tampered_recipe_sha", &bad.to_string(), &prov, PinPolicy::PinnedRelease, "recipe_sha256")?;

    // Negative 9: Duplicate JSON key.
    let dup = baseline_str.replacen(
        r#""schema":"#,
        r#""schema":"metric-state-observation-v1","schema":"#,
        1,
    );
    expect_err("duplicate_json_key", &dup, &prov, PinPolicy::PinnedRelease, "duplicate JSON key")?;

    // Negative 10: Tampered version under PinnedRelease.
    let mut bad = baseline.clone();
    bad["torchzimtohrli_version"] = json!("0.9.1");
    expect_err("tampered_version", &bad.to_string(), &prov, PinPolicy::PinnedRelease, "torchzimtohrli_version mismatch")?;

    // Negative 11: Tampered metric_module_sha256 under PinnedRelease.
    let mut bad = baseline.clone();
    bad["metric_module_sha256"] = json!("f".repeat(64));
    expect_err("tampered_metric_module_sha", &bad.to_string(), &prov, PinPolicy::PinnedRelease, "metric_module_sha256 mismatch")?;

    // Negative 12: Tampered wheel_sha256.
    let mut bad_prov = prov.clone();
    bad_prov.wheel_sha256 = Some("0".repeat(64));
    expect_err("tampered_wheel_sha", &baseline_str, &bad_prov, PinPolicy::PinnedRelease, "wheel_sha256 mismatch")?;

    // Negative 13: Tampered observer_sha256.
    let mut bad_prov = prov.clone();
    bad_prov.observer_sha256 = Some("0".repeat(64));
    expect_err("tampered_observer_sha", &baseline_str, &bad_prov, PinPolicy::PinnedRelease, "observer_sha256 mismatch")?;

    // Negative 14: Tampered installation helper sha256.
    let mut bad_prov = prov.clone();
    bad_prov.installation_helper_sha256 = Some("0".repeat(64));
    expect_err(
        "tampered_installation_helper_sha",
        &baseline_str,
        &bad_prov,
        PinPolicy::PinnedRelease,
        "installation helper sha256 mismatch",
    )?;

    // Negative 15: Missing CLI provenance under PinnedRelease.
    expect_err(
        "missing_cli_provenance",
        &baseline_str,
        &ProvenanceInput::default(),
        PinPolicy::PinnedRelease,
        "missing CLI wheel_sha256",
    )?;

    // Positive 3: Restoring valid baseline + provenance passes again.
    verify_metric_state_observation(&baseline_str, &prov, PinPolicy::PinnedRelease)?;
    positive += 1;

    Ok((positive, negative))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
    match arg_refs.as_slice() {
        ["inputs"] => {
            let recipe = canonical_recipe_json();
            if let Err(err) = io::stdout().write_all(recipe.as_bytes()) {
                eprintln!("write recipe failed: {err}");
                return ExitCode::from(1);
            }
            ExitCode::SUCCESS
        }
        ["--controls"] => match run_controls() {
            Ok((pos, neg)) => {
                println!(
                    "Metric-state claim controls passed: {pos} positive controls, {neg} planted negative controls."
                );
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("metric-state-claims --controls failed: {err}");
                ExitCode::from(1)
            }
        },
        ["check", rest @ ..] => {
            let opts = match parse_check_args(rest) {
                Ok(o) => o,
                Err(err) => {
                    eprintln!("{err}");
                    return ExitCode::from(2);
                }
            };
            let prov = match resolve_cli_provenance(&opts) {
                Ok(p) => p,
                Err(err) => {
                    eprintln!("{err}");
                    return ExitCode::from(1);
                }
            };
            let mut buf = String::new();
            if let Err(err) = io::stdin().read_to_string(&mut buf) {
                eprintln!("read stdin failed: {err}");
                return ExitCode::from(1);
            }
            match verify_metric_state_observation(&buf, &prov, opts.pin_policy) {
                Ok(()) => {
                    println!(
                        "Verified metric-state-observation-v1 (3 witnesses, policy={:?}).",
                        opts.pin_policy
                    );
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("metric-state-claims check failed: {err}");
                    ExitCode::from(1)
                }
            }
        }
        _ => {
            eprintln!(
                "usage: metric-state-claims <inputs | --controls | check [--wheel <path>|--wheel-sha256 <hex>] [--observer <path>|--observer-sha256 <hex>] [--installation-helper <path>|--installation-sha256 <hex>] [--allow-candidate-pins]>"
            );
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metric_state_controls_pass_cleanly() {
        let (pos, neg) = run_controls().expect("metric-state controls must pass");
        assert_eq!(pos, 3);
        assert_eq!(neg, 15);
    }

    #[test]
    fn canonical_recipe_sha256_matches_pinned_digest() {
        assert_eq!(
            canonical_recipe_sha256(),
            "3c74cca528ebcc7387aad55ae3d1f72e71c3734f556dcb5e7be8e0be3898f811"
        );
    }
}
