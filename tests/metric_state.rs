#![forbid(unsafe_code)]
//! Companion verifier claim for `Zimtohrli.load_state_dict` `float64`/`int64` dtype preservation
//! and atomic rejection of invalid checkpoints.
//!
//! Authority: `torchzimtohrli` `Zimtohrli` metric state contract
//! (https://github.com/turian/torchzimtohrli/issues/303, fixed in
//! https://github.com/turian/torchzimtohrli/pull/305, tracked in
//! https://github.com/turian/verifyzimtohrli/issues/336).
//!
//! Reference probe: not applicable, because upstream C++ `google/zimtohrli` has no PyTorch
//! `state_dict` or TorchMetrics serialization interface.
//!
//! The unpackaged Python observer (`torchzimtohrli/tools/observe_metric_state.py`) receives only
//! the recipe JSON below and reports raw observed dtypes, scalar values, update deltas,
//! `merge_state` outcomes, and exception metadata. All expectations, planted-mistake negative
//! controls, and verdicts live here in Rust.

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use verifyzimtohrli::json::parse_unique_str;

const RECIPE_SCHEMA: &str = "metric-state-recipe-v1";
const OBSERVATION_SCHEMA: &str = "metric-state-observation-v1";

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

// Exact dyadic binary32 waveform pair (8 samples at 48 kHz) whose observed single-waveform
// Zimtohrli distance lies strictly in (0, 1) and collapses to 0.0 when added to
// float16(2048.0) (binary16 ULP = 2.0).
const WITNESS_B_REFERENCE: [f32; 8] = [0.25, 0.5, 0.25, -0.25, -0.5, -0.25, 0.125, -0.125];
const WITNESS_B_ESTIMATE: [f32; 8] = [0.25, 0.375, 0.125, -0.125, -0.375, -0.25, 0.0, -0.125];

const WITNESS_C_INITIAL_SUM_F64: f64 = 0.5;
const WITNESS_C_INITIAL_SUM_BITS_HEX: &str = "3fe0000000000000";
const WITNESS_C_INITIAL_TOTAL: i64 = 1;

// Live observation captured on Modal Linux x86_64 (`Python 3.13.18`, `torch 2.14.1+cpu`,
// `torchmetrics 1.9.0`) using the independently pinned unpackaged observer
// `tools/observe_metric_state.py` at `turian/torchzimtohrli` `main` commit
// `c02af9efaca15a9768f426093d22194d7b35628f` (merged from PR #311,
// `tools/observe_metric_state.py` SHA-256
// `404b13d752766a28a11bc5b9bd4a663b4a31c7b03c9c4504c99abfab94e6eed7`), running against
// `torchzimtohrli` `main` (`e7cd892`, `src/torchzimtohrli/metric.py` SHA-256
// `a23384e6336495d3581d14fbc4b6f6683498c17e35d19bdf8f59f3484fa534f8`).
const PINNED_LIVE_OBSERVATION_JSON: &str = r#"{"schema":"metric-state-observation-v1","recipe_sha256":"3c74cca528ebcc7387aad55ae3d1f72e71c3734f556dcb5e7be8e0be3898f811","torchzimtohrli_version":"0.9.1","torch_version":"2.14.1+cpu","torchmetrics_version":"1.9.0","python_version":"3.13.18","metric_module_sha256":"a23384e6336495d3581d14fbc4b6f6683498c17e35d19bdf8f59f3484fa534f8","cases":[{"name":"witness_a_narrow_high_sum","before_load":{"metric_dtype":"torch.float64","sum_distance":{"dtype":"torch.float64","shape":[],"is_integer":false,"is_finite":true,"value":0.0,"decimal":"0.0","hex":"0x0.0p+0","f64_bits_hex":"0000000000000000"},"total":{"dtype":"torch.int64","shape":[],"is_integer":true,"is_finite":true,"value":0,"decimal":"0","hex":null,"f64_bits_hex":null}},"load":{"rejected":false,"error_type":null,"error_message":null,"missing_keys":[],"unexpected_keys":[]},"after_load":{"metric_dtype":"torch.float64","sum_distance":{"dtype":"torch.float64","shape":[],"is_integer":false,"is_finite":true,"value":65504.0,"decimal":"65504.0","hex":"0x1.ffc0000000000p+15","f64_bits_hex":"40effc0000000000"},"total":{"dtype":"torch.int64","shape":[],"is_integer":true,"is_finite":true,"value":655,"decimal":"655","hex":null,"f64_bits_hex":null}},"update":null,"merge_state":{"executed":true,"succeeded":true,"error_type":null,"error_message":null,"receiver":{"metric_dtype":"torch.float64","sum_distance":{"dtype":"torch.float64","shape":[],"is_integer":false,"is_finite":true,"value":65504.0,"decimal":"65504.0","hex":"0x1.ffc0000000000p+15","f64_bits_hex":"40effc0000000000"},"total":{"dtype":"torch.int64","shape":[],"is_integer":true,"is_finite":true,"value":655,"decimal":"655","hex":null,"f64_bits_hex":null}}}},{"name":"witness_b_narrow_update_and_merge","before_load":{"metric_dtype":"torch.float64","sum_distance":{"dtype":"torch.float64","shape":[],"is_integer":false,"is_finite":true,"value":0.0,"decimal":"0.0","hex":"0x0.0p+0","f64_bits_hex":"0000000000000000"},"total":{"dtype":"torch.int64","shape":[],"is_integer":true,"is_finite":true,"value":0,"decimal":"0","hex":null,"f64_bits_hex":null}},"load":{"rejected":false,"error_type":null,"error_message":null,"missing_keys":[],"unexpected_keys":[]},"after_load":{"metric_dtype":"torch.float64","sum_distance":{"dtype":"torch.float64","shape":[],"is_integer":false,"is_finite":true,"value":2048.0,"decimal":"2048.0","hex":"0x1.0000000000000p+11","f64_bits_hex":"40a0000000000000"},"total":{"dtype":"torch.int64","shape":[],"is_integer":true,"is_finite":true,"value":1000,"decimal":"1000","hex":null,"f64_bits_hex":null}},"update":{"executed":true,"rejected":false,"error_type":null,"error_message":null,"sample_rate":48000,"reference_sha256":"20d79fc476c49426f65c8122df57c661f2689a62699b7537b04c9c45cc128e67","estimate_sha256":"192b72482703b9d5c256883a6fdd40c0d37efd391728afb7f09585747af99ed6","after_update":{"metric_dtype":"torch.float64","sum_distance":{"dtype":"torch.float64","shape":[],"is_integer":false,"is_finite":true,"value":2048.0000615119934,"decimal":"2048.0000615119934","hex":"0x1.0000008100000p+11","f64_bits_hex":"40a0000008100000"},"total":{"dtype":"torch.int64","shape":[],"is_integer":true,"is_finite":true,"value":1001,"decimal":"1001","hex":null,"f64_bits_hex":null}},"delta_sum_distance":{"is_finite":true,"value":6.151199340820312e-05,"decimal":"6.151199340820312e-05","hex":"0x1.0200000000000p-14","f64_bits_hex":"3f10200000000000"},"delta_total":1},"merge_state":{"executed":true,"succeeded":true,"error_type":null,"error_message":null,"receiver":{"metric_dtype":"torch.float64","sum_distance":{"dtype":"torch.float64","shape":[],"is_integer":false,"is_finite":true,"value":2048.0000615119934,"decimal":"2048.0000615119934","hex":"0x1.0000008100000p+11","f64_bits_hex":"40a0000008100000"},"total":{"dtype":"torch.int64","shape":[],"is_integer":true,"is_finite":true,"value":1001,"decimal":"1001","hex":null,"f64_bits_hex":null}}}},{"name":"witness_c_nan_and_negative_float_total","before_load":{"metric_dtype":"torch.float64","sum_distance":{"dtype":"torch.float64","shape":[],"is_integer":false,"is_finite":true,"value":0.5,"decimal":"0.5","hex":"0x1.0000000000000p-1","f64_bits_hex":"3fe0000000000000"},"total":{"dtype":"torch.int64","shape":[],"is_integer":true,"is_finite":true,"value":1,"decimal":"1","hex":null,"f64_bits_hex":null}},"load":{"rejected":true,"error_type":"ValueError","error_message":"Expected finite non-negative loaded 'sum_distance' state, got nan","missing_keys":null,"unexpected_keys":null},"after_load":{"metric_dtype":"torch.float64","sum_distance":{"dtype":"torch.float64","shape":[],"is_integer":false,"is_finite":true,"value":0.5,"decimal":"0.5","hex":"0x1.0000000000000p-1","f64_bits_hex":"3fe0000000000000"},"total":{"dtype":"torch.int64","shape":[],"is_integer":true,"is_finite":true,"value":1,"decimal":"1","hex":null,"f64_bits_hex":null}},"update":null,"merge_state":{"executed":true,"succeeded":true,"error_type":null,"error_message":null,"receiver":{"metric_dtype":"torch.float64","sum_distance":{"dtype":"torch.float64","shape":[],"is_integer":false,"is_finite":true,"value":0.5,"decimal":"0.5","hex":"0x1.0000000000000p-1","f64_bits_hex":"3fe0000000000000"},"total":{"dtype":"torch.int64","shape":[],"is_integer":true,"is_finite":true,"value":1,"decimal":"1","hex":null,"f64_bits_hex":null}}}}]}"#;

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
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
    // Binary16 keeps 11 significand bits (1 implicit + 10 fraction), dropping 42 bits.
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
    // Emit the exact compact JSON string consumed by `tools/observe_metric_state.py`.
    format!(
        r#"{{"schema":"{RECIPE_SCHEMA}","cases":[{{"name":"{WITNESS_A_NAME}","initial_state":null,"checkpoint":{{"sum_distance":{{"dtype":"float16","value":65500.0}},"total":{{"dtype":"int32","value":655}}}},"update":null,"merge_into_fresh":true}},{{"name":"{WITNESS_B_NAME}","initial_state":null,"checkpoint":{{"sum_distance":{{"dtype":"float16","value":2048.0}},"total":{{"dtype":"int32","value":1000}}}},"update":{{"sample_rate":48000,"reference":[0.25,0.5,0.25,-0.25,-0.5,-0.25,0.125,-0.125],"estimate":[0.25,0.375,0.125,-0.125,-0.375,-0.25,0.0,-0.125]}},"merge_into_fresh":true}},{{"name":"{WITNESS_C_NAME}","initial_state":{{"sum_distance":{{"dtype":"float64","value":0.5}},"total":{{"dtype":"int64","value":1}}}},"checkpoint":{{"sum_distance":{{"dtype":"float16","value":"nan"}},"total":{{"dtype":"float32","value":-1.5}}}},"update":null,"merge_into_fresh":true}}]}}"#
    )
}

fn canonical_recipe_sha256() -> String {
    sha256_hex(canonical_recipe_json().as_bytes())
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
        return Err(format!("{context}: expected dtype torch.float64, observed {dtype}"));
    }
    check_empty_array(scalar, "shape", context)?;
    if req_bool(scalar, "is_integer", context)? {
        return Err(format!("{context}: expected floating-point scalar, observed is_integer=true"));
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
        return Err(format!("{context}: invalid float hex representation {py_hex:?}"));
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
        return Err(format!("{context}: expected dtype torch.int64, observed {dtype}"));
    }
    check_empty_array(scalar, "shape", context)?;
    if !req_bool(scalar, "is_integer", context)? {
        return Err(format!("{context}: expected integer scalar, observed is_integer=false"));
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
    let (sum_val, sum_bits) =
        check_float64_scalar(field(snapshot, "sum_distance", context)?, &format!("{context}.sum_distance"))?;
    let total_val =
        check_int64_scalar(field(snapshot, "total", context)?, &format!("{context}.total"))?;
    Ok((sum_val, sum_bits, total_val))
}

fn verify_metric_state_observation(raw_json: &str) -> Result<(), String> {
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

    for key in [
        "torchzimtohrli_version",
        "torch_version",
        "torchmetrics_version",
        "python_version",
    ] {
        if req_str(&root, key, "observation")?.is_empty() {
            return Err(format!("observation.{key}: expected non-empty provenance string"));
        }
    }
    let module_sha = req_str(&root, "metric_module_sha256", "observation")?;
    if !is_lower_hex_64(module_sha) {
        return Err(format!(
            "observation.metric_module_sha256: expected 64-hex SHA-256, observed {module_sha:?}"
        ));
    }

    let cases = field(&root, "cases", "observation")?
        .as_array()
        .ok_or_else(|| "observation.cases: expected array".to_owned())?;
    if cases.len() != 3 {
        return Err(format!("observation.cases: expected 3 witnesses, observed {}", cases.len()));
    }

    verify_witness_a(&cases[0])?;
    verify_witness_b(&cases[1])?;
    verify_witness_c(&cases[2])?;
    Ok(())
}

fn verify_witness_a(case: &Value) -> Result<(), String> {
    let ctx = WITNESS_A_NAME;
    let name = req_str(case, "name", ctx)?;
    if name != WITNESS_A_NAME {
        return Err(format!("{ctx}: expected case name {WITNESS_A_NAME}, observed {name}"));
    }

    let load = field(case, "load", ctx)?;
    if req_bool(load, "rejected", &format!("{ctx}.load"))? {
        return Err(format!("{ctx}: expected valid narrow checkpoint load to succeed"));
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
        return Err(format!("{ctx}: expected case name {WITNESS_B_NAME}, observed {name}"));
    }

    let load = field(case, "load", ctx)?;
    if req_bool(load, "rejected", &format!("{ctx}.load"))? {
        return Err(format!("{ctx}: expected valid narrow checkpoint load to succeed"));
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
        return Err(format!("{uctx}: expected update(estimate, reference) to succeed"));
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

    let (updated_sum, updated_bits, updated_total) =
        check_canonical_snapshot(field(update, "after_update", &uctx)?, &format!("{uctx}.after_update"))?;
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
    let delta_bits = req_str(delta_obj, "f64_bits_hex", &format!("{uctx}.delta_sum_distance"))?;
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
        return Err(format!("{ctx}: expected case name {WITNESS_C_NAME}, observed {name}"));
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
        return Err(format!("{ctx}.load: expected non-empty rejection error details"));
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

#[test]
fn ieee_binary16_rounding_matches_witness_expectations() {
    // Witness A: 65500.0 rounds to 65504.0 (0x1.ffc0000000000p+15) in IEEE-754 binary16.
    let widened_a = round_normal_to_binary16_as_f64(WITNESS_A_INPUT_F64);
    assert_eq!(widened_a, WITNESS_A_EXPECTED_WIDENED_F64);
    assert_eq!(format!("{:016x}", widened_a.to_bits()), WITNESS_A_EXPECTED_BITS_HEX);

    // Witness B: at 2048.0, binary16 ULP is 2.0, so a distance in (0, 1) rounds away to 0.0
    // if sum_distance is downgraded to float16, while remaining exact in float64.
    let live_delta: f64 = 6.151199340820312e-05;
    assert_eq!(
        round_normal_to_binary16_as_f64(WITNESS_B_LOADED_F64 + live_delta),
        WITNESS_B_LOADED_F64
    );
    assert!(WITNESS_B_LOADED_F64 + live_delta > WITNESS_B_LOADED_F64);

    assert_eq!(
        sha256_f32_le(&WITNESS_B_REFERENCE),
        "20d79fc476c49426f65c8122df57c661f2689a62699b7537b04c9c45cc128e67"
    );
    assert_eq!(
        sha256_f32_le(&WITNESS_B_ESTIMATE),
        "192b72482703b9d5c256883a6fdd40c0d37efd391728afb7f09585747af99ed6"
    );
}

#[test]
fn pinned_live_observation_passes_and_planted_mistakes_are_rejected() {
    // 1. Live observation from torchzimtohrli/tools/observe_metric_state.py passes cleanly.
    assert_eq!(verify_metric_state_observation(PINNED_LIVE_OBSERVATION_JSON), Ok(()));

    let baseline = parse_unique_str(PINNED_LIVE_OBSERVATION_JSON).unwrap();

    // Planted negative control 1a: Witness A float16/int32 dtype downgrade (pre-fix #303).
    let mut downgrade_a = baseline.clone();
    downgrade_a["cases"][0]["after_load"]["metric_dtype"] = json!("torch.float16");
    downgrade_a["cases"][0]["after_load"]["sum_distance"]["dtype"] = json!("torch.float16");
    downgrade_a["cases"][0]["after_load"]["total"]["dtype"] = json!("torch.int32");
    let err = verify_metric_state_observation(&downgrade_a.to_string()).unwrap_err();
    assert!(err.contains("torch.float64"), "unexpected error: {err}");

    // Planted negative control 1b: Witness A single-field int32 downgrade on total.
    let mut downgrade_a_total = baseline.clone();
    downgrade_a_total["cases"][0]["after_load"]["total"]["dtype"] = json!("torch.int32");
    let err = verify_metric_state_observation(&downgrade_a_total.to_string()).unwrap_err();
    assert!(err.contains("torch.int64"), "unexpected error: {err}");

    // Planted negative control 1c: Witness A unrounded value (65500.0 instead of binary16 65504.0).
    let mut unrounded_a = baseline.clone();
    unrounded_a["cases"][0]["after_load"]["sum_distance"]["value"] = json!(65500.0);
    unrounded_a["cases"][0]["after_load"]["sum_distance"]["decimal"] = json!("65500.0");
    unrounded_a["cases"][0]["after_load"]["sum_distance"]["f64_bits_hex"] =
        json!(format!("{:016x}", 65500.0_f64.to_bits()));
    assert!(verify_metric_state_observation(&unrounded_a.to_string()).is_err());

    // Planted negative control 2a: Witness B zero accumulation delta (float16 rounding collapse).
    let mut zero_delta_b = baseline.clone();
    zero_delta_b["cases"][1]["update"]["after_update"]["sum_distance"]["value"] = json!(2048.0);
    zero_delta_b["cases"][1]["update"]["after_update"]["sum_distance"]["decimal"] = json!("2048.0");
    zero_delta_b["cases"][1]["update"]["after_update"]["sum_distance"]["hex"] =
        json!("0x1.0000000000000p+11");
    zero_delta_b["cases"][1]["update"]["after_update"]["sum_distance"]["f64_bits_hex"] =
        json!(WITNESS_B_LOADED_BITS_HEX);
    zero_delta_b["cases"][1]["update"]["delta_sum_distance"]["value"] = json!(0.0);
    zero_delta_b["cases"][1]["update"]["delta_sum_distance"]["decimal"] = json!("0.0");
    zero_delta_b["cases"][1]["update"]["delta_sum_distance"]["hex"] = json!("0x0.0p+0");
    zero_delta_b["cases"][1]["update"]["delta_sum_distance"]["f64_bits_hex"] =
        json!("0000000000000000");
    zero_delta_b["cases"][1]["merge_state"]["receiver"]["sum_distance"] =
        zero_delta_b["cases"][1]["update"]["after_update"]["sum_distance"].clone();
    let err = verify_metric_state_observation(&zero_delta_b.to_string()).unwrap_err();
    assert!(err.contains("2048.0"), "unexpected error: {err}");

    // Planted negative control 2b: Witness B int32 total downgrade in merge_state receiver.
    let mut downgrade_b_merge = baseline.clone();
    downgrade_b_merge["cases"][1]["merge_state"]["receiver"]["total"]["dtype"] =
        json!("torch.int32");
    let err = verify_metric_state_observation(&downgrade_b_merge.to_string()).unwrap_err();
    assert!(err.contains("torch.int64"), "unexpected error: {err}");

    // Planted negative control 3a: Witness C silent acceptance of NaN / float32(-1.5)
    // and corrupted float32 total in merge_state (exact pre-fix #303 behavior).
    let mut silent_accept_c = baseline.clone();
    silent_accept_c["cases"][2]["load"] = json!({
        "rejected": false,
        "error_type": null,
        "error_message": null,
        "missing_keys": [],
        "unexpected_keys": []
    });
    silent_accept_c["cases"][2]["after_load"] = json!({
        "metric_dtype": "torch.float16",
        "sum_distance": {
            "dtype": "torch.float16",
            "shape": [],
            "is_integer": false,
            "is_finite": false,
            "value": null,
            "decimal": "nan",
            "hex": "nan",
            "f64_bits_hex": "7ff8000000000000"
        },
        "total": {
            "dtype": "torch.float32",
            "shape": [],
            "is_integer": false,
            "is_finite": true,
            "value": -1.5,
            "decimal": "-1.5",
            "hex": "-0x1.8000000000000p+0",
            "f64_bits_hex": "bff8000000000000"
        }
    });
    silent_accept_c["cases"][2]["merge_state"]["receiver"] =
        silent_accept_c["cases"][2]["after_load"].clone();
    let err = verify_metric_state_observation(&silent_accept_c.to_string()).unwrap_err();
    assert!(err.contains("rejected"), "unexpected error: {err}");

    // Planted negative control 3b: Witness C corrupted float32(-1.5) total in merge_state receiver
    // even when load.rejected is true (proves merge_state receiver is checked independently).
    let mut corrupted_merge_c = baseline.clone();
    corrupted_merge_c["cases"][2]["merge_state"]["receiver"]["total"] = json!({
        "dtype": "torch.float32",
        "shape": [],
        "is_integer": false,
        "is_finite": true,
        "value": -1.5,
        "decimal": "-1.5",
        "hex": "-0x1.8000000000000p+0",
        "f64_bits_hex": "bff8000000000000"
    });
    let err = verify_metric_state_observation(&corrupted_merge_c.to_string()).unwrap_err();
    assert!(err.contains("torch.int64"), "unexpected error: {err}");

    // Planted negative control 3c: Witness C non-atomic rejection (load rejected, but prior
    // sum_distance was mutated before failing).
    let mut non_atomic_c = baseline.clone();
    non_atomic_c["cases"][2]["after_load"]["sum_distance"]["value"] = json!(0.0);
    non_atomic_c["cases"][2]["after_load"]["sum_distance"]["decimal"] = json!("0.0");
    non_atomic_c["cases"][2]["after_load"]["sum_distance"]["hex"] = json!("0x0.0p+0");
    non_atomic_c["cases"][2]["after_load"]["sum_distance"]["f64_bits_hex"] =
        json!("0000000000000000");
    let err = verify_metric_state_observation(&non_atomic_c.to_string()).unwrap_err();
    assert!(err.contains("mutated prior metric state"), "unexpected error: {err}");

    // Planted negative control 4: Structural integrity (tampered recipe digest & duplicate key).
    let mut bad_recipe_sha = baseline.clone();
    bad_recipe_sha["recipe_sha256"] = json!("0".repeat(64));
    assert!(verify_metric_state_observation(&bad_recipe_sha.to_string()).is_err());

    let duplicate_key = PINNED_LIVE_OBSERVATION_JSON
        .replacen(r#""schema":"#, r#""schema":"metric-state-observation-v1","schema":"#, 1);
    assert!(verify_metric_state_observation(&duplicate_key).is_err());

    // Restoring the pinned live observation recovers Ok(()).
    assert_eq!(verify_metric_state_observation(&baseline.to_string()), Ok(()));
}

#[test]
fn verifies_live_piped_observation_and_exports_recipe_when_env_set() {
    let recipe = canonical_recipe_json();
    let parsed = parse_unique_str(&recipe).expect("canonical recipe must be valid unique-key JSON");
    assert_eq!(parsed["schema"], RECIPE_SCHEMA);
    assert_eq!(parsed["cases"].as_array().unwrap().len(), 3);

    if let Ok(path) = std::env::var("VERIFYZIMTOHRLI_WRITE_METRIC_STATE_RECIPE") {
        std::fs::write(&path, recipe.as_bytes()).expect("write canonical metric-state recipe");
    }

    if let Ok(path) = std::env::var("VERIFYZIMTOHRLI_METRIC_STATE_OBSERVATION") {
        let raw = std::fs::read_to_string(&path).expect("read supplied live observation JSON");
        verify_metric_state_observation(&raw).expect("supplied live observation failed verification");
    }
}
