#![forbid(unsafe_code)]
//! Independent Rust verifier and planted-mistake negative controls for the
//! `torchzimtohrli` `Zimtohrli` stateful metric contract:
//! - v1 (`metric-state-recipe-v1` / `metric-state-observation-v1`, replayed live
//!   against pinned PyPI `0.9.3`): `load_state_dict` `float64`/`int64` dtype
//!   preservation and atomic rejection of invalid checkpoints
//!   (<https://github.com/turian/torchzimtohrli/issues/303>,
//!   <https://github.com/turian/torchzimtohrli/pull/305>,
//!   <https://github.com/turian/verifyzimtohrli/issues/336>,
//!   <https://github.com/turian/verifyzimtohrli/issues/398>).
//! - v2 (`metric-state-recipe-v2` / `metric-state-observation-v2`, paired with
//!   <https://github.com/turian/torchzimtohrli/issues/353>, merged
//!   <https://github.com/turian/torchzimtohrli/pull/359>, sibling
//!   <https://github.com/turian/verify2fmodel/issues/353>, and tracked in
//!   <https://github.com/turian/verifyzimtohrli/issues/423>):
//!   1. `merge_state` semantic validation with atomic state & cache rollback.
//!   2. Checked `int64`/`float64` accumulation and `(sum_distance > 0, total == 0)`
//!      invariant (paired with Lean theorem `VerifyZimtohrli.metric_state_checked_addition_contract`).
//!   3. Direct `load_state_dict(..., strict=True)` atomicity on unexpected/missing keys.
//!   4. `MetricCollection` mono-then-stereo isolation and grouped interference.
//!
//! Note: cross-rank stacked state reduction overflow is tracked separately in
//! <https://github.com/turian/torchzimtohrli/issues/361>.
//!
//! Reference probe: not applicable, because pinned Google zimtohrli has no
//! stateful TorchMetrics wrapper.

use crate::claim_provenance::{
    FIXED_VERSION, FIXED_WHEEL,
    PinPolicy, ProvenanceInput, ReleasePins, accepted_release, accepts_impossible_sums,
    is_lower_hex_64, named_recipe, sha256_hex,
};
use crate::hex::to_hex;
use crate::json::parse_unique_str;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

mod dist_sync;
mod sync_reset;
mod transforms;

pub const RECIPE_SCHEMA: &str = "metric-state-recipe-v1";
pub const OBSERVATION_SCHEMA: &str = "metric-state-observation-v1";
const CONTRACT_V2_RECIPE_SCHEMA: &str = "metric-state-recipe-v2";
pub const CONTRACT_V2_OBSERVATION_SCHEMA: &str = "metric-state-observation-v2";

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

pub const WITNESS_A_INPUT_F64: f64 = 65500.0;
pub const WITNESS_A_EXPECTED_WIDENED_F64: f64 = 65504.0;
pub const WITNESS_A_EXPECTED_BITS_HEX: &str = "40effc0000000000";
const WITNESS_A_EXPECTED_PY_HEX: &str = "0x1.ffc0000000000p+15";

/// The counts beside the loaded sums of Witness A and Witness B.
#[derive(Clone, Copy)]
struct WitnessTotals {
    a: i64,
    b: i64,
}
/// No distance exceeds 1, so neither may a sum per example. `binary16` rounds the 65500 of
/// Witness A up to 65504, which is what a run of the largest distances saves.
const POSSIBLE_TOTALS: WitnessTotals = WitnessTotals { a: 65500, b: 3000 };
/// The counts of our first recipe, which archived observations name.
const ARCHIVED_TOTALS: WitnessTotals = WitnessTotals { a: 655, b: 1000 };

pub const WITNESS_B_LOADED_F64: f64 = 2048.0;
pub const WITNESS_B_LOADED_BITS_HEX: &str = "40a0000000000000";
const WITNESS_B_SAMPLE_RATE: i64 = 48_000;

pub const WITNESS_B_REFERENCE: [f32; 8] = [0.25, 0.5, 0.25, -0.25, -0.5, -0.25, 0.125, -0.125];
pub const WITNESS_B_ESTIMATE: [f32; 8] = [0.25, 0.375, 0.125, -0.125, -0.375, -0.25, 0.0, -0.125];

const WITNESS_C_INITIAL_SUM_F64: f64 = 0.5;
const WITNESS_C_INITIAL_SUM_BITS_HEX: &str = "3fe0000000000000";
const WITNESS_C_INITIAL_TOTAL: i64 = 1;

// Contract v2 (verifyzimtohrli#423 / torchzimtohrli#359) constants.
const V2_MERGE_PRIOR_SUM_F64: f64 = 0.5;
const V2_MERGE_PRIOR_SUM_BITS_HEX: &str = "3fe0000000000000";
const V2_MERGE_PRIOR_TOTAL: i64 = 2;
const V2_MERGE_PRIOR_UPDATE_COUNT: i64 = 1;
const V2_MERGE_PRIOR_COMPUTE_F64: f64 = 0.25;
const V2_MERGE_PRIOR_COMPUTE_BITS_HEX: &str = "3fd0000000000000";

const V2_MERGE_CASES: [(&str, &str); 14] = [
    ("merge_nan_sum", "ValueError"),
    ("merge_pos_inf_sum", "ValueError"),
    ("merge_neg_inf_sum", "ValueError"),
    ("merge_neg_sum", "ValueError"),
    ("merge_neg_total", "ValueError"),
    ("merge_non_scalar_shape", "ValueError"),
    ("merge_inconsistent_zero_total", "ValueError"),
    ("merge_python_scalar", "TypeError"),
    ("merge_sparse_layout", "TypeError"),
    ("merge_nested_layout", "TypeError"),
    ("merge_non_canonical_dtype", "TypeError"),
    ("merge_forward_ad_dual", "RuntimeError"),
    ("merge_requires_grad", "RuntimeError"),
    ("merge_functorch_vmap", "RuntimeError"),
];

const V2_OVERFLOW_INT64_PRIOR_SUM_F64: f64 = 1.0;
const V2_OVERFLOW_INT64_PRIOR_SUM_BITS_HEX: &str = "3ff0000000000000";
const V2_OVERFLOW_INT64_PRIOR_TOTAL: i64 = i64::MAX;
const V2_OVERFLOW_INT64_PRIOR_UPDATE_COUNT: i64 = 1;
const V2_OVERFLOW_INT64_PRIOR_COMPUTE_BITS_HEX: &str = "3c00000000000000"; // exact 2^-63

const V2_SELF_MERGE_SEED_SUM_F64: f64 = 0.25;
const V2_SELF_MERGE_SEED_TOTAL: i64 = 1;
const V2_SELF_MERGE_EXPECTED_DOUBLINGS: i64 = 62;
const V2_SELF_MERGE_PRE_OVERFLOW_TOTAL: i64 = 1_i64 << 62;
const V2_SELF_MERGE_PRE_OVERFLOW_SUM_F64: f64 = (1_u64 << 60) as f64;
const V2_SELF_MERGE_PRE_OVERFLOW_SUM_BITS_HEX: &str = "43b0000000000000"; // exact 2^60

const V2_OVERFLOW_F64_PRIOR_SUM_F64: f64 = f64::MAX;
const V2_OVERFLOW_F64_PRIOR_SUM_BITS_HEX: &str = "7fefffffffffffff";
const V2_OVERFLOW_F64_PRIOR_TOTAL: i64 = 1;
const V2_OVERFLOW_F64_PRIOR_UPDATE_COUNT: i64 = 1;
const V2_OVERFLOW_F64_INC_SUM_F64: f64 = 1.0e308;

/// What a release that bounds the sum says about an impossible one.
const V2_SUM_BOUND_MESSAGE: &str = "at most 1 per example";

const V2_STRICT_PRIOR_SUM_F64: f64 = 0.75;
const V2_STRICT_PRIOR_SUM_BITS_HEX: &str = "3fe8000000000000";
const V2_STRICT_PRIOR_TOTAL: i64 = 3;
const V2_STRICT_PRIOR_UPDATE_COUNT: i64 = 2;
const V2_STRICT_PRIOR_COMPUTE_F64: f64 = 0.25;
const V2_STRICT_PRIOR_COMPUTE_BITS_HEX: &str = "3fd0000000000000";

const V2_COLLECTION_BATCH_SIZE: i64 = 2;
const V2_COLLECTION_MONO_CHANNELS: i64 = 1;
const V2_COLLECTION_STEREO_CHANNELS: i64 = 2;
const V2_COLLECTION_SAMPLES: i64 = 96;
const V2_COLLECTION_MIN_COMPUTE_GAP: f64 = 1.0e-4;

pub fn sha256_f32_le(samples: &[f32]) -> String {
    let mut hasher = Sha256::new();
    for &sample in samples {
        hasher.update(sample.to_le_bytes());
    }
    to_hex(hasher.finalize())
}

fn is_lower_hex_16(value: &str) -> bool {
    value.len() == 16
        && value
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Round a positive normal binary64 value in `[1.0, 65504.0]` to IEEE-754 binary16
/// (round-to-nearest-even) and widen back to binary64.
pub fn round_normal_to_binary16_as_f64(x: f64) -> f64 {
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

pub fn canonical_recipe_json() -> String {
    recipe_json(&POSSIBLE_TOTALS)
}

fn recipe_json(totals: &WitnessTotals) -> String {
    let WitnessTotals { a, b } = totals;
    format!(
        r#"{{"schema":"{RECIPE_SCHEMA}","cases":[{{"name":"{WITNESS_A_NAME}","initial_state":null,"checkpoint":{{"sum_distance":{{"dtype":"float16","value":65500.0}},"total":{{"dtype":"int32","value":{a}}}}},"update":null,"merge_into_fresh":true}},{{"name":"{WITNESS_B_NAME}","initial_state":null,"checkpoint":{{"sum_distance":{{"dtype":"float16","value":2048.0}},"total":{{"dtype":"int32","value":{b}}}}},"update":{{"sample_rate":48000,"reference":[0.25,0.5,0.25,-0.25,-0.5,-0.25,0.125,-0.125],"estimate":[0.25,0.375,0.125,-0.125,-0.375,-0.25,0.0,-0.125]}},"merge_into_fresh":true}},{{"name":"{WITNESS_C_NAME}","initial_state":{{"sum_distance":{{"dtype":"float64","value":0.5}},"total":{{"dtype":"int64","value":1}}}},"checkpoint":{{"sum_distance":{{"dtype":"float16","value":"nan"}},"total":{{"dtype":"float32","value":-1.5}}}},"update":null,"merge_into_fresh":true}}]}}"#
    )
}

fn canonical_recipe_sha256() -> String {
    sha256_hex(canonical_recipe_json().as_bytes())
}

pub fn canonical_contract_v2_recipe_json() -> String {
    // Compact canonical JSON recipe covering all four metric-state invariants
    // (verifyzimtohrli#423, paired with torchzimtohrli#359). Cross-rank stacked
    // state reduction overflow is tracked separately in torchzimtohrli#361.
    json!({
        "schema": CONTRACT_V2_RECIPE_SCHEMA,
        "merge_state_validation": {
            "prior_state": {
                "sum_distance": {"dtype": "float64", "value": V2_MERGE_PRIOR_SUM_F64},
                "total": {"dtype": "int64", "value": V2_MERGE_PRIOR_TOTAL},
                "update_count": V2_MERGE_PRIOR_UPDATE_COUNT,
                "populate_compute_cache": true
            },
            "cases": [
                {"name": "merge_nan_sum", "incoming": {"sum_distance": {"kind": "tensor", "dtype": "float64", "shape": [], "value": "nan"}, "total": {"kind": "tensor", "dtype": "int64", "shape": [], "value": 1}}},
                {"name": "merge_pos_inf_sum", "incoming": {"sum_distance": {"kind": "tensor", "dtype": "float64", "shape": [], "value": "inf"}, "total": {"kind": "tensor", "dtype": "int64", "shape": [], "value": 1}}},
                {"name": "merge_neg_inf_sum", "incoming": {"sum_distance": {"kind": "tensor", "dtype": "float64", "shape": [], "value": "-inf"}, "total": {"kind": "tensor", "dtype": "int64", "shape": [], "value": 1}}},
                {"name": "merge_neg_sum", "incoming": {"sum_distance": {"kind": "tensor", "dtype": "float64", "shape": [], "value": -0.25}, "total": {"kind": "tensor", "dtype": "int64", "shape": [], "value": 1}}},
                {"name": "merge_neg_total", "incoming": {"sum_distance": {"kind": "tensor", "dtype": "float64", "shape": [], "value": 0.25}, "total": {"kind": "tensor", "dtype": "int64", "shape": [], "value": -1}}},
                {"name": "merge_non_scalar_shape", "incoming": {"sum_distance": {"kind": "tensor", "dtype": "float64", "shape": [1], "value": [0.25]}, "total": {"kind": "tensor", "dtype": "int64", "shape": [], "value": 1}}},
                {"name": "merge_inconsistent_zero_total", "incoming": {"sum_distance": {"kind": "tensor", "dtype": "float64", "shape": [], "value": 1.0}, "total": {"kind": "tensor", "dtype": "int64", "shape": [], "value": 0}}},
                {"name": "merge_python_scalar", "incoming": {"sum_distance": {"kind": "python_float", "value": 0.25}, "total": {"kind": "python_int", "value": 1}}},
                {"name": "merge_sparse_layout", "incoming": {"sum_distance": {"kind": "sparse_coo", "dtype": "float64", "value": 0.25}, "total": {"kind": "tensor", "dtype": "int64", "shape": [], "value": 1}}},
                {"name": "merge_nested_layout", "incoming": {"sum_distance": {"kind": "nested_tensor", "dtype": "float64", "value": [0.25]}, "total": {"kind": "tensor", "dtype": "int64", "shape": [], "value": 1}}},
                {"name": "merge_non_canonical_dtype", "incoming": {"sum_distance": {"kind": "tensor", "dtype": "float32", "shape": [], "value": 0.25}, "total": {"kind": "tensor", "dtype": "int32", "shape": [], "value": 1}}},
                {"name": "merge_forward_ad_dual", "incoming": {"sum_distance": {"kind": "forward_ad_dual", "dtype": "float64", "primal": 0.25, "tangent": 1.0}, "total": {"kind": "tensor", "dtype": "int64", "shape": [], "value": 1}}},
                {"name": "merge_requires_grad", "incoming": {"sum_distance": {"kind": "requires_grad_tensor", "dtype": "float64", "value": 0.25}, "total": {"kind": "tensor", "dtype": "int64", "shape": [], "value": 1}}},
                {"name": "merge_functorch_vmap", "incoming": {"sum_distance": {"kind": "functorch_vmap", "dtype": "float64", "value": 0.25}, "total": {"kind": "tensor", "dtype": "int64", "shape": [], "value": 1}}}
            ]
        },
        "checked_accumulation": {
            "int64_max_update_overflow": {
                "prior_state": {
                    "sum_distance": {"dtype": "float64", "value": V2_OVERFLOW_INT64_PRIOR_SUM_F64},
                    "total": {"dtype": "int64", "value": V2_OVERFLOW_INT64_PRIOR_TOTAL},
                    "update_count": V2_OVERFLOW_INT64_PRIOR_UPDATE_COUNT,
                    "populate_compute_cache": true
                },
                "update_waveforms": 1
            },
            "self_merge_63x_doubling_overflow": {
                "seed_state": {
                    "sum_distance": {"dtype": "float64", "value": V2_SELF_MERGE_SEED_SUM_F64},
                    "total": {"dtype": "int64", "value": V2_SELF_MERGE_SEED_TOTAL},
                    "update_count": 1
                },
                "populate_compute_cache_before_last_merge": true,
                "doublings": 63
            },
            "float64_sum_overflow": {
                "prior_state": {
                    "sum_distance": {"dtype": "float64", "value": V2_OVERFLOW_F64_PRIOR_SUM_F64},
                    "total": {"dtype": "int64", "value": V2_OVERFLOW_F64_PRIOR_TOTAL},
                    "update_count": V2_OVERFLOW_F64_PRIOR_UPDATE_COUNT
                },
                "incoming_sum_distance": V2_OVERFLOW_F64_INC_SUM_F64,
                "incoming_total": 1
            },
            "inconsistent_positive_sum_zero_total": {
                "prior_state": {
                    "sum_distance": {"dtype": "float64", "value": 0.0},
                    "total": {"dtype": "int64", "value": 0},
                    "update_count": 0
                },
                "compute_order": "fresh_instance_per_operation_snapshot_before_compute",
                "invalid_state": {
                    "sum_distance": {"dtype": "float64", "value": 1.0},
                    "total": {"dtype": "int64", "value": 0}
                }
            }
        },
        "strict_load_atomicity": {
            "prior_state": {
                "sum_distance": {"dtype": "float64", "value": V2_STRICT_PRIOR_SUM_F64},
                "total": {"dtype": "int64", "value": V2_STRICT_PRIOR_TOTAL},
                "update_count": V2_STRICT_PRIOR_UPDATE_COUNT,
                "populate_compute_cache": true
            },
            "unexpected_key_checkpoint": {
                "sum_distance": {"dtype": "float16", "value": 0.25},
                "total": {"dtype": "int32", "value": 2},
                "extra_key": {"dtype": "int64", "value": 0}
            },
            "missing_key_checkpoint": {
                "sum_distance": {"dtype": "float64", "value": 0.25}
            }
        },
        "metric_collection_grouping": {
            "compute_groups": false,
            "grouped_control": true,
            "members": {
                "mono": {"channel_dim": null, "channel_reduction": "mean"},
                "stereo_rms": {"channel_dim": -2, "channel_reduction": "rms"}
            },
            "mono_batch_shape": [V2_COLLECTION_BATCH_SIZE, V2_COLLECTION_MONO_CHANNELS, V2_COLLECTION_SAMPLES],
            "stereo_batch_shape": [V2_COLLECTION_BATCH_SIZE, V2_COLLECTION_STEREO_CHANNELS, V2_COLLECTION_SAMPLES]
        }
    })
    .to_string()
}

fn canonical_contract_v2_recipe_sha256() -> String {
    sha256_hex(canonical_contract_v2_recipe_json().as_bytes())
}

const V1_RELEASE: ReleasePins = ReleasePins {
    version: PINNED_VERSION,
    wheel: PINNED_WHEEL_SHA256,
    observer: PINNED_OBSERVER_SHA256,
    module: Some(PINNED_METRIC_MODULE_SHA256),
    helper: PINNED_INSTALLATION_HELPER_SHA256,
};

const V2_RELEASE: ReleasePins = ReleasePins {
    version: "0.9.4",
    wheel: "3b2d98b407a057cbdade2dfde1fb3719484bd83d6afc34a3d22853cfa9d70cd1",
    observer: "061f4ae20857ed2b9babcb03a3dbd04c27e0476a53c179e7fd3fb0f7d78c1f79",
    module: Some("04876d3d3d6196ea8c272170244ec5d50dd34184a479ad47442a0d6d76a62f03"),
    helper: PINNED_INSTALLATION_HELPER_SHA256,
};

/// What a release that bounds the sum says about the overflow case.
const REFUSED_SUM: &str = "Inconsistent incoming state: 'sum_distance' (1e+308) must be at most 1 per example, but 'total' is 1";

/// The published release that keeps the states of a collection apart, read by the same observer.
const V2_FIXED: ReleasePins = ReleasePins {
    version: FIXED_VERSION,
    wheel: FIXED_WHEEL,
    module: Some("06d17b50ae2f2e2a10856c8f1967d834e93b796c259d94b85fcd02cd951c60bb"),
    helper: sync_reset::HELPER,
    ..V2_RELEASE
};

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
        return Err(format!(
            "{context}.{key}: expected integer, got float {value}"
        ));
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
        return Err(format!(
            "{context}.{key}: expected empty array, got {items:?}"
        ));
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

fn verify_witness_a(case: &Value, total: i64) -> Result<(), String> {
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
    if total_val != total {
        return Err(format!(
            "{ctx}.after_load.total: expected {total}, observed {total_val}"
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
            "{ctx}.merge_state: expected merge_state to succeed"
        ));
    }
    let (recv_sum, recv_bits, recv_total) = check_canonical_snapshot(
        field(merge, "receiver", &format!("{ctx}.merge_state"))?,
        &format!("{ctx}.merge_state.receiver"),
    )?;
    if recv_sum.to_bits() != expected_widened.to_bits()
        || recv_bits != WITNESS_A_EXPECTED_BITS_HEX
        || recv_total != total
    {
        return Err(format!(
            "{ctx}.merge_state.receiver: expected ({expected_widened}, {total}), observed ({recv_sum}, {recv_total})"
        ));
    }
    Ok(())
}

fn verify_witness_b(case: &Value, total: i64) -> Result<(), String> {
    let total_after_update = total + 1;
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

    let (loaded_sum, loaded_bits, loaded_total) = check_canonical_snapshot(
        field(case, "after_load", ctx)?,
        &format!("{ctx}.after_load"),
    )?;
    if loaded_sum.to_bits() != WITNESS_B_LOADED_F64.to_bits()
        || loaded_bits != WITNESS_B_LOADED_BITS_HEX
        || loaded_total != total
    {
        return Err(format!(
            "{ctx}.after_load: expected ({WITNESS_B_LOADED_F64}, {total}), observed ({loaded_sum}, {loaded_total})"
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
    if updated_total != total_after_update {
        return Err(format!(
            "{uctx}.after_update.total: expected {total_after_update}, observed {updated_total}"
        ));
    }
    if req_i64(update, "delta_total", &uctx)? != 1 {
        return Err(format!("{uctx}.delta_total: expected 1"));
    }

    let delta_obj = field(update, "delta_sum_distance", &uctx)?;
    if !req_bool(
        delta_obj,
        "is_finite",
        &format!("{uctx}.delta_sum_distance"),
    )? {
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
        return Err(format!(
            "{ctx}.merge_state: expected merge_state to succeed"
        ));
    }
    let (recv_sum, recv_bits, recv_total) = check_canonical_snapshot(
        field(merge, "receiver", &format!("{ctx}.merge_state"))?,
        &format!("{ctx}.merge_state.receiver"),
    )?;
    if recv_sum.to_bits() != updated_sum.to_bits()
        || recv_bits != updated_bits
        || recv_total != total_after_update
    {
        return Err(format!(
            "{ctx}.merge_state.receiver: expected ({updated_sum}, {total_after_update}), observed ({recv_sum}, {recv_total})"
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

pub fn verify_metric_state_observation(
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

    let obs_version = req_str(&root, "torchzimtohrli_version", "observation")?;
    let observed_recipe_sha = req_str(&root, "recipe_sha256", "observation")?;
    let totals = named_recipe(
        observed_recipe_sha,
        obs_version,
        |totals| recipe_json(totals).into_bytes(),
        POSSIBLE_TOTALS,
        ARCHIVED_TOTALS,
    )
    .ok_or_else(|| {
        format!(
            "observation.recipe_sha256: expected {}, observed {observed_recipe_sha}",
            canonical_recipe_sha256()
        )
    })?;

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

    V1_RELEASE.verify(obs_version, Some(module_sha), cli, pin_policy)?;

    let cases = field(&root, "cases", "observation")?
        .as_array()
        .ok_or_else(|| "observation.cases: expected array".to_owned())?;
    if cases.len() != 3 {
        return Err(format!(
            "observation.cases: expected 3 witnesses, observed {}",
            cases.len()
        ));
    }

    verify_witness_a(&cases[0], totals.a)?;
    verify_witness_b(&cases[1], totals.b)?;
    verify_witness_c(&cases[2])?;
    Ok(())
}

fn synthetic_valid_observation(totals: &WitnessTotals) -> Value {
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
        totals.a,
    );
    let after_b_load = snap(
        f64_scalar(WITNESS_B_LOADED_F64, "0x1.0000000000000p+11"),
        totals.b,
    );
    let after_b_update = snap(
        f64_scalar(updated_sum, "0x1.0000008100000p+11"),
        totals.b + 1,
    );
    let prior_c = snap(
        f64_scalar(WITNESS_C_INITIAL_SUM_F64, "0x1.0000000000000p-1"),
        WITNESS_C_INITIAL_TOTAL,
    );

    json!({
        "schema": OBSERVATION_SCHEMA,
        "recipe_sha256": sha256_hex(recipe_json(totals).as_bytes()),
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

pub fn run_controls() -> Result<(usize, usize), String> {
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

    // Positive: an archived observation of the first recipe stays readable.
    let archived = synthetic_valid_observation(&ARCHIVED_TOTALS);
    let prov = pinned_provenance();
    verify_metric_state_observation(&archived.to_string(), &prov, PinPolicy::PinnedRelease)?;
    positive += 1;

    // Positive 2: valid synthetic 0.9.3 observation passes under both PinnedRelease and CandidateFormat.
    let baseline = synthetic_valid_observation(&POSSIBLE_TOTALS);
    let baseline_str = baseline.to_string();
    verify_metric_state_observation(&baseline_str, &prov, PinPolicy::PinnedRelease)?;
    verify_metric_state_observation(
        &baseline_str,
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
    )?;
    positive += 1;

    let mut expect_err = |label: &str,
                          raw: &str,
                          cli: &ProvenanceInput,
                          policy: PinPolicy,
                          needle: &str|
     -> Result<(), String> {
        match verify_metric_state_observation(raw, cli, policy) {
            Ok(()) => Err(format!(
                "planted negative control '{label}' unexpectedly passed"
            )),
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

    // A later release must refuse the sums of the first recipe, so it may not name that recipe.
    let mut later = archived.clone();
    later["torchzimtohrli_version"] = json!("0.9.9");
    expect_err(
        "archived_recipe_from_a_later_release",
        &later.to_string(),
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
        "recipe_sha256",
    )?;
    // Each recipe requires its own counts.
    for (label, cases_of, recipe_of) in [
        ("archived_counts_under_the_current_recipe", &archived, &baseline),
        ("current_counts_under_the_archived_recipe", &baseline, &archived),
    ] {
        let mut bad = cases_of.clone();
        bad["recipe_sha256"] = recipe_of["recipe_sha256"].clone();
        expect_err(label, &bad.to_string(), &prov, PinPolicy::PinnedRelease, "after_load.total")?;
    }

    // Negative 1: Witness A float16/int32 downgrade.
    let mut bad = baseline.clone();
    bad["cases"][0]["after_load"]["sum_distance"]["dtype"] = json!("torch.float16");
    expect_err(
        "witness_a_f16",
        &bad.to_string(),
        &prov,
        PinPolicy::PinnedRelease,
        "torch.float64",
    )?;

    // Negative 2: Witness A int32 total downgrade.
    let mut bad = baseline.clone();
    bad["cases"][0]["after_load"]["total"]["dtype"] = json!("torch.int32");
    expect_err(
        "witness_a_i32",
        &bad.to_string(),
        &prov,
        PinPolicy::PinnedRelease,
        "torch.int64",
    )?;

    // Negative 3: Witness A unrounded 65500.0.
    let mut bad = baseline.clone();
    bad["cases"][0]["after_load"]["sum_distance"]["value"] = json!(65500.0);
    bad["cases"][0]["after_load"]["sum_distance"]["f64_bits_hex"] =
        json!(format!("{:016x}", 65500.0_f64.to_bits()));
    expect_err(
        "witness_a_unrounded",
        &bad.to_string(),
        &prov,
        PinPolicy::PinnedRelease,
        "binary16-widened",
    )?;

    // Negative 4: Witness B float16 zero-delta collapse.
    let mut bad = baseline.clone();
    bad["cases"][1]["update"]["after_update"]["sum_distance"]["value"] = json!(2048.0);
    bad["cases"][1]["update"]["after_update"]["sum_distance"]["f64_bits_hex"] =
        json!(WITNESS_B_LOADED_BITS_HEX);
    bad["cases"][1]["update"]["delta_sum_distance"]["value"] = json!(0.0);
    bad["cases"][1]["update"]["delta_sum_distance"]["f64_bits_hex"] = json!("0000000000000000");
    expect_err(
        "witness_b_zero_delta",
        &bad.to_string(),
        &prov,
        PinPolicy::PinnedRelease,
        "2048.0",
    )?;

    // Negative 5: Witness B merge_state receiver downgrade.
    let mut bad = baseline.clone();
    bad["cases"][1]["merge_state"]["receiver"]["total"]["dtype"] = json!("torch.int32");
    expect_err(
        "witness_b_merge_i32",
        &bad.to_string(),
        &prov,
        PinPolicy::PinnedRelease,
        "torch.int64",
    )?;

    // Negative 6: Witness C silent acceptance of NaN/float32 checkpoint.
    let mut bad = baseline.clone();
    bad["cases"][2]["load"]["rejected"] = json!(false);
    expect_err(
        "witness_c_silent_accept",
        &bad.to_string(),
        &prov,
        PinPolicy::PinnedRelease,
        "expected invalid NaN/float32 checkpoint to be rejected",
    )?;

    // Negative 7: Witness C non-atomic rejection (prior state mutated).
    let mut bad = baseline.clone();
    bad["cases"][2]["after_load"]["sum_distance"]["value"] = json!(0.0);
    bad["cases"][2]["after_load"]["sum_distance"]["f64_bits_hex"] = json!("0000000000000000");
    expect_err(
        "witness_c_non_atomic",
        &bad.to_string(),
        &prov,
        PinPolicy::PinnedRelease,
        "mutated prior metric state",
    )?;

    // Negative 8: Tampered recipe digest.
    let mut bad = baseline.clone();
    bad["recipe_sha256"] = json!("0".repeat(64));
    expect_err(
        "tampered_recipe_sha",
        &bad.to_string(),
        &prov,
        PinPolicy::PinnedRelease,
        "recipe_sha256",
    )?;

    // Negative 9: Duplicate JSON key.
    let dup = baseline_str.replacen(
        r#""schema":"#,
        r#""schema":"metric-state-observation-v1","schema":"#,
        1,
    );
    expect_err(
        "duplicate_json_key",
        &dup,
        &prov,
        PinPolicy::PinnedRelease,
        "duplicate JSON key",
    )?;

    // Negative 10: Tampered version under PinnedRelease.
    let mut bad = baseline.clone();
    bad["torchzimtohrli_version"] = json!("0.9.1");
    expect_err(
        "tampered_version",
        &bad.to_string(),
        &prov,
        PinPolicy::PinnedRelease,
        "torchzimtohrli_version mismatch",
    )?;

    // Negative 11: Tampered metric_module_sha256 under PinnedRelease.
    let mut bad = baseline.clone();
    bad["metric_module_sha256"] = json!("f".repeat(64));
    expect_err(
        "tampered_metric_module_sha",
        &bad.to_string(),
        &prov,
        PinPolicy::PinnedRelease,
        "metric_module_sha256 mismatch",
    )?;

    // Negative 12: Tampered wheel_sha256.
    let mut bad_prov = prov.clone();
    bad_prov.wheel_sha256 = Some("0".repeat(64));
    expect_err(
        "tampered_wheel_sha",
        &baseline_str,
        &bad_prov,
        PinPolicy::PinnedRelease,
        "wheel_sha256 mismatch",
    )?;

    // Negative 13: Tampered observer_sha256.
    let mut bad_prov = prov.clone();
    bad_prov.observer_sha256 = Some("0".repeat(64));
    expect_err(
        "tampered_observer_sha",
        &baseline_str,
        &bad_prov,
        PinPolicy::PinnedRelease,
        "observer_sha256 mismatch",
    )?;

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

    // -------------------------------------------------------------------------
    // Contract v2 (verifyzimtohrli#423 / torchzimtohrli#359) controls
    // -------------------------------------------------------------------------

    // Positive 4: Independent Rust arithmetic oracles for v2 bounds & counts.
    if V2_OVERFLOW_INT64_PRIOR_TOTAL.checked_add(1).is_some() {
        return Err("int64 overflow oracle failed on i64::MAX + 1".into());
    }
    let mut doubled_total = V2_SELF_MERGE_SEED_TOTAL;
    let mut doubled_sum = V2_SELF_MERGE_SEED_SUM_F64;
    let mut succeeded = 0_i64;
    for _ in 0..63 {
        if let Some(next) = doubled_total.checked_add(doubled_total) {
            doubled_total = next;
            doubled_sum += doubled_sum;
            succeeded += 1;
        } else {
            break;
        }
    }
    if succeeded != 62
        || V2_SELF_MERGE_EXPECTED_DOUBLINGS != 62
        || doubled_total != (1_i64 << 62)
        || doubled_sum.to_bits() != 0x43b0_0000_0000_0000
        || doubled_total != V2_SELF_MERGE_PRE_OVERFLOW_TOTAL
        || doubled_sum.to_bits() != V2_SELF_MERGE_PRE_OVERFLOW_SUM_F64.to_bits()
        || doubled_total.checked_add(doubled_total).is_some()
    {
        return Err("self-merge 63x doubling oracle mismatch".into());
    }
    let inv_i64_max = 1.0_f64 / (V2_OVERFLOW_INT64_PRIOR_TOTAL as f64);
    if format!("{:016x}", inv_i64_max.to_bits()) != V2_OVERFLOW_INT64_PRIOR_COMPUTE_BITS_HEX {
        return Err("1.0 / i64::MAX binary64 bit oracle mismatch".into());
    }
    if (V2_OVERFLOW_F64_PRIOR_SUM_F64 + V2_OVERFLOW_F64_INC_SUM_F64).is_finite() {
        return Err("float64 overflow oracle failed on f64::MAX + 1e308".into());
    }
    if V2_COLLECTION_BATCH_SIZE * V2_COLLECTION_MONO_CHANNELS
        + V2_COLLECTION_BATCH_SIZE * V2_COLLECTION_STEREO_CHANNELS
        != 6
        || V2_COLLECTION_BATCH_SIZE + V2_COLLECTION_BATCH_SIZE != 4
    {
        return Err("MetricCollection waveform count oracle mismatch".into());
    }
    positive += 1;

    // Positive 5: Valid synthetic v2 observation passes under CandidateFormat.
    let v2_baseline = synthetic_valid_contract_v2_observation();
    let v2_baseline_str = v2_baseline.to_string();
    verify_metric_state_contract_v2_observation(
        &v2_baseline_str,
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
    )?;
    positive += 1;

    let mut expect_v2_err = |label: &str,
                             raw: &str,
                             cli: &ProvenanceInput,
                             policy: PinPolicy,
                             needle: &str|
     -> Result<(), String> {
        match verify_metric_state_contract_v2_observation(raw, cli, policy) {
            Ok(()) => Err(format!(
                "planted v2 negative control '{label}' unexpectedly passed"
            )),
            Err(err) => {
                if !needle.is_empty() && !err.contains(needle) {
                    return Err(format!(
                        "planted v2 negative control '{label}' failed with unexpected error {err:?} (expected substring {needle:?})"
                    ));
                }
                negative += 1;
                Ok(())
            }
        }
    };

    // Keep the two historical release identities separate even with a valid v2 observation.
    let v2_prov = ProvenanceInput {
        wheel_sha256: Some(V2_RELEASE.wheel.into()),
        observer_sha256: Some(V2_RELEASE.observer.into()),
        installation_helper_sha256: Some(PINNED_INSTALLATION_HELPER_SHA256.into()),
    };
    let mut published = v2_baseline.clone();
    published["torchzimtohrli_version"] = json!(V2_RELEASE.version);
    published["metric_module_sha256"] = json!(V2_RELEASE.module);
    let mono = published["metric_collection_grouping"]["standalone"]["mono"].clone();
    published["grouped_collection"]["compute_group_count"] = json!(1);
    published["grouped_collection"]["collection"]["stereo_rms"] = mono;
    let published_raw = published.to_string();
    verify_metric_state_contract_v2_observation(
        &published_raw,
        &v2_prov,
        PinPolicy::PinnedRelease,
    )?;
    positive += 1;
    for (label, field, value) in [
        (
            "wrong_version",
            "torchzimtohrli_version",
            V1_RELEASE.version,
        ),
        ("wrong_module", "metric_module_sha256", PINNED_METRIC_MODULE_SHA256),
    ] {
        let mut bad = published.clone();
        bad[field] = json!(value);
        expect_v2_err(
            label,
            &bad.to_string(),
            &v2_prov,
            PinPolicy::PinnedRelease,
            field,
        )?;
    }
    for (label, bad, needle) in [
        (
            "v1_wheel",
            ProvenanceInput {
                wheel_sha256: Some(V1_RELEASE.wheel.into()),
                ..v2_prov.clone()
            },
            "wheel_sha256 mismatch",
        ),
        (
            "v1_observer",
            ProvenanceInput {
                observer_sha256: Some(V1_RELEASE.observer.into()),
                ..v2_prov.clone()
            },
            "observer_sha256 mismatch",
        ),
        (
            "missing_helper",
            ProvenanceInput {
                installation_helper_sha256: None,
                ..v2_prov.clone()
            },
            "missing CLI installation helper",
        ),
    ] {
        expect_v2_err(
            label,
            &published_raw,
            &bad,
            PinPolicy::PinnedRelease,
            needle,
        )?;
    }
    expect_v2_err(
        "v2_development_version",
        &v2_baseline_str,
        &v2_prov,
        PinPolicy::PinnedRelease,
        "torchzimtohrli_version mismatch",
    )?;

    // Negative 17: merge_state silently accepts NaN.
    let mut bad = v2_baseline.clone();
    bad["merge_state_validation"][0]["merge"]["rejected"] = json!(false);
    expect_v2_err(
        "v2_merge_accept_nan",
        &bad.to_string(),
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
        "expected rejection",
    )?;

    // Negative 18: merge_state raises wrong error type (ValueError instead of TypeError) for Python scalar.
    let mut bad = v2_baseline.clone();
    bad["merge_state_validation"][7]["merge"]["error_type"] = json!("ValueError");
    expect_v2_err(
        "v2_merge_wrong_error_type",
        &bad.to_string(),
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
        "expected error_type TypeError",
    )?;

    // Negative 19: merge_state silently accepts forward-AD dual tensor.
    let mut bad = v2_baseline.clone();
    bad["merge_state_validation"][11]["merge"]["rejected"] = json!(false);
    expect_v2_err(
        "v2_merge_accept_dual_tensor",
        &bad.to_string(),
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
        "expected rejection",
    )?;

    // Negative 20: merge_state silently accepts grad-tracking tensor.
    let mut bad = v2_baseline.clone();
    bad["merge_state_validation"][12]["merge"]["rejected"] = json!(false);
    expect_v2_err(
        "v2_merge_accept_requires_grad",
        &bad.to_string(),
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
        "expected rejection",
    )?;

    // Negative 21: merge_state silently accepts functorch vmap tensor.
    let mut bad = v2_baseline.clone();
    bad["merge_state_validation"][13]["merge"]["rejected"] = json!(false);
    expect_v2_err(
        "v2_merge_accept_functorch",
        &bad.to_string(),
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
        "expected rejection",
    )?;

    // Negative 22: merge_state rejects NaN but clears cached _computed (non-atomic cache).
    let mut bad = v2_baseline.clone();
    bad["merge_state_validation"][0]["after"]["cached_compute"] = json!({
        "present": false,
        "is_nan": false,
        "is_finite": false,
        "is_pos_inf": false,
        "is_neg_inf": false,
        "value": Value::Null,
        "f64_bits_hex": Value::Null
    });
    expect_v2_err(
        "v2_merge_cache_cleared",
        &bad.to_string(),
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
        "mutated receiver state or cached compute",
    )?;

    // Negative 23: merge_state rejects non-canonical dtype but mutates receiver total.
    let mut bad = v2_baseline.clone();
    bad["merge_state_validation"][10]["after"]["total"]["value"] = json!(3);
    bad["merge_state_validation"][10]["after"]["total"]["decimal"] = json!("3");
    expect_v2_err(
        "v2_merge_state_mutated",
        &bad.to_string(),
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
        "mutated receiver state or cached compute",
    )?;

    // Negative 24: total = i64::MAX + update wraps silently to i64::MIN instead of OverflowError.
    let mut bad = v2_baseline.clone();
    bad["checked_accumulation"]["int64_max_update_overflow"]["operation"]["rejected"] =
        json!(false);
    bad["checked_accumulation"]["int64_max_update_overflow"]["after"]["total"]["value"] =
        json!(i64::MIN);
    bad["checked_accumulation"]["int64_max_update_overflow"]["after"]["total"]["decimal"] =
        json!(i64::MIN.to_string());
    expect_v2_err(
        "v2_int64_wrap_update",
        &bad.to_string(),
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
        "expected rejection",
    )?;

    // Negative 25: 63rd self-merge doubling wraps silently instead of OverflowError.
    let mut bad = v2_baseline.clone();
    bad["checked_accumulation"]["self_merge_63x_doubling_overflow"]["merge_63rd"]["rejected"] =
        json!(false);
    expect_v2_err(
        "v2_self_merge_63x_wrap",
        &bad.to_string(),
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
        "expected rejection",
    )?;

    // Negative 26: f64::MAX + 1e308 overflows silently instead of OverflowError.
    let mut bad = v2_baseline.clone();
    bad["checked_accumulation"]["float64_sum_overflow"]["operation"]["rejected"] = json!(false);
    expect_v2_err(
        "v2_float64_overflow_accept",
        &bad.to_string(),
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
        "expected rejection",
    )?;

    // A release that bounds the sum refuses the same merge as impossible. It may not reach
    // the overflow, refuse for another reason, accept the merge or change its totals. A
    // release up to 0.9.7 may not claim the bound.
    let mut bounded = v2_baseline.clone();
    bounded["torchzimtohrli_version"] = json!("0.9.9");
    bounded["checked_accumulation"]["float64_sum_overflow"]["operation"] =
        json!({"rejected": true, "error_type": "ValueError", "error_message": REFUSED_SUM});
    verify_metric_state_contract_v2_observation(
        &bounded.to_string(),
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
    )?;
    positive += 1;
    let overflow = &v2_baseline["checked_accumulation"]["float64_sum_overflow"]["operation"];
    for (label, pointer, value, needle) in [
        ("v2_later_overflow", "/operation", overflow.clone(), "expected error_type ValueError"),
        (
            "v2_later_other_refusal",
            "/operation/error_message",
            json!("Expected finite non-negative incoming 'sum_distance' state, got 1e+308"),
            "expected a refusal of the impossible sum",
        ),
        ("v2_later_accepts", "/operation/rejected", json!(false), "expected rejection"),
        ("v2_later_mutates", "/after/update_count", json!(2), "rejected float64 overflow mutated"),
    ] {
        let mut bad = bounded.clone();
        let row = &mut bad["checked_accumulation"]["float64_sum_overflow"];
        *row.pointer_mut(pointer).ok_or("missing control field")? = value;
        expect_v2_err(
            label,
            &bad.to_string(),
            &ProvenanceInput::default(),
            PinPolicy::CandidateFormat,
            needle,
        )?;
    }
    // The bound holds for every later release, not only for the next one.
    let mut bad = v2_baseline.clone();
    bad["torchzimtohrli_version"] = json!("0.10.0");
    expect_v2_err(
        "v2_much_later_overflow",
        &bad.to_string(),
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
        "expected error_type ValueError",
    )?;
    let mut bad = bounded.clone();
    bad["torchzimtohrli_version"] = json!("0.9.7");
    expect_v2_err(
        "v2_published_claims_the_bound",
        &bad.to_string(),
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
        "expected error_type OverflowError",
    )?;

    // Negative 27: inconsistent (sum_distance = 1.0, total = 0) accepted & compute() returns +inf.
    let mut bad = v2_baseline.clone();
    bad["checked_accumulation"]["inconsistent_positive_sum_zero_total"]["load_inconsistent"]["rejected"] =
        json!(false);
    bad["checked_accumulation"]["inconsistent_positive_sum_zero_total"]["compute_after_load"] = json!({
        "present": true,
        "is_nan": false,
        "is_finite": false,
        "is_pos_inf": true,
        "is_neg_inf": false,
        "value": Value::Null,
        "f64_bits_hex": Value::Null
    });
    expect_v2_err(
        "v2_inconsistent_sum_zero_total_inf",
        &bad.to_string(),
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
        "expected rejection",
    )?;

    // Negative 28: inconsistent (sum_distance = 1.0, total = 0) returns +inf even if load claims rejected.
    let mut bad = v2_baseline.clone();
    bad["checked_accumulation"]["inconsistent_positive_sum_zero_total"]["compute_after_load"] = json!({
        "present": true,
        "is_nan": false,
        "is_finite": false,
        "is_pos_inf": true,
        "is_neg_inf": false,
        "value": Value::Null,
        "f64_bits_hex": Value::Null
    });
    expect_v2_err(
        "v2_inconsistent_compute_pos_inf",
        &bad.to_string(),
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
        "expected NaN sentinel",
    )?;

    // Negative 29: direct load_state_dict(..., strict=True) with unexpected key mutates state before failing.
    let mut bad = v2_baseline.clone();
    bad["strict_load_atomicity"]["unexpected_key"]["after"]["sum_distance"]["value"] = json!(0.25);
    bad["strict_load_atomicity"]["unexpected_key"]["after"]["sum_distance"]["decimal"] =
        json!("0.25");
    bad["strict_load_atomicity"]["unexpected_key"]["after"]["sum_distance"]["hex"] =
        json!("0x1.0000000000000p-2");
    bad["strict_load_atomicity"]["unexpected_key"]["after"]["sum_distance"]["f64_bits_hex"] =
        json!("3fd0000000000000");
    bad["strict_load_atomicity"]["unexpected_key"]["after"]["total"]["value"] = json!(2);
    bad["strict_load_atomicity"]["unexpected_key"]["after"]["total"]["decimal"] = json!("2");
    expect_v2_err(
        "v2_strict_unexpected_key_mutated",
        &bad.to_string(),
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
        "mutated prior state or cached compute",
    )?;

    // Negative 30: direct load_state_dict(..., strict=True) with missing key clears cached _computed.
    let mut bad = v2_baseline.clone();
    bad["strict_load_atomicity"]["missing_key"]["after"]["cached_compute"] = json!({
        "present": false,
        "is_nan": false,
        "is_finite": false,
        "is_pos_inf": false,
        "is_neg_inf": false,
        "value": Value::Null,
        "f64_bits_hex": Value::Null
    });
    expect_v2_err(
        "v2_strict_missing_key_cache_cleared",
        &bad.to_string(),
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
        "mutated prior state or cached compute",
    )?;

    // Negative 31: MetricCollection with compute_groups=True cross-contaminates stereo_rms total & value.
    let mut bad = v2_baseline.clone();
    bad["metric_collection_grouping"]["collection"]["stereo_rms"] =
        bad["metric_collection_grouping"]["collection"]["mono"].clone();
    expect_v2_err(
        "v2_collection_contaminated_total_and_value",
        &bad.to_string(),
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
        "disagrees with standalone stereo_rms",
    )?;

    // Negative 32: MetricCollection preserves stereo_rms total=4 but cross-contaminates stereo_rms compute value.
    let mut bad = v2_baseline.clone();
    bad["metric_collection_grouping"]["collection"]["stereo_rms"]["compute"] =
        bad["metric_collection_grouping"]["collection"]["mono"]["compute"].clone();
    expect_v2_err(
        "v2_collection_contaminated_value_only",
        &bad.to_string(),
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
        "float32(sum_distance / total)",
    )?;

    // Negative 33: Tampered v2 recipe digest.
    let mut bad = v2_baseline.clone();
    bad["recipe_sha256"] = json!("0".repeat(64));
    expect_v2_err(
        "v2_tampered_recipe_sha",
        &bad.to_string(),
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
        "recipe_sha256",
    )?;

    // Negative 34: Duplicate JSON key in v2 observation.
    let dup_v2 = v2_baseline_str.replacen(
        r#""schema":"#,
        r#""schema":"metric-state-observation-v2","schema":"#,
        1,
    );
    expect_v2_err(
        "v2_duplicate_json_key",
        &dup_v2,
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
        "duplicate JSON key",
    )?;

    let acc = &v2_baseline["checked_accumulation"];
    let empty = &acc["inconsistent_positive_sum_zero_total"];
    for (pointer, value, reason) in [
        (
            "/checked_accumulation/int64_max_update_overflow/after/update_count",
            json!(2),
            "rejected int64 overflow mutated",
        ),
        (
            "/checked_accumulation/int64_max_forward_overflow/operation/rejected",
            json!(false),
            "expected rejection",
        ),
        (
            "/checked_accumulation/int64_max_forward_overflow/after/update_count",
            json!(2),
            "rejected int64 overflow mutated",
        ),
        (
            "/checked_accumulation/self_merge_63x_doubling_overflow/after_63rd/update_count",
            json!(2),
            "rejected 63rd self-merge mutated",
        ),
        (
            "/checked_accumulation/self_merge_63x_doubling_overflow/successful_doublings",
            json!(61),
            "successful_doublings",
        ),
        (
            "/checked_accumulation/float64_sum_overflow/after/update_count",
            json!(2),
            "rejected float64 overflow mutated",
        ),
        (
            "/checked_accumulation/inconsistent_positive_sum_zero_total/empty_compute",
            acc["int64_max_update_overflow"]["before"]["cached_compute"].clone(),
            "expected NaN sentinel",
        ),
        (
            "/checked_accumulation/inconsistent_positive_sum_zero_total/merge_inconsistent/rejected",
            json!(false),
            "expected rejection",
        ),
        (
            "/checked_accumulation/inconsistent_positive_sum_zero_total/before/cached_compute",
            empty["empty_compute"].clone(),
            "expected clean empty state",
        ),
        (
            "/metric_collection_grouping/compute_groups",
            json!(true),
            "expected compute_groups=false",
        ),
        (
            "/grouped_collection/compute_groups",
            json!(false),
            "expected 2 compute groups",
        ),
        (
            "/grouped_collection/compute_group_count",
            json!(1),
            "expected 2 compute groups",
        ),
        (
            "/grouped_collection/collection/stereo_rms",
            v2_baseline["metric_collection_grouping"]["standalone"]["mono"].clone(),
            "grouped_collection.stereo_rms.total: expected 4",
        ),
        (
            "/torchzimtohrli_version",
            json!(V2_RELEASE.version),
            "expected 1 compute groups in 0.9.4",
        ),
    ] {
        let mut bad = v2_baseline.clone();
        *bad.pointer_mut(pointer)
            .ok_or_else(|| format!("missing mutation target {pointer}"))? = value;
        expect_v2_err(
            pointer,
            &bad.to_string(),
            &ProvenanceInput::default(),
            PinPolicy::CandidateFormat,
            reason,
        )?;
    }

    // A nonzero gap of 2^-14 defeats a weakened inequality-only check.
    let mut close = v2_baseline.clone();
    let stereo = &mut close["metric_collection_grouping"]["standalone"]["stereo_rms"];
    stereo["sum_distance"] = json!({
        "dtype":"torch.float64", "shape":[], "is_integer":false, "is_finite":true,
        "value":1.000244140625, "decimal":"1.000244140625", "hex":"0x1.0010000000000p+0",
        "f64_bits_hex":"3ff0010000000000"
    });
    stereo["compute"]["value"] = json!(0.25006103515625);
    stereo["compute"]["f64_bits_hex"] = json!("3fd0010000000000");
    expect_v2_err(
        "insufficient member gap",
        &close.to_string(),
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
        "must differ by >",
    )?;

    // Restoring a fresh, unmodified baseline must reproduce the original bytes.
    if synthetic_valid_contract_v2_observation().to_string() != v2_baseline_str {
        return Err("metric-state v2 baseline changed during controls".into());
    }
    verify_metric_state_contract_v2_observation(
        &v2_baseline_str,
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
    )?;
    positive += 1;

    // It accepts right results from a later release and wrong ones from a published one.
    negative += sync_reset::controls()?;
    positive += 2;
    negative += dist_sync::controls()?;
    positive += 2;
    negative += transforms::controls()?;
    positive += 2;

    Ok((positive, negative))
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ComputeObs {
    Absent,
    Finite { bits_hex: String },
    NaN,
    PosInf,
    NegInf,
}

#[derive(Clone, Debug, PartialEq)]
struct FullStateSnapshot {
    sum_val: f64,
    sum_bits: String,
    total_val: i64,
    update_count: i64,
    cached_compute: ComputeObs,
}

fn check_compute_obs(obj: &Value, context: &str) -> Result<ComputeObs, String> {
    let present = req_bool(obj, "present", context)?;
    let is_nan = req_bool(obj, "is_nan", context)?;
    let is_finite = req_bool(obj, "is_finite", context)?;
    let is_pos_inf = req_bool(obj, "is_pos_inf", context)?;
    let is_neg_inf = req_bool(obj, "is_neg_inf", context)?;
    let val_field = field(obj, "value", context)?;
    let bits_field = field(obj, "f64_bits_hex", context)?;

    if !present {
        if is_nan || is_finite || is_pos_inf || is_neg_inf {
            return Err(format!(
                "{context}: absent compute observation must set all classification flags to false"
            ));
        }
        if !val_field.is_null() || !bits_field.is_null() {
            return Err(format!(
                "{context}: absent compute observation must set value and f64_bits_hex to null"
            ));
        }
        return Ok(ComputeObs::Absent);
    }

    let true_count = [is_nan, is_finite, is_pos_inf, is_neg_inf]
        .into_iter()
        .filter(|&flag| flag)
        .count();
    if true_count != 1 {
        return Err(format!(
            "{context}: expected exactly one of is_nan/is_finite/is_pos_inf/is_neg_inf to be true, got {true_count}"
        ));
    }

    if is_finite {
        let value = req_f64(obj, "value", context)?;
        let bits_hex = req_str(obj, "f64_bits_hex", context)?;
        if !is_lower_hex_16(bits_hex) {
            return Err(format!("{context}: invalid f64_bits_hex {bits_hex:?}"));
        }
        let expected_bits = format!("{:016x}", value.to_bits());
        if bits_hex != expected_bits {
            return Err(format!(
                "{context}: f64_bits_hex {bits_hex} disagrees with numeric value {value} ({expected_bits})"
            ));
        }
        return Ok(ComputeObs::Finite {
            bits_hex: bits_hex.to_owned(),
        });
    }

    if !val_field.is_null() {
        return Err(format!(
            "{context}: non-finite compute observation must encode JSON value as null"
        ));
    }
    if is_nan {
        Ok(ComputeObs::NaN)
    } else if is_pos_inf {
        Ok(ComputeObs::PosInf)
    } else {
        Ok(ComputeObs::NegInf)
    }
}

fn check_full_state_snapshot(snapshot: &Value, context: &str) -> Result<FullStateSnapshot, String> {
    let (sum_val, sum_bits, total_val) = check_canonical_snapshot(snapshot, context)?;
    if sum_val < 0.0 {
        return Err(format!(
            "{context}.sum_distance: expected non-negative float64, observed {sum_val}"
        ));
    }
    if total_val < 0 {
        return Err(format!(
            "{context}.total: expected non-negative int64, observed {total_val}"
        ));
    }
    if total_val == 0 && sum_val > 0.0 {
        return Err(format!(
            "{context}: inconsistent state with sum_distance={sum_val} > 0 and total=0"
        ));
    }
    let update_count = req_i64(snapshot, "update_count", context)?;
    if update_count < 0 {
        return Err(format!(
            "{context}.update_count: expected non-negative integer, observed {update_count}"
        ));
    }
    let cached_compute = check_compute_obs(
        field(snapshot, "cached_compute", context)?,
        &format!("{context}.cached_compute"),
    )?;
    Ok(FullStateSnapshot {
        sum_val,
        sum_bits,
        total_val,
        update_count,
        cached_compute,
    })
}

fn check_rejection(op: &Value, expected_error_type: &str, context: &str) -> Result<(), String> {
    if !req_bool(op, "rejected", context)? {
        return Err(format!(
            "{context}: expected rejection with {expected_error_type}, observed rejected=false"
        ));
    }
    let err_type = req_str(op, "error_type", context)?;
    if err_type != expected_error_type {
        return Err(format!(
            "{context}: expected error_type {expected_error_type}, observed {err_type}"
        ));
    }
    let err_msg = req_str(op, "error_message", context)?;
    if err_msg.is_empty() {
        return Err(format!("{context}: expected non-empty error_message"));
    }
    Ok(())
}

fn check_shape_triple(arr: &Value, expected: [i64; 3], context: &str) -> Result<(), String> {
    let items = arr
        .as_array()
        .ok_or_else(|| format!("{context}: expected 3-element shape array"))?;
    if items.len() != 3 {
        return Err(format!(
            "{context}: expected 3-element shape array, observed len {}",
            items.len()
        ));
    }
    for (idx, (&exp, item)) in expected.iter().zip(items.iter()).enumerate() {
        if item.is_f64() || item.as_i64() != Some(exp) {
            return Err(format!("{context}[{idx}]: expected {exp}, observed {item}"));
        }
    }
    Ok(())
}

fn verify_v2_merge_state_validation(root: &Value) -> Result<(), String> {
    let cases = field(root, "merge_state_validation", "observation")?
        .as_array()
        .ok_or_else(|| "observation.merge_state_validation: expected array".to_owned())?;
    if cases.len() != V2_MERGE_CASES.len() {
        return Err(format!(
            "observation.merge_state_validation: expected {} cases, observed {}",
            V2_MERGE_CASES.len(),
            cases.len()
        ));
    }

    for (case, &(expected_name, expected_err)) in cases.iter().zip(V2_MERGE_CASES.iter()) {
        let ctx = format!("merge_state_validation.{expected_name}");
        let name = req_str(case, "name", &ctx)?;
        if name != expected_name {
            return Err(format!(
                "{ctx}: expected case name {expected_name}, observed {name}"
            ));
        }

        let before_val = field(case, "before", &ctx)?;
        let before = check_full_state_snapshot(before_val, &format!("{ctx}.before"))?;
        if before.sum_val.to_bits() != V2_MERGE_PRIOR_SUM_F64.to_bits()
            || before.sum_bits != V2_MERGE_PRIOR_SUM_BITS_HEX
            || before.total_val != V2_MERGE_PRIOR_TOTAL
            || before.update_count != V2_MERGE_PRIOR_UPDATE_COUNT
            || before.cached_compute
                != (ComputeObs::Finite {
                    bits_hex: V2_MERGE_PRIOR_COMPUTE_BITS_HEX.to_owned(),
                })
        {
            return Err(format!(
                "{ctx}.before: unexpected prior state snapshot ({before:?})"
            ));
        }

        check_rejection(
            field(case, "merge", &ctx)?,
            expected_err,
            &format!("{ctx}.merge"),
        )?;

        let after_val = field(case, "after", &ctx)?;
        let after = check_full_state_snapshot(after_val, &format!("{ctx}.after"))?;
        if after != before || after_val != before_val {
            return Err(format!(
                "{ctx}.after: rejected merge_state mutated receiver state or cached compute"
            ));
        }
    }
    Ok(())
}

fn verify_v2_checked_accumulation(root: &Value, version: &str) -> Result<(), String> {
    let acc = field(root, "checked_accumulation", "observation")?;

    // Both direct update and forward must reject adding one waveform.
    for key in ["int64_max_update_overflow", "int64_max_forward_overflow"] {
        let ctx = format!("checked_accumulation.{key}");
        let ctx = ctx.as_str();
        let sub = field(acc, key, "checked_accumulation")?;
        if V2_OVERFLOW_INT64_PRIOR_TOTAL.checked_add(1).is_some() {
            return Err(format!(
                "{ctx}: internal i64::MAX overflow invariant failed"
            ));
        }
        let before_val = field(sub, "before", ctx)?;
        let before = check_full_state_snapshot(before_val, &format!("{ctx}.before"))?;
        if before.sum_val.to_bits() != V2_OVERFLOW_INT64_PRIOR_SUM_F64.to_bits()
            || before.sum_bits != V2_OVERFLOW_INT64_PRIOR_SUM_BITS_HEX
            || before.total_val != V2_OVERFLOW_INT64_PRIOR_TOTAL
            || before.update_count != V2_OVERFLOW_INT64_PRIOR_UPDATE_COUNT
            || before.cached_compute
                != (ComputeObs::Finite {
                    bits_hex: V2_OVERFLOW_INT64_PRIOR_COMPUTE_BITS_HEX.to_owned(),
                })
        {
            return Err(format!("{ctx}.before: unexpected prior state ({before:?})"));
        }
        check_rejection(
            field(sub, "operation", ctx)?,
            "OverflowError",
            &format!("{ctx}.operation"),
        )?;
        let after_val = field(sub, "after", ctx)?;
        let after = check_full_state_snapshot(after_val, &format!("{ctx}.after"))?;
        if after != before || after_val != before_val {
            return Err(format!(
                "{ctx}.after: rejected int64 overflow mutated prior state or cached compute"
            ));
        }
    }

    // 2b. 63x self-merge doubling overflow.
    {
        let ctx = "checked_accumulation.self_merge_63x_doubling_overflow";
        let sub = field(
            acc,
            "self_merge_63x_doubling_overflow",
            "checked_accumulation",
        )?;
        let doublings = req_i64(sub, "successful_doublings", ctx)?;
        if doublings != V2_SELF_MERGE_EXPECTED_DOUBLINGS {
            return Err(format!(
                "{ctx}.successful_doublings: expected {V2_SELF_MERGE_EXPECTED_DOUBLINGS}, observed {doublings}"
            ));
        }
        let before_val = field(sub, "before_63rd", ctx)?;
        let before = check_full_state_snapshot(before_val, &format!("{ctx}.before_63rd"))?;
        if before.update_count != 1
            || before.total_val != V2_SELF_MERGE_PRE_OVERFLOW_TOTAL
            || before.sum_val.to_bits() != V2_SELF_MERGE_PRE_OVERFLOW_SUM_F64.to_bits()
            || before.sum_bits != V2_SELF_MERGE_PRE_OVERFLOW_SUM_BITS_HEX
            || before.cached_compute
                != (ComputeObs::Finite {
                    bits_hex: V2_MERGE_PRIOR_COMPUTE_BITS_HEX.to_owned(),
                })
        {
            return Err(format!(
                "{ctx}.before_63rd: unexpected pre-overflow doubling state ({before:?})"
            ));
        }
        check_rejection(
            field(sub, "merge_63rd", ctx)?,
            "OverflowError",
            &format!("{ctx}.merge_63rd"),
        )?;
        let after_val = field(sub, "after_63rd", ctx)?;
        let after = check_full_state_snapshot(after_val, &format!("{ctx}.after_63rd"))?;
        if after != before || after_val != before_val {
            return Err(format!(
                "{ctx}.after_63rd: rejected 63rd self-merge mutated prior state or cached compute"
            ));
        }
    }

    // 2c. float64 sum overflow (f64::MAX + 1.0e308). At most i64::MAX examples of at most 1
    // each stay far below f64::MAX, so no possible sum overflows. A release that bounds the
    // sum must refuse this one as impossible, before the addition.
    {
        let ctx = "checked_accumulation.float64_sum_overflow";
        let sub = field(acc, "float64_sum_overflow", "checked_accumulation")?;
        if (V2_OVERFLOW_F64_PRIOR_SUM_F64 + V2_OVERFLOW_F64_INC_SUM_F64).is_finite() {
            return Err(format!("{ctx}: internal f64 overflow invariant failed"));
        }
        let before_val = field(sub, "before", ctx)?;
        let before = check_full_state_snapshot(before_val, &format!("{ctx}.before"))?;
        if before.sum_val.to_bits() != V2_OVERFLOW_F64_PRIOR_SUM_F64.to_bits()
            || before.sum_bits != V2_OVERFLOW_F64_PRIOR_SUM_BITS_HEX
            || before.total_val != V2_OVERFLOW_F64_PRIOR_TOTAL
            || before.update_count != V2_OVERFLOW_F64_PRIOR_UPDATE_COUNT
            || before.cached_compute != ComputeObs::Absent
        {
            return Err(format!("{ctx}.before: unexpected prior state ({before:?})"));
        }
        let operation = field(sub, "operation", ctx)?;
        let bounded = !accepts_impossible_sums(version);
        check_rejection(
            operation,
            if bounded { "ValueError" } else { "OverflowError" },
            &format!("{ctx}.operation"),
        )?;
        let message = req_str(operation, "error_message", ctx)?;
        if bounded && !message.contains(V2_SUM_BOUND_MESSAGE) {
            return Err(format!(
                "{ctx}.operation: expected a refusal of the impossible sum, observed {message:?}"
            ));
        }
        let after_val = field(sub, "after", ctx)?;
        let after = check_full_state_snapshot(after_val, &format!("{ctx}.after"))?;
        if after != before || after_val != before_val {
            return Err(format!(
                "{ctx}.after: rejected float64 overflow mutated prior state or cached compute"
            ));
        }
    }

    // 2d. Inconsistent (sum_distance > 0, total == 0) rejected on load_state_dict and merge_state,
    // preserving empty state where compute() returns documented NaN (never +inf).
    {
        let ctx = "checked_accumulation.inconsistent_positive_sum_zero_total";
        let sub = field(
            acc,
            "inconsistent_positive_sum_zero_total",
            "checked_accumulation",
        )?;
        let before_val = field(sub, "before", ctx)?;
        let before = check_full_state_snapshot(before_val, &format!("{ctx}.before"))?;
        if before.sum_val.to_bits() != 0
            || before.total_val != 0
            || before.update_count != 0
            || before.cached_compute != ComputeObs::Absent
        {
            return Err(format!("{ctx}.before: expected clean empty state (0.0, 0)"));
        }
        let empty_compute = check_compute_obs(
            field(sub, "empty_compute", ctx)?,
            &format!("{ctx}.empty_compute"),
        )?;
        if empty_compute != ComputeObs::NaN {
            return Err(format!(
                "{ctx}.empty_compute: expected NaN sentinel for empty metric, observed {empty_compute:?}"
            ));
        }

        check_rejection(
            field(sub, "load_inconsistent", ctx)?,
            "ValueError",
            &format!("{ctx}.load_inconsistent"),
        )?;
        let after_load_val = field(sub, "after_load", ctx)?;
        let after_load = check_full_state_snapshot(after_load_val, &format!("{ctx}.after_load"))?;
        if after_load != before || after_load_val != before_val {
            return Err(format!(
                "{ctx}.after_load: rejected inconsistent load mutated empty metric state"
            ));
        }
        let compute_after_load = check_compute_obs(
            field(sub, "compute_after_load", ctx)?,
            &format!("{ctx}.compute_after_load"),
        )?;
        if compute_after_load != ComputeObs::NaN {
            return Err(format!(
                "{ctx}.compute_after_load: expected NaN sentinel (not +inf), observed {compute_after_load:?}"
            ));
        }

        check_rejection(
            field(sub, "merge_inconsistent", ctx)?,
            "ValueError",
            &format!("{ctx}.merge_inconsistent"),
        )?;
        let after_merge_val = field(sub, "after_merge", ctx)?;
        let after_merge =
            check_full_state_snapshot(after_merge_val, &format!("{ctx}.after_merge"))?;
        if after_merge != before || after_merge_val != before_val {
            return Err(format!(
                "{ctx}.after_merge: rejected inconsistent merge mutated empty metric state"
            ));
        }
        let compute_after_merge = check_compute_obs(
            field(sub, "compute_after_merge", ctx)?,
            &format!("{ctx}.compute_after_merge"),
        )?;
        if compute_after_merge != ComputeObs::NaN {
            return Err(format!(
                "{ctx}.compute_after_merge: expected NaN sentinel (not +inf), observed {compute_after_merge:?}"
            ));
        }
    }

    Ok(())
}

fn verify_v2_strict_load_atomicity(root: &Value) -> Result<(), String> {
    let strict = field(root, "strict_load_atomicity", "observation")?;
    for case_name in ["unexpected_key", "missing_key"] {
        let ctx = format!("strict_load_atomicity.{case_name}");
        let sub = field(strict, case_name, "strict_load_atomicity")?;

        let before_val = field(sub, "before", &ctx)?;
        let before = check_full_state_snapshot(before_val, &format!("{ctx}.before"))?;
        if before.sum_val.to_bits() != V2_STRICT_PRIOR_SUM_F64.to_bits()
            || before.sum_bits != V2_STRICT_PRIOR_SUM_BITS_HEX
            || before.total_val != V2_STRICT_PRIOR_TOTAL
            || before.update_count != V2_STRICT_PRIOR_UPDATE_COUNT
            || before.cached_compute
                != (ComputeObs::Finite {
                    bits_hex: V2_STRICT_PRIOR_COMPUTE_BITS_HEX.to_owned(),
                })
        {
            return Err(format!("{ctx}.before: unexpected prior state ({before:?})"));
        }

        check_rejection(
            field(sub, "load", &ctx)?,
            "RuntimeError",
            &format!("{ctx}.load"),
        )?;

        let after_val = field(sub, "after", &ctx)?;
        let after = check_full_state_snapshot(after_val, &format!("{ctx}.after"))?;
        if after != before || after_val != before_val {
            return Err(format!(
                "{ctx}.after: rejected strict=True load mutated prior state or cached compute"
            ));
        }
    }
    Ok(())
}

fn check_collection_member_state(
    member: &Value,
    expected_total: i64,
    context: &str,
) -> Result<(f64, String, i64, f64, String), String> {
    let (sum_val, sum_bits, total_val) = check_canonical_snapshot(member, context)?;
    if !(sum_val > 0.0) {
        return Err(format!(
            "{context}.sum_distance: expected strictly positive sum_distance, observed {sum_val}"
        ));
    }
    if total_val != expected_total {
        return Err(format!(
            "{context}.total: expected {expected_total}, observed {total_val}"
        ));
    }
    let compute_obj = field(member, "compute", context)?;
    let compute_obs = check_compute_obs(compute_obj, &format!("{context}.compute"))?;
    let ComputeObs::Finite { bits_hex } = compute_obs else {
        return Err(format!(
            "{context}.compute: expected finite compute value, observed {compute_obs:?}"
        ));
    };
    let compute_val = req_f64(compute_obj, "value", &format!("{context}.compute"))?;
    let expected_f32_compute = ((sum_val / (total_val as f64)) as f32) as f64;
    if compute_val.to_bits() != expected_f32_compute.to_bits() {
        return Err(format!(
            "{context}.compute: observed {compute_val} disagrees with float32(sum_distance / total) = {expected_f32_compute}"
        ));
    }
    Ok((sum_val, sum_bits, total_val, compute_val, bits_hex))
}

/// The releases that merge differently configured metrics in one collection.
/// Leave this list alone when the pin moves: every later release must keep them apart.
const MERGING_RELEASES: [&str; 6] = ["0.9.0", "0.9.1", "0.9.2", "0.9.3", "0.9.4", "0.9.5"];

fn verify_v2_metric_collection_grouping(root: &Value, version: &str) -> Result<(), String> {
    let ctx = "metric_collection_grouping";
    let col = field(root, ctx, "observation")?;
    if req_bool(col, "compute_groups", ctx)? {
        return Err(format!(
            "{ctx}.compute_groups: expected compute_groups=false for mixed mono/stereo collection"
        ));
    }
    check_shape_triple(
        field(col, "mono_batch_shape", ctx)?,
        [
            V2_COLLECTION_BATCH_SIZE,
            V2_COLLECTION_MONO_CHANNELS,
            V2_COLLECTION_SAMPLES,
        ],
        &format!("{ctx}.mono_batch_shape"),
    )?;
    check_shape_triple(
        field(col, "stereo_batch_shape", ctx)?,
        [
            V2_COLLECTION_BATCH_SIZE,
            V2_COLLECTION_STEREO_CHANNELS,
            V2_COLLECTION_SAMPLES,
        ],
        &format!("{ctx}.stereo_batch_shape"),
    )?;

    let expected_mono_total = V2_COLLECTION_BATCH_SIZE * V2_COLLECTION_MONO_CHANNELS
        + V2_COLLECTION_BATCH_SIZE * V2_COLLECTION_STEREO_CHANNELS;
    let expected_stereo_total = V2_COLLECTION_BATCH_SIZE + V2_COLLECTION_BATCH_SIZE;

    let standalone = field(col, "standalone", ctx)?;
    let collection = field(col, "collection", ctx)?;

    let (ref_mono_sum, ref_mono_sum_bits, ref_mono_total, ref_mono_val, ref_mono_bits) =
        check_collection_member_state(
            field(standalone, "mono", &format!("{ctx}.standalone"))?,
            expected_mono_total,
            &format!("{ctx}.standalone.mono"),
        )?;
    let (ref_stereo_sum, ref_stereo_sum_bits, ref_stereo_total, ref_stereo_val, ref_stereo_bits) =
        check_collection_member_state(
            field(standalone, "stereo_rms", &format!("{ctx}.standalone"))?,
            expected_stereo_total,
            &format!("{ctx}.standalone.stereo_rms"),
        )?;

    if (ref_mono_val - ref_stereo_val).abs() <= V2_COLLECTION_MIN_COMPUTE_GAP {
        return Err(format!(
            "{ctx}.standalone: mono ({ref_mono_val}) and stereo_rms ({ref_stereo_val}) must differ by > {V2_COLLECTION_MIN_COMPUTE_GAP} to make cross-contamination observable"
        ));
    }

    let (col_mono_sum, col_mono_sum_bits, col_mono_total, col_mono_val, col_mono_bits) =
        check_collection_member_state(
            field(collection, "mono", &format!("{ctx}.collection"))?,
            expected_mono_total,
            &format!("{ctx}.collection.mono"),
        )?;
    let (col_stereo_sum, col_stereo_sum_bits, col_stereo_total, col_stereo_val, col_stereo_bits) =
        check_collection_member_state(
            field(collection, "stereo_rms", &format!("{ctx}.collection"))?,
            expected_stereo_total,
            &format!("{ctx}.collection.stereo_rms"),
        )
        .map_err(|err| {
            format!("{ctx}.collection.stereo_rms disagrees with standalone stereo_rms: {err}")
        })?;

    if col_mono_sum.to_bits() != ref_mono_sum.to_bits()
        || col_mono_sum_bits != ref_mono_sum_bits
        || col_mono_total != ref_mono_total
        || col_mono_val.to_bits() != ref_mono_val.to_bits()
        || col_mono_bits != ref_mono_bits
    {
        return Err(format!(
            "{ctx}.collection.mono disagrees with standalone mono reference"
        ));
    }
    if col_stereo_sum.to_bits() != ref_stereo_sum.to_bits()
        || col_stereo_sum_bits != ref_stereo_sum_bits
        || col_stereo_total != ref_stereo_total
        || col_stereo_val.to_bits() != ref_stereo_val.to_bits()
        || col_stereo_bits != ref_stereo_bits
    {
        return Err(format!(
            "{ctx}.collection.stereo_rms disagrees with standalone stereo_rms reference"
        ));
    }
    // The same mono inputs give both metrics equal states. In the releases above,
    // TorchMetrics then lets the first one own the stereo update too.
    let merged = MERGING_RELEASES.contains(&version);
    let groups = if merged { 1 } else { 2 };
    let grouped = field(root, "grouped_collection", "observation")?;
    let ctx = "grouped_collection";
    if !req_bool(grouped, "compute_groups", ctx)?
        || req_i64(grouped, "compute_group_count", ctx)? != groups
    {
        return Err(format!("{ctx}: expected {groups} compute groups in {version}"));
    }
    for key in ["mono_batch_shape", "stereo_batch_shape", "standalone"] {
        if field(grouped, key, ctx)? != field(col, key, "metric_collection_grouping")? {
            return Err(format!(
                "{ctx}.{key}: grouping control changed its inputs or reference"
            ));
        }
    }
    let members = field(grouped, "collection", ctx)?;
    let stereo = if merged {
        ("mono", expected_mono_total)
    } else {
        ("stereo_rms", expected_stereo_total)
    };
    for (name, (source, total)) in [("mono", ("mono", expected_mono_total)), ("stereo_rms", stereo)] {
        let member = field(members, name, ctx)?;
        check_collection_member_state(member, total, &format!("{ctx}.{name}"))?;
        if member != field(standalone, source, "standalone")? {
            return Err(format!(
                "{ctx}.{name}: expected grouped result to match standalone {source}"
            ));
        }
    }
    Ok(())
}

fn verify_metric_state_contract_v2_observation(
    raw_json: &str,
    cli: &ProvenanceInput,
    pin_policy: PinPolicy,
) -> Result<(), String> {
    let root = parse_unique_str(raw_json).map_err(|e| format!("invalid observation JSON: {e}"))?;

    let schema = req_str(&root, "schema", "observation")?;
    if schema != CONTRACT_V2_OBSERVATION_SCHEMA {
        return Err(format!(
            "observation.schema: expected {CONTRACT_V2_OBSERVATION_SCHEMA}, observed {schema}"
        ));
    }

    let expected_recipe_sha = canonical_contract_v2_recipe_sha256();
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

    let version = req_str(&root, "torchzimtohrli_version", "observation")?;
    let pins = if version == FIXED_VERSION { V2_FIXED } else { V2_RELEASE };
    pins.verify(version, Some(module_sha), cli, pin_policy)?;

    verify_v2_merge_state_validation(&root)?;
    verify_v2_checked_accumulation(&root, version)?;
    verify_v2_strict_load_atomicity(&root)?;
    verify_v2_metric_collection_grouping(&root, version)
}

fn synthetic_valid_contract_v2_observation() -> Value {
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
    let finite_compute = |v: f64| {
        json!({
            "present": true,
            "is_nan": false,
            "is_finite": true,
            "is_pos_inf": false,
            "is_neg_inf": false,
            "value": v,
            "f64_bits_hex": format!("{:016x}", v.to_bits())
        })
    };
    let nan_compute = || {
        json!({
            "present": true,
            "is_nan": true,
            "is_finite": false,
            "is_pos_inf": false,
            "is_neg_inf": false,
            "value": Value::Null,
            "f64_bits_hex": Value::Null
        })
    };
    let absent_compute = || {
        json!({
            "present": false,
            "is_nan": false,
            "is_finite": false,
            "is_pos_inf": false,
            "is_neg_inf": false,
            "value": Value::Null,
            "f64_bits_hex": Value::Null
        })
    };
    let full_snap = |sum: Value, total: i64, update_count: i64, cached: Value| {
        json!({
            "metric_dtype": "torch.float64",
            "sum_distance": sum,
            "total": int_scalar(total),
            "update_count": update_count,
            "cached_compute": cached
        })
    };
    let rejected = |err_type: &str, err_msg: &str| {
        json!({
            "rejected": true,
            "error_type": err_type,
            "error_message": err_msg
        })
    };

    let merge_prior = full_snap(
        f64_scalar(V2_MERGE_PRIOR_SUM_F64, "0x1.0000000000000p-1"),
        V2_MERGE_PRIOR_TOTAL,
        V2_MERGE_PRIOR_UPDATE_COUNT,
        finite_compute(V2_MERGE_PRIOR_COMPUTE_F64),
    );
    let merge_cases: Vec<Value> = V2_MERGE_CASES
        .iter()
        .map(|&(name, err_type)| {
            json!({
                "name": name,
                "before": merge_prior.clone(),
                "merge": rejected(err_type, &format!("rejected invalid incoming state for {name}")),
                "after": merge_prior.clone()
            })
        })
        .collect();

    let inv_i64_max = 1.0_f64 / (V2_OVERFLOW_INT64_PRIOR_TOTAL as f64);
    let int64_prior = full_snap(
        f64_scalar(V2_OVERFLOW_INT64_PRIOR_SUM_F64, "0x1.0000000000000p+0"),
        V2_OVERFLOW_INT64_PRIOR_TOTAL,
        V2_OVERFLOW_INT64_PRIOR_UPDATE_COUNT,
        finite_compute(inv_i64_max),
    );
    let doubling_prior = full_snap(
        f64_scalar(V2_SELF_MERGE_PRE_OVERFLOW_SUM_F64, "0x1.0000000000000p+60"),
        V2_SELF_MERGE_PRE_OVERFLOW_TOTAL,
        1,
        finite_compute(V2_MERGE_PRIOR_COMPUTE_F64),
    );
    let f64_prior = full_snap(
        f64_scalar(V2_OVERFLOW_F64_PRIOR_SUM_F64, "0x1.fffffffffffffp+1023"),
        V2_OVERFLOW_F64_PRIOR_TOTAL,
        V2_OVERFLOW_F64_PRIOR_UPDATE_COUNT,
        absent_compute(),
    );
    let empty_prior = full_snap(f64_scalar(0.0, "0x0.0p+0"), 0, 0, absent_compute());

    let strict_prior = full_snap(
        f64_scalar(V2_STRICT_PRIOR_SUM_F64, "0x1.8000000000000p-1"),
        V2_STRICT_PRIOR_TOTAL,
        V2_STRICT_PRIOR_UPDATE_COUNT,
        finite_compute(V2_STRICT_PRIOR_COMPUTE_F64),
    );

    let mono_member = json!({
        "metric_dtype": "torch.float64",
        "sum_distance": f64_scalar(1.5, "0x1.8000000000000p+0"),
        "total": int_scalar(6),
        "compute": finite_compute(0.25)
    });
    let stereo_member = json!({
        "metric_dtype": "torch.float64",
        "sum_distance": f64_scalar(1.5, "0x1.8000000000000p+0"),
        "total": int_scalar(4),
        "compute": finite_compute(0.375)
    });

    json!({
        "schema": CONTRACT_V2_OBSERVATION_SCHEMA,
        "recipe_sha256": canonical_contract_v2_recipe_sha256(),
        "torchzimtohrli_version": "0.9.6",
        "torch_version": "2.14.1+cpu",
        "torchmetrics_version": "1.9.0",
        "python_version": "3.13.18",
        "metric_module_sha256": "1".repeat(64),
        "merge_state_validation": merge_cases,
        "checked_accumulation": {
            "int64_max_update_overflow": {
                "before": int64_prior.clone(),
                "operation": rejected("OverflowError", "Accumulated 'total' overflows int64 during update"),
                "after": int64_prior
            },
            "int64_max_forward_overflow": {
                "before": int64_prior.clone(),
                "operation": rejected("OverflowError", "total overflows int64 during forward"),
                "after": int64_prior
            },
            "self_merge_63x_doubling_overflow": {
                "successful_doublings": V2_SELF_MERGE_EXPECTED_DOUBLINGS,
                "before_63rd": doubling_prior.clone(),
                "merge_63rd": rejected("OverflowError", "Accumulated 'total' overflows int64 during merge_state"),
                "after_63rd": doubling_prior
            },
            "float64_sum_overflow": {
                "before": f64_prior.clone(),
                "operation": rejected("OverflowError", "Accumulated 'sum_distance' overflows float64 during merge_state"),
                "after": f64_prior
            },
            "inconsistent_positive_sum_zero_total": {
                "before": empty_prior.clone(),
                "empty_compute": nan_compute(),
                "load_inconsistent": rejected("ValueError", "Inconsistent loaded state: 'sum_distance' (1.0) must be 0 when 'total' is 0"),
                "after_load": empty_prior.clone(),
                "compute_after_load": nan_compute(),
                "merge_inconsistent": rejected("ValueError", "Inconsistent incoming state: 'sum_distance' (1.0) must be 0 when 'total' is 0"),
                "after_merge": empty_prior,
                "compute_after_merge": nan_compute()
            }
        },
        "strict_load_atomicity": {
            "unexpected_key": {
                "before": strict_prior.clone(),
                "load": rejected("RuntimeError", "Error(s) in loading state_dict for Zimtohrli: Unexpected key(s) in state_dict: \"extra_key\"."),
                "after": strict_prior.clone()
            },
            "missing_key": {
                "before": strict_prior.clone(),
                "load": rejected("RuntimeError", "Error(s) in loading state_dict for Zimtohrli: Missing key(s) in state_dict: \"total\"."),
                "after": strict_prior
            }
        },
        "grouped_collection": {
            "compute_groups": true,
            "compute_group_count": 2,
            "mono_batch_shape": [2, 1, 96],
            "stereo_batch_shape": [2, 2, 96],
            "standalone": {"mono": mono_member.clone(), "stereo_rms": stereo_member.clone()},
            "collection": {"mono": mono_member.clone(), "stereo_rms": stereo_member.clone()}
        },
        "metric_collection_grouping": {
            "compute_groups": false,
            "mono_batch_shape": [V2_COLLECTION_BATCH_SIZE, V2_COLLECTION_MONO_CHANNELS, V2_COLLECTION_SAMPLES],
            "stereo_batch_shape": [V2_COLLECTION_BATCH_SIZE, V2_COLLECTION_STEREO_CHANNELS, V2_COLLECTION_SAMPLES],
            "standalone": {
                "mono": mono_member.clone(),
                "stereo_rms": stereo_member.clone()
            },
            "collection": {
                "mono": mono_member,
                "stereo_rms": stereo_member
            }
        }
    })
}

/// Check an observation under the contract its schema names, and describe the result.
pub fn verify_observation_dispatch(
    raw_json: &str,
    cli: &ProvenanceInput,
    pin_policy: PinPolicy,
) -> Result<String, String> {
    let root = parse_unique_str(raw_json).map_err(|e| format!("invalid observation JSON: {e}"))?;
    match req_str(&root, "schema", "observation")? {
        OBSERVATION_SCHEMA => {
            verify_metric_state_observation(raw_json, cli, pin_policy)?;
            // Name what ran. Quoted, because candidate pins accept any version string.
            let version = req_str(&root, "torchzimtohrli_version", "observation")?;
            let module = req_str(&root, "metric_module_sha256", "observation")?;
            Ok(format!(
                "Verified {OBSERVATION_SCHEMA} (3 witnesses, torchzimtohrli {version:?}, metric_module_sha256 {module}, policy={pin_policy:?})."
            ))
        }
        CONTRACT_V2_OBSERVATION_SCHEMA => {
            verify_metric_state_contract_v2_observation(raw_json, cli, pin_policy)?;
            let version = req_str(&root, "torchzimtohrli_version", "observation")?;
            let known = if MERGING_RELEASES.contains(&version) {
                format!(
                    "\nKNOWN FAILURE in torchzimtohrli {version}: a collection scores a stereo metric as mono"
                )
            } else {
                String::new()
            };
            let wheel = cli.wheel_sha256.as_deref().unwrap_or("not named");
            Ok(format!(
                "Verified {CONTRACT_V2_OBSERVATION_SCHEMA} (4 contract invariants, policy={pin_policy:?}).{known}\non torchzimtohrli {version:?}, wheel {wheel}"
            ))
        }
        sync_reset::OBSERVATION => sync_reset::check(&root, cli, pin_policy),
        dist_sync::OBSERVATION => dist_sync::check(&root, cli, pin_policy),
        transforms::OBSERVATION => transforms::check(&root, cli, pin_policy),
        other => Err(format!(
            "observation.schema: expected {OBSERVATION_SCHEMA}, {CONTRACT_V2_OBSERVATION_SCHEMA}, {}, {} or {}, observed {other}",
            sync_reset::OBSERVATION,
            dist_sync::OBSERVATION,
            transforms::OBSERVATION
        )),
    }
}

/// The inputs for two ranks whose `forward()` calls differ.
pub fn dist_sync_recipe() -> Vec<u8> {
    dist_sync::recipe()
}

/// The inputs for the manual sync and the interrupted reset.
pub fn sync_reset_recipe() -> Vec<u8> {
    sync_reset::recipe()
}

/// The inputs for the metric state written inside `torch.func` transforms.
pub fn transforms_recipe() -> Vec<u8> {
    transforms::recipe()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_absent_cached_mean_has_no_classification_or_payload() {
        let obs = synthetic_valid_contract_v2_observation();
        let empty = &obs["checked_accumulation"]["inconsistent_positive_sum_zero_total"]["before"];
        let absent = &empty["cached_compute"];
        assert!(matches!(
            check_compute_obs(absent, "empty cache").unwrap(),
            ComputeObs::Absent
        ));
        for (key, value) in [
            ("is_nan", json!(true)),
            ("is_finite", json!(true)),
            ("is_pos_inf", json!(true)),
            ("is_neg_inf", json!(true)),
            ("value", json!(0.0)),
            ("f64_bits_hex", json!("0000000000000000")),
        ] {
            let mut stale = absent.clone();
            stale[key] = value;
            assert!(check_compute_obs(&stale, "empty cache").is_err(), "{key}");
        }
    }

    #[test]
    fn an_empty_metric_snapshot_rejects_a_positive_distance_sum() {
        let obs = synthetic_valid_contract_v2_observation();
        let cases = &obs["checked_accumulation"];
        let mut empty = cases["inconsistent_positive_sum_zero_total"]["before"].clone();
        let populated = &cases["int64_max_update_overflow"]["before"];
        check_full_state_snapshot(&empty, "empty").unwrap();
        check_full_state_snapshot(populated, "populated").unwrap();
        empty["sum_distance"] = populated["sum_distance"].clone();
        assert!(check_full_state_snapshot(&empty, "empty").is_err());
    }

    #[test]
    fn metric_state_controls_pass_cleanly() {
        let (pos, neg) = run_controls().expect("metric-state controls must pass");
        assert_eq!(pos, 15);
        assert_eq!(neg, 110);
    }

    #[test]
    fn each_published_wheel_answers_for_its_own_collection_result() {
        let pins = |release: &ReleasePins| ProvenanceInput {
            wheel_sha256: Some(release.wheel.into()),
            observer_sha256: Some(release.observer.into()),
            installation_helper_sha256: Some(release.helper.into()),
        };
        let judge = |obs: &Value, cli: &ProvenanceInput| {
            verify_observation_dispatch(&obs.to_string(), cli, PinPolicy::PinnedRelease)
        };
        let mut right = synthetic_valid_contract_v2_observation();
        right["torchzimtohrli_version"] = json!(V2_FIXED.version);
        right["metric_module_sha256"] = json!(V2_FIXED.module);
        // The fix refuses the impossible sum of the overflow case instead of overflowing.
        right["checked_accumulation"]["float64_sum_overflow"]["operation"] =
            json!({"rejected": true, "error_type": "ValueError", "error_message": REFUSED_SUM});
        let passed = judge(&right, &pins(&V2_FIXED)).unwrap();
        assert!(!passed.contains("KNOWN FAILURE"), "{passed}");
        assert!(passed.ends_with(&format!("on torchzimtohrli {FIXED_VERSION:?}, wheel {FIXED_WHEEL}")), "{passed}");
        // The pins of 0.9.4 do not vouch for the published fix, one by one or together.
        let older = pins(&V2_RELEASE);
        for (label, cli) in [
            ("wheel_sha256", ProvenanceInput { wheel_sha256: older.wheel_sha256.clone(), ..pins(&V2_FIXED) }),
            ("installation helper sha256", ProvenanceInput {
                installation_helper_sha256: older.installation_helper_sha256.clone(),
                ..pins(&V2_FIXED)
            }),
        ] {
            let error = judge(&right, &cli).unwrap_err();
            assert!(error.starts_with(&format!("{label} mismatch: expected pinned ")), "{error}");
        }
        let mut other = right.clone();
        other["metric_module_sha256"] = json!(V2_RELEASE.module);
        assert!(judge(&other, &pins(&V2_FIXED)).unwrap_err().starts_with("metric_module_sha256 mismatch"));
        let mut other = right.clone();
        other["torchzimtohrli_version"] = json!(V2_RELEASE.version);
        other["metric_module_sha256"] = json!(V2_RELEASE.module);
        assert!(judge(&other, &pins(&V2_FIXED)).unwrap_err().starts_with("wheel_sha256 mismatch"));
        // The published fix may not merge a mono and a stereo metric.
        let mono = right["metric_collection_grouping"]["standalone"]["mono"].clone();
        right["grouped_collection"]["compute_group_count"] = json!(1);
        right["grouped_collection"]["collection"]["stereo_rms"] = mono;
        assert!(judge(&right, &pins(&V2_FIXED)).unwrap_err().contains("expected 2 compute groups"));
    }

    #[test]
    fn canonical_recipe_sha256_matches_pinned_digest() {
        assert_eq!(canonical_recipe_sha256(), "b3b0c1fbe597f83e853923771c39621b297e7e4d94f9f3ebe59d564fef082cc0");
        assert_eq!(
            sha256_hex(recipe_json(&ARCHIVED_TOTALS).as_bytes()),
            "3c74cca528ebcc7387aad55ae3d1f72e71c3734f556dcb5e7be8e0be3898f811"
        );
    }

    #[test]
    fn current_recipes_hold_only_possible_sums() {
        // One rounding to binary16 can lift a sum by 1 part in 2048.
        let possible = |sum: &Value, total: &Value| {
            sum.as_f64().unwrap() <= total.as_f64().unwrap() * (1.0 + 1.0 / 2048.0)
        };
        let v1 = parse_unique_str(&canonical_recipe_json()).unwrap();
        for case in &v1["cases"].as_array().unwrap()[..2] {
            let state = &case["checkpoint"];
            assert!(possible(&state["sum_distance"]["value"], &state["total"]["value"]), "{state}");
        }
        assert!(round_normal_to_binary16_as_f64(WITNESS_A_INPUT_F64) > POSSIBLE_TOTALS.a as f64);
        let sync: Value = serde_json::from_slice(&sync_reset_recipe()).unwrap();
        for rank in ["local", "other"] {
            assert!(possible(&sync[rank]["sum"], &sync[rank]["total"]), "{sync}");
        }
    }

    #[test]
    fn contract_v2_recipe_is_valid_unique_key_json_with_all_four_invariants() {
        let recipe = canonical_contract_v2_recipe_json();
        let parsed = parse_unique_str(&recipe).expect("v2 recipe must be valid unique-key JSON");
        assert_eq!(parsed["schema"], CONTRACT_V2_RECIPE_SCHEMA);
        assert_eq!(
            parsed["merge_state_validation"]["cases"]
                .as_array()
                .unwrap()
                .len(),
            V2_MERGE_CASES.len()
        );
        assert!(parsed["checked_accumulation"]["int64_max_update_overflow"].is_object());
        assert!(parsed["checked_accumulation"]["self_merge_63x_doubling_overflow"].is_object());
        assert!(parsed["checked_accumulation"]["float64_sum_overflow"].is_object());
        assert!(parsed["checked_accumulation"]["inconsistent_positive_sum_zero_total"].is_object());
        assert!(parsed["strict_load_atomicity"]["unexpected_key_checkpoint"].is_object());
        assert!(parsed["strict_load_atomicity"]["missing_key_checkpoint"].is_object());
        assert_eq!(
            parsed["metric_collection_grouping"]["compute_groups"],
            json!(false)
        );
        let digest = canonical_contract_v2_recipe_sha256();
        assert_eq!(
            digest,
            "fcefc575c05e2f461f40832e6e866985346a8f2866adbffae0b0423bf7ec6f9b"
        );
    }
}
