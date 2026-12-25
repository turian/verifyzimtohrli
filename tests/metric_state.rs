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
//! the recipe JSON from the Rust verifier and reports raw observed dtypes, scalar values, update deltas,
//! `merge_state` outcomes, and exception metadata. All expectations, planted-mistake negative
//! controls, and verdicts live here in Rust.

use serde_json::json;
use verifyzimtohrli::claim_provenance::{PinPolicy, ProvenanceInput};
use verifyzimtohrli::json::parse_unique_str;
use verifyzimtohrli::metric_state::{
    self, RECIPE_SCHEMA, WITNESS_A_EXPECTED_BITS_HEX, WITNESS_A_EXPECTED_WIDENED_F64,
    WITNESS_A_INPUT_F64, WITNESS_B_ESTIMATE, WITNESS_B_LOADED_BITS_HEX, WITNESS_B_LOADED_F64,
    WITNESS_B_REFERENCE, canonical_recipe_json, round_normal_to_binary16_as_f64, sha256_f32_le,
};

// Live observation captured on Modal Linux x86_64 (`Python 3.13.18`, `torch 2.14.1+cpu`,
// `torchmetrics 1.9.0`) using the independently pinned unpackaged observer
// `tools/observe_metric_state.py` at `turian/torchzimtohrli` `main` commit
// `c02af9efaca15a9768f426093d22194d7b35628f` (merged from PR #311,
// `tools/observe_metric_state.py` SHA-256
// `404b13d752766a28a11bc5b9bd4a663b4a31c7b03c9c4504c99abfab94e6eed7`), running against
// `torchzimtohrli` `main` (`e7cd892`, `src/torchzimtohrli/metric.py` SHA-256
// `a23384e6336495d3581d14fbc4b6f6683498c17e35d19bdf8f59f3484fa534f8`).
const PINNED_LIVE_OBSERVATION_JSON: &str = r#"{"schema":"metric-state-observation-v1","recipe_sha256":"3c74cca528ebcc7387aad55ae3d1f72e71c3734f556dcb5e7be8e0be3898f811","torchzimtohrli_version":"0.9.1","torch_version":"2.14.1+cpu","torchmetrics_version":"1.9.0","python_version":"3.13.18","metric_module_sha256":"a23384e6336495d3581d14fbc4b6f6683498c17e35d19bdf8f59f3484fa534f8","cases":[{"name":"witness_a_narrow_high_sum","before_load":{"metric_dtype":"torch.float64","sum_distance":{"dtype":"torch.float64","shape":[],"is_integer":false,"is_finite":true,"value":0.0,"decimal":"0.0","hex":"0x0.0p+0","f64_bits_hex":"0000000000000000"},"total":{"dtype":"torch.int64","shape":[],"is_integer":true,"is_finite":true,"value":0,"decimal":"0","hex":null,"f64_bits_hex":null}},"load":{"rejected":false,"error_type":null,"error_message":null,"missing_keys":[],"unexpected_keys":[]},"after_load":{"metric_dtype":"torch.float64","sum_distance":{"dtype":"torch.float64","shape":[],"is_integer":false,"is_finite":true,"value":65504.0,"decimal":"65504.0","hex":"0x1.ffc0000000000p+15","f64_bits_hex":"40effc0000000000"},"total":{"dtype":"torch.int64","shape":[],"is_integer":true,"is_finite":true,"value":655,"decimal":"655","hex":null,"f64_bits_hex":null}},"update":null,"merge_state":{"executed":true,"succeeded":true,"error_type":null,"error_message":null,"receiver":{"metric_dtype":"torch.float64","sum_distance":{"dtype":"torch.float64","shape":[],"is_integer":false,"is_finite":true,"value":65504.0,"decimal":"65504.0","hex":"0x1.ffc0000000000p+15","f64_bits_hex":"40effc0000000000"},"total":{"dtype":"torch.int64","shape":[],"is_integer":true,"is_finite":true,"value":655,"decimal":"655","hex":null,"f64_bits_hex":null}}}},{"name":"witness_b_narrow_update_and_merge","before_load":{"metric_dtype":"torch.float64","sum_distance":{"dtype":"torch.float64","shape":[],"is_integer":false,"is_finite":true,"value":0.0,"decimal":"0.0","hex":"0x0.0p+0","f64_bits_hex":"0000000000000000"},"total":{"dtype":"torch.int64","shape":[],"is_integer":true,"is_finite":true,"value":0,"decimal":"0","hex":null,"f64_bits_hex":null}},"load":{"rejected":false,"error_type":null,"error_message":null,"missing_keys":[],"unexpected_keys":[]},"after_load":{"metric_dtype":"torch.float64","sum_distance":{"dtype":"torch.float64","shape":[],"is_integer":false,"is_finite":true,"value":2048.0,"decimal":"2048.0","hex":"0x1.0000000000000p+11","f64_bits_hex":"40a0000000000000"},"total":{"dtype":"torch.int64","shape":[],"is_integer":true,"is_finite":true,"value":1000,"decimal":"1000","hex":null,"f64_bits_hex":null}},"update":{"executed":true,"rejected":false,"error_type":null,"error_message":null,"sample_rate":48000,"reference_sha256":"20d79fc476c49426f65c8122df57c661f2689a62699b7537b04c9c45cc128e67","estimate_sha256":"192b72482703b9d5c256883a6fdd40c0d37efd391728afb7f09585747af99ed6","after_update":{"metric_dtype":"torch.float64","sum_distance":{"dtype":"torch.float64","shape":[],"is_integer":false,"is_finite":true,"value":2048.0000615119934,"decimal":"2048.0000615119934","hex":"0x1.0000008100000p+11","f64_bits_hex":"40a0000008100000"},"total":{"dtype":"torch.int64","shape":[],"is_integer":true,"is_finite":true,"value":1001,"decimal":"1001","hex":null,"f64_bits_hex":null}},"delta_sum_distance":{"is_finite":true,"value":6.151199340820312e-05,"decimal":"6.151199340820312e-05","hex":"0x1.0200000000000p-14","f64_bits_hex":"3f10200000000000"},"delta_total":1},"merge_state":{"executed":true,"succeeded":true,"error_type":null,"error_message":null,"receiver":{"metric_dtype":"torch.float64","sum_distance":{"dtype":"torch.float64","shape":[],"is_integer":false,"is_finite":true,"value":2048.0000615119934,"decimal":"2048.0000615119934","hex":"0x1.0000008100000p+11","f64_bits_hex":"40a0000008100000"},"total":{"dtype":"torch.int64","shape":[],"is_integer":true,"is_finite":true,"value":1001,"decimal":"1001","hex":null,"f64_bits_hex":null}}}},{"name":"witness_c_nan_and_negative_float_total","before_load":{"metric_dtype":"torch.float64","sum_distance":{"dtype":"torch.float64","shape":[],"is_integer":false,"is_finite":true,"value":0.5,"decimal":"0.5","hex":"0x1.0000000000000p-1","f64_bits_hex":"3fe0000000000000"},"total":{"dtype":"torch.int64","shape":[],"is_integer":true,"is_finite":true,"value":1,"decimal":"1","hex":null,"f64_bits_hex":null}},"load":{"rejected":true,"error_type":"ValueError","error_message":"Expected finite non-negative loaded 'sum_distance' state, got nan","missing_keys":null,"unexpected_keys":null},"after_load":{"metric_dtype":"torch.float64","sum_distance":{"dtype":"torch.float64","shape":[],"is_integer":false,"is_finite":true,"value":0.5,"decimal":"0.5","hex":"0x1.0000000000000p-1","f64_bits_hex":"3fe0000000000000"},"total":{"dtype":"torch.int64","shape":[],"is_integer":true,"is_finite":true,"value":1,"decimal":"1","hex":null,"f64_bits_hex":null}},"update":null,"merge_state":{"executed":true,"succeeded":true,"error_type":null,"error_message":null,"receiver":{"metric_dtype":"torch.float64","sum_distance":{"dtype":"torch.float64","shape":[],"is_integer":false,"is_finite":true,"value":0.5,"decimal":"0.5","hex":"0x1.0000000000000p-1","f64_bits_hex":"3fe0000000000000"},"total":{"dtype":"torch.int64","shape":[],"is_integer":true,"is_finite":true,"value":1,"decimal":"1","hex":null,"f64_bits_hex":null}}}}]}"#;

// The historical snapshot predates the published release pins. Exercise the same
// content checks as the CLI without claiming provenance for this fixture.
fn verify_metric_state_observation(raw: &str) -> Result<(), String> {
    metric_state::verify_metric_state_observation(
        raw,
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
    )
}

#[test]
fn ieee_binary16_rounding_matches_witness_expectations() {
    // Witness A: 65500.0 rounds to 65504.0 (0x1.ffc0000000000p+15) in IEEE-754 binary16.
    let widened_a = round_normal_to_binary16_as_f64(WITNESS_A_INPUT_F64);
    assert_eq!(widened_a, WITNESS_A_EXPECTED_WIDENED_F64);
    assert_eq!(
        format!("{:016x}", widened_a.to_bits()),
        WITNESS_A_EXPECTED_BITS_HEX
    );

    // Witness B: at 2048.0, binary16 ULP is 2.0, so a distance in (0, 1) rounds away to 0.0
    // if sum_distance is downgraded to float16, while remaining exact in float64.
    let live_delta: f64 = 6.151199340820312e-05;
    assert_eq!(
        round_normal_to_binary16_as_f64(WITNESS_B_LOADED_F64 + live_delta),
        WITNESS_B_LOADED_F64
    );
    assert!(WITNESS_B_LOADED_F64 + live_delta > WITNESS_B_LOADED_F64);

    // Exact halfway cases round to the even significand, down and then up.
    assert_eq!(round_normal_to_binary16_as_f64(2049.0), 2048.0);
    assert_eq!(round_normal_to_binary16_as_f64(2051.0), 2052.0);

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
    assert_eq!(
        verify_metric_state_observation(PINNED_LIVE_OBSERVATION_JSON),
        Ok(())
    );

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
    assert!(
        err.contains("expected invalid NaN/float32 checkpoint to be rejected"),
        "unexpected error: {err}"
    );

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
    assert!(
        err.contains("mutated prior metric state"),
        "unexpected error: {err}"
    );

    // Planted negative control 4: Structural integrity (tampered recipe digest & duplicate key).
    let mut bad_recipe_sha = baseline.clone();
    bad_recipe_sha["recipe_sha256"] = json!("0".repeat(64));
    assert!(verify_metric_state_observation(&bad_recipe_sha.to_string()).is_err());

    let duplicate_key = PINNED_LIVE_OBSERVATION_JSON.replacen(
        r#""schema":"#,
        r#""schema":"metric-state-observation-v1","schema":"#,
        1,
    );
    assert!(verify_metric_state_observation(&duplicate_key).is_err());

    // Restoring the pinned live observation recovers Ok(()).
    assert_eq!(
        verify_metric_state_observation(&baseline.to_string()),
        Ok(())
    );
}

#[test]
fn a_verified_observation_names_the_package_and_module_that_ran() {
    let message = metric_state::verify_observation_dispatch(
        PINNED_LIVE_OBSERVATION_JSON,
        &ProvenanceInput::default(),
        PinPolicy::CandidateFormat,
    )
    .unwrap();
    assert!(message.contains(r#"torchzimtohrli "0.9.1""#), "{message}");
    assert!(
        message.contains(
            "metric_module_sha256 a23384e6336495d3581d14fbc4b6f6683498c17e35d19bdf8f59f3484fa534f8"
        ),
        "{message}"
    );
}

/// Each row changes one observed value and names the check that must reject it.
#[test]
fn each_accumulation_verdict_check_rejects_its_own_mistake() {
    let baseline = parse_unique_str(PINNED_LIVE_OBSERVATION_JSON).unwrap();
    let rejects = |bad: &serde_json::Value, expected: &str| {
        let err = verify_metric_state_observation(&bad.to_string()).unwrap_err();
        assert!(err.contains(expected), "expected {expected:?}, got {err:?}");
    };
    // A float64 scalar that is consistent in every representation, one ULP off.
    let nudge = |scalar: &mut serde_json::Value| {
        let value = f64::from_bits(scalar["value"].as_f64().unwrap().to_bits() + 1);
        scalar["value"] = json!(value);
        scalar["decimal"] = json!(format!("{value:?}"));
        scalar["f64_bits_hex"] = json!(format!("{:016x}", value.to_bits()));
    };

    for case in 0..3 {
        let mut bad = baseline.clone();
        nudge(&mut bad["cases"][case]["merge_state"]["receiver"]["sum_distance"]);
        rejects(&bad, ".merge_state.receiver: expected");
    }

    let mut bad = baseline.clone();
    for snapshot in ["/update/after_update", "/merge_state/receiver"] {
        let total = bad["cases"][1].pointer_mut(snapshot).unwrap();
        total["total"]["value"] = json!(1002);
        total["total"]["decimal"] = json!("1002");
    }
    rejects(&bad, "after_update.total: expected 1001");

    let mut bad = baseline.clone();
    nudge(&mut bad["cases"][1]["update"]["delta_sum_distance"]);
    rejects(&bad, "disagrees with updated_sum - 2048.0");

    let mut bad = baseline.clone();
    bad["cases"].as_array_mut().unwrap().pop();
    rejects(&bad, "expected 3 witnesses, observed 2");

    // Only the state tensor narrows; the metric still reports float64.
    let mut bad = baseline.clone();
    bad["cases"][0]["after_load"]["sum_distance"]["dtype"] = json!("torch.float16");
    rejects(&bad, "after_load.sum_distance: expected dtype torch.float64");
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
        verify_metric_state_observation(&raw)
            .expect("supplied live observation failed verification");
    }
}
