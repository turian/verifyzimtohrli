#![forbid(unsafe_code)]
//! Claim: passing `zimtohrli`, `zimtohrli_details` or the internal `distance` or
//! `distance_batch` of `torchzimtohrli` to `torch.compile`, with the default `fullgraph=False`,
//! leaves it eager. Nothing inside it is traced, a valid pair gets the eager distance, and an
//! out-of-range or non-finite sample is still refused, with and without `dynamic=True`.
//!
//! Authority: the package's contract that scoring runs eagerly under `torch.compile`.
//!
//! Reference probe: not applicable, because `google/zimtohrli` has no `torch.compile`.
//!
//! We replay recorded observations. The observer is
//! `tools/verification/observe_compiled_entry_points.py` at `turian/torchzimtohrli`
//! `82721c660365b4f4e3742f0a2bbc36883c04c7e1`. It receives `recipe.json` on stdin and returns no
//! verdict. `fixed.json` observes the scorer at `3ee4c745d133801376e39ad095af24d967ac77b6` and
//! `broken.json` the same observer beside the scorer at
//! `8f0554f8dde707a105aeaeef7d6b5b57c33ff813`, before the fix. CPU only.

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use verifyzimtohrli::hex::to_hex;
use verifyzimtohrli::json::parse_unique_str;

const RECIPE: &str = include_str!("../fixtures/compiled-entry-points/recipe.json");
const FIXED: &str = include_str!("../fixtures/compiled-entry-points/fixed.json");
const BROKEN: &str = include_str!("../fixtures/compiled-entry-points/broken.json");
const FIXED_API_SHA256: &str = "7f13a7cc44a82948dd7209c32163f64b4801d28d4e4aef4e30cc609a47e7f693";
const BROKEN_API_SHA256: &str = "df21df19e08f8737494ca28e95c0d3126033fb1e927845acb190fbf609b80f93";

const ENTRIES: [&str; 4] = [
    "zimtohrli",
    "zimtohrli_details",
    "distance",
    "distance_batch",
];
const INPUTS: [&str; 3] = ["valid", "out_of_range", "not_finite"];

fn check(raw: &str, api_sha256: &str) -> Result<(), String> {
    let seen = parse_unique_str(raw).map_err(|e| e.to_string())?;
    if seen["input_sha256"] != to_hex(Sha256::digest(RECIPE)) {
        return Err("observation of another recipe".into());
    }
    if seen["api_sha256"] != api_sha256 {
        return Err("observation of another _api.py".into());
    }
    let cases = seen["cases"].as_array().ok_or("no cases")?;
    if cases.len() != ENTRIES.len() * INPUTS.len() * 2 {
        return Err("expected every entry, input and dynamic setting".into());
    }
    let mut rows = cases.iter();
    for entry in ENTRIES {
        for input in INPUTS {
            for dynamic in [false, true] {
                let case = rows.next().ok_or("missing case")?;
                let name = format!("{entry} {input} dynamic={dynamic}");
                if case["entry"] != entry || case["input"] != input || case["dynamic"] != dynamic {
                    return Err(format!("{name}: another case is in its place"));
                }
                let eager = &case["eager"];
                let right = if input == "valid" {
                    eager["values"].as_array().is_some_and(|x| {
                        x.len() == 1
                            && x[0]
                                .as_str()
                                .and_then(|v| v.parse::<f64>().ok())
                                .is_some_and(|v| v.is_finite() && v > 0.0)
                    })
                } else {
                    *eager == json!({"error": "ValueError"})
                };
                if !right {
                    return Err(format!("{name}: the eager call is wrong"));
                }
                if case["compiled"] != *eager {
                    return Err(format!("{name}: the compiled call differs from eager"));
                }
                if case["graphs"] != 0 {
                    return Err(format!("{name}: torch.compile traced inside the scorer"));
                }
            }
        }
    }
    Ok(())
}

#[test]
fn a_compiled_entry_point_stays_eager() {
    check(FIXED, FIXED_API_SHA256).unwrap();
}

#[test]
fn the_scorer_before_the_fix_fails() {
    // The real planted mistake: `_torchdynamo_orig_callable` leads torch.compile into the scorer.
    assert_eq!(
        check(BROKEN, BROKEN_API_SHA256).unwrap_err(),
        "zimtohrli valid dynamic=false: torch.compile traced inside the scorer"
    );
    // With dynamic=True every entry point also crashed on the valid pair.
    let seen: Value = serde_json::from_str(BROKEN).unwrap();
    let crashed = seen["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|x| x["compiled"] == json!({"error": "InternalTorchDynamoError"}))
        .map(|x| (x["input"] == "valid") && (x["dynamic"] == true))
        .collect::<Vec<_>>();
    assert_eq!(crashed, [true; 4]);
}

#[test]
fn a_crash_a_scored_bad_input_or_a_traced_graph_fails() {
    // Cases 1 and 2 are zimtohrli on the valid pair with dynamic=True and on the
    // out-of-range pair without it.
    for (case, field, value, verdict) in [
        (
            1,
            "compiled",
            json!({"error": "InternalTorchDynamoError"}),
            "differs from eager",
        ),
        (
            2,
            "compiled",
            json!({"values": ["0.5"]}),
            "differs from eager",
        ),
        (
            2,
            "eager",
            json!({"values": ["0.5"]}),
            "eager call is wrong",
        ),
        (0, "graphs", json!(1), "traced inside the scorer"),
    ] {
        let mut seen: Value = serde_json::from_str(FIXED).unwrap();
        seen["cases"][case][field] = value;
        let error = check(&seen.to_string(), FIXED_API_SHA256).unwrap_err();
        assert!(error.ends_with(verdict), "{error}");
    }
}
