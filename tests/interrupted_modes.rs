#![forbid(unsafe_code)]
//! Claim: a `KeyboardInterrupt` at any trace event in `metric.py` or torch's `grad_mode.py`,
//! during `torchzimtohrli`'s metric `update()`, `reset()` or construction, leaves the thread modes
//! right for a caller in `torch.inference_mode`: inside that block inference mode stays on with
//! gradients off, and after it, with the traceback held or dropped, inference mode is off with
//! gradients on.
//!
//! Authority: Python's `with` statement. A block keeps its modes until it ends and then restores
//! the earlier ones.
//!
//! Reference probe: not applicable, because `google/zimtohrli` has no autograd modes.
//!
//! We replay recorded observations. The observer is
//! `tools/verification/observe_interrupted_modes.py` at `turian/torchzimtohrli`
//! `82721c660365b4f4e3742f0a2bbc36883c04c7e1`. It receives `recipe.json` on stdin and returns no
//! verdict. It catches each interrupt inside the caller's block and uses one new thread per event.
//! `fixed.json` observes the scorer at `3ee4c745d133801376e39ad095af24d967ac77b6` and
//! `broken.json` the same observer beside the scorer at
//! `8f0554f8dde707a105aeaeef7d6b5b57c33ff813`, before the fix. CPU only.

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use verifyzimtohrli::hex::to_hex;
use verifyzimtohrli::json::parse_unique_str;

const RECIPE: &str = include_str!("../fixtures/interrupted-modes/recipe.json");
const FIXED: &str = include_str!("../fixtures/interrupted-modes/fixed.json");
const BROKEN: &str = include_str!("../fixtures/interrupted-modes/broken.json");
const FIXED_METRIC_SHA256: &str =
    "03fd4eee3093def05c0e9cba9febcb4fd2f12eff2b87c3a55c46e6e6a70f7ca0";
const BROKEN_METRIC_SHA256: &str =
    "50f25ab94abcbb4d5e1a820e07db37fb9fcd8b7fe3882bd573725522d29007d9";

/// The modes a clean interrupt leaves inside the caller's block, then outside it.
const MODES: [(&str, bool); 8] = [
    ("inside_inference", true),
    ("inside_grad", false),
    ("inference", false),
    ("grad", true),
    ("requires_grad", true),
    ("released_inference", false),
    ("released_grad", true),
    ("released_requires_grad", true),
];

fn check(raw: &str, metric_sha256: &str) -> Result<(), String> {
    let seen = parse_unique_str(raw).map_err(|e| e.to_string())?;
    if seen["input_sha256"] != to_hex(Sha256::digest(RECIPE)) {
        return Err("observation of another recipe".into());
    }
    if seen["metric_sha256"] != metric_sha256 {
        return Err("observation of another metric.py".into());
    }
    for name in ["update", "reset", "construct"] {
        let operation = &seen["operations"][name];
        let points = operation["points"]
            .as_u64()
            .filter(|&n| n > 0)
            .ok_or_else(|| format!("{name}: no interrupt points"))?;
        let outcomes = operation["outcomes"]
            .as_array()
            .ok_or_else(|| format!("{name}: no outcomes"))?;
        let mut counted = 0;
        for outcome in outcomes {
            let count = outcome["count"]
                .as_u64()
                .ok_or_else(|| format!("{name}: no count"))?;
            counted += count;
            if outcome["call"] != "interrupted" {
                return Err(format!("{name}: the call swallowed the interrupt"));
            }
            for (mode, clean) in MODES {
                if outcome[mode] != clean {
                    return Err(format!("{name}: {count} interrupts changed {mode}"));
                }
            }
        }
        if counted != points {
            return Err(format!("{name}: {counted} outcomes for {points} points"));
        }
    }
    Ok(())
}

#[test]
fn an_interrupted_call_keeps_the_modes() {
    check(FIXED, FIXED_METRIC_SHA256).unwrap();
}

#[test]
fn the_scorer_before_the_fix_fails() {
    // The real planted mistake: a Python inference_mode guard that the traceback keeps alive
    // switches inference mode off inside the caller's block, and turns it
    // back on when the traceback is dropped.
    assert_eq!(
        check(BROKEN, BROKEN_METRIC_SHA256).unwrap_err(),
        "update: 4 interrupts changed inside_inference"
    );
}

#[test]
fn the_scorer_before_the_fix_also_left_inference_mode_on() {
    let seen: Value = serde_json::from_str(BROKEN).unwrap();
    for (name, count) in [("update", 8), ("reset", 4), ("construct", 4)] {
        let wrong: u64 = seen["operations"][name]["outcomes"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|x| x["inside_inference"] == false && x["released_inference"] == true)
            .map(|x| x["count"].as_u64().unwrap())
            .sum();
        assert_eq!(wrong, count, "{name}");
    }
}

#[test]
fn one_changed_mode_or_a_missing_outcome_fails() {
    for name in ["update", "reset", "construct"] {
        for (mode, clean) in MODES {
            let mut seen: Value = serde_json::from_str(FIXED).unwrap();
            seen["operations"][name]["outcomes"][0][mode] = json!(!clean);
            let error = check(&seen.to_string(), FIXED_METRIC_SHA256).unwrap_err();
            assert!(error.ends_with(&format!("changed {mode}")), "{error}");
        }
        let mut seen: Value = serde_json::from_str(FIXED).unwrap();
        seen["operations"][name]["outcomes"] = json!([]);
        let error = check(&seen.to_string(), FIXED_METRIC_SHA256).unwrap_err();
        assert!(error.contains("0 outcomes for"), "{error}");
    }
}
