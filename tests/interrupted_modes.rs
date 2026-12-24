#![forbid(unsafe_code)]
//! Claim: a `KeyboardInterrupt` anywhere in `torchzimtohrli`'s metric `update()`, `reset()` or
//! construction leaves the caller's thread modes as they were, both while the traceback is held
//! and after it is dropped, when the caller is inside `torch.inference_mode`.
//!
//! Authority: Python's `with` statement. A block restores its modes when an exception leaves it.
//!
//! Reference probe: not applicable, because `google/zimtohrli` has no autograd modes.
//!
//! We replay recorded observations. The observer is
//! `tools/verification/observe_interrupted_modes.py` at `turian/torchzimtohrli`
//! `1cd09fc12e2901ff4d4ab2a5269c4da78ba4547c`. It receives `recipe.json` on stdin and returns no
//! verdict. It interrupts at every trace event in `metric.py` and torch's `grad_mode.py`, one new
//! thread per event. `fixed.json` observes the scorer at
//! `3ee4c745d133801376e39ad095af24d967ac77b6` and `broken.json` the same observer beside the
//! scorer at `8f0554f8dde707a105aeaeef7d6b5b57c33ff813`, before the fix. CPU only.

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use verifyzimtohrli::json::parse_unique_str;

const RECIPE: &str = include_str!("../fixtures/interrupted-modes/recipe.json");
const FIXED: &str = include_str!("../fixtures/interrupted-modes/fixed.json");
const BROKEN: &str = include_str!("../fixtures/interrupted-modes/broken.json");
const FIXED_METRIC_SHA256: &str =
    "03fd4eee3093def05c0e9cba9febcb4fd2f12eff2b87c3a55c46e6e6a70f7ca0";
const BROKEN_METRIC_SHA256: &str =
    "50f25ab94abcbb4d5e1a820e07db37fb9fcd8b7fe3882bd573725522d29007d9";

/// The modes a clean interrupt leaves outside the caller's block.
const MODES: [(&str, bool); 6] = [
    ("inference", false),
    ("grad", true),
    ("requires_grad", true),
    ("released_inference", false),
    ("released_grad", true),
    ("released_requires_grad", true),
];

fn check(raw: &str, metric_sha256: &str) -> Result<(), String> {
    let seen = parse_unique_str(raw).map_err(|e| e.to_string())?;
    if seen["input_sha256"] != format!("{:x}", Sha256::digest(RECIPE)) {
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
    // turns inference mode back on when the traceback is dropped.
    assert_eq!(
        check(BROKEN, BROKEN_METRIC_SHA256).unwrap_err(),
        "update: 8 interrupts changed released_inference"
    );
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
