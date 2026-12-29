#![forbid(unsafe_code)]
//! Claim: under `torch.func.vmap`, `torchzimtohrli`'s internal `nsim` returns NaN, never zero,
//! for every first and second derivative, and every third derivative with respect to
//! `reference`, of a lane with an out-of-range length or path coordinate. The other lane keeps
//! the derivatives it has on its own.
//!
//! Authority: mathematics. A bad lane has no score, so it has no derivative.
//!
//! Reference probe: not applicable, because `google/zimtohrli` has no derivatives.
//!
//! We replay recorded observations. The observer is
//! `tools/verification/observe_nsim_bad_lane.py` at `turian/torchzimtohrli`
//! `f1f27da75b5e633b77eace5199f9154ac18fd5be`. It receives `recipe.json` on stdin and returns no
//! verdict. `fixed.json` observes that commit and `broken.json` the same observer beside the
//! scorer at `6f5f0f7dab1535de9a756158f730d75445e55e82`, before the fix. CPU only.

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use verifyzimtohrli::hex::to_hex;
use verifyzimtohrli::json::parse_unique_str;

const RECIPE: &str = include_str!("../fixtures/nsim-bad-lane/recipe.json");
const FIXED: &str = include_str!("../fixtures/nsim-bad-lane/fixed.json");
const BROKEN: &str = include_str!("../fixtures/nsim-bad-lane/broken.json");
const FIXED_NSIM_SHA256: &str = "0dd1fefad63a9ac8075c985ba13ee54e6d663948225f6233378e243e56d71f09";
const BROKEN_NSIM_SHA256: &str = "18bf402d6720eaa4a81103573b9a5bf4c3ece30167bb4a60e1a8f575d80bd7df";

/// Derivative, number of blocks and values in each block for one lane of two 2x2 operands.
const DERIVATIVES: [(&str, usize, usize); 4] = [
    ("gradient", 2, 4),
    ("hessian", 4, 16),
    ("jacrev_jacrev", 4, 16),
    ("third", 1, 64),
];

fn numbers(block: &Value) -> Result<Vec<f64>, String> {
    block
        .as_array()
        .ok_or("block is not a list")?
        .iter()
        .map(|x| {
            x.as_f64()
                .ok_or_else(|| format!("not a finite number: {x}"))
        })
        .collect()
}

fn check(raw: &str, nsim_sha256: &str) -> Result<(), String> {
    let seen = parse_unique_str(raw).map_err(|e| e.to_string())?;
    if seen["input_sha256"] != to_hex(Sha256::digest(RECIPE)) {
        return Err("observation of another recipe".into());
    }
    if seen["nsim_sha256"] != nsim_sha256 {
        return Err("observation of another _nsim.py".into());
    }
    let cases = seen["cases"].as_array().ok_or("no cases")?;
    if cases.len() != 2 {
        return Err("expected the length case and the path case".into());
    }
    for (case, fault) in cases.iter().zip(["length", "path"]) {
        for (name, blocks, size) in DERIVATIVES {
            let list = |lane: &str| {
                case[name][lane]
                    .as_array()
                    .filter(|x| x.len() == blocks)
                    .ok_or_else(|| format!("{fault} {name} {lane}: expected {blocks} blocks"))
            };
            for block in list("bad")? {
                if *block != json!(vec!["nan"; size]) {
                    return Err(format!("{fault} {name}: the bad lane is not all NaN"));
                }
            }
            let mut curved = false;
            for (mapped, alone) in list("good")?.iter().zip(list("alone")?) {
                let (mapped, alone) = (numbers(mapped)?, numbers(alone)?);
                let close = |(x, y): (&f64, &f64)| (x - y).abs() <= 1e-5 * y.abs() + 1e-7;
                if mapped.len() != size
                    || alone.len() != size
                    || !mapped.iter().zip(&alone).all(close)
                {
                    return Err(format!("{fault} {name}: the good lane changed"));
                }
                curved |= alone.iter().any(|x| *x != 0.0);
            }
            if !curved {
                return Err(format!(
                    "{fault} {name}: an all-zero good lane shows nothing"
                ));
            }
        }
    }
    Ok(())
}

#[test]
fn a_bad_lane_is_nan_in_the_recorded_derivatives() {
    check(FIXED, FIXED_NSIM_SHA256).unwrap();
}

#[test]
fn the_scorer_before_the_fix_fails() {
    // The real planted mistake: NaN times a sum of the operands reaches only the gradient.
    assert_eq!(
        check(BROKEN, BROKEN_NSIM_SHA256).unwrap_err(),
        "length hessian: the bad lane is not all NaN"
    );
}

#[test]
fn one_silent_zero_or_a_changed_good_lane_fails() {
    for (name, _, _) in DERIVATIVES {
        for case in 0..2 {
            let mut seen: Value = serde_json::from_str(FIXED).unwrap();
            seen["cases"][case][name]["bad"][0][0] = json!(0.0);
            let error = check(&seen.to_string(), FIXED_NSIM_SHA256).unwrap_err();
            assert!(error.ends_with("the bad lane is not all NaN"), "{error}");

            let mut seen: Value = serde_json::from_str(FIXED).unwrap();
            let value = &mut seen["cases"][case][name]["good"][0][0];
            *value = json!(value.as_f64().unwrap() + 1.0);
            let error = check(&seen.to_string(), FIXED_NSIM_SHA256).unwrap_err();
            assert!(error.ends_with("the good lane changed"), "{error}");
        }
    }
}
