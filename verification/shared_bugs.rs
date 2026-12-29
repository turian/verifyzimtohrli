#![forbid(unsafe_code)]
//! Mistakes that the sibling package torch2fmodel once made, looked for in torchzimtohrli.
//! See "Mistakes we looked for because torch2fmodel made them" in docs/reference-bugs.md.
//!
//! The observer in the torchzimtohrli repository reports numbers and no verdict. We ask whether
//! `draft_export` or a selective checkpoint spoils the first score of a process, whether every
//! order of derivative modes gives the same second and third derivative, whether Hessians stay
//! finite at edge values, whether the metric refuses a sum that no scores can produce, and whether
//! it keeps its totals inside `torch.func.functionalize`.
//!
//! The published 0.9.5 wheel must show its known wrong derivatives. We saw all of them on PyTorch
//! 2.14.1 and 2.16.0. On 2.8.0, 2.12.0 and 2.13.0 its Hessian of silence is not zero, so the claim
//! fails there. The published 0.9.7 wheel must be right except that its metric accepts impossible sums, and that a copy or a `state_dict()`
//! taken inside `functionalize` holds arbitrary totals. A later wheel, such as the published 0.9.9,
//! must be right everywhere.
//! We then plant each mistake in the observation and require its rejection.
//!
//! Reference probe: not applicable, because the pinned Google Zimtohrli has no tracer, no
//! gradient and no running mean.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::Write;
use std::process::ExitCode;
use verifyzimtohrli::claim_provenance::{
    ClaimCli, FIXED_VERSION, FIXED_WHEEL, PinPolicy, ProvenanceInput, sha256_hex,
};
use verifyzimtohrli::json::parse_record;

mod float_bits;

use float_bits::{float, hex};

const PROGRAM: &str = "shared-bugs-claims";
const SCHEMA: &str = "shared-bugs-observation-v1";
/// The releases whose results we measured. Leave them alone when a pin moves.
const LOST_FORWARD: (&str, &str) =
    ("0.9.5", "1b4cc61865e5de65ea94fbb9e30bcd59b490b74d6fca450879c63e992a492645");
const UNBOUNDED_SUM: (&str, &str) =
    ("0.9.7", "cbe9ffe0d3a02781f2e226022a6a08eaa4aa5f28831eb0162704c963d03f337d");
const OBSERVER: &str = "c63812318ac8eb3294ac55b5eaf31700ed49545eb6b285102cc01dc5496e7350";
const HELPER: &str = "0011eb7a0c29f4412854b46dca8251e9a70db4630eb64307c509231c75f521a5";

const REVERSE: &str = "reverse, reverse";
/// Orders of modes, and whether 0.9.5 loses a tangent there.
const SECOND: [(&str, bool); 5] = [
    (REVERSE, false),
    ("forward, forward", true),
    ("batched reverse, then reverse", false),
    ("functional.jvp, then reverse", false),
    ("batched forward, then reverse", false),
];
const THIRD: [(&str, bool); 5] = [
    ("reverse, reverse, reverse", false),
    ("forward, forward, forward", true),
    ("reverse, forward, forward", true),
    ("forward, forward, reverse", true),
    ("reverse, batched reverse, reverse", false),
];
const HESSIAN: [&str; 3] = [REVERSE, "reverse, forward", "functional.hvp"];
/// Half the distance between the two positions of our finite differences.
const STEP: f64 = 0.5;
/// The largest relative gap we allow between modes. We measured about 1e-6 in binary32.
const MODES_AGREE: f64 = 1e-4;
/// The central difference has its own error, from the step and from binary32. We measured 0.12% for
/// the second derivative and 0.37% for the third on PyTorch 2.8.0 to 2.16.0, and 0.11% and 0.36%
/// without AVX. We allow twice the larger ones. No other step that we tried makes both smaller.
const SECOND_AGREES: f64 = 0.0025;
const THIRD_AGREES: f64 = 0.0075;

/// A pair of clips: a name, whether its score must be 0, whether the gradient must be 0 (an
/// even function of the prediction, or a score at its minimum), and whether we require a nonzero
/// Hessian. The other Hessians are too close to rounding error to require one.
const EDGES: [(&str, bool, bool, bool); 6] = [
    ("silence", true, true, false),
    ("silent prediction", false, true, true),
    ("silent reference", false, false, true),
    ("identical", true, true, true),
    ("subnormal", true, true, false),
    ("identical full scale", true, true, false),
];
/// A sum, its count, and whether scores can produce it. Each distance is at most 1, and saving
/// the sum 259 in bfloat16 rounds it to 260.
const STATES: [(f64, i64, bool); 5] =
    [(2.0, 2, true), (260.0, 259, true), (2.0, 1, false), (500.0, 1, false), (1e300, 2, false)];
const OPERATIONS: [&str; 2] = ["load_state_dict", "merge_state"];

/// The scorer has a custom gradient, which PyTorch refuses inside `functionalize`.
const REFUSED: &str = "RuntimeError";
/// An operation on a metric that holds one pair, how many pairs it then holds, whether PyTorch may
/// refuse it, and whether it copies the totals inside `functionalize`.
const FUNCTIONALIZED: [(&str, i64, bool, bool); 9] = [
    ("construct", 1, false, false),
    ("update", 2, true, false),
    ("forward", 2, true, false),
    ("compute", 1, false, false),
    ("reset", 1, false, false),
    ("merge_state", 2, false, false),
    ("load_state_dict", 2, false, false),
    ("deepcopy", 1, false, true),
    ("state_dict", 1, false, true),
];

type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Release {
    LostForward,
    UnboundedSum,
    Later,
}

/// Exporting is the slowest part and 0.9.5 has no known failure there, so we leave it out. Another
/// claim, metric-subclass-claims, covers the transform wrappers that 0.9.5 leaves in metric state.
fn recipe(release: Release) -> Vec<u8> {
    let functionalized: &[_] = if release == Release::LostForward { &[] } else { &FUNCTIONALIZED };
    let recipe = json!({
        "schema": "shared-bugs-recipe-v1",
        "samples": 128, "export_samples": (release != Release::LostForward).then_some(128),
        "noise_seed": 0, "other_seed": 5, "other_gain": 0.2,
        "direction_seed": 9, "direction_gain": 0.01, "position": 0.3, "step": STEP,
        "cotangents": [1.0, -2.0, 0.5],
        "saved_op": "aten.pow.Tensor_Tensor",
        "edges": EDGES.map(|edge| edge.0),
        "states": STATES.map(|(sum, count, _)| json!([sum, count])),
        "functionalized": functionalized.iter().map(|row| row.0).collect::<Vec<_>>(),
    });
    let mut bytes = serde_json::to_vec(&recipe).unwrap();
    bytes.push(b'\n');
    bytes
}

// Every float below is the 16 hex digits of its binary64 encoding.

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Export {
    score_type: String,
    score: String,
    total: String,
    other_score: String,
    other_exported_score: String,
    other_gradient: String,
    other_gradient_difference: String,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Gradient {
    score: String,
    saved: u64,
    l1: String,
    sha256: String,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Checkpoints {
    first: Gradient,
    second: Gradient,
    plain: Gradient,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Derivatives {
    first_nearby: [String; 2],
    second_nearby: [String; 2],
    second: BTreeMap<String, String>,
    third: BTreeMap<String, String>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Edge {
    name: String,
    score: String,
    gradient: String,
    norms: BTreeMap<String, String>,
    differences: BTreeMap<String, String>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Sum {
    operation: String,
    error: Option<String>,
    sum: String,
    total: i64,
    mean: String,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Used {
    operation: String,
    error: Option<String>,
    wrapped: bool,
    total: i64,
    mean: Option<String>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Functionalized {
    score: String,
    rows: Vec<Used>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Results {
    first_checkpoint: Checkpoints,
    first_export: Vec<Export>,
    derivatives: Derivatives,
    edges: Vec<Edge>,
    running_sums: Vec<Sum>,
    functionalized: Functionalized,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    recipe_sha256: String,
    python: String,
    torch: String,
    torchmetrics: String,
    torchzimtohrli_version: String,
    results: Results,
}

fn require(holds: bool, message: impl FnOnce() -> String) -> Result<()> {
    if holds { Ok(()) } else { Err(message()) }
}

/// False for NaN.
fn close(seen: f64, right: f64, relative: f64) -> bool {
    (seen - right).abs() <= relative * right.abs()
}

/// A distance far enough from 0 and 1 to tell right from wrong.
fn telling(score: f64) -> bool {
    score > 1e-3 && score < 0.99
}

fn check_export(export: &Export) -> Result<()> {
    require(export.score_type == "Tensor", || format!("the score is a {}", export.score_type))?;
    let (score, other) = (float(&export.score)?, float(&export.other_score)?);
    require(telling(score) && telling(other) && score != other, || {
        format!("scores {score} and {other} cannot tell right from wrong")
    })?;
    require(export.total == export.score, || "a running total lost the score".into())?;
    require(export.other_exported_score == export.other_score, || {
        "the exported program gives another score on a new pair".into()
    })?;
    let gradient = float(&export.other_gradient)?;
    let difference = float(&export.other_gradient_difference)?;
    require(gradient > 1e-6 && gradient.is_finite() && difference <= MODES_AGREE * gradient, || {
        format!("the exported program's gradient is off by {difference} of {gradient}")
    })
}

fn check_checkpoints(runs: &Checkpoints) -> Result<()> {
    let size = float(&runs.plain.l1)?;
    require(runs.plain.saved == 0 && size > 1e-6 && size.is_finite(), || {
        format!("the gradient without a checkpoint has magnitude {size}")
    })?;
    for (name, run) in [("first", &runs.first), ("second", &runs.second)] {
        // Without a saved operation the checkpoint recomputes everything and tests nothing.
        require(run.saved > 0, || format!("the {name} checkpoint saved nothing"))?;
        let same = run.score == runs.plain.score && run.sha256 == runs.plain.sha256;
        require(same && run.l1 == runs.plain.l1, || {
            format!("the {name} checkpoint changed the score or its gradient")
        })?;
    }
    Ok(())
}

fn central_difference(below: &[String; 2]) -> Result<f64> {
    Ok((float(&below[1])? - float(&below[0])?) / (2.0 * STEP))
}

/// Compare every order of modes with reverse mode, and reverse mode with a central difference
/// of the derivative one order below.
fn check_order(
    seen: &BTreeMap<String, String>, orders: &[(&str, bool); 5], below: &[String; 2],
    agrees: f64, lost: bool,
) -> Result<()> {
    let difference = central_difference(below)?;
    require(difference.abs() > 1e-9 && seen.len() == orders.len(), || {
        format!("a central difference of {difference} and {} orders of modes", seen.len())
    })?;
    let value = |name: &str| float(seen.get(name).ok_or(format!("missing {name}"))?);
    let reverse = value(orders[0].0)?;
    require(close(reverse, difference, agrees), || {
        format!("reverse mode gives {reverse}, a central difference {difference}")
    })?;
    for &(name, known) in orders {
        let one = value(name)?;
        let holds = if lost && known {
            one.is_finite() && !close(one, reverse, 0.5)
        } else {
            close(one, reverse, MODES_AGREE)
        };
        require(holds, || format!("{name} gives {one}, reverse mode {reverse}"))?;
    }
    Ok(())
}

fn check_edge(edge: &Edge, release: Release, rule: (&str, bool, bool, bool)) -> Result<()> {
    let (name, same, flat, curved) = rule;
    let (score, gradient) = (float(&edge.score)?, float(&edge.gradient)?);
    require(edge.name == name, || format!("observed {:?}", edge.name))?;
    require(if same { score.abs() <= 1e-6 } else { telling(score) }, || format!("score {score}"))?;
    require(if flat { gradient <= 1e-6 } else { gradient > 1e-4 && gradient < 1e3 }, || {
        format!("gradient of size {gradient}")
    })?;
    require(edge.norms.len() == HESSIAN.len() && edge.differences.len() == HESSIAN.len(), || {
        "another set of modes".into()
    })?;
    for mode in HESSIAN {
        let of = |map: &BTreeMap<String, String>| float(map.get(mode).ok_or("missing mode")?);
        let (norm, difference) = (of(&edge.norms)?, of(&edge.differences)?);
        // 0.9.5 has a zero slope where rounding lifts the similarity to 1.
        let sized = match (release, same) {
            (Release::LostForward, true) => norm == 0.0,
            _ => norm.is_finite() && (!curved || norm > 1e-3),
        };
        require(sized && difference <= MODES_AGREE * norm + 1e-6, || {
            format!("{mode} gives a Hessian product of size {norm}, {difference} from reverse mode")
        })?;
    }
    Ok(())
}

/// What the metric must hold after one operation, from a sum of 1 over two examples.
fn right_sum(operation: &str, sum: f64, count: i64, accepts: bool) -> Sum {
    let (sum, total) = match (accepts, operation) {
        (false, _) => (1.0, 2),
        (true, "merge_state") => (sum + 1.0, count + 2),
        (true, _) => (sum, count),
    };
    let error = (!accepts).then(|| "RuntimeError".into());
    // The mean leaves the metric in binary32.
    let mean = hex(f64::from((sum / total as f64) as f32));
    Sum { operation: operation.into(), error, sum: hex(sum), total, mean }
}

fn right_sums(release: Release) -> Vec<Sum> {
    let accepts = |possible| possible || release != Release::Later;
    STATES
        .iter()
        .flat_map(|&(sum, count, possible)| {
            OPERATIONS.map(|operation| right_sum(operation, sum, count, accepts(possible)))
        })
        .collect()
}

fn check_sums(seen: &[Sum], release: Release) -> Result<()> {
    let right = right_sums(release);
    require(seen.len() == right.len(), || format!("{} running sums", seen.len()))?;
    for (index, (seen, right)) in seen.iter().zip(&right).enumerate() {
        let same = seen.operation == right.operation
            && seen.error.is_some() == right.error.is_some()
            && (&seen.sum, seen.total, &seen.mean) == (&right.sum, right.total, &right.mean);
        let (sum, count, _) = STATES[index / OPERATIONS.len()];
        require(same, || {
            let verb = if right.error.is_some() { "refuse" } else { "accept" };
            format!("{} of the sum {sum} over {count} must {verb} it", right.operation)
        })?;
    }
    Ok(())
}

/// A row that a right metric gives. All pairs are equal, so every mean is the score of one.
fn right_use(score: &str, (operation, pairs, refused, _): (&str, i64, bool, bool)) -> Used {
    Used {
        operation: operation.into(),
        error: refused.then(|| REFUSED.into()),
        wrapped: false,
        total: if refused { 1 } else { pairs },
        mean: Some(score.into()),
    }
}

fn check_functionalized(seen: &Functionalized, release: Release) -> Result<()> {
    if release == Release::LostForward {
        return require(seen.rows.is_empty(), || "expected no rows for 0.9.5".into());
    }
    let count = seen.rows.len();
    require(telling(float(&seen.score)?) && count == FUNCTIONALIZED.len(), || {
        format!("{count} rows and a score of {}", seen.score)
    })?;
    for (row, (operation, pairs, refusable, copies)) in seen.rows.iter().zip(FUNCTIONALIZED) {
        require(row.operation == operation, || format!("observed {:?}", row.operation))?;
        // A refused call must leave the one pair that the metric held.
        let held = match row.error.as_deref() {
            None => row.total == pairs,
            Some(error) => refusable && error == REFUSED && row.total == 1,
        };
        let right = held && !row.wrapped && row.mean.as_ref() == Some(&seen.score);
        let known = copies && release == Release::UnboundedSum;
        require(right != known, || {
            let wanted = if known { "arbitrary totals" } else { "the right totals" };
            format!("{operation}: expected {wanted}, observed {} and {:?}", row.total, row.mean)
        })?;
    }
    Ok(())
}

fn verdict(release: Release, results: &Results) -> Result<()> {
    let lost = release == Release::LostForward;
    let exports = usize::from(!lost);
    require(results.first_export.len() == exports, || format!("expected {exports} exports"))?;
    for export in &results.first_export {
        check_export(export).map_err(|e| format!("draft_export: {e}"))?;
    }
    check_checkpoints(&results.first_checkpoint)?;
    let derivatives = &results.derivatives;
    check_order(&derivatives.second, &SECOND, &derivatives.first_nearby, SECOND_AGREES, lost)
        .map_err(|e| format!("second derivative: {e}"))?;
    check_order(&derivatives.third, &THIRD, &derivatives.second_nearby, THIRD_AGREES, lost)
        .map_err(|e| format!("third derivative: {e}"))?;
    require(results.edges.len() == EDGES.len(), || format!("{} edges", results.edges.len()))?;
    for (edge, rule) in results.edges.iter().zip(EDGES) {
        check_edge(edge, release, rule).map_err(|e| format!("{}: {e}", rule.0))?;
    }
    check_sums(&results.running_sums, release)?;
    check_functionalized(&results.functionalized, release)
        .map_err(|e| format!("inside functionalize: {e}"))
}

/// Every place where we plant a mistake: a JSON pointer and the wrong value to put there.
fn mistakes(release: Release, right: &Value) -> Vec<(String, Value)> {
    let (zero, nan) = (json!(hex(0.0)), json!(hex(f64::NAN)));
    let export = |field: &str| format!("/first_export/0/{field}");
    let copy = |pointer: &str| right.pointer(pointer).cloned().unwrap_or_default();
    let mut planted = vec![
        // torch2fmodel 0.9.6 left a fake constant table behind, or a wrapped one.
        (export("score_type"), json!("FakeTensor")),
        (export("total"), zero.clone()),
        (export("other_exported_score"), copy(&export("score"))),
        (export("other_gradient_difference"), copy(&export("other_gradient"))),
        // It then returned an all-zero gradient from the first checkpoint.
        ("/first_checkpoint/first/l1".into(), zero.clone()),
        ("/first_checkpoint/first/sha256".into(), json!("0")),
        ("/first_checkpoint/second/score".into(), zero.clone()),
        ("/first_checkpoint/first/saved".into(), json!(0)),
        // A gradient where the score is flat, and no curvature at its minimum.
        ("/edges/3/gradient".into(), json!(hex(0.01))),
        ("/edges/3/norms/reverse, reverse".into(), zero.clone()),
    ];
    for (order, names) in [("second", SECOND), ("third", THIRD)] {
        for (name, _) in names {
            let pointer = format!("/derivatives/{order}/{name}");
            planted.extend([(pointer.clone(), zero.clone()), (pointer, nan.clone())]);
        }
    }
    for index in 0..EDGES.len() {
        for mode in HESSIAN {
            planted.push((format!("/edges/{index}/norms/{mode}"), nan.clone()));
            planted.push((format!("/edges/{index}/differences/{mode}"), json!(hex(1e6))));
        }
    }
    for index in 0..STATES.len() * OPERATIONS.len() {
        let pointer = format!("/running_sums/{index}/error");
        let flipped = if copy(&pointer).is_null() { json!("ValueError") } else { Value::Null };
        planted.push((pointer, flipped));
        planted.push((format!("/running_sums/{index}/sum"), json!(hex(7.0))));
    }
    for (index, rule) in FUNCTIONALIZED.into_iter().enumerate() {
        let pointer = format!("/functionalized/rows/{index}");
        if rule.3 && release == Release::UnboundedSum {
            let score = pair_score(right);
            planted.push((pointer, json!(right_use(&score, rule))));
        } else {
            planted.push((format!("{pointer}/wrapped"), json!(true)));
            planted.push((format!("{pointer}/total"), json!(94_705_894_000_589_i64)));
        }
    }
    planted
}

/// The score of the pair that we use inside `functionalize`.
fn pair_score(results: &Value) -> String {
    results["functionalized"]["score"].as_str().unwrap_or_default().into()
}

fn plant(release: Release, results: &Results) -> Result<usize> {
    let right = serde_json::to_value(results).map_err(|e| e.to_string())?;
    let mut rejected = 0;
    let mut reject = |release, name: &str, wrong: Value| {
        let wrong: Results = serde_json::from_value(wrong).map_err(|e| format!("{name}: {e}"))?;
        rejected += 1;
        require(verdict(release, &wrong).is_err(), || format!("accepted a mistake: {name}"))
    };
    for (pointer, value) in mistakes(release, &right) {
        let mut wrong = right.clone();
        *wrong.pointer_mut(&pointer).ok_or(format!("nothing at {pointer}"))? = value;
        reject(release, &pointer, wrong)?;
    }
    // An error that every order of modes shares shows only against the central difference.
    let derivatives = &results.derivatives;
    for (order, names, below, agrees) in [
        ("second", SECOND, &derivatives.first_nearby, SECOND_AGREES),
        ("third", THIRD, &derivatives.second_nearby, THIRD_AGREES),
    ] {
        for error in [1.01 * agrees, -1.01 * agrees] {
            let value = hex(central_difference(below)? * (1.0 + error));
            let mut shared = right.clone();
            shared["derivatives"][order] = names.iter().map(|&(name, _)| (name, value.as_str())).collect();
            reject(release, &format!("every {order} derivative off by {error}"), shared)?;
        }
    }
    let mut without_export = right.clone();
    without_export["first_export"] = json!([]);
    reject(Release::LostForward, "right derivatives given as 0.9.5", without_export)?;
    if release == Release::UnboundedSum {
        // A later release must bound the sums and copy the totals right, not only one of them.
        let mut bounded = right.clone();
        bounded["running_sums"] = json!(right_sums(Release::Later));
        reject(release, "bounded sums given as 0.9.7", bounded.clone())?;
        reject(Release::Later, "arbitrary copies in a later release", bounded.clone())?;
        let score = pair_score(&right);
        let copied = json!(FUNCTIONALIZED.map(|rule| right_use(&score, rule)));
        let mut unbounded = right;
        unbounded["functionalized"]["rows"] = copied.clone();
        reject(Release::Later, "impossible sums in a later release", unbounded)?;
        bounded["functionalized"]["rows"] = copied;
        let bounded = serde_json::from_value(bounded).map_err(|e| e.to_string())?;
        verdict(Release::Later, &bounded).map_err(|e| format!("rejected a right release: {e}"))?;
    }
    Ok(rejected)
}

/// `CandidateFormat` allows a wheel other than the two published ones. It must be right everywhere.
fn check(buf: &str, files: &ProvenanceInput, policy: PinPolicy) -> Result<String> {
    let candidate = policy == PinPolicy::CandidateFormat;
    let obs: Observation =
        parse_record(buf.as_bytes()).map_err(|e| format!("invalid observation: {e}"))?;
    let wheel = files.wheel_sha256.as_deref().ok_or("name the installed wheel with --wheel")?;
    let release = match (obs.torchzimtohrli_version.as_str(), wheel) {
        LOST_FORWARD => Release::LostForward,
        UNBOUNDED_SUM => Release::UnboundedSum,
        (FIXED_VERSION, FIXED_WHEEL) if !candidate => Release::Later,
        (_, sha) if candidate && ![LOST_FORWARD.1, UNBOUNDED_SUM.1, FIXED_WHEEL].contains(&sha) => {
            Release::Later
        }
        (version, sha) => {
            return Err(format!(
                "wheel {sha} of version {version} is not a published one; use --allow-candidate-pins for a later wheel"
            ));
        }
    };
    let sha = sha256_hex(&recipe(release));
    require(obs.schema == SCHEMA && obs.recipe_sha256 == sha, || {
        format!("expected {SCHEMA} and recipe {sha}")
    })?;
    require(!obs.python.is_empty() && !obs.torch.is_empty() && !obs.torchmetrics.is_empty(), || {
        "missing runtime metadata".into()
    })?;
    require(
        files.observer_sha256.as_deref() == Some(OBSERVER)
            && files.installation_helper_sha256.as_deref() == Some(HELPER),
        || format!("expected observer {OBSERVER} and verify_wheel.py {HELPER}"),
    )?;
    verdict(release, &obs.results)?;
    let result = match release {
        Release::LostForward => {
            "KNOWN FAILURE: forward mode over forward mode loses a tangent, Hessians vanish at a score of 0, and the metric accepts impossible sums".into()
        }
        Release::UnboundedSum => format!(
            "PASS the first export and checkpoint, second and third derivatives and edge Hessians\nKNOWN FAILURE: the metric accepts a sum above 1 per example\nKNOWN FAILURE: a metric copied inside functionalize holds arbitrary totals\n{} planted mistakes rejected",
            plant(release, &obs.results)?
        ),
        Release::Later => {
            format!("PASS every case, {} planted mistakes rejected", plant(release, &obs.results)?)
        }
    };
    Ok(format!(
        "{result}\non torchzimtohrli {}, wheel {wheel}, observer {OBSERVER}, recipe {sha}, Python {}, torch {}, torchmetrics {}",
        obs.torchzimtohrli_version, obs.python, obs.torch, obs.torchmetrics
    ))
}

const CLI: ClaimCli = ClaimCli {
    program: PROGRAM,
    usage: "usage: shared-bugs-claims <inputs [0.9.5]|check>",
    failure: "FAIL ",
    recipe: || recipe(Release::Later),
    check,
    controls: None,
};

fn main() -> ExitCode {
    if !std::env::args().skip(1).eq(["inputs", LOST_FORWARD.0]) {
        return CLI.main();
    }
    match std::io::stdout().write_all(&recipe(Release::LostForward)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("FAIL {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers near the ones we measured, in the shape a release gives.
    fn results(release: Release) -> Results {
        let lost = release == Release::LostForward;
        let orders = |names: [(&str, bool); 5], value: f64| -> BTreeMap<String, String> {
            let seen = |known| if lost && known { -0.35 * value } else { value };
            names.iter().map(|&(name, known)| (name.into(), hex(seen(known)))).collect()
        };
        let gradient = |saved| Gradient {
            score: hex(0.0027), saved, l1: hex(0.08), sha256: "right".into(),
        };
        let export = || Export {
            score_type: "Tensor".into(), score: hex(0.0038), total: hex(0.0038),
            other_score: hex(0.0042), other_exported_score: hex(0.0042),
            other_gradient: hex(0.028), other_gradient_difference: hex(4e-8),
        };
        let edge = |(name, same, flat, _): (&str, bool, bool, bool)| Edge {
            name: name.into(),
            score: hex(if same { 0.0 } else { 0.006 }),
            gradient: hex(if flat { 0.0 } else { 0.013 }),
            norms: HESSIAN.map(|m| (m.into(), hex(if lost && same { 0.0 } else { 0.5 }))).into(),
            differences: HESSIAN.map(|m| (m.into(), hex(0.0))).into(),
        };
        let used = |rule: (&str, i64, bool, bool)| {
            let mut row = right_use(&hex(0.0027), rule);
            if rule.3 && release == Release::UnboundedSum {
                (row.total, row.mean) = (94_705_894_000_589, Some(hex(0.0)));
            }
            row
        };
        Results {
            first_checkpoint: Checkpoints { first: gradient(3), second: gradient(3), plain: gradient(0) },
            first_export: (!lost).then(export).into_iter().collect(),
            derivatives: Derivatives {
                first_nearby: [hex(-2.67e-5), hex(-2.41e-5)],
                second_nearby: [hex(2.52e-6), hex(2.60e-6)],
                second: orders(SECOND, 2.6e-6),
                third: orders(THIRD, 8e-8),
            },
            edges: EDGES.map(edge).into(),
            running_sums: right_sums(release),
            functionalized: Functionalized {
                score: hex(0.0027),
                rows: if lost { vec![] } else { FUNCTIONALIZED.map(used).into() },
            },
        }
    }

    #[test]
    fn a_metric_may_come_to_score_inside_functionalize_but_not_lose_a_pair() {
        for (total, error, right) in
            [(2, None, true), (1, None, false), (2, Some(REFUSED), false), (1, Some("KeyError"), false)]
        {
            let mut seen = results(Release::Later);
            let update = &mut seen.functionalized.rows[1];
            (update.total, update.error) = (total, error.map(Into::into));
            assert_eq!(verdict(Release::Later, &seen).is_ok(), right);
        }
    }

    const RELEASES: [Release; 3] = [Release::LostForward, Release::UnboundedSum, Release::Later];

    #[test]
    fn each_release_passes_only_as_itself() {
        for release in RELEASES {
            for claimed in RELEASES {
                assert_eq!(verdict(claimed, &results(release)).is_ok(), claimed == release);
            }
        }
    }

    #[test]
    fn every_planted_mistake_is_rejected() {
        // Two mistakes in each of 10 derivatives, 18 Hessians, 10 sums and 9 metric
        // operations, two errors that all modes share in each of two orders, and 11 others. A copy in
        // 0.9.7 has one, and that release has 3 more.
        assert_eq!(plant(Release::Later, &results(Release::Later)).unwrap(), 109);
        assert_eq!(plant(Release::UnboundedSum, &results(Release::UnboundedSum)).unwrap(), 110);
    }

    #[test]
    fn provenance_and_record_shape_are_checked() {
        let text = |(version, _): (&str, &str), release| {
            serde_json::to_string(&Observation {
                schema: SCHEMA.into(),
                recipe_sha256: sha256_hex(&recipe(release)),
                python: "3".into(),
                torch: "2".into(),
                torchmetrics: "1".into(),
                torchzimtohrli_version: version.into(),
                results: results(release),
            })
            .unwrap()
        };
        let pinned = |wheel: &str| ProvenanceInput {
            wheel_sha256: Some(wheel.into()),
            observer_sha256: Some(OBSERVER.into()),
            installation_helper_sha256: Some(HELPER.into()),
        };
        let old = text(LOST_FORWARD, Release::LostForward);
        let new = text(UNBOUNDED_SUM, Release::UnboundedSum);
        assert!(check(&old, &pinned(LOST_FORWARD.1), PinPolicy::PinnedRelease).unwrap().starts_with("KNOWN FAILURE"));
        assert!(check(&new, &pinned(UNBOUNDED_SUM.1), PinPolicy::PinnedRelease).unwrap().starts_with("PASS"));
        let later = text(("0.9.9", ""), Release::Later);
        assert!(check(&later, &pinned(HELPER), PinPolicy::CandidateFormat).unwrap().starts_with("PASS every case"));
        assert!(check(&later, &pinned(HELPER), PinPolicy::PinnedRelease).unwrap_err().contains("not a published"));
        assert!(check(&later, &pinned(UNBOUNDED_SUM.1), PinPolicy::CandidateFormat).is_err());
        // The published fix must be right everywhere, without the flag that a candidate needs.
        let fixed = |release| text((FIXED_VERSION, ""), release);
        let right = fixed(Release::Later);
        assert!(check(&right, &pinned(FIXED_WHEEL), PinPolicy::PinnedRelease).unwrap().starts_with("PASS every case"));
        assert!(check(&fixed(Release::UnboundedSum), &pinned(FIXED_WHEEL), PinPolicy::PinnedRelease).is_err());
        for (text, wheel, policy) in [
            (&right, FIXED_WHEEL, PinPolicy::CandidateFormat),
            (&right, UNBOUNDED_SUM.1, PinPolicy::PinnedRelease),
            (&new, FIXED_WHEEL, PinPolicy::PinnedRelease),
        ] {
            assert!(check(text, &pinned(wheel), policy).unwrap_err().contains("not a published"));
        }
        for files in [
            ProvenanceInput { wheel_sha256: None, ..pinned(UNBOUNDED_SUM.1) },
            ProvenanceInput { observer_sha256: Some(HELPER.into()), ..pinned(UNBOUNDED_SUM.1) },
            ProvenanceInput { installation_helper_sha256: None, ..pinned(UNBOUNDED_SUM.1) },
        ] {
            assert!(check(&new, &files, PinPolicy::PinnedRelease).is_err());
        }
        let repeated = new.replacen("\"total\":", "\"total\":\"0\",\"total\":", 1);
        assert!(check(&repeated, &pinned(UNBOUNDED_SUM.1), PinPolicy::PinnedRelease).unwrap_err().starts_with("invalid"));
    }
}
