//! `Zimtohrli` state written inside `torch.func.grad` and `jvp`.
//! See "torchzimtohrli keeps torch.func wrappers in its metric state" in docs/reference-bugs.md.
use super::*;
use crate::json::record_from_value;
use serde::{Deserialize, Serialize};

const RECIPE: &str = "metric-transforms-recipe-v1";
pub(super) const OBSERVATION: &str = "metric-transforms-observation-v1";
const PINS: ReleasePins = ReleasePins {
    version: sync_reset::VERSION,
    wheel: sync_reset::WHEEL,
    observer: "74e836cf34d29ba6cde6eaf7496af4604d1d54f50fac29a9055c5e1cf7a4d4ac",
    // The wheel digest already fixes the module, and this observer does not report it.
    module: None,
    helper: sync_reset::HELPER,
};
const TRANSFORMS: [&str; 2] = ["grad", "jvp"];
const OPERATIONS: [&str; 8] = [
    "construct",
    "update",
    "forward",
    "compute",
    "reset",
    "merge_state",
    "cast",
    "refused_unsync",
];

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Case {
    transform: String,
    operation: String,
    /// What the operation raised inside the transform.
    error: Option<String>,
    /// The running totals that are still transform wrappers afterwards.
    wrapped: Vec<String>,
    deepcopy_error: Option<String>,
    pickle_error: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Gradient {
    nonzero: bool,
    matches_backward: bool,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observed {
    cases: Vec<Case>,
    forward_gradient: Gradient,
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
    observed: Observed,
}

pub(super) fn recipe() -> Vec<u8> {
    let recipe = json!({"schema": RECIPE, "samples": 1024, "shift": 5, "gain": 0.65});
    let mut bytes = serde_json::to_vec(&recipe).unwrap();
    bytes.push(b'\n');
    bytes
}

/// Every operation works and leaves plain totals. Only an `unsync()` with
/// nothing synced is refused. `forward` still returns the backward gradient.
fn right() -> Observed {
    let cases = TRANSFORMS.iter().flat_map(|transform| {
        OPERATIONS.iter().map(|operation| Case {
            transform: transform.to_string(),
            operation: operation.to_string(),
            error: (*operation == "refused_unsync").then(|| "TorchMetricsUserError".into()),
            wrapped: Vec::new(),
            deepcopy_error: None,
            pickle_error: None,
        })
    });
    Observed {
        cases: cases.collect(),
        forward_gradient: Gradient { nonzero: true, matches_backward: true },
    }
}

/// Construction fails. `update`, `forward`, `reset` and `merge_state` leave
/// wrapped totals, and `compute` leaves a wrapped cached mean, so none of those
/// metrics can be copied or pickled.
fn wrong() -> Observed {
    let mut seen = right();
    let refusal = || Some("NotImplementedError".to_string());
    for case in &mut seen.cases {
        match case.operation.as_str() {
            "construct" => case.error = refusal(),
            "update" | "forward" | "reset" | "merge_state" => {
                case.wrapped = vec!["sum_distance".into(), "total".into()];
                case.deepcopy_error = refusal();
                case.pickle_error = refusal();
            }
            "compute" => {
                case.deepcopy_error = refusal();
                case.pickle_error = refusal();
            }
            _ => {}
        }
    }
    seen
}

fn verdict(version: &str, seen: &Observed) -> Result<String, String> {
    // Every later release must be right, also when the pin moves.
    let known = version == "0.9.5";
    let want = if known { wrong() } else { right() };
    if seen.forward_gradient != want.forward_gradient {
        return Err(format!(
            "forward gradient: expected {:?}, observed {:?}",
            want.forward_gradient, seen.forward_gradient
        ));
    }
    if seen.cases.len() != want.cases.len() {
        return Err(format!("cases: expected {}, observed {}", want.cases.len(), seen.cases.len()));
    }
    for (seen, want) in seen.cases.iter().zip(&want.cases) {
        if seen != want {
            return Err(format!(
                "{} {}: expected {want:?}, observed {seen:?}",
                want.transform, want.operation
            ));
        }
    }
    Ok(if known {
        format!(
            "KNOWN FAILURE in torchzimtohrli {version}: torch.func wrappers stay in the metric state"
        )
    } else {
        format!("PASS torchzimtohrli {version}, metric state written inside torch.func transforms")
    })
}

pub(super) fn check(root: &Value, cli: &ProvenanceInput, pin_policy: PinPolicy) -> Result<String, String> {
    if pin_policy == PinPolicy::CandidateFormat {
        return Err("the transforms check requires the pinned release wheel and observer".into());
    }
    let obs: Observation = record_from_value(root.clone())
        .map_err(|e| format!("invalid transforms observation: {e}"))?;
    let sha = format!("{:x}", Sha256::digest(recipe()));
    if obs.schema != OBSERVATION || obs.recipe_sha256 != sha {
        return Err(format!("expected {OBSERVATION} and transforms recipe {sha}"));
    }
    if obs.python.is_empty() || obs.torch.is_empty() || obs.torchmetrics.is_empty() {
        return Err("missing runtime metadata".into());
    }
    verify_provenance(&PINS, &obs.torchzimtohrli_version, None, cli, pin_policy)?;
    let result = verdict(&obs.torchzimtohrli_version, &obs.observed)?;
    let (_, wheel) = accepted_release(&obs.torchzimtohrli_version, PINS.version, PINS.wheel);
    Ok(format!(
        "{result}\non wheel {wheel}, observer {}, recipe {sha}, Python {}, torch {}, torchmetrics {}",
        PINS.observer, obs.python, obs.torch, obs.torchmetrics
    ))
}

/// Plant each known wrong result on a later release, and right results on 0.9.5.
/// Require each rejection and return how many we planted.
pub(super) fn controls() -> Result<usize, String> {
    const LATER: &str = "0.9.6";
    if !verdict(LATER, &right())?.starts_with("PASS") {
        return Err("the right results did not pass".into());
    }
    if !verdict(sync_reset::VERSION, &wrong())?.starts_with("KNOWN FAILURE") {
        return Err("the wrong results were not reported as a known failure".into());
    }
    let mut planted = Vec::new();
    for (index, (bad, good)) in wrong().cases.into_iter().zip(right().cases).enumerate() {
        let mut seen = right();
        let reason = format!("{} {}:", good.transform, good.operation);
        if bad != good {
            seen.cases[index] = bad;
        } else if good.operation == "refused_unsync" {
            // A fix that forgets unsync(): the refused call restores wrapped totals.
            seen.cases[index].wrapped = vec!["sum_distance".into(), "total".into()];
        } else {
            continue;
        }
        planted.push((LATER, seen, reason));
    }
    // Stripping the wrappers too early detaches the batch score.
    let mut detached = right();
    detached.forward_gradient.matches_backward = false;
    planted.push((LATER, detached, "forward gradient:".into()));
    let mut short = right();
    short.cases.pop();
    planted.push((LATER, short, "cases:".into()));
    planted.push((sync_reset::VERSION, right(), "grad construct:".into()));
    for (version, seen, reason) in &planted {
        match verdict(version, seen) {
            Ok(message) => return Err(format!("accepted a planted mistake ({reason}): {message}")),
            Err(message) if message.starts_with(reason.as_str()) => {}
            Err(message) => return Err(format!("{reason} failed for another reason: {message}")),
        }
    }
    Ok(planted.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planted_mistakes_are_rejected() {
        assert_eq!(controls().unwrap(), 17);
    }
}
