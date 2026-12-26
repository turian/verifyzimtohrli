#![forbid(unsafe_code)]
//! A `Zimtohrli` subclass with its own state can merge another instance, and the
//! package's own states stay type-checked while it does.
//!
//! Reference probe: not applicable, because the pinned Google Zimtohrli scores one
//! pair per call and has no metric state to merge.

use serde::{Deserialize, Serialize};
use serde_json::json;
use std::io::{self, Read};
use std::process::ExitCode;
use verifyzimtohrli::claim_provenance::{
    FIXED_VERSION, FIXED_WHEEL, PinPolicy, ProvenanceInput, accepted_release, named_recipe,
    parse_check_args, resolve_cli_provenance, sha256_hex,
};
use verifyzimtohrli::json::parse_record;

const PROGRAM: &str = "metric-subclass-claims";
const RECIPE: &str = "metric-subclass-recipe-v1";
const OBSERVATION: &str = "metric-subclass-observation-v1";
const VERSION: &str = "0.9.5";
const WHEEL: &str = "1b4cc61865e5de65ea94fbb9e30bcd59b490b74d6fca450879c63e992a492645";
const OBSERVER: &str = "847f9b93d4e2952bb026f88d6f875584a180556544ad9b779f8bafeb5135c091";
const HELPER: &str = "171b29634c3c18ff128652cb959dbd2f632f5c622e054040701f0859f8940d9e";
const MAX_OBSERVATION: u64 = 1 << 20;

/// The releases whose refusal we measured.
/// Leave this list alone when the pin moves: every later release must be right.
const PUBLISHED: [&str; 2] = ["0.9.4", "0.9.5"];

/// The receiver and the source of one merge: sum, total and `worst`, the subclass's own
/// `float32` state, reduced by its maximum. All values are exact in binary.
#[derive(Clone, Copy)]
struct States {
    receiver: (f64, i64, f64),
    source: (f64, i64, f64),
}
const POSSIBLE: States = States { receiver: (0.25, 2, 0.0), source: (0.875, 1, 12.5) };
/// Our first states, which archived observations name. No distance exceeds 1, so these
/// sums are impossible.
const ARCHIVED: States = States { receiver: (20.0, 2, 0.0), source: (70.0, 1, 12.5) };

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Merge {
    error: Option<String>,
    sum: f64,
    total: i64,
    worst: f64,
    worst_dtype: String,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observed {
    subclass_merge: Merge,
    subclass_merge_float_total: Merge,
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

fn recipe(states: &States) -> Vec<u8> {
    let state = |(sum, total, worst): (f64, i64, f64)| json!({"sum": sum, "total": total, "worst": worst});
    let recipe = json!({"schema": RECIPE, "receiver": state(states.receiver), "source": state(states.source)});
    let mut bytes = serde_json::to_vec(&recipe).unwrap();
    bytes.push(b'\n');
    bytes
}

fn merged(error: Option<&str>, sum: f64, total: i64, worst: f64) -> Merge {
    Merge {
        error: error.map(str::to_owned),
        sum,
        total,
        worst,
        worst_dtype: "torch.float32".into(),
    }
}

/// The merge refused, with the receiver untouched.
fn refused(states: States) -> Merge {
    let (sum, total, worst) = states.receiver;
    merged(Some("TypeError"), sum, total, worst)
}

fn right(states: States) -> Observed {
    let States { receiver, source } = states;
    Observed {
        subclass_merge: merged(
            None,
            receiver.0 + source.0,
            receiver.1 + source.1,
            receiver.2.max(source.2),
        ),
        subclass_merge_float_total: refused(states),
    }
}

fn wrong(states: States) -> Observed {
    Observed {
        subclass_merge: refused(states),
        ..right(states)
    }
}

fn same(label: &str, seen: &Merge, want: &Merge) -> Result<(), String> {
    if seen == want {
        return Ok(());
    }
    Err(format!("{label}: expected {want:?}, observed {seen:?}"))
}

/// `candidate` marks a wheel that is not a published release: it must be right.
fn verdict(
    version: &str,
    candidate: bool,
    states: States,
    seen: &Observed,
) -> Result<String, String> {
    let known = !candidate && PUBLISHED.contains(&version);
    let want = if known { wrong(states) } else { right(states) };
    same("subclass merge", &seen.subclass_merge, &want.subclass_merge)?;
    same(
        "subclass merge of a float total",
        &seen.subclass_merge_float_total,
        &want.subclass_merge_float_total,
    )?;
    let who = if candidate { "candidate" } else { "torchzimtohrli" };
    Ok(if known {
        format!("KNOWN FAILURE in torchzimtohrli {version}: a subclass with its own state cannot merge")
    } else {
        format!("PASS {who} {version}, subclass merge")
    })
}

fn check(buf: &str, files: &ProvenanceInput, candidate: bool) -> Result<String, String> {
    let obs: Observation = parse_record(buf.as_bytes())
        .map_err(|e| format!("invalid subclass observation: {e}"))?;
    let sha = &obs.recipe_sha256;
    let states = named_recipe(sha, &obs.torchzimtohrli_version, recipe, POSSIBLE, ARCHIVED);
    let (OBSERVATION, Some(states)) = (obs.schema.as_str(), states) else {
        let current = sha256_hex(&recipe(&POSSIBLE));
        return Err(format!("expected {OBSERVATION} and recipe {current}"));
    };
    if obs.python.is_empty() || obs.torch.is_empty() || obs.torchmetrics.is_empty() {
        return Err("missing runtime metadata".into());
    }
    if files.observer_sha256.as_deref() != Some(OBSERVER)
        || files.installation_helper_sha256.as_deref() != Some(HELPER)
    {
        return Err(format!("expected observer {OBSERVER} and verify_wheel.py {HELPER}"));
    }
    let Some(wheel) = files.wheel_sha256.as_deref() else {
        return Err("name the installed wheel with --wheel".into());
    };
    let seen = obs.torchzimtohrli_version.as_str();
    if !candidate && (seen, wheel) != accepted_release(seen, VERSION, WHEEL) {
        return Err(format!(
            "expected the published torchzimtohrli {VERSION} wheel {WHEEL} or {FIXED_VERSION} wheel {FIXED_WHEEL}; use --allow-candidate-pins for another"
        ));
    }
    if candidate && [WHEEL, FIXED_WHEEL].contains(&wheel) {
        return Err("the published wheel is not a candidate".into());
    }
    let result = verdict(&obs.torchzimtohrli_version, candidate, states, &obs.observed)?;
    Ok(format!(
        "{result}\non wheel {wheel}, observer {OBSERVER}, recipe {sha}, Python {}, torch {}, torchmetrics {}",
        obs.python, obs.torch, obs.torchmetrics
    ))
}

/// Plant each mistake on a later release and require the matching rejection.
/// Return how many we planted.
fn controls() -> Result<usize, String> {
    Ok(controls_of(POSSIBLE)? + controls_of(ARCHIVED)?)
}

fn controls_of(states: States) -> Result<usize, String> {
    let (right, wrong) = (|| right(states), || wrong(states));
    let verdict =
        |version: &str, candidate: bool, seen: &Observed| verdict(version, candidate, states, seen);
    const LATER: &str = "0.9.6";
    if !verdict(LATER, false, &right())?.starts_with("PASS")
        || !verdict(VERSION, true, &right())?.starts_with("PASS")
    {
        return Err("the right results did not pass".into());
    }
    if !verdict(VERSION, false, &wrong())?.starts_with("KNOWN FAILURE") {
        return Err("the published results were not reported as a known failure".into());
    }
    let change = |edit: &dyn Fn(&mut Observed)| {
        let mut seen = right();
        edit(&mut seen);
        seen
    };
    let planted = [
        (
            "a refused subclass merge",
            LATER,
            false,
            wrong(),
            "subclass merge:",
        ),
        (
            "a merge that drops the subclass state",
            LATER,
            false,
            change(&|s| s.subclass_merge.worst = states.receiver.2),
            "subclass merge:",
        ),
        (
            "a subclass state cast to float64",
            LATER,
            false,
            change(&|s| s.subclass_merge.worst_dtype = "torch.float64".into()),
            "subclass merge:",
        ),
        (
            "an unchecked float total",
            LATER,
            false,
            change(&|s| s.subclass_merge_float_total = right().subclass_merge),
            "subclass merge of a float total:",
        ),
        (
            "right results from the published release",
            VERSION,
            false,
            right(),
            "subclass merge:",
        ),
        (
            "published results from a candidate",
            VERSION,
            true,
            wrong(),
            "subclass merge:",
        ),
    ];
    for (name, version, candidate, seen, reason) in &planted {
        match verdict(version, *candidate, seen) {
            Ok(message) => return Err(format!("accepted {name}: {message}")),
            Err(message) if message.starts_with(*reason) => {}
            Err(message) => return Err(format!("{name} failed for another reason: {message}")),
        }
    }
    Ok(planted.len())
}

fn run(args: &[&str]) -> Result<String, String> {
    match args {
        ["inputs"] => String::from_utf8(recipe(&POSSIBLE)).map_err(|e| e.to_string()),
        ["--controls"] => controls()
            .map(|count| format!("PASS {PROGRAM}, {count} planted mistakes rejected\n")),
        ["check", rest @ ..] => {
            let opts = parse_check_args(PROGRAM, rest)?;
            let files = resolve_cli_provenance(&opts)?;
            let mut buf = String::new();
            io::stdin()
                .take(MAX_OBSERVATION)
                .read_to_string(&mut buf)
                .map_err(|e| e.to_string())?;
            check(&buf, &files, opts.pin_policy == PinPolicy::CandidateFormat)
                .map(|message| message + "\n")
        }
        _ => Err(format!("Usage: {PROGRAM} <inputs|check|--controls>")),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match run(&args) {
        Ok(output) => {
            print!("{output}");
            ExitCode::SUCCESS
        }
        Err(message) => {
            eprintln!("FAIL {message}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planted_mistakes_are_rejected() {
        assert_eq!(controls().unwrap(), 12);
    }

    fn pinned() -> ProvenanceInput {
        ProvenanceInput {
            wheel_sha256: Some(WHEEL.into()),
            observer_sha256: Some(OBSERVER.into()),
            installation_helper_sha256: Some(HELPER.into()),
        }
    }

    #[test]
    fn provenance_and_record_shape_are_checked() {
        let (right, wrong) = (|| right(POSSIBLE), || wrong(POSSIBLE));
        let record_of = |states: States, version: &str, observed: Observed| {
            serde_json::to_string(&Observation {
                schema: OBSERVATION.into(),
                recipe_sha256: sha256_hex(&recipe(&states)),
                python: "3".into(),
                torch: "2".into(),
                torchmetrics: "1".into(),
                torchzimtohrli_version: version.into(),
                observed,
            })
            .unwrap()
        };
        let record = |version: &str, observed| record_of(POSSIBLE, version, observed);
        // Archived observations stay readable, but not from a release that bounds the sum.
        let old = record_of(ARCHIVED, VERSION, super::wrong(ARCHIVED));
        assert!(check(&old, &pinned(), false).unwrap().starts_with("KNOWN FAILURE"));
        let mixed = record_of(ARCHIVED, VERSION, wrong());
        assert!(check(&mixed, &pinned(), false).unwrap_err().starts_with("subclass merge:"));
        let candidate = ProvenanceInput { wheel_sha256: Some("0".repeat(64)), ..pinned() };
        for (states, version, accepted) in
            [(ARCHIVED, "0.9.7", true), (ARCHIVED, "0.9.8", false), (POSSIBLE, "0.9.8", true)]
        {
            let text = record_of(states, version, super::right(states));
            assert_eq!(check(&text, &candidate, true).is_ok(), accepted, "{version}");
        }
        assert_eq!(sha256_hex(&recipe(&ARCHIVED)), "9bf74158db0ddd027fc53e5cf42742dd7606980b1e32cc749d2dd9c2654a8ee3");
        for (sum, total, _) in [POSSIBLE.receiver, POSSIBLE.source] {
            assert!(sum <= total as f64);
        }
        let text = record(VERSION, wrong());
        assert!(check(&text, &pinned(), false).unwrap().starts_with("KNOWN FAILURE"));
        for files in [
            ProvenanceInput { wheel_sha256: Some(HELPER.into()), ..pinned() },
            ProvenanceInput { wheel_sha256: None, ..pinned() },
            ProvenanceInput { observer_sha256: Some(HELPER.into()), ..pinned() },
            ProvenanceInput { installation_helper_sha256: None, ..pinned() },
        ] {
            assert!(check(&text, &files, false).is_err());
        }
        assert!(check(&text, &pinned(), true).unwrap_err().contains("not a candidate"));
        // The published fix must be right, and neither release may stand in for the other.
        let published = ProvenanceInput { wheel_sha256: Some(FIXED_WHEEL.into()), ..pinned() };
        let fixed = record(FIXED_VERSION, right());
        assert!(check(&fixed, &published, false).unwrap().starts_with("PASS torchzimtohrli"));
        let still_wrong = record(FIXED_VERSION, wrong());
        assert!(check(&still_wrong, &published, false).unwrap_err().starts_with("subclass merge:"));
        for (text, files) in [(&fixed, pinned()), (&text, published)] {
            assert!(check(text, &files, false).unwrap_err().starts_with("expected the published"));
        }
        let repeated = text.replacen("\"total\":", "\"total\":9,\"total\":", 1);
        assert!(check(&repeated, &pinned(), false).unwrap_err().starts_with("invalid"));
    }
}
