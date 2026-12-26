#![forbid(unsafe_code)]
//! Does a `torch.jit.trace` program of torchzimtohrli still refuse invalid audio?
//! See "torch.jit.trace drops torchzimtohrli's input checks" in docs/reference-bugs.md.
//!
//! `inputs` prints the recipe, `check` judges the observer's JSON on stdin and
//! `--controls` plants mistakes and requires each rejection.
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::process::ExitCode;
use verifyzimtohrli::claim_provenance::{
    PinPolicy, ProvenanceInput, accepted_release, parse_check_args, resolve_cli_provenance, sha256_hex,
};
use verifyzimtohrli::json::{parse_unique_str, record_from_value};

const VERSION: &str = "0.9.5";
const WHEEL: &str = "1b4cc61865e5de65ea94fbb9e30bcd59b490b74d6fca450879c63e992a492645";
const OBSERVER: &str = "89e15ccfda29a619dd2ca9b3a9e2b337031aa3a5ffa6614a085a89e866754632";
const HELPER: &str = "171b29634c3c18ff128652cb959dbd2f632f5c622e054040701f0859f8940d9e";
/// The releases whose traced programs score invalid audio.
/// Leave this list alone when the pin moves: every later release must refuse.
const PUBLISHED: [&str; 6] = ["0.9.0", "0.9.1", "0.9.2", "0.9.3", "0.9.4", "0.9.5"];
const OBSERVATION: &str = "jit-trace-observation-v1";
/// The estimate is the reversed reference ramp, then one bad sample or a gain of 20.
const RECIPE: &str = concat!(
    r#"{"schema":"jit-trace-recipe-v1","samples":600,"low":-0.25,"high":0.75,"#,
    r#""entry_points":["zimtohrli","zimtohrli_details"],"cases":["#,
    r#"{"id":"nan","index":3,"word":"7fc00000"},{"id":"inf","index":3,"word":"7f800000"},"#,
    r#"{"id":"out_of_range","gain":20.0}]}"#,
    "\n"
);
const ENTRY_POINTS: [&str; 2] = ["zimtohrli", "zimtohrli_details"];
const INVALID: [&str; 3] = ["nan", "inf", "out_of_range"];

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Outcome {
    error: Option<String>,
    kind: Option<String>,
    value: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct TraceError {
    #[serde(rename = "type")]
    kind: String,
    message: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    eager: BTreeMap<String, Outcome>,
    trace_error: Option<TraceError>,
    traced: Option<BTreeMap<String, Outcome>>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    recipe_sha256: String,
    python: String,
    torch: String,
    torchzimtohrli_version: String,
    observed: BTreeMap<String, Entry>,
}

fn require(ok: bool, what: impl FnOnce() -> String) -> Result<(), String> {
    if ok { Ok(()) } else { Err(what()) }
}

/// A distance of two valid signals: one minus a similarity.
fn is_score(seen: &Outcome) -> bool {
    seen.error.is_none()
        && seen.kind.as_deref() == Some("finite")
        && seen.value.is_some_and(|v| (0.0..=1.0).contains(&v))
}

fn case<'a>(outcomes: &'a BTreeMap<String, Outcome>, id: &str) -> Result<&'a Outcome, String> {
    outcomes.get(id).ok_or_else(|| format!("missing case {id}"))
}

/// Without eager refusals, a silent traced score would prove nothing about tracing.
fn check_eager(name: &str, eager: &BTreeMap<String, Outcome>) -> Result<(), String> {
    require(eager.len() == INVALID.len() + 1, || {
        format!("{name} eager: wrong case count")
    })?;
    let valid = case(eager, "valid")?;
    require(is_score(valid), || {
        format!("{name} eager: no score for valid audio: {valid:?}")
    })?;
    for id in INVALID {
        let seen = case(eager, id)?;
        require(seen.error.as_deref() == Some("ValueError"), || {
            format!("{name} eager: {id} was not refused: {seen:?}")
        })?;
    }
    Ok(())
}

/// The published behavior: the trace succeeds and never checks its input again.
fn check_silent(name: &str, entry: &Entry) -> Result<(), String> {
    require(entry.trace_error.is_none(), || {
        format!("{name}: tracing raised")
    })?;
    let traced = entry
        .traced
        .as_ref()
        .ok_or_else(|| format!("{name}: no traced program"))?;
    require(traced.len() == INVALID.len() + 1, || {
        format!("{name} traced: wrong case count")
    })?;
    require(
        case(traced, "valid")? == case(&entry.eager, "valid")?,
        || format!("{name} traced: valid audio differs from eager"),
    )?;
    for id in ["nan", "inf"] {
        let seen = case(traced, id)?;
        require(
            seen.error.is_none() && seen.kind.as_deref() == Some("nan"),
            || format!("{name} traced: {id} did not return nan: {seen:?}"),
        )?;
    }
    let seen = case(traced, "out_of_range")?;
    require(is_score(seen), || {
        format!("{name} traced: no score out of range: {seen:?}")
    })
}

fn check_refused(name: &str, entry: &Entry) -> Result<(), String> {
    require(entry.traced.is_none(), || {
        format!("{name}: torch.jit.trace returned a program")
    })?;
    // Another RuntimeError, such as an unsupported operation, is not the refusal.
    let refused = entry.trace_error.as_ref().is_some_and(|e| {
        e.kind == "RuntimeError" && e.message.contains("torch.jit.trace is not supported")
    });
    require(refused, || {
        format!("{name}: expected the refusal, saw {:?}", entry.trace_error)
    })
}

/// `published` selects the known failure. A candidate wheel must always refuse.
fn verdict(published: bool, observed: &BTreeMap<String, Entry>) -> Result<(), String> {
    require(observed.len() == ENTRY_POINTS.len(), || {
        "wrong entry point count".into()
    })?;
    for name in ENTRY_POINTS {
        let entry = observed
            .get(name)
            .ok_or_else(|| format!("missing entry point {name}"))?;
        check_eager(name, &entry.eager)?;
        if published {
            check_silent(name, entry)?;
        } else {
            check_refused(name, entry)?;
        }
    }
    Ok(())
}

fn check_pins(version: &str, cli: &ProvenanceInput) -> Result<(), String> {
    let (expected, wheel) = accepted_release(version, VERSION, WHEEL);
    require(version == expected, || {
        format!("expected version {expected}, observed {version}")
    })?;
    for (label, seen, pin) in [
        ("wheel_sha256", &cli.wheel_sha256, wheel),
        ("observer_sha256", &cli.observer_sha256, OBSERVER),
        (
            "installation helper sha256",
            &cli.installation_helper_sha256,
            HELPER,
        ),
    ] {
        require(seen.as_deref() == Some(pin), || {
            format!("{label} mismatch: expected {pin}, observed {seen:?}")
        })?;
    }
    Ok(())
}

fn check(text: &str, cli: &ProvenanceInput, policy: PinPolicy) -> Result<String, String> {
    let root: Value = parse_unique_str(text).map_err(|e| format!("invalid JSON: {e}"))?;
    let obs: Observation =
        record_from_value(root).map_err(|e| format!("invalid observation: {e}"))?;
    let sha = sha256_hex(RECIPE.as_bytes());
    require(
        obs.schema == OBSERVATION && obs.recipe_sha256 == sha,
        || format!("expected {OBSERVATION} and recipe {sha}"),
    )?;
    require(!obs.python.is_empty() && !obs.torch.is_empty(), || {
        "missing runtime".into()
    })?;
    let version = &obs.torchzimtohrli_version;
    let published = match policy {
        PinPolicy::PinnedRelease => {
            check_pins(version, cli)?;
            PUBLISHED.contains(&version.as_str())
        }
        PinPolicy::CandidateFormat => false,
    };
    verdict(published, &obs.observed)?;
    let result = if published {
        format!("KNOWN FAILURE in torchzimtohrli {version}: a traced program scores invalid audio")
    } else {
        format!("PASS torchzimtohrli {version}: torch.jit.trace is refused")
    };
    Ok(format!(
        "{result}\nrecipe {sha}, Python {}, torch {}",
        obs.python, obs.torch
    ))
}

fn outcome(error: Option<&str>, kind: Option<&str>, value: Option<f64>) -> Outcome {
    Outcome {
        error: error.map(Into::into),
        kind: kind.map(Into::into),
        value,
    }
}

fn model(silent: bool) -> BTreeMap<String, Entry> {
    let score = outcome(None, Some("finite"), Some(0.25));
    let refused = outcome(Some("ValueError"), None, None);
    let mut eager: BTreeMap<String, Outcome> = INVALID
        .iter()
        .map(|id| ((*id).into(), refused.clone()))
        .collect();
    eager.insert("valid".into(), score.clone());
    let nan = outcome(None, Some("nan"), None);
    let traced = BTreeMap::from([
        ("valid".into(), score.clone()),
        ("nan".into(), nan.clone()),
        ("inf".into(), nan),
        ("out_of_range".into(), score),
    ]);
    let entry = Entry {
        eager,
        trace_error: (!silent).then(|| TraceError {
            kind: "RuntimeError".into(),
            message: "torch.jit.trace is not supported because".into(),
        }),
        traced: silent.then_some(traced),
    };
    ENTRY_POINTS
        .iter()
        .map(|name| ((*name).into(), entry.clone()))
        .collect()
}

/// Require each planted mistake to be rejected for its own reason.
fn controls() -> Result<usize, String> {
    verdict(false, &model(false))?;
    verdict(true, &model(true))?;
    let second = |silent: bool, change: fn(&mut Entry)| {
        let mut seen = model(silent);
        change(seen.get_mut("zimtohrli_details").unwrap());
        seen
    };
    let planted = [
        (
            "a later release that records a silent program",
            false,
            model(true),
            "returned a program",
        ),
        (
            "a published release reported as refusing",
            true,
            model(false),
            "tracing raised",
        ),
        (
            "an unrelated trace failure",
            false,
            second(false, |e| {
                e.trace_error.as_mut().unwrap().message = "unsupported".into()
            }),
            "expected the refusal",
        ),
        (
            "an eager scorer that accepts out-of-range audio",
            false,
            second(false, |e| {
                let score = e.eager["valid"].clone();
                e.eager.insert("out_of_range".into(), score);
            }),
            "out_of_range was not refused",
        ),
        (
            "a traced score for valid audio that differs",
            true,
            second(true, |e| {
                e.traced.as_mut().unwrap().get_mut("valid").unwrap().value = Some(0.5);
            }),
            "differs from eager",
        ),
        (
            "a traced program that refuses NaN",
            true,
            second(true, |e| {
                let refused = e.eager["nan"].clone();
                e.traced.as_mut().unwrap().insert("nan".into(), refused);
            }),
            "did not return nan",
        ),
    ];
    for (name, published, seen, reason) in &planted {
        match verdict(*published, seen) {
            Ok(()) => return Err(format!("accepted {name}")),
            Err(message) if message.contains(reason) => {}
            Err(message) => return Err(format!("{name} failed for another reason: {message}")),
        }
    }
    Ok(planted.len())
}

fn run(args: &[&str]) -> Result<String, String> {
    match args {
        ["inputs"] => {
            std::io::stdout()
                .write_all(RECIPE.as_bytes())
                .map_err(|e| e.to_string())?;
            Ok(String::new())
        }
        ["--controls"] => Ok(format!("{} planted mistakes rejected\n", controls()?)),
        ["check", rest @ ..] => {
            let opts = parse_check_args("jit-trace-claims", rest)?;
            let cli = resolve_cli_provenance(&opts)?;
            let mut text = String::new();
            std::io::stdin()
                .take(1 << 20)
                .read_to_string(&mut text)
                .map_err(|e| e.to_string())?;
            Ok(check(&text, &cli, opts.pin_policy)? + "\n")
        }
        _ => Err("usage: jit-trace-claims inputs|check [options]|--controls".into()),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match run(&args) {
        Ok(out) => {
            print!("{out}");
            ExitCode::SUCCESS
        }
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use verifyzimtohrli::claim_provenance::{FIXED_VERSION, FIXED_WHEEL};

    /// Observations recorded on CPU with torch 2.14.1 from the published 0.9.5 wheel
    /// and from the source that refuses tracing.
    const RELEASE: &str = include_str!("jit-trace-0.9.5.json");
    const FIXED: &str = include_str!("jit-trace-refused.json");

    fn pins() -> ProvenanceInput {
        ProvenanceInput {
            wheel_sha256: Some(WHEEL.into()),
            observer_sha256: Some(OBSERVER.into()),
            installation_helper_sha256: Some(HELPER.into()),
        }
    }

    #[test]
    fn planted_mistakes_are_rejected() {
        assert_eq!(controls().unwrap(), 6);
    }

    #[test]
    fn recorded_observations_get_their_verdicts() {
        let none = ProvenanceInput::default();
        let release = check(RELEASE, &pins(), PinPolicy::PinnedRelease).unwrap();
        assert!(release.starts_with("KNOWN FAILURE"), "{release}");
        let fixed = check(FIXED, &none, PinPolicy::CandidateFormat).unwrap();
        assert!(fixed.starts_with("PASS"), "{fixed}");
        let silent = check(RELEASE, &none, PinPolicy::CandidateFormat).unwrap_err();
        assert!(silent.contains("returned a program"), "{silent}");
        let unpinned = check(RELEASE, &none, PinPolicy::PinnedRelease).unwrap_err();
        assert!(unpinned.starts_with("wheel_sha256 mismatch"), "{unpinned}");
        // The published fix must refuse, and neither release may stand in for the other.
        let published = ProvenanceInput { wheel_sha256: Some(FIXED_WHEEL.into()), ..pins() };
        let rename = |text: &str| {
            let mut obs: Value = serde_json::from_str(text).unwrap();
            obs["torchzimtohrli_version"] = FIXED_VERSION.into();
            obs.to_string()
        };
        let judge = |text: &str, cli: &ProvenanceInput| check(text, cli, PinPolicy::PinnedRelease);
        assert!(judge(&rename(FIXED), &published).unwrap().starts_with("PASS"));
        assert!(judge(&rename(RELEASE), &published).unwrap_err().contains("returned a program"));
        for (text, cli) in [(rename(FIXED), &pins()), (RELEASE.into(), &published)] {
            assert!(judge(&text, cli).unwrap_err().starts_with("wheel_sha256 mismatch"));
        }
    }
}
