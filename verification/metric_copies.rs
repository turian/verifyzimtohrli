#![forbid(unsafe_code)]
//! Copies of two unusual `Zimtohrli` subclasses inside `torch.func` transforms. See "A copy of an
//! unusual Zimtohrli subclass inside functionalize holds arbitrary totals" in docs/reference-bugs.md.
//!
//! One subclass returns a pair of dicts as its state, as Python does for a class with
//! `__slots__`. The other replaces the state that `Zimtohrli.__reduce_ex__` returns. PyTorch copies a
//! plain tensor wrongly inside `functionalize`, so the package must copy its totals outside the
//! transform, or refuse. The observer in the torchzimtohrli repository reports each copy with no verdict.
//!
//! The published 0.9.7 wheel may return any totals inside `functionalize`, because arbitrary
//! memory can happen to be right. Any other wheel must return the right totals, free of the
//! transform, everywhere. Only the second subclass may be refused instead, only inside
//! `functionalize`, and only by name. We then plant each mistake and require its rejection.
//!
//! Reference probe: not applicable, because the pinned Google Zimtohrli has no metric state and no transforms.

use serde::{Deserialize, Serialize};
use std::io::{self, Read, Write};
use std::process::ExitCode;
use verifyzimtohrli::claim_provenance::{
    PinPolicy, ProvenanceInput, parse_check_args, resolve_cli_provenance, sha256_hex,
};
use verifyzimtohrli::json::parse_record;

mod copy_verdict;

use copy_verdict::{Copied, recipe, result};

type Result<T> = std::result::Result<T, String>;

const PROGRAM: &str = "metric-copies-claims";
/// The release whose wrong copies we measured. Leave it alone when a pin moves.
const WRONG: (&str, &str) =
    ("0.9.7", "cbe9ffe0d3a02781f2e226022a6a08eaa4aa5f28831eb0162704c963d03f337d");
const OBSERVER: &str = "bcddcca5abe4351c91ff3a9eb5777b02ca5af35fed1071f8093a2ff989f0e8c2";
const HELPER: &str = "0011eb7a0c29f4412854b46dca8251e9a70db4630eb64307c509231c75f521a5";
const MAX_OBSERVATION: u64 = 1 << 20;
const SCHEMA: &str = "metric-copies-observation-v1";

/// How our refusal starts.
const REFUSAL: &str = "RuntimeError: torchzimtohrli cannot copy this metric inside torch.func.functionalize";

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    recipe_sha256: String,
    python: String,
    torch: String,
    torchmetrics: String,
    torchzimtohrli_version: String,
    copies: Vec<Copied>,
}

fn check(buf: &str, files: &ProvenanceInput, candidate: bool) -> Result<String> {
    let obs: Observation =
        parse_record(buf.as_bytes()).map_err(|e| format!("invalid copies observation: {e}"))?;
    if (obs.schema.as_str(), &obs.recipe_sha256) != (SCHEMA, &sha256_hex(&recipe())) {
        return Err(format!("expected {SCHEMA} and recipe {}", sha256_hex(&recipe())));
    }
    if files.observer_sha256.as_deref() != Some(OBSERVER)
        || files.installation_helper_sha256.as_deref() != Some(HELPER)
    {
        return Err(format!("expected observer {OBSERVER} and verify_wheel.py {HELPER}"));
    }
    let Some(wheel) = files.wheel_sha256.as_deref() else {
        return Err("name the installed wheel with --wheel".into());
    };
    let published = (obs.torchzimtohrli_version.as_str(), wheel) == WRONG;
    if candidate == (wheel == WRONG.1) || !(candidate || published) {
        return Err(format!(
            "expected the published torchzimtohrli {} wheel {}, or another wheel with --allow-candidate-pins",
            WRONG.0, WRONG.1
        ));
    }
    Ok(format!(
        "{}\non torchzimtohrli {}, wheel {wheel}, observer {OBSERVER}, Python {}, torch {}, torchmetrics {}",
        result(published, &obs.copies)?, obs.torchzimtohrli_version, obs.python, obs.torch, obs.torchmetrics
    ))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let outcome = match args[..] {
        ["inputs"] => io::stdout().write_all(&recipe()).map_err(|e| e.to_string()),
        ["check", ref rest @ ..] => parse_check_args(PROGRAM, rest).and_then(|opts| {
            let files = resolve_cli_provenance(&opts)?;
            let mut buf = String::new();
            io::stdin()
                .take(MAX_OBSERVATION)
                .read_to_string(&mut buf)
                .map_err(|e| e.to_string())?;
            println!("{}", check(&buf, &files, opts.pin_policy == PinPolicy::CandidateFormat)?);
            Ok(())
        }),
        _ => Err(format!("usage: {PROGRAM} inputs | check --wheel WHEEL --observer OBSERVER [--allow-candidate-pins] < observation")),
    };
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(reason) => {
            eprintln!("FAIL {reason}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::copy_verdict::right;
    use super::*;

    #[test]
    fn provenance_and_record_shape_are_checked() {
        let record = |version: &str, copies| {
            serde_json::to_string(&Observation {
                schema: SCHEMA.into(),
                recipe_sha256: sha256_hex(&recipe()),
                python: "3".into(),
                torch: "2".into(),
                torchmetrics: "1".into(),
                torchzimtohrli_version: version.into(),
                copies,
            })
            .unwrap()
        };
        let files = |wheel: &str| ProvenanceInput {
            wheel_sha256: Some(wheel.into()),
            observer_sha256: Some(OBSERVER.into()),
            installation_helper_sha256: Some(HELPER.into()),
        };
        let mut wrong = right(false);
        wrong[2].state.as_mut().unwrap().total = 0;
        let (old, new) = (record(WRONG.0, wrong.clone()), record("0.9.8", right(true)));
        assert!(check(&old, &files(WRONG.1), false).unwrap().starts_with("KNOWN FAILURE: 1 of 2"));
        assert!(check(&new, &files(HELPER), true).unwrap().starts_with("PASS"));
        // Another wheel cannot use the known failure, and neither wheel can stand in for the other.
        assert!(check(&record("0.9.8", wrong), &files(HELPER), true).unwrap_err().starts_with("slots in"));
        for (text, wheel, candidate) in [(&old, HELPER, false), (&old, WRONG.1, true), (&new, WRONG.1, false)] {
            assert!(check(text, &files(wheel), candidate).unwrap_err().starts_with("expected the published"));
        }
        let other = ProvenanceInput { observer_sha256: Some(HELPER.into()), ..files(HELPER) };
        assert!(check(&new, &other, true).unwrap_err().starts_with("expected observer"));
        let repeated = new.replacen("\"total\":", "\"total\":9,\"total\":", 1);
        assert!(check(&repeated, &files(HELPER), true).unwrap_err().starts_with("invalid"));
    }
}
