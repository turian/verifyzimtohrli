//! Authenticate a preregistration without opening any candidate observations.
#![forbid(unsafe_code)]

use serde_json::{Value, json};
use std::{env, path::Path, process::ExitCode};
use verifyzimtohrli::budgets;

fn check(dir: &Path, pin: &str) -> Result<Value, &'static str> {
    let r = budgets::check(dir, pin)?;
    Ok(json!({
        "registration": "MATCH", "qualification": "UNMEASURED", "registration_sha256": pin,
        "manifest_sha256": r.manifest_sha256,
        "distinct_pcm_references": r.distinct_pcm_references,
        "distinct_pcm_pairs": r.distinct_pcm_pairs,
        "cpu_policy_sha256": r.cpu.sha256,
        "cuda_policy_sha256": r.cuda.sha256,
    }))
}

fn main() -> ExitCode {
    let args: Vec<_> = env::args().skip(1).collect();
    let result = match args.as_slice() {
        [dir, pin] => check(Path::new(dir), pin),
        _ => Err("usage: budgets DIR REGISTRATION_SHA256"),
    };
    match result {
        Ok(report) => {
            println!("{report}");
            ExitCode::SUCCESS
        }
        Err(detail) => {
            println!("{}", json!({
                "registration": "BLOCKED", "qualification": "UNMEASURED", "detail": detail,
            }));
            ExitCode::from(2)
        }
    }
}
