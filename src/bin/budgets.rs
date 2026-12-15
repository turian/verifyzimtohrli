//! Authenticate a preregistration without opening any candidate observations.
#![forbid(unsafe_code)]

use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{env, path::Path, process::ExitCode};
use verifyzimtohrli::{compare::Budget, holdout::read_pinned, odaq::validate_manifest};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Registration {
    schema: String,
    profile: String,
    pins_sha256: String,
    manifest_sha256: String,
    grants_sha256: String,
    variability_sha256: String,
    cpu_vs_google: Decision,
    cuda_vs_google: Decision,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Decision {
    status: String,
    environment: String,
    justification: String,
    policy_sha256: String,
}

// The v1 comparison envelope. Here we can check the score rules before
// independently measured reference operands exist.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Policy {
    version: u32,
    id: String,
    budgets: Vec<Budget>,
}

fn policy(dir: &Path, file: &str, decision: &Decision) -> Result<String, &'static str> {
    if decision.status != "approved"
        || decision.environment.trim().is_empty()
        || decision.justification.trim().is_empty()
    {
        return Err("missing approved device decision");
    }
    let raw = read_pinned(&dir.join(file), &decision.policy_sha256)
        .map_err(|_| "missing or changed score policy")?;
    let p: Policy = serde_json::from_slice(&raw).map_err(|_| "invalid score policy")?;
    if p.version != 1 || p.id.trim().is_empty() {
        return Err("invalid score policy version or ID");
    }
    let mut channel = false;
    let mut reduced = false;
    for b in p.budgets {
        match b.field.as_str() {
            "channel_distance" if !channel => channel = true,
            "distance" if !reduced => reduced = true,
            _ => return Err("unexpected or duplicate score rule"),
        }
        if b.units != "dimensionless"
            || !b.absolute.is_finite()
            || !b.relative.is_finite()
            || b.absolute < 0.0
            || b.relative < 0.0
        {
            return Err("invalid score units or allowance");
        }
    }
    if !channel {
        return Err("missing channel_distance rule");
    }
    Ok(p.id)
}

fn check(dir: &Path, pin: &str) -> Result<Value, &'static str> {
    let raw = read_pinned(&dir.join("registration.json"), pin)
        .map_err(|_| "missing or changed registration")?;
    let r: Registration = serde_json::from_slice(&raw).map_err(|_| "invalid registration")?;
    let pins = include_bytes!("../../adapters/reference/pins.json");
    if r.schema != "forward-budgets-v1"
        || r.profile != "google_latest"
        || r.pins_sha256 != format!("{:x}", Sha256::digest(pins))
    {
        return Err("wrong schema, Google profile or reference build");
    }
    let bytes = read_pinned(&dir.join("manifest.json"), &r.manifest_sha256)
        .map_err(|_| "missing or changed ODAQ manifest")?;
    let manifest = serde_json::from_slice(&bytes).map_err(|_| "invalid ODAQ manifest")?;
    validate_manifest(&manifest).map_err(|_| "invalid ODAQ manifest")?;
    for (name, hash) in [
        ("grants.json", &r.grants_sha256),
        ("variability", &r.variability_sha256),
    ] {
        let bytes = read_pinned(&dir.join(name), hash)
            .map_err(|_| "missing or changed registration input")?;
        if bytes.iter().all(u8::is_ascii_whitespace) {
            return Err("empty registration input");
        }
    }
    let cpu = policy(dir, "cpu.json", &r.cpu_vs_google)?;
    let cuda = policy(dir, "cuda.json", &r.cuda_vs_google)?;
    if cpu == cuda && r.cpu_vs_google.policy_sha256 != r.cuda_vs_google.policy_sha256 {
        return Err("different policies reuse an ID");
    }
    Ok(json!({
        "registration": "MATCH", "qualification": "UNMEASURED", "registration_sha256": pin,
        "manifest_sha256": r.manifest_sha256,
        "cpu_policy_sha256": r.cpu_vs_google.policy_sha256,
        "cuda_policy_sha256": r.cuda_vs_google.policy_sha256,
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
