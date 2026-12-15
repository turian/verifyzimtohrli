//! Validate both device decisions and keep the exact policies we authenticated.
use crate::{
    holdout::read_pinned,
    odaq::{ScorePolicy, score_policy, validate_manifest},
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{collections::HashSet, path::Path};

pub struct CheckedRegistration {
    pub manifest_sha256: String,
    pub distinct_pcm_references: usize,
    pub distinct_pcm_pairs: usize,
    pub cpu: RegisteredPolicy,
    pub cuda: RegisteredPolicy,
}

pub struct RegisteredPolicy {
    pub sha256: String,
    pub policy: ScorePolicy,
}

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

fn policy(dir: &Path, file: &str, decision: Decision) -> Result<RegisteredPolicy, &'static str> {
    if decision.status != "approved"
        || decision.environment.trim().is_empty()
        || decision.justification.trim().is_empty()
    {
        return Err("missing approved device decision");
    }
    let raw = read_pinned(&dir.join(file), &decision.policy_sha256)
        .map_err(|_| "missing or changed score policy")?;
    Ok(RegisteredPolicy {
        sha256: decision.policy_sha256,
        policy: score_policy(&raw)?,
    })
}

pub fn check(dir: &Path, pin: &str) -> Result<CheckedRegistration, &'static str> {
    let raw = read_pinned(&dir.join("registration.json"), pin)
        .map_err(|_| "missing or changed registration")?;
    let r: Registration = serde_json::from_slice(&raw).map_err(|_| "invalid registration")?;
    let pins = include_bytes!("../adapters/reference/pins.json");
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
    let mut references = HashSet::new();
    let mut pairs = HashSet::new();
    for pair in &manifest.pairs {
        references.insert(&pair.reference_sha256);
        pairs.insert((&pair.reference_sha256, &pair.estimate_sha256));
    }
    if references.len() != 22 {
        return Err("expected 22 distinct ODAQ PCM references");
    }
    if pairs.len() != 194 {
        return Err("expected 194 distinct ordered ODAQ PCM pairs");
    }
    for (name, hash) in [
        ("grants.json", &r.grants_sha256),
        ("variability", &r.variability_sha256),
    ] {
        let bytes = read_pinned(&dir.join(name), hash)
            .map_err(|_| "missing or changed registration input")?;
        if std::str::from_utf8(&bytes).is_ok_and(|text| text.trim().is_empty()) {
            return Err("empty registration input");
        }
    }
    let cpu = policy(dir, "cpu.json", r.cpu_vs_google)?;
    let cuda = policy(dir, "cuda.json", r.cuda_vs_google)?;
    if cpu.policy.id == cuda.policy.id && cpu.sha256 != cuda.sha256 {
        return Err("different policies reuse an ID");
    }
    Ok(CheckedRegistration {
        manifest_sha256: r.manifest_sha256,
        distinct_pcm_references: references.len(),
        distinct_pcm_pairs: pairs.len(),
        cpu,
        cuda,
    })
}
