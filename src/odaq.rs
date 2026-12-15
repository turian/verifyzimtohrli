//! Shared validation for the full ODAQ study before reading any scores.
use crate::compare::Budget;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};

pub const VERSION: &str = "odaq-v1-bsu";
pub const TRIALS: usize = 30;
const PER_TRIAL: usize = 7;

#[derive(Deserialize)]
pub struct Manifest {
    pub version: String,
    pub sample_rate: u32,
    pub pairs: Vec<Pair>,
}

#[derive(Deserialize)]
pub struct Pair {
    pub id: String,
    pub reference_sha256: String,
    pub estimate_sha256: String,
    pub channels: u32,
    pub samples_per_channel: u64,
    pub mos: f64,
    pub ratings: u32,
}

fn digest(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

fn trial_id(id: &str) -> Option<&str> {
    let (trial, file) = id.split_once('/')?;
    let stem = file.strip_suffix(".wav")?;
    let valid = |s: &str| {
        !s.is_empty() && !s.starts_with('.')
            && s.bytes().all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
    };
    (valid(trial) && valid(stem) && !stem.eq_ignore_ascii_case("reference")).then_some(trial)
}

pub fn validate_manifest(manifest: &Manifest) -> Result<(), String> {
    if manifest.version != VERSION || manifest.sample_rate != 48_000 {
        return Err("wrong study or sample rate".into());
    }
    if manifest.pairs.len() != TRIALS * PER_TRIAL {
        return Err("expected 210 manifest pairs".into());
    }
    let mut trials = HashMap::new();
    let mut ids = HashSet::new();
    for pair in &manifest.pairs {
        let id = &pair.id;
        let trial = trial_id(id).ok_or_else(|| format!("invalid trial/file ID {id}"))?;
        if pair.channels != 2 || pair.samples_per_channel == 0 || pair.ratings != 42
            || !(0.0..=100.0).contains(&pair.mos)
            || !digest(&pair.reference_sha256) || !digest(&pair.estimate_sha256)
        {
            return Err(format!("{id}: invalid stereo metadata, digest or ratings"));
        }
        let (count, reference, samples) = trials.entry(trial)
            .or_insert((0usize, &pair.reference_sha256, pair.samples_per_channel));
        if *reference != &pair.reference_sha256 || *samples != pair.samples_per_channel {
            return Err(format!("{id}: inconsistent trial reference or length"));
        }
        *count += 1;
        if !ids.insert(id) {
            return Err(format!("{id}: duplicate pair"));
        }
    }
    if trials.len() != TRIALS || trials.values().any(|(n, _, _)| *n != PER_TRIAL) {
        return Err("expected 30 trials with 7 non-reference files each".into());
    }
    Ok(())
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

pub struct ScorePolicy {
    pub id: String,
    pub channel: Budget,
    pub rms: Option<Budget>,
}

pub fn score_policy(raw: &[u8]) -> Result<ScorePolicy, &'static str> {
    let p: Policy = serde_json::from_slice(raw).map_err(|_| "invalid score policy")?;
    if p.version != 1 || p.id.trim().is_empty() {
        return Err("invalid score policy version or ID");
    }
    let mut channel = None;
    let mut reduced = None;
    for b in p.budgets {
        if b.units != "dimensionless"
            || !b.absolute.is_finite()
            || !b.relative.is_finite()
            || b.absolute < 0.0
            || b.relative < 0.0
        {
            return Err("invalid score units or allowance");
        }
        match b.field.as_str() {
            "channel_distance" if channel.is_none() => channel = Some(b),
            "distance" if reduced.is_none() => reduced = Some(b),
            _ => return Err("unexpected or duplicate score rule"),
        }
    }
    Ok(ScorePolicy {
        id: p.id,
        channel: channel.ok_or("missing channel_distance rule")?,
        rms: reduced,
    })
}
