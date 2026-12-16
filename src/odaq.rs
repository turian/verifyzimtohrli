//! Shared validation for the full ODAQ study and raw channel distances.
use crate::compare::Budget;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};

pub const VERSION: &str = "odaq-v1-bsu";
pub const TRIALS: usize = 30;
const PER_TRIAL: usize = 7;
const GOOGLE_SCALE: f64 = (1 << 24) as f64;

/// Both profiles promise binary32. Google returns 1 - s for clamped binary32
/// similarity s. For s >= 1/2, s is a multiple of 2^-24 and subtraction is
/// exact (Sterbenz). Otherwise rounding to nearest puts the result in
/// [1/2, 1], where consecutive binary32 values are spaced 2^-24 apart.
pub fn valid_distance(d: f64, google: bool) -> bool {
    (0.0..=1.0).contains(&d)
        && f64::from(d as f32) == d
        && (!google || (d * GOOGLE_SCALE).fract() == 0.0)
}

/// Exact stereo RMS order and ties for channels validated with `google = true`.
/// With q = 2^24 d, RMS² = (q₀² + q₁²) / 2^49. The numerator is at most
/// 2^49, so binary64 squares, sum and halving are exact. Distinct squared
/// RMS values differ by at least 2^-49. Dividing by the sum of the roots
/// (at most 2) leaves a gap of at least 2^-50, wider than a binary64
/// rounding interval on [0, 1]. Thus rounding the roots preserves order.
/// Returns `None` if either channel lies outside the Google distance domain.
pub fn checked_google_rank_key(channels: [f64; 2]) -> Option<u64> {
    if !channels.iter().all(|&d| valid_distance(d, true)) {
        return None;
    }
    let [l, r] = channels.map(|d| (d * GOOGLE_SCALE) as u64);
    Some(l * l + r * r)
}

/// Panicking wrapper around [`checked_google_rank_key`] for already-validated
/// Google channel distances.
pub fn google_rank_key(channels: [f64; 2]) -> u64 {
    checked_google_rank_key(channels).expect("valid Google channel distances")
}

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

#[cfg(test)]
mod tests {
    use super::{checked_google_rank_key, google_rank_key, valid_distance};

    #[test]
    fn raw_distance_domains() {
        let step = 2.0_f64.powi(-24);
        for google in [false, true] {
            for d in [0.0, step, 0.25, 1.0 - step, 1.0] {
                assert!(valid_distance(d, google), "{d}");
            }
            for d in [
                -0.25,
                f64::from(1.0_f32.next_up()),
                0.5_f64.next_up(),
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
            ] {
                assert!(!valid_distance(d, google), "{d}");
            }
            assert_eq!(valid_distance(step / 2.0, google), !google);
        }
    }

    #[test]
    fn binary32_rms_merges_distinct_google_keys() {
        let a = [1.0, 0.0];
        let b = [1.0, 2.0_f64.powi(-24)];
        let rms = |[l, r]: [f64; 2]| ((l * l + r * r) / 2.0).sqrt();
        let rms32 = |[l, r]: [f32; 2]| ((l * l + r * r) / 2.0).sqrt();
        assert!(rms(a) < rms(b));
        assert_eq!(rms(a) as f32, rms(b) as f32);
        assert_eq!(rms32(a.map(|d| d as f32)), rms32(b.map(|d| d as f32)));
        assert_eq!(google_rank_key(a), 1 << 48);
        assert_eq!(google_rank_key(b), (1 << 48) + 1);
        assert_eq!(google_rank_key(b), google_rank_key([b[1], b[0]]));
        assert_eq!(google_rank_key([1.0; 2]), 1 << 49);
    }

    #[test]
    fn checked_google_rank_key_rejects_invalid_and_overflowing_channels() {
        assert_eq!(checked_google_rank_key([0.0, 0.0]), Some(0));
        assert_eq!(checked_google_rank_key([2.0_f64.powi(-24), 0.0]), Some(1));
        assert_eq!(checked_google_rank_key([1.0, 0.0]), Some(1 << 48));
        assert_eq!(checked_google_rank_key([1.0, 1.0]), Some(1 << 49));
        for bad in [
            256.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -1.0,
            f64::NAN,
            2.0_f64.powi(-25),
            f64::from(1.0_f32.next_up()),
            0.5_f64.next_up(),
        ] {
            assert_eq!(checked_google_rank_key([bad, 0.0]), None, "{bad}");
            assert_eq!(checked_google_rank_key([0.0, bad]), None, "{bad}");
        }
    }

    #[test]
    #[should_panic(expected = "valid Google channel distances")]
    fn google_rank_key_panics_on_invalid_channels() {
        let _ = google_rank_key([256.0, 0.0]);
    }
}
