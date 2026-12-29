//! Gradients where the binary32 similarity rounds to one, which PyTorch 2.14 and later
//! turned into zeros through the final clamp of releases up to 0.9.5.
//! See "A small degradation gets an all-zero gradient" in docs/reference-bugs.md.
use super::compiled_jacobian::{HELPER, VERSION, WHEEL};
use super::{F64Obs, named};
use serde::{Deserialize, Serialize};
use serde_json::json;
use verifyzimtohrli::claim_provenance::{PinPolicy, ProvenanceInput, accepted_release, sha256_hex};
use verifyzimtohrli::json::{parse_unique_str, record_from_value};

/// Observer commit 3e5c452d76ca8f7dca67d3e4aabe30eba90e8fa2 in torchzimtohrli.
const OBSERVER: &str = "3653bd4f2e586609f97b10cc6984b0299bc241d02f304ae45399000d86f36c78";
const RECIPE: &str = "audio-zero-gradient-recipe-v1";
const OBSERVATION: &str = "audio-zero-gradient-observation-v1";
const SAMPLES: usize = 4800;
/// Integer samples over this are exact in binary32.
const SCALE: i64 = 1 << 23;
/// One-cell spectrograms (reference, estimate): an interior control, then two pairs
/// whose exact similarity is below 1 and rounds to 1 in binary32.
const CELLS: [[f64; 2]; 3] = [
    [16.0, 12.0],
    [16.0, 16.0 - 1.0 / 256.0],
    [16.0, 16.0 + 1.0 / 256.0],
];
/// The first PyTorch release that gives `clamp` a zero slope at its bound.
const ZERO_SLOPE_TORCH: (u32, u32) = (2, 14);
/// The last release with the fault.
const LAST_AFFECTED: (u32, u32, u32) = (0, 9, 5);
/// Near 1 the two terms of the derivative nearly cancel in binary32.
const TOLERANCE: f64 = 1e-2;

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Cell {
    similarity: F64Obs,
    gradient: F64Obs,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    recipe_sha256: String,
    python: String,
    torch: String,
    torchzimtohrli_version: String,
    cells: Vec<Cell>,
    score: F64Obs,
    gradient: Vec<F64Obs>,
}

/// White noise and the same noise 0.1 dB quieter.
fn waveforms() -> (Vec<i64>, Vec<i64>) {
    let mut state: u64 = 1;
    let gain = 10f64.powf(-0.1 / 20.0);
    let reference: Vec<i64> = (0..SAMPLES)
        .map(|_| {
            state = (state * 1_103_515_245 + 12_345) % (1 << 31);
            (((state >> 16) % 16_001) as i64 - 8_000) * 256
        })
        .collect();
    let estimate = reference
        .iter()
        .map(|&r| (r as f64 * gain).round() as i64)
        .collect();
    (reference, estimate)
}

pub(super) fn recipe() -> Vec<u8> {
    let (reference, estimate) = waveforms();
    let recipe = json!({
        "schema": RECIPE,
        "cells": CELLS,
        "scale": SCALE,
        "reference": reference,
        "estimate": estimate
    });
    let mut bytes = serde_json::to_vec(&recipe).unwrap();
    bytes.push(b'\n');
    bytes
}

/// The NSIM of a one-cell pair and its derivative in b, in binary64 from the published
/// constants. One cell has no variance, so only the intensity factor remains.
fn exact(a: f64, b: f64) -> (f64, f64) {
    let (c1, power) = (super::NSIM_C1, super::NSIM_INTENSITY_POWER);
    let numerator = 2.0 * (a * b).sqrt() + c1;
    let denominator = a + b + c1;
    let base = numerator / denominator;
    let slope = ((a / b).sqrt() * denominator - numerator) / (denominator * denominator);
    (base.powf(power), power * base.powf(power - 1.0) * slope)
}

fn finite(label: &str, value: &F64Obs) -> Result<f64, String> {
    let x = value.decode(label)?;
    x.is_finite()
        .then_some(x)
        .ok_or_else(|| format!("{label}: not finite"))
}

fn release(label: &str, version: &str) -> Result<(u32, u32, u32), String> {
    let public = version.split('+').next().unwrap_or_default();
    let parts: Vec<u32> = public.split('.').map_while(|p| p.parse().ok()).collect();
    match parts[..] {
        [major, minor, patch, ..] => Ok((major, minor, patch)),
        _ => Err(format!("unreadable {label} version {version:?}")),
    }
}

/// `lost` says that the observation comes from a release known to have the fault.
fn verdict(obs: &Observation, lost: bool) -> Result<(), String> {
    let torch = release("torch", &obs.torch)?;
    if (torch.0, torch.1) < ZERO_SLOPE_TORCH {
        return Err(format!(
            "torch: {} passes a clamp's slope at its bound, so it cannot show this fault",
            obs.torch
        ));
    }
    if obs.cells.len() != CELLS.len() {
        return Err(format!("cells: expected {}", CELLS.len()));
    }
    for (i, (cell, [a, b])) in obs.cells.iter().zip(CELLS).enumerate() {
        let similarity = finite("similarity", &cell.similarity)?;
        let gradient = finite("cell gradient", &cell.gradient)?;
        let (value, slope) = exact(a, b);
        // The first cell is the control: a broken probe must not pass for a zero.
        let rounds = i > 0;
        if rounds != (value as f32 == 1.0)
            || value >= 1.0
            || (similarity - f64::from(value as f32)).abs() > 1e-6
            || (rounds && similarity != 1.0)
        {
            return Err(format!("cell {i}: similarity {similarity}, exact {value}"));
        }
        let right = if rounds && lost {
            gradient == 0.0
        } else {
            (gradient - slope).abs() <= TOLERANCE * slope.abs()
        };
        if !right {
            return Err(format!("cell {i}: gradient {gradient}, exact {slope}"));
        }
    }
    let score = finite("score", &obs.score)?;
    if score != 0.0 {
        return Err(format!("score: expected 0 by rounding, observed {score}"));
    }
    if obs.gradient.len() != SAMPLES {
        return Err(format!("gradient: expected {SAMPLES} values"));
    }
    let (reference, estimate) = waveforms();
    let mut slope = 0.0;
    let mut zero = true;
    for ((g, r), e) in obs.gradient.iter().zip(reference).zip(estimate) {
        let g = finite("gradient", g)?;
        zero &= g == 0.0;
        slope += g * (r - e) as f64 / SCALE as f64;
    }
    // The score is a dissimilarity, so it must fall toward the reference.
    if lost && !zero {
        return Err("gradient: the release no longer shows its known zeros".into());
    }
    if !lost && (zero || slope >= 0.0) {
        return Err(format!(
            "gradient: all zero is {zero}, and the slope toward the reference is {slope}"
        ));
    }
    Ok(())
}

fn verify_provenance(
    version: &str,
    cli: &ProvenanceInput,
    policy: PinPolicy,
) -> Result<(), String> {
    let mut pins = vec![("observer sha256", cli.observer_sha256.as_deref(), OBSERVER)];
    // A source tree has no wheel to pin.
    if policy == PinPolicy::PinnedRelease {
        let (release, wheel) = accepted_release(version, VERSION, WHEEL);
        pins.extend([
            ("torchzimtohrli version", Some(version), release),
            ("wheel sha256", cli.wheel_sha256.as_deref(), wheel),
            (
                "installation helper sha256",
                cli.installation_helper_sha256.as_deref(),
                HELPER,
            ),
        ]);
    }
    for (label, got, want) in pins {
        if got != Some(want) {
            return Err(format!("{label}: expected {want}, observed {got:?}"));
        }
    }
    Ok(())
}

/// With `--allow-candidate-pins` we judge a source tree, which must be right. Without it
/// we replay a published release: 0.9.5 must show its known failure and 0.9.10 must be right.
pub(super) fn check(buf: &str, cli: &ProvenanceInput, policy: PinPolicy) -> Result<String, String> {
    let parsed = parse_unique_str(buf).map_err(|e| format!("invalid gradient observation: {e}"))?;
    let obs: Observation = record_from_value(parsed.clone())
        .map_err(|e| format!("invalid gradient observation: {e}"))?;
    let written = serde_json::to_value(&obs).map_err(|e| format!("schema encode failed: {e}"))?;
    if !named(&parsed, &written) {
        return Err("invalid gradient observation: expected named fields, found an array".into());
    }
    let sha = sha256_hex(&recipe());
    if obs.schema != OBSERVATION || obs.recipe_sha256 != sha {
        return Err(format!("expected {OBSERVATION} and recipe {sha}"));
    }
    if obs.python.is_empty() {
        return Err("missing runtime metadata".into());
    }
    verify_provenance(&obs.torchzimtohrli_version, cli, policy)?;
    let lost = policy == PinPolicy::PinnedRelease
        && release("torchzimtohrli", &obs.torchzimtohrli_version)? <= LAST_AFFECTED;
    verdict(&obs, lost)?;
    let result = if lost {
        "KNOWN FAILURE: all-zero gradients where the similarity rounds to 1,"
    } else {
        "PASS gradients where the similarity rounds to 1,"
    };
    Ok(format!(
        "{result} torchzimtohrli {} on PyTorch {}\nobserver {OBSERVER}, recipe {sha}, Python {}",
        obs.torchzimtohrli_version, obs.torch, obs.python
    ))
}

fn observation(lost: bool) -> Observation {
    let (reference, estimate) = waveforms();
    let cells = CELLS
        .iter()
        .enumerate()
        .map(|(i, &[a, b])| {
            let (value, slope) = exact(a, b);
            Cell {
                similarity: F64Obs::from_f64(f64::from(value as f32)),
                gradient: F64Obs::from_f64(if lost && i > 0 { 0.0 } else { slope }),
            }
        })
        .collect();
    let gradient = reference
        .iter()
        .zip(estimate)
        .map(|(r, e)| F64Obs::from_f64(if lost { 0.0 } else { (e - r) as f64 * 1e-12 }))
        .collect();
    Observation {
        schema: OBSERVATION.into(),
        recipe_sha256: String::new(),
        python: "3".into(),
        torch: "2.14.1+cpu".into(),
        torchzimtohrli_version: VERSION.into(),
        cells,
        score: F64Obs::from_f64(0.0),
        gradient,
    }
}

/// Plant wrong gradients and broken probes, require each rejection, and return how many
/// we planted.
pub(super) fn controls() -> Result<usize, String> {
    let right = observation(false);
    let lost = observation(true);
    verdict(&right, false)?;
    verdict(&lost, true)?;
    let mut negated = right.clone();
    for g in &mut negated.gradient {
        *g = F64Obs::from_f64(-g.decode("planted")?);
    }
    let mut control = lost.clone();
    control.cells[0].gradient = F64Obs::from_f64(0.0);
    let mut cells_only = right.clone();
    cells_only.cells = lost.cells.clone();
    let planted = [
        (
            "the zeros of a clamp's slope",
            lost.clone(),
            false,
            "cell 1:",
        ),
        (
            "a zero waveform gradient",
            Observation {
                gradient: lost.gradient.clone(),
                ..right.clone()
            },
            false,
            "gradient:",
        ),
        ("zero cell slopes alone", cells_only, false, "cell 1:"),
        ("an ascent direction", negated, false, "gradient:"),
        (
            "a probe that reads zero everywhere",
            control,
            true,
            "cell 0:",
        ),
        (
            "right gradients from an affected release",
            right.clone(),
            true,
            "cell 1:",
        ),
        (
            "a witness that no longer rounds to zero",
            Observation {
                score: F64Obs::from_f64(1e-7),
                ..right.clone()
            },
            false,
            "score:",
        ),
        (
            "a PyTorch that cannot show the fault",
            Observation {
                torch: "2.13.0+cpu".into(),
                ..right.clone()
            },
            false,
            "torch:",
        ),
    ];
    for (name, obs, known, reason) in &planted {
        match verdict(obs, *known) {
            Ok(()) => return Err(format!("accepted {name}")),
            Err(message) if message.starts_with(*reason) => println!("rejected {name}"),
            Err(message) => return Err(format!("{name} failed for another reason: {message}")),
        }
    }
    Ok(planted.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planted_mistakes_are_rejected() {
        assert_eq!(controls().unwrap(), 8);
    }
}
