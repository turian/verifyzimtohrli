//! Compiled Jacobians over the score, which PyTorch before 2.12 returns as zeros.
//! See "PyTorch returns zero for a compiled Jacobian over torchzimtohrli" in docs/reference-bugs.md.
use super::{F64Obs, named};
use serde::{Deserialize, Serialize};
use serde_json::json;
use verifyzimtohrli::claim_provenance::{PinPolicy, ProvenanceInput, sha256_hex};
use verifyzimtohrli::json::{parse_unique_str, record_from_value};

pub(super) const VERSION: &str = "0.9.5";
pub(super) const WHEEL: &str = "1b4cc61865e5de65ea94fbb9e30bcd59b490b74d6fca450879c63e992a492645";
pub(super) const OBSERVER: &str =
    "a2f16b32a82f7316a59bb9922878e97c1484e4d090e185c40977651a0b125ae0";
/// verify_wheel.py, which checks the installation before it runs the observer.
pub(super) const HELPER: &str = "0011eb7a0c29f4412854b46dca8251e9a70db4630eb64307c509231c75f521a5";
const RECIPE: &str = "compiled-jacobian-recipe-v1";
const OBSERVATION: &str = "compiled-jacobian-observation-v1";
const SAMPLES: usize = 1200;
const PROBE: [f64; 7] = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0];
const OFFSET: f64 = 1.0;
/// The score is binary32, so a small step would drown the difference in rounding.
const STEP: f64 = 1e-2;
/// The first PyTorch release that we measured to be right. This is PyTorch's fault, so
/// the known failure follows the PyTorch version, not ours.
const FIXED_TORCH: (u32, u32) = (2, 12);
/// Our difference quotient comes within 0.4% of the norm of the eager Jacobian.
const SLOPE_TOLERANCE: f64 = 0.02;
/// On fixed releases the compiled and eager Jacobians had the same bits.
const TOLERANCE: f64 = 1e-6;

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    recipe_sha256: String,
    python: String,
    torch: String,
    torchzimtohrli_version: String,
    square_before: Vec<F64Obs>,
    compiled: Vec<F64Obs>,
    eager: Vec<F64Obs>,
    square_after: Vec<F64Obs>,
    square_restored: Vec<F64Obs>,
    scores: Vec<F64Obs>,
}

/// PCM16 values from the high bits of a linear congruential generator.
fn noise(seed: u64, amplitude: u64) -> Vec<i64> {
    let mut state = seed;
    (0..SAMPLES)
        .map(|_| {
            state = (state * 1_103_515_245 + 12_345) % (1 << 31);
            ((state >> 16) % (2 * amplitude + 1)) as i64 - amplitude as i64
        })
        .collect()
}

pub(super) fn recipe() -> Vec<u8> {
    let reference = noise(1, 8000);
    let degraded: Vec<i64> = reference
        .iter()
        .zip(noise(2, 2000))
        .map(|(r, n)| (r * 3).div_euclid(4) + n)
        .collect();
    let recipe = json!({
        "schema": RECIPE,
        "reference": reference,
        "degraded": degraded,
        "probe": PROBE.to_vec(),
        "offset": OFFSET,
        "step": STEP
    });
    let mut bytes = serde_json::to_vec(&recipe).unwrap();
    bytes.push(b'\n');
    bytes
}

fn decode(label: &str, values: &[F64Obs], len: usize) -> Result<Vec<f64>, String> {
    if values.len() != len {
        return Err(format!(
            "{label}: expected {len} values, observed {}",
            values.len()
        ));
    }
    values
        .iter()
        .map(|v| {
            let value = v.decode(label)?;
            value
                .is_finite()
                .then_some(value)
                .ok_or_else(|| format!("{label}: not finite"))
        })
        .collect()
}

/// The Jacobian of a**2 is 2a on the diagonal, or all zeros when PyTorch has lost it.
fn square(label: &str, values: &[F64Obs], zero: bool) -> Result<(), String> {
    let n = PROBE.len();
    for (i, value) in decode(label, values, n * n)?.into_iter().enumerate() {
        let want = if !zero && i / n == i % n {
            2.0 * PROBE[i / n]
        } else {
            0.0
        };
        if value != want {
            return Err(format!("{label}: expected {want} at {i}, observed {value}"));
        }
    }
    Ok(())
}

fn affected(torch: &str) -> Result<bool, String> {
    let mut parts = torch.split('.').map(str::parse::<u32>);
    match (parts.next(), parts.next()) {
        (Some(Ok(major)), Some(Ok(minor))) => Ok((major, minor) < FIXED_TORCH),
        _ => Err(format!("unreadable torch version {torch:?}")),
    }
}

fn verdict(obs: &Observation) -> Result<String, String> {
    let known = affected(&obs.torch)?;
    // Without these, a broken probe could look like the known failure.
    square("a**2 before", &obs.square_before, false)?;
    square(
        "a**2 after torch._dynamo.reset()",
        &obs.square_restored,
        false,
    )?;
    let eager = decode("eager", &obs.eager, SAMPLES)?;
    let scores = decode("scores", &obs.scores, 2)?;
    let norm = eager.iter().map(|g| g * g).sum::<f64>().sqrt();
    // The scores are at +step and -step along the eager Jacobian of OFFSET - score.
    let slope = (scores[1] - scores[0]) / (2.0 * STEP);
    if norm == 0.0 || (slope - norm).abs() > SLOPE_TOLERANCE * norm {
        return Err(format!(
            "eager: norm {norm} disagrees with the slope {slope}"
        ));
    }
    let compiled = decode("compiled", &obs.compiled, SAMPLES)?;
    if known {
        if compiled.iter().any(|&c| c != 0.0) {
            return Err(format!(
                "compiled: PyTorch {} no longer shows its known failure",
                obs.torch
            ));
        }
        square("a**2 after, known failure", &obs.square_after, true)?;
    } else {
        let scale = eager.iter().fold(0.0_f64, |m, g| m.max(g.abs()));
        if compiled
            .iter()
            .zip(&eager)
            .any(|(c, g)| (c - g).abs() > TOLERANCE * scale)
        {
            return Err("compiled: differs from the eager Jacobian".into());
        }
        square("a**2 after", &obs.square_after, false)?;
    }
    Ok(if known {
        format!(
            "KNOWN FAILURE in PyTorch {} with torchzimtohrli {}: a compiled Jacobian over the score, and a later one of a**2, are all zeros",
            obs.torch, obs.torchzimtohrli_version
        )
    } else {
        format!(
            "PASS torchzimtohrli {} on PyTorch {}, compiled Jacobians",
            obs.torchzimtohrli_version, obs.torch
        )
    })
}

fn verify_provenance(version: &str, cli: &ProvenanceInput) -> Result<(), String> {
    for (label, got, want) in [
        ("torchzimtohrli version", Some(version), VERSION),
        ("wheel sha256", cli.wheel_sha256.as_deref(), WHEEL),
        ("observer sha256", cli.observer_sha256.as_deref(), OBSERVER),
        (
            "installation helper sha256",
            cli.installation_helper_sha256.as_deref(),
            HELPER,
        ),
    ] {
        if got != Some(want) {
            return Err(format!("{label}: expected {want}, observed {got:?}"));
        }
    }
    Ok(())
}

pub(super) fn check(buf: &str, cli: &ProvenanceInput, policy: PinPolicy) -> Result<String, String> {
    if policy == PinPolicy::CandidateFormat {
        return Err("compiled-check requires the pinned release wheel and observer".into());
    }
    let parsed = parse_unique_str(buf).map_err(|e| format!("invalid compiled observation: {e}"))?;
    let obs: Observation = record_from_value(parsed.clone())
        .map_err(|e| format!("invalid compiled observation: {e}"))?;
    let written = serde_json::to_value(&obs).map_err(|e| format!("schema encode failed: {e}"))?;
    if !named(&parsed, &written) {
        return Err("invalid compiled observation: expected named fields, found an array".into());
    }
    let sha = sha256_hex(&recipe());
    if obs.schema != OBSERVATION || obs.recipe_sha256 != sha {
        return Err(format!("expected {OBSERVATION} and compiled recipe {sha}"));
    }
    if obs.python.is_empty() {
        return Err("missing runtime metadata".into());
    }
    verify_provenance(&obs.torchzimtohrli_version, cli)?;
    let result = verdict(&obs)?;
    Ok(format!(
        "{result}\non wheel {WHEEL}, observer {OBSERVER}, recipe {sha}, Python {}",
        obs.python
    ))
}

fn observation(torch: &str, lost: bool) -> Observation {
    let encode = |v: &[f64]| v.iter().map(|&x| F64Obs::from_f64(x)).collect::<Vec<_>>();
    let n = PROBE.len();
    let diagonal: Vec<f64> = (0..n * n)
        .map(|i| {
            if i / n == i % n {
                2.0 * PROBE[i / n]
            } else {
                0.0
            }
        })
        .collect();
    let eager = vec![1.0 / 64.0; SAMPLES];
    let zeros = |len| encode(&vec![0.0; len]);
    Observation {
        schema: OBSERVATION.into(),
        recipe_sha256: String::new(),
        python: "3".into(),
        torch: torch.into(),
        torchzimtohrli_version: VERSION.into(),
        square_before: encode(&diagonal),
        compiled: if lost { zeros(SAMPLES) } else { encode(&eager) },
        eager: encode(&eager),
        square_after: if lost {
            zeros(n * n)
        } else {
            encode(&diagonal)
        },
        square_restored: encode(&diagonal),
        scores: {
            let norm = eager.iter().map(|g| g * g).sum::<f64>().sqrt();
            encode(&[0.5 - STEP * norm, 0.5 + STEP * norm])
        },
    }
}

/// Plant wrong results on fixed and affected PyTorch releases, and broken probes.
/// Require each rejection and return how many we planted.
pub(super) fn controls() -> Result<usize, String> {
    let right = observation("2.12.0+cpu", false);
    let lost = observation("2.11.0+cpu", true);
    if !verdict(&right)?.starts_with("PASS") {
        return Err("the right Jacobians did not pass".into());
    }
    if !verdict(&lost)?.starts_with("KNOWN FAILURE") {
        return Err("the known zeros were not reported as a known failure".into());
    }
    let planted = [
        (
            "zeros on a fixed PyTorch",
            Observation {
                compiled: lost.compiled.clone(),
                ..right.clone()
            },
            "compiled: differs",
        ),
        (
            "only the later Jacobian lost on a fixed PyTorch",
            Observation {
                square_after: lost.square_after.clone(),
                ..right.clone()
            },
            "a**2 after:",
        ),
        (
            "right Jacobians on an affected PyTorch",
            Observation {
                torch: lost.torch.clone(),
                ..right.clone()
            },
            "compiled: PyTorch",
        ),
        (
            "a probe whose Jacobians are lost from the start",
            Observation {
                square_before: lost.square_after.clone(),
                ..lost.clone()
            },
            "a**2 before:",
        ),
        (
            "a zero eager Jacobian",
            Observation {
                eager: lost.compiled.clone(),
                ..lost.clone()
            },
            "eager:",
        ),
        (
            "an eager Jacobian that the scores do not follow",
            Observation {
                scores: vec![F64Obs::from_f64(50.0); 2],
                ..lost.clone()
            },
            "eager:",
        ),
    ];
    for (name, obs, reason) in &planted {
        match verdict(obs) {
            Ok(message) => return Err(format!("accepted {name}: {message}")),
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
        assert_eq!(controls().unwrap(), 6);
    }
}
