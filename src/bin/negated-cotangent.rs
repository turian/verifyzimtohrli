//! The CUDA gradient must hand its kernels memory that holds the cotangent's value.
//!
//! PyTorch can mark a tensor as negated without changing its memory, and a kernel reads
//! the memory. <https://github.com/turian/torchzimtohrli/issues/459>. Stand-in kernels
//! run on CPU, so this covers what the installed wrapper passes to them. It runs no
//! kernel arithmetic. We then remove the fix from the installed package and require
//! the check to fail. Reference probe: not applicable, because Google's Zimtohrli has
//! no gradient.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::env;
use std::path::Path;
use verifyzimtohrli::json::parse_record;

#[path = "../../verification/wheel_edit.rs"]
mod wheel_edit;
#[path = "../../verification/wheel_replay.rs"]
mod wheel_replay;
use wheel_replay::{Replay, version};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const OBSERVER_PIN: &str = "e40a6510abb6f89ff5995fbce6212b3c5898c222e5e09e14df9eca984878d647";
const FAULT: (&str, &str, &str) = (
    "torchzimtohrli/_cuda_fused.py",
    "grad_energy.resolve_neg().contiguous()",
    "grad_energy.contiguous()",
);
const LANES: usize = 2;
const SAMPLES: usize = 600;
const BANDS: usize = 128;

#[derive(Serialize)]
struct Case {
    lanes: usize,
    samples: usize,
    negated: bool,
    drive: Vec<f32>,
    energy: Vec<f32>,
}

#[derive(Serialize)]
struct Recipe {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Read {
    drive: Vec<f32>,
    energy: Vec<f32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Report {
    input_sha256: String,
    calls: Vec<Read>,
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Distinct nonzero values, exact in binary32, so a lost sign or a moved element shows.
fn recipe() -> Recipe {
    let values = |count: usize| (1..=count).map(|i| i as f32 / 8.0).collect::<Vec<_>>();
    let cases = [false, true]
        .map(|negated| Case {
            lanes: LANES,
            samples: SAMPLES,
            negated,
            drive: values(LANES * SAMPLES),
            energy: values(LANES * SAMPLES.div_ceil(564) * BANDS),
        })
        .into();
    Recipe { cases }
}

/// Name the first cotangent whose memory differs from its value.
fn wrong_memory(recipe: &Recipe, calls: &[Read]) -> Result<Option<String>> {
    if calls.len() != recipe.cases.len() {
        return Err("unexpected call inventory".into());
    }
    for (case, read) in recipe.cases.iter().zip(calls) {
        let sign = if case.negated { -1.0 } else { 1.0 };
        // The resonator takes [samples, lanes].
        let drive = (0..case.samples)
            .flat_map(|t| (0..case.lanes).map(move |lane| lane * case.samples + t))
            .map(|i| sign * case.drive[i])
            .collect::<Vec<_>>();
        let energy = case.energy.iter().map(|v| sign * v).collect::<Vec<_>>();
        for (name, expected, seen) in [("drive", drive, &read.drive), ("energy", energy, &read.energy)]
        {
            if expected.len() != seen.len() {
                return Err(format!("unexpected {name} length").into());
            }
            if expected.iter().zip(seen).any(|(a, b)| a.to_bits() != b.to_bits()) {
                return Ok(Some(format!("{name} cotangent, negated={}", case.negated)));
            }
        }
    }
    Ok(None)
}

fn observe(replay: &Replay, recipe: &Recipe, pin: &str) -> Result<Option<String>> {
    let raw = serde_json::to_vec(recipe)?;
    let report: Report = parse_record(&replay.observe(&raw, pin)?)?;
    if report.input_sha256 != sha256(&raw) {
        return Err("the observer read different inputs".into());
    }
    wrong_memory(recipe, &report.calls)
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [dir, name] = args.as_slice() else {
        return Err("usage: negated-cotangent OBSERVER_DIR WHEEL_NAME".into());
    };
    let version = version(name).ok_or("unexpected wheel name")?;
    let replay = Replay::new(Path::new(dir), "observe_negated_cotangent.py", OBSERVER_PIN, name)?;
    let original = replay.wheel()?;
    let pin = sha256(&original);
    println!("wheel={name} wheel_sha256={pin} observer_sha256={OBSERVER_PIN}");
    let recipe = recipe();
    let pristine = |replay: &Replay| -> Result<()> {
        match observe(replay, &recipe, &pin)? {
            None => Ok(()),
            Some(wrong) => Err(format!("a kernel would misread the {wrong}").into()),
        }
    };
    pristine(&replay)?;
    let control = (|| -> Result<()> {
        let wheel = wheel_edit::rewrite(&original, &pin, version, FAULT)?;
        replay.install(&wheel)?;
        match observe(&replay, &recipe, &sha256(&wheel))? {
            Some(wrong) if wrong == "energy cotangent, negated=true" => {
                println!("Rejected the unresolved {wrong}");
                Ok(())
            }
            other => Err(format!("missing the exact rejection, observed {other:?}").into()),
        }
    })();
    // Always restore, even if the planted mistake failed to install or escaped.
    replay.install(&original)?;
    pristine(&replay)?;
    println!("Restored the wheel. The kernels read the cotangents' values");
    control
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lost_sign_is_reported() {
        let recipe = recipe();
        let good = || {
            recipe
                .cases
                .iter()
                .map(|c| {
                    let sign = if c.negated { -1.0 } else { 1.0 };
                    Read {
                        drive: (0..SAMPLES)
                            .flat_map(|t| [c.drive[t], c.drive[SAMPLES + t]])
                            .map(|v| sign * v)
                            .collect(),
                        energy: c.energy.iter().map(|v| sign * v).collect(),
                    }
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(wrong_memory(&recipe, &good()).unwrap(), None);
        let mut bad = good();
        bad[1].energy = recipe.cases[1].energy.clone();
        assert!(wrong_memory(&recipe, &bad).unwrap().is_some());
        let mut bad = good();
        bad[1].drive[0] = -bad[1].drive[0];
        assert!(wrong_memory(&recipe, &bad).unwrap().is_some());
        assert!(wrong_memory(&recipe, &bad[..1]).is_err());
    }
}
