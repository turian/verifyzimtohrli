//! Replay one preselected, nonstationary mono direction from exact sample bytes.
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{env, fs, path::Path, process::ExitCode};
use verifyzimtohrli::{
    gradient::{Observation, RecordedSweep, Verdict, replay_probe},
    hex::to_hex,
    json::parse_record,
};

fn read(path: &Path, role: &str) -> Result<Vec<u8>, String> {
    fs::read(path).map_err(|e| format!("{role}: {:?}", e.kind()))
}

fn samples(path: &Path, role: &str) -> Result<Vec<f32>, String> {
    let bytes = read(path, role)?;
    let (words, tail) = bytes.as_chunks::<4>();
    if words.is_empty() || !tail.is_empty() {
        return Err(format!("{role}: expected whole binary32 samples"));
    }
    Ok(words.iter().copied().map(f32::from_le_bytes).collect())
}

#[derive(Default)]
struct Changes {
    count: usize,
    first: Option<Value>,
}

impl Changes {
    fn compare<T: Eq + Serialize>(&mut self, field: &str, a: &[T], b: &[T]) {
        for index in 0..a.len().max(b.len()) {
            let (original, perturbed) = (a.get(index), b.get(index));
            if original != perturbed {
                self.count += 1;
                self.first.get_or_insert_with(|| {
                    json!({
                        "field": field, "index": index, "original": original, "perturbed": perturbed
                    })
                });
            }
        }
    }
}

fn side(original: &Observation, perturbed: &Observation, projected_delta: f64) -> Value {
    let (a, b) = (&original.branch, &perturbed.branch);
    let mut changes = Changes::default();
    changes.compare("frames", &a.frames, &b.frames);
    changes.compare("bands", &[a.bands], &[b.bands]);
    changes.compare("maxima", &a.maxima, &b.maxima);
    changes.compare("scale", &[a.scale], &[b.scale]);
    changes.compare("path", &a.path, &b.path);
    changes.compare("nonlinear", &a.nonlinear, &b.nonlinear);
    let delta = f64::from(perturbed.distance) - f64::from(original.distance);
    json!({
        "changed_entries": changes.count, "first_change": changes.first,
        "distance_delta": delta, "absolute_delta": delta.abs(),
        "projected_delta": projected_delta, "residual": delta - projected_delta,
    })
}

fn run() -> Result<ExitCode, String> {
    let args: Vec<_> = env::args_os()
        .skip(1)
        .map(std::path::PathBuf::from)
        .collect();
    let [reference, estimate, direction, gradient, record] = args.as_slice() else {
        return Err("usage: gradient REFERENCE ESTIMATE DIRECTION GRADIENT SWEEP.json".into());
    };
    let bytes = read(record, "sweep")?;
    let sweep: RecordedSweep = parse_record(&bytes).map_err(|e| match e.line() {
        // Only the check for named fields runs on parsed JSON, which has no position.
        0 => "invalid sweep: expected an object with named fields".into(),
        line => format!("invalid sweep at line {line}, column {}", e.column()),
    })?;
    let probe = replay_probe(
        &samples(reference, "reference")?,
        &samples(estimate, "estimate")?,
        &samples(direction, "direction")?,
        &samples(gradient, "gradient")?,
        true,
        &sweep,
    )
    .map_err(|e| format!("{e:?}"))?;
    let steps: Vec<_> = probe
        .differences
        .iter()
        .map(|d| {
            json!({
                "h": d.h, "strict_margins": [d.minus.margin > 0.0, d.plus.margin > 0.0],
                "branch_matches": [d.minus.branch == probe.original.branch, d.plus.branch == probe.original.branch],
                "slope": d.slope, "projection": d.projection, "budget": d.budget,
                "one_sided_gap": d.one_sided_gap,
                "minus": side(&probe.original, &d.minus, d.projected_changes[0]),
                "plus": side(&probe.original, &d.plus, d.projected_changes[1]),
            })
        })
        .collect();
    println!(
        "{}",
        json!({
            "scope": "development", "protocol": probe.protocol, "verdict": probe.verdict,
            "require_signal": true, "execution_identity_verified": false,
            "sweep_sha256": to_hex(Sha256::digest(&bytes)),
            "reference_sha256": sweep.reference_sha256,
            "estimate_sha256": sweep.rows[0].estimate_sha256,
            "direction_sha256": sweep.direction_sha256, "gradient_sha256": sweep.gradient_sha256,
            "original_strict_margin": probe.original.margin > 0.0, "steps": steps,
        })
    );
    Ok(match probe.verdict {
        Verdict::Agreement => ExitCode::SUCCESS,
        Verdict::Mismatch => ExitCode::FAILURE,
        Verdict::Unresolved | Verdict::BranchUnstable | Verdict::InexactDisplacement => {
            ExitCode::from(2)
        }
    })
}

fn main() -> ExitCode {
    run().unwrap_or_else(|error| {
        println!(
            "{}",
            json!({"scope": "development", "verdict": "BLOCKED", "detail": error})
        );
        ExitCode::from(2)
    })
}
