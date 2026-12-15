//! Replay one preselected, nonstationary mono direction from exact sample bytes.
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{env, fs, path::Path, process::ExitCode};
use verifyzimtohrli::gradient::{RecordedSweep, Verdict, replay_probe};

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

fn run() -> Result<ExitCode, String> {
    let args: Vec<_> = env::args_os()
        .skip(1)
        .map(std::path::PathBuf::from)
        .collect();
    let [reference, estimate, direction, gradient, record] = args.as_slice() else {
        return Err("usage: gradient REFERENCE ESTIMATE DIRECTION GRADIENT SWEEP.json".into());
    };
    let bytes = read(record, "sweep")?;
    let sweep: RecordedSweep = serde_json::from_slice(&bytes)
        .map_err(|e| format!("invalid sweep at line {}, column {}", e.line(), e.column()))?;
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
            })
        })
        .collect();
    println!(
        "{}",
        json!({
            "scope": "development", "protocol": probe.protocol, "verdict": probe.verdict,
            "require_signal": true, "execution_identity_verified": false,
            "sweep_sha256": format!("{:x}", Sha256::digest(&bytes)),
            "reference_sha256": sweep.reference_sha256,
            "estimate_sha256": sweep.rows[0].estimate_sha256,
            "direction_sha256": sweep.direction_sha256, "gradient_sha256": sweep.gradient_sha256,
            "original_strict_margin": probe.original.margin > 0.0, "steps": steps,
        })
    );
    Ok(match probe.verdict {
        Verdict::Agreement => ExitCode::SUCCESS,
        Verdict::Mismatch => ExitCode::FAILURE,
        Verdict::Unresolved | Verdict::BranchUnstable => ExitCode::from(2),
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
