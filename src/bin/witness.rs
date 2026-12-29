//! Replay a fixed, hand-derived route pair and print every scalar-model operand.
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use verifyzimtohrli::alignment::{Position, align, nsim};
use verifyzimtohrli::hex::to_hex;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fixture {
    a: Vec<Vec<f32>>,
    b: Vec<Vec<f32>>,
    forward: Vec<Position>,
    reverse: Vec<Position>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bytes = include_bytes!("../../fixtures/alignment/supplied.json");
    let case: Fixture = serde_json::from_slice(bytes)?;
    let trace = align(&case.a, &case.b)?;
    if trace.path != case.forward {
        return Err(format!("unexpected forward path {:?}", trace.path).into());
    }
    let forward = nsim(&case.a, &case.b, &case.forward)?;
    let reverse = nsim(&case.a, &case.b, &case.reverse)?;
    if forward.distance != 0.0 || reverse.distance <= forward.distance {
        return Err("expected only reverse traceback to include the final mismatch".into());
    }
    let report = json!({
        "format": "alignment-witness/1",
        "authority": "predicted",
        "source_revision": "bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94",
        "input_sha256": to_hex(Sha256::digest(bytes)),
        "alignment": trace,
        "forward_nsim": forward,
        "reverse_path": case.reverse,
        "reverse_nsim": reverse,
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
