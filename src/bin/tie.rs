//! Check installed CPU observations against independent, supplied-feature predictions.
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{env, fs, process::ExitCode};
use verifyzimtohrli::{
    alignment::{Position, align, nsim},
    json::{is_blank, parse_record},
};

const ACCEPTED_VERSIONS: [&str; 10] = [
    "0.9.0",
    "0.9.1",
    "0.9.2",
    "0.9.3",
    "0.9.4",
    "0.9.5",
    "0.9.6",
    "0.9.7",
    "0.9.9",
    env!("CARGO_PKG_VERSION"),
];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    version: String,
    python: String,
    torch: String,
    device: String,
    module: String,
    module_sha256: String,
    rows: [Row; 2],
    waveform: Waveform,
}

#[derive(Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Row {
    case: String,
    shape: [usize; 2],
    reference_sha256: String,
    estimate_sha256: String,
    path: Vec<Position>,
    diagnostic_path: Vec<Position>,
    length: usize,
    terminal: Position,
    successors: [f64; 3],
    similarity: f64,
    distance: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Waveform {
    case: String,
    sample_rate: u32,
    reference_sha256: String,
    estimate_sha256: String,
    public_distance: f64,
    diagnostic_distance: f64,
}

fn digest<'a>(samples: impl Iterator<Item = &'a f32>) -> String {
    let mut sha = Sha256::new();
    for sample in samples {
        sha.update(sample.to_le_bytes());
    }
    format!("{:x}", sha.finalize())
}

fn predict(case: &str, last: f32) -> Result<Row, &'static str> {
    let mut frames = vec![vec![0.0; 128]; 3];
    frames[2][0] = last;
    let hash = digest(frames.iter().flatten());
    let trace = align(&frames, &frames)?;
    let score = nsim(&frames, &frames, &trace.path)?;
    let decision = trace
        .walk
        .iter()
        .find(|d| d.at == (1, 1))
        .ok_or("missing Rust decision")?;
    Ok(Row {
        case: case.into(),
        shape: [3, 128],
        reference_sha256: hash.clone(),
        estimate_sha256: hash,
        successors: decision.costs,
        length: trace.path.len(),
        terminal: *trace.path.last().ok_or("empty Rust path")?,
        diagnostic_path: trace.path.clone(),
        path: trace.path,
        similarity: score.similarity.into(),
        distance: score.distance.into(),
    })
}

fn difference(expected: &Row, actual: &Row) -> Option<Value> {
    let case = &expected.case;
    let count = expected
        .length
        .max(actual.path.len())
        .max(actual.diagnostic_path.len());
    for index in 0..count {
        let left = expected.path.get(index);
        for (field, path) in [
            ("path", &actual.path),
            ("diagnostic_path", &actual.diagnostic_path),
        ] {
            let right = path.get(index);
            if left != right {
                return Some(json!({"case":case, "field":field, "index":index,
                    "expected":left, "actual":right}));
            }
        }
    }
    let (left, right) = (json!(expected), json!(actual));
    for field in ["successors", "length", "terminal", "similarity", "distance"] {
        // Compare the text because JSON numbers treat -0.0 and 0.0 as equal.
        if left[field].to_string() != right[field].to_string() {
            return Some(json!({"case":case, "field":field, "index":null,
                "expected":left[field], "actual":right[field]}));
        }
    }
    None
}

fn run() -> Result<(ExitCode, Value), &'static str> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [pin, path] = args.as_slice() else {
        return Err("usage: tie MODULE_SHA256 OBSERVATION.json");
    };
    let raw = fs::read(path).map_err(|_| "cannot read observation")?;
    let obs: Observation = parse_record(&raw).map_err(|_| "invalid observation")?;
    if obs.schema != "installed-tie-v1"
        || !ACCEPTED_VERSIONS.contains(&obs.version.as_str())
        || obs.device != "cpu"
        || is_blank(&obs.python)
        || is_blank(&obs.torch)
        || obs.module != "torchzimtohrli/_alignment.py"
        || pin.to_str() != Some(obs.module_sha256.as_str())
        || obs.module_sha256.len() != 64
        || !obs
            .module_sha256
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return Err("invalid installed probe identity or alignment module SHA-256");
    }
    let mut expected = [
        predict("zero-features-3x128", 0.0)?,
        predict("unique-features-3x128", 1.0)?,
    ];
    for (want, got) in expected.iter().zip(&obs.rows) {
        if want.case != got.case
            || want.shape != got.shape
            || want.reference_sha256 != got.reference_sha256
            || want.estimate_sha256 != got.estimate_sha256
        {
            return Err("feature inventory, shape or SHA-256 mismatch");
        }
    }
    // A separate 31-sample public API consistency check. We have no waveform
    // prediction for either the score or the internal route.
    let wave = &obs.waveform;
    let mut impulse = [0.0; 31];
    impulse[0] = 0.75;
    if wave.case != "first-31"
        || wave.sample_rate != 48_000
        || wave.reference_sha256 != digest(impulse.iter())
        || wave.estimate_sha256 != digest([0.0; 31].iter())
        || !(0.0..=1.0).contains(&wave.public_distance)
        || !(0.0..=1.0).contains(&wave.diagnostic_distance)
    {
        return Err("invalid first-31 waveform observation");
    }
    let consistent = wave.public_distance.to_bits() == wave.diagnostic_distance.to_bits();
    let diff = expected
        .iter()
        .zip(&obs.rows)
        .find_map(|(want, got)| difference(want, got));
    let (status, mut report) = if let Some(mut diff) = diff {
        // Require the entire mutant observation, including the unchanged control.
        let tie = &mut expected[0];
        tie.path = vec![(0, 0), (1, 1), (2, 1)];
        tie.diagnostic_path = tie.path.clone();
        tie.terminal = (2, 1);
        diff["only_tie_change"] = json!(
            consistent && json!(obs.rows).to_string() == json!(expected).to_string()
        );
        (ExitCode::FAILURE, diff)
    } else if !consistent {
        (
            ExitCode::FAILURE,
            json!({"case":wave.case, "field":"diagnostic_distance", "index":null,
                "only_tie_change":false}),
        )
    } else {
        (ExitCode::SUCCESS, json!({}))
    };
    report["verdict"] = json!(if status == ExitCode::SUCCESS {
        "PASS"
    } else {
        "FAIL"
    });
    report["scope"] = json!("supplied-features");
    report["rows"] = json!(obs.rows.len());
    report["features"] = json!(obs.rows);
    report["waveform"] = json!(wave.case);
    report["waveform_consistent"] = json!(consistent);
    report["public_distance"] = json!(wave.public_distance);
    report["diagnostic_distance"] = json!(wave.diagnostic_distance);
    report["module_sha256"] = json!(obs.module_sha256);
    report["observation_sha256"] = json!(format!("{:x}", Sha256::digest(&raw)));
    Ok((status, report))
}

fn main() -> ExitCode {
    let (status, mut report) = run().unwrap_or_else(|detail| {
        (
            ExitCode::from(2),
            json!({"verdict":"BLOCKED","detail":detail}),
        )
    });
    report["qualified"] = json!(false);
    report["benchmark_pairs"] = json!(0);
    println!("{report}");
    status
}

#[cfg(test)]
mod tests {
    #[test]
    fn accepted_versions_are_pinned() {
        assert_eq!(
            super::ACCEPTED_VERSIONS,
            [
                "0.9.0", "0.9.1", "0.9.2", "0.9.3", "0.9.4", "0.9.5", "0.9.6", "0.9.7", "0.9.9", "0.9.10"
            ]
        );
    }
}
