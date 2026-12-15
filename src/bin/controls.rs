//! Independent recount of public synthetic-v1 Google and Torch channel scores.
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use serde_json::{Number, Value, json};
use sha2::{Digest, Sha256};
use std::{env, fs, process::ExitCode};
use verifyzimtohrli::synthetic;

const INVENTORY: &str = "bfb6fba02f9cb89e24056236aeb1bb56ff3b5e3b26c291d0da29339f16042bee";
const PINS: &str = "7f12c0fd3b9bf14eaaae0ff978efc3b729d3a170fb9456ca1970e4314c42cc9e";
// https://github.com/turian/verifyzimtohrli/issues/18#issuecomment-7727507983
const GOOGLE: &str = "570a4b78aec9c0845194a13c75705f237cf953e69531d3c2b7e9f1d15e0974be";
const PROFILE: &str = "google_latest";
const VERSION: &str = "synthetic-scores-v1";
type Check<T> = Result<T, &'static str>;

fn sha(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

#[derive(Deserialize)]
struct Google<T> {
    google_latest: T,
}

#[derive(Deserialize)]
struct Native {
    schema: String,
    sample_rate: u32,
    dtype: String,
    build: Build,
    profiles: Google<Profile>,
}

#[derive(Deserialize)]
struct Build {
    inputs: Value,
    google_dispatch: String,
}

#[derive(Deserialize)]
struct Profile {
    exit_status: i32,
    rows: Vec<Row>,
}

#[derive(Deserialize)]
struct Repeat {
    schema: String,
    result: String,
    pins_sha256: String,
    inventory_sha256: String,
    receipt_sha256: [String; 2],
    score_version: String,
    baseline_revision: String,
    cross_run: Value,
    profiles: Google<Value>,
    first_difference: Value,
}

#[derive(Deserialize)]
struct Candidate {
    schema: String,
    inventory_sha256: String,
    sample_rate: u32,
    dtype: String,
    pairs: usize,
    channels: usize,
    benchmark_pairs: usize,
    environment: Environment,
    rows: Vec<Row>,
    comparison: Comparison,
}

#[derive(Deserialize)]
struct Environment {
    machine: String,
    threads: usize,
    python: String,
    torch: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    id: String,
    channel: usize,
    samples: usize,
    reference_sha256: String,
    estimate_sha256: String,
    distance: Number,
}

impl Row {
    fn word(&self) -> Check<u32> {
        let x = self.distance.as_f64().ok_or("invalid distance")?;
        let y = x as f32;
        if !self.distance.is_f64() || !y.is_finite() || f64::from(y) != x {
            return Err("expected a finite binary32 distance");
        }
        Ok(y.to_bits())
    }
}

#[derive(Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Comparison {
    target_profile: String,
    target_score_sha256: String,
    candidate_score_sha256: String,
    exact_digest_match: bool,
    channel_differences: Vec<Difference>,
}

#[derive(Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Difference {
    id: String,
    channel: usize,
    native_word: String,
    candidate_word: String,
    absolute_error: f64,
}

fn check_native(raw: &[u8], native: &Native, repeat: &Repeat) -> Check<()> {
    let pins = include_bytes!("../../adapters/reference/pins.json");
    if sha(pins) != PINS
        || native.build.inputs != serde_json::from_slice::<Value>(pins).map_err(|_| "build pins")?
        || native.build.google_dispatch != "Highway static SSE2"
        || native.schema != "native-smoke-v1"
        || native.sample_rate != 48000
        || native.dtype != "f32le"
        || native.profiles.google_latest.exit_status != 0
    {
        return Err("native build or profile");
    }
    // The workflow compares two fresh processes before handing us the second file.
    if repeat.schema != "native-repeat-v1"
        || repeat.result != "PASS"
        || repeat.receipt_sha256[1] != sha(raw)
        || repeat.inventory_sha256 != INVENTORY
        || repeat.pins_sha256 != PINS
        || repeat.score_version != VERSION
        || repeat.baseline_revision != "217f45e2ec3a92c26873258f1630d1dab09da94d"
        || !repeat.first_difference.is_null()
        || repeat.cross_run != json!({"status":"MATCH", "changed_profiles":[]})
        || repeat.profiles.google_latest
            != json!({
                "scored":154, "unsupported":0, "changed":0, "max_abs":0, "max_ulp":0,
                "score_sha256":GOOGLE,
            })
    {
        return Err("native repeatability receipt");
    }
    Ok(())
}

fn check_inputs(native: &[Row], candidate: &[Row]) -> Check<()> {
    if sha(include_bytes!("../../fixtures/synthetic/v1.json")) != INVENTORY {
        return Err("inventory digest");
    }
    if native.len() != 154 || candidate.len() != 154 {
        return Err("control coverage");
    }
    let pairs = synthetic::generate().map_err(|_| "cannot regenerate controls")?;
    synthetic::validate(&pairs).map_err(|_| "frozen controls changed")?;
    let mut i = 0;
    for pair in pairs {
        let x = &pair.fixture.reference;
        let y = &pair.fixture.estimate;
        let samples = x.shape[1];
        for channel in 0..x.shape[0] {
            let digest = |words: &[String]| -> Check<String> {
                let mut hash = Sha256::new();
                for w in &words[channel * samples..(channel + 1) * samples] {
                    hash.update(
                        u32::from_str_radix(w, 16)
                            .map_err(|_| "input word")?
                            .to_le_bytes(),
                    );
                }
                Ok(format!("{:x}", hash.finalize()))
            };
            let reference = digest(&x.words)?;
            let estimate = digest(&y.words)?;
            for rows in [native, candidate] {
                let row = rows.get(i).ok_or("missing channel")?;
                if row.id != pair.id
                    || row.channel != channel
                    || row.samples != samples
                    || row.reference_sha256 != reference
                    || row.estimate_sha256 != estimate
                {
                    return Err("control identity, order or samples");
                }
            }
            i += 1;
        }
    }
    if i != native.len() {
        return Err("unexpected channels");
    }
    Ok(())
}

fn score_digest(rows: &[Row]) -> Check<String> {
    let mut observations = Vec::with_capacity(rows.len());
    for row in rows {
        observations.push((
            &row.id,
            row.channel,
            "scored",
            format!("{:08x}", row.word()?),
        ));
    }
    let payload = (VERSION, INVENTORY, PROFILE, observations);
    Ok(sha(
        &serde_json::to_vec(&payload).map_err(|_| "score encoding")?
    ))
}

fn recount(native: &[Row], candidate: &[Row], pin: &str) -> Check<Comparison> {
    if native.len() != candidate.len() {
        return Err("control coverage");
    }
    if score_digest(native)? != pin {
        return Err("native score digest");
    }
    let digest = score_digest(candidate)?;
    let mut changes = Vec::new();
    for (a, b) in native.iter().zip(candidate) {
        let (x, y) = (a.word()?, b.word()?);
        if x != y {
            changes.push(Difference {
                id: a.id.clone(),
                channel: a.channel,
                native_word: format!("{x:08x}"),
                candidate_word: format!("{y:08x}"),
                absolute_error: (f64::from(f32::from_bits(x)) - f64::from(f32::from_bits(y))).abs(),
            });
        }
    }
    Ok(Comparison {
        target_profile: PROFILE.into(),
        target_score_sha256: pin.into(),
        exact_digest_match: digest == pin,
        candidate_score_sha256: digest,
        channel_differences: changes,
    })
}

fn run() -> Check<(Value, bool)> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [native, repeat, candidate] = args.as_slice() else {
        return Err("usage: controls NATIVE REPEAT CANDIDATE");
    };
    let raw = fs::read(native).map_err(|_| "missing native rows")?;
    let native: Native = serde_json::from_slice(&raw).map_err(|_| "native format")?;
    let receipt = fs::read(repeat).map_err(|_| "missing repeatability receipt")?;
    let repeat: Repeat = serde_json::from_slice(&receipt).map_err(|_| "repeatability format")?;
    check_native(&raw, &native, &repeat)?;
    let data = fs::read(candidate).map_err(|_| "missing candidate rows")?;
    let cpu: Candidate = serde_json::from_slice(&data).map_err(|_| "candidate format")?;
    if cpu.schema != "torch-cpu-controls-v1"
        || cpu.inventory_sha256 != INVENTORY
        || cpu.sample_rate != 48000
        || cpu.dtype != "f32le"
        || (cpu.pairs, cpu.channels, cpu.benchmark_pairs) != (129, 154, 0)
        || cpu.environment.machine != "x86_64"
        || cpu.environment.threads != 1
        || cpu.environment.python != "3.13.18"
        || cpu.environment.torch != "2.14.1+cpu"
    {
        return Err("candidate profile or coverage");
    }
    let google = &native.profiles.google_latest.rows;
    check_inputs(google, &cpu.rows)?;
    let actual = recount(google, &cpu.rows, GOOGLE)?;
    Ok(report(&actual, &cpu.comparison, &receipt, &data))
}

fn report(actual: &Comparison, claim: &Comparison, receipt: &[u8], data: &[u8]) -> (Value, bool) {
    let consistent = actual == claim;
    (
        json!({
            "schema":"control-recount-v1", "profile":PROFILE, "inventory_sha256":INVENTORY,
            "pins_sha256":PINS, "repeat_sha256":sha(receipt), "candidate_sha256":sha(data),
            "native_score_sha256":actual.target_score_sha256, "candidate_score_sha256":actual.candidate_score_sha256,
            "pairs":129, "channels":154, "benchmark_pairs":0,
            "different_channels":actual.channel_differences.len(),
            "first_difference":actual.channel_differences.first(),
            "candidate_report":if consistent { "MATCH" } else { "MISMATCH" },
            "qualification":"UNMEASURED",
        }),
        consistent,
    )
}

fn main() -> ExitCode {
    match run() {
        Ok((report, valid)) => {
            println!("{report}");
            if valid {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Err(reason) => {
            eprintln!("BLOCKED {reason}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_zero_vector_recounts_changes_and_rejects_wrong_claims() {
        // Two sentinel words, never substitute this digest for the hosted observation.
        let rows = |first: f64, last: f64| -> Vec<Row> {
            let inventory: Vec<Value> =
                serde_json::from_str(include_str!("../../fixtures/synthetic/v1.json")).unwrap();
            inventory
                .into_iter()
                .zip([first, last])
                .map(|(mut row, value)| {
                    row.as_object_mut().unwrap().remove("shape");
                    row["channel"] = json!(0);
                    row["samples"] = json!(1);
                    row["distance"] = json!(value);
                    serde_json::from_value(row).unwrap()
                })
                .collect()
        };
        let pin = "1448669172ffaacd900084da78b6e9ac751af5e8ce09d7dfb2fbc66be166e1a5";
        let native = rows(0., -0.);
        let restored = recount(&native, &native, pin).unwrap();
        assert!(restored.exact_digest_match && restored.channel_differences.is_empty());
        let changed = rows(0., 0.);
        let actual = recount(&native, &changed, pin).unwrap();
        assert_eq!(
            actual.candidate_score_sha256,
            "330604bd5387d8577ca6f731599853c139fdf02ee53c751eaf09ac6e86d3b7f3"
        );
        assert_eq!(
            json!(actual.channel_differences),
            json!([{
                "id":"final-1", "channel":0, "native_word":"80000000",
                "candidate_word":"00000000", "absolute_error":0.0
            }])
        );
        let mut false_report = json!(actual);
        for (field, wrong) in [
            ("channel_differences", json!([])),
            ("exact_digest_match", json!(true)),
            ("candidate_score_sha256", json!(pin)),
        ] {
            let right = false_report[field].take();
            false_report[field] = wrong;
            let claim = serde_json::from_value(false_report.clone()).unwrap();
            let (summary, valid) = report(&actual, &claim, &[], &[]);
            assert!(!valid);
            assert_eq!(summary["candidate_report"], "MISMATCH");
            assert_eq!(summary["first_difference"]["id"], "final-1");
            false_report[field] = right;
        }
        let claim = serde_json::from_value(false_report).unwrap();
        let (summary, valid) = report(&actual, &claim, &[], &[]);
        assert!(valid);
        assert_eq!(summary["candidate_report"], "MATCH");
        assert!(recount(&changed, &native, pin).is_err());
        let both = recount(&native, &rows(f64::from(f32::from_bits(1)), 0.), pin).unwrap();
        assert_eq!(both.channel_differences.len(), 2);
        assert_eq!(both.channel_differences[0].id, "first-1");
        assert_eq!(both.channel_differences[0].candidate_word, "00000001");
        for bad in [1e100, 1.0 + 2f64.powi(-24)] {
            assert!(recount(&native, &rows(0., bad), pin).is_err());
        }
        assert!(recount(&native, &rows(0., -0.), pin).unwrap() == restored);
    }
}
