//! Recount supplied-drive CPU words against the local native filter trace.
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{env, fs, path::Path, process::ExitCode};
use verifyzimtohrli::hex::to_hex;
use verifyzimtohrli::json::parse_record;

type Check<T> = Result<T, &'static str>;
type Bands = Vec<String>;
const OBSERVER: &str = "fa466afee97cf190ce481e48ef55f4664c1c687f97f8b82d6c9f329ea6d71d9c";
const PASS: &str = "PASS: CPU resonator, 5 cases x 565 samples x 7 operands x 2 schedules";
const CASES: [(&str, usize, f32); 5] = [
    ("silence", 0, 0.0),
    ("leading", 0, 1.0),
    ("delayed", 31, 1.0),
    ("negative", 31, -0.25),
    ("final", 564, 1.0),
];

#[derive(Deserialize)]
struct Smoke {
    schema: String,
    filter_sha256: String,
    build: Build,
}

#[derive(Deserialize)]
struct Build {
    google_dispatch: String,
}

#[derive(Deserialize)]
struct Trace {
    schema: String,
    profile: String,
    revision: String,
    rate: usize,
    compiler: String,
    cxxflags: String,
    source_sha256: String,
    header_sha256: String,
    adapter_sha256: String,
    probe_sha256: String,
    instrumented_sha256: String,
    cases: [Native; 5],
}

#[derive(Deserialize)]
struct Native {
    id: String,
    input_sha256: String,
    observed_energy: [Bands; 2],
    derived_energy: [Bands; 2],
    observed_carry: Bands,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Export {
    schema: String,
    filter_sha256: String,
    cases: [Candidate; 5],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Candidate {
    id: String,
    frames: [Bands; 2],
    carry: Bands,
}

#[derive(Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Summary {
    frames: usize,
    frames_different: usize,
    frames_max_abs: f64,
    carry: usize,
    carry_different: usize,
    carry_max_abs: f64,
}

fn sha(bytes: &[u8]) -> String {
    to_hex(Sha256::digest(bytes))
}

fn read(path: impl AsRef<Path>) -> Check<Vec<u8>> {
    fs::read(path).map_err(|_| "unreadable energy input")
}

fn native(stage: &Path, candidate: &Export) -> Check<Trace> {
    let raw = read(stage.join("v07-v08.json"))?;
    let smoke: Smoke = parse_record(&read(stage.join("smoke.json"))?)
        .map_err(|_| "native smoke format")?;
    let trace: Trace = parse_record(&raw).map_err(|_| "filter trace format")?;
    let provenance: Value = serde_json::from_str(include_str!("../../provenance/source.json"))
        .map_err(|_| "source inventory")?;
    let google = &provenance["google"];
    if smoke.schema != "native-smoke-v1"
        || smoke.build.google_dispatch != "Highway static SSE2"
        || smoke.filter_sha256 != sha(&raw)
        || candidate.filter_sha256 != smoke.filter_sha256
        || trace.schema != "filter-drive/1"
        || trace.profile != "google_latest"
        || google["revision"] != trace.revision
        || trace.rate != 48000
        || trace.compiler != "14.2.0"
        || trace.cxxflags != "-O3 -march=x86-64 -ffp-contract=off -DHWY_COMPILE_ONLY_STATIC"
        || trace.instrumented_sha256 != OBSERVER
        || trace.probe_sha256 != sha(include_bytes!("../../fixtures/filter/native.cc"))
        || trace.adapter_sha256 != sha(include_bytes!("../../fixtures/filter/trace.py"))
    {
        return Err("filter provenance");
    }
    for (path, digest) in [
        ("cpp/zimt/zimtohrli.cc", &trace.source_sha256),
        ("cpp/zimt/zimtohrli.h", &trace.header_sha256),
    ] {
        if google["files"][path] != digest.as_str()
            || sha(&read(stage.join("source").join(path))?) != *digest
        {
            return Err("native source");
        }
    }
    Ok(trace)
}

fn word(s: &str) -> Check<f32> {
    if s.len() != 8 || !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err("energy word format");
    }
    let value = f32::from_bits(u32::from_str_radix(s, 16).map_err(|_| "energy word format")?);
    if !value.is_finite() || value < 0.0 {
        return Err("energy domain");
    }
    Ok(value)
}

#[derive(Default)]
struct Counts {
    total: usize,
    different: usize,
    max_abs: f64,
}

impl Counts {
    fn compare(&mut self, native: &Bands, torch: &Bands) -> Check<()> {
        if native.len() != 128 || torch.len() != 128 {
            return Err("energy band count");
        }
        for (a, b) in native.iter().zip(torch) {
            let (x, y) = (word(a)?, word(b)?);
            self.total += 1;
            self.different += usize::from(x.to_bits() != y.to_bits());
            self.max_abs = self.max_abs.max((f64::from(x) - f64::from(y)).abs());
        }
        Ok(())
    }
}

fn recount(trace: &Trace, candidate: &Export) -> Check<Summary> {
    let (mut frames, mut carry) = (Counts::default(), Counts::default());
    let paired = trace.cases.iter().zip(&candidate.cases);
    for ((id, index, gain), (a, b)) in CASES.into_iter().zip(paired) {
        let mut input = [0_u8; 565 * 4];
        input[4 * index..4 * index + 4].copy_from_slice(&gain.to_le_bytes());
        if a.id != id || b.id != id || a.input_sha256 != sha(&input) {
            return Err("energy case inventory");
        }
        if a.observed_energy != a.derived_energy {
            return Err("native energy replay");
        }
        for (x, y) in a.observed_energy.iter().zip(&b.frames) {
            frames.compare(x, y)?;
        }
        carry.compare(&a.observed_carry, &b.carry)?;
    }
    Ok(Summary {
        frames: frames.total,
        frames_different: frames.different,
        frames_max_abs: frames.max_abs,
        carry: carry.total,
        carry_different: carry.different,
        carry_max_abs: carry.max_abs,
    })
}

fn run() -> Check<Summary> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [stage, observation, words] = args.as_slice() else {
        return Err("usage: energy STAGE OBSERVATION WORDS");
    };
    let raw = read(words)?;
    let log = fs::read_to_string(observation).map_err(|_| "unreadable probe summary")?;
    let lines: Vec<_> = log.lines().collect();
    let [pass, record, digest] = lines.as_slice() else {
        return Err("probe record count");
    };
    if *pass != PASS || digest.strip_prefix("CPU_ENERGY_SHA256 ") != Some(sha(&raw).as_str()) {
        return Err("probe receipt");
    }
    let data = record.strip_prefix("CPU_FRAME_ENERGY ").ok_or("probe record")?;
    let claim: Summary = parse_record(data.as_bytes()).map_err(|_| "probe summary format")?;
    let candidate: Export = parse_record(&raw).map_err(|_| "energy export format")?;
    if candidate.schema != "torch-supplied-energy-v1" {
        return Err("energy schema");
    }
    let result = recount(&native(Path::new(stage), &candidate)?, &candidate)?;
    if result != claim {
        return Err("energy recount disagrees");
    }
    Ok(result)
}

fn main() -> ExitCode {
    match run() {
        Ok(result) => {
            let report = json!({"status":"MEASURED","qualification":"UNMEASURED","energy":result});
            println!("{report}");
            ExitCode::SUCCESS
        }
        Err(reason) => {
            eprintln!("BLOCKED {reason}");
            ExitCode::from(2)
        }
    }
}

#[test]
fn signed_zero_and_last_band_survive_the_recount() {
    let baseline = vec!["00000000".to_string(); 128];
    let mut other = baseline.clone();
    other[0] = "80000000".into();
    other[127] = "00000001".into();
    let mut counts = Counts::default();
    counts.compare(&baseline, &other).unwrap();
    assert_eq!((counts.total, counts.different), (128, 2));
    assert_eq!(counts.max_abs, f64::from(f32::from_bits(1)));
    for bad in ["", "+0000000", "3F800000", "7f800000", "7fc00001", "80000001"] {
        assert!(word(bad).is_err());
    }
    other.pop();
    assert!(Counts::default().compare(&baseline, &other).is_err());
    assert!(Counts::default().compare(&other, &baseline).is_err());
}
