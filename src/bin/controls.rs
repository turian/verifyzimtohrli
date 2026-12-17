//! Independent recount of public synthetic-v1 Google and Torch channel scores.
#![forbid(unsafe_code)]

use serde::de::{Error, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Number, Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, env, fs, path::Path, process::ExitCode};
use verifyzimtohrli::{
    json::{UniqueValue, deserialize_unique_value, parse_unique_value},
    odaq::valid_distance,
    synthetic,
};

const INVENTORY: &str = "bfb6fba02f9cb89e24056236aeb1bb56ff3b5e3b26c291d0da29339f16042bee";
const PINS: &str = "7f12c0fd3b9bf14eaaae0ff978efc3b729d3a170fb9456ca1970e4314c42cc9e";
// https://github.com/turian/verifyzimtohrli/issues/18#issuecomment-7727507983
const GOOGLE: &str = "570a4b78aec9c0845194a13c75705f237cf953e69531d3c2b7e9f1d15e0974be";
// Compact sorted module_sha256 map for the pinned Torch revision. See docs/controls.md.
const MODULES: &str = "058f1813edfe5716ac368c0f132490ffdb80a4b28bf8f4a94b7c3e516019b2b8";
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
    #[serde(deserialize_with = "deserialize_unique_value")]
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
    #[serde(deserialize_with = "deserialize_unique_value")]
    cross_run: Value,
    profiles: Google<UniqueValue>,
    #[serde(deserialize_with = "deserialize_unique_value")]
    first_difference: Value,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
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

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Environment {
    machine: String,
    threads: usize,
    python: String,
    torch: String,
    cpu_dispatch: String,
    #[serde(deserialize_with = "unique_modules")]
    module_sha256: BTreeMap<String, String>,
}

// A plain BTreeMap would silently retain the last value for a repeated name.
fn unique_modules<'de, D: Deserializer<'de>>(d: D) -> Result<BTreeMap<String, String>, D::Error> {
    struct Modules;
    impl<'de> Visitor<'de> for Modules {
        type Value = BTreeMap<String, String>;

        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a unique hash for each installed module")
        }

        fn visit_map<M: MapAccess<'de>>(self, mut input: M) -> Result<Self::Value, M::Error> {
            let mut modules = BTreeMap::new();
            while let Some((key, value)) = input.next_entry()? {
                if modules.insert(key, value).is_some() {
                    return Err(M::Error::custom("duplicate module"));
                }
            }
            Ok(modules)
        }
    }
    d.deserialize_map(Modules)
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
    fn word(&self, google: bool) -> Check<u32> {
        let x = self.distance.as_f64().ok_or("invalid distance")?;
        if !self.distance.is_f64() || !valid_distance(x, google) {
            return Err("invalid distance");
        }
        Ok((x as f32).to_bits())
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
        || native.build.inputs != parse_unique_value(pins).map_err(|_| "build pins")?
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
        || repeat.profiles.google_latest.0
            != json!({
                "scored":154, "unsupported":0, "changed":0, "max_abs":0, "max_ulp":0,
                "score_sha256":GOOGLE,
            })
    {
        return Err("native repeatability receipt");
    }
    Ok(())
}

fn inventory_bytes() -> Check<&'static [u8]> {
    let raw = include_bytes!("../../fixtures/synthetic/v1.json");
    if sha(raw) != INVENTORY {
        return Err("inventory digest");
    }
    Ok(raw)
}

fn check_inputs(runs: &[&[Row]]) -> Check<()> {
    inventory_bytes()?;
    if runs.iter().any(|rows| rows.len() != 154) {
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
            for rows in runs {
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
    if i != 154 {
        return Err("unexpected channels");
    }
    Ok(())
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct BatchOrder {
    schema: String,
    inventory_sha256: String,
    candidate_score_sha256: String,
    calls: Vec<BatchCall>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct BatchCall {
    shape: [usize; 3],
    indices: Vec<usize>,
}

fn check_order(raw: &[u8], score: &str) -> Check<()> {
    let malformed = "batch order format";
    let order: BatchOrder = serde_json::from_slice(raw).map_err(|_| malformed)?;
    // Serde also accepts positional arrays for structs. Require named JSON
    // objects after the typed parser has rejected duplicate or unknown keys.
    if parse_unique_value(raw).map_err(|_| malformed)?
        != serde_json::to_value(&order).map_err(|_| malformed)?
    {
        return Err(malformed);
    }
    if order.schema != "torch-cpu-batch-order-v1"
        || order.inventory_sha256 != INVENTORY
        || order.candidate_score_sha256 != score
    {
        return Err("batch order identity");
    }
    // Group only the frozen inventory. A later occurrence of a shape
    // belongs to its original group, even if other shapes intervened.
    #[derive(Deserialize)]
    struct Pair {
        shape: [usize; 2],
    }
    let pairs: Vec<Pair> =
        serde_json::from_slice(inventory_bytes()?).map_err(|_| "inventory format")?;
    let mut groups = BTreeMap::new();
    for (index, pair) in pairs.iter().enumerate() {
        groups.entry(pair.shape).or_insert_with(Vec::new).push(index);
    }
    if pairs.len() != 129 || groups.len() != 20 || order.calls.len() != groups.len() {
        return Err("batch order coverage");
    }
    let mut groups: Vec<_> = groups.into_iter().collect();
    groups.sort_unstable_by_key(|(_, indices)| indices[0]);
    for (([channels, samples], mut indices), call) in groups.into_iter().zip(order.calls) {
        indices.rotate_left(1);
        if call.shape != [indices.len(), channels, samples] || call.indices != indices {
            return Err("batch shape or permutation");
        }
    }
    Ok(())
}

fn check_batches(candidate: &Path, sidecar: &Path) -> Check<Value> {
    for path in [candidate, sidecar] {
        if !fs::symlink_metadata(path).is_ok_and(|info| info.is_file()) {
            return Err("expected regular batch receipts");
        }
    }
    let (cpu, data) = read_candidate(candidate)?;
    let raw = fs::read(sidecar).map_err(|_| "unreadable batch order")?;
    let score = score_digest(&cpu.rows, false)?;
    if cpu.comparison.candidate_score_sha256 != score {
        return Err("batch score digest");
    }
    check_order(&raw, &score)?;
    check_inputs(&[&cpu.rows])?;
    Ok(json!({
        "batch_order":"MATCH", "calls":20, "pairs":cpu.pairs, "channels":cpu.rows.len(),
        "inventory_sha256":INVENTORY, "candidate_sha256":sha(&data), "batch_order_sha256":sha(&raw),
        "candidate_score_sha256":score, "qualification":"UNMEASURED",
    }))
}

fn score_digest(rows: &[Row], google: bool) -> Check<String> {
    let mut observations = Vec::with_capacity(rows.len());
    for row in rows {
        observations.push((
            &row.id,
            row.channel,
            "scored",
            format!("{:08x}", row.word(google)?),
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
    if score_digest(native, true)? != pin {
        return Err("native score digest");
    }
    let digest = score_digest(candidate, false)?;
    let mut changes = Vec::new();
    for (a, b) in native.iter().zip(candidate) {
        let (x, y) = (a.word(true)?, b.word(false)?);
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

fn check_modules(modules: &BTreeMap<String, String>) -> Check<()> {
    let encoded = serde_json::to_vec(modules).map_err(|_| "module encoding")?;
    if sha(&encoded) != MODULES {
        return Err("installed module hashes");
    }
    Ok(())
}

fn check_installed(dir: &Path) -> Check<()> {
    let unreadable = "installed module files";
    // Strip a final separator or /. before inspecting the package root itself.
    let dir = dir.components().as_path();
    if !fs::symlink_metadata(dir).map_err(|_| unreadable)?.is_dir() {
        return Err(unreadable);
    }
    let mut modules = BTreeMap::new();
    for entry in fs::read_dir(dir).map_err(|_| unreadable)? {
        let entry = entry.map_err(|_| unreadable)?;
        let name = entry.file_name().into_string().map_err(|_| unreadable)?;
        // This pinned package is flat and source-only. Even with -B, Python
        // can load existing bytecode or an extension instead of a checked module.
        if !name.ends_with(".py") || !entry.file_type().map_err(|_| unreadable)?.is_file() {
            return Err(unreadable);
        }
        modules.insert(name, sha(&fs::read(entry.path()).map_err(|_| unreadable)?));
    }
    check_modules(&modules)
}

fn read_candidate(path: &Path) -> Check<(Candidate, Vec<u8>)> {
    let data = fs::read(path).map_err(|_| "missing candidate rows")?;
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
        || !matches!(
            cpu.environment.cpu_dispatch.as_str(),
            "NO AVX" | "DEFAULT" | "AVX" | "AVX2" | "AVX512"
        )
    {
        return Err("candidate profile or coverage");
    }
    check_modules(&cpu.environment.module_sha256)?;
    Ok((cpu, data))
}

// The isolated probe may report numeric summaries. Keep its private witness
// and all other child output out of public logs.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Energy {
    frames: usize,
    frames_different: usize,
    frames_max_abs: f64,
    carry: usize,
    carry_different: usize,
    carry_max_abs: f64,
}

fn energy_report(raw: &str) -> Check<Value> {
    let mut records = raw
        .lines()
        .filter_map(|line| line.strip_prefix("CPU_FRAME_ENERGY "));
    let line = records.next().ok_or("missing energy observation")?;
    let record: Energy = serde_json::from_str(line).map_err(|_| "energy format")?;
    if records.next().is_some() || (record.frames, record.carry) != (1280, 640) {
        return Err("energy coverage");
    }
    for (total, different, maximum) in [
        (record.frames, record.frames_different, record.frames_max_abs),
        (record.carry, record.carry_different, record.carry_max_abs),
    ] {
        // Signed zero can change the word while leaving the absolute gap zero.
        if different > total
            || !maximum.is_finite()
            || !(0.0..=f64::from(f32::MAX)).contains(&maximum)
            || (different == 0 && maximum != 0.0)
        {
            return Err("energy summary");
        }
    }
    Ok(json!({"status":"MEASURED","qualification":"UNMEASURED","energy":record}))
}

// The independently retained receipt digest pins the complete session, including
// the build manifest. A candidate cannot nominate its own verifier or wheel.
fn replay(root: &Path, verifier: &str, wheel: &str, pin: &str) -> Check<(Value, bool)> {
    let read = |name: &str| {
        let path = root.join(name);
        if !fs::symlink_metadata(&path).is_ok_and(|m| m.is_file()) {
            return Err("missing regular CPU evidence");
        }
        fs::read(path).map_err(|_| "unreadable CPU evidence")
    };
    let raw = read("candidate-wheel-replay.json")?;
    if sha(&raw) != pin {
        return Err("CPU receipt digest");
    }
    let session: Value = parse_unique_value(&raw).map_err(|_| "CPU receipt format")?;
    let archive: Value =
        parse_unique_value(&read("match.json")?).map_err(|_| "archive identity format")?;
    let hex = |v: &Value, size: usize| v.as_str().is_some_and(|s| {
        s.len() == size && s.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    });
    if session["archive"] != archive
        || archive["schema"] != "candidate-identity-v1"
        || archive["identity"] != "MATCH"
        || archive["qualification"] != "UNMEASURED"
        || archive["source_modules_checked"] != 11
        || !hex(&archive["commit"], 40)
        || !["manifest_sha256", "uv_lock_sha256", "wheel_sha256", "sdist_sha256"]
            .iter().all(|&key| hex(&archive[key], 64))
        || archive["wheel_sha256"] != wheel
        || archive["sdist_sha256"] == wheel
    {
        return Err("CPU wheel identity");
    }
    let positive = |v: &Value| v.as_str().is_some_and(|s| {
        s.bytes().all(|b| b.is_ascii_digit()) && s.parse::<u64>().is_ok_and(|n| n > 0)
    });
    if session["schema"] != "installed-wheel-replay-v1"
        || session["qualification"] != "UNMEASURED"
        || session["verifier"] != verifier || !hex(&session["verifier"], 40)
        || !positive(&session["run_id"]) || !positive(&session["attempt"])
        || session["runner_os"] != "Linux" || session["device"] != "cpu"
        || session["module"] != "torchzimtohrli/__init__.py"
        || session["origin"] != "verified-local-wheel"
        || session["inventory_sha256"] != INVENTORY || session["benchmark_pairs"] != 0
    {
        return Err("CPU replay context");
    }

    let first = root.join("candidate-controls-first.json");
    let second = root.join("candidate-controls-second.json");
    let batched = root.join("candidate-controls-batched.json");
    let order = root.join("candidate-controls-batched.json.batch-order.json");
    let native = root.join("zimt/fixtures.json");
    let repeat = root.join("zimt/repeat.json");
    let (native, receipt) = read_native(&native, &repeat)?;
    check_distinct(&first, &second)?;
    check_distinct(&first, &batched)?;
    check_distinct(&second, &batched)?;
    let (scalar, same) = compare_with_native(&native, &receipt, &first, &second)?;
    let (batch, permuted) = compare_with_native(&native, &receipt, &first, &batched)?;
    let sidecar = check_batches(&batched, &order)?;
    if session["receipts_sha256"] != json!({
        "first":scalar["candidate_sha256"],
        "second":scalar["candidate_repeat"]["candidate_sha256"],
        "batched":batch["candidate_repeat"]["candidate_sha256"],
        "batch_order":sidecar["batch_order_sha256"],
    }) {
        return Err("CPU replay file digests");
    }
    let (cpu, _) = read_candidate(&first)?;
    if session["environment"] != json!(cpu.environment) {
        return Err("CPU replay environment");
    }
    Ok((json!({
        "cpu_controls": if same && permuted { "MATCH" } else { "FAIL" },
        "qualification":"UNMEASURED", "benchmark_pairs":0, "verifier":verifier,
        "wheel_sha256":wheel, "manifest_sha256":archive["manifest_sha256"],
        "receipt_sha256":pin, "run_id":session["run_id"], "attempt":session["attempt"],
        "scalar":scalar, "permuted":batch,
    }), same && permuted))
}

fn run() -> Check<(Value, bool)> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if let [mode, dir] = args.as_slice()
        && mode == "check-installed"
    {
        check_installed(Path::new(dir))?;
        return Ok((json!({"installed_modules_sha256": MODULES}), true));
    }
    if let [mode, path] = args.as_slice()
        && mode == "check-energy"
    {
        let raw = fs::read_to_string(path).map_err(|_| "unreadable energy observation")?;
        return Ok((energy_report(&raw)?, true));
    }
    if let [mode, candidate, sidecar] = args.as_slice()
        && mode == "check-batches"
    {
        return Ok((check_batches(Path::new(candidate), Path::new(sidecar))?, true));
    }
    if let [mode, root, verifier, wheel, pin] = args.as_slice()
        && mode == "check-replay"
    {
        return replay(Path::new(root), verifier.to_str().ok_or("verifier")?,
            wheel.to_str().ok_or("wheel")?, pin.to_str().ok_or("receipt")?);
    }
    let [native, repeat, first, second] = args.as_slice() else {
        return Err("usage: controls NATIVE REPEAT CANDIDATE_FIRST CANDIDATE_SECOND");
    };
    compare_files(Path::new(native), Path::new(repeat), Path::new(first), Path::new(second))
}

fn regular_candidate(path: &Path) -> Check<fs::Metadata> {
    fs::symlink_metadata(path)
        .ok()
        .filter(|info| info.is_file())
        .ok_or("expected regular candidate receipts")
}

fn check_distinct(first: &Path, second: &Path) -> Check<()> {
    let left = regular_candidate(first)?;
    let right = regular_candidate(second)?;
    #[cfg(unix)]
    let same = {
        use std::os::unix::fs::MetadataExt;
        (left.dev(), left.ino()) == (right.dev(), right.ino())
    };
    #[cfg(not(unix))]
    let same = {
        let _ = (left, right);
        first == second
    };
    if same {
        return Err("expected two candidate receipts");
    }
    Ok(())
}

fn read_native(native: &Path, repeat: &Path) -> Check<(Native, Vec<u8>)> {
    let raw = fs::read(native).map_err(|_| "missing native rows")?;
    parse_unique_value(&raw).map_err(|_| "native format")?;
    let native: Native = serde_json::from_slice(&raw).map_err(|_| "native format")?;
    let receipt = fs::read(repeat).map_err(|_| "missing repeatability receipt")?;
    parse_unique_value(&receipt).map_err(|_| "repeatability format")?;
    let repeat: Repeat = serde_json::from_slice(&receipt).map_err(|_| "repeatability format")?;
    check_native(&raw, &native, &repeat)?;
    Ok((native, receipt))
}

fn compare_with_native(
    native: &Native,
    receipt: &[u8],
    first: &Path,
    second: &Path,
) -> Check<(Value, bool)> {
    check_distinct(first, second)?;
    let (a, first_bytes) = read_candidate(first)?;
    let (b, second_bytes) = read_candidate(second)?;
    if a.environment.cpu_dispatch != b.environment.cpu_dispatch {
        return Err("candidate dispatch changed");
    }
    let google = &native.profiles.google_latest.rows;
    check_inputs(&[google, &a.rows, &b.rows])?;
    let first_actual = recount(google, &a.rows, GOOGLE)?;
    let second_actual = recount(google, &b.rows, GOOGLE)?;
    let (mut summary, valid) = report(&first_actual, &a.comparison, receipt, &first_bytes);
    summary["cpu_dispatch"] = json!(a.environment.cpu_dispatch);
    let (repeat, repeated) = compare_runs(
        &a.rows,
        &b.rows,
        &second_actual,
        &b.comparison,
        &second_bytes,
    )?;
    summary["candidate_repeat"] = repeat;
    Ok((summary, valid && repeated))
}

fn compare_files(native: &Path, repeat: &Path, first: &Path, second: &Path) -> Check<(Value, bool)> {
    let (native, receipt) = read_native(native, repeat)?;
    compare_with_native(&native, &receipt, first, second)
}

fn compare_runs(
    first: &[Row],
    second: &[Row],
    actual: &Comparison,
    claim: &Comparison,
    data: &[u8],
) -> Check<(Value, bool)> {
    if first.len() != second.len() {
        return Err("control coverage");
    }
    let mut changed = 0;
    let mut witness = None;
    let (mut max_abs, mut max_abs_at) = (0.0_f64, None);
    let (mut max_ulp, mut max_ulp_at) = (0_u64, None);
    let rank = |bits: u32| {
        let magnitude = i64::from(bits & 0x7fff_ffff);
        if bits >> 31 == 0 {
            magnitude
        } else {
            -magnitude
        }
    };
    for (a, b) in first.iter().zip(second) {
        let (x, y) = (a.word(false)?, b.word(false)?);
        if x != y {
            changed += 1;
            witness.get_or_insert_with(|| {
                json!({
                    "id":a.id, "channel":a.channel,
                    "first_word":format!("{x:08x}"), "second_word":format!("{y:08x}"),
                })
            });
            let abs = (f64::from(f32::from_bits(x)) - f64::from(f32::from_bits(y))).abs();
            let ulp = rank(x).abs_diff(rank(y));
            if abs > max_abs {
                (max_abs, max_abs_at) = (abs, Some((&a.id, a.channel)));
            }
            if ulp > max_ulp {
                (max_ulp, max_ulp_at) = (ulp, Some((&a.id, a.channel)));
            }
        }
    }
    let consistent = actual == claim;
    Ok((
        json!({
            "candidate_sha256":sha(data), "candidate_score_sha256":actual.candidate_score_sha256,
            "candidate_report":if consistent { "MATCH" } else { "MISMATCH" },
            "different_channels":changed, "first_difference":witness,
            "max_abs":max_abs, "max_abs_at":max_abs_at,
            "max_ulp":max_ulp, "max_ulp_at":max_ulp_at,
        }),
        consistent && changed == 0,
    ))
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
    fn energy_coverage_and_redaction() {
        let data = json!({
            "frames":1280, "frames_different":2, "frames_max_abs":0.5,
            "carry":640, "carry_different":1, "carry_max_abs":0.0,
        });
        let line = format!("private detail\nCPU_FRAME_ENERGY {data}\n");
        let report = energy_report(&line).unwrap();
        assert_eq!(report["energy"], data);
        assert!(!report.to_string().contains("private"));
        assert!(energy_report("").is_err());
        assert!(energy_report(&line.repeat(2)).is_err());
        for (field, fault) in [
            ("frames", json!(1279)),
            ("carry_different", json!(641)),
            ("frames_different", json!(0)),
            ("carry_max_abs", json!(-1)),
            ("extra", json!("private")),
        ] {
            let mut wrong = data.clone();
            wrong[field] = fault;
            assert!(energy_report(&format!("CPU_FRAME_ENERGY {wrong}")).is_err());
            assert_eq!(energy_report(&line).unwrap(), report);
        }
    }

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
        // Two individually truthful reports still fail if their words differ.
        let (repeat, valid) = compare_runs(&native, &changed, &actual, &actual, &[]).unwrap();
        assert!(!valid);
        assert_eq!(repeat["candidate_report"], "MATCH");
        assert_eq!(repeat["different_channels"], 1);
        assert_eq!(
            repeat["first_difference"],
            json!({
                "id":"final-1", "channel":0, "first_word":"80000000", "second_word":"00000000"
            })
        );
        assert_eq!(repeat["max_abs"], 0.0);
        assert_eq!(repeat["max_ulp"], 0);
        assert!(repeat["max_abs_at"].is_null() && repeat["max_ulp_at"].is_null());
        // Grafting the first report onto a repeat cannot certify a false claim.
        let (graft, valid) = compare_runs(&changed, &changed, &actual, &restored, &[]).unwrap();
        assert!(!valid);
        assert_eq!(graft["candidate_report"], "MISMATCH");
        assert_eq!(graft["different_channels"], 0);
        let (same, valid) = compare_runs(&changed, &changed, &actual, &actual, &[]).unwrap();
        assert!(valid);
        assert!(same["first_difference"].is_null());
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
        for (pointer, wrong) in [
            // Flipping a zero sign preserves the claimed absolute error.
            ("/channel_differences/0/candidate_word", json!("80000000")),
            ("/channel_differences", json!([])),
            ("/exact_digest_match", json!(true)),
            ("/candidate_score_sha256", json!(pin)),
        ] {
            let right = std::mem::replace(false_report.pointer_mut(pointer).unwrap(), wrong);
            let claim = serde_json::from_value(false_report.clone()).unwrap();
            let (summary, valid) = report(&actual, &claim, &[], &[]);
            assert!(!valid);
            assert_eq!(summary["candidate_report"], "MISMATCH");
            assert_eq!(summary["first_difference"]["id"], "final-1");
            assert_eq!(summary["first_difference"]["candidate_word"], "00000000");
            *false_report.pointer_mut(pointer).unwrap() = right;
        }
        let claim = serde_json::from_value(false_report).unwrap();
        let (summary, valid) = report(&actual, &claim, &[], &[]);
        assert!(valid);
        assert_eq!(summary["candidate_report"], "MATCH");
        assert!(recount(&changed, &native, pin).is_err());
        let adjacent = rows(f64::from(f32::from_bits(1)), 0.);
        let both = recount(&native, &adjacent, pin).unwrap();
        let (repeat, valid) = compare_runs(&native, &adjacent, &both, &both, &[]).unwrap();
        assert!(!valid);
        assert_eq!(repeat["different_channels"], 2);
        assert_eq!(repeat["first_difference"]["id"], "first-1");
        assert_eq!(repeat["max_abs"], f64::from(f32::from_bits(1)));
        assert_eq!(repeat["max_ulp"], 1);
        assert_eq!(repeat["max_abs_at"], json!(["first-1", 0]));
        assert_eq!(repeat["max_ulp_at"], json!(["first-1", 0]));
        assert_eq!(both.channel_differences.len(), 2);
        assert_eq!(both.channel_differences[0].id, "first-1");
        assert_eq!(both.channel_differences[0].candidate_word, "00000001");
        let off_grid = rows(2f64.powi(-25), 1.0);
        assert!(recount(&native, &off_grid, pin).is_ok());
        assert_eq!(
            recount(&off_grid, &native, pin).err(),
            Some("invalid distance")
        );
        for bad in [-0.25, f64::from(1.0_f32.next_up()), 1e100, 1.0 + 2f64.powi(-24)] {
            assert!(recount(&native, &rows(0., bad), pin).is_err());
        }
        assert!(recount(&native, &rows(0., -0.), pin).unwrap() == restored);
    }

    #[test]
    fn native_and_repeat_structs_reject_repeated_keys_in_value_fields() {
        let base_repeat = json!({
            "schema": "native-repeat-v1",
            "result": "PASS",
            "pins_sha256": PINS,
            "inventory_sha256": INVENTORY,
            "receipt_sha256": ["a", "b"],
            "score_version": VERSION,
            "baseline_revision": "217f45e2ec3a92c26873258f1630d1dab09da94d",
            "cross_run": {"status": "MATCH", "changed_profiles": []},
            "profiles": {"google_latest": {"scored": 154, "unsupported": 0}},
            "first_difference": null,
        })
        .to_string();
        assert!(serde_json::from_str::<Repeat>(&base_repeat).is_ok());
        for (old, new) in [
            (r#""cross_run":{"#, r#""cross_run":{"status":"MISMATCH","#),
            (r#""scored":154"#, r#""scored":0,"scored":154"#),
            (
                r#""first_difference":null"#,
                r#""first_difference":{"a":1,"a":2}"#,
            ),
        ] {
            let mutated = base_repeat.replacen(old, new, 1);
            assert_ne!(mutated, base_repeat);
            assert!(serde_json::from_str::<Repeat>(&mutated).is_err(), "{new}");
        }

        let base_native = json!({
            "schema": "native-smoke-v1",
            "sample_rate": 48000,
            "dtype": "f32le",
            "build": {
                "inputs": {"cxxflags": "-O3", "downloads": {"google": {"sha256": "abc"}}},
                "google_dispatch": "Highway static SSE2",
            },
            "profiles": {"google_latest": {"exit_status": 0, "rows": []}},
        })
        .to_string();
        assert!(serde_json::from_str::<Native>(&base_native).is_ok());
        for (old, new) in [
            (r#""cxxflags":"-O3""#, r#""cxxflags":"bad","cxxflags":"-O3""#),
            (r#""sha256":"abc""#, r#""sha256":"bad","sha256":"abc""#),
        ] {
            let mutated = base_native.replacen(old, new, 1);
            assert_ne!(mutated, base_native);
            assert!(serde_json::from_str::<Native>(&mutated).is_err(), "{new}");
        }
    }
}
