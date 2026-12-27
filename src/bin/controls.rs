//! Independent recount of public synthetic-v1 Google and Torch channel scores.
#![forbid(unsafe_code)]

use serde::de::{Error, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Number, Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, env, fs, path::Path, process::ExitCode, sync::OnceLock};
use verifyzimtohrli::{
    json::{UniqueValue, deserialize_unique_value, parse_record, parse_unique_value},
    odaq::valid_distance,
    releases::{PINNED_RELEASES, PinnedRelease},
    synthetic,
};

const INVENTORY: &str = "bfb6fba02f9cb89e24056236aeb1bb56ff3b5e3b26c291d0da29339f16042bee";
const PINS: &str = "7f12c0fd3b9bf14eaaae0ff978efc3b729d3a170fb9456ca1970e4314c42cc9e";
// https://github.com/turian/verifyzimtohrli/issues/18#issuecomment-7727507983
/// Functions take this as a `google_pin` argument only so that tests can score
/// dummy words. `run` always passes this constant.
const GOOGLE: &str = "570a4b78aec9c0845194a13c75705f237cf953e69531d3c2b7e9f1d15e0974be";
const PACKAGE_MODULES: [&str; 11] = [
    "__init__.py",
    "_alignment.py",
    "_api.py",
    "_cuda_fused.py",
    "_filterbank.py",
    "_inputs.py",
    "_nsim.py",
    "_perceptual.py",
    "_resonator.py",
    "functional.py",
    "metric.py",
];
const PY_TYPED: &str = "py.typed";
const PROFILE: &str = "google_latest";
const VERSION: &str = "synthetic-scores-v1";
type Check<T> = Result<T, &'static str>;

fn sha(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn hex_lower(s: &str, size: usize) -> bool {
    s.len() == size
        && s.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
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

#[derive(Deserialize, Serialize)]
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

fn check_native(raw: &[u8], native: &Native, repeat: &Repeat, google_pin: &str) -> Check<()> {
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
                "score_sha256":google_pin,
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

type ExpectedChannel = (String, usize, usize, String, String);

fn expected_channels() -> Check<&'static [ExpectedChannel]> {
    static EXPECTED: OnceLock<Check<Vec<ExpectedChannel>>> = OnceLock::new();
    EXPECTED
        .get_or_init(|| {
            inventory_bytes()?;
            let pairs = synthetic::generate().map_err(|_| "cannot regenerate controls")?;
            synthetic::validate(&pairs).map_err(|_| "frozen controls changed")?;
            let mut out = Vec::with_capacity(154);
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
                    out.push((
                        pair.id.clone(),
                        channel,
                        samples,
                        digest(&x.words)?,
                        digest(&y.words)?,
                    ));
                }
            }
            if out.len() != 154 {
                return Err("unexpected channels");
            }
            Ok(out)
        })
        .as_deref()
        .map_err(|&e| e)
}

fn check_inputs(runs: &[&[Row]]) -> Check<()> {
    if runs.iter().any(|rows| rows.len() != 154) {
        return Err("control coverage");
    }
    let expected = expected_channels()?;
    for (i, (id, channel, samples, reference, estimate)) in expected.iter().enumerate() {
        for rows in runs {
            let row = rows.get(i).ok_or("missing channel")?;
            if row.id != *id
                || row.channel != *channel
                || row.samples != *samples
                || row.reference_sha256 != *reference
                || row.estimate_sha256 != *estimate
            {
                return Err("control identity, order or samples");
            }
        }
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

#[derive(Deserialize)]
struct Pair {
    id: String,
    shape: [usize; 2],
}

fn inventory() -> Check<Vec<Pair>> {
    serde_json::from_slice(inventory_bytes()?).map_err(|_| "inventory format")
}

// Group only the frozen inventory. A later occurrence of a shape
// belongs to its original group, even if other shapes intervened.
fn rotated_groups(pairs: &[Pair]) -> Vec<([usize; 2], Vec<usize>)> {
    let mut groups = BTreeMap::new();
    for (index, pair) in pairs.iter().enumerate() {
        groups
            .entry(pair.shape)
            .or_insert_with(Vec::new)
            .push(index);
    }
    let mut groups: Vec<_> = groups.into_iter().collect();
    groups.sort_unstable_by_key(|(_, indices)| indices[0]);
    for (_, indices) in &mut groups {
        indices.rotate_left(1);
    }
    groups
}

// The verifier chooses every call. The candidate sees names, waveforms and this order.
fn call_plan(pairs: &[Pair], batched: bool) -> Vec<Vec<usize>> {
    if batched {
        return rotated_groups(pairs)
            .into_iter()
            .map(|(_, indices)| indices)
            .collect();
    }
    (0..pairs.len()).map(|index| vec![index]).collect()
}

fn recipe(batched: bool) -> Check<Value> {
    let pairs = inventory()?;
    let calls: Vec<Vec<_>> = call_plan(&pairs, batched)
        .into_iter()
        .map(|indices| indices.into_iter().map(|i| &pairs[i].id).collect())
        .collect();
    Ok(json!({"batched": batched, "calls": calls}))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    environment: Environment,
    calls: Vec<ObservedCall>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ObservedCall {
    shape: Vec<usize>,
    output_shape: Vec<usize>,
    reference_sha256: Vec<String>,
    estimate_sha256: Vec<String>,
    distances: Vec<Number>,
}

// Join the candidate's distances to the native rows outside its container.
fn assemble(native: &[Row], raw: &[u8], batched: bool, pin: &str) -> Check<Value> {
    let observed: Observation = parse_record(raw).map_err(|_| "control observation format")?;
    let pairs = inventory()?;
    let plan = call_plan(&pairs, batched);
    if observed.calls.len() != plan.len() {
        return Err("control observation calls");
    }
    let mut channels: Vec<Vec<Row>> = pairs.iter().map(|_| Vec::new()).collect();
    let mut order = Vec::new();
    for (indices, call) in plan.into_iter().zip(observed.calls) {
        let [count, samples] = pairs[indices[0]].shape;
        let mut shape = vec![count, samples];
        if batched {
            shape.insert(0, indices.len());
        }
        let lanes = indices.len() * count;
        if call.shape != shape
            || call.output_shape != shape[..shape.len() - 1]
            || call.reference_sha256.len() != lanes
            || call.estimate_sha256.len() != lanes
            || call.distances.len() != lanes
        {
            return Err("control observation shape");
        }
        let digests = call.reference_sha256.into_iter().zip(call.estimate_sha256);
        for (lane, ((reference_sha256, estimate_sha256), distance)) in
            digests.zip(call.distances).enumerate()
        {
            let index = indices[lane / count];
            channels[index].push(Row {
                id: pairs[index].id.clone(),
                channel: lane % count,
                samples,
                reference_sha256,
                estimate_sha256,
                distance,
            });
        }
        if batched {
            order.push(BatchCall {
                shape: [indices.len(), count, samples],
                indices,
            });
        }
    }
    let rows: Vec<Row> = channels.into_iter().flatten().collect();
    check_inputs(&[&rows])?;
    let comparison = recount(native, &rows, pin)?;
    let order = batched.then(|| BatchOrder {
        schema: "torch-cpu-batch-order-v1".into(),
        inventory_sha256: INVENTORY.into(),
        candidate_score_sha256: comparison.candidate_score_sha256.clone(),
        calls: order,
    });
    Ok(json!({
        "order": order,
        "report": {
            "schema": "torch-cpu-controls-v1", "inventory_sha256": INVENTORY,
            "sample_rate": 48000, "dtype": "f32le", "environment": observed.environment,
            "pairs": pairs.len(), "channels": rows.len(), "benchmark_pairs": 0,
            "rows": rows, "comparison": comparison,
        },
    }))
}

fn batched_mode(mode: &std::ffi::OsStr) -> Check<bool> {
    match mode.to_str() {
        Some("scalar") => Ok(false),
        Some("batched") => Ok(true),
        _ => Err("expected scalar or batched"),
    }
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
    let pairs = inventory()?;
    let groups = rotated_groups(&pairs);
    if (pairs.len(), groups.len()) != (129, 20) || order.calls.len() != groups.len() {
        return Err("batch order coverage");
    }
    for (([channels, samples], indices), call) in groups.into_iter().zip(order.calls) {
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

fn module_map_digest(modules: &BTreeMap<String, String>) -> Check<String> {
    if !modules
        .keys()
        .map(String::as_str)
        .eq(PACKAGE_MODULES.iter().copied())
        || modules.values().any(|digest| !hex_lower(digest, 64))
    {
        return Err("installed module hashes");
    }
    let encoded = serde_json::to_vec(modules).map_err(|_| "module encoding")?;
    Ok(sha(&encoded))
}

fn check_modules_in<'a>(
    modules: &BTreeMap<String, String>,
    releases: &'a [PinnedRelease],
) -> Check<&'a PinnedRelease> {
    let digest = module_map_digest(modules)?;
    releases
        .iter()
        .find(|release| release.modules_sha256 == digest)
        .ok_or("installed module hashes")
}

fn check_modules(modules: &BTreeMap<String, String>) -> Check<&'static PinnedRelease> {
    check_modules_in(modules, &PINNED_RELEASES)
}

fn scan_installed(dir: &Path) -> Check<(BTreeMap<String, String>, bool)> {
    let unreadable = "installed module files";
    // Strip a final separator or /. before inspecting the package root itself.
    let dir = dir.components().as_path();
    if !fs::symlink_metadata(dir).map_err(|_| unreadable)?.is_dir() {
        return Err(unreadable);
    }
    let mut modules = BTreeMap::new();
    let mut has_py_typed = false;
    for entry in fs::read_dir(dir).map_err(|_| unreadable)? {
        let entry = entry.map_err(|_| unreadable)?;
        let name = entry.file_name().into_string().map_err(|_| unreadable)?;
        let path = entry.path();
        let meta = fs::symlink_metadata(&path).map_err(|_| unreadable)?;
        // This pinned package is flat and source-only, plus the empty PEP 561
        // py.typed marker in 0.9.1+. Even with -B, Python can load existing
        // bytecode or an extension instead of a checked module.
        if !meta.is_file() {
            return Err(unreadable);
        }
        if name == PY_TYPED {
            if !fs::read(&path).map_err(|_| unreadable)?.is_empty() {
                return Err(unreadable);
            }
            has_py_typed = true;
            continue;
        }
        if !name.ends_with(".py") {
            return Err(unreadable);
        }
        modules.insert(name, sha(&fs::read(&path).map_err(|_| unreadable)?));
    }
    Ok((modules, has_py_typed))
}

// The caller chooses only how to find a release. Production passes `check_modules`,
// so the release list has one home and no second copy that could go short.
fn check_installed_with<'a>(
    dir: &Path,
    find: impl FnOnce(&BTreeMap<String, String>) -> Check<&'a PinnedRelease>,
) -> Check<String> {
    let (modules, has_py_typed) = scan_installed(dir)?;
    let release = find(&modules)?;
    if has_py_typed != release.require_py_typed {
        return Err("installed module files");
    }
    Ok(release.modules_sha256.into())
}

fn check_installed(dir: &Path) -> Check<String> {
    check_installed_with(dir, check_modules)
}

fn read_candidate(path: &Path) -> Check<(Candidate, Vec<u8>)> {
    let data = fs::read(path).map_err(|_| "missing candidate rows")?;
    let cpu: Candidate = parse_record(&data).map_err(|_| "candidate format")?;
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
    let record: Energy = parse_record(line.as_bytes()).map_err(|_| "energy format")?;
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
fn replay(
    root: &Path,
    verifier: &str,
    wheel: &str,
    pin: &str,
    google_pin: &str,
) -> Check<(Value, bool)> {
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
    let hex = |v: &Value, size: usize| v.as_str().is_some_and(|s| hex_lower(s, size));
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
    check_distinct(&first, &second)?;
    check_distinct(&first, &batched)?;
    check_distinct(&second, &batched)?;
    let (native, receipt) = read_native(&native, &repeat, google_pin)?;
    let (scalar, same) = compare_with_native(&native, &receipt, &first, &second, google_pin)?;
    let (batch, permuted) = compare_with_native(&native, &receipt, &first, &batched, google_pin)?;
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
        let digest = check_installed(Path::new(dir))?;
        return Ok((json!({"installed_modules_sha256": digest}), true));
    }
    // A wrong argument count must not fall through to the four-file comparison.
    if args.first().is_some_and(|mode| mode == "check-installed") {
        return Err("usage: controls check-installed PACKAGE_DIR");
    }
    if let [mode, path] = args.as_slice()
        && mode == "check-energy"
    {
        let raw = fs::read_to_string(path).map_err(|_| "unreadable energy observation")?;
        return Ok((energy_report(&raw)?, true));
    }
    if let [mode, calls] = args.as_slice()
        && mode == "recipe"
    {
        return Ok((recipe(batched_mode(calls)?)?, true));
    }
    if let [mode, stage, observation, calls] = args.as_slice()
        && mode == "assemble"
    {
        let stage = Path::new(stage);
        let (native, _) = read_native(
            &stage.join("fixtures.json"),
            &stage.join("repeat.json"),
            GOOGLE,
        )?;
        let raw = fs::read(observation).map_err(|_| "unreadable control observation")?;
        let rows = &native.profiles.google_latest.rows;
        return Ok((assemble(rows, &raw, batched_mode(calls)?, GOOGLE)?, true));
    }
    if let [mode, candidate, sidecar] = args.as_slice()
        && mode == "check-batches"
    {
        return Ok((check_batches(Path::new(candidate), Path::new(sidecar))?, true));
    }
    if let [mode, root, verifier, wheel, pin] = args.as_slice()
        && mode == "check-replay"
    {
        return replay(
            Path::new(root),
            verifier.to_str().ok_or("verifier")?,
            wheel.to_str().ok_or("wheel")?,
            pin.to_str().ok_or("receipt")?,
            GOOGLE,
        );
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

fn read_native(native: &Path, repeat: &Path, google_pin: &str) -> Check<(Native, Vec<u8>)> {
    let raw = fs::read(native).map_err(|_| "missing native rows")?;
    let native: Native = parse_record(&raw).map_err(|_| "native format")?;
    let receipt = fs::read(repeat).map_err(|_| "missing repeatability receipt")?;
    let repeat: Repeat = parse_record(&receipt).map_err(|_| "repeatability format")?;
    check_native(&raw, &native, &repeat, google_pin)?;
    Ok((native, receipt))
}

fn compare_with_native(
    native: &Native,
    receipt: &[u8],
    first: &Path,
    second: &Path,
    google_pin: &str,
) -> Check<(Value, bool)> {
    check_distinct(first, second)?;
    let (a, first_bytes) = read_candidate(first)?;
    let (b, second_bytes) = read_candidate(second)?;
    if a.environment.cpu_dispatch != b.environment.cpu_dispatch {
        return Err("candidate dispatch changed");
    }
    if a.environment.module_sha256 != b.environment.module_sha256 {
        return Err("installed module hashes");
    }
    let google = &native.profiles.google_latest.rows;
    check_inputs(&[google, &a.rows, &b.rows])?;
    let first_actual = recount(google, &a.rows, google_pin)?;
    let second_actual = recount(google, &b.rows, google_pin)?;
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
    let (native, receipt) = read_native(native, repeat, GOOGLE)?;
    compare_with_native(&native, &receipt, first, second, GOOGLE)
}

fn ulp_rank(bits: u32) -> i64 {
    let magnitude = i64::from(bits & 0x7fff_ffff);
    if bits >> 31 == 0 {
        magnitude
    } else {
        -magnitude
    }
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
            let ulp = ulp_rank(x).abs_diff(ulp_rank(y));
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
#[path = "../../tests/support/mod.rs"]
mod support;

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
        // Exact full-coverage counts (different == total) must pass.
        let full = json!({
            "frames":1280, "frames_different":1280, "frames_max_abs":0.5,
            "carry":640, "carry_different":640, "carry_max_abs":0.25,
        });
        assert_eq!(
            energy_report(&format!("CPU_FRAME_ENERGY {full}\n")).unwrap()["energy"],
            full
        );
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

        // Nonzero distances distinguish subtraction from addition in absolute_error and max_abs.
        let half = rows(0.5, 0.25);
        let quarter = rows(0.25, 0.25);
        let half_pin = score_digest(&half, true).unwrap();
        let diff = recount(&half, &quarter, &half_pin).unwrap();
        assert_eq!(diff.channel_differences.len(), 1);
        assert_eq!(diff.channel_differences[0].absolute_error, 0.25);
        let (repeat, valid) = compare_runs(&half, &quarter, &diff, &diff, &[]).unwrap();
        assert!(!valid);
        assert_eq!(repeat["max_abs"], 0.25);

        // Signed ULP ranking preserves sign and orders across zero.
        assert_eq!(ulp_rank(0.0_f32.to_bits()), 0);
        assert_eq!(ulp_rank((-0.0_f32).to_bits()), 0);
        assert_eq!(ulp_rank(f32::from_bits(1).to_bits()), 1);
        assert_eq!(ulp_rank((-f32::from_bits(1)).to_bits()), -1);
        assert_eq!(
            ulp_rank(1.0_f32.to_bits()).abs_diff(ulp_rank((-1.0_f32).to_bits())),
            2 * u64::from(1.0_f32.to_bits())
        );
    }

    #[test]
    fn assembled_rows_follow_the_plan_and_reject_misplaced_inputs() {
        let expected = expected_channels().unwrap();
        // Give each channel its own distance, so a misplaced row changes the scores.
        let distance = |k: usize| json!((k + 1) as f64 / 256.0);
        let native: Vec<Row> = expected
            .iter()
            .enumerate()
            .map(|(k, (id, channel, samples, reference, estimate))| {
                serde_json::from_value(json!({
                    "id": id, "channel": channel, "samples": samples,
                    "reference_sha256": reference, "estimate_sha256": estimate,
                    "distance": distance(k),
                }))
                .unwrap()
            })
            .collect();
        let pin = score_digest(&native, true).unwrap();
        let pairs = inventory().unwrap();
        for batched in [false, true] {
            let plan = recipe(batched).unwrap();
            // The recipe names pairs. It holds no distance, digest or native word.
            assert_eq!(
                plan.as_object().unwrap().keys().collect::<Vec<_>>(),
                ["batched", "calls"]
            );
            let calls: Vec<Value> = plan["calls"]
                .as_array()
                .unwrap()
                .iter()
                .map(|names| {
                    let names = names.as_array().unwrap();
                    let lanes: Vec<usize> = names
                        .iter()
                        .flat_map(|name| (0..154).filter(move |&k| *name == expected[k].0))
                        .collect();
                    let [channels, samples] = pairs
                        .iter()
                        .find(|pair| names[0] == pair.id)
                        .unwrap()
                        .shape;
                    let mut output = vec![channels];
                    if batched {
                        output.insert(0, names.len());
                    }
                    let mut shape = output.clone();
                    shape.push(samples);
                    json!({
                        "shape": shape, "output_shape": output,
                        "reference_sha256": lanes.iter().map(|&k| &expected[k].3).collect::<Vec<_>>(),
                        "estimate_sha256": lanes.iter().map(|&k| &expected[k].4).collect::<Vec<_>>(),
                        "distances": lanes.iter().map(|&k| distance(k)).collect::<Vec<_>>(),
                    })
                })
                .collect();
            let observed = json!({
                "environment": {
                    "machine": "x86_64", "threads": 1, "python": "3.13.18",
                    "torch": "2.14.1+cpu", "cpu_dispatch": "AVX2", "module_sha256": {},
                },
                "calls": calls,
            });
            let run = |observed: &Value| {
                assemble(&native, observed.to_string().as_bytes(), batched, &pin)
            };
            let result = run(&observed).unwrap();
            assert_eq!(result["report"]["comparison"]["exact_digest_match"], true);
            assert_eq!(result["report"]["rows"], json!(native));
            if batched {
                check_order(&serde_json::to_vec(&result["order"]).unwrap(), &pin).unwrap();
                // A candidate that ignores the rotation returns each group in inventory order.
                let mut unrotated = observed.clone();
                for call in unrotated["calls"].as_array_mut().unwrap() {
                    let channels = call["shape"][1].as_u64().unwrap() as usize;
                    for key in ["reference_sha256", "estimate_sha256", "distances"] {
                        call[key].as_array_mut().unwrap().rotate_right(channels);
                    }
                }
                assert_eq!(
                    run(&unrotated).err(),
                    Some("control identity, order or samples")
                );
            } else {
                assert!(result["order"].is_null());
            }

            // Serde alone reads these arrays as the observation and its first call.
            let call = &observed["calls"][0];
            let mut unnamed_call = observed.clone();
            unnamed_call["calls"][0] = json!([
                call["shape"],
                call["output_shape"],
                call["reference_sha256"],
                call["estimate_sha256"],
                call["distances"],
            ]);
            for unnamed in [
                json!([observed["environment"], observed["calls"]]),
                unnamed_call,
            ] {
                assert!(serde_json::from_str::<Observation>(&unnamed.to_string()).is_ok());
                assert_eq!(run(&unnamed).err(), Some("control observation format"));
            }

            let mut swapped = observed.clone();
            let calls = swapped["calls"].as_array_mut().unwrap();
            let first = calls[0]["reference_sha256"].take();
            calls[0]["reference_sha256"] = calls[0]["estimate_sha256"].take();
            calls[0]["estimate_sha256"] = first;
            assert_eq!(
                run(&swapped).err(),
                Some("control identity, order or samples")
            );
            let mut missing = observed.clone();
            missing["calls"].as_array_mut().unwrap().pop();
            assert_eq!(run(&missing).err(), Some("control observation calls"));
            let mut reshaped = observed.clone();
            reshaped["calls"][0]["shape"][0] = json!(9);
            assert_eq!(run(&reshaped).err(), Some("control observation shape"));
            for key in ["output_shape", "reference_sha256", "estimate_sha256", "distances"] {
                let mut short = observed.clone();
                short["calls"][0][key].as_array_mut().unwrap().pop();
                assert_eq!(run(&short).err(), Some("control observation shape"), "{key}");
            }
        }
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

    // The control rows as the frozen inventory file alone implies them, without
    // calling `synthetic::generate` or `expected_channels`. A stereo channel is one
    // of the mono waveforms of the same length, whose digest the inventory already
    // records. The one exception is noise at quarter gain, which we recompute.
    fn frozen_channels() -> Vec<ExpectedChannel> {
        let records: Vec<Value> =
            serde_json::from_slice(include_bytes!("../../fixtures/synthetic/v1.json")).unwrap();
        let by_id: BTreeMap<&str, &Value> = records
            .iter()
            .map(|r| (r["id"].as_str().unwrap(), r))
            .collect();
        let text = |v: &Value| v.as_str().unwrap().to_owned();
        let mut out = Vec::new();
        for record in &records {
            let id = record["id"].as_str().unwrap();
            let samples = record["shape"][1].as_u64().unwrap() as usize;
            if record["shape"][0] == 1 {
                let reference = text(&record["reference_sha256"]);
                let estimate = text(&record["estimate_sha256"]);
                out.push((id.to_owned(), 0, samples, reference, estimate));
                continue;
            }
            let mono = |family: &str, role: &str| {
                text(&by_id[format!("{family}-{samples}").as_str()][role])
            };
            let center = mono("center", "reference_sha256");
            let half = mono("gain", "estimate_sha256");
            let a = mono("noise", "reference_sha256");
            let b = mono("noise", "estimate_sha256");
            let mut x = 0x1a2b_3c4du32;
            let mut quarter = Sha256::new();
            for _ in 0..samples {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                let noise = ((x >> 16) as i32 - 32768) as f32 / 65536.0;
                quarter.update((noise * 0.25).to_le_bytes());
            }
            let quarter = format!("{:x}", quarter.finalize());
            let channels = match id.rsplit_once('-').unwrap().0 {
                "dual" => [(&center, &half), (&center, &half)],
                "exchange" => [(&center, &a), (&a, &center)],
                "channel-gain" => [(&center, &half), (&a, &quarter)],
                "asymmetric" => [(&center, &center), (&a, &b)],
                "permuted" => [(&a, &b), (&center, &center)],
                other => panic!("unknown stereo family {other}"),
            };
            for (channel, (reference, estimate)) in channels.into_iter().enumerate() {
                out.push((
                    id.to_owned(),
                    channel,
                    samples,
                    reference.clone(),
                    estimate.clone(),
                ));
            }
        }
        out
    }

    #[test]
    fn native_candidate_and_replay_verdict_controls() {
        let scratch = support::Scratch::new();
        let root = &scratch.0;
        let pins: Value =
            serde_json::from_slice(include_bytes!("../../adapters/reference/pins.json")).unwrap();
        let frozen = frozen_channels();
        assert_eq!(expected_channels().unwrap(), frozen.as_slice());
        let rows_json: Vec<Value> = frozen
            .iter()
            .map(|(id, ch, samples, reference, estimate)| {
                json!({
                    "id": id,
                    "channel": ch,
                    "samples": samples,
                    "reference_sha256": reference,
                    "estimate_sha256": estimate,
                    "distance": 0.0,
                })
            })
            .collect();
        // Spell out the digested payload here, with every distance a zero word.
        let words: Vec<String> = frozen
            .iter()
            .map(|(id, channel, ..)| format!(r#"["{id}",{channel},"scored","00000000"]"#))
            .collect();
        let payload = format!(
            r#"["synthetic-scores-v1","{INVENTORY}","google_latest",[{}]]"#,
            words.join(",")
        );
        let dummy_pin = sha(payload.as_bytes());
        assert_eq!(
            dummy_pin,
            "304d5f98bd7d34bf9a847cd1ce923eb188a168d654f58ac7534bae14f4758763"
        );
        let parsed_rows: Vec<Row> = serde_json::from_value(json!(rows_json)).unwrap();
        assert_eq!(score_digest(&parsed_rows, true).unwrap(), dummy_pin);

        let native_json = json!({
            "schema": "native-smoke-v1",
            "sample_rate": 48000,
            "dtype": "f32le",
            "build": {"inputs": pins, "google_dispatch": "Highway static SSE2"},
            "profiles": {"google_latest": {"exit_status": 0, "rows": rows_json}},
        });
        let native_bytes = serde_json::to_vec(&native_json).unwrap();
        let native_sha = sha(&native_bytes);
        let repeat_json = json!({
            "schema": "native-repeat-v1",
            "result": "PASS",
            "pins_sha256": PINS,
            "inventory_sha256": INVENTORY,
            "receipt_sha256": [&native_sha, &native_sha],
            "score_version": VERSION,
            "baseline_revision": "217f45e2ec3a92c26873258f1630d1dab09da94d",
            "cross_run": {"status": "MATCH", "changed_profiles": []},
            "profiles": {"google_latest": {
                "scored": 154, "unsupported": 0, "changed": 0,
                "max_abs": 0, "max_ulp": 0, "score_sha256": dummy_pin,
            }},
            "first_difference": null,
        });
        let native_val: Native = serde_json::from_slice(&native_bytes).unwrap();
        let repeat_val: Repeat = serde_json::from_value(repeat_json.clone()).unwrap();
        check_native(&native_bytes, &native_val, &repeat_val, &dummy_pin).unwrap();

        // Single-field tampering on Native and Repeat.
        for (pointer, fault) in [
            ("/build/inputs", json!({})),
            ("/build/google_dispatch", json!("AVX2")),
            ("/schema", json!("other")),
            ("/sample_rate", json!(44100)),
            ("/dtype", json!("f64le")),
            ("/profiles/google_latest/exit_status", json!(1)),
        ] {
            let mut bad = native_json.clone();
            *bad.pointer_mut(pointer).unwrap() = fault;
            let parsed: Native = serde_json::from_value(bad).unwrap();
            assert_eq!(
                check_native(&native_bytes, &parsed, &repeat_val, &dummy_pin),
                Err("native build or profile"),
                "{pointer}"
            );
        }
        for (pointer, fault) in [
            ("/schema", json!("other")),
            ("/result", json!("FAIL")),
            ("/receipt_sha256/1", json!("0".repeat(64))),
            ("/inventory_sha256", json!("0".repeat(64))),
            ("/pins_sha256", json!("0".repeat(64))),
            ("/score_version", json!("other")),
            ("/baseline_revision", json!("0".repeat(40))),
            ("/first_difference", json!({"id": "first-1"})),
            ("/cross_run/status", json!("MISMATCH")),
            ("/profiles/google_latest/changed", json!(1)),
        ] {
            let mut bad = repeat_json.clone();
            *bad.pointer_mut(pointer).unwrap() = fault;
            let parsed: Repeat = serde_json::from_value(bad).unwrap();
            assert_eq!(
                check_native(&native_bytes, &native_val, &parsed, &dummy_pin),
                Err("native repeatability receipt"),
                "{pointer}"
            );
        }

        // Single-field tampering on check_inputs (samples and reference_sha256).
        let mut bad_samples: Vec<Row> = serde_json::from_value(json!(rows_json)).unwrap();
        bad_samples[0].samples += 1;
        assert_eq!(
            check_inputs(&[&bad_samples]),
            Err("control identity, order or samples")
        );
        let mut bad_ref: Vec<Row> = serde_json::from_value(json!(rows_json)).unwrap();
        bad_ref[0].reference_sha256 = "0".repeat(64);
        assert_eq!(
            check_inputs(&[&bad_ref]),
            Err("control identity, order or samples")
        );

        let env_json = json!({
            "machine": "x86_64",
            "threads": 1,
            "python": "3.13.18",
            "torch": "2.14.1+cpu",
            "cpu_dispatch": "AVX2",
            "module_sha256": {
                "__init__.py": "d61f10470ea3f1494bb8a7339da38991ad4f5788dc85eb36231e48c564419a0f",
                "_alignment.py": "a45fc629f64c9d65771a23aeb6a913cd3f0bb23f994d6c4e345659661cd564ba",
                "_api.py": "dbea482b825f2c22c04764e63a30ef014e1747c3b82f40614aa729601808f3b4",
                "_cuda_fused.py": "a84aa52cc3a287a081fb689a70ee4811b049bdeabff1406b0a07fb58901a0680",
                "_filterbank.py": "63a5a1ebaec9daf01d58330433402da7f3f493066d768e6adf1eae19d3aea7e5",
                "_inputs.py": "8e8423eed78624a911050bcaae1f7adc2e77a408980b2a6a819661bf8fdea9b5",
                "_nsim.py": "bb4124e05221a0398df8bdf316a16a0beed4d2ef95c9576233291529f59790f2",
                "_perceptual.py": "e8a54fa61a7db0606300f02c258ae0aea8a9a7f0692b52592eea08055596c6ea",
                "_resonator.py": "9d66ab6aa9410a9da01e08b67a927ba49d8b180265a37af23b66de02f7a5ba7b",
                "functional.py": "48009d55714216cfa12b67fdade5875d9c0a4242f7379c969e1b3c1909e8226c",
                "metric.py": "24ff8ae6911414ae9563a28bb7a7596e5bbf16d859447fced00a7571e9c72a63",
            },
        });
        let cpu_json = json!({
            "schema": "torch-cpu-controls-v1",
            "inventory_sha256": INVENTORY,
            "sample_rate": 48000,
            "dtype": "f32le",
            "pairs": 129,
            "channels": 154,
            "benchmark_pairs": 0,
            "environment": env_json,
            "rows": rows_json,
            "comparison": {
                "target_profile": PROFILE,
                "target_score_sha256": dummy_pin,
                "candidate_score_sha256": dummy_pin,
                "exact_digest_match": true,
                "channel_differences": [],
            },
        });

        // Single-field tampering on read_candidate.
        let probe_path = root.join("probe-candidate.json");
        for (pointer, fault) in [
            ("/schema", json!("other")),
            ("/inventory_sha256", json!("0".repeat(64))),
            ("/sample_rate", json!(44100)),
            ("/dtype", json!("f64le")),
            ("/pairs", json!(128)),
            ("/channels", json!(153)),
            ("/benchmark_pairs", json!(1)),
            ("/environment/machine", json!("aarch64")),
            ("/environment/threads", json!(2)),
            ("/environment/python", json!("3.12.16")),
            ("/environment/torch", json!("2.13.0+cpu")),
            ("/environment/cpu_dispatch", json!("NEON")),
        ] {
            let mut bad = cpu_json.clone();
            *bad.pointer_mut(pointer).unwrap() = fault;
            fs::write(&probe_path, bad.to_string()).unwrap();
            assert_eq!(
                read_candidate(&probe_path).err(),
                Some("candidate profile or coverage"),
                "{pointer}"
            );
        }

        // Independent valid && repeated checks in compare_with_native.
        let repeat_bytes = serde_json::to_vec(&repeat_json).unwrap();
        let first_path = root.join("candidate-controls-first.json");
        let second_path = root.join("candidate-controls-second.json");
        let batched_path = root.join("candidate-controls-batched.json");
        let order_path = root.join("candidate-controls-batched.json.batch-order.json");
        let cpu_bytes = serde_json::to_vec(&cpu_json).unwrap();
        let mut bad_claim_cpu = cpu_json.clone();
        bad_claim_cpu["comparison"]["exact_digest_match"] = json!(false);
        let bad_claim_bytes = serde_json::to_vec(&bad_claim_cpu).unwrap();

        fs::write(&first_path, &cpu_bytes).unwrap();
        fs::write(&second_path, &cpu_bytes).unwrap();
        let (ok_summary, ok_verdict) =
            compare_with_native(&native_val, &repeat_bytes, &first_path, &second_path, &dummy_pin)
                .unwrap();
        assert!(ok_verdict);
        assert_eq!(ok_summary["candidate_report"], "MATCH");
        assert_eq!(ok_summary["candidate_repeat"]["candidate_report"], "MATCH");

        // valid = false, repeated = true must return false.
        fs::write(&first_path, &bad_claim_bytes).unwrap();
        let (first_bad, verdict) =
            compare_with_native(&native_val, &repeat_bytes, &first_path, &second_path, &dummy_pin)
                .unwrap();
        assert!(!verdict);
        assert_eq!(first_bad["candidate_report"], "MISMATCH");
        assert_eq!(first_bad["candidate_repeat"]["candidate_report"], "MATCH");

        // valid = true, repeated = false must return false.
        fs::write(&first_path, &cpu_bytes).unwrap();
        fs::write(&second_path, &bad_claim_bytes).unwrap();
        let (second_bad, verdict) =
            compare_with_native(&native_val, &repeat_bytes, &first_path, &second_path, &dummy_pin)
                .unwrap();
        assert!(!verdict);
        assert_eq!(second_bad["candidate_report"], "MATCH");
        assert_eq!(second_bad["candidate_repeat"]["candidate_report"], "MISMATCH");

        // Build batch-order sidecar and full replay directory.
        #[derive(Deserialize)]
        struct ShapePair {
            shape: [usize; 2],
        }
        let inv_pairs: Vec<ShapePair> = serde_json::from_slice(inventory_bytes().unwrap()).unwrap();
        let mut groups: BTreeMap<[usize; 2], Vec<usize>> = BTreeMap::new();
        for (idx, p) in inv_pairs.iter().enumerate() {
            groups.entry(p.shape).or_default().push(idx);
        }
        let mut ordered_groups: Vec<_> = groups.into_iter().collect();
        ordered_groups.sort_unstable_by_key(|(_, idxs)| idxs[0]);
        let calls: Vec<_> = ordered_groups
            .into_iter()
            .map(|([c, s], mut idxs)| {
                idxs.rotate_left(1);
                json!({"shape": [idxs.len(), c, s], "indices": idxs})
            })
            .collect();
        let order_json = json!({
            "schema": "torch-cpu-batch-order-v1",
            "inventory_sha256": INVENTORY,
            "candidate_score_sha256": dummy_pin,
            "calls": calls,
        });
        let order_bytes = serde_json::to_vec(&order_json).unwrap();

        let zimt = root.join("zimt");
        fs::create_dir(&zimt).unwrap();
        fs::write(zimt.join("fixtures.json"), &native_bytes).unwrap();
        fs::write(zimt.join("repeat.json"), &repeat_bytes).unwrap();
        fs::write(&first_path, &cpu_bytes).unwrap();
        fs::write(&second_path, &cpu_bytes).unwrap();
        fs::write(&batched_path, &cpu_bytes).unwrap();
        fs::write(&order_path, &order_bytes).unwrap();

        let verifier = "a".repeat(40);
        let wheel = "3".repeat(64);
        let archive = json!({
            "schema": "candidate-identity-v1",
            "identity": "MATCH",
            "qualification": "UNMEASURED",
            "source_modules_checked": 11,
            "commit": "b".repeat(40),
            "manifest_sha256": "1".repeat(64),
            "uv_lock_sha256": "2".repeat(64),
            "wheel_sha256": wheel,
            "sdist_sha256": "4".repeat(64),
        });
        let make_session = |arch: &Value, f: &[u8], s: &[u8], b: &[u8], env_v: &Value| {
            json!({
                "schema": "installed-wheel-replay-v1",
                "qualification": "UNMEASURED",
                "verifier": verifier,
                "run_id": "42",
                "attempt": "2",
                "runner_os": "Linux",
                "device": "cpu",
                "module": "torchzimtohrli/__init__.py",
                "origin": "verified-local-wheel",
                "inventory_sha256": INVENTORY,
                "benchmark_pairs": 0,
                "archive": arch,
                "receipts_sha256": {
                    "first": sha(f),
                    "second": sha(s),
                    "batched": sha(b),
                    "batch_order": sha(&order_bytes),
                },
                "environment": env_v,
            })
        };
        let base_session = make_session(&archive, &cpu_bytes, &cpu_bytes, &cpu_bytes, &env_json);

        let write_session = |arch: &Value, sess: &Value| -> String {
            fs::write(root.join("match.json"), arch.to_string()).unwrap();
            let raw = serde_json::to_vec(sess).unwrap();
            let pin = sha(&raw);
            fs::write(root.join("candidate-wheel-replay.json"), &raw).unwrap();
            pin
        };

        // Pre-native archive and session single-field negative controls (fast, fail before read_native).
        for (pointer, fault) in [
            ("/schema", json!("other")),
            ("/identity", json!("MISMATCH")),
            ("/qualification", json!("MEASURED")),
            ("/source_modules_checked", json!(10)),
            ("/commit", json!("b".repeat(39))),
            ("/commit", json!("B".repeat(40))),
            ("/commit", json!("g".repeat(40))),
            ("/manifest_sha256", json!("A".repeat(64))),
            ("/uv_lock_sha256", json!("z".repeat(64))),
            ("/wheel_sha256", json!("5".repeat(64))),
            ("/sdist_sha256", json!(wheel)),
        ] {
            let mut bad_arch = archive.clone();
            *bad_arch.pointer_mut(pointer).unwrap() = fault;
            let mut sess = base_session.clone();
            sess["archive"] = bad_arch.clone();
            let pin = write_session(&bad_arch, &sess);
            assert_eq!(
                replay(root, &verifier, &wheel, &pin, &dummy_pin).err(),
                Some("CPU wheel identity"),
                "archive {pointer}"
            );
        }
        // A repeated receipt is reported before the native rows are read.
        {
            let pin = write_session(&archive, &base_session);
            let second = root.join("candidate-controls-second.json");
            let kept = fs::read(&second).unwrap();
            fs::remove_file(&second).unwrap();
            fs::hard_link(root.join("candidate-controls-first.json"), &second).unwrap();
            let native = root.join("zimt/fixtures.json");
            let rows = fs::read(&native).unwrap();
            fs::remove_file(&native).unwrap();
            assert_eq!(
                replay(root, &verifier, &wheel, &pin, &dummy_pin).err(),
                Some("expected two candidate receipts")
            );
            fs::remove_file(&second).unwrap();
            fs::write(&second, kept).unwrap();
            fs::write(&native, rows).unwrap();
        }
        // Session archive disagrees with match.json.
        {
            let mut other_arch = archive.clone();
            other_arch["commit"] = json!("c".repeat(40));
            let pin = write_session(&other_arch, &base_session);
            assert_eq!(
                replay(root, &verifier, &wheel, &pin, &dummy_pin).err(),
                Some("CPU wheel identity")
            );
        }
        // Session context single-field faults (including malformed verifier hex and positive ints).
        for (pointer, fault, arg_verifier) in [
            ("/schema", json!("other"), verifier.as_str()),
            ("/qualification", json!("MEASURED"), verifier.as_str()),
            ("/verifier", json!("c".repeat(40)), verifier.as_str()),
            ("/verifier", json!("A".repeat(40)), "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"),
            ("/run_id", json!("0"), verifier.as_str()),
            ("/run_id", json!("1a"), verifier.as_str()),
            ("/attempt", json!("0"), verifier.as_str()),
            ("/attempt", json!("-1"), verifier.as_str()),
            ("/runner_os", json!("Darwin"), verifier.as_str()),
            ("/device", json!("cuda"), verifier.as_str()),
            ("/module", json!("other.py"), verifier.as_str()),
            ("/origin", json!("pypi"), verifier.as_str()),
            ("/inventory_sha256", json!("0".repeat(64)), verifier.as_str()),
            ("/benchmark_pairs", json!(1), verifier.as_str()),
        ] {
            let mut bad_sess = base_session.clone();
            *bad_sess.pointer_mut(pointer).unwrap() = fault;
            let pin = write_session(&archive, &bad_sess);
            assert_eq!(
                replay(root, arg_verifier, &wheel, &pin, &dummy_pin).err(),
                Some("CPU replay context"),
                "session {pointer}"
            );
        }

        // End-to-end passing replay, through the final verdict.
        let pin = write_session(&archive, &base_session);
        let (report, passed) = replay(root, &verifier, &wheel, &pin, &dummy_pin).unwrap();
        assert!(passed);
        assert_eq!(report["cpu_controls"], "MATCH");

        // Post-comparison receipts_sha256 mismatch must fail.
        let mut bad_receipts = base_session.clone();
        bad_receipts["receipts_sha256"]["first"] = json!("0".repeat(64));
        let pin = write_session(&archive, &bad_receipts);
        assert_eq!(
            replay(root, &verifier, &wheel, &pin, &dummy_pin).err(),
            Some("CPU replay file digests")
        );

        // Post-comparison environment mismatch must fail.
        let mut bad_env = base_session.clone();
        bad_env["environment"]["threads"] = json!(2);
        let pin = write_session(&archive, &bad_env);
        assert_eq!(
            replay(root, &verifier, &wheel, &pin, &dummy_pin).err(),
            Some("CPU replay environment")
        );

        // same = true, permuted = false must return FAIL and verdict false.
        fs::write(&batched_path, &bad_claim_bytes).unwrap();
        let sess = make_session(&archive, &cpu_bytes, &cpu_bytes, &bad_claim_bytes, &env_json);
        let pin = write_session(&archive, &sess);
        let (report, passed) = replay(root, &verifier, &wheel, &pin, &dummy_pin).unwrap();
        assert!(!passed);
        assert_eq!(report["cpu_controls"], "FAIL");

        // same = false, permuted = true must return FAIL and verdict false.
        fs::write(&batched_path, &cpu_bytes).unwrap();
        fs::write(&second_path, &bad_claim_bytes).unwrap();
        let sess = make_session(&archive, &cpu_bytes, &bad_claim_bytes, &cpu_bytes, &env_json);
        let pin = write_session(&archive, &sess);
        let (report, passed) = replay(root, &verifier, &wheel, &pin, &dummy_pin).unwrap();
        assert!(!passed);
        assert_eq!(report["cpu_controls"], "FAIL");

        // Mixing 0.9.0 and 0.9.1 module maps across a repeat pair must be rejected.
        let mut v091_cpu = cpu_json.clone();
        v091_cpu["environment"]["module_sha256"] = json!({
            "__init__.py": "859aebb154ff6e16f05ac231c1f7526c8a5cde6bcc201e0faae166b3395713d0",
            "_alignment.py": "94c280cb9f7ab07241395fdb45e35e469b4b4c15f5b5d0362f3931c82a3f8825",
            "_api.py": "dbea482b825f2c22c04764e63a30ef014e1747c3b82f40614aa729601808f3b4",
            "_cuda_fused.py": "52f8718fc65c37b35a5f13ded802001aebb4609a0fa13c743eaa31ccbc986652",
            "_filterbank.py": "63a5a1ebaec9daf01d58330433402da7f3f493066d768e6adf1eae19d3aea7e5",
            "_inputs.py": "eeb067a9ead96bf1ff79fbdad9fee603f97d240162f79c19589a11cf9bc7d092",
            "_nsim.py": "0355a2166f7e22dc77770dd0d914469f7e0aa2d00c132519d7862afb3029ffcc",
            "_perceptual.py": "436bc173e4767668b69c0d5312f9d791bbdf183bd0b5fff3b53e2a979d5f56eb",
            "_resonator.py": "9d66ab6aa9410a9da01e08b67a927ba49d8b180265a37af23b66de02f7a5ba7b",
            "functional.py": "c6a43f92c3b51301715fea4453ad620f2ffd7766f7e8458f5ba462a77cc6210c",
            "metric.py": "0101df4b88c3a78a6c74f25a2e549d94a7d902da071281733627af8821fac397",
        });
        let v091_bytes = serde_json::to_vec(&v091_cpu).unwrap();
        fs::write(&first_path, &cpu_bytes).unwrap();
        fs::write(&second_path, &v091_bytes).unwrap();
        assert_eq!(
            compare_with_native(&native_val, &repeat_bytes, &first_path, &second_path, &dummy_pin)
                .err(),
            Some("installed module hashes")
        );
        fs::write(&first_path, &v091_bytes).unwrap();
        let (_, v091_ok) =
            compare_with_native(&native_val, &repeat_bytes, &first_path, &second_path, &dummy_pin)
                .unwrap();
        assert!(v091_ok);
    }

    #[test]
    fn pinned_releases_and_installed_layout_controls() {
        let v090_map: BTreeMap<String, String> = serde_json::from_value(json!({
            "__init__.py": "d61f10470ea3f1494bb8a7339da38991ad4f5788dc85eb36231e48c564419a0f",
            "_alignment.py": "a45fc629f64c9d65771a23aeb6a913cd3f0bb23f994d6c4e345659661cd564ba",
            "_api.py": "dbea482b825f2c22c04764e63a30ef014e1747c3b82f40614aa729601808f3b4",
            "_cuda_fused.py": "a84aa52cc3a287a081fb689a70ee4811b049bdeabff1406b0a07fb58901a0680",
            "_filterbank.py": "63a5a1ebaec9daf01d58330433402da7f3f493066d768e6adf1eae19d3aea7e5",
            "_inputs.py": "8e8423eed78624a911050bcaae1f7adc2e77a408980b2a6a819661bf8fdea9b5",
            "_nsim.py": "bb4124e05221a0398df8bdf316a16a0beed4d2ef95c9576233291529f59790f2",
            "_perceptual.py": "e8a54fa61a7db0606300f02c258ae0aea8a9a7f0692b52592eea08055596c6ea",
            "_resonator.py": "9d66ab6aa9410a9da01e08b67a927ba49d8b180265a37af23b66de02f7a5ba7b",
            "functional.py": "48009d55714216cfa12b67fdade5875d9c0a4242f7379c969e1b3c1909e8226c",
            "metric.py": "24ff8ae6911414ae9563a28bb7a7596e5bbf16d859447fced00a7571e9c72a63",
        }))
        .unwrap();
        let v091_map: BTreeMap<String, String> = serde_json::from_value(json!({
            "__init__.py": "859aebb154ff6e16f05ac231c1f7526c8a5cde6bcc201e0faae166b3395713d0",
            "_alignment.py": "94c280cb9f7ab07241395fdb45e35e469b4b4c15f5b5d0362f3931c82a3f8825",
            "_api.py": "dbea482b825f2c22c04764e63a30ef014e1747c3b82f40614aa729601808f3b4",
            "_cuda_fused.py": "52f8718fc65c37b35a5f13ded802001aebb4609a0fa13c743eaa31ccbc986652",
            "_filterbank.py": "63a5a1ebaec9daf01d58330433402da7f3f493066d768e6adf1eae19d3aea7e5",
            "_inputs.py": "eeb067a9ead96bf1ff79fbdad9fee603f97d240162f79c19589a11cf9bc7d092",
            "_nsim.py": "0355a2166f7e22dc77770dd0d914469f7e0aa2d00c132519d7862afb3029ffcc",
            "_perceptual.py": "436bc173e4767668b69c0d5312f9d791bbdf183bd0b5fff3b53e2a979d5f56eb",
            "_resonator.py": "9d66ab6aa9410a9da01e08b67a927ba49d8b180265a37af23b66de02f7a5ba7b",
            "functional.py": "c6a43f92c3b51301715fea4453ad620f2ffd7766f7e8458f5ba462a77cc6210c",
            "metric.py": "0101df4b88c3a78a6c74f25a2e549d94a7d902da071281733627af8821fac397",
        }))
        .unwrap();

        let v092_map: BTreeMap<String, String> = serde_json::from_value(json!({
            "__init__.py": "859aebb154ff6e16f05ac231c1f7526c8a5cde6bcc201e0faae166b3395713d0",
            "_alignment.py": "7e480d0f01858f252e81241f5366f92bacdfe535bf1be25b58dc95342b79ed21",
            "_api.py": "c9ce81255102f5da6a3ae53d02b5eb426c1a75789fe40fd1833c055ec1d61bf9",
            "_cuda_fused.py": "646f3c8af9eb43e2d5f86288963c32e88bb70f7ac1f39610d8d4fe508ea1dd88",
            "_filterbank.py": "5341a6d08be9041dfbaac3195238746e00b4a471429b2e9d97ebc59641fc4a92",
            "_inputs.py": "81ac135551b683060a45e7f27fbd4fea186eb755c6c089106180ec78de30d168",
            "_nsim.py": "2a8e0fb132e21d4c590d4e6678e92018c0713240f8da4f1ea1d118a7ddcacd1b",
            "_perceptual.py": "436bc173e4767668b69c0d5312f9d791bbdf183bd0b5fff3b53e2a979d5f56eb",
            "_resonator.py": "9d66ab6aa9410a9da01e08b67a927ba49d8b180265a37af23b66de02f7a5ba7b",
            "functional.py": "e6d246ca581d6c97351688e20e744a795af1ce65fedd0331333603a6abc667a4",
            "metric.py": "5a0a64412f2f649a12d49bbf2600f5139554b4f700eb5ec2e4cd355122b35632",
        }))
        .unwrap();

        let v093_map: BTreeMap<String, String> = serde_json::from_value(json!({
            "__init__.py": "859aebb154ff6e16f05ac231c1f7526c8a5cde6bcc201e0faae166b3395713d0",
            "_alignment.py": "d8307da39074c28caf2aac0a31aec3f5756d37121d2e6b9c81f36d6e5aaf6b2f",
            "_api.py": "7eca098723a7c0f5687b07e438ec309412c17787690b111f860cde00afee8741",
            "_cuda_fused.py": "54e332d90bd560826152e94671f0f8a413cf774a755fc7f40ab20bfbe79ee6f2",
            "_filterbank.py": "5341a6d08be9041dfbaac3195238746e00b4a471429b2e9d97ebc59641fc4a92",
            "_inputs.py": "1a92c26ba1e463cf645a4ddf972294c1704aeabe8d4d37effb714c001831efe0",
            "_nsim.py": "588fa730e85bdb23136f169eecc0127aece81b15bb281cc98c9d75ebac23065a",
            "_perceptual.py": "0cda63d0d76c11edec7692d8b2f4533d543556457aa9735beb52b0d6b213291e",
            "_resonator.py": "ad56c3718e2bf56516301e00a86ca4ab6869cca9794442234a2651fcbe4153d4",
            "functional.py": "e6d246ca581d6c97351688e20e744a795af1ce65fedd0331333603a6abc667a4",
            "metric.py": "a044bb952c9cb0d903f17f3bd1e59df09dd489149f8492fce5852e660fa2eeb4",
        }))
        .unwrap();

        let r090 = check_modules(&v090_map).unwrap();
        assert_eq!(r090, &PINNED_RELEASES[0]);
        assert!(!r090.require_py_typed);
        let r091 = check_modules(&v091_map).unwrap();
        assert_eq!(r091, &PINNED_RELEASES[1]);
        assert!(r091.require_py_typed);
        let r092 = check_modules(&v092_map).unwrap();
        assert_eq!(r092, &PINNED_RELEASES[2]);
        assert!(r092.require_py_typed);
        let r093 = check_modules(&v093_map).unwrap();
        assert_eq!(r093, &PINNED_RELEASES[3]);
        assert!(r093.require_py_typed);

        let mut extra_key = v091_map.clone();
        extra_key.insert("stray.py".into(), "a".repeat(64));
        assert_eq!(check_modules(&extra_key).err(), Some("installed module hashes"));

        let mut missing_key = v091_map.clone();
        missing_key.remove("_cuda_fused.py");
        assert_eq!(check_modules(&missing_key).err(), Some("installed module hashes"));

        let mut upper_hex = v091_map.clone();
        upper_hex.insert("metric.py".into(), "A".repeat(64));
        assert_eq!(module_map_digest(&upper_hex).err(), Some("installed module hashes"));

        // Exercise check_installed_with directly on disk using an independently
        // hand-computed SHA-256 literal for `# module <name>\n` across all 11
        // PACKAGE_MODULES entries (not derived via module_map_digest).
        const SYNTHETIC_DIGEST: &str =
            "4c0ffc05c71de59ec8a80fb57cb9ce1c2aeea2eb254c6faced6e1e876ced9e85";
        let typed_release = [PinnedRelease {
            modules_sha256: SYNTHETIC_DIGEST,
            require_py_typed: true,
            ..PINNED_RELEASES[1]
        }];
        let untyped_release = [PinnedRelease {
            modules_sha256: SYNTHETIC_DIGEST,
            require_py_typed: false,
            ..PINNED_RELEASES[0]
        }];

        let scratch = support::Scratch::new();
        let pkg = scratch.0.join("torchzimtohrli");
        fs::create_dir(&pkg).unwrap();
        for name in PACKAGE_MODULES {
            fs::write(pkg.join(name), format!("# module {name}\n")).unwrap();
        }
        fs::write(pkg.join(PY_TYPED), b"").unwrap();

        // Production check_installed accepts empty py.typed in directory scan
        // and rejects unpinned module bytes with installed module hashes.
        assert_eq!(check_installed(&pkg).err(), Some("installed module hashes"));

        // Case 1: require_py_typed = true + empty py.typed present -> PASS.
        assert_eq!(
            check_installed_with(&pkg, |m| check_modules_in(m, &typed_release)).unwrap(),
            SYNTHETIC_DIGEST
        );

        // Case 2: require_py_typed = false + empty py.typed present -> FAIL.
        assert_eq!(
            check_installed_with(&pkg, |m| check_modules_in(m, &untyped_release)).err(),
            Some("installed module files")
        );

        // Case 3: require_py_typed = true + py.typed missing -> FAIL;
        //         require_py_typed = false + py.typed missing -> PASS.
        fs::remove_file(pkg.join(PY_TYPED)).unwrap();
        assert_eq!(
            check_installed_with(&pkg, |m| check_modules_in(m, &typed_release)).err(),
            Some("installed module files")
        );
        assert_eq!(
            check_installed_with(&pkg, |m| check_modules_in(m, &untyped_release)).unwrap(),
            SYNTHETIC_DIGEST
        );

        // Case 4: require_py_typed = true + non-empty, directory, or symlink py.typed -> FAIL.
        fs::write(pkg.join(PY_TYPED), b"partial\n").unwrap();
        assert_eq!(
            check_installed_with(&pkg, |m| check_modules_in(m, &typed_release)).err(),
            Some("installed module files")
        );
        fs::remove_file(pkg.join(PY_TYPED)).unwrap();
        fs::create_dir(pkg.join(PY_TYPED)).unwrap();
        assert_eq!(
            check_installed_with(&pkg, |m| check_modules_in(m, &typed_release)).err(),
            Some("installed module files")
        );
        fs::remove_dir(pkg.join(PY_TYPED)).unwrap();
        #[cfg(unix)]
        {
            let empty_target = scratch.0.join("empty-target");
            fs::write(&empty_target, b"").unwrap();
            std::os::unix::fs::symlink(&empty_target, pkg.join(PY_TYPED)).unwrap();
            assert_eq!(
                check_installed_with(&pkg, |m| check_modules_in(m, &typed_release)).err(),
                Some("installed module files")
            );
            fs::remove_file(pkg.join(PY_TYPED)).unwrap();
        }
        fs::write(pkg.join(PY_TYPED), b"").unwrap();
        assert_eq!(
            check_installed_with(&pkg, |m| check_modules_in(m, &typed_release)).unwrap(),
            SYNTHETIC_DIGEST
        );

        // Planted unexpected .py module must be rejected, and removal restores PASS.
        let stray_py = pkg.join("stray.py");
        fs::write(&stray_py, b"# stray\n").unwrap();
        assert_eq!(
            check_installed_with(&pkg, |m| check_modules_in(m, &typed_release)).err(),
            Some("installed module hashes")
        );
        fs::remove_file(&stray_py).unwrap();
        assert_eq!(
            check_installed_with(&pkg, |m| check_modules_in(m, &typed_release)).unwrap(),
            SYNTHETIC_DIGEST
        );

        // Planted unexpected non-.py files and directories must be rejected.
        for stray in ["stray.txt", "metric.pyc", "metric.abi3.so"] {
            let path = pkg.join(stray);
            fs::write(&path, b"stray").unwrap();
            assert_eq!(
                check_installed_with(&pkg, |m| check_modules_in(m, &typed_release)).err(),
                Some("installed module files"),
                "{stray}"
            );
            fs::remove_file(&path).unwrap();
        }
        let pycache = pkg.join("__pycache__");
        fs::create_dir(&pycache).unwrap();
        assert_eq!(
            check_installed_with(&pkg, |m| check_modules_in(m, &typed_release)).err(),
            Some("installed module files")
        );
        fs::remove_dir(&pycache).unwrap();

        // Missing or mutated required module must be rejected, and restoration recovers PASS.
        let saved_cuda = fs::read(pkg.join("_cuda_fused.py")).unwrap();
        fs::remove_file(pkg.join("_cuda_fused.py")).unwrap();
        assert_eq!(
            check_installed_with(&pkg, |m| check_modules_in(m, &typed_release)).err(),
            Some("installed module hashes")
        );
        fs::write(pkg.join("_cuda_fused.py"), b"# mutated\n").unwrap();
        assert_eq!(
            check_installed_with(&pkg, |m| check_modules_in(m, &typed_release)).err(),
            Some("installed module hashes")
        );
        fs::write(pkg.join("_cuda_fused.py"), &saved_cuda).unwrap();
        assert_eq!(
            check_installed_with(&pkg, |m| check_modules_in(m, &typed_release)).unwrap(),
            SYNTHETIC_DIGEST
        );
    }
}
