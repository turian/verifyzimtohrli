//! Score fresh seeded inputs with the installed torchzimtohrli wheel and pinned Google.
//! <https://github.com/turian/verifyzimtohrli/issues/399>
//! <https://github.com/turian/verifyzimtohrli/issues/366>
//!
//! Every input comes from the directory in `REFERENCE_INPUTS` and must match its pin.
//! We build Google with `adapters/reference/build.rs` and score Google and the wheel with
//! pinned torchzimtohrli observers, inside `bwrap` without a network. Exit 2 means BLOCKED,
//! exit 1 a failed verdict.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs::{self, File};
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::process::{self, Command, ExitCode, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

/// Discovery threshold of the generated comparison in issue 399, not a release budget.
const BUDGET: f64 = 1e-6;
const DEFAULT_CASES: usize = 48;
const GXX_VERSION: &str = "14.2.0";
const TORCH_VERSION: &str = "2.14.1+cpu";
/// Samples per perceptual frame at 48 kHz.
const FRAME: usize = 564;
const PINS: &str = include_str!("../adapters/reference/pins.json");
const WHEEL: &str = "torchzimtohrli-0.9.5-py3-none-any.whl";
const TORCH_WHEEL: &str = "torch-2.14.1+cpu-cp313-cp313-manylinux_2_28_x86_64.whl";
const OBSERVER: &str = "observe_controls.py";
const GOOGLE_OBSERVER: &str = "observe_google_scores.py";
/// Address space of the Google scorer, the worker limit of `adapters/reference/observe.py`.
const GOOGLE_ADDRESS_SPACE: &str = "--as=4294967296";

/// Staged files beyond `pins.json`: (name in the directory, SHA-256).
const EXTRA_INPUTS: [(&str, &str); 5] = [
    // The torch and typing_extensions digests are those in torchzimtohrli's uv.lock.
    (
        "torch-2.14.1%2Bcpu-cp313-cp313-manylinux_2_28_x86_64.whl",
        "331fa474e26e428e2e6af1143b2fdab19cee492d7d21897b8899ce1c14755662",
    ),
    (
        "typing_extensions-4.16.0-py3-none-any.whl",
        "481caa481374e813c1b176ada14e97f1f67a4539ce9cfeb3f350d78d6370c2e8",
    ),
    (WHEEL, "1b4cc61865e5de65ea94fbb9e30bcd59b490b74d6fca450879c63e992a492645"),
    // tools/verification/observe_controls.py, the pin in scripts/run_controls.rs.
    (OBSERVER, "29779b9b75ac6d803832969a2e5c7c2188aae811c5701df30c4c4af0e6e32997"),
    // tools/verification/observe_google_scores.py at torchzimtohrli
    // 3d5f6ff9c2be83f358616cea7babdb8b08aa3e83.
    (GOOGLE_OBSERVER, "ac4d8a71abc3e2f5433f0af45ce998ec1a734cd1fb375b132ab06447b0f85820"),
];

enum Stop {
    Blocked(String),
    Failed(String),
}

type Result<T = ()> = std::result::Result<T, Stop>;

fn failed(error: impl std::fmt::Display) -> Stop {
    Stop::Failed(error.to_string())
}

fn blocked(reason: impl Into<String>) -> Stop {
    Stop::Blocked(reason.into())
}

struct Rng(u64);

impl Rng {
    // SplitMix64.
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// Uniform in [-1, 1).
    fn sample(&mut self) -> f32 {
        (self.next() >> 40) as f32 / 8_388_608.0 - 1.0
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Case {
    name: String,
    reference: Vec<f32>,
    estimate: Vec<f32>,
}

/// What the public wheel must do with a pair.
#[derive(Debug, PartialEq)]
enum Domain {
    Inside,
    Outside,
    Nonfinite,
}

fn domain(case: &Case) -> Domain {
    let mut samples = case.reference.iter().chain(&case.estimate);
    if samples.clone().any(|x| !x.is_finite()) {
        Domain::Nonfinite
    } else if samples.any(|x| x.abs() > 1.0) {
        Domain::Outside
    } else {
        Domain::Inside
    }
}

fn clipped(case: &Case) -> Case {
    let clip = |wave: &[f32]| wave.iter().map(|x| x.clamp(-1.0, 1.0)).collect();
    Case {
        name: format!("{}-clipped", case.name),
        reference: clip(&case.reference),
        estimate: clip(&case.estimate),
    }
}

fn length(rng: &mut Rng) -> usize {
    match rng.below(4) {
        0 => [1, 2, FRAME - 1, FRAME, FRAME + 1, 7 * FRAME, 8 * FRAME][rng.below(7)],
        1 => FRAME * (1 + rng.below(20)) + rng.below(3) - 1,
        _ => 1 + rng.below(20_000),
    }
}

fn wave(rng: &mut Rng, kind: usize, n: usize) -> Vec<f32> {
    let gain = 1.0 / (1u32 << rng.below(8)) as f32;
    match kind {
        0 => (0..n).map(|_| rng.sample() * gain).collect(),
        1 => {
            let period = 2 + rng.below(400);
            (0..n)
                .map(|i| gain * (std::f64::consts::TAU * (i % period) as f64 / period as f64).sin() as f32)
                .collect()
        }
        // Sparse pulses on silence.
        2 => {
            let mut x = vec![0.0; n];
            for _ in 0..1 + rng.below(6) {
                x[rng.below(n)] = rng.sample();
            }
            x
        }
        // Full-scale square waves, down to Nyquist alternation.
        3 => {
            let half = 1 + rng.below(64);
            (0..n).map(|i| if (i / half) % 2 == 0 { 1.0 } else { -1.0 }).collect()
        }
        // Accepted boundary words: signed zeros, subnormals and the last values below one.
        _ => {
            let words = [
                0.0,
                -0.0,
                f32::from_bits(1),
                -f32::from_bits(0x007f_ffff),
                1.0,
                -1.0,
                1.0 - f32::EPSILON / 2.0,
                32767.0 / 32768.0,
            ];
            (0..n).map(|_| words[rng.below(words.len())]).collect()
        }
    }
}

/// `count` accepted pairs, then pairs that the public wheel must reject.
fn generate(seed: u64, count: usize) -> Vec<Case> {
    let mut rng = Rng(seed);
    let mut cases = Vec::new();
    for i in 0..count {
        let n = length(&mut rng);
        let kind = rng.below(5);
        let reference = wave(&mut rng, kind, n);
        let estimate = match rng.below(5) {
            0 => reference.clone(),
            1 => reference
                .iter()
                .map(|x| (x + rng.sample() / 64.0).clamp(-1.0, 1.0))
                .collect(),
            2 => {
                let delay = rng.below(n);
                (0..n).map(|i| if i < delay { 0.0 } else { reference[i - delay] }).collect()
            }
            3 => reference.iter().map(|x| x / 2.0).collect(),
            _ => {
                let other = rng.below(5);
                wave(&mut rng, other, n)
            }
        };
        cases.push(Case { name: format!("inside-{i}"), reference, estimate });
    }
    // Same lengths, so that one batched call can hold them.
    let n = 9 * FRAME + rng.below(FRAME);
    for i in 0..4 {
        let reference = wave(&mut rng, 0, n);
        let estimate = wave(&mut rng, 0, n);
        cases.push(Case { name: format!("batch-{i}"), reference, estimate });
    }
    // Peaks of one step above full scale, mild overshoot and unscaled int16 counts.
    for (i, peak) in [1.0 + f32::EPSILON, 1.001, 1.5, 2.0, 32768.0].into_iter().enumerate() {
        let n = 8 * FRAME + rng.below(4 * FRAME);
        let mut pair = [wave(&mut rng, 0, n), wave(&mut rng, 1, n)];
        let sides = 1 + rng.below(3);
        for (side, x) in pair.iter_mut().enumerate() {
            if sides & (1 << side) != 0 {
                let top = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let scale = if top > 0.0 { 1.0 / top } else { 0.0 };
                for v in x.iter_mut() {
                    *v = (*v * scale).clamp(-1.0, 1.0) * peak;
                }
                x[rng.below(n)] = peak;
            }
        }
        let [reference, estimate] = pair;
        cases.push(Case { name: format!("outside-{i}"), reference, estimate });
    }
    for (i, bad) in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY].into_iter().enumerate() {
        let n = 1 + rng.below(4 * FRAME);
        let mut reference = wave(&mut rng, 0, n);
        let mut estimate = wave(&mut rng, 0, n);
        let side = if rng.below(2) == 0 { &mut reference } else { &mut estimate };
        side[rng.below(n)] = bad;
        cases.push(Case { name: format!("nonfinite-{i}"), reference, estimate });
    }
    cases
}

/// The planted mistake: the wheel receives a different estimate from Google.
fn planted(seed: u64) -> (Case, Case) {
    let mut rng = Rng(!seed);
    let reference = wave(&mut Rng(rng.next()), 1, 16 * FRAME);
    let estimate: Vec<f32> = reference.iter().map(|x| x / 2.0 + rng.sample() / 8.0).collect();
    let mut wrong = estimate.clone();
    wrong[..8 * FRAME].fill(0.0);
    let case = |name: &str, estimate| Case {
        name: name.into(),
        reference: reference.clone(),
        estimate,
    };
    (case("control", estimate), case("control", wrong))
}

/// Nonfinite values never agree.
fn agrees(wheel: f64, google: f64) -> bool {
    wheel.is_finite() && google.is_finite() && (wheel - google).abs() <= BUDGET
}

fn hash_file(path: &Path) -> std::io::Result<String> {
    let mut hasher = Sha256::new();
    std::io::copy(&mut File::open(path)?, &mut hasher)?;
    Ok(format!("{:x}", hasher.finalize()))
}

/// The staged files as (name in the directory, SHA-256).
fn inputs() -> Result<Vec<(String, String)>> {
    let pins: Value = serde_json::from_str(PINS).map_err(failed)?;
    let mut all = Vec::new();
    for pin in pins["downloads"].as_object().ok_or_else(|| failed("pins.json downloads"))?.values() {
        let (Some(url), Some(sha)) = (pin["url"].as_str(), pin["sha256"].as_str()) else {
            return Err(failed("pins.json: missing url or sha256"));
        };
        all.push((url.rsplit('/').next().unwrap_or(url).to_owned(), sha.to_owned()));
    }
    all.extend(EXTRA_INPUTS.map(|(name, sha)| (name.to_owned(), sha.to_owned())));
    Ok(all)
}

fn check_inputs(directory: &Path, inputs: &[(String, String)]) -> Result {
    for (name, sha) in inputs {
        let path = directory.join(name);
        let actual = hash_file(&path)
            .map_err(|_| blocked(format!("missing input {name} (SHA-256 {sha}) in REFERENCE_INPUTS")))?;
        if actual != *sha {
            return Err(blocked(format!("input {name} has SHA-256 {actual}, expected {sha}")));
        }
    }
    Ok(())
}

fn check_tools() -> Result {
    if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        return Err(blocked("needs Linux x86-64"));
    }
    for tool in ["bwrap", "g++", "gcc", "nm", "cmp", "find", "prlimit", "tar", "timeout"] {
        if !Path::new("/usr/bin").join(tool).exists() {
            return Err(blocked(format!("missing tool /usr/bin/{tool}")));
        }
    }
    let out = Command::new("/usr/bin/g++").arg("-dumpfullversion").output().map_err(failed)?;
    let version = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    if version != GXX_VERSION {
        return Err(blocked(format!("g++ {version} found, pins.json builds with GCC {GXX_VERSION}")));
    }
    let probe = sandbox(&[], &["/usr/bin/true"]).output().map_err(failed)?;
    if !probe.status.success() {
        return Err(blocked("bwrap cannot create a sandbox without a network here"));
    }
    Ok(())
}

/// A command with a read-only /usr, its own session, no network, no capabilities and only the
/// listed mounts.
fn sandbox(mounts: &[(&str, &Path, bool)], argv: &[&str]) -> Command {
    let mut cmd = Command::new("/usr/bin/timeout");
    cmd.args(["900", "/usr/bin/bwrap", "--unshare-all", "--die-with-parent", "--new-session"]);
    cmd.args(["--cap-drop", "ALL", "--clearenv"]);
    for (key, value) in [
        ("PATH", "/usr/bin:/bin"),
        ("HOME", "/tmp"),
        ("OPENBLAS_NUM_THREADS", "1"),
        ("OMP_NUM_THREADS", "1"),
        ("CXXFLAGS", cxxflags().as_str()),
    ] {
        cmd.args(["--setenv", key, value]);
    }
    cmd.args(["--ro-bind", "/usr", "/usr", "--ro-bind-try", "/etc/alternatives", "/etc/alternatives"]);
    for (from, to) in [("usr/bin", "/bin"), ("usr/lib", "/lib"), ("usr/lib64", "/lib64")] {
        cmd.args(["--symlink", from, to]);
    }
    cmd.args(["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]);
    for (target, source, writable) in mounts {
        cmd.arg(if *writable { "--bind" } else { "--ro-bind" }).arg(source).arg(target);
    }
    // The build installs wheels by bare name, so it starts in its stage.
    if mounts.iter().any(|(target, _, _)| *target == "/stage") {
        cmd.args(["--chdir", "/stage"]);
    }
    cmd.args(argv);
    cmd
}

fn cxxflags() -> String {
    serde_json::from_str::<Value>(PINS).ok().and_then(|p| p["cxxflags"].as_str().map(str::to_owned)).unwrap_or_default()
}

fn run_logged(mut cmd: Command, log: &Path, what: &str) -> Result {
    let file = File::create(log).map_err(failed)?;
    let status = cmd
        .stdout(file.try_clone().map_err(failed)?)
        .stderr(file)
        .status()
        .map_err(failed)?;
    if status.success() {
        return Ok(());
    }
    let text = fs::read_to_string(log).unwrap_or_default();
    let mut tail: Vec<_> = text.lines().rev().take(30).collect();
    tail.reverse();
    Err(failed(format!("{what}: {status}\n{}", tail.join("\n"))))
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(prefix: &str) -> Result<Self> {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).map_err(failed)?.as_nanos();
        let path = env::temp_dir().join(format!("{prefix}-{}-{nonce}", process::id()));
        fs::DirBuilder::new().mode(0o700).create(&path).map_err(failed)?;
        Ok(Self(path))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Lay out the stage as `adapters/reference/stage.py` does, then build and install offline.
fn stage(root: &Path, inputs: &Path, all: &[(String, String)], scratch: &Path) -> Result<PathBuf> {
    let stage = scratch.join("stage");
    let wheels = stage.join("wheels");
    fs::create_dir_all(&wheels).map_err(failed)?;
    for (name, _) in all {
        let wheel = name.ends_with(".whl") && EXTRA_INPUTS.iter().any(|(e, _)| e == name);
        let target = if wheel {
            wheels.join(name.replace("%2B", "+"))
        } else {
            stage.join(name)
        };
        fs::copy(inputs.join(name), target).map_err(failed)?;
    }
    let pins: Value = serde_json::from_str(PINS).map_err(failed)?;
    for (name, target) in [("python", "python"), ("google", "source"), ("highway", "source/third_party/highway")] {
        let url = pins["downloads"][name]["url"].as_str().ok_or_else(|| failed("pins.json url"))?;
        let archive = stage.join(url.rsplit('/').next().unwrap_or(url));
        fs::create_dir_all(stage.join(target)).map_err(failed)?;
        let status = Command::new("/usr/bin/tar")
            .arg("-xzf")
            .arg(archive)
            .arg("-C")
            .arg(stage.join(target))
            .args(["--strip-components=1", "--no-same-owner"])
            .status()
            .map_err(failed)?;
        if !status.success() {
            return Err(failed(format!("tar {name}: {status}")));
        }
    }
    let builder = env::current_exe().map_err(failed)?.with_file_name("build_reference");
    if !builder.is_file() {
        return Err(blocked("missing target/debug/build_reference, run make reference-differential"));
    }
    let adapter = root.join("adapters/reference");
    let source = root.join("provenance/source.json");
    let alignment = root.join("fixtures/alignment");
    let filter = root.join("fixtures/filter");
    let mounts: [(&str, &Path, bool); 6] = [
        ("/stage", &stage, true),
        ("/adapter", &adapter, false),
        ("/build_reference", &builder, false),
        ("/source.json", &source, false),
        ("/alignment", &alignment, false),
        ("/filter", &filter, false),
    ];
    eprintln!("Building pinned Google offline");
    run_logged(sandbox(&mounts, &["/build_reference"]), &scratch.join("build.log"), "Google build")?;
    let python = "/stage/python/bin/python3.13";
    run_logged(
        sandbox(&mounts[..1], &[python, "-I", "-m", "venv", "/stage/torchenv"]),
        &scratch.join("venv.log"),
        "venv",
    )?;
    let typing = "/stage/wheels/typing_extensions-4.16.0-py3-none-any.whl";
    let torch = format!("/stage/wheels/{TORCH_WHEEL}");
    let wheel = format!("/stage/wheels/{WHEEL}");
    let install = [
        "/stage/torchenv/bin/python", "-I", "-m", "pip", "install", "--isolated", "--no-index",
        "--no-deps", "--no-cache-dir", typing, &torch, &wheel,
    ];
    eprintln!("Installing the pinned wheels offline");
    run_logged(sandbox(&mounts[..1], &install), &scratch.join("pip.log"), "wheel install")?;
    Ok(stage)
}

fn words(samples: &[f32]) -> Value {
    let words: Vec<_> = samples.iter().map(|x| format!("{:08x}", x.to_bits())).collect();
    json!({"words": words, "shape": [samples.len()]})
}

/// Call the installed public API through the observer, one call per name list.
fn wheel_call(stage: &Path, cases: &[Case], calls: &[Vec<&str>], batched: bool) -> Result<process::Output> {
    let dir = stage.join("cases");
    fs::create_dir_all(&dir).map_err(failed)?;
    for case in cases {
        let value = json!({"reference": words(&case.reference), "estimate": words(&case.estimate)});
        fs::write(dir.join(format!("{}.json", case.name)), value.to_string()).map_err(failed)?;
    }
    let recipe = json!({"calls": calls, "batched": batched});
    fs::write(stage.join("recipe.json"), recipe.to_string()).map_err(failed)?;
    let argv = [
        "/stage/torchenv/bin/python", "-I", "-B", "-W", "ignore", "/stage/observe_controls.py",
        "/stage/recipe.json", "/stage/cases",
    ];
    sandbox(&[("/stage", stage, false)], &argv).output().map_err(failed)
}

fn wheel_scores(stage: &Path, cases: &[Case], batched: bool) -> Result<Vec<f64>> {
    let names: Vec<_> = cases.iter().map(|c| c.name.as_str()).collect();
    let calls = if batched { vec![names] } else { names.iter().map(|n| vec![*n]).collect() };
    let out = wheel_call(stage, cases, &calls, batched)?;
    if !out.status.success() {
        return Err(failed(format!(
            "installed scorer: {}\n{}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    let report: Value = serde_json::from_slice(&out.stdout).map_err(failed)?;
    if report["environment"]["torch"] != TORCH_VERSION {
        return Err(failed(format!("observer ran torch {}", report["environment"]["torch"])));
    }
    let scores: Vec<f64> = report["calls"]
        .as_array()
        .ok_or_else(|| failed("observer: no calls"))?
        .iter()
        .flat_map(|call| call["distances"].as_array().into_iter().flatten())
        .map(|x| x.as_f64().unwrap_or(f64::NAN))
        .collect();
    if scores.len() != cases.len() {
        return Err(failed(format!("observer: {} scores for {} pairs", scores.len(), cases.len())));
    }
    Ok(scores)
}

/// The observer's `loaded PATH SHA256` and `score NAME VALUE` lines.
#[derive(Debug, Default, PartialEq)]
struct Observed {
    loaded: BTreeMap<String, String>,
    scores: BTreeMap<String, f64>,
}

fn observed(text: &str) -> Result<Observed> {
    let mut seen = Observed::default();
    for line in text.lines() {
        let fields: Vec<_> = line.split(' ').collect();
        let fresh = match fields[..] {
            ["loaded", path, sha] => seen.loaded.insert(path.into(), sha.into()).is_none(),
            ["score", name, value] => {
                seen.scores.insert(name.into(), value.parse().map_err(failed)?).is_none()
            }
            _ => false,
        };
        if !fresh {
            return Err(failed(format!("Google observer: unexpected line {line:?}")));
        }
    }
    Ok(seen)
}

/// The observer must have loaded the two files of the sealed build, and nothing else.
fn check_loaded(built: &str, loaded: &BTreeMap<String, String>) -> Result {
    let built: Value = serde_json::from_str(built).map_err(failed)?;
    if built["inputs"] != serde_json::from_str::<Value>(PINS).map_err(failed)? {
        return Err(failed("Google build inputs differ from pins.json"));
    }
    let sealed: BTreeMap<String, String> = built["files"]["google_latest"]
        .as_object()
        .ok_or_else(|| failed("built.json: no google_latest files"))?
        .iter()
        .map(|(name, sha)| {
            let path = format!("/stage/google_latest/{name}");
            (path, sha.as_str().unwrap_or_default().to_owned())
        })
        .collect();
    if sealed.len() != 2 || *loaded != sealed {
        return Err(failed(format!("Google observer loaded {loaded:?}, built {sealed:?}")));
    }
    Ok(())
}

fn google_scores(stage: &Path, cases: &[Case]) -> Result<BTreeMap<String, f64>> {
    let dir = stage.join("pairs");
    fs::create_dir_all(&dir).map_err(failed)?;
    for case in cases {
        for (side, wave) in [("reference", &case.reference), ("estimate", &case.estimate)] {
            let bytes: Vec<u8> = wave.iter().flat_map(|x| x.to_le_bytes()).collect();
            fs::write(dir.join(format!("{}.{side}", case.name)), bytes).map_err(failed)?;
        }
    }
    let observer = format!("/stage/{GOOGLE_OBSERVER}");
    let mut argv = vec![
        "/usr/bin/prlimit", GOOGLE_ADDRESS_SPACE, "/stage/python/bin/python3.13", "-I", "-B",
        &observer, "/stage/google_latest", "/stage/pairs",
    ];
    argv.extend(cases.iter().map(|c| c.name.as_str()));
    let out = sandbox(&[("/stage", stage, false)], &argv)
        .stderr(Stdio::piped())
        .output()
        .map_err(failed)?;
    let seen = observed(&String::from_utf8_lossy(&out.stdout))?;
    if !out.status.success() || !seen.scores.keys().eq(cases.iter().map(|c| &c.name).collect::<BTreeSet<_>>()) {
        let next = cases.iter().find(|c| !seen.scores.contains_key(&c.name));
        return Err(failed(format!(
            "Google scorer: {} at {}\n{}",
            out.status,
            next.map_or("exit", |c| &c.name),
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    let built = fs::read_to_string(stage.join("built.json")).map_err(failed)?;
    check_loaded(&built, &seen.loaded)?;
    Ok(seen.scores)
}

fn compare(seed: u64, count: usize, plant: bool, stage: &Path) -> Result {
    let cases = generate(seed, count);
    let (control, wrong) = planted(seed);
    let inside: Vec<Case> = cases.iter().filter(|c| domain(c) == Domain::Inside).cloned().collect();
    let outside: Vec<&Case> = cases.iter().filter(|c| domain(c) == Domain::Outside).collect();
    // Both scorers see the accepted pairs and the clipped forms of the others.
    let mut shared = inside;
    shared.extend(outside.iter().map(|c| clipped(c)));
    let mut google_cases = shared.clone();
    google_cases.extend(outside.iter().map(|c| (*c).clone()));
    google_cases.push(control.clone());
    let google = google_scores(stage, &google_cases)?;

    let mut wheel_cases = shared.clone();
    wheel_cases.push(wrong);
    // PLANT=1 lets the planted pair reach the verdict, which must then fail.
    if plant {
        shared.push(control.clone());
    }
    let wheel = wheel_scores(stage, &wheel_cases, false)?;
    let control_score = *wheel.last().ok_or_else(|| failed("no control score"))?;
    if agrees(control_score, google["control"]) {
        return Err(failed("negative control: the planted estimate agreed with Google"));
    }

    let mut failures = Vec::new();
    let (mut exact, mut largest) = (0usize, 0.0f64);
    let mut check = |name: &str, how: &str, got: f64| {
        let want = google[name];
        exact += usize::from(got.to_bits() == want.to_bits());
        largest = largest.max((got - want).abs());
        if !agrees(got, want) {
            failures.push(format!("{name} ({how}): wheel {got:e}, Google {want:e}"));
        }
    };
    for (i, case) in shared.iter().enumerate() {
        let got = if plant && i + 1 == shared.len() { control_score } else { wheel[i] };
        check(&case.name, "single", got);
    }
    let batch: Vec<Case> = shared.iter().filter(|c| c.name.starts_with("batch-")).cloned().collect();
    for (case, got) in batch.iter().zip(wheel_scores(stage, &batch, true)?) {
        check(&case.name, "batched", got);
    }
    let compared = shared.len() + batch.len();

    let mut rejected = 0;
    for case in cases.iter().filter(|c| domain(c) != Domain::Inside) {
        let message = if domain(case) == Domain::Outside {
            "samples must lie in [-1, 1]"
        } else {
            "must contain only finite samples"
        };
        let out = wheel_call(stage, std::slice::from_ref(case), &[vec![&case.name]], false)?;
        let stderr = String::from_utf8_lossy(&out.stderr);
        if out.status.success() || !stderr.contains("ValueError") || !stderr.contains(message) {
            failures.push(format!("{}: the wheel did not raise ValueError {message:?}", case.name));
        }
        rejected += 1;
    }
    for case in &outside {
        let raw = google[&case.name];
        let clip = google[&format!("{}-clipped", case.name)];
        let peak = case.reference.iter().chain(&case.estimate).fold(0.0f32, |m, x| m.max(x.abs()));
        println!("{}: peak {peak}, Google raw {raw:e}, clipped {clip:e} (measured)", case.name);
        if !raw.is_finite() {
            failures.push(format!("{}: Google returned {raw} on the unclipped pair", case.name));
        }
    }
    println!(
        "{compared} comparisons, {exact} identical, largest difference {largest:e} (budget {BUDGET:e}), \
         {rejected} rejections, planted pair differs by {:e}",
        (control_score - google["control"]).abs()
    );
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failed(failures.join("\n")))
    }
}

fn number<T: std::str::FromStr>(name: &str) -> Result<Option<T>> {
    match env::var(name) {
        Ok(text) if !text.is_empty() => {
            text.parse().map(Some).map_err(|_| failed(format!("{name}={text:?} is not a number")))
        }
        _ => Ok(None),
    }
}

fn run() -> Result {
    let directory = env::var_os("REFERENCE_INPUTS")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .ok_or_else(|| blocked("REFERENCE_INPUTS is unset, name the directory of pre-staged pinned inputs"))?;
    let all = inputs()?;
    check_inputs(&directory, &all)?;
    check_tools()?;
    let seed = match number("SEED")? {
        Some(seed) => seed,
        None => SystemTime::now().duration_since(UNIX_EPOCH).map_err(failed)?.as_nanos() as u64,
    };
    let count = number("CASES")?.unwrap_or(DEFAULT_CASES);
    if count == 0 {
        return Err(failed("CASES must be positive"));
    }
    let plant = env::var("PLANT").is_ok_and(|v| v == "1");
    println!("SEED={seed} CASES={count}");
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let scratch = Scratch::new("reference-differential")?;
    let stage = stage(root, &directory, &all, &scratch.0)?;
    compare(seed, count, plant, &stage).map_err(|stop| match stop {
        Stop::Failed(message) => Stop::Failed(format!(
            "{message}\nreplay: make reference-differential SEED={seed} CASES={count}"
        )),
        other => other,
    })
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => {
            println!("reference-differential passed");
            ExitCode::SUCCESS
        }
        Err(Stop::Blocked(reason)) => {
            eprintln!("BLOCKED make reference-differential: {reason}");
            ExitCode::from(2)
        }
        Err(Stop::Failed(message)) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_seed_replays_the_same_inputs() {
        let bits = |seed| -> Vec<u32> {
            generate(seed, 8)
                .iter()
                .flat_map(|c| c.reference.iter().chain(&c.estimate))
                .map(|x| x.to_bits())
                .collect()
        };
        assert_eq!(bits(7), bits(7));
        assert_ne!(bits(7), bits(8));
    }

    #[test]
    fn generated_names_match_their_domain() {
        for seed in 0..32 {
            for case in generate(seed, 16) {
                assert_eq!(case.reference.len(), case.estimate.len());
                let want = if case.name.starts_with("outside-") {
                    Domain::Outside
                } else if case.name.starts_with("nonfinite-") {
                    Domain::Nonfinite
                } else {
                    Domain::Inside
                };
                assert_eq!(domain(&case), want, "seed {seed} {}", case.name);
                if want == Domain::Outside {
                    assert_eq!(domain(&clipped(&case)), Domain::Inside);
                }
            }
        }
    }

    #[test]
    fn verdict_rejects_bias_and_nonfinite_scores() {
        assert!(agrees(0.25, 0.25 + BUDGET / 2.0));
        assert!(!agrees(0.25, 0.25 + 2.0 * BUDGET));
        for bad in [f64::NAN, f64::INFINITY] {
            assert!(!agrees(bad, bad));
        }
    }

    #[test]
    fn google_must_load_exactly_the_sealed_build() {
        let pins: Value = serde_json::from_str(PINS).unwrap();
        let files = json!({"pyohrli.py": "aa", "_pyohrli.so": "bb"});
        let built = json!({"inputs": pins, "files": {"google_latest": files}}).to_string();
        let text = "loaded /stage/google_latest/pyohrli.py aa\n\
                    loaded /stage/google_latest/_pyohrli.so bb\n\
                    score a 0.5\n";
        let accepts = |text: &str| observed(text).and_then(|o| check_loaded(&built, &o.loaded)).is_ok();
        assert!(accepts(text));
        for wrong in [
            text.replace(" bb", " cc"),
            text.replace("google_latest/_", "other/_"),
            text.replacen("loaded", "score", 1),
            format!("{text}score a 0.5\n"),
        ] {
            assert!(!accepts(&wrong), "{wrong}");
        }
    }

    /// The isolation options of `adapters/reference/bubblewrap.rs` that a command lacks.
    fn missing_isolation(args: &[&str]) -> Vec<&'static str> {
        // Later words set up the environment and mounts or belong to the sandboxed program.
        let end = args.iter().position(|a| *a == "--setenv").unwrap_or(args.len());
        let options = &args[..end];
        let mut missing: Vec<_> = ["--unshare-all", "--die-with-parent", "--new-session", "--clearenv"]
            .into_iter()
            .filter(|flag| !options.contains(flag))
            .collect();
        if !options.windows(2).any(|w| w == ["--cap-drop", "ALL"]) {
            missing.push("--cap-drop ALL");
        }
        missing
    }

    #[test]
    fn the_sandbox_keeps_every_isolation_option() {
        let cmd = sandbox(&[("/stage", Path::new("/scratch"), false)], &["/usr/bin/true"]);
        let args: Vec<_> = cmd.get_args().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(missing_isolation(&args), Vec::<&str>::new());
        assert!(!args.contains(&"--share-net") && !args.contains(&"--cap-add"));
        // Planted mistake: leave out one option at a time.
        for flag in ["--unshare-all", "--die-with-parent", "--new-session", "--clearenv", "--cap-drop"] {
            let planted: Vec<_> = args.iter().copied().filter(|a| *a != flag).collect();
            let missing = missing_isolation(&planted);
            assert!(matches!(missing[..], [one] if one.starts_with(flag)), "{flag}: {missing:?}");
        }
    }

    #[test]
    fn missing_and_changed_inputs_are_blocked() {
        let scratch = Scratch::new("reference-inputs-test").ok().unwrap();
        let wanted = [("a".to_owned(), "0".repeat(64))];
        let message = |r: Result| match r {
            Err(Stop::Blocked(m)) => m,
            _ => panic!("expected BLOCKED"),
        };
        assert!(message(check_inputs(&scratch.0, &wanted)).starts_with("missing input a"));
        fs::write(scratch.0.join("a"), b"changed").unwrap();
        assert!(message(check_inputs(&scratch.0, &wanted)).contains("expected 000"));
    }
}
