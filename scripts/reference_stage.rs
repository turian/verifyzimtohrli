//! Build pinned Google offline in a sandbox and score pairs with its Python binding.
//! `make reference-differential` and `make surface-matrix` share this module.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs::{self, File};
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::process::{self, Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;
use sha2::{Digest, Sha256};

const GXX_VERSION: &str = "14.2.0";
const PINS: &str = include_str!("../adapters/reference/pins.json");
/// Address space of the Google scorer, the worker limit of `adapters/reference/observe.py`.
const GOOGLE_ADDRESS_SPACE: &str = "--as=4294967296";
/// tools/verification/observe_google_scores.py at torchzimtohrli
/// 3d5f6ff9c2be83f358616cea7babdb8b08aa3e83, and its SHA-256.
pub const GOOGLE_OBSERVER: (&str, &str) = (
    "observe_google_scores.py",
    "ac4d8a71abc3e2f5433f0af45ce998ec1a734cd1fb375b132ab06447b0f85820",
);

pub enum Stop {
    Blocked(String),
    Failed(String),
}

pub type Result<T = ()> = std::result::Result<T, Stop>;

pub fn failed(error: impl std::fmt::Display) -> Stop {
    Stop::Failed(error.to_string())
}

pub fn blocked(reason: impl Into<String>) -> Stop {
    Stop::Blocked(reason.into())
}

pub fn hash_file(path: &Path) -> std::io::Result<String> {
    let mut hasher = Sha256::new();
    std::io::copy(&mut File::open(path)?, &mut hasher)?;
    Ok(format!("{:x}", hasher.finalize()))
}

/// The downloads of `pins.json` as (name in the directory, SHA-256).
pub fn pinned_downloads() -> Result<Vec<(String, String)>> {
    let pins: Value = serde_json::from_str(PINS).map_err(failed)?;
    let mut all = Vec::new();
    for pin in pins["downloads"].as_object().ok_or_else(|| failed("pins.json downloads"))?.values() {
        let (Some(url), Some(sha)) = (pin["url"].as_str(), pin["sha256"].as_str()) else {
            return Err(failed("pins.json: missing url or sha256"));
        };
        all.push((url.rsplit('/').next().unwrap_or(url).to_owned(), sha.to_owned()));
    }
    Ok(all)
}

pub fn check_inputs(directory: &Path, inputs: &[(String, String)]) -> Result {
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

pub fn check_tools() -> Result {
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
pub fn sandbox(mounts: &[(&str, &Path, bool)], argv: &[&str]) -> Command {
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

pub fn cxxflags() -> String {
    serde_json::from_str::<Value>(PINS).ok().and_then(|p| p["cxxflags"].as_str().map(str::to_owned)).unwrap_or_default()
}

pub fn run_logged(mut cmd: Command, log: &Path, what: &str) -> Result {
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

pub struct Scratch(pub PathBuf);

impl Scratch {
    pub fn new(prefix: &str) -> Result<Self> {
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


/// Lay out the stage as `adapters/reference/stage.py` does, then build Google offline.
pub fn build_google(root: &Path, inputs: &Path, all: &[(String, String)], scratch: &Path) -> Result<PathBuf> {
    let stage = scratch.join("stage");
    fs::create_dir_all(&stage).map_err(failed)?;
    for (name, _) in all {
        fs::copy(inputs.join(name), stage.join(name)).map_err(failed)?;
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
        return Err(blocked("missing target/debug/build_reference, run this through make"));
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
    Ok(stage)
}

/// The observer's `loaded PATH SHA256` and `score NAME VALUE` lines.
#[derive(Debug, Default, PartialEq)]
pub struct Observed {
    pub loaded: BTreeMap<String, String>,
    pub scores: BTreeMap<String, f64>,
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
fn check_loaded(built: &str, build: &str, loaded: &BTreeMap<String, String>) -> Result {
    let built: Value = serde_json::from_str(built).map_err(failed)?;
    if built["inputs"] != serde_json::from_str::<Value>(PINS).map_err(failed)? {
        return Err(failed("Google build inputs differ from pins.json"));
    }
    let sealed: BTreeMap<String, String> = built["files"][build]
        .as_object()
        .ok_or_else(|| failed(format!("built.json: no {build} files")))?
        .iter()
        .map(|(name, sha)| {
            let path = format!("/stage/{build}/{name}");
            (path, sha.as_str().unwrap_or_default().to_owned())
        })
        .collect();
    if sealed.len() != 2 || *loaded != sealed {
        return Err(failed(format!("Google observer loaded {loaded:?}, built {sealed:?}")));
    }
    Ok(())
}

/// Score mono (name, reference, estimate) pairs in one process with a sealed build.
pub fn google_scores(stage: &Path, build: &str, pairs: &[(&str, &[f32], &[f32])]) -> Result<BTreeMap<String, f64>> {
    let seen = score_pairs(stage, build, pairs)?;
    let built = fs::read_to_string(stage.join("built.json")).map_err(failed)?;
    check_loaded(&built, build, &seen.loaded)?;
    Ok(seen.scores)
}

/// Write the pairs that the observer and the native probe read.
pub fn write_pairs(stage: &Path, pairs: &[(&str, &[f32], &[f32])]) -> Result {
    let dir = stage.join("pairs");
    fs::create_dir_all(&dir).map_err(failed)?;
    for (name, reference, estimate) in pairs {
        for (side, wave) in [("reference", reference), ("estimate", estimate)] {
            let bytes: Vec<u8> = wave.iter().flat_map(|x| x.to_le_bytes()).collect();
            fs::write(dir.join(format!("{name}.{side}")), bytes).map_err(failed)?;
        }
    }
    Ok(())
}

pub fn score_pairs(stage: &Path, build: &str, pairs: &[(&str, &[f32], &[f32])]) -> Result<Observed> {
    write_pairs(stage, pairs)?;
    let observer = format!("/stage/{}", GOOGLE_OBSERVER.0);
    let build = format!("/stage/{build}");
    let mut argv = vec![
        "/usr/bin/prlimit", GOOGLE_ADDRESS_SPACE, "/stage/python/bin/python3.13", "-I", "-B",
        &observer, &build, "/stage/pairs",
    ];
    argv.extend(pairs.iter().map(|(name, _, _)| *name));
    let out = sandbox(&[("/stage", stage, false)], &argv)
        .stderr(Stdio::piped())
        .output()
        .map_err(failed)?;
    let seen = observed(&String::from_utf8_lossy(&out.stdout))?;
    let wanted: BTreeSet<_> = pairs.iter().map(|(name, _, _)| *name).collect();
    if !out.status.success() || !seen.scores.keys().map(String::as_str).eq(wanted) {
        let next = pairs.iter().find(|(name, _, _)| !seen.scores.contains_key(*name));
        return Err(failed(format!(
            "Google scorer: {} at {}\n{}",
            out.status,
            next.map_or("exit", |(name, _, _)| name),
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    Ok(seen)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn google_must_load_exactly_the_sealed_build() {
        let pins: Value = serde_json::from_str(PINS).unwrap();
        let files = json!({"pyohrli.py": "aa", "_pyohrli.so": "bb"});
        let built = json!({"inputs": pins, "files": {"google_latest": files}}).to_string();
        let text = "loaded /stage/google_latest/pyohrli.py aa\n\
                    loaded /stage/google_latest/_pyohrli.so bb\n\
                    score a 0.5\n";
        let accepts = |text: &str| observed(text).and_then(|o| check_loaded(&built, "google_latest", &o.loaded)).is_ok();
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
