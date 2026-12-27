//! Build the Lean targets and audit their axioms offline: `make lean-proof`.
//!
//! The `Makefile` fetches the crates of `Cargo.lock` first. Nothing here reaches github.com.
//! The package has no Lake dependencies, and we refuse to start if it gains one,
//! because Lake would clone it. We do not run Comparator: `check_statement` needs a bubblewrap that CI downloads from GitHub.
//! Exit 2 means BLOCKED, exit 1 a failed check.
//!
//! `PLANT=1` adds a false theorem to a copy of the model, which must fail.

use std::env;
use std::fs;
use std::path::Path;
use std::process::{Command, ExitCode};

mod offline_tool;
mod scratch_dir;
use offline_tool::cargo;
use scratch_dir::ScratchDir;

const MODEL: &str = "VerifyZimtohrli.lean";
const PLANTED: &str = "\ntheorem planted_false : (1 : Nat) + 1 = 3 := by decide\n";

enum Stop {
    Blocked(String),
    Failed(String),
}

type Result<T = ()> = std::result::Result<T, Stop>;

fn failed(error: impl std::fmt::Display) -> Stop {
    Stop::Failed(error.to_string())
}

fn read(path: &str) -> Result<String> {
    fs::read_to_string(path).map_err(|e| failed(format!("{path}: {e}")))
}

fn version(tool: &str) -> Result<String> {
    offline_tool::version(tool).map_err(Stop::Blocked)
}

fn require_version(tool: &str, found: &str, expected: &str) -> Result {
    if found.contains(expected) {
        Ok(())
    } else {
        Err(Stop::Blocked(format!("wrong version of {tool}: found {found:?}, need {expected:?}")))
    }
}

/// `leanprover/lean4:v4.36.0` to `4.36.0`.
fn lean_pin(toolchain: &str) -> Option<&str> {
    toolchain.trim().rsplit_once(":v").map(|(_, v)| v)
}

fn has_no_packages(manifest: &str) -> bool {
    manifest.chars().filter(|c| !c.is_whitespace()).collect::<String>().contains("\"packages\":[]")
}

fn preflight() -> Result {
    let toolchain = read("lean-toolchain")?;
    let lean = lean_pin(&toolchain).ok_or_else(|| failed("unreadable lean-toolchain"))?;
    // An elan shim downloads a missing toolchain from github.com on first use.
    if let Ok(out) = Command::new("elan").args(["toolchain", "list"]).output()
        && !String::from_utf8_lossy(&out.stdout).contains(toolchain.trim())
    {
        return Err(Stop::Blocked(format!("elan has no installed {}", toolchain.trim())));
    }
    require_version("lean", &version("lean")?, &format!("version {lean},"))?;
    require_version("lake", &version("lake")?, &format!("Lean version {lean})"))?;
    let pins = read("rust-toolchain.toml")?;
    let rust = pins
        .lines()
        .find_map(|line| line.strip_prefix("channel = \"")?.strip_suffix('"'))
        .ok_or_else(|| failed("unreadable rust-toolchain.toml"))?;
    require_version("cargo", &version("cargo")?, &format!("cargo {rust} "))?;
    if !has_no_packages(&read("lake-manifest.json")?) {
        return Err(Stop::Blocked(
            "lake-manifest.json lists packages that Lake would clone; stage and pin them first".into(),
        ));
    }
    // check_axioms is a Cargo binary.
    let fetched = offline_tool::fetch().status();
    if !fetched.is_ok_and(|s| s.success()) {
        return Err(Stop::Blocked("missing crate cache for Cargo.lock".into()));
    }
    Ok(())
}

fn run(mut cmd: Command, what: &str) -> Result {
    eprintln!("{what}");
    let status = cmd.status().map_err(|e| failed(format!("{what}: {e}")))?;
    if status.success() {
        Ok(())
    } else {
        Err(failed(format!("{what}: {status}")))
    }
}

fn lake(args: &[&str], dir: &Path) -> Command {
    let mut cmd = Command::new("lake");
    cmd.args(args).current_dir(dir);
    cmd
}

/// A fresh copy of the package with a false theorem at the end of the model.
fn planted_copy() -> Result<ScratchDir> {
    let scratch = ScratchDir::new("lean-proof").map_err(failed)?;
    for name in [
        "lean-toolchain",
        "lakefile.toml",
        "lake-manifest.json",
        "Challenge.lean",
        "PaperChannels.lean",
        "Stress.lean",
        MODEL,
    ] {
        fs::copy(name, scratch.path().join(name)).map_err(|e| failed(format!("{name}: {e}")))?;
    }
    let path = scratch.path().join(MODEL);
    let model = fs::read_to_string(&path).map_err(failed)?;
    fs::write(&path, model + PLANTED).map_err(failed)?;
    Ok(scratch)
}

fn check() -> Result {
    preflight()?;
    if env::var("PLANT").is_ok_and(|v| v == "1") {
        let copy = planted_copy()?;
        return run(lake(&["build"], copy.path()), "lake build of the planted copy");
    }
    let here = Path::new(".");
    run(lake(&["build"], here), "lake build")?;
    run(lake(&["build", "Stress"], here), "lake build Stress")?;
    // The audit rejects planted extra, shadowed and faked axiom reports on each run.
    run(cargo(&["run", "--quiet", "--bin", "check_axioms"]), "check_axioms")?;
    let copy = planted_copy()?;
    let out = lake(&["build"], copy.path()).output().map_err(failed)?;
    let log = String::from_utf8_lossy(&out.stdout) + String::from_utf8_lossy(&out.stderr);
    if out.status.success() || !log.contains("(1 : Nat) + 1 = 3") && !log.contains("1 + 1 = 3") {
        return Err(failed(format!("negative control: the false theorem was not rejected\n{log}")));
    }
    println!("Negative control: lake build rejected a planted false theorem");
    Ok(())
}

fn main() -> ExitCode {
    match check() {
        Ok(()) => {
            println!("lean-proof passed (Comparator not run)");
            ExitCode::SUCCESS
        }
        Err(Stop::Blocked(reason)) => {
            eprintln!("BLOCKED make lean-proof: {reason}");
            ExitCode::from(2)
        }
        Err(Stop::Failed(message)) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}
