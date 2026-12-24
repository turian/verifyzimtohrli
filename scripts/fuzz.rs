//! `make fuzz TARGET=... [RUNS=...]`: one bounded libFuzzer run of a verdict reader.
//!
//! The `Makefile` fetches the crates of both lockfiles first; this driver downloads
//! nothing. A missing tool or crate prints one `BLOCKED` line and exits 2. Before the
//! run, the same target is built with a planted mistake, which its seeds must expose.
//! See fuzz/harness.rs for what each target claims.
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Command, ExitCode, Stdio};
use std::{env, fs};

const NIGHTLY: &str = "nightly-2026-11-25";
/// A devbox without rustup runs cargo on the pinned nightly through this.
const BOX_NIGHTLY: &str = "/usr/local/bin/with-rust-nightly";
const CARGO_FUZZ: &str = "cargo-fuzz 0.13.2";
const TARGETS: [&str; 4] = ["comparison", "receipt", "reference_summary", "test_tally"];

enum Stop {
    Blocked(String),
    Failed(String),
}

/// Read `TARGET` and `RUNS`; an empty `RUNS` means 100000.
fn arguments(target: &str, runs: &str) -> Result<(&'static str, u64), String> {
    let target = TARGETS
        .into_iter()
        .find(|&name| name == target)
        .ok_or_else(|| format!("make fuzz needs TARGET= one of {}", TARGETS.join(", ")))?;
    let runs = match runs {
        "" => 100_000,
        text => text
            .parse()
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| format!("RUNS must be a positive number of runs, not {text:?}"))?,
    };
    Ok((target, runs))
}

/// The count libFuzzer reports after a run.
fn executed(line: &str) -> Option<u64> {
    line.strip_prefix("stat::number_of_executed_units:")?.trim().parse().ok()
}

/// Cargo on the pinned nightly: the box's wrapper where present, else rustup's `+`.
fn nightly_cargo(wrapper: &str) -> Command {
    let mut cmd = if Path::new(wrapper).is_file() {
        let mut cmd = Command::new(wrapper);
        cmd.arg("cargo");
        cmd
    } else {
        let mut cmd = Command::new("cargo");
        cmd.arg(format!("+{NIGHTLY}"));
        cmd
    };
    cmd.env_remove("RUSTUP_TOOLCHAIN");
    cmd
}

/// The wrapper must hold the pinned nightly; its sysroot is named after it.
fn pinned_sysroot(sysroot: &str) -> bool {
    Path::new(sysroot.trim()).file_name() == Some(format!("rust-{NIGHTLY}").as_ref())
}

fn cargo() -> Command {
    let mut cmd = nightly_cargo(BOX_NIGHTLY);
    cmd.env("RUSTUP_AUTO_INSTALL", "0")
        .env("CARGO_NET_OFFLINE", "true")
        .env_remove("MAKEFLAGS");
    cmd
}

fn succeeds(args: &[&str], missing: &str) -> Result<String, Stop> {
    match cargo().args(args).output() {
        Ok(output) if output.status.success() => {
            Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
        }
        _ => Err(Stop::Blocked(missing.to_owned())),
    }
}

fn run(target: &str, runs: u64) -> Result<(), Stop> {
    let failed = |e: std::io::Error| Stop::Failed(e.to_string());
    if env::consts::OS != "linux" {
        return Err(Stop::Blocked("make fuzz runs on a Linux devbox".into()));
    }
    succeeds(&["--version"], &format!("missing Rust toolchain {NIGHTLY}"))?;
    if Path::new(BOX_NIGHTLY).is_file() {
        let found = Command::new(BOX_NIGHTLY).args(["rustc", "--print", "sysroot"]).output();
        if !found.is_ok_and(|o| o.status.success() && pinned_sysroot(&String::from_utf8_lossy(&o.stdout))) {
            return Err(Stop::Blocked(format!("{BOX_NIGHTLY} does not run {NIGHTLY}")));
        }
    }
    let missing = format!("missing {CARGO_FUZZ} on {NIGHTLY}");
    if succeeds(&["fuzz", "--version"], &missing)? != CARGO_FUZZ {
        return Err(Stop::Blocked(missing));
    }
    succeeds(
        &["fetch", "--locked", "--offline", "--manifest-path", "fuzz/Cargo.toml"],
        "the crates of fuzz/Cargo.lock are not staged in CARGO_HOME",
    )?;
    let lock = fs::read("fuzz/Cargo.lock").map_err(failed)?;
    let seeds = format!("fuzz/seeds/{target}");
    let work = env::current_dir()
        .map_err(failed)?
        .join(format!("target/fuzz/{target}-{}", std::process::id()));
    let work = work.to_str().ok_or_else(|| Stop::Failed("non-UTF-8 path".into()))?;
    for dir in ["control", "corpus", "artifacts"] {
        fs::create_dir_all(format!("{work}/{dir}")).map_err(failed)?;
    }

    // The planted build must fail on its seeds, and through our own rule.
    let control = cargo()
        .args(["fuzz", "run", "--fuzz-dir", "fuzz", "--features", "planted"])
        .args(["--target-dir", "target/fuzz/planted", target, &seeds, "--", "-runs=0"])
        .arg(format!("-artifact_prefix={work}/control/"))
        .output()
        .map_err(failed)?;
    let log = String::from_utf8_lossy(&control.stderr);
    if control.status.success() || !log.contains("oracle:") {
        eprint!("{log}");
        return Err(Stop::Failed(format!("the planted mistake in {target} was not found")));
    }
    println!("fuzz: the planted mistake in {target} was found");

    let mut child = cargo()
        .args(["fuzz", "run", "--fuzz-dir", "fuzz", "--target-dir", "target/fuzz/build"])
        .args([target, &format!("{work}/corpus"), &seeds, "--"])
        .args([&format!("-runs={runs}"), "-max_len=8192", "-seed=1", "-print_final_stats=1"])
        .arg(format!("-artifact_prefix={work}/artifacts/"))
        .stderr(Stdio::piped())
        .spawn()
        .map_err(failed)?;
    let mut count = None;
    let output = child.stderr.take().ok_or_else(|| Stop::Failed("no fuzzer output".into()))?;
    for line in BufReader::new(output).split(b'\n') {
        let line = String::from_utf8_lossy(&line.map_err(failed)?).into_owned();
        eprintln!("{line}");
        count = executed(&line).or(count);
    }
    let status = child.wait().map_err(failed)?;
    if !status.success() {
        return Err(Stop::Failed(format!("{target} failed; see {work}/artifacts")));
    }
    if !count.is_some_and(|n| n >= runs) {
        return Err(Stop::Failed(format!("{target} ran {count:?} of {runs} inputs")));
    }
    if fs::read("fuzz/Cargo.lock").map_err(failed)? != lock {
        return Err(Stop::Failed("the run changed fuzz/Cargo.lock".into()));
    }
    println!("fuzz: PASS {target} after {runs} runs");
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let arg = |i: usize| args.get(i).map_or("", String::as_str);
    let result = arguments(arg(0), arg(1))
        .map_err(Stop::Blocked)
        .and_then(|(target, runs)| run(target, runs));
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(Stop::Blocked(why)) => {
            eprintln!("BLOCKED {why}");
            ExitCode::from(2)
        }
        Err(Stop::Failed(why)) => {
            eprintln!("fuzz: FAIL {why}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_run_is_bounded_and_the_target_is_named() {
        assert_eq!(arguments("receipt", "").unwrap(), ("receipt", 100_000));
        assert_eq!(arguments("comparison", "7").unwrap(), ("comparison", 7));
        for (target, runs) in [("", ""), ("alignment", ""), ("receipt", "0"), ("receipt", "-1")] {
            assert!(arguments(target, runs).is_err(), "{target} {runs}");
        }
        assert_eq!(executed("stat::number_of_executed_units: 100000"), Some(100_000));
        assert_eq!(executed("stat::average_exec_per_sec:     5"), None);
    }

    #[test]
    fn only_the_pinned_nightly_is_used() {
        assert!(pinned_sysroot(&format!("/usr/local/lib/devbox-verification/rust-{NIGHTLY}\n")));
        assert!(!pinned_sysroot("/usr/local/lib/devbox-verification/rust-nightly-2026-08-21"));
        assert!(!pinned_sysroot(""));
        assert_eq!(nightly_cargo("/nonexistent").get_program(), "cargo");
        assert_eq!(nightly_cargo(file!()).get_program(), file!());
    }

    #[test]
    fn every_target_is_declared_with_seeds() {
        let manifest = include_str!("../fuzz/Cargo.toml");
        for target in TARGETS {
            assert!(manifest.contains(&format!("path = \"fuzz_targets/{target}.rs\"")));
            let seeds = format!("{}/fuzz/seeds/{target}", env!("CARGO_MANIFEST_DIR"));
            assert!(fs::read_dir(seeds).unwrap().next().is_some());
        }
    }
}
