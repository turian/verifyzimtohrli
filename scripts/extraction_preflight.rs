//! Name the first missing tool or staged input of `make extraction`, then run it offline.
//!
//! Std only, so `rustc` can build it before any crate is available. A missing tool or
//! input prints one BLOCKED line and exits 2. A verifier that does not build prints
//! FAILED and exits 1. `release_verify --extraction` verifies the bytes of the staged
//! inputs against the repository pins and runs the proof.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

const BWRAP: &str = "bubblewrap 0.13.1";
const COMPONENTS: [&str; 3] = ["rustc-dev", "rust-src", "llvm-tools"];

type Result<T = ()> = std::result::Result<T, String>;

/// Why we stopped before the proof: a missing input, or a fault in our own code.
#[derive(Debug, PartialEq)]
enum Stop {
    Blocked(String),
    Failed(String),
}

/// The quoted value of `key = "..."` in one of our pin files.
fn pin<'a>(text: &'a str, key: &str) -> Result<&'a str> {
    text.lines()
        .find_map(|line| {
            line.strip_prefix(key)?
                .strip_prefix(" = \"")?
                .strip_suffix('"')
        })
        .ok_or_else(|| format!("unreadable pin {key:?}"))
}

fn read(path: &str) -> Result<String> {
    fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))
}

fn command(program: &str) -> Command {
    let mut cmd = Command::new(program);
    // Never let a toolchain manager download.
    cmd.env("RUSTUP_AUTO_INSTALL", "0")
        .env("CARGO_NET_OFFLINE", "true");
    cmd
}

fn output(mut cmd: Command, what: &str) -> Result<String> {
    let out = cmd
        .stderr(Stdio::null())
        .output()
        .ok()
        .filter(|out| out.status.success())
        .ok_or_else(|| format!("missing tool {what}"))?;
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

fn version(tool: &str) -> Result<String> {
    let mut cmd = command(tool);
    cmd.arg("--version");
    output(cmd, tool)
}

fn require_components(installed: &str, toolchain: &str) -> Result {
    for name in COMPONENTS {
        if !installed.lines().any(|line| line.starts_with(name)) {
            return Err(format!("missing component {name} of Rust {toolchain}"));
        }
    }
    Ok(())
}

fn require_bwrap(found: &str) -> Result {
    if found == BWRAP {
        Ok(())
    } else {
        Err(format!(
            "wrong version of bwrap: found {found:?}, need {BWRAP:?}"
        ))
    }
}

fn input_dir(name: &str, what: &str) -> Result<PathBuf> {
    env::var_os(name)
        .map(PathBuf::from)
        .filter(|dir| dir.is_absolute() && dir.is_dir())
        .ok_or_else(|| format!("missing input {name} (absolute directory with {what})"))
}

fn require_cache(dir: &Path) -> Result {
    let found = fs::read_dir(dir).is_ok_and(|entries| {
        entries
            .flatten()
            .any(|e| e.path().extension().is_some_and(|x| x == "ltar"))
    });
    if found {
        Ok(())
    } else {
        Err(format!(
            "missing input: no Mathlib .ltar file in MATHLIB_CACHE_DIR {}",
            dir.display()
        ))
    }
}

/// Returns the sandbox whose version we checked, so that the proof uses that one.
fn preflight() -> Result<String> {
    if env::consts::OS != "linux" {
        return Err("it runs on a Linux devbox".into());
    }
    let toolchains = read("rust-toolchain.toml")?;
    let rust = pin(&toolchains, "channel")?;
    let extraction = read("extraction.toml")?;
    let nightly = pin(&extraction, "rust")?;

    let cargo = version("cargo")?;
    if !cargo.starts_with(&format!("cargo {rust} ")) {
        return Err(format!(
            "wrong version of cargo: found {cargo:?}, need {rust}"
        ));
    }
    for tool in ["git", "tar", "sha256sum", "tee", "mktemp"] {
        version(tool)?;
    }
    let lean = pin(&extraction, "version")?;
    if !Path::new(&format!(
        "/usr/local/lib/devbox-trees/lean-{lean}-linux/bin/lake"
    ))
    .is_file()
    {
        version("zstd")?;
    }

    let mut list = command("rustup");
    list.args(["component", "list", "--installed", "--toolchain", nightly]);
    let installed = output(list, &format!("rustup toolchain {nightly}"))?;
    require_components(&installed, nightly)?;
    // Without rustup's shim, `rustc` ignores the override and Charon gets the wrong one.
    let mut rustc = command("rustc");
    rustc.arg("-vV").env("RUSTUP_TOOLCHAIN", nightly);
    if !output(rustc, "rustc")?.contains("-nightly") {
        return Err(format!(
            "rustc on PATH is not rustup's and cannot select {nightly}"
        ));
    }

    let bwrap = env::var("COMPARATOR_BWRAP")
        .ok()
        .filter(|path| !path.is_empty())
        .unwrap_or_else(|| {
            let fixed = "/opt/lean-check/bin/bwrap";
            if Path::new(fixed).is_file() {
                fixed.into()
            } else {
                "bwrap".into()
            }
        });
    require_bwrap(&version(&bwrap)?)?;
    let bwrap = if bwrap.contains('/') {
        bwrap
    } else {
        env::split_paths(&env::var_os("PATH").unwrap_or_default())
            .map(|dir| dir.join(&bwrap))
            .find(|path| path.is_file())
            .and_then(|path| path.to_str().map(str::to_owned))
            .ok_or("missing tool bwrap")?
    };

    let data = input_dir("DEVBOX_DATA_DIR", "the pinned archive export of this commit")?;
    if !data.join("pinned-archives.receipt.json").is_file() {
        return Err("missing input pinned-archives.receipt.json in DEVBOX_DATA_DIR".into());
    }
    require_cache(&input_dir(
        "MATHLIB_CACHE_DIR",
        "the Mathlib .ltar cache",
    )?)?;
    Ok(bwrap)
}

fn cargo(args: &[&str]) -> Command {
    let mut cmd = command("cargo");
    cmd.args(args)
        .args(["--locked", "--offline"])
        .env_remove("RUSTUP_TOOLCHAIN");
    cmd
}

/// Only a failed fetch blocks. With the crates present, a failed build is our fault.
fn fetch_and_build(mut fetch: Command, mut build: Command) -> std::result::Result<(), Stop> {
    if !fetch.status().is_ok_and(|s| s.success()) {
        return Err(Stop::Blocked("missing crate cache for Cargo.lock".into()));
    }
    if !build.status().is_ok_and(|s| s.success()) {
        return Err(Stop::Failed(
            "the verifier binaries did not build offline".into(),
        ));
    }
    Ok(())
}

fn build() -> std::result::Result<(), Stop> {
    let fetch = cargo(&["fetch", "--quiet", "--target", "x86_64-unknown-linux-gnu"]);
    let mut args = vec!["build", "--quiet"];
    for bin in [
        "release_verify",
        "toolchains",
        "check_extraction",
        "check_axioms",
        "check_kernels",
    ] {
        args.extend(["--bin", bin]);
    }
    fetch_and_build(fetch, cargo(&args))
}

fn main() -> ExitCode {
    let ready = preflight()
        .map_err(Stop::Blocked)
        .and_then(|bwrap| build().map(|()| bwrap));
    let status = ready.and_then(|bwrap| {
        command("target/debug/release_verify")
            .arg("--extraction")
            .env("COMPARATOR_BWRAP", bwrap)
            .env_remove("RUSTUP_TOOLCHAIN")
            .status()
            .map_err(|e| Stop::Blocked(format!("release_verify did not start: {e}")))
    });
    match status {
        Ok(status) => ExitCode::from(status.code().and_then(|c| c.try_into().ok()).unwrap_or(1)),
        Err(Stop::Blocked(reason)) => {
            eprintln!("BLOCKED make extraction: {reason}");
            ExitCode::from(2)
        }
        Err(Stop::Failed(reason)) => {
            eprintln!("make extraction FAILED: {reason}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pins_are_read_from_the_repository_files() {
        let extraction = include_str!("../extraction.toml");
        assert!(pin(extraction, "rust").unwrap().starts_with("nightly-"));
        assert_eq!(pin(extraction, "version").unwrap(), "4.36.0");
        assert!(pin(include_str!("../rust-toolchain.toml"), "channel").is_ok());
        assert!(pin(extraction, "absent").is_err());
    }

    #[test]
    fn only_a_failed_fetch_blocks_the_build() {
        let run = |fetch, build| fetch_and_build(Command::new(fetch), Command::new(build));
        assert_eq!(run("true", "true"), Ok(()));
        assert!(matches!(run("false", "true"), Err(Stop::Blocked(_))));
        assert!(matches!(run("true", "false"), Err(Stop::Failed(_))));
    }

    #[test]
    fn a_missing_component_or_wrong_sandbox_blocks() {
        let installed = "llvm-tools-x86_64-unknown-linux-gnu\nrust-src\n\
                         rustc-dev-x86_64-unknown-linux-gnu\n";
        require_components(installed, "n").unwrap();
        for name in COMPONENTS {
            assert!(require_components(&installed.replace(name, "other"), "n").is_err());
        }
        require_bwrap(BWRAP).unwrap();
        assert!(require_bwrap("bubblewrap 0.9.0").is_err());
    }
}
