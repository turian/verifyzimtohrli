//! Name the first missing tool or staged input of `make extraction`, then run it offline.
//!
//! Std only, so `rustc` can build it before any crate is available. A missing tool or
//! input prints one BLOCKED line and exits 2. A verifier that does not build prints
//! FAILED and exits 1. `release_verify --extraction` verifies the bytes of the staged
//! inputs against the repository pins and runs the proof. On a devbox that carries the
//! pinned Aeneas we use its programs and compiled Lean library instead of staged inputs.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

const BWRAP: &str = "bubblewrap 0.13.1";
const COMPONENTS: [&str; 3] = ["rustc-dev", "rust-src", "llvm-tools"];
/// Present on a devbox that carries Aeneas, Charon and their compiled Lean library.
const BOX_AENEAS: &str = "/usr/local/bin/with-aeneas";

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

/// The box's programs must be the ones `extraction.toml` pins.
fn require_box_tools(release: &str, nightly: &str, found: [&str; 3]) -> Result {
    let [sysroot, aeneas, charon] = found;
    if Path::new(sysroot).file_name() != Some(format!("rust-{nightly}").as_ref()) {
        return Err(format!(
            "wrong version of Rust under with-aeneas: need {nightly}"
        ));
    }
    if aeneas != format!("aeneas {release}") {
        return Err(format!(
            "wrong version of aeneas: found {aeneas:?}, need {release}"
        ));
    }
    if charon != nightly {
        return Err(format!(
            "wrong version of charon: built for {charon:?}, need {nightly}"
        ));
    }
    Ok(())
}

fn boxed(args: &[&str]) -> Result<String> {
    let mut cmd = command(BOX_AENEAS);
    cmd.args(args);
    output(cmd, args[0])
}

fn box_archive(release: &str) -> PathBuf {
    format!("/usr/local/lib/devbox-trees/aeneas-{release}/aeneas.tar").into()
}

fn box_tools(extraction: &str) -> Result {
    let release = pin(extraction, "release")?;
    let nightly = pin(extraction, "rust")?;
    let sysroot = boxed(&["rustc", "--print", "sysroot"])?;
    let aeneas = boxed(&["aeneas", "-version"])?;
    let charon = boxed(&["charon", "toolchain-version"])?;
    require_box_tools(release, nightly, [&sysroot, &aeneas, &charon])?;
    let lean = pin(extraction, "version")?;
    for (tool, mark) in [
        ("lean", format!("version {lean},")),
        ("lake", format!("Lean version {lean})")),
    ] {
        let found = version(tool)?;
        if !found.contains(&mark) {
            return Err(format!(
                "wrong version of {tool}: found {found:?}, need {lean}"
            ));
        }
    }
    if !box_archive(release).is_file() {
        return Err("missing the box's pinned Aeneas archive".into());
    }
    Ok(())
}

/// What a staged worker needs instead: rustup with Charon's nightly.
fn rustup_tools(extraction: &str) -> Result {
    let nightly = pin(extraction, "rust")?;
    let lean = pin(extraction, "version")?;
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
    Ok(())
}

/// Returns the sandbox whose version we checked, so that the proof uses that one.
fn preflight(on_box: bool) -> Result<String> {
    if env::consts::OS != "linux" {
        return Err("it runs on a Linux devbox".into());
    }
    let toolchains = read("rust-toolchain.toml")?;
    let rust = pin(&toolchains, "channel")?;
    let extraction = read("extraction.toml")?;

    let cargo = version("cargo")?;
    if !cargo.starts_with(&format!("cargo {rust} ")) {
        return Err(format!(
            "wrong version of cargo: found {cargo:?}, need {rust}"
        ));
    }
    for tool in ["git", "tar", "sha256sum", "tee", "mktemp"] {
        version(tool)?;
    }
    if on_box {
        box_tools(&extraction)?;
    } else {
        rustup_tools(&extraction)?;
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

    if !on_box {
        let data = input_dir(
            "DEVBOX_DATA_DIR",
            "the pinned archive export of this commit",
        )?;
        if !data.join("pinned-archives.receipt.json").is_file() {
            return Err("missing input pinned-archives.receipt.json in DEVBOX_DATA_DIR".into());
        }
        require_cache(&input_dir("MATHLIB_CACHE_DIR", "the Mathlib .ltar cache")?)?;
    }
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

/// Run the proof in a disposable Lake package without dependencies. Aeneas and Mathlib
/// come compiled from the box's `LEAN_PATH`, which `lake env` keeps.
fn box_proof(bwrap: &str) -> std::result::Result<ExitCode, Stop> {
    let io = |e: std::io::Error| Stop::Blocked(format!("cannot prepare the proof: {e}"));
    let extraction = read("extraction.toml").map_err(Stop::Blocked)?;
    let release = pin(&extraction, "release").map_err(Stop::Blocked)?;
    let mut mktemp = command("mktemp");
    mktemp.arg("-d");
    let temp = PathBuf::from(output(mktemp, "mktemp").map_err(Stop::Blocked)?);
    let pinned = temp.join("pinned");
    let backend = temp.join("aeneas-release/backends/lean");
    fs::create_dir(&pinned).map_err(io)?;
    fs::create_dir_all(&backend).map_err(io)?;

    // The archive names the Lean and Mathlib that the box's library was built from.
    let mut tar = command("tar");
    tar.arg("-xf")
        .arg(box_archive(release))
        .arg("-C")
        .arg(&pinned)
        .args(["--wildcards", "*backends/lean/lake-manifest.json"])
        .arg("*backends/lean/lean-toolchain");
    let mut check = command("target/debug/toolchains");
    check
        .arg("backend")
        .env("AENEAS_BACKEND", pinned.join("backends/lean"));
    for mut cmd in [tar, check] {
        if !cmd.status().is_ok_and(|s| s.success()) {
            return Err(Stop::Blocked(
                "the box's Aeneas archive does not match extraction.toml".into(),
            ));
        }
    }

    for file in ["lake-manifest.json", "lean-toolchain"] {
        fs::copy(file, backend.join(file)).map_err(io)?;
    }
    fs::write(
        backend.join("lakefile.toml"),
        "name = \"verifyzimtohrli\"\n",
    )
    .map_err(io)?;
    let mut sum = command("sha256sum");
    sum.arg("lake-manifest.json").current_dir(&backend);
    let sum = output(sum, "sha256sum").map_err(Stop::Blocked)?;
    fs::write(temp.join("backend.sha256"), sum + "\n").map_err(io)?;

    let status = command(BOX_AENEAS)
        .arg(
            env::current_dir()
                .map_err(io)?
                .join("target/debug/check_extraction"),
        )
        .env("RUNNER_TEMP", &temp)
        .env("AENEAS_BACKEND", &backend)
        .env("COMPARATOR_BWRAP", bwrap)
        .status()
        .map_err(|e| Stop::Blocked(format!("check_extraction did not start: {e}")))?;
    if !status.success() {
        return Err(Stop::Failed(format!("check_extraction: {status}")));
    }
    println!("make extraction passed");
    Ok(ExitCode::SUCCESS)
}

fn main() -> ExitCode {
    let on_box = Path::new(BOX_AENEAS).is_file();
    let ready = preflight(on_box)
        .map_err(Stop::Blocked)
        .and_then(|bwrap| build().map(|()| bwrap));
    let status = ready.and_then(|bwrap| {
        if on_box {
            return box_proof(&bwrap);
        }
        command("target/debug/release_verify")
            .arg("--extraction")
            .env("COMPARATOR_BWRAP", bwrap)
            .env_remove("RUSTUP_TOOLCHAIN")
            .status()
            .map(|s| ExitCode::from(s.code().and_then(|c| c.try_into().ok()).unwrap_or(1)))
            .map_err(|e| Stop::Blocked(format!("release_verify did not start: {e}")))
    });
    match status {
        Ok(code) => code,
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
    fn only_the_pinned_box_tools_are_used() {
        let good = [
            "/x/rust-nightly-2026-01-02",
            "aeneas r1",
            "nightly-2026-01-02",
        ];
        require_box_tools("r1", "nightly-2026-01-02", good).unwrap();
        for i in 0..good.len() {
            let mut wrong = good;
            wrong[i] = "other";
            assert!(require_box_tools("r1", "nightly-2026-01-02", wrong).is_err());
        }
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
