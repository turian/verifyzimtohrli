//! Debian's rustc can build this small driver before the pinned Cargo is available.
//! Only the devbox path needs a private toolchain. Workers keep their installed one.

use std::env;
use std::error::Error;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, ExitCode};

#[path = "output.rs"]
#[allow(dead_code)]
mod output;
#[path = "receipt_dir.rs"]
#[allow(dead_code)]
mod receipt_dir;
#[path = "scratch_dir.rs"]
mod scratch_dir;

use scratch_dir::ScratchDir;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const RUST: &str = "1.100.1";
const CHARON_RUST: &str = "nightly-2026-11-25";

/// Run a program of the private toolchain in `home`.
fn private_command(home: &Path, program: &Path) -> Result<Command> {
    let cargo = home.join("cargo");
    let path = env::var_os("PATH").ok_or("missing PATH")?;
    let mut cmd = Command::new(program);
    cmd.env("CARGO_HOME", &cargo)
        .env("RUSTUP_HOME", home.join("rustup"))
        .env(
            "PATH",
            env::join_paths(
                [cargo.join("bin")]
                    .into_iter()
                    .chain(env::split_paths(&path)),
            )?,
        )
        .env("RUSTUP_DIST_SERVER", "https://static.rust-lang.org")
        .env_remove("RUSTUP_TOOLCHAIN")
        .env_remove("RUSTC")
        .env_remove("CARGO_BUILD_RUSTC");
    Ok(cmd)
}

// Read the trusted checkout's pins. The devbox image includes jq and sha256sum.
// No digest supplied alongside a staged executable authorizes its use.
fn pin(name: &str) -> Result<String> {
    let output = Command::new("jq")
        .args(["-er", "--arg", "name", name])
        .arg(
            r#"[.entries[] | select(.name == $name and .kind == "file")]
                 | select(length == 1) | .[0].sha256 | select(test("^[a-f0-9]{64}$"))"#,
        )
        .arg(".devbox/pinned-archives.json")
        .output()?;
    if !output.status.success() {
        return Err(format!("missing or invalid devbox pin for {name}").into());
    }
    Ok(String::from_utf8(output.stdout)?.trim().to_owned())
}

fn check(path: &Path, expected: &str) -> Result<()> {
    require_file(path)?;
    let output = Command::new("sha256sum")
        .stdin(fs::File::open(path)?)
        .output()?;
    let hash = std::str::from_utf8(&output.stdout)?
        .split_whitespace()
        .next();
    if !output.status.success() || hash != Some(expected) {
        return Err(format!("staged SHA-256 mismatch for {}", path.display()).into());
    }
    Ok(())
}

fn require_file(path: &Path) -> Result<()> {
    if path.symlink_metadata().is_ok_and(|m| m.is_file()) {
        return Ok(());
    }
    Err(format!("expected a regular staged file at {}", path.display()).into())
}

fn prepare(data: &Path, home: &Path) -> Result<Command> {
    for channel in [RUST, CHARON_RUST] {
        let name = format!("channel-rust-{channel}.toml");
        check(&data.join(&name), &pin(&name)?)?;
    }
    // The export carries data files without executable bits. Verify the exact
    // private copy before granting execute permission.
    let installer = home.join("rustup-init");
    let source = data.join("rustup-init");
    require_file(&source)?;
    fs::copy(source, &installer)?;
    check(&installer, &pin("rustup-init")?)?;
    fs::set_permissions(&installer, fs::Permissions::from_mode(0o700))?;
    output::note(format_args!("Installing Rust {RUST} for release verification"));
    let status = private_command(home, &installer)?
        .args([
            "-y",
            "--no-modify-path",
            "--default-toolchain",
            RUST,
            "--profile",
            "minimal",
        ])
        .status()?;
    if !status.success() {
        return Err(format!("pinned rustup-init exited with {status}").into());
    }
    let status = private_command(home, &home.join("cargo/bin/rustup"))?
        .args(["set", "auto-self-update", "disable"])
        .status()?;
    if !status.success() {
        return Err(format!("disabling rustup self-update failed with {status}").into());
    }
    private_command(home, &home.join("cargo/bin/cargo"))
}

fn run() -> Result<ExitCode> {
    receipt_dir::remove_old_receipt(&receipt_dir::out_dir_from_env(None))?;
    let scratch;
    let mut cargo = match env::var_os("DEVBOX_DATA_DIR") {
        None => Command::new("cargo"),
        Some(data) if data.is_empty() => return Err("empty DEVBOX_DATA_DIR".into()),
        Some(data) => {
            scratch = ScratchDir::new("release-rust")?;
            prepare(Path::new(&data), scratch.path())?
        }
    };
    let status = cargo
        .args(["run", "--locked", "--bin", "release_verify"])
        .status()?;
    Ok(ExitCode::from(status.code().unwrap_or(1) as u8))
}

fn main() -> ExitCode {
    run().unwrap_or_else(|error| {
        output::note(format_args!("BLOCKED Rust bootstrap failed: {error}"));
        ExitCode::from(2)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bootstrap_matches_both_toolchain_files() {
        assert!(
            include_str!("../rust-toolchain.toml")
                .lines()
                .any(|line| line == format!("channel = \"{RUST}\""))
        );
        assert!(
            include_str!("../extraction.toml")
                .lines()
                .any(|line| line == format!("rust = \"{CHARON_RUST}\""))
        );
        for name in [
            "rustup-init".to_string(),
            format!("channel-rust-{RUST}.toml"),
            format!("channel-rust-{CHARON_RUST}.toml"),
        ] {
            assert_eq!(pin(&name).unwrap().len(), 64);
        }
        assert!(pin("missing-pin").is_err());
    }

    #[test]
    fn staged_digest_binds_the_actual_bytes() {
        let scratch = ScratchDir::new("release-rust").unwrap();
        let input = scratch.path().join("input");
        let sha = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        assert!(check(&input, sha).is_err());
        fs::write(&input, b"abc").unwrap();
        check(&input, sha).unwrap();
        let link = scratch.path().join("link");
        std::os::unix::fs::symlink(&input, &link).unwrap();
        assert!(check(&link, sha).is_err());
        fs::write(&input, b"abd").unwrap();
        assert!(check(&input, sha).is_err());
    }
}
