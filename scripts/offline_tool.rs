//! Commands that may not download. Std only, because `rustc` alone builds the programs
//! that share it: `make lean-proof` and `make extraction`.
use std::process::{Command, Stdio};

/// A toolchain manager may not install anything, Cargo stays offline, and the
/// repository's toolchain file wins over an inherited override.
pub fn command(program: &str) -> Command {
    let mut cmd = Command::new(program);
    cmd.env("RUSTUP_AUTO_INSTALL", "0")
        .env("CARGO_NET_OFFLINE", "true")
        .env_remove("RUSTUP_TOOLCHAIN");
    cmd
}

/// The trimmed output of a command that must succeed.
pub fn output(mut cmd: Command, what: &str) -> Result<String, String> {
    let out = cmd
        .stderr(Stdio::null())
        .output()
        .ok()
        .filter(|out| out.status.success())
        .ok_or_else(|| format!("missing tool {what}"))?;
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

pub fn version(tool: &str) -> Result<String, String> {
    let mut cmd = command(tool);
    cmd.arg("--version");
    output(cmd, tool)
}

pub fn cargo(args: &[&str]) -> Command {
    let mut cmd = command("cargo");
    cmd.args(args).args(["--locked", "--offline"]);
    cmd
}

/// Fails unless every crate of `Cargo.lock` is already here.
pub fn fetch() -> Command {
    cargo(&["fetch", "--quiet", "--target", "x86_64-unknown-linux-gnu"])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn no_command_can_download_or_change_toolchain() {
        for cmd in [command("cargo"), cargo(&["build"]), fetch()] {
            for (name, value) in [
                ("RUSTUP_AUTO_INSTALL", Some("0")),
                ("CARGO_NET_OFFLINE", Some("true")),
                ("RUSTUP_TOOLCHAIN", None),
            ] {
                let set = cmd.get_envs().find(|(key, _)| *key == OsStr::new(name));
                assert_eq!(set.map(|(_, v)| v), Some(value.map(OsStr::new)), "{name}");
            }
        }
        for cmd in [cargo(&["build"]), fetch()] {
            for flag in ["--locked", "--offline"] {
                assert!(cmd.get_args().any(|arg| arg == flag), "{flag}");
            }
        }
        assert_eq!(
            version("no-such-tool"),
            Err("missing tool no-such-tool".into())
        );
    }
}
