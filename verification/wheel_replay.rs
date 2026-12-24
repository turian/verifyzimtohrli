//! Install a wheel in the disposable runner environment and run a pinned observer on it.
use super::{Result, sha256};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::{env, fs};

/// `verify_wheel.py` from torchzimtohrli, which checks the installed files first.
const HELPER_PIN: &str = "171b29634c3c18ff128652cb959dbd2f632f5c622e054040701f0859f8940d9e";

pub struct Replay {
    wheel: PathBuf,
    python: PathBuf,
    observer: PathBuf,
    helper: PathBuf,
}

/// Take the version from a file name such as `torchzimtohrli-0.9.5-py3-none-any.whl`.
pub fn version(name: &str) -> Option<&str> {
    let version = name
        .strip_prefix("torchzimtohrli-")?
        .strip_suffix("-py3-none-any.whl")?;
    (!version.is_empty() && !version.contains(['-', '/'])).then_some(version)
}

impl Replay {
    /// Bind the wheel in the runner environment to an observer with this digest.
    pub fn new(tools: &Path, observer: &str, observer_pin: &str, wheel: &str) -> Result<Self> {
        let venv = PathBuf::from(env::var_os("VIRTUAL_ENV").ok_or("missing VIRTUAL_ENV")?);
        let temp = PathBuf::from(env::var_os("RUNNER_TEMP").ok_or("missing RUNNER_TEMP")?);
        if !temp.is_absolute() || venv != temp.join("env") || venv.is_symlink() {
            return Err("requires the disposable runner venv".into());
        }
        let replay = Self {
            wheel: venv.join(wheel),
            python: venv.join("bin/python"),
            observer: tools.join(observer),
            helper: tools.join("verify_wheel.py"),
        };
        if sha256(&fs::read(&replay.observer)?) != observer_pin
            || sha256(&fs::read(&replay.helper)?) != HELPER_PIN
        {
            return Err("observer or helper pin mismatch".into());
        }
        Ok(replay)
    }

    pub fn wheel(&self) -> Result<Vec<u8>> {
        Ok(fs::read(&self.wheel)?)
    }

    pub fn install(&self, bytes: &[u8]) -> Result<()> {
        fs::write(&self.wheel, bytes)?;
        let status = Command::new("uv")
            .args(["pip", "install", "--no-cache", "--no-index", "--no-deps"])
            .args(["--reinstall", "--python"])
            .arg(&self.python)
            .arg(&self.wheel)
            .status()?;
        if !status.success() {
            return Err(format!("failed wheel installation {status}").into());
        }
        Ok(())
    }

    /// Send the inputs to the observer and return its report.
    pub fn observe(&self, raw: &[u8], wheel_pin: &str) -> Result<Vec<u8>> {
        let mut child = Command::new(&self.python)
            .arg("-IB")
            .arg(&self.helper)
            .arg(&self.observer)
            .env("ZIMT_WHEEL_SHA256", wheel_pin)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        child
            .stdin
            .take()
            .ok_or("missing observer stdin")?
            .write_all(raw)?;
        let output = child.wait_with_output()?;
        if !output.status.success() {
            return Err(format!("wheel provenance or observation failed {}", output.status).into());
        }
        Ok(output.stdout)
    }
}
