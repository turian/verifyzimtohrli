//! Install a wheel in the disposable runner environment and run a pinned observer on it.
use super::{Result, sha256};
use serde::de::DeserializeOwned;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::{env, fs};
use verifyzimtohrli::json::parse_record;

#[path = "feed.rs"]
mod feed;
use feed::feed;
#[path = "restore_report.rs"]
mod restore_report;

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

    /// Install a wheel. After a control, [`Replay::restore_after`] puts the original back.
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

    /// Run the controls, then always restore the original wheel and check it again, even if a
    /// planted mistake failed to install or escaped. Report both failures if both fail.
    pub fn restore_after(
        &self,
        original: &[u8],
        controls: impl FnOnce() -> Result<()>,
        check: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        let controls = controls();
        let restored = self.install(original).and_then(|()| check());
        restore_report::join(controls, restored)
    }

    /// Send the inputs to the observer and return its report. `read` gives the digest of the
    /// inputs that the report names.
    pub fn observe<T: DeserializeOwned>(
        &self,
        raw: &[u8],
        wheel_pin: &str,
        read: impl FnOnce(&T) -> &str,
    ) -> Result<T> {
        let output = feed(
            Command::new(&self.python)
                .arg("-IB")
                .arg(&self.helper)
                .arg(&self.observer)
                .env("ZIMT_WHEEL_SHA256", wheel_pin)
                .stdout(Stdio::piped()),
            raw,
        )?;
        if !output.status.success() {
            return Err(format!("wheel provenance or observation failed {}", output.status).into());
        }
        let report = parse_record(&output.stdout)?;
        if read(&report) != sha256(raw) {
            return Err("the observer read different inputs".into());
        }
        Ok(report)
    }
}

#[test]
fn a_failed_restore_does_not_hide_the_failed_control() {
    let missing = PathBuf::from("/no/such/folder/wheel.whl");
    let replay =
        Replay { wheel: missing.clone(), python: missing.clone(), observer: missing.clone(), helper: missing };
    let controls = || Err("accepted a planted mistake".into());
    let error = replay.restore_after(b"wheel", controls, || Ok(())).unwrap_err().to_string();
    assert!(error.starts_with("control failed: accepted a planted mistake; restore also failed: "), "{error}");
    // The controls alone passing does not excuse a failed restore.
    assert!(replay.restore_after(b"wheel", || Ok(()), || Ok(())).is_err());
}
