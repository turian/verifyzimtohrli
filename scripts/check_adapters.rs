//! Hosted checks for the Python adapters and installed CPU wheel.
#[path = "../adapters/odaq/crosscheck.rs"]
mod crosscheck;
mod odaq_calls;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::env;
use std::fs::{self, File};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::process::{self, Command, ExitCode, Stdio};

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

fn checked(cmd: &mut Command) -> Result {
    let status = cmd.status()?;
    if !status.success() {
        process::exit(status.code().unwrap_or(1));
    }
    Ok(())
}

fn text(cmd: &mut Command) -> Result<String> {
    let out = cmd.stderr(Stdio::inherit()).output()?;
    if !out.status.success() {
        process::exit(out.status.code().unwrap_or(1));
    }
    Ok(String::from_utf8(out.stdout)?.trim_end_matches('\n').into())
}

fn python() -> Result {
    for version in ["3.11.18", "3.12.16", "3.13.18", "3.14.10", "3.15.2"] {
        checked(Command::new("uv").args(["python", "install", version]))?;
        let interpreter =
            text(Command::new("uv").args(["python", "find", "--managed-python", version]))?;
        for suite in [
            "-V",
            "adapters/odaq/test_stage.py",
            "adapters/reference/test_dispatch.py",
        ] {
            checked(Command::new(&interpreter).args(["-I", "-B", suite]))?;
        }
    }
    Ok(())
}

fn digest(path: &Path) -> Result<String> {
    Ok(format!("{:x}", Sha256::digest(fs::read(path)?)))
}

// Recompute the four digests independently of the replay writer.
fn receipts(root: &Path) -> Result<bool> {
    let archive: Value = serde_json::from_slice(&fs::read(root.join("match.json"))?)?;
    let replay: Value =
        serde_json::from_slice(&fs::read(root.join("candidate-wheel-replay.json"))?)?;
    let expected = json!({
        "first": digest(&root.join("candidate-controls-first.json"))?,
        "second": digest(&root.join("candidate-controls-second.json"))?,
        "batched": digest(&root.join("candidate-controls-batched.json"))?,
        "batch_order": digest(&root.join("candidate-controls-batched.json.batch-order.json"))?,
    });
    Ok(replay["schema"] == "installed-wheel-replay-v1"
        && archive["identity"] == "MATCH"
        && replay["archive"] == archive
        && replay["receipts_sha256"] == expected)
}

fn private(path: &Path) -> Result<File> {
    Ok(File::options()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)?)
}

// Check the original file descriptors without forwarding diagnostics to the job log.
fn silent(cmd: &mut Command, root: &Path) -> Result {
    let stdout = private(&root.join("torch-stdout"))?;
    let stderr = private(&root.join("torch-stderr"))?;
    let status = cmd
        .stdout(stdout.try_clone()?)
        .stderr(stderr.try_clone()?)
        .status()?;
    if !status.success() {
        return Err("Private Torch replay failed".into());
    }
    if stdout.metadata()?.len() != 0 || stderr.metadata()?.len() != 0 {
        return Err("Private Torch replay was not silent".into());
    }
    Ok(())
}

fn torch(root: &Path) -> Result {
    let pin = fs::read_to_string(root.join("manifest.sha256"))?;
    let pin = pin.trim_end_matches('\n');
    let archive: Value = serde_json::from_slice(&fs::read(root.join("match.json"))?)?;
    let wheel = archive["wheel_sha256"]
        .as_str()
        .ok_or("missing wheel digest")?;
    let venv = root.join("candidate-wheel");
    let pending = root.join("torch.pending");
    let uid = text(Command::new("id").arg("-u"))?;
    let gid = text(Command::new("id").arg("-g"))?;
    let mut replay = Command::new("sudo");
    replay
        .args([
            "unshare",
            "--net",
            "--",
            "setpriv",
            "--reuid",
            &uid,
            "--regid",
            &gid,
            "--clear-groups",
            "--no-new-privs",
            "env",
            "-i",
        ])
        .arg(format!("HOME={}", env::var("HOME")?))
        .arg(format!("PATH={}", env::var("PATH")?))
        .args(["OMP_NUM_THREADS=1", "MKL_NUM_THREADS=1"])
        .arg(format!("VIRTUAL_ENV={}", venv.display()))
        .arg(format!("ZIMT_WHEEL_SHA256={wheel}"))
        .arg("ZIMT_ODAQ_DEVICE=cpu")
        .arg("ZIMT_OBSERVE_CALLS=1")
        .arg(venv.join("bin/python"))
        .arg("-IB")
        .arg(venv.join("verify-wheel.py"))
        .arg("candidate/benchmarks/odaq.py")
        .arg(root.join("odaq"))
        .arg(pin)
        .arg(&pending);
    silent(&mut replay, root)?;

    // The launcher observed the calls. Independently check the operands
    // and exact returned channels before accepting its pending predictions.
    odaq_calls::check(
        &root.join("odaq"),
        &pending,
        &root.join("torch.pending.calls.json"),
    )?;
    let receipt = root.join("torch.pending.installed.json");
    let proof = digest(&receipt)?;
    let score = root.join("torch.json");
    fs::hard_link(pending, &score)?;
    let manifest = root.join("odaq/manifest.json");
    checked(
        Command::new("target/debug/odaq")
            .arg(&manifest)
            .arg(pin)
            .arg(&score)
            .stdout(private(&root.join("torch-summary.json"))?),
    )?;
    checked(
        Command::new("target/debug/odaq")
            .arg("compare")
            .arg(manifest)
            .arg(pin)
            .arg(root.join("zimt/odaq.json"))
            .arg(score)
            .arg(root.join("odaq-worst.json"))
            .arg("--installed")
            .arg(receipt)
            .arg(proof)
            .arg(wheel)
            .arg("cpu"),
    )
}

fn main() -> Result<ExitCode> {
    let root = PathBuf::from(env::var("RUNNER_TEMP")?);
    match env::args().nth(1).as_deref() {
        Some("python") => python()?,
        Some("receipts") => {
            if !matches!(receipts(&root), Ok(true)) {
                eprintln!("BLOCKED CPU replay archive or receipt mismatch");
                return Ok(ExitCode::from(2));
            }
        }
        Some("torch") => torch(&root)?,
        Some("crosscheck") => {
            if let Err(reason) = crosscheck::check(
                &root,
                Path::new("candidate/.venv/bin/python"),
                Path::new("observers/tools/verification/observe_ranks.py"),
            ) {
                eprintln!("{reason}");
                return Ok(ExitCode::FAILURE);
            }
        }
        _ => return Err("usage: check_adapters python|receipts|torch|crosscheck".into()),
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
#[path = "../tests/support/mod.rs"]
mod support;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn receipt_binds_archive_and_every_file() -> Result {
        let dir = support::Scratch::new();
        let root = &dir.0;
        let archive = json!({"identity":"MATCH", "wheel_sha256":"wheel"});
        fs::write(root.join("match.json"), archive.to_string())?;
        let path = root.join("candidate-wheel-replay.json");
        let replay = json!({
            "schema":"installed-wheel-replay-v1", "archive":archive,
            "receipts_sha256":{
                "first":"a7937b64b8caa58f03721bb6bacf5c78cb235febe0e70b1b84cd99541461a08e",
                "second":"16367aacb67a4a017c8da8ab95682ccb390863780f7114dda0a0e0c55644c7c4",
                "batched":"8425f902b3b0be3e8e9e528485bd05cd114f96d3d7d715e49be5fa3f440e6fc2",
                "batch_order":"3d2b08a7ff02692237bdf85132e7963badf93e48b8aaf69b44df10fddb1b9f7f"
            }
        });
        fs::write(&path, replay.to_string())?;
        let files = [
            ("first.json", "first"),
            ("second.json", "second"),
            ("batched.json", "batched"),
            ("batched.json.batch-order.json", "batch_order"),
        ];
        for (name, content) in files {
            fs::write(root.join(format!("candidate-controls-{name}")), content)?;
        }
        assert!(receipts(root)?);
        for (name, content) in files {
            let file = root.join(format!("candidate-controls-{name}"));
            fs::write(&file, "changed")?;
            assert!(!receipts(root)?);
            fs::write(file, content)?;
        }
        fs::write(&path, format!("{replay}\n{replay}"))?;
        assert!(receipts(root).is_err());
        fs::write(&path, replay.to_string())?;
        assert!(receipts(root)?);
        fs::write(root.join("match.json"), r#"{"identity":"MATCH"}"#)?;
        assert!(!receipts(root)?);
        Ok(())
    }

    #[test]
    fn private_replay_requires_success_and_two_silent_streams() -> Result {
        for (script, ok) in [
            ("true", true),
            ("false", false),
            ("echo private", false),
            ("echo private >&2", false),
        ] {
            let dir = support::Scratch::new();
            assert_eq!(
                silent(Command::new("sh").args(["-c", script]), &dir.0).is_ok(),
                ok
            );
        }
        Ok(())
    }
}
