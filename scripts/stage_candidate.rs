//! Build the pinned producer once and challenge its private archive handoff.
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::env;
use std::fs::{self, File};
use std::io::Write;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use verifyzimtohrli::hex::to_hex;
use verifyzimtohrli::json::parse_unique_value;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const SOURCE: &str = "torchzimtohrli-0.9.0.tar.gz";
const WHEEL: &str = "torchzimtohrli-0.9.0-py3-none-any.whl";
const MANIFEST: &str = "manifest.json";

fn digest(path: impl AsRef<Path>) -> Result<String> {
    Ok(to_hex(Sha256::digest(fs::read(path)?)))
}

fn private(path: &Path) -> Result<File> {
    Ok(File::options()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)?)
}

fn run(cmd: &mut Command) -> Result<()> {
    if !cmd.status()?.success() {
        return Err("candidate staging command failed".into());
    }
    Ok(())
}

fn output(cmd: &mut Command) -> Result<Vec<u8>> {
    let result = cmd.stderr(Stdio::inherit()).output()?;
    if !result.status.success() {
        return Err("candidate staging command failed".into());
    }
    Ok(result.stdout)
}

fn text(cmd: &mut Command) -> Result<String> {
    Ok(String::from_utf8(output(cmd)?)?
        .trim_end_matches('\n')
        .into())
}

fn producer(program: &str) -> Command {
    let mut cmd = Command::new("sh");
    cmd.args(["-c", r#"umask 077 && exec "$@""#, "producer", program])
        .env_remove("UV_CONFIG_FILE")
        .current_dir("candidate");
    cmd
}

fn build(temp: &Path, python: &str) -> Result<()> {
    let uv = || producer("uv");
    run(uv().args(["python", "install", python]))?;
    run(uv().args(["lock", "--check"]))?;
    run(uv().args(["sync", "--locked"]))?;
    let build = temp.join("package-build");
    run(uv().env("UV_PROJECT_ENVIRONMENT", &build).args([
        "sync",
        "--locked",
        "--offline",
        "--only-group",
        "build",
    ]))?;
    let package = || {
        let mut cmd = uv();
        cmd.args(["build", "--offline", "--no-build-isolation", "--python"])
            .arg(build.join("bin/python"));
        cmd
    };
    run(package().arg("--sdist"))?;
    run(package()
        .arg("--wheel")
        .arg(format!("dist/{SOURCE}"))
        .args(["--out-dir", "dist"]))?;

    let sums = temp.join("archives.sha256");
    run(Command::new("sh")
        .current_dir("candidate")
        .args(["-c", "sha256sum dist/*.tar.gz dist/*.whl"])
        .stdout(private(&sums)?))?;
    // Resolve the locked Linux venv's symlink to the base interpreter for the offline audit.
    let base = fs::canonicalize(text(uv().args([
        "run",
        "--locked",
        "--offline",
        "which",
        "python",
    ]))?)?;
    let cache = text(uv().args(["cache", "dir"]))?;
    let uid = text(Command::new("id").arg("-u"))?;
    let gid = text(Command::new("id").arg("-g"))?;
    run(producer("sudo")
        .args(["unshare", "--net", "--", "setpriv"])
        .args([format!("--reuid={uid}"), format!("--regid={gid}")])
        .args(["--clear-groups", "--no-new-privs", "env", "-i"])
        .args([
            format!("HOME={}", env::var("HOME")?),
            format!("PATH={}", env::var("PATH")?),
            format!("UV_PYTHON={}", base.display()),
            format!("UV_CACHE_DIR={cache}"),
        ])
        .args([
            "UV_OFFLINE=1",
            "OMP_NUM_THREADS=1",
            "MKL_NUM_THREADS=1",
            "uv",
            "run",
            "--locked",
            "--offline",
            "--no-sync",
            "python",
            "-I",
            "tools/check_dist.py",
        ])
        .stdout(private(&temp.join("producer.json"))?))?;
    run(Command::new("sha256sum")
        .current_dir("candidate")
        .args(["--check", "--status"])
        .arg(sums))
}

// The ZIP end record has a two-byte comment length followed by the comment.
fn change_comment(bytes: &mut Vec<u8>) -> Result<()> {
    let suffix = b"identity-control";
    let start = bytes.len().saturating_sub(22 + u16::MAX as usize);
    let pos = bytes[start..]
        .windows(22)
        .rposition(|record| record.starts_with(b"PK\x05\x06"))
        .ok_or("missing ZIP end record")?
        + start;
    let len = u16::from_le_bytes([bytes[pos + 20], bytes[pos + 21]]) as usize;
    if pos + 22 + len != bytes.len() {
        return Err("invalid ZIP comment length".into());
    }
    let new_len = u16::try_from(len + suffix.len())?;
    bytes[pos + 20..pos + 22].copy_from_slice(&new_len.to_le_bytes());
    bytes.extend_from_slice(suffix);
    Ok(())
}

fn main() -> Result<()> {
    env::set_current_dir(env::var("GITHUB_WORKSPACE")?)?;
    let temp = PathBuf::from(env::var("RUNNER_TEMP")?);
    let commit = env::var("PRODUCER")?;
    let lock = env::var("LOCK")?;
    let python = env::var("UV_PYTHON")?;
    run(Command::new("rustc").args(["--version", "--verbose"]))?;
    run(Command::new("rustup").args(["show", "active-toolchain"]))?;
    if text(Command::new("git").args(["-C", "candidate", "rev-parse", "HEAD"]))? != commit
        || digest("candidate/uv.lock")? != lock
    {
        return Err("producer commit or lock mismatch".into());
    }
    let reviewed = temp.join("reviewed");
    fs::DirBuilder::new().mode(0o700).create(&reviewed)?;
    run(Command::new("bash").args(["-o", "pipefail", "-c",
        r#"umask 077 && git -C candidate archive "$1" src/torchzimtohrli LICENSE THIRD_PARTY_NOTICES.md | tar -x -C "$2""#,
        "archive", &commit]).arg(&reviewed))?;
    run(Command::new("chmod").args(["-R", "a-w"]).arg(&reviewed))?;
    build(&temp, &python)?;

    let original = Path::new("candidate/dist");
    let stage = temp.join("staged-archives");
    fs::DirBuilder::new().mode(0o700).create(&stage)?;
    let report: Value = parse_unique_value(&fs::read(original.join(MANIFEST))?)?;
    if report["build"]["python"] != python {
        return Err("wrong producer Python".into());
    }
    let manifest = digest(original.join(MANIFEST))?;
    let source = digest(original.join(SOURCE))?;
    let wheel = digest(original.join(WHEEL))?;
    let restore = || -> Result<()> {
        for name in [MANIFEST, SOURCE, WHEEL] {
            fs::copy(original.join(name), stage.join(name))?;
        }
        Ok(())
    };
    let probe = |pin: &str| {
        let mut cmd = Command::new("target/debug/candidate");
        cmd.arg("--source-modules")
            .arg(reviewed.join("src/torchzimtohrli"))
            .arg(&stage)
            .args([pin, &commit, &lock, &source, &wheel]);
        cmd
    };
    restore()?;
    let matched = output(&mut probe(&manifest))?;
    let expected = json!({"schema":"candidate-identity-v1", "identity":"MATCH",
        "qualification":"UNMEASURED", "manifest_sha256":manifest, "commit":commit,
        "uv_lock_sha256":lock, "source_modules_checked":11, "sdist_sha256":source, "wheel_sha256":wheel});
    if parse_unique_value(&matched)? != expected {
        return Err("unexpected candidate identity".into());
    }
    private(&temp.join("match.json"))?.write_all(&matched)?;
    for file in ["LICENSE", "THIRD_PARTY_NOTICES.md"] {
        let notice = fs::read(reviewed.join(file))?;
        let sha = to_hex(Sha256::digest(&notice));
        if output(
            Command::new("tar")
                .arg("-xzOf")
                .arg(stage.join(SOURCE))
                .arg(format!("torchzimtohrli-0.9.0/{file}")),
        )? != notice
            || output(
                Command::new("unzip")
                    .arg("-p")
                    .arg(stage.join(WHEEL))
                    .arg(format!("torchzimtohrli-0.9.0.dist-info/licenses/{file}")),
            )? != notice
            || report["artifacts"]
                .as_array()
                .ok_or("missing artifacts")?
                .iter()
                .any(|a| a["metadata"]["licenses_sha256"][file] != sha)
        {
            return Err(format!("{file}: notice mismatch").into());
        }
    }

    let blocked = |pin: &str, detail: &str| -> Result<()> {
        let result = probe(pin).stderr(Stdio::inherit()).output()?;
        fs::File::options()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(temp.join("blocked.json"))?
            .write_all(&result.stdout)?;
        let expected = json!({"schema":"candidate-identity-v1", "identity":"BLOCKED",
            "qualification":"UNMEASURED", "detail":detail});
        if result.status.code() != Some(2)
            || parse_unique_value(&result.stdout)? != expected
        {
            return Err(format!("expected rejection: {detail}").into());
        }
        Ok(())
    };
    let restored = || -> Result<()> {
        restore()?;
        if output(&mut probe(&manifest))? != matched {
            return Err("restored candidate identity changed".into());
        }
        Ok(())
    };
    let write_manifest = |changed: &Value| -> Result<String> {
        let path = stage.join(MANIFEST);
        fs::write(&path, format!("{changed:#}\n"))?;
        digest(path)
    };
    for omit in [true, false] {
        let mut changed = report.clone();
        for artifact in changed["artifacts"]
            .as_array_mut()
            .ok_or("missing artifacts")?
        {
            let modules = artifact["module_sha256"]
                .as_object_mut()
                .ok_or("missing modules")?;
            if omit {
                modules.remove("_cuda_fused.py");
            } else {
                modules.insert("_cuda_fused.py".into(), json!("0".repeat(64)));
            }
        }
        let detail = if omit {
            format!("{SOURCE}: invalid module digests")
        } else {
            "_cuda_fused.py: SHA-256 mismatch".into()
        };
        blocked(&write_manifest(&changed)?, &detail)?;
        restored()?;
    }
    fs::copy(original.join(SOURCE), stage.join(WHEEL))?;
    blocked(&manifest, &format!("{WHEEL}: SHA-256 mismatch"))?;
    restored()?;

    let path = stage.join(WHEEL);
    let mut bytes = fs::read(&path)?;
    change_comment(&mut bytes)?;
    fs::write(&path, bytes)?;
    let mut changed = report;
    changed["artifacts"][1]["sha256"] = json!(digest(path)?);
    let new_pin = write_manifest(&changed)?;
    blocked(&manifest, "manifest.json: SHA-256 mismatch")?;
    blocked(
        &new_pin,
        &format!("{WHEEL}: manifest digest disagrees with archive pin"),
    )?;
    restored()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn producer_strips_ambient_uv_config_file() {
        let cmd = producer("uv");
        let envs: Vec<_> = cmd.get_envs().collect();
        assert!(
            envs.contains(&(OsStr::new("UV_CONFIG_FILE"), None)),
            "producer command must clear UV_CONFIG_FILE so pyproject.toml lock settings apply"
        );
    }

    #[test]
    fn zip_control_only_extends_the_comment() {
        let mut data = b"payloadPK\x05\x06".to_vec();
        data.extend([0; 16]);
        data.extend(b"\x03\x00old");
        let original = data.clone();
        change_comment(&mut data).unwrap();
        assert_eq!(data[..27], original[..27]);
        assert_eq!(&data[27..], b"\x13\x00oldidentity-control");
        data.pop();
        assert!(change_comment(&mut data).is_err());
    }
}
