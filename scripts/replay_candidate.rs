//! replay_candidate STAGED_ARCHIVES VERIFIED_MATCH.json, after the native fixture replay.
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::env;
use std::fs::{self, File};
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Output};
use verifyzimtohrli::json::parse_unique_value;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const WHEEL: &str = "torchzimtohrli-0.9.0-py3-none-any.whl";

fn digest(path: impl AsRef<Path>) -> Result<String> {
    Ok(format!("{:x}", Sha256::digest(fs::read(path)?)))
}

fn private(path: &Path) -> Result<File> {
    Ok(File::options()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)?)
}

fn text(cmd: &mut Command) -> Result<String> {
    let result = cmd.output()?;
    if !result.status.success() {
        return Err("checkout or review directory unavailable".into());
    }
    Ok(String::from_utf8(result.stdout)?
        .trim_end_matches('\n')
        .into())
}

fn offline(program: impl AsRef<Path>, work: &Path) -> Command {
    let mut cmd = Command::new("sh");
    cmd.args(["-c", r#"umask 077 && exec "$@""#, "replay"])
        .arg(program.as_ref())
        .env_remove("UV_CONFIG_FILE")
        .env("UV_PROJECT_ENVIRONMENT", work)
        .env("UV_PYTHON", "3.13.18")
        .env("UV_OFFLINE", "1");
    cmd
}

fn logged(cmd: &mut Command, log: &Path, reason: &str) -> Result<()> {
    let file = private(log)?;
    if !cmd
        .stdout(file.try_clone()?)
        .stderr(file)
        .status()?
        .success()
    {
        return Err(reason.into());
    }
    Ok(())
}

// Replace the directory entry, never modify a potentially hard-linked uv cache file.
fn challenge(path: &Path, changed: &[u8], check: impl FnOnce() -> Result<()>) -> Result<()> {
    let backup = PathBuf::from(format!("{}.original", path.display()));
    if backup.try_exists()? || backup.is_symlink() {
        return Err("unexpected backup".into());
    }
    fs::rename(path, &backup)?;
    let result = (|| {
        private(path)?.write_all(changed)?;
        check()
    })();
    fs::rename(backup, path)?;
    result
}

fn rejection(result: Output, log: &Path, expected: &str) -> Result<()> {
    private(log)?.write_all(&result.stderr)?;
    if result.status.code() != Some(2) || result.stderr != format!("{expected}\n").as_bytes() {
        return Err(format!("{expected} challenge").into());
    }
    Ok(())
}

fn check_launcher(work: &Path, modules: &Path, reviewed: &Path, pin: &str) -> Result<()> {
    // The workflow pins this checkout separately from the wheel producer.
    // Stage only the observers so neither checkout needs to be on sys.path.
    let observers = Path::new("observers/tools/verification");
    for (src, dst) in [
        ("verify_wheel.py", "verify-wheel.py"),
        ("odaq_device.py", "odaq_device.py"),
        ("test_odaq_device.py", "test_odaq_device.py"),
    ] {
        fs::copy(observers.join(src), work.join(dst))?;
    }
    let probe = || {
        offline(work.join("bin/python"), work)
            .env("VIRTUAL_ENV", work)
            .env("ZIMT_WHEEL_SHA256", pin)
            .arg("-IB")
            .arg(work.join("verify-wheel.py"))
            .arg("--check-only")
            .output()
    };
    let positive = || -> Result<()> {
        if !probe()?.status.success() {
            return Err("installed launcher".into());
        }
        Ok(())
    };
    let reject = |path: &Path, changed: &[u8], reason: &str| -> Result<()> {
        challenge(path, changed, || {
            rejection(probe()?, &reviewed.join(format!("{reason}.log")), reason)
        })?;
        positive()
    };
    positive()?;
    let origin = modules
        .with_file_name("torchzimtohrli-0.9.0.dist-info")
        .join("direct_url.json");
    let record: Value = parse_unique_value(&fs::read(&origin)?)?;
    let mut changed = record.clone();
    changed["url"] = json!(format!(
        "{}.other",
        record["url"].as_str().ok_or("wheel origin")?
    ));
    reject(
        &origin,
        &serde_json::to_vec(&changed)?,
        "wrong wheel origin",
    )?;
    let mut changed = record;
    changed["archive_info"]["hashes"]["sha256"] = json!("0".repeat(64));
    reject(
        &origin,
        &serde_json::to_vec(&changed)?,
        "wrong recorded digest",
    )?;
    for (path, reason) in [
        (work.join(WHEEL), "wrong wheel digest"),
        (modules.join("__init__.py"), "wrong installed module"),
    ] {
        let mut bytes = fs::read(&path)?;
        bytes.push(b'x');
        reject(&path, &bytes, reason)?;
    }
    Ok(())
}

fn recount(temp: &Path, reviewed: &Path, archive: &Value, pin: &str, sdist: &str) -> Result<()> {
    let verifier = text(Command::new("git").args(["rev-parse", "HEAD"]))?;
    let first = temp.join("candidate-controls-first.json");
    let scalar: Value = parse_unique_value(&fs::read(&first)?)?;
    let receipt = temp.join("candidate-wheel-replay.json");
    let session = json!({
        "schema":"installed-wheel-replay-v1", "qualification":"UNMEASURED",
        "run_id":env::var("GITHUB_RUN_ID")?, "attempt":env::var("GITHUB_RUN_ATTEMPT")?,
        "runner_os":env::var("RUNNER_OS")?, "verifier":verifier, "archive":archive,
        "environment":scalar["environment"], "device":"cpu", "module":"torchzimtohrli/__init__.py",
        "origin":"verified-local-wheel", "inventory_sha256":scalar["inventory_sha256"],
        "benchmark_pairs":0, "receipts_sha256":{
            "first":digest(first)?,
            "second":digest(temp.join("candidate-controls-second.json"))?,
            "batched":digest(temp.join("candidate-controls-batched.json"))?,
            "batch_order":digest(temp.join("candidate-controls-batched.json.batch-order.json"))?
        }
    });
    writeln!(private(&receipt)?, "{session:#}")?;
    let proof = digest(&receipt)?;
    let replay = |wheel: &str, sha: &str| {
        Command::new("target/debug/controls")
            .arg("check-replay")
            .arg(temp)
            .args([verifier.as_str(), wheel, sha])
            .output()
    };
    let reject = |wheel: &str, sha: &str, reason: &str| {
        rejection(
            replay(wheel, sha)?,
            &reviewed.join(reason),
            &format!("BLOCKED {reason}"),
        )
    };
    let baseline = replay(pin, &proof)?;
    private(&reviewed.join("recount.json"))?.write_all(&baseline.stdout)?;
    if !baseline.status.success() {
        return Err("CPU recount".into());
    }
    reject(sdist, &proof, "CPU wheel identity")?;
    let mut changed = session.clone();
    changed["device"] = json!("cuda");
    challenge(&receipt, &serde_json::to_vec(&changed)?, || {
        reject(pin, &proof, "CPU receipt digest")?;
        reject(pin, &digest(&receipt)?, "CPU replay context")
    })?;
    let mut changed = session;
    changed["receipts_sha256"]["second"] = changed["receipts_sha256"]["batch_order"].clone();
    challenge(&receipt, &serde_json::to_vec(&changed)?, || {
        reject(pin, &digest(&receipt)?, "CPU replay file digests")
    })?;
    let restored = replay(pin, &proof)?;
    if !restored.status.success() || restored.stdout != baseline.stdout {
        return Err("restored CPU recount".into());
    }
    let report: Value = parse_unique_value(&baseline.stdout)?;
    if report["cpu_controls"] != "MATCH"
        || report["benchmark_pairs"] != 0
        || report["qualification"] != "UNMEASURED"
    {
        return Err("CPU controls".into());
    }
    println!(
        "Verified wheel origin and bound CPU replay receipts. Qualification remains UNMEASURED."
    );
    println!(
        "{}",
        json!({
            "cpu_controls":report["cpu_controls"], "benchmark_pairs":report["benchmark_pairs"],
            "qualification":report["qualification"], "verifier":report["verifier"],
            "wheel_sha256":report["wheel_sha256"], "receipt_sha256":report["receipt_sha256"]
        })
    );
    Ok(())
}

fn run() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [stage, identity] = args.as_slice() else {
        return Err("usage: replay_candidate STAGED_ARCHIVES VERIFIED_MATCH.json".into());
    };
    env::set_current_dir(env::var("GITHUB_WORKSPACE")?)?;
    let temp = fs::canonicalize(env::var("RUNNER_TEMP")?)?;
    let work = temp.join("candidate-wheel");
    let stage = Path::new(stage);
    let commit = text(Command::new("git").args(["-C", "candidate", "rev-parse", "HEAD"]))?;
    let lock = digest("candidate/uv.lock")?;
    let matched = fs::read(identity)?;
    let archive: Value = parse_unique_value(&matched)?;
    let manifest = archive["manifest_sha256"].as_str().ok_or("manifest pin")?;
    let sdist = archive["sdist_sha256"].as_str().ok_or("sdist pin")?;
    let pin = archive["wheel_sha256"].as_str().ok_or("wheel pin")?;
    let check_modules = |modules: &Path, reason: &str| -> Result<()> {
        let result = Command::new("target/debug/candidate")
            .arg("--source-modules")
            .arg(modules)
            .arg(stage)
            .args([manifest, &commit, &lock, sdist, pin])
            .output()?;
        if !result.status.success() || result.stdout != matched {
            return Err(reason.into());
        }
        Ok(())
    };
    if !Command::new("git")
        .args([
            "-C",
            "candidate",
            "diff",
            "--quiet",
            &commit,
            "--",
            "pyproject.toml",
            "uv.lock",
            "tools/replay_controls.py",
            "tools/probe_resonator.py",
            "benchmarks/odaq.py",
        ])
        .status()?
        .success()
    {
        return Err("producer checkout".into());
    }
    let reviewed = PathBuf::from(text(
        Command::new("mktemp")
            .arg("-d")
            .arg(temp.join("reviewed-wheel.XXXXXXXX")),
    )?);
    if !Command::new("bash")
        .args([
            "-o",
            "pipefail",
            "-c",
            r#"umask 077 && git -C candidate archive "$1" src/torchzimtohrli | tar -x -C "$2""#,
            "archive",
            &commit,
        ])
        .arg(&reviewed)
        .status()?
        .success()
    {
        return Err("producer archive".into());
    }
    check_modules(&reviewed.join("src/torchzimtohrli"), "source identity")?;
    if work.try_exists()? || work.is_symlink() || work.starts_with(env::current_dir()?) {
        return Err("environment".into());
    }
    let uv = || offline("uv", &work);
    logged(
        uv().args([
            "sync",
            "--project",
            "candidate",
            "--locked",
            "--no-dev",
            "--no-install-project",
        ]),
        &reviewed.join("dependencies.log"),
        "dependency sync",
    )?;
    let wheel = work.join(WHEEL);
    fs::copy(stage.join(WHEEL), &wheel)?;
    if digest(&wheel)? != pin {
        return Err("staged digest".into());
    }
    let python = work.join("bin/python");
    logged(
        uv().args(["pip", "install", "--python"])
            .arg(&python)
            .arg("--no-deps")
            .arg(&wheel),
        &reviewed.join("install.log"),
        "installation",
    )?;
    logged(
        uv().args(["pip", "check", "--python"]).arg(&python),
        &reviewed.join("check.log"),
        "dependency consistency",
    )?;
    let modules = work.join("lib/python3.13/site-packages/torchzimtohrli");
    check_modules(&modules, "installed bytes")?;
    check_launcher(&work, &modules, &reviewed, pin)?;
    if !offline("target/debug/run_controls", &work)
        .arg("batch-order")
        .status()?
        .success()
    {
        return Err("batch-order".into());
    }
    check_modules(&modules, "post-replay identity")?;
    if digest(&wheel)? != pin {
        return Err("post-replay digest".into());
    }
    recount(&temp, &reviewed, &archive, pin, sdist)
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(reason) => {
            eprintln!("BLOCKED candidate wheel {reason}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn offline_strips_ambient_uv_config_file() {
        let cmd = offline("uv", Path::new("/tmp/work"));
        let envs: Vec<_> = cmd.get_envs().collect();
        assert!(
            envs.contains(&(OsStr::new("UV_CONFIG_FILE"), None)),
            "offline command must clear UV_CONFIG_FILE so pyproject.toml lock settings apply"
        );
    }

    #[test]
    fn failed_probe_restores_the_original_and_leaves_cache_bytes_untouched() -> Result<()> {
        let dir = env::temp_dir().join(format!("wheel-probe-{}", std::process::id()));
        fs::create_dir(&dir)?;
        let file = dir.join("installed");
        let cache = dir.join("cache");
        fs::write(&cache, b"original")?;
        fs::hard_link(&cache, &file)?;
        let result = challenge(&file, b"changed", || {
            assert_eq!(fs::read(&file)?, b"changed");
            assert_eq!(fs::read(&cache)?, b"original");
            Err("probe failed".into())
        });
        assert_eq!(result.unwrap_err().to_string(), "probe failed");
        assert_eq!(fs::read(&file)?, b"original");
        fs::remove_file(file)?;
        fs::remove_file(cache)?;
        fs::remove_dir(dir)?;
        Ok(())
    }
}
