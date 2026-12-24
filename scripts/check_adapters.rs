//! Hosted adapter checks and blind installed ODAQ replay on CPU or CUDA.
#[path = "../adapters/odaq/crosscheck.rs"]
mod crosscheck;
mod odaq_calls;
mod pinned_inputs;
#[allow(dead_code)]
#[path = "../verification/wav.rs"]
mod wav;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::env;
use std::fs::{self, File};
use std::io::Write;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::process::{self, Command, ExitCode, Stdio};
use verifyzimtohrli::{
    json::{parse_record, parse_unique_str, parse_unique_value},
    odaq::Manifest,
};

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

fn python_archive(archives: &Path, version: &str) -> Result<PathBuf> {
    let name = format!("cpython-{version}.tar.gz");
    let manifest = parse_unique_str(include_str!("../.devbox/pinned-archives.json"))?;
    let entries = manifest["entries"]
        .as_array()
        .ok_or("missing archive entries")?;
    let mut pins = entries
        .iter()
        .filter(|e| e["name"] == name && e["kind"] == "file");
    let (Some(pin), None) = (pins.next(), pins.next()) else {
        return Err(format!("expected exactly one pinned {name}").into());
    };
    let path = archives.join(&name);
    if pin["sha256"] != digest(&path)? {
        return Err(format!("digest mismatch for {name}").into());
    }
    Ok(path)
}

fn python(root: &Path, staged: Option<&Path>) -> Result {
    for version in ["3.11.18", "3.12.16", "3.13.18", "3.14.10", "3.15.2"] {
        let interpreter = if let Some(archives) = staged {
            let prefix = root.join(format!("cpython-{version}"));
            fs::create_dir(&prefix)?;
            checked(
                Command::new("tar")
                    .arg("-xzf")
                    .arg(python_archive(archives, version)?)
                    .arg("-C")
                    .arg(&prefix)
                    .args(["--strip-components=1", "--no-same-owner"]),
            )?;
            let python = prefix.join("bin/python3");
            if text(Command::new(&python).args(["-I", "-B", "-V"]))? != format!("Python {version}")
            {
                return Err(format!("unexpected staged interpreter for Python {version}").into());
            }
            python
        } else {
            checked(Command::new("uv").args(["python", "install", version]))?;
            text(Command::new("uv").args(["python", "find", "--managed-python", version]))?.into()
        };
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
    let archive: Value = parse_unique_value(&fs::read(root.join("match.json"))?)?;
    let replay: Value =
        parse_unique_value(&fs::read(root.join("candidate-wheel-replay.json"))?)?;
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

// The producer's inventory reader requires a trial/file ID, 42 votes and a
// valid MOS. Assign opaque IDs and constant placeholders. Never serialize the
// source objects (which can contain additional private fields).
fn inputs(root: &Path, pin: &str) -> Result<String> {
    let stage = root.join("odaq");
    let raw = fs::read(stage.join("manifest.json"))?;
    if format!("{:x}", Sha256::digest(&raw)) != pin {
        return Err("wrong ODAQ manifest pin".into());
    }
    let study: Manifest = parse_record(&raw)?;
    let blind = odaq_calls::project_blind_manifest(&study)?;
    let dir = root.join("blind-input");
    fs::DirBuilder::new().mode(0o700).create(&dir)?;
    let mut copied = HashSet::new();
    for pair in &study.pairs {
        for hash in [&pair.reference_sha256, &pair.estimate_sha256] {
            if copied.insert(hash) {
                let name = format!("{hash}.f32le");
                let source = stage.join(&name);
                if !fs::symlink_metadata(&source)?.is_file() {
                    return Err("expected regular ODAQ PCM".into());
                }
                let pcm = fs::read(source)?;
                if format!("{:x}", Sha256::digest(&pcm)) != *hash {
                    return Err("wrong ODAQ PCM digest".into());
                }
                wav::validate_f32le_pcm_bytes(&pcm, 2, pair.samples_per_channel)
                    .map_err(|_| "invalid ODAQ PCM payload")?;
                private(&dir.join(name))?.write_all(&pcm)?;
            }
        }
    }
    private(&dir.join("manifest.json"))?.write_all(&blind)?;
    Ok(format!("{:x}", Sha256::digest(&blind)))
}

fn pinned_image(image: &str) -> bool {
    image.split_once("@sha256:").is_some_and(|(name, digest)| {
        !name.is_empty()
            && digest.len() == 64
            && digest.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    })
}

// Docker splits a --mount argument at commas, so a path holding one could add options.
fn mountable(path: &Path) -> Result {
    if path.to_str().is_none_or(|p| p.contains(',')) {
        return Err("mount paths must be UTF-8 without commas".into());
    }
    Ok(())
}

// Use the same pinned image and device selection as run_controls, without
// the diagnostic native answers or traces. The launcher checks the absolute
// venv and wheel origins. Mount only the selected interpreter and venv parts.
struct Sandbox {
    image: String,
    user: String,
    runtime: PathBuf,
    workspace: PathBuf,
}

impl Sandbox {
    fn new(venv: &Path) -> Result<Self> {
        let pins: Value = parse_unique_str(include_str!("../adapters/reference/pins.json"))?;
        let image = pins["image"].as_str().ok_or("missing image")?;
        let uid = text(Command::new("id").arg("-u"))?;
        let gid = text(Command::new("id").arg("-g"))?;
        let managed = PathBuf::from(text(Command::new("uv").args(["python", "dir", "--offline"]))?)
            .canonicalize()?;
        let python = venv.join("bin/python").canonicalize()?;
        let runtime = python.parent().and_then(Path::parent).ok_or("Python home")?;
        if uid == "0" || runtime.parent() != Some(managed.as_path()) || !pinned_image(image) {
            return Err("expected non-root worker, managed Python and pinned image".into());
        }
        let workspace = env::current_dir()?;
        for path in [venv, runtime, &workspace] {
            mountable(path)?;
        }
        Ok(Self {
            image: image.into(),
            user: format!("{uid}:{gid}"),
            runtime: runtime.into(),
            workspace,
        })
    }

    fn container(&self, root: &Path, wheel: &str, device: &str) -> Command {
        let venv = root.join("candidate-wheel");
        let mut docker = Command::new("docker");
        docker.args([
            "run", "--rm", "--pull=never", "--network=none", "--read-only",
            "--log-driver=none", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--user", &self.user, "--tmpfs", "/tmp:rw,nodev,nosuid,mode=1777",
            "--workdir", "/tmp", "-e", "HOME=/tmp", "-e", "OMP_NUM_THREADS=1",
            "-e", "MKL_NUM_THREADS=1", "-e", "ZIMT_OBSERVE_CALLS=1",
            "-e", &format!("VIRTUAL_ENV={}", venv.display()),
            "-e", &format!("ZIMT_WHEEL_SHA256={wheel}"),
            "-e", &format!("ZIMT_ODAQ_DEVICE={device}"),
        ]);
        if device == "cuda" {
            docker.args(["--gpus", "device=0"]);
        }
        let mut readonly = |src: &Path, dst: &Path| {
            docker.arg("--mount").arg(format!(
                "type=bind,src={},dst={},readonly", src.display(), dst.display()
            ));
        };
        readonly(&self.runtime, &self.runtime);
        for name in [
            "bin", "pyvenv.cfg", "lib/python3.13/site-packages",
            "torchzimtohrli-0.9.0-py3-none-any.whl", "verify-wheel.py", "odaq_device.py",
        ] {
            let path = venv.join(name);
            readonly(&path, &path);
        }
        readonly(&self.workspace.join(pinned_inputs::ODAQ.0), Path::new("/odaq.py"));
        readonly(&root.join("blind-input"), Path::new("/input"));
        docker.arg("--mount").arg(format!(
            "type=bind,src={},dst=/output", root.join("blind-output").display()
        ));
        docker.arg(&self.image);
        docker
    }
}

// Probe actual reads with the same sandbox, uid and mounts as the scorer.
// A missing command, Docker failure or signal is not a denied read.
fn readable(cmd: &mut Command, path: &Path) -> Result<bool> {
    let result = cmd.args(["/usr/bin/head", "-c", "1"]).arg(path).output()?;
    match (result.status.code(), result.stdout.len()) {
        (Some(0), 1) => Ok(true),
        (Some(1), 0) if !result.stderr.is_empty() => Ok(false),
        _ => Err("invalid ODAQ read probe".into()),
    }
}

fn predict(root: &Path, wheel: &str, device: &str, blind_pin: &str) -> Result {
    let venv = root.join("candidate-wheel");
    let sandbox = Sandbox::new(&venv)?;
    let container = || sandbox.container(root, wheel, device);
    let output = root.join("blind-output");
    fs::DirBuilder::new().mode(0o700).create(&output)?;
    let canary = root.join("odaq-canary");
    private(&canary)?.write_all(b"withheld")?;
    let visible = root.join("blind-input/canary");
    fs::copy(&canary, &visible)?;
    if !readable(&mut container(), Path::new("/input/canary"))? {
        return Err("ODAQ canary positive control failed".into());
    }
    fs::remove_file(visible)?;
    for path in [
        canary,
        root.join("odaq/manifest.json"),
        root.join("zimt/odaq.json"),
        root.join("zimt/fixtures.json"),
        sandbox.workspace.join("fixtures/comparison/policy.json"),
        "/input/canary".into(),
        "/input/decoder.json".into(),
        "/native.json".into(),
        "/stage/v07-v08.json".into(),
    ] {
        if readable(&mut container(), &path)? {
            return Err("withheld ODAQ file readable".into());
        }
    }
    if !readable(&mut container(), Path::new("/input/manifest.json"))? {
        return Err("ODAQ input unavailable".into());
    }
    eprintln!("ODAQ {device} file access controls passed. Network configured off, denial not measured.");
    silent(
        container()
            .arg(venv.join("bin/python"))
            .arg("-IB")
            .arg(venv.join("verify-wheel.py"))
            .args(["/odaq.py", "/input", blind_pin, "/output/torch.pending", "--device", device]),
        root,
    )?;

    freeze(root, &output)
}

// Docker has exited. Never let a container-created path or link become
// the verifier's evidence. Freeze all three streams before comparison.
fn freeze(root: &Path, output: &Path) -> Result {
    for name in ["torch.pending", "torch.pending.calls.json", "torch.pending.installed.json"] {
        let source = output.join(name);
        let info = fs::symlink_metadata(&source)?;
        if !info.is_file() || info.len() > 1_048_576 {
            return Err("invalid ODAQ output file".into());
        }
        private(&root.join(name))?.write_all(&fs::read(source)?)?;
    }
    Ok(())
}

fn join(root: &Path, pin: &str, blind_pin: &str, wheel: &str, device: &str) -> Result {
    let (bytes, record) = odaq_calls::restore(root, pin, blind_pin, wheel, device)?;
    let joined = root.join("torch.joined");
    private(&joined)?.write_all(&bytes)?;
    if fs::read(&joined)? != bytes {
        return Err("changed joined predictions".into());
    }
    private(&root.join("torch-join.json"))?.write_all(&record)?;
    fs::hard_link(joined, root.join("torch.json"))?;
    Ok(())
}

fn wheel_sha256(root: &Path) -> Result<String> {
    let archive: Value = parse_unique_value(&fs::read(root.join("match.json"))?)?;
    Ok(archive["wheel_sha256"]
        .as_str()
        .ok_or("missing wheel digest")?
        .to_owned())
}

// Decoder, JSON and file errors can quote private values, and the job log is public.
// Report only which phase failed. The private evidence stays on the worker.
fn torch(root: &Path, device: &str, odaq_pin: &str) -> std::result::Result<(), &'static str> {
    let pin = fs::read_to_string(root.join("manifest.sha256")).map_err(|_| "manifest pin")?;
    let pin = pin.trim_end_matches('\n');
    let wheel = wheel_sha256(root).map_err(|_| "wheel identity")?;
    let blind_pin = inputs(root, pin).map_err(|_| "input staging")?;
    // The caller pins the scorer bytes, as it does for the other inputs. Recheck them
    // just before mounting. A refusal here names only this public file's phase.
    env::current_dir()
        .and_then(|dir| pinned_inputs::check_file(&dir.join(pinned_inputs::ODAQ.0), Some(odaq_pin)))
        .map_err(|_| "scorer pin")?;
    predict(root, &wheel, device, &blind_pin).map_err(|_| "scoring")?;
    join(root, pin, &blind_pin, &wheel, device).map_err(|_| "score join")?;
    evaluate(root, pin).map_err(|_| "evaluation")
}

fn evaluate(root: &Path, pin: &str) -> Result {
    let manifest = root.join("odaq/manifest.json");
    let score = root.join("torch.json");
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
            .arg(root.join("odaq-worst.json")),
    )
}

fn main() -> Result<ExitCode> {
    let root = PathBuf::from(env::var("RUNNER_TEMP")?);
    match env::args().nth(1).as_deref() {
        Some("python") => {
            let args: Vec<_> = env::args_os().skip(2).collect();
            let archives = match args.as_slice() {
                [] => None,
                [flag, dir] if flag == "--staged" && !dir.is_empty() => Some(Path::new(dir)),
                _ => {
                    return Err("usage: check_adapters python [--staged VERIFIED_ARCHIVES_DIR]".into());
                }
            };
            python(&root, archives)?;
        }
        Some("receipts") => {
            if !matches!(receipts(&root), Ok(true)) {
                eprintln!("BLOCKED CPU replay archive or receipt mismatch");
                return Ok(ExitCode::from(2));
            }
        }
        Some(mode @ ("torch" | "torch-cuda")) => {
            let device = if mode == "torch" { "cpu" } else { "cuda" };
            let odaq_pin = env::args()
                .nth(2)
                .ok_or("usage: check_adapters torch|torch-cuda ODAQ_SHA256")?;
            if let Err(phase) = torch(&root.canonicalize()?, device, &odaq_pin) {
                eprintln!("Private ODAQ replay failed during {phase}");
                return Ok(ExitCode::FAILURE);
            }
        }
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
        _ => return Err("usage: check_adapters python|receipts|torch|torch-cuda|crosscheck".into()),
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
    fn staged_python_rejects_corruption_before_extracting() {
        let dir = support::Scratch::new();
        fs::write(dir.0.join("cpython-3.11.18.tar.gz"), b"changed").unwrap();
        assert!(
            python_archive(&dir.0, "3.11.18")
                .unwrap_err()
                .to_string()
                .contains("digest mismatch")
        );
    }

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
        let match_path = root.join("match.json");
        fs::write(
            &match_path,
            r#"{"identity":"MISMATCH","identity":"MATCH","wheel_sha256":"wheel"}"#,
        )?;
        assert!(receipts(root).is_err());
        assert!(wheel_sha256(root).is_err());
        fs::write(
            &match_path,
            r#"{"identity":"MATCH","wheel_sha256":"other","wheel_sha256":"wheel"}"#,
        )?;
        assert!(receipts(root).is_err());
        assert!(wheel_sha256(root).is_err());
        for bad_match in [
            format!("{archive} trailing"),
            r#"{"identity":"MATCH","wheel_sha256":"wheel","overflow":1e999}"#.into(),
        ] {
            fs::write(&match_path, bad_match)?;
            assert!(receipts(root).is_err());
            assert!(wheel_sha256(root).is_err());
        }
        fs::write(&match_path, archive.to_string())?;
        assert_eq!(wheel_sha256(root)?, "wheel");
        let dup_replay = replay.to_string().replacen(
            r#""schema":"installed-wheel-replay-v1""#,
            r#""schema":"other","schema":"installed-wheel-replay-v1""#,
            1,
        );
        fs::write(&path, dup_replay)?;
        assert!(receipts(root).is_err());
        let nested_dup_replay = replay.to_string().replacen(
            r#""first":"#,
            r#""first":"0000","first":"#,
            1,
        );
        fs::write(&path, nested_dup_replay)?;
        assert!(receipts(root).is_err());
        for bad_replay in [
            format!("{replay} trailing"),
            replay.to_string().replacen(
                r#""schema":"installed-wheel-replay-v1""#,
                r#""schema":"installed-wheel-replay-v1","overflow":1e999"#,
                1,
            ),
        ] {
            fs::write(&path, bad_replay)?;
            assert!(receipts(root).is_err());
        }
        fs::write(&path, replay.to_string())?;
        assert!(receipts(root)?);
        fs::write(&match_path, r#"{"identity":"MATCH"}"#)?;
        assert!(!receipts(root)?);
        Ok(())
    }

    #[test]
    fn blind_study_and_restored_join() -> Result {
        for device in ["cpu", "cuda"] {
            let dir = support::Scratch::new();
            let root = &dir.0;
            let stage = root.join("odaq");
            fs::create_dir(&stage)?;
            let pcm = [0u8; 8];
            let hash = format!("{:x}", Sha256::digest(pcm));
            fs::write(stage.join(format!("{hash}.f32le")), pcm)?;
            fs::write(stage.join("answers.json"), "private")?;
            let pairs: Vec<_> = (0..210).map(|i| json!({
                "id": format!("private{}/file{i}.wav", i % 30),
                "reference_sha256": hash, "estimate_sha256": hash, "channels": 2,
                "samples_per_channel": 1, "mos": 97.125, "ratings": 42, "extra": "private"
            })).collect();
            let manifest = stage.join("manifest.json");
            fs::write(&manifest, serde_json::to_vec(&json!({
                "version": "odaq-v1-bsu", "sample_rate": 48000, "pairs": pairs,
                "answers": "private"
            }))?)?;
            let pin = digest(&manifest)?;
            assert!(inputs(root, "wrong").is_err());
            let blind_pin = inputs(root, &pin)?;
            let blind = root.join("blind-input");
            assert_eq!(fs::read_dir(&blind)?.count(), 2);
            let raw = fs::read_to_string(blind.join("manifest.json"))?;
            assert!(!raw.contains("private") && !raw.contains("97.125"));
            let masked: Manifest = serde_json::from_str(&raw)?;
            assert!(masked.pairs.iter().all(|p| p.mos == 0.0));
            let rows: Vec<_> = masked.pairs.iter().enumerate().map(|(i, p)| {
                json!({"id": p.id, "distances": [i as f64 / 256.0, -0.0]})
            }).collect();
            let scores = json!({
                "version": masked.version, "profile": "torch", "device": device,
                "manifest_sha256": blind_pin, "rows": rows
            });
            let calls: Vec<_> = rows.chunks(14).map(|batch| json!({
                "fs": 48000, "dtype": "torch.float32",
                "preds": vec![&hash; 14], "target": vec![&hash; 14],
                "distances": batch.iter().map(|r| &r["distances"]).collect::<Vec<_>>()
            })).collect();
            let pending = root.join("torch.pending");
            let receipt = root.join("torch.pending.installed.json");
            let wheel = "a".repeat(64);
            fs::write(&pending, scores.to_string())?;
            fs::write(root.join("torch.pending.calls.json"), serde_json::to_vec(&calls)?)?;
            let installed = json!({
                "schema":"installed-odaq-v1", "qualification":"UNMEASURED",
                "manifest_sha256":blind_pin, "wheel_sha256":wheel, "device":device,
                "channels":420, "predictions_sha256":digest(&pending)?
            });
            let check = || join(root, &pin, &blind_pin, &wheel, device);
            assert!(check().is_err());
            fs::write(&receipt, installed.to_string())?;
            fs::write(&pending, format!("{scores}\n"))?;
            assert!(check().is_err());
            let mut swapped = scores.clone();
            swapped["rows"].as_array_mut().unwrap().swap(0, 1);
            fs::write(&pending, swapped.to_string())?;
            assert_eq!(check().unwrap_err().to_string(), "wrong ODAQ output ID, order or channel value");
            assert!(!root.join("torch.json").exists());
            fs::write(&pending, scores.to_string())?;
            check()?;
            let joined: Value = serde_json::from_slice(&fs::read(root.join("torch.json"))?)?;
            assert_eq!(joined["manifest_sha256"], pin);
            for (i, pair) in pairs.iter().enumerate() {
                assert_eq!(joined["rows"][i]["id"], pair["id"]);
                assert_eq!(joined["rows"][i]["distances"], rows[i]["distances"]);
            }
            assert_eq!(digest(&pending)?, installed["predictions_sha256"]);

            // Even after re-pinning, reject an extra pair field, a leaked
            // trial ID or a non-placeholder MOS.
            let canonical_blind: Value = serde_json::from_str(&raw)?;
            let mut extra_field = canonical_blind.clone();
            extra_field["pairs"][0]["leak"] = json!("private");
            let mut leaked_id = canonical_blind.clone();
            for i in (0..210).step_by(30) {
                leaked_id["pairs"][i]["id"] = json!(format!("private0/row{i}.wav"));
            }
            let mut leaked_mos = canonical_blind.clone();
            leaked_mos["pairs"][0]["mos"] = json!(97.125);
            for tampered in [extra_field, leaked_id, leaked_mos] {
                let bad_dir = support::Scratch::new();
                let bad_root = &bad_dir.0;
                fs::create_dir(bad_root.join("odaq"))?;
                fs::create_dir(bad_root.join("blind-input"))?;
                fs::copy(&manifest, bad_root.join("odaq/manifest.json"))?;
                let bad_bytes = serde_json::to_vec(&tampered)?;
                let bad_pin = format!("{:x}", Sha256::digest(&bad_bytes));
                fs::write(bad_root.join("blind-input/manifest.json"), &bad_bytes)?;
                let bad_pairs = tampered["pairs"].as_array().unwrap();
                let bad_rows: Vec<_> = bad_pairs
                    .iter()
                    .enumerate()
                    .map(|(i, p)| json!({"id": p["id"], "distances": [i as f64 / 256.0, -0.0]}))
                    .collect();
                let bad_scores = json!({
                    "version": masked.version, "profile": "torch", "device": device,
                    "manifest_sha256": bad_pin, "rows": bad_rows
                });
                let bad_pending = bad_root.join("torch.pending");
                fs::write(&bad_pending, bad_scores.to_string())?;
                fs::write(
                    bad_root.join("torch.pending.calls.json"),
                    serde_json::to_vec(&calls)?,
                )?;
                let bad_installed = json!({
                    "schema": "installed-odaq-v1", "qualification": "UNMEASURED",
                    "manifest_sha256": bad_pin, "wheel_sha256": wheel, "device": device,
                    "channels": 420, "predictions_sha256": digest(&bad_pending)?
                });
                fs::write(
                    bad_root.join("torch.pending.installed.json"),
                    bad_installed.to_string(),
                )?;
                assert_eq!(
                    join(bad_root, &pin, &bad_pin, &wheel, device)
                        .unwrap_err()
                        .to_string(),
                    "non-canonical blind ODAQ manifest"
                );
                assert!(!bad_root.join("torch.json").exists());
            }
        }
        Ok(())
    }

    #[test]
    fn probe_detects_readable_canary_and_freeze_rejects_links() -> Result {
        let dir = support::Scratch::new();
        let root = &dir.0;
        let canary = root.join("answer");
        let output = root.join("out");
        fs::create_dir(&output)?;
        fs::write(&canary, "withheld")?;
        assert!(readable(&mut Command::new("env"), &canary)?);
        std::os::unix::fs::symlink(&canary, output.join("torch.pending"))?;
        assert!(freeze(root, &output).is_err());
        assert!(!root.join("torch.pending").exists());
        fs::remove_file(&canary)?;
        assert!(!readable(&mut Command::new("env"), &canary)?);
        // Exit 1 with empty stderr must be treated as an invalid probe, not denied read.
        assert!(readable(Command::new("sh").args(["-c", "exit 1", "--"]), &canary).is_err());

        // Exact 1 MiB output file passes freeze; 1 MiB + 1 byte is rejected.
        let ok_dir = support::Scratch::new();
        let ok_out = ok_dir.0.join("out");
        fs::create_dir(&ok_out)?;
        for name in ["torch.pending", "torch.pending.calls.json", "torch.pending.installed.json"] {
            let size = if name == "torch.pending" { 1_048_576 } else { 16 };
            fs::write(ok_out.join(name), vec![b'x'; size])?;
        }
        freeze(&ok_dir.0, &ok_out)?;
        assert_eq!(fs::metadata(ok_dir.0.join("torch.pending"))?.len(), 1_048_576);

        let big_dir = support::Scratch::new();
        let big_out = big_dir.0.join("out");
        fs::create_dir(&big_out)?;
        for name in ["torch.pending", "torch.pending.calls.json", "torch.pending.installed.json"] {
            let size = if name == "torch.pending" { 1_048_577 } else { 16 };
            fs::write(big_out.join(name), vec![b'x'; size])?;
        }
        assert!(freeze(&big_dir.0, &big_out).is_err());
        assert!(!big_dir.0.join("torch.pending").exists());

        // A directory, a FIFO or a link in place of an output is refused before any read.
        for kind in ["directory", "fifo", "link"] {
            let dir = support::Scratch::new();
            let out = dir.0.join("out");
            fs::create_dir(&out)?;
            let source = out.join("torch.pending");
            match kind {
                "directory" => fs::create_dir(&source)?,
                "fifo" => assert!(Command::new("mkfifo").arg(&source).status()?.success()),
                _ => std::os::unix::fs::symlink(ok_out.join("torch.pending"), &source)?,
            }
            assert!(freeze(&dir.0, &out).is_err(), "{kind}");
            assert!(!dir.0.join("torch.pending").exists(), "{kind}");
        }
        Ok(())
    }

    #[test]
    fn mounts_need_a_full_image_digest_and_comma_free_paths() {
        let digest = "a".repeat(64);
        assert!(pinned_image(&format!("rust@sha256:{digest}")));
        for bad in [
            "rust:latest".to_owned(),
            "rust@sha256:".to_owned(),
            format!("@sha256:{digest}"),
            format!("rust@sha256:{}", &digest[1..]),
            format!("rust@sha256:{}", digest.to_uppercase()),
        ] {
            assert!(!pinned_image(&bad), "{bad}");
        }
        assert!(mountable(Path::new("/worker/venv")).is_ok());
        assert!(mountable(Path::new("/worker,dst=/input")).is_err());
    }

    #[test]
    fn the_workflow_passes_the_pinned_odaq_digest() {
        let workflow = include_str!("../.github/workflows/reference.yml");
        let call = format!("check_adapters torch {} ", pinned_inputs::ODAQ.1);
        assert!(workflow.contains(&call));
    }

    #[test]
    fn cpu_and_cuda_mount_only_the_projected_inputs_and_runtime() {
        let sandbox = Sandbox {
            user: "123:123".into(), image: "pinned".into(),
            runtime: "/python".into(), workspace: "/repo".into()
        };
        for device in ["cpu", "cuda"] {
            let command = sandbox.container(Path::new("/worker"), "wheel", device);
            let args: Vec<_> = command.get_args().map(|s| s.to_str().unwrap()).collect();
            assert_eq!(args.contains(&"--gpus"), device == "cuda");
            assert!(args.contains(&"--network=none"));
            assert!(args.contains(&"type=bind,src=/worker/blind-input,dst=/input,readonly"));
            assert!(args.contains(
                &"type=bind,src=/repo/input-observers/benchmarks/odaq.py,dst=/odaq.py,readonly"
            ));
            let mounts: Vec<_> = args.iter().filter(|a| a.starts_with("type=bind")).collect();
            assert_eq!(mounts.len(), 10);
            assert_eq!(mounts.iter().filter(|a| !a.ends_with(",readonly")).count(), 1);
            assert!(args.contains(&"type=bind,src=/worker/blind-output,dst=/output"));
            for forbidden in ["src=/worker,", "src=/repo,", "/zimt/", "/odaq/", "policy", "fixtures"] {
                assert!(mounts.iter().all(|a| !a.contains(forbidden)));
            }
        }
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

    #[test]
    fn private_replay_reports_only_the_failed_phase() -> Result {
        let dir = support::Scratch::new();
        let root = &dir.0;
        assert_eq!(torch(root, "cpu", ""), Err("manifest pin"));
        fs::create_dir(root.join("odaq"))?;
        let manifest = root.join("odaq/manifest.json");
        let canary = "private-trial-canary";
        fs::write(
            &manifest,
            json!({"version":"odaq-v1-bsu", "sample_rate":canary, "pairs":[]}).to_string(),
        )?;
        let pin = digest(&manifest)?;
        fs::write(root.join("manifest.sha256"), &pin)?;
        fs::write(root.join("match.json"), r#"{"wheel_sha256":"wheel"}"#)?;
        // Without the wrapper the decoder's error quotes the value it rejected.
        assert!(inputs(root, &pin).unwrap_err().to_string().contains(canary));
        assert_eq!(torch(root, "cpu", ""), Err("input staging"));
        Ok(())
    }

    #[test]
    fn inputs_rejects_non_finite_out_of_range_and_truncated_f32le() -> Result {
        let cases: [Vec<u8>; 6] = [
            [0.0_f32, f32::NAN]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
            [0.0_f32, f32::INFINITY]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
            [0.0_f32, f32::NEG_INFINITY]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
            [0.0_f32, 1.0001_f32]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
            [0.0_f32, -1.0001_f32]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
            vec![0_u8; 4],
        ];
        for bad_pcm in cases {
            let dir = support::Scratch::new();
            let root = &dir.0;
            let stage = root.join("odaq");
            fs::create_dir(&stage)?;
            let hash = format!("{:x}", Sha256::digest(&bad_pcm));
            fs::write(stage.join(format!("{hash}.f32le")), &bad_pcm)?;
            let pairs: Vec<_> = (0..210)
                .map(|i| {
                    json!({
                        "id": format!("private{}/file{i}.wav", i % 30),
                        "reference_sha256": hash,
                        "estimate_sha256": hash,
                        "channels": 2,
                        "samples_per_channel": 1,
                        "mos": 50.0,
                        "ratings": 42
                    })
                })
                .collect();
            let manifest = stage.join("manifest.json");
            fs::write(
                &manifest,
                serde_json::to_vec(&json!({
                    "version": "odaq-v1-bsu",
                    "sample_rate": 48000,
                    "pairs": pairs
                }))?,
            )?;
            let pin = digest(&manifest)?;
            let err = inputs(root, &pin).unwrap_err();
            assert_eq!(err.to_string(), "invalid ODAQ PCM payload");
        }
        Ok(())
    }
}
