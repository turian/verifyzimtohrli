//! Hosted CPU controls and optional CUDA walk. Only the host opens receipts in RUNNER_TEMP.

mod walk_observation;

use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::process::{self, Command, Stdio};

const MAX_CAPTURE_BYTES: usize = 4 * 1024 * 1024;
const MAX_COMMAND_BYTES: usize = 64 * 1024;

fn blocked(reason: &str) -> ! {
    eprintln!("BLOCKED {reason}");
    process::exit(2)
}

fn checked(cmd: &mut Command) -> io::Result<()> {
    let status = cmd.status()?;
    if !status.success() {
        process::exit(status.code().unwrap_or(1));
    }
    Ok(())
}

fn capture_bounded(
    cmd: &mut Command,
    limit: usize,
) -> io::Result<(process::ExitStatus, Vec<u8>)> {
    let mut child = cmd.stdout(Stdio::piped()).spawn()?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| io::Error::other("missing child stdout"))?;
    let mut buf = Vec::new();
    let read = stdout
        .take((limit as u64).saturating_add(1))
        .read_to_end(&mut buf);
    if read.is_err() || buf.len() > limit {
        let _ = child.kill();
        let _ = child.wait();
        read?;
        return Err(io::Error::other(format!(
            "child stdout exceeded {limit} bytes"
        )));
    }
    let status = child.wait()?;
    Ok((status, buf))
}

fn output(cmd: &mut Command) -> io::Result<String> {
    let (status, stdout) = capture_bounded(cmd.stderr(Stdio::inherit()), MAX_COMMAND_BYTES)?;
    if !status.success() {
        process::exit(status.code().unwrap_or(1));
    }
    Ok(String::from_utf8(stdout)
        .map_err(io::Error::other)?
        .trim_end_matches('\n')
        .to_owned())
}

fn private(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
}

fn encode_frame(bytes: &[u8], out: &mut impl Write) -> io::Result<()> {
    let len = u64::try_from(bytes.len()).map_err(io::Error::other)?;
    out.write_all(&len.to_le_bytes())?;
    out.write_all(bytes)
}

fn decode_frame(bytes: &[u8]) -> io::Result<(&[u8], &[u8])> {
    let (header, rest) = bytes
        .split_at_checked(8)
        .ok_or_else(|| io::Error::other("truncated receipt header"))?;
    let len = u64::from_le_bytes(header.try_into().unwrap());
    let len =
        usize::try_from(len).map_err(|_| io::Error::other("receipt frame length overflow"))?;
    rest.split_at_checked(len)
        .ok_or_else(|| io::Error::other("truncated receipt frame"))
}

// Length-prefixed frames keep arbitrary bytes (including embedded NULs) intact.
// Neither stream is a path supplied by the container. Never overwrite a receipt.
fn save(bytes: &[u8], first: &Path, second: Option<&Path>) -> io::Result<()> {
    let (one, rest) = decode_frame(bytes)?;
    if let Some(second) = second {
        let (two, trailing) = decode_frame(rest)?;
        if !trailing.is_empty() {
            return Err(io::Error::other("unexpected trailing receipt bytes"));
        }
        private(first)?.write_all(one)?;
        private(second)?.write_all(two)
    } else {
        if !rest.is_empty() {
            return Err(io::Error::other("unexpected trailing receipt bytes"));
        }
        private(first)?.write_all(one)
    }
}

fn send(path: &str) -> io::Result<()> {
    let meta = fs::symlink_metadata(path)?;
    if !meta.is_file() {
        return Err(io::Error::other("expected regular output"));
    }
    if meta.len() > MAX_CAPTURE_BYTES as u64 {
        return Err(io::Error::other("receipt output exceeded limit"));
    }
    let mut bytes = Vec::new();
    File::open(path)?
        .take((MAX_CAPTURE_BYTES as u64).saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_CAPTURE_BYTES {
        return Err(io::Error::other("receipt output exceeded limit"));
    }
    encode_frame(&bytes, &mut io::stdout().lock())
}

// Run the same binary from a read-only mount. The scorer can write only
// inside the container, and its stdout never shares the receipt stream.
fn inside(mode: &str) -> io::Result<()> {
    let venv = directory("VIRTUAL_ENV")?;
    let mut python = Command::new(venv.join("bin/python"));
    python.args(["-I", "-B"]).arg(venv.join("verify-wheel.py"));
    if mode == "resonator" {
        let status = python
            .args([
                "/probe.py",
                "/stage",
                "--difference",
                "/tmp/difference.json",
                "--energy-words",
                "/tmp/energy.json",
            ])
            .stdout(File::create_new("/tmp/summary")?)
            .status()?;
        if !status.success() {
            if Path::new("/tmp/difference.json").is_file() {
                send("/tmp/difference.json")?;
            }
            process::exit(status.code().unwrap_or(1));
        }
        send("/tmp/summary")?;
        return send("/tmp/energy.json");
    }

    // Exercise the actual mounts, including a positive control on tmpfs.
    File::create_new("/tmp/writable")?;
    for path in [
        venv.join("pyvenv.cfg"),
        "/inventory.json".into(),
        "/inputs/first-31.json".into(),
        "/native.json".into(),
    ] {
        File::open(&path)?;
        if OpenOptions::new().append(true).open(&path).is_ok() {
            return Err(io::Error::other("writable replay input"));
        }
    }
    checked(
        python
            .args([
                "/replay.py",
                "/inventory.json",
                "/inputs",
                "/tmp/result.json",
                mode,
                "/native.json",
            ])
            .stdout(Stdio::null()),
    )?;
    send("/tmp/result.json")?;
    if mode == "--native-batches" {
        send("/tmp/result.json.batch-order.json")?;
    }
    Ok(())
}

fn directory(name: &str) -> io::Result<PathBuf> {
    env::var_os(name)
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .ok_or_else(|| io::Error::other(format!("missing {name}")))
}

fn cpu_fields(text: &str) -> Option<(u32, u32)> {
    let number = |field: &str| {
        let value = text
            .lines()
            .filter_map(|line| line.split_once(':'))
            .find(|(name, _)| name.trim_end() == field)?
            .1
            .trim_start();
        if !value.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        value.parse().ok()
    };
    Some((number("cpu family")?, number("model")?))
}

fn main() -> io::Result<()> {
    let mut args = env::args_os();
    let program = args.next().unwrap();
    let mode = args.next().unwrap_or_default();
    if program == "/run_controls" && mode == "--inside" {
        return match args.next().as_deref().and_then(|s| s.to_str()) {
            Some(flag @ ("resonator" | "--native" | "--native-batches")) => inside(flag),
            _ => blocked("unknown CPU replay mode"),
        };
    }
    let cuda = mode == "walk-cuda";
    if mode != "resonator" && mode != "batch-order" && !cuda {
        blocked("unknown replay mode");
    }
    env::set_current_dir(directory("GITHUB_WORKSPACE")?)?;
    let root = env::current_dir()?;
    let temp = directory("RUNNER_TEMP")?;
    let stage = temp.join("zimt");
    let venv = temp.join("candidate-wheel");
    let pin = output(
        Command::new("jq")
            .args(["-er", ".wheel_sha256"])
            .arg(temp.join("match.json")),
    )?;
    let runtime = PathBuf::from(output(Command::new("uv").args([
        "python",
        "dir",
        "--offline",
    ]))?);
    let image = output(Command::new("jq").args([
        "-er",
        r#".image | select(test("@sha256:[0-9a-f]{64}$"))"#,
        "adapters/reference/pins.json",
    ]))?;
    let uid = output(Command::new("id").arg("-u"))?;
    if uid == "0"
        || runtime.as_os_str().is_empty()
        || !venv
            .join("bin/python")
            .canonicalize()
            .is_ok_and(|p| p.starts_with(&runtime))
    {
        blocked("expected a non-root worker and a uv-managed interpreter");
    }
    let gid = output(Command::new("id").arg("-g"))?;
    let exe = env::current_exe()?;
    let controls = exe.with_file_name("controls");
    let modules = venv.join("lib/python3.13/site-packages/torchzimtohrli");
    checked(Command::new(&controls).arg("check-installed").arg(&modules))?;

    let sandbox = |mounts: &[(PathBuf, &str)]| {
        let mut docker = Command::new("docker");
        docker.arg("run");
        if cuda {
            docker.args(["--gpus", "device=0"]);
        }
        docker.args([
            "--rm",
            "--pull=never",
            "--network=none",
            "--read-only",
            "--log-driver=none",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--user",
            &format!("{uid}:{gid}"),
            "--tmpfs",
            "/tmp:rw,nodev,nosuid,mode=1777",
            "--workdir",
            "/tmp",
            "-e",
            "HOME=/tmp",
            "-e",
            "OMP_NUM_THREADS=1",
            "-e",
            "MKL_NUM_THREADS=1",
            "-e",
            &format!("VIRTUAL_ENV={}", venv.display()),
            "-e",
            &format!("ZIMT_WHEEL_SHA256={pin}"),
        ]);
        for path in [&runtime, &venv] {
            docker.arg("--mount").arg(format!(
                "type=bind,src={0},dst={0},readonly",
                path.display()
            ));
        }
        for (src, dst) in mounts {
            docker.arg("--mount").arg(format!(
                "type=bind,src={},dst={dst},readonly",
                src.display()
            ));
        }
        docker.arg(&image);
        docker
    };
    if mode == "resonator" {
        let summary = temp.join("resonator-observation.txt");
        let (status, stdout) = capture_bounded(
            sandbox(&[
                (exe, "/run_controls"),
                (root.join("candidate/tools/probe_resonator.py"), "/probe.py"),
                (stage.join("smoke.json"), "/stage/smoke.json"),
                (stage.join("v07-v08.json"), "/stage/v07-v08.json"),
            ])
            .args(["/run_controls", "--inside", "resonator"])
            .stderr(Stdio::null()),
            MAX_CAPTURE_BYTES,
        )?;
        if !status.success()
            || save(&stdout, &summary, Some(&temp.join("energy.json"))).is_err()
        {
            let code = status.code().filter(|&n| n != 0).unwrap_or(1);
            eprintln!("Isolated CPU resonator probe failed ({code})");
            process::exit(code);
        }
        checked(Command::new(&controls).arg("check-energy").arg(summary))?;
        println!("CPU resonator probe exited successfully");
        return Ok(());
    }

    let (device, log) = if cuda {
        ("cuda", "near-tie-cuda.stderr")
    } else {
        checked(
            sandbox(&[(root.join("candidate/benchmarks/odaq.py"), "/odaq.py")])
                .arg(venv.join("bin/python"))
                .arg("-IB")
                .arg(venv.join("test_odaq_device.py")),
        )?;
        println!("Installed ODAQ device controls passed");
        ("cpu", "near-tie.stderr")
    };
    let native = fs::read_to_string(stage.join("near-tie.jsonl"))?;
    walk_observation::validate_native(&native).unwrap_or_else(|reason| blocked(&reason));
    let inputs = temp.join(format!("near-tie-{device}.json"));
    serde_json::to_writer(private(&inputs)?, &walk_observation::inputs())?;
    let (tie_status, tie_stdout) = capture_bounded(
        sandbox(&[
            (
                root.join("observers/tools/verification/observe_walk.py"),
                "/observe_walk.py",
            ),
            (inputs, "/inputs.json"),
        ])
        .arg(venv.join("bin/python"))
        .args(["-I", "-B"])
        .arg(venv.join("verify-wheel.py"))
        .args(["/observe_walk.py", "/inputs.json", "--device", device])
        .stderr(private(&temp.join(log))?),
        MAX_CAPTURE_BYTES,
    )?;
    if !tie_status.success() {
        blocked("isolated near-tie observation");
    }
    walk_observation::check(&tie_stdout, device).unwrap_or_else(|reason| blocked(&reason));
    println!(
        "{} near-tie path, prefixes, tie control and restoration passed",
        device.to_ascii_uppercase()
    );
    if cuda {
        return Ok(());
    }
    let Some((family, model)) = cpu_fields(&fs::read_to_string("/proc/cpuinfo")?) else {
        blocked("CPU family or model");
    };
    println!("CPU family {family} model {model}");

    let order = temp.join("candidate-controls-batched.json.batch-order.json");
    for run in ["first", "second", "batched"] {
        let batched = run == "batched";
        let flag = if batched {
            "--native-batches"
        } else {
            "--native"
        };
        let (status, stdout) = capture_bounded(
            sandbox(&[
                (exe.clone(), "/run_controls"),
                (
                    root.join("candidate/tools/replay_controls.py"),
                    "/replay.py",
                ),
                (root.join("fixtures/synthetic/v1.json"), "/inventory.json"),
                (temp.join("inputs"), "/inputs"),
                (stage.join("fixtures.json"), "/native.json"),
            ])
            .args(["/run_controls", "--inside", flag])
            .stderr(Stdio::null()),
            MAX_CAPTURE_BYTES,
        )?;
        let report = temp.join(format!("candidate-controls-{run}.json"));
        if !status.success()
            || save(&stdout, &report, batched.then_some(order.as_path())).is_err()
        {
            blocked(&format!("isolated CPU replay ({run})"));
        }
    }
    checked(
        Command::new(controls)
            .arg("check-batches")
            .arg(temp.join("candidate-controls-batched.json"))
            .arg(order),
    )?;
    // The ignored integration tests create private copies of both real receipts.
    checked(
        Command::new("sh")
            .args([
                "-c",
                "umask 077 && exec cargo test --locked --offline --test controls -- --ignored",
            ])
            .env("ZIMT_CONTROL_MODULES", modules),
    )
}

#[cfg(test)]
#[path = "../tests/support/mod.rs"]
mod support;

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn pack(streams: &[&[u8]]) -> Vec<u8> {
        let mut out = Vec::new();
        for stream in streams {
            encode_frame(stream, &mut out).unwrap();
        }
        out
    }

    #[test]
    fn cpu_fields_are_numeric_and_ignore_brand_strings() {
        let text = "cpu family\t: 6\nmodel name\t: private\nmodel\t\t: 143\n";
        assert_eq!(cpu_fields(text), Some((6, 143)));
        assert_eq!(cpu_fields(&text.replace("143", "143x")), None);
        assert_eq!(cpu_fields("cpu family: 6\nmodel name: 143"), None);
    }

    #[test]
    fn receipts_are_private_exact_nul_safe_and_never_replaced() -> io::Result<()> {
        let dir = support::Scratch::new();
        let first = dir.0.join("report");
        let second = dir.0.join("order");
        let single = dir.0.join("single");

        // Malformed frames fail before touching either output file.
        for bad in [
            b"short".to_vec(),
            pack(&[b"only-one"]),
            [pack(&[b"one", b"two"]), b"extra".to_vec()].concat(),
            {
                let mut truncated = pack(&[b"one", b"two"]);
                truncated.pop();
                truncated
            },
        ] {
            assert!(save(&bad, &first, Some(&second)).is_err());
            assert!(!first.exists() && !second.exists());
        }
        assert!(save(&pack(&[b"one", b"two"]), &single, None).is_err());
        assert!(!single.exists());

        // Embedded NUL bytes in either stream survive intact without truncation.
        let one = b"one\0still-one\n";
        let two = b"two\0still-two\n";
        save(&pack(&[one, two]), &first, Some(&second))?;
        assert!(save(&pack(&[b"changed"]), &first, None).is_err());
        assert_eq!(fs::read(&first)?, one);
        assert_eq!(fs::read(&second)?, two);
        save(&pack(&[one]), &single, None)?;
        assert_eq!(fs::read(&single)?, one);
        for path in [first, second, single] {
            assert_eq!(fs::metadata(&path)?.permissions().mode() & 0o777, 0o600);
        }
        Ok(())
    }

    #[test]
    fn bounded_capture_enforces_limit_and_preserves_nul_bytes() -> io::Result<()> {
        let (status, bytes) = capture_bounded(
            Command::new("sh").args(["-c", r#"printf 'a\0b'"#]).stderr(Stdio::null()),
            3,
        )?;
        assert!(status.success());
        assert_eq!(bytes, b"a\0b");

        assert!(
            capture_bounded(
                Command::new("sh").args(["-c", "printf 'abcd'"]).stderr(Stdio::null()),
                3,
            )
            .is_err()
        );
        assert!(
            capture_bounded(
                Command::new("sh").args(["-c", "exec yes"]).stderr(Stdio::null()),
                16,
            )
            .is_err()
        );
        Ok(())
    }
}
