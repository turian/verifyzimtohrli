//! Hosted CPU controls and optional CUDA walk. Only the host opens receipts in RUNNER_TEMP.

mod resonator_observation;
mod walk_observation;

use std::env;
use std::ffi::OsString;
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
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

// A length-prefixed frame keeps arbitrary bytes (including embedded NULs) intact.
fn single_frame(bytes: &[u8]) -> io::Result<&[u8]> {
    let (frame, trailing) = decode_frame(bytes)?;
    if !trailing.is_empty() {
        return Err(io::Error::other("unexpected trailing receipt bytes"));
    }
    Ok(frame)
}

// Mount only the listed inputs, observers and tools. Anything else, including the
// native stage or a directory above it, could show the candidate its expected answers.
fn check_mounts(mounts: &[(PathBuf, &str)], allowed: &[PathBuf]) -> io::Result<()> {
    for (src, dst) in mounts {
        let real = src.canonicalize()?;
        if !allowed
            .iter()
            .filter_map(|path| path.canonicalize().ok())
            .any(|path| real.starts_with(path))
        {
            return Err(io::Error::other(format!("{dst} is not a permitted input")));
        }
    }
    Ok(())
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
fn inside(withheld: &Path, inputs: &[OsString]) -> io::Result<()> {
    match fs::symlink_metadata(withheld) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        _ => return Err(io::Error::other("native references visible to the candidate")),
    }
    let venv = directory("VIRTUAL_ENV")?;
    // Exercise the actual mounts, including a positive control on tmpfs.
    File::create_new("/tmp/writable")?;
    let mut readonly = vec![
        venv.join("pyvenv.cfg"),
        "/observe.py".into(),
        "/recipe.json".into(),
    ];
    if inputs.len() > 1 {
        readonly.push("/inputs/first-31.json".into());
    }
    for path in readonly {
        File::open(&path)?;
        if OpenOptions::new().append(true).open(&path).is_ok() {
            return Err(io::Error::other("writable replay input"));
        }
    }
    checked(
        Command::new(venv.join("bin/python"))
            .args(["-I", "-B"])
            .arg(venv.join("verify-wheel.py"))
            .arg("/observe.py")
            .args(inputs)
            .stdout(File::create_new("/tmp/observation")?),
    )?;
    send("/tmp/observation")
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
        let Some(withheld) = args.next() else {
            blocked("missing withheld path");
        };
        return inside(Path::new(&withheld), &args.collect::<Vec<_>>());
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

    // The host writes each recipe here. No reference is ever copied into this directory.
    let recipes = temp.join("candidate-inputs");
    DirBuilder::new().recursive(true).mode(0o700).create(&recipes)?;
    let observers = root.join("input-observers/tools/verification");
    let allowed = [
        exe.clone(),
        observers.clone(),
        recipes.clone(),
        temp.join("inputs"),
        root.join("observers/tools/verification"),
        root.join("candidate/benchmarks/odaq.py"),
    ];
    let sandbox = |mounts: &[(PathBuf, &str)]| -> io::Result<Command> {
        check_mounts(mounts, &allowed)?;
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
        Ok(docker)
    };
    let observe = |observer: &str, recipe: &Path, inputs: Option<&Path>| -> io::Result<Vec<u8>> {
        let mut mounts = vec![
            (exe.clone(), "/run_controls"),
            (observers.join(observer), "/observe.py"),
            (recipe.to_path_buf(), "/recipe.json"),
        ];
        let mut args = vec!["/recipe.json"];
        if let Some(inputs) = inputs {
            mounts.push((inputs.to_path_buf(), "/inputs"));
            args.push("/inputs");
        }
        let (status, stdout) = capture_bounded(
            sandbox(&mounts)?
                .args(["/run_controls", "--inside"])
                .arg(&stage)
                .args(args)
                .stderr(Stdio::null()),
            MAX_CAPTURE_BYTES,
        )?;
        if !status.success() {
            return Err(io::Error::other(format!("{observer} exited with {status}")));
        }
        Ok(single_frame(&stdout)?.to_vec())
    };
    if mode == "resonator" {
        let probe = || -> Result<(String, Vec<u8>), Box<dyn std::error::Error>> {
            let native =
                resonator_observation::Native::parse(&fs::read(stage.join("v07-v08.json"))?)?;
            let recipe = recipes.join("drive.json");
            serde_json::to_writer(private(&recipe)?, &resonator_observation::drive_recipe())?;
            native.check_drive(&observe("observe_resonator.py", &recipe, None)?)?;
            let recipe = recipes.join("energy.json");
            serde_json::to_writer(private(&recipe)?, &native.energy_recipe()?)?;
            Ok(native.check_energy(&observe("observe_resonator.py", &recipe, None)?)?)
        };
        let (text, words) = probe().unwrap_or_else(|reason| {
            eprintln!("Isolated CPU resonator probe failed ({reason})");
            process::exit(1)
        });
        let summary = temp.join("resonator-observation.txt");
        private(&summary)?.write_all(text.as_bytes())?;
        private(&temp.join("energy.json"))?.write_all(&words)?;
        checked(Command::new(&controls).arg("check-energy").arg(summary))?;
        println!("CPU resonator probe exited successfully");
        return Ok(());
    }

    let (device, log) = if cuda {
        ("cuda", "near-tie-cuda.stderr")
    } else {
        checked(
            sandbox(&[(root.join("candidate/benchmarks/odaq.py"), "/odaq.py")])?
                .arg(venv.join("bin/python"))
                .arg("-IB")
                .arg(venv.join("test_odaq_device.py")),
        )?;
        println!("Installed ODAQ device controls passed");
        ("cpu", "near-tie.stderr")
    };
    let native = fs::read_to_string(stage.join("near-tie.jsonl"))?;
    walk_observation::validate_native(&native).unwrap_or_else(|reason| blocked(&reason));
    let inputs = recipes.join(format!("near-tie-{device}.json"));
    serde_json::to_writer(private(&inputs)?, &walk_observation::inputs())?;
    let (tie_status, tie_stdout) = capture_bounded(
        sandbox(&[
            (
                root.join("observers/tools/verification/observe_walk.py"),
                "/observe_walk.py",
            ),
            (inputs, "/inputs.json"),
        ])?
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
        let calls = if batched { "batched" } else { "scalar" };
        let recipe = recipes.join(format!("controls-{run}.json"));
        checked(
            Command::new(&controls)
                .args(["recipe", calls])
                .stdout(private(&recipe)?),
        )?;
        let raw = observe("observe_controls.py", &recipe, Some(&temp.join("inputs")))
            .unwrap_or_else(|reason| blocked(&format!("isolated CPU replay ({run}): {reason}")));
        let observation = temp.join(format!("candidate-observation-{run}.json"));
        private(&observation)?.write_all(&raw)?;
        // Only the host joins these distances to the native rows.
        let (status, joined) = capture_bounded(
            Command::new(&controls)
                .arg("assemble")
                .arg(&stage)
                .arg(&observation)
                .arg(calls),
            MAX_CAPTURE_BYTES,
        )?;
        if !status.success() {
            blocked(&format!("CPU replay comparison ({run})"));
        }
        let joined: serde_json::Value = serde_json::from_slice(&joined)?;
        serde_json::to_writer(
            private(&temp.join(format!("candidate-controls-{run}.json")))?,
            &joined["report"],
        )?;
        if batched {
            serde_json::to_writer(private(&order)?, &joined["order"])?;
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
        for bad in [
            b"short".to_vec(),
            pack(&[b"one", b"two"]),
            [pack(&[b"one"]), b"extra".to_vec()].concat(),
            {
                let mut truncated = pack(&[b"one"]);
                truncated.pop();
                truncated
            },
        ] {
            assert!(single_frame(&bad).is_err());
        }
        // Embedded NUL bytes survive intact without truncation.
        let one = b"one\0still-one\n";
        assert_eq!(single_frame(&pack(&[one]))?, one);

        let dir = support::Scratch::new();
        let path = dir.0.join("report");
        private(&path)?.write_all(one)?;
        assert!(private(&path).is_err());
        assert_eq!(fs::read(&path)?, one);
        assert_eq!(fs::metadata(&path)?.permissions().mode() & 0o777, 0o600);
        Ok(())
    }

    #[test]
    fn reference_files_cannot_be_mounted_for_the_candidate() -> io::Result<()> {
        let dir = support::Scratch::new();
        let (stage, inputs) = (dir.0.join("zimt"), dir.0.join("candidate-inputs"));
        fs::create_dir(&stage)?;
        fs::create_dir(&inputs)?;
        fs::write(stage.join("smoke.json"), b"answers")?;
        fs::write(inputs.join("recipe.json"), b"inputs")?;
        std::os::unix::fs::symlink(stage.join("smoke.json"), inputs.join("link.json"))?;
        let allowed = [inputs.clone(), dir.0.join("not-created")];
        let check = |src: PathBuf| check_mounts(&[(src, "/recipe.json")], &allowed);
        check(inputs.join("recipe.json"))?;
        // The file, its directory, a directory above it, and a link among the inputs.
        for planted in [
            stage.join("smoke.json"),
            stage.clone(),
            dir.0.clone(),
            inputs.join("link.json"),
        ] {
            assert!(check(planted.clone()).is_err(), "{}", planted.display());
        }
        check(inputs.join("recipe.json"))
    }

    #[test]
    fn a_visible_reference_stops_the_candidate_before_it_runs() -> io::Result<()> {
        let dir = support::Scratch::new();
        let error = inside(&dir.0, &[]).unwrap_err();
        assert_eq!(
            error.to_string(),
            "native references visible to the candidate"
        );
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
