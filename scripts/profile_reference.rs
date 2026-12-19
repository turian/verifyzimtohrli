//! profile_reference STAGE, from the repository root on the Linux worker.
//! Run the same binary inside the offline image to link and time the public probe.
#[path = "../adapters/reference/bubblewrap.rs"]
mod bubblewrap;
#[allow(dead_code)]
mod profile_cpu;

use std::ffi::OsString;
use std::io;
use std::path::Path;
use std::process::{self, Command};
use std::{env, fs};

const NATIVE_RLIMIT_AS_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const PROFILE_TIMEOUT_SECS: u64 = 120;
const FRAMING_TIMEOUT_SECS: u64 = 60;

fn guarded_native_args(program: &str, extra_args: &[&str], timeout_secs: u64) -> Vec<OsString> {
    let mut args = vec![
        OsString::from("timeout"),
        OsString::from("--kill-after=5s"),
        OsString::from(format!("{timeout_secs}s")),
        OsString::from("prlimit"),
        OsString::from(format!("--as={NATIVE_RLIMIT_AS_BYTES}")),
        OsString::from("--"),
        OsString::from(program),
    ];
    args.extend(extra_args.iter().map(OsString::from));
    args
}

fn checked(cmd: &mut Command) -> io::Result<()> {
    let status = cmd.status()?;
    if !status.success() {
        process::exit(status.code().unwrap_or(1));
    }
    Ok(())
}

fn output(cmd: &mut Command) -> io::Result<String> {
    let result = cmd.output()?;
    if !result.status.success() {
        return Err(io::Error::other(format!(
            "{} failed",
            cmd.get_program().to_string_lossy()
        )));
    }
    Ok(String::from_utf8(result.stdout)
        .map_err(io::Error::other)?
        .trim_end_matches('\n')
        .into())
}

fn objects(list: &str) -> io::Result<Vec<&str>> {
    let mut files: Vec<_> = list.lines().collect();
    if files.len() != 11 {
        return Err(io::Error::other("expected 11 reference objects"));
    }
    files.sort_unstable();
    Ok(files)
}

fn inside() -> io::Result<()> {
    let flags = env::var("CXXFLAGS").map_err(io::Error::other)?;
    let list =
        output(Command::new("find").args(["build", "-name", "*.o", "!", "-name", "pyohrli.o"]))?;
    checked(
        Command::new("g++")
            .arg("-std=c++17")
            .args(flags.split_ascii_whitespace())
            .args(["-Icpp", "-Ithird_party/highway", "/profile.cc"])
            .args(objects(&list)?)
            .args(["-o", "/tmp/score"]),
    )?;
    checked(Command::new("sha256sum").args(["/profile.cc", "/tmp/score"]))?;
    let score_args = guarded_native_args("/tmp/score", &[], PROFILE_TIMEOUT_SECS);
    let code = profile_cpu::run(&score_args);
    if code != 0 {
        process::exit(code);
    }
    if env::var("GITHUB_EVENT_NAME").as_deref() == Ok("workflow_dispatch") {
        let framing_args =
            guarded_native_args("/stage/native", &["--framing"], FRAMING_TIMEOUT_SECS);
        checked(Command::new(&framing_args[0]).args(&framing_args[1..]))?;
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let stage = env::args_os()
        .nth(1)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            io::Error::other("expected the absolute path to a completed reference stage")
        })?;
    if stage == "--inside"
        && env::args_os().next().as_deref() == Some("/profile_reference".as_ref())
    {
        return inside();
    }
    let stage = fs::canonicalize(stage)?;
    checked(
        Command::new("python3")
            .args(["-I", "-B", "adapters/reference/dispatch.py", "--check"])
            .arg(&stage),
    )?;
    let pin = |query: &str| {
        output(Command::new("jq").args(["-er", query, "adapters/reference/pins.json"]))
    };
    let image = pin(r#".image | select(test("@sha256:[0-9a-f]{64}$"))"#)?;
    let flags = pin(".cxxflags")?;
    let cpu = profile_cpu::affinity()
        .first()
        .copied()
        .ok_or_else(|| io::Error::other("missing CPU affinity"))?;
    let uid = output(Command::new("id").arg("-u"))?;
    let gid = output(Command::new("id").arg("-g"))?;
    let probe = env::current_dir()?.join("scripts/profile_google.cc");
    if let Some(binary) = env::var_os("NATIVE_DEVBOX_BWRAP") {
        return checked(
            bubblewrap::sandbox(Path::new(&binary), &stage, false)
                .arg("--ro-bind")
                .arg(&probe)
                .args(["/profile.cc", "--ro-bind"])
                .arg(env::current_exe()?)
                .args([
                    "/profile_reference",
                    "--setenv",
                    "CXXFLAGS",
                    &flags,
                    "--chdir",
                    "/stage/source",
                    "--",
                    "taskset",
                    "--cpu-list",
                    &cpu.to_string(),
                    "/profile_reference",
                    "--inside",
                ]),
        );
    }
    let mount =
        |src: &Path, dst: &str| format!("type=bind,src={},dst={dst},readonly", src.display());
    checked(Command::new("docker").args([
        "run",
        "--rm",
        "--pull=never",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user",
        &format!("{uid}:{gid}"),
        "--cpuset-cpus",
        &cpu.to_string(),
        "--tmpfs",
        "/tmp:rw,exec,nosuid,nodev,mode=1777",
        "-e",
        "GITHUB_EVENT_NAME",
        "-e",
        "HOME=/tmp",
        "-e",
        &format!("CXXFLAGS={flags}"),
        "--mount",
        &mount(&stage, "/stage"),
        "--mount",
        &mount(&probe, "/profile.cc"),
        "--mount",
        &mount(&env::current_exe()?, "/profile_reference"),
        "-w",
        "/stage/source",
        &image,
        "/profile_reference",
        "--inside",
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn require_all_eleven_objects_in_link_order() {
        let list = (0..11)
            .rev()
            .map(|i| format!("build/{i}.o\n"))
            .collect::<String>();
        let files = objects(&list).unwrap();
        assert_eq!(&files[..3], &["build/0.o", "build/1.o", "build/10.o"]);
        assert!(objects(&files[1..].join("\n")).is_err());
        assert!(objects(&(list + "extra.o\n")).is_err());
    }

    #[test]
    fn native_profiling_commands_enforce_timeout_and_rlimit_as() {
        let score = guarded_native_args("/tmp/score", &[], PROFILE_TIMEOUT_SECS);
        assert_eq!(
            score,
            vec![
                OsString::from("timeout"),
                OsString::from("--kill-after=5s"),
                OsString::from(format!("{PROFILE_TIMEOUT_SECS}s")),
                OsString::from("prlimit"),
                OsString::from(format!("--as={NATIVE_RLIMIT_AS_BYTES}")),
                OsString::from("--"),
                OsString::from("/tmp/score"),
            ]
        );

        let framing = guarded_native_args("/stage/native", &["--framing"], FRAMING_TIMEOUT_SECS);
        assert_eq!(
            framing,
            vec![
                OsString::from("timeout"),
                OsString::from("--kill-after=5s"),
                OsString::from(format!("{FRAMING_TIMEOUT_SECS}s")),
                OsString::from("prlimit"),
                OsString::from(format!("--as={NATIVE_RLIMIT_AS_BYTES}")),
                OsString::from("--"),
                OsString::from("/stage/native"),
                OsString::from("--framing"),
            ]
        );
    }
}
