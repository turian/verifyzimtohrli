//! profile_cpu -- COMMAND [ARG ...]. Only the CPU_PROFILE record goes to stderr.
use std::collections::BTreeSet;
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek};
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::Path;
use std::process::{self, Command, Stdio};
use std::time::{Duration, Instant};
use std::{env, thread};

fn read(path: impl AsRef<Path>) -> String {
    fs::read(path)
        .unwrap_or_default()
        .into_iter()
        .map(|b| {
            if b.is_ascii() {
                char::from(b)
            } else {
                '\u{fffd}'
            }
        })
        .collect()
}

fn cpu_list(list: &str) -> Option<BTreeSet<u32>> {
    let mut cpus = BTreeSet::new();
    for part in list.trim().split(',') {
        let (first, last) = part.split_once('-').unwrap_or((part, part));
        cpus.extend(first.parse::<u32>().ok()?..=last.parse::<u32>().ok()?);
    }
    Some(cpus)
}

pub fn affinity() -> BTreeSet<u32> {
    read("/proc/thread-self/status")
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:").and_then(cpu_list))
        .unwrap_or_default()
}

fn quoted(s: &str) -> String {
    use std::fmt::Write;
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\0'..='\x1f' => write!(out, "\\u{:04x}", c as u32).unwrap(),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

fn span<T: PartialOrd + std::fmt::Debug + Copy>(mut values: impl Iterator<Item = T>) -> String {
    let Some(first) = values.next() else {
        return "null".into();
    };
    let (mut count, mut min, mut max) = (1, first, first);
    for value in values {
        count += 1;
        if value < min {
            min = value;
        }
        if value > max {
            max = value;
        }
    }
    format!(r#"{{"count":{count},"min":{min:?},"max":{max:?}}}"#)
}

fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

// Snapshots describe only the initial affinity mask. They never give an effective clock.
fn snapshot(allowed: &BTreeSet<u32>, info: &str, root: &Path) -> String {
    let mut models = BTreeSet::new();
    let mut mhz = Vec::new();
    for block in info.split("\n\n") {
        let mut cpu = "";
        let mut model = "";
        let mut freq = "";
        for (key, value) in block.lines().filter_map(|line| line.split_once(':')) {
            match key.trim() {
                "processor" => cpu = value.trim(),
                "model name" => model = value.trim(),
                "cpu MHz" => freq = value.trim(),
                _ => (),
            }
        }
        if !cpu.bytes().all(|b| b.is_ascii_digit())
            || !cpu.parse().is_ok_and(|id: u32| allowed.contains(&id))
        {
            continue;
        }
        if !model.is_empty() {
            models.insert(model);
        }
        if let Ok(value) = freq.parse()
            && positive(value)
        {
            mhz.push(value);
        }
    }
    let frequencies = |name: &str| {
        span(allowed.iter().filter_map(|cpu| {
            let text = read(root.join(format!("cpu{cpu}/cpufreq")).join(name));
            let text = text.trim();
            if !text.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            text.parse::<u64>().ok().filter(|&n| n > 0)
        }))
    };
    let names = models.into_iter().map(quoted).collect::<Vec<_>>().join(",");
    format!(
        r#""models":[{names}],"nominal_base_khz":{},"cpuinfo_cur_khz_snapshot":{},"proc_mhz_snapshot":{}"#,
        frequencies("base_frequency"),
        frequencies("cpuinfo_cur_freq"),
        span(mhz.into_iter())
    )
}

fn counters(text: &str) -> Option<(u64, f64, f64)> {
    let (mut cycles, mut ms) = (None, None);
    for line in text.lines() {
        let fields: Vec<_> = line.split(';').take(5).map(str::trim).collect();
        let [raw, unit, event, runtime, percent] = fields[..] else {
            continue;
        };
        if raw.is_empty() {
            continue;
        }
        if runtime.parse::<u64>().ok()? == 0 || percent.parse::<f64>().ok()? != 100.0 {
            return None;
        }
        match (event, unit) {
            ("cycles:uk", "") if cycles.is_none() => cycles = Some(raw.parse::<u64>().ok()?),
            ("task-clock:uk", "msec" | "ms") if ms.is_none() => ms = Some(raw.parse::<f64>().ok()?),
            _ => return None,
        }
    }
    let (cycles, ms) = (cycles?, ms?);
    let ghz = cycles as f64 / ms / 1e6;
    (cycles > 0 && positive(ms) && positive(ghz)).then_some((cycles, ms, ghz))
}

fn perf(log: &File) -> Command {
    let fd = log.as_raw_fd();
    let mut cmd = Command::new("perf");
    cmd.args([
        "stat",
        "--log-fd",
        &fd.to_string(),
        "-x",
        ";",
        "--no-big-num",
        "-e",
        "cycles:uk,task-clock:uk",
        "--",
    ]);
    unsafe extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }
    // Clear close-on-exec only in the child, like pass_fds. fcntl is async-signal-safe.
    unsafe {
        cmd.pre_exec(move || {
            const F_SETFD: i32 = 2;
            if fcntl(fd, F_SETFD, 0) == -1 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }
    cmd
}

fn measured(log: &mut File) -> Option<(u64, f64, f64)> {
    log.rewind().ok()?;
    let mut text = String::new();
    log.read_to_string(&mut text).ok()?;
    counters(&text)
}

// Probe a disposable command. Never retry the requested workload.
fn probe() -> Option<File> {
    let path = env::temp_dir().join(format!(".profile-cpu-{}", process::id()));
    let mut log = OpenOptions::new()
        .create_new(true)
        .read(true)
        .write(true)
        .mode(0o600)
        .open(&path)
        .ok()?;
    fs::remove_file(path).ok()?;
    let mut child = perf(&log)
        .arg("/usr/bin/true")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let start = Instant::now();
    loop {
        if let Some(status) = child.try_wait().ok()? {
            if !status.success() {
                return None;
            }
            break;
        }
        if start.elapsed() >= Duration::from_secs(5) {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        thread::sleep(Duration::from_millis(10));
    }
    measured(&mut log)?;
    log.rewind().ok()?;
    log.set_len(0).ok()?;
    Some(log)
}

pub fn run(args: &[OsString]) -> i32 {
    let allowed = affinity();
    let machine = Command::new("/usr/bin/uname")
        .arg("-m")
        .output()
        .ok()
        .filter(|out| out.status.success())
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .unwrap_or_else(|| env::consts::ARCH.into());
    let count = if allowed.is_empty() {
        "null".into()
    } else {
        allowed.len().to_string()
    };
    let snapshot = snapshot(
        &allowed,
        &read("/proc/cpuinfo"),
        Path::new("/sys/devices/system/cpu"),
    );
    let mut log = probe();
    let mut cmd = match &log {
        Some(log) => {
            let mut cmd = perf(log);
            cmd.arg(&args[0]);
            cmd
        }
        None => Command::new(&args[0]),
    };
    let start = Instant::now();
    let code = match cmd.args(&args[1..]).stderr(Stdio::null()).status() {
        Ok(status) => status.code().unwrap_or_else(|| -status.signal().unwrap()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => 127,
        Err(_) => 126,
    };
    let wall = start.elapsed().as_secs_f64();
    let clock = match log.as_mut().filter(|_| code == 0).and_then(measured) {
        Some((cycles, ms, ghz)) => format!(
            r#""perf cycles:uk / task-clock:uk","cycles":{cycles},"task_clock_ms":{ms:?},"effective_ghz":{ghz:?}"#
        ),
        None => quoted("UNMEASURED"),
    };
    eprintln!(
        r#"{{"schema":"CPU_PROFILE","architecture":{},"affinity_logical_cpus":{count},"scope":"whole invocation including staging and inherited workers","effective_clock":{clock},{snapshot},"wall_seconds":{wall:?},"returncode":{code}}}"#,
        quoted(machine.trim_end())
    );
    if code < 0 { 128 - code } else { code }
}

fn main() {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.len() < 2 || args[0] != "--" {
        eprintln!(r#"{{"schema":"CPU_PROFILE","status":"INVALID_ARGUMENTS"}}"#);
        process::exit(2);
    }
    process::exit(run(&args[1..]));
}

#[cfg(test)]
mod tests {
    use super::*;
    const VALID: &str = "6000000000;;cycles:uk;2000000000;100.00;\n2000.000;msec;task-clock:uk;2000000000;100.00;\n";

    #[test]
    fn only_complete_matched_events_give_a_clock() {
        let expected = Some((6_000_000_000, 2000.0, 3.0));
        assert_eq!(counters(VALID), expected);
        for bad in [
            String::new(),
            VALID.repeat(2),
            VALID.lines().next().unwrap().into(),
            VALID.replace("msec", "sec"),
            VALID.replace("cycles:uk", "cycles:u"),
            VALID.replace("100.00", "50.00"),
            VALID.replace("6000000000", "<not supported>"),
            VALID.replace("2000.000", "0"),
            VALID.replace("2000.000", "nan"),
            VALID.replace(";2000000000;", ";0;"),
            VALID.replace("6000000000", "0"),
            VALID.replace("2000.000", "1e-310"),
        ] {
            assert_eq!(counters(&bad), None, "{bad}");
        }
        assert_eq!(counters(VALID), expected);
        assert_eq!(counters(&VALID.replace("msec", "ms")), expected);
    }

    #[test]
    fn affinity_filters_private_fields_and_nominal_clock() {
        let root = env::temp_dir().join(format!("cpu-snapshot-{}", process::id()));
        fs::create_dir(&root).unwrap();
        let freq = root.join("cpu3/cpufreq");
        fs::create_dir_all(&freq).unwrap();
        fs::write(freq.join("base_frequency"), "2200000\n").unwrap();
        let info = "processor: 0\nmodel name: other\n\nprocessor: 3\nmodel name: CPU example\ncpu MHz: 2400\nSerial: private\n";
        let result = snapshot(&BTreeSet::from([3]), info, &root);
        fs::remove_dir_all(root).unwrap();
        assert_eq!(
            result,
            r#""models":["CPU example"],"nominal_base_khz":{"count":1,"min":2200000,"max":2200000},"cpuinfo_cur_khz_snapshot":null,"proc_mhz_snapshot":{"count":1,"min":2400.0,"max":2400.0}"#
        );
        assert_eq!(cpu_list("3,5-7"), Some(BTreeSet::from([3, 5, 6, 7])));
        assert_eq!(quoted("a\"b\\\t"), r#""a\"b\\\u0009""#);
    }

    #[test]
    fn runs_once_preserving_stdout_status_and_privacy() {
        let dir = env::temp_dir().join(format!("cpu-command-{}", process::id()));
        fs::create_dir(&dir).unwrap();
        let wrapper = dir.join("profile_cpu");
        let compile = |src: &Path, name: &str| {
            assert!(
                Command::new("rustc")
                    .arg("--edition=2024")
                    .arg(src)
                    .arg("-o")
                    .arg(dir.join(name))
                    .status()
                    .unwrap()
                    .success()
            );
        };
        compile(Path::new(file!()), "profile_cpu");
        let invalid = Command::new(&wrapper).arg("--").output().unwrap();
        assert_eq!(invalid.status.code(), Some(2));
        assert_eq!(
            invalid.stderr,
            b"{\"schema\":\"CPU_PROFILE\",\"status\":\"INVALID_ARGUMENTS\"}\n"
        );
        for (mode, status) in [
            ("missing", 0),
            ("denied", 17),
            ("allowed", 0),
            ("allowed", 19),
        ] {
            if mode == "denied" {
                let src = dir.join("perf.rs");
                fs::write(&src, r#"
                    use std::os::unix::{io::FromRawFd, process::CommandExt};
                    use std::io::Write;
                    fn main() {
                        eprintln!("private");
                        if std::env::var("MODE").unwrap() == "denied" { std::process::exit(1) }
                        let args: Vec<_> = std::env::args().collect();
                        assert_eq!(args[2], "--log-fd");
                        let mut log = unsafe { std::fs::File::from_raw_fd(args[3].parse().unwrap()) };
                        log.write_all(std::env::var("COUNTERS").unwrap().as_bytes()).unwrap();
                        assert_eq!(args[9], "--");
                        panic!("{}", std::process::Command::new(&args[10]).args(&args[11..]).exec());
                    }
                "#).unwrap();
                compile(&src, "perf");
            }
            let out = Command::new(&wrapper)
                .args([
                    "--",
                    "/bin/sh",
                    "-c",
                    "echo result; echo private >&2; exit \"$1\"",
                    "child",
                    &status.to_string(),
                ])
                .env("PATH", &dir)
                .env("MODE", mode)
                .env("COUNTERS", VALID)
                .output()
                .unwrap();
            assert_eq!(out.status.code(), Some(status));
            assert_eq!(out.stdout, b"result\n");
            let receipt = String::from_utf8(out.stderr).unwrap();
            assert!(!receipt.contains("private") && !receipt.contains(dir.to_str().unwrap()));
            let clock = if mode == "allowed" && status == 0 {
                r#".effective_ghz == 3 and .cycles == 6000000000 and .task_clock_ms == 2000"#
            } else {
                r#".effective_clock == "UNMEASURED" and (has("effective_ghz") | not)"#
            };
            let check = format!(
                r#"length == 1 and (.[0] | .schema == "CPU_PROFILE" and .returncode == {status} and {clock})"#
            );
            let path = dir.join("receipt");
            fs::write(&path, receipt).unwrap();
            assert!(
                Command::new("jq")
                    .arg("-es")
                    .arg(check)
                    .arg(path)
                    .stdout(Stdio::null())
                    .status()
                    .unwrap()
                    .success(),
                "{mode} {status}"
            );
        }
        fs::remove_dir_all(dir).unwrap();
    }
}
