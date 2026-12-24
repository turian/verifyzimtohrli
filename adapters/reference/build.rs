//! Build and check the pinned references in the offline GCC container.

use std::env;
use std::fs::{self, File};
use std::io::{self, Write};
use std::panic::Location;
use std::path::Path;
use std::process::{self, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

const PYTHON: &str = "/stage/python/bin/python3.13";
const SOURCE: &str = "cpp/zimt/zimtohrli.cc";
const PROBE_RLIMIT_AS_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const WORKER_RLIMIT_AS_BYTES: u64 = 4 * 1024 * 1024 * 1024;
const CANARY_RLIMIT_AS_BYTES: u64 = 256 * 1024 * 1024;
const PROBE_TIMEOUT_SECS: u64 = 60;
const WORKER_TIMEOUT_SECS: u64 = 120;
const CANARY_TIMEOUT_SECS: u64 = 15;
const ALLOC_CANARY_EXIT_CODE: i32 = 42;
const SIGABRT: i32 = 6;
const SIGKILL: i32 = 9;

// stage.py publishes only the line number and selected diagnostic labels.
#[track_caller]
fn fail(error: impl std::fmt::Display, code: i32) -> ! {
    let line = Location::caller().line();
    let _ = fs::write("/stage/build-failure-line", format!("{line}\n"));
    eprintln!("{error}");
    process::exit(code)
}

#[track_caller]
fn must<T, E: std::fmt::Display>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => fail(error, 1),
    }
}

#[track_caller]
fn run(cmd: &mut Command) {
    let status = must(cmd.status());
    if !status.success() {
        fail(status, status.code().unwrap_or(1));
    }
}

fn guarded_command(program: &str, rlimit_as_bytes: u64) -> Command {
    let mut cmd = Command::new("prlimit");
    cmd.arg(format!("--as={rlimit_as_bytes}"))
        .arg("--")
        .arg(program);
    cmd
}

fn guarded_adapter_command(args: &[&str], rlimit_as_bytes: u64) -> Command {
    let mut cmd = guarded_command(PYTHON, rlimit_as_bytes);
    cmd.env("CC", "gcc")
        .env("CXX", "g++")
        .args(["-I", "-B"])
        .args(args);
    cmd
}

fn is_expected_alloc_canary_outcome(code: Option<i32>, signal: Option<i32>) -> bool {
    matches!(code, Some(ALLOC_CANARY_EXIT_CODE)) || matches!(signal, Some(SIGKILL | SIGABRT))
}

fn alloc_canary_outcome_ok(status: process::ExitStatus) -> bool {
    #[cfg(unix)]
    let signal = {
        use std::os::unix::process::ExitStatusExt;
        status.signal()
    };
    #[cfg(not(unix))]
    let signal = None;
    is_expected_alloc_canary_outcome(status.code(), signal)
}

#[track_caller]
fn run_guarded_status(cmd: &mut Command, timeout: Duration) -> process::ExitStatus {
    let mut child = must(cmd.spawn());
    let start = Instant::now();
    loop {
        if let Some(status) = must(child.try_wait()) {
            return status;
        }
        if start.elapsed() >= timeout {
            let _ = child.kill();
            let _ = child.wait();
            fail(format!("guarded subprocess timed out after {}s", timeout.as_secs()), 124);
        }
        thread::sleep(Duration::from_millis(10));
    }
}

#[track_caller]
fn run_guarded(cmd: &mut Command, timeout: Duration) {
    let status = run_guarded_status(cmd, timeout);
    if !status.success() {
        fail(status, status.code().unwrap_or(1));
    }
}

#[track_caller]
fn install(packages: &[&str], target: Option<&str>) {
    let mut pip = Command::new(PYTHON);
    pip.args([
        "-I",
        "-m",
        "pip",
        "install",
        "--isolated",
        "--no-index",
        "--no-deps",
        "--no-compile",
        "--no-cache-dir",
    ]);
    if let Some(dir) = target {
        pip.args(["--target", dir]);
    }
    let wheels: Vec<_> = must(fs::read_dir("/stage"))
        .map(|entry| must(entry).file_name())
        .collect();
    for package in packages {
        let prefix = format!("{package}-");
        let mut matches = wheels.iter().filter(|name| {
            name.to_str()
                .is_some_and(|s| s.starts_with(&prefix) && s.ends_with(".whl"))
        });
        let (Some(wheel), None) = (matches.next(), matches.next()) else {
            fail(format!("expected one {package} wheel"), 1);
        };
        pip.arg(wheel);
    }
    run(&mut pip);
}

// The pristine probes reuse the extension's scoring object. Only the
// instrumented probes replace it with a generated translation unit.
fn objects(list: &str) -> (Vec<&str>, Vec<&str>) {
    let mut pristine: Vec<_> = list
        .lines()
        .filter(|path| !Path::new(path).ends_with("pyohrli.o"))
        .collect();
    pristine.sort_unstable();
    let common = pristine
        .iter()
        .copied()
        .filter(|path| !Path::new(path).ends_with("zimtohrli.o"))
        .collect();
    (pristine, common)
}

fn command(program: &str) -> Command {
    let mut cmd = Command::new(program);
    cmd.env("CC", "gcc").env("CXX", "g++");
    cmd
}

// Google's recorded scores depend on how glibc rounds these functions. A build that
// links its own copies scores differently, so each must be an import from glibc.
fn missing_glibc_imports(symbols: &str) -> Vec<&'static str> {
    let imported = |name: &str| {
        symbols.lines().any(|line| {
            let mut words = line.split_whitespace();
            words.next() == Some("U")
                && words
                    .next()
                    .and_then(|symbol| symbol.split_once("@GLIBC_"))
                    .is_some_and(|(symbol, _)| symbol == name)
        })
    };
    // GCC can merge a sine and a cosine of the same angle.
    let merged = imported("sincosf");
    ["cosf", "sinf", "logf", "expf", "pow"]
        .into_iter()
        .filter(|name| !imported(name) && !(merged && matches!(*name, "cosf" | "sinf")))
        .collect()
}

#[track_caller]
fn missing_imports_of(path: &Path) -> Vec<&'static str> {
    let output = must(command("nm").args(["-D", "--undefined-only"]).arg(path).output());
    if !output.status.success() {
        fail(output.status, 1);
    }
    missing_glibc_imports(must(std::str::from_utf8(&output.stdout)))
}

#[track_caller]
fn adapter(args: &[&str]) {
    run(command(PYTHON).args(["-I", "-B"]).args(args));
}

fn main() {
    // doctest imports the named .py file with its directory on sys.path,
    // without entering observe.py's scoring CLI or needing inline Python.
    run(Command::new(PYTHON).args(["-I", "-B", "-m", "doctest", "/adapter/observe.py"]));
    install(&["numpy", "scipy"], None);
    install(&["zimtohrli"], Some("/stage/challenge_era"));
    install(&["setuptools"], Some("/stage/build-tools"));

    must(env::set_current_dir("/stage/source"));
    let flags = must(env::var("CXXFLAGS"));
    run(command(PYTHON)
        .env("CXXFLAGS", format!("{flags} -save-temps=obj"))
        .env("LDFLAGS", "-Wl,-Map=/stage/extension.map")
        .env("PYTHONPATH", "/stage/build-tools")
        .args(["setup.py", "build", "--build-lib", "/stage/google_latest"]));
    let found = must(
        Command::new("find")
            .args(["build", "-name", "*.o"])
            .stderr(Stdio::inherit())
            .output(),
    );
    if !found.status.success() {
        fail(found.status, found.status.code().unwrap_or(1));
    }
    let (pristine, common) = objects(must(std::str::from_utf8(&found.stdout)));
    let mut compiler = vec!["g++", "-std=c++17"];
    compiler.extend(flags.split_ascii_whitespace());
    compiler.extend(["-Icpp", "-Ithird_party/highway"]);
    let compile = || {
        let mut cmd = command(compiler[0]);
        cmd.args(&compiler[1..]);
        cmd
    };

    let (input, mut writer) = must(io::pipe());
    must(writer.write_all(
        b"#include \"hwy/detect_targets.h\"\nstatic_assert(HWY_TARGETS == HWY_SSE2);\n",
    ));
    drop(writer);
    run(compile()
        .args(["-x", "c++", "-fsyntax-only", "-"])
        .stdin(input));

    // Export and runtime-assert hwy::TargetName(HWY_STATIC_TARGET) == "SSE2"
    // alongside the runtime FMA-contraction canary under production flags.
    must(fs::write(
        "/tmp/build-canary.cc",
        r#"#include "hwy/targets.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string_view>

static_assert(HWY_TARGETS == HWY_SSE2, "expected static HWY_SSE2 target");
static_assert(HWY_STATIC_TARGET == HWY_SSE2, "expected HWY_STATIC_TARGET == HWY_SSE2");

static uint32_t bits(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

int main() {
  const char* name = hwy::TargetName(HWY_STATIC_TARGET);
  if (name == nullptr || std::string_view(name) != "SSE2") return 11;
  volatile float a = 1.0f + 0x1p-12f;
  volatile float b = 1.0f + 0x1p-12f;
  volatile float c = -(1.0f + 0x1p-11f);
  const float uncontracted = a * b + c;
  const float planted_fma = std::fmaf(a, b, c);
  if (bits(uncontracted) != 0x00000000u) return 12;
  if (bits(planted_fma) != 0x33800000u) return 13;
  std::cout << "{\"static_target\":\"" << name
            << "\",\"fma_contraction_observed\":false"
            << ",\"uncontracted_bits\":\"00000000\""
            << ",\"planted_fma_bits\":\"33800000\"}\n";
  return 0;
}
"#,
    ));
    run(compile()
        .arg("/tmp/build-canary.cc")
        .args(&common)
        .args(["-o", "/tmp/build-canary"]));
    run_guarded(
        guarded_command("/tmp/build-canary", PROBE_RLIMIT_AS_BYTES)
            .stdout(must(File::create("/stage/build-canary.json"))),
        Duration::from_secs(CANARY_TIMEOUT_SECS),
    );

    // Planted allocate-until-fail canary proving RLIMIT_AS caps runaway C++ allocations.
    must(fs::write(
        "/tmp/alloc-canary.cc",
        r#"#include <cstddef>
#include <new>
#include <vector>

int main() {
  std::vector<std::vector<char>> chunks;
  constexpr std::size_t kChunk = 16u * 1024u * 1024u;
  try {
    for (int i = 0; i < 64; ++i) {
      chunks.emplace_back(kChunk, 1);
    }
  } catch (const std::bad_alloc&) {
    return 42;
  }
  return 0;
}
"#,
    ));
    run(command("g++").args(["-std=c++17", "-O2", "/tmp/alloc-canary.cc", "-o", "/tmp/alloc-canary"]));
    let alloc_status = run_guarded_status(
        &mut guarded_command("/tmp/alloc-canary", CANARY_RLIMIT_AS_BYTES),
        Duration::from_secs(CANARY_TIMEOUT_SECS),
    );
    if !alloc_canary_outcome_ok(alloc_status) {
        fail(
            format!(
                "RLIMIT_AS allocate-until-fail canary returned unexpected status {alloc_status} (expected exit {ALLOC_CANARY_EXIT_CODE}, SIGKILL, or SIGABRT)"
            ),
            1,
        );
    }

    run(compile().arg("/alignment/native.cc").args(&pristine).args([
        "-Wl,-Map=/stage/native.map",
        "-o",
        "/stage/native",
    ]));
    let extension = must(fs::read_dir("/stage/google_latest"))
        .map(|entry| must(entry).path())
        .find(|path| path.extension().is_some_and(|suffix| suffix == "so"));
    let Some(extension) = extension else {
        fail("missing extension", 1);
    };
    for path in [extension.as_path(), Path::new("/stage/native")] {
        let missing = missing_imports_of(path);
        if !missing.is_empty() {
            fail(format!("{}: not imported from glibc: {missing:?}", path.display()), 1);
        }
    }
    // The planted mistake: a program with its own logf must be caught.
    must(fs::write(
        "/tmp/own-logf.cc",
        r#"#include <cmath>
extern "C" float logf(float x) noexcept { return x; }
int main(int n, char**) {
  const float x = n;
  return std::cos(x) + std::sin(x + 1) + std::log(x) + std::exp(x) + std::pow(double(x), 0.3) > 9;
}
"#,
    ));
    run(compile().args(["/tmp/own-logf.cc", "-o", "/tmp/own-logf"]));
    if missing_imports_of(Path::new("/tmp/own-logf")) != ["logf"] {
        fail("the import check accepted a program with its own logf", 1);
    }
    run(command(PYTHON)
        .args(["-I", "-B", "/adapter/dispatch.py"])
        .args(&compiler));

    // Additional trace state may only appear on stderr.
    adapter(&["/alignment/trace.py", SOURCE, "/tmp/trace.cc"]);
    run(compile()
        .args(["/alignment/native.cc", "/tmp/trace.cc"])
        .args(&common)
        .args(["-o", "/tmp/observed"]));
    run_guarded(
        guarded_command("/stage/native", PROBE_RLIMIT_AS_BYTES)
            .stdout(must(File::create("/tmp/pristine.json"))),
        Duration::from_secs(PROBE_TIMEOUT_SECS),
    );
    run_guarded(
        guarded_command("/tmp/observed", PROBE_RLIMIT_AS_BYTES)
            .stdout(must(File::create("/tmp/observed.json")))
            .stderr(must(File::create("/tmp/v09.jsonl"))),
        Duration::from_secs(PROBE_TIMEOUT_SECS),
    );
    run(Command::new("cmp").args(["/tmp/pristine.json", "/tmp/observed.json"]));
    adapter(&["/alignment/trace.py", "--check", "/tmp/v09.jsonl"]);
    must(fs::copy("/tmp/v09.jsonl", "/stage/v09.jsonl"));

    // Compare one-shot and split frames against each unmodified call.
    adapter(&["/filter/trace.py", SOURCE, "/tmp/filter.cc"]);
    run(compile()
        .arg("/filter/native.cc")
        .args(&pristine)
        .args(["-o", "/tmp/filter-pristine"]));
    run(compile()
        .args(["/filter/native.cc", "/tmp/filter.cc"])
        .args(&common)
        .args(["-o", "/tmp/filter-observed"]));
    run_guarded(
        &mut guarded_adapter_command(
            &["/filter/trace.py", "--check", "/stage/v07-v08.json"],
            WORKER_RLIMIT_AS_BYTES,
        ),
        Duration::from_secs(WORKER_TIMEOUT_SECS),
    );
    must(env::set_current_dir("/stage"));
    adapter(&["/adapter/observe.py", "--seal"]);
    adapter(&["/adapter/dispatch.py", "--check", "/stage"]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_observers_replace_the_scoring_object() {
        let (pristine, common) = objects(
            "build/z.o\nbuild/zimtohrli.o\nbuild/cpp/pyohrli.o\nbuild/a.o\nbuild/other-zimtohrli.o\n",
        );
        assert_eq!(
            pristine,
            [
                "build/a.o",
                "build/other-zimtohrli.o",
                "build/z.o",
                "build/zimtohrli.o"
            ]
        );
        assert_eq!(
            common,
            ["build/a.o", "build/other-zimtohrli.o", "build/z.o"]
        );
    }

    #[test]
    fn math_functions_must_be_glibc_imports() {
        let imports = "U cosf@GLIBC_2.2.5\n U sinf@GLIBC_2.2.5\n U logf@GLIBC_2.27\n \
                       U expf@GLIBC_2.27\n U pow@GLIBC_2.29\n";
        assert!(missing_glibc_imports(imports).is_empty());
        let merged = imports.replace("cosf", "sincosf").replace("U sinf@GLIBC_2.2.5\n", "");
        assert!(missing_glibc_imports(&merged).is_empty());

        // Planted mistakes: a bundled function, another C library, and no imports at all.
        assert_eq!(missing_glibc_imports(&imports.replace("U logf", "T logf")), ["logf"]);
        assert_eq!(missing_glibc_imports(&imports.replace("expf@GLIBC_2.27", "expf")), ["expf"]);
        assert_eq!(missing_glibc_imports(""), ["cosf", "sinf", "logf", "expf", "pow"]);
    }

    #[test]
    fn guarded_command_wraps_binary_with_prlimit_as() {
        let cmd = guarded_command("/stage/native", PROBE_RLIMIT_AS_BYTES);
        assert_eq!(cmd.get_program(), "prlimit");
        let args: Vec<_> = cmd.get_args().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(
            args,
            [&format!("--as={PROBE_RLIMIT_AS_BYTES}"), "--", "/stage/native"]
        );

        let filter_cmd = guarded_adapter_command(
            &["/filter/trace.py", "--check", "/stage/v07-v08.json"],
            WORKER_RLIMIT_AS_BYTES,
        );
        assert_eq!(filter_cmd.get_program(), "prlimit");
        let filter_args: Vec<_> = filter_cmd.get_args().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(
            filter_args,
            [
                &format!("--as={WORKER_RLIMIT_AS_BYTES}"),
                "--",
                PYTHON,
                "-I",
                "-B",
                "/filter/trace.py",
                "--check",
                "/stage/v07-v08.json",
            ]
        );
    }

    #[test]
    fn alloc_canary_requires_exact_oom_or_exit_42_outcome() {
        // Positive controls: caught std::bad_alloc (42), OOM SIGKILL (9), or SIGABRT (6).
        assert!(is_expected_alloc_canary_outcome(Some(42), None));
        assert!(is_expected_alloc_canary_outcome(None, Some(SIGKILL)));
        assert!(is_expected_alloc_canary_outcome(None, Some(SIGABRT)));

        // Planted-mistake negative controls: exit 0, generic exit 1, usage exit 2,
        // timeout 124, not-executable 126, missing binary 127, and unrelated signals must fail.
        for bad_code in [0, 1, 2, 41, 43, 124, 126, 127] {
            assert!(
                !is_expected_alloc_canary_outcome(Some(bad_code), None),
                "unexpectedly accepted exit code {bad_code}"
            );
        }
        for bad_signal in [1, 2, 11, 15] {
            assert!(
                !is_expected_alloc_canary_outcome(None, Some(bad_signal)),
                "unexpectedly accepted signal {bad_signal}"
            );
        }
        assert!(!is_expected_alloc_canary_outcome(None, None));

        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;

            assert!(alloc_canary_outcome_ok(process::ExitStatus::from_raw(42 << 8)));
            assert!(alloc_canary_outcome_ok(process::ExitStatus::from_raw(SIGKILL)));
            assert!(alloc_canary_outcome_ok(process::ExitStatus::from_raw(SIGABRT)));
            assert!(!alloc_canary_outcome_ok(process::ExitStatus::from_raw(0)));
            assert!(!alloc_canary_outcome_ok(process::ExitStatus::from_raw(1 << 8)));
            assert!(!alloc_canary_outcome_ok(process::ExitStatus::from_raw(127 << 8)));
            assert!(!alloc_canary_outcome_ok(process::ExitStatus::from_raw(11)));
        }
    }
}
