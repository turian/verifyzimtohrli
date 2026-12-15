//! Build and check the pinned references in the offline GCC container.

use std::env;
use std::fs::{self, File};
use std::io::{self, Write};
use std::panic::Location;
use std::path::Path;
use std::process::{self, Command, Stdio};

const PYTHON: &str = "/stage/python/bin/python3.13";
const SOURCE: &str = "cpp/zimt/zimtohrli.cc";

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
    run(compile().arg("/alignment/native.cc").args(&pristine).args([
        "-Wl,-Map=/stage/native.map",
        "-o",
        "/stage/native",
    ]));
    run(command(PYTHON)
        .args(["-I", "-B", "/adapter/dispatch.py"])
        .args(&compiler));

    // Additional trace state may only appear on stderr.
    adapter(&["/alignment/trace.py", SOURCE, "/tmp/trace.cc"]);
    run(compile()
        .args(["/alignment/native.cc", "/tmp/trace.cc"])
        .args(&common)
        .args(["-o", "/tmp/observed"]));
    run(command("/stage/native").stdout(must(File::create("/tmp/pristine.json"))));
    run(command("/tmp/observed")
        .stdout(must(File::create("/tmp/observed.json")))
        .stderr(must(File::create("/tmp/v09.jsonl"))));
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
    adapter(&["/filter/trace.py", "--check", "/stage/v07-v08.json"]);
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
}
