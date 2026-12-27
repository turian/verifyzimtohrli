//! `make mutants FILES=...`: cargo-mutants with plain `cargo test` on named files.
//!
//! Survivors, timeouts and a run that catches nothing all fail. So does a run in which more
//! than a tenth of the mutants did not compile, because those were never tested. We first mutate a
//! small crate with a deliberately weak test, which the same rule must reject.
use std::error::Error;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::{env, fs};

const VERSION: &str = "cargo-mutants 27.1.0";

/// The tests that exercise each verdict file. Other files get the whole suite.
const TESTS: &[(&str, &[&str])] = &[
    (
        "src/compare.rs",
        &[
            "--lib",
            "--test=compare",
            "--test=schema",
            "--test=mutations",
            "--test=stress_checkers",
            "--test=evidence_readers",
            "--test=odaq_compare",
        ],
    ),
    ("src/gradient.rs", &["--lib", "--test=gradient"]),
    (
        "src/odaq.rs",
        &[
            "--lib",
            "--bin=odaq",
            "--test=odaq_compare",
            "--test=compare",
            "--test=stress_checkers",
            "--test=evidence_readers",
        ],
    ),
];

/// The planted mistake: nothing asks what happens above the limit.
const CONTROL: &str = "pub fn accepts(x: f64) -> bool {\n    x <= 1.0\n}\n\n\
    #[cfg(test)]\nmod tests {\n    #[test]\n    fn accepts_zero() {\n        \
    assert!(super::accepts(0.0));\n    }\n}\n";
const CONTROL_MANIFEST: &str = "[workspace]\n\n[package]\nname = \"weak-control\"\n\
    version = \"0.0.0\"\nedition = \"2024\"\n";

#[derive(Debug, Default)]
struct Tally {
    succeeded: bool,
    caught: usize,
    missed: usize,
    timeout: usize,
    unviable: usize,
}

impl Tally {
    fn passes(&self) -> bool {
        let total = self.caught + self.missed + self.timeout + self.unviable;
        self.succeeded
            && self.caught > 0
            && self.missed == 0
            && self.timeout == 0
            && 10 * self.unviable <= total
    }

    fn read(out: &Path, succeeded: bool) -> Self {
        // A missing list counts as empty, so an absent report catches nothing.
        let count = |name: &str| {
            fs::read_to_string(out.join("mutants.out").join(name))
                .map_or(0, |text| text.lines().filter(|l| !l.is_empty()).count())
        };
        Self {
            succeeded,
            caught: count("caught.txt"),
            missed: count("missed.txt"),
            timeout: count("timeout.txt"),
            unviable: count("unviable.txt"),
        }
    }
}

/// The union of test targets, or nothing (the whole suite) for an unmapped file.
fn tests_for(files: &[String]) -> Vec<&'static str> {
    let mut wanted = Vec::new();
    for file in files {
        let Some((_, tests)) = TESTS.iter().find(|(name, _)| name == file) else {
            return Vec::new();
        };
        for test in *tests {
            if !wanted.contains(test) {
                wanted.push(*test);
            }
        }
    }
    wanted
}

fn mutate(dir: &Path, out: &Path, args: &[String]) -> Result<Tally, Box<dyn Error>> {
    let mut command = Command::new("cargo");
    command
        .args(["mutants", "--test-tool", "cargo", "--minimum-test-timeout", "20"])
        .arg("--output")
        .arg(out)
        .args(args)
        .current_dir(dir)
        .env("CARGO_NET_OFFLINE", "true");
    if env::var_os("CARGO_BUILD_JOBS").is_none() {
        command.env("CARGO_BUILD_JOBS", "8");
    }
    let status = command.status()?;
    Ok(Tally::read(out, status.success()))
}

fn run(files: &[String]) -> Result<(), Box<dyn Error>> {
    let work: PathBuf = env::current_dir()?
        .join("target")
        .join(format!("mutants-gate-{}", std::process::id()));
    let control = work.join("control");
    fs::create_dir_all(control.join("src"))?;
    fs::write(control.join("Cargo.toml"), CONTROL_MANIFEST)?;
    fs::write(control.join("src/lib.rs"), CONTROL)?;
    let weak = mutate(&control, &work.join("control-out"), &[])?;
    if weak.passes() || weak.caught == 0 || weak.missed == 0 {
        return Err(format!("the weak control was not reported as surviving: {weak:?}").into());
    }
    println!("make mutants: the weak control was rejected as expected: {weak:?}");

    let mut args = vec!["--cargo-arg=--locked".to_owned()];
    args.extend(tests_for(files).iter().map(|t| format!("--cargo-arg={t}")));
    for file in files {
        args.extend(["--file".to_owned(), file.clone()]);
    }
    let out = work.join("out");
    let tally = mutate(Path::new("."), &out, &args)?;
    println!("make mutants: {tally:?}, report in {}", out.display());
    if !tally.passes() {
        return Err("survivors, timeouts, too many mutants that did not compile, no caught mutant or a failed run".into());
    }
    Ok(())
}

fn blocked(files: &[String]) -> Option<String> {
    if files.is_empty() {
        return Some("set FILES to the changed verdict files, for example FILES=src/compare.rs".into());
    }
    if let Some(bad) = files.iter().find(|f| {
        !f.starts_with("src/") || f.starts_with("src/proofs/") || !f.ends_with(".rs")
            || !Path::new(f).is_file()
    }) {
        return Some(format!("{bad} is not a Rust source file under src/"));
    }
    let found = Command::new("cargo").args(["mutants", "--version"]).output().is_ok_and(|out| {
        out.status.success() && String::from_utf8_lossy(&out.stdout).trim() == VERSION
    });
    (!found).then(|| format!("{VERSION} is not on PATH"))
}

fn main() -> ExitCode {
    let files: Vec<String> = env::args().skip(1).collect();
    if let Some(why) = blocked(&files) {
        eprintln!("BLOCKED make mutants: {why}");
        return ExitCode::from(2);
    }
    match run(&files) {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("make mutants FAILED: {why}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Tally, tests_for};

    #[test]
    fn survivors_timeouts_and_empty_runs_fail() {
        let good = || Tally { succeeded: true, caught: 3, missed: 0, timeout: 0, unviable: 0 };
        assert!(good().passes());
        assert!(!Tally { succeeded: false, ..good() }.passes());
        assert!(!Tally { caught: 0, ..good() }.passes());
        assert!(!Tally { missed: 1, ..good() }.passes());
        assert!(!Tally { timeout: 1, ..good() }.passes());
        assert!(Tally { caught: 18, unviable: 2, ..good() }.passes());
        assert!(!Tally { caught: 17, unviable: 2, ..good() }.passes());
        assert!(!Tally::read(std::path::Path::new("no-such-report"), true).passes());
    }

    #[test]
    fn an_unmapped_file_runs_the_whole_suite() {
        let files = |names: &[&str]| names.iter().map(|n| n.to_string()).collect::<Vec<_>>();
        assert_eq!(tests_for(&files(&["src/gradient.rs"])), ["--lib", "--test=gradient"]);
        assert!(tests_for(&files(&["src/gradient.rs", "src/schema.rs"])).is_empty());
    }
}
