//! Run from the repository root on a staged Linux worker.

use std::env;
use std::fs::{self, File};
use std::io::{self, Write};
use std::os::unix::fs::DirBuilderExt;
use std::os::unix::process::ExitStatusExt;
use std::path::Path;
use std::process::{self, Child, Command, ExitCode, ExitStatus};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug)]
struct Failure(u8, String);

impl<T: std::fmt::Display> From<T> for Failure {
    fn from(error: T) -> Self {
        Self(1, error.to_string())
    }
}

type Result<T = ()> = std::result::Result<T, Failure>;

fn main() -> ExitCode {
    match run_in_scratch() {
        Ok(()) => ExitCode::SUCCESS,
        Err(Failure(code, message)) => {
            eprintln!("{message}");
            ExitCode::from(code)
        }
    }
}

fn run_in_scratch() -> Result {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let work = env::temp_dir().join(format!("lean-{}-{nonce}", process::id()));
    fs::DirBuilder::new().mode(0o700).create(&work)?;
    let result = check(&work);
    fs::remove_dir_all(work)?;
    result
}

fn start(cmd: &mut Command) -> Result<Child> {
    cmd.spawn().map_err(|error| {
        let code = match error.kind() {
            io::ErrorKind::NotFound => 127,
            io::ErrorKind::PermissionDenied => 126,
            _ => 1,
        };
        Failure(code, format!("{cmd:?}: {error}"))
    })
}

fn require_success(status: ExitStatus, command: &str) -> Result {
    if status.success() {
        return Ok(());
    }
    let code = status
        .code()
        .unwrap_or_else(|| status.signal().map_or(1, |signal| 128 + signal));
    Err(Failure(code as u8, format!("{command}: {status}")))
}

fn run(cmd: &mut Command) -> Result {
    require_success(start(cmd)?.wait()?, &format!("{cmd:?}"))
}

// Merge both streams before tee so the checker sees the live verdicts in order.
fn paranoid(work: &Path, log: &str) -> Result {
    let (reader, writer) = io::pipe()?;
    let mut lake = start(
        Command::new("lake")
            .current_dir(work)
            .args(["comparator", "--paranoid"])
            .stdout(writer.try_clone()?)
            .stderr(writer),
    )?;
    let tee = run(Command::new("tee").arg(work.join(log)).stdin(reader));
    let status = lake.wait()?;
    tee?;
    require_success(status, "lake comparator --paranoid")
}

fn replay(work: &Path) -> Result {
    run(Command::new("lake").current_dir(work).arg("check"))?;
    paranoid(work, "paranoid.log")?;
    run(
        Command::new(env::current_exe()?.with_file_name("check_kernels"))
            .current_dir(work)
            .arg("paranoid.log"),
    )
}

fn reject(work: &Path, action: &str, expected: &str) -> Result {
    let path = work.join("rejection.log");
    let log = File::create(&path)?;
    let status = Command::new("lake")
        .current_dir(work)
        .arg(action)
        .stdout(log.try_clone()?)
        .stderr(log)
        .status()?;
    let output = fs::read_to_string(path)?;
    io::stdout().write_all(output.as_bytes())?;
    require_rejection(status, action, &output, expected)
}

fn require_rejection(status: ExitStatus, action: &str, output: &str, expected: &str) -> Result {
    if status.code() != Some(1) || !output.contains(expected) {
        return Err(
            format!("lake {action}: expected exit 1 and {expected:?}, got {status}").into(),
        );
    }
    // For the fourth axiom, require a kernel-accepted export before policy rejection.
    if action == "check"
        && !output
            .split('\n')
            .any(|s| s == "Lean default kernel accepts the solution")
    {
        return Err("missing default kernel acceptance".into());
    }
    Ok(())
}

const TOTAL_PHASES: u64 = WEAKENINGS.len() as u64 + 4;

fn progress(start: Instant, done: u64, phase: &str) {
    let clock = |s: u64| format!("{}m{:02}s", s / 60, s % 60);
    let elapsed = start.elapsed().as_secs();
    let eta = (elapsed * (TOTAL_PHASES - done))
        .checked_div(done)
        .map(clock)
        .unwrap_or("unknown".into());
    eprintln!(
        "Lean {done}/{TOTAL_PHASES} complete | {phase} | elapsed {} | ETA {eta}",
        clock(elapsed)
    );
}

fn replace_once(source: &str, old: &str, new: &str) -> Result<String> {
    let (before, after) = source
        .split_once(old)
        .ok_or_else(|| format!("missing {old:?}"))?;
    if after.contains(old) {
        return Err(format!("ambiguous mutation of {old:?}").into());
    }
    Ok(format!("{before}{new}{after}"))
}

const SOURCE: &str = "VerifyZimtohrli.lean";
const THEOREM: &str = "\ntheorem diagonal_priority (d r e : Nat)";

// Each extra hypothesis narrows the claim while leaving the proof valid.
const WEAKENINGS: [(&str, &str, &str); 5] = [
    ("diagonal_priority", THEOREM, " (_same : r = e)"),
    (
        "forward_walk_incomplete_and_suboptimal",
        "\ntheorem forward_walk_incomplete_and_suboptimal (diagWeight axialWeight : Nat)",
        " (_unit : diagWeight = axialWeight)",
    ),
    (
        "jasa_and_unit_interval_claims",
        "(hf : f1 < f2)",
        " (_zero_f1 : f1 = 0)",
    ),
    (
        "mutual_zero_substitution",
        "(ba : d b a = 0)",
        " (_sym : ∀ x y, d x y = d y x)",
    ),
    (
        "ranking_cycle_obstruction",
        "(lt : S → S → Prop)",
        " (_total : ∀ x y, x = y ∨ lt x y ∨ lt y x)",
    ),
];

fn weaker(source: &str, anchor: &str, hypothesis: &str) -> Result<String> {
    replace_once(source, anchor, &format!("{anchor}{hypothesis}"))
}

fn changed_selector(source: &str) -> Result<String> {
    // Keep the diagonal theorem and exhibit the new winner on (3, 2, 1).
    let (prefix, _) = source
        .split_once("\ntheorem axial_priority ")
        .ok_or("missing axial_priority")?;
    let mut changed = replace_once(
        prefix,
        "if estimate < reference then .estimate else .reference",
        ".reference",
    )?;
    changed.push_str("\nexample : choose 3 2 1 = .reference := by decide\nend VerifyZimtohrli\n");
    Ok(changed)
}

fn extra_axiom(source: &str) -> Result<String> {
    let changed = replace_once(source, THEOREM, &format!("\naxiom fourth : False{THEOREM}"))?;
    replace_once(
        &changed,
        "\n  simp [choose, Nat.not_lt.mpr hr, Nat.not_lt.mpr he]\n",
        "\n  exact False.elim fourth\n",
    )
}

fn check(work: &Path) -> Result {
    let bwrap = env::var_os("COMPARATOR_BWRAP")
        .filter(|s| !s.is_empty())
        .ok_or("COMPARATOR_BWRAP is unset or empty")?;
    run(Command::new(bwrap).args(["--unshare-user", "--ro-bind", "/", "/", "/usr/bin/true"]))?;

    // Stage only the model and the independent challenge. Never copy a Lake cache.
    for file in [
        "lean-toolchain",
        "lakefile.toml",
        "lake-manifest.json",
        "comparator.json",
        "Challenge.lean",
        "PaperChannels.lean",
        SOURCE,
    ] {
        fs::copy(file, work.join(file))?;
    }
    // The axiom checker also reads both repository configs relative to the root.
    run(
        Command::new(env::current_exe()?.with_file_name("check_axioms"))
            .arg("--check-config")
            .arg(work.join("comparator.json")),
    )?;

    let target = work.join(SOURCE);
    let source = fs::read_to_string(&target)?;
    let start = Instant::now();
    progress(start, 0, "original statement");
    replay(work)?;

    for (i, (name, anchor, hypothesis)) in WEAKENINGS.into_iter().enumerate() {
        progress(start, i as u64 + 1, &format!("weaker {name}"));
        fs::write(&target, weaker(&source, anchor, hypothesis)?)?;
        run(Command::new("lake").current_dir(work).arg("check"))?;
        reject(
            work,
            "comparator",
            &format!("theorem statement do not match: 'VerifyZimtohrli.{name}'"),
        )?;
    }

    progress(start, WEAKENINGS.len() as u64 + 1, "changed selector");
    fs::write(&target, changed_selector(&source)?)?;
    run(Command::new("lake").current_dir(work).arg("check"))?;
    reject(
        work,
        "comparator",
        "Const does not match between challenge and target 'VerifyZimtohrli.choose'",
    )?;

    progress(start, WEAKENINGS.len() as u64 + 2, "extra axiom");
    fs::write(&target, extra_axiom(&source)?)?;
    reject(
        work,
        "check",
        "Axiom 'VerifyZimtohrli.fourth' is not permitted",
    )?;
    reject(work, "comparator", "VerifyZimtohrli.fourth")?;

    progress(start, WEAKENINGS.len() as u64 + 3, "restore and recheck");
    fs::write(target, source)?;
    replay(work)?;
    progress(start, TOTAL_PHASES, "verified");
    println!(
        "Rejected five weaker claims, changed selector and fourth axiom, then rechecked the original."
    );
    Ok(())
}

#[test]
fn independent_mutations() {
    let original = include_str!("../VerifyZimtohrli.lean");
    let changed = changed_selector(original).unwrap();
    for (name, anchor, hypothesis) in WEAKENINGS {
        let weak = weaker(original, anchor, hypothesis).unwrap();
        assert_eq!(weak.replace(hypothesis, ""), original);
        assert!(weaker(&original.repeat(2), anchor, hypothesis).is_err());
        assert!(changed.contains(&format!("theorem {name} ")));
    }
    assert!(changed.contains("if reference < diagonal then\n    .reference\n"));
    assert!(changed.contains("example : choose 3 2 1 = .reference := by decide"));
    assert!(!changed.contains("theorem axial_priority"));
    let axiom = extra_axiom(original).unwrap();
    assert!(axiom.contains("axiom fourth : False\ntheorem diagonal_priority"));
    assert!(axiom.contains("choose d r e = .diagonal := by\n  exact False.elim fourth\n"));
    assert!(extra_axiom(&original.replace("  simp [choose,", "  simp only [choose,")).is_err());
}

#[test]
fn command_failures_keep_their_status() {
    for (raw, expected) in [(2 << 8, 2), (42 << 8, 42), (9, 137)] {
        let failure = require_success(ExitStatus::from_raw(raw), "lake").unwrap_err();
        assert_eq!(failure.0, expected);
    }
}

#[test]
fn rejection_needs_exit_one_and_the_expected_evidence() {
    let expected = "Axiom 'VerifyZimtohrli.fourth' is not permitted";
    let output = format!("Lean default kernel accepts the solution\nerror: {expected}\n");
    require_rejection(ExitStatus::from_raw(1 << 8), "check", &output, expected).unwrap();
    for raw in [0, 2 << 8, 9] {
        assert!(require_rejection(ExitStatus::from_raw(raw), "check", &output, expected).is_err());
    }
    assert!(require_rejection(ExitStatus::from_raw(1 << 8), "check", expected, expected).is_err());
    assert!(
        require_rejection(
            ExitStatus::from_raw(1 << 8),
            "comparator",
            "sandbox failed",
            expected
        )
        .is_err()
    );
}
