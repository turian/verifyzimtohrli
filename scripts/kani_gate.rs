//! `make kani`: run each harness with the staged Kani and read what it reports.
//!
//! A proof must verify and reach every case it names. A planted mistake must fail
//! on the named assertion. We never download anything.
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, ExitCode};
use std::time::Instant;

const VERSION: &str = "0.68.0";

enum Expect {
    /// Verifies, with this many cover properties, all satisfied.
    Proof(usize),
    /// Fails on the assertion with this message.
    Planted(&'static str),
}
use Expect::{Planted, Proof};

const HARNESSES: &[(&str, Expect)] = &[
    ("allowance_rule", Proof(2)),
    ("planted_allowance_accepts_negative_zero", Planted("an accepted allowance has no sign bit")),
    ("tolerance_is_finite_or_refused", Proof(2)),
    ("tolerance_of_an_accepted_allowance", Proof(2)),
    ("operand_rule", Proof(2)),
    ("planted_nan_operand_passes", Planted("a NaN operand never passes on tolerance")),
    ("decoded_words_are_finite", Proof(2)),
    ("distance_domain", Proof(2)),
    ("rank_keys_need_two_accepted_distances", Proof(2)),
    ("observations_reject_nonfinite_numbers", Proof(2)),
    ("probe_slopes_and_budgets_are_finite", Proof(1)),
    ("classification_rule", Proof(3)),
    ("planted_nan_gap_agrees", Planted("a NaN gap never agrees")),
    ("budget_check_refuses_bad_operands", Proof(3)),
    ("owned_gradients_are_finite_and_do_not_leak", Proof(2)),
];

/// Harnesses that admit infinities on purpose, so IEEE-754 makes NaN inside the
/// code under test. Kani reports each NaN it sees as a failure unless we pass
/// `--no-overflow-checks`, which in 0.68.0 drops the NaN and C division checks.
/// That hides no defect we care about here: making a NaN is neither a panic nor
/// undefined behaviour, the harnesses assert what each result may be, and Rust's
/// own integer overflow and bounds panics are still checked.
const NAN_OPERANDS: [&str; 3] =
    ["tolerance_is_finite_or_refused", "operand_rule", "classification_rule"];

fn arguments(name: &str) -> Vec<&str> {
    let mut args = vec!["kani", "--lib", "--harness", name];
    if NAN_OPERANDS.contains(&name) {
        args.push("--no-overflow-checks");
    }
    args
}

fn judge(expect: &Expect, succeeded: bool, log: &str) -> Result<(), &'static str> {
    let has = |wanted: &str| log.lines().any(|line| line.trim() == wanted);
    match *expect {
        Proof(covers) => {
            if !succeeded
                || !has("VERIFICATION:- SUCCESSFUL")
                || !has("Complete - 1 successfully verified harnesses, 0 failures, 1 total.")
            {
                return Err("the proof did not verify exactly one harness");
            }
            if !has(&format!("** {covers} of {covers} cover properties satisfied")) {
                return Err("a named case is unreachable or uncounted");
            }
        }
        Planted(message) => {
            // Kani's `assert!` reports a literal message as source text, quotes included.
            if succeeded
                || !has("VERIFICATION:- FAILED")
                || !has("Complete - 0 successfully verified harnesses, 1 failures, 1 total.")
                || !has(&format!("Failed Checks: \"{message}\""))
            {
                return Err("the planted mistake did not fail on its assertion");
            }
        }
    }
    Ok(())
}

/// Whether cargo's install record lists this launcher version. The list of
/// binaries after the package may span several lines.
fn recorded(crates: &str) -> bool {
    crates
        .split_once(&format!("\n\"kani-verifier {VERSION} ("))
        .and_then(|(_, entry)| entry.split_once(']'))
        .is_some_and(|(entry, _)| entry.contains("\"cargo-kani\""))
}

/// The bundle a shell launcher runs the driver from, if it is this version's.
/// Devbox workers stage Kani this way. Such a script has no download step.
fn scripted_bundle(script: &[u8]) -> Option<PathBuf> {
    let text = std::str::from_utf8(script).ok().filter(|t| t.starts_with("#!"))?;
    let runs_driver = text
        .lines()
        .any(|line| line.starts_with("exec ") && line.contains("\"$kani/bin/kani-driver\""));
    let bundle = PathBuf::from(text.lines().find_map(|line| line.strip_prefix("kani="))?);
    let named = bundle.file_name().is_some_and(|n| n == format!("kani-{VERSION}").as_str());
    (runs_driver && named).then_some(bundle)
}

/// The launcher to run, or the reason we cannot.
///
/// A `cargo install` launcher downloads the bundle of its own version when that is
/// missing, even for `--version`. So before we run anything we require either a
/// script that runs a staged driver of this version, or cargo's install record
/// for this version together with its bundle.
fn launcher() -> Result<PathBuf, String> {
    let path = env::var_os("PATH").unwrap_or_default();
    let found = env::split_paths(&path).map(|d| d.join("cargo-kani")).find(|f| f.is_file());
    let Some(found) = found else {
        return Err("cargo-kani is not on PATH".into());
    };
    if let Some(bundle) = fs::read(&found).ok().and_then(|s| scripted_bundle(&s)) {
        return if bundle.join("bin/kani-driver").is_file() {
            Ok(found)
        } else {
            Err(format!("{} names a bundle without a driver", found.display()))
        };
    }
    let record = found.parent().and_then(|bin| bin.parent()).map(|root| root.join(".crates.toml"));
    if !record.and_then(|r| fs::read_to_string(r).ok()).is_some_and(|r| recorded(&r)) {
        return Err(format!("{} is not known to be Kani {VERSION}", found.display()));
    }
    let home = env::var_os("KANI_HOME")
        .map(PathBuf::from)
        .or_else(|| env::var_os("HOME").map(|h| PathBuf::from(h).join(".kani")));
    if !home.is_some_and(|h| h.join(format!("kani-{VERSION}")).is_dir()) {
        return Err(format!("the Kani {VERSION} bundle is not staged under KANI_HOME or ~/.kani"));
    }
    Ok(found)
}

fn main() -> ExitCode {
    let launcher = match launcher() {
        Ok(path) => path,
        Err(why) => {
            eprintln!("BLOCKED make kani: {why}");
            return ExitCode::from(2);
        }
    };
    let mut failures = Vec::new();
    for (name, expect) in HARNESSES {
        println!("== {name}");
        let started = Instant::now();
        let output = Command::new(&launcher)
            .args(arguments(name))
            .env("CARGO_NET_OFFLINE", "true")
            .output();
        let verdict = match output {
            Ok(out) => {
                let log = String::from_utf8_lossy(&out.stdout);
                print!("{log}{}", String::from_utf8_lossy(&out.stderr));
                judge(expect, out.status.success(), &log)
            }
            Err(_) => Err("cargo-kani did not start"),
        };
        let seconds = started.elapsed().as_secs();
        let word = if verdict.is_ok() { "as expected" } else { "UNEXPECTED" };
        println!("-- {name}: {word} after {seconds} s");
        if let Err(why) = verdict {
            failures.push(format!("{name}: {why}"));
        }
    }
    if failures.is_empty() {
        println!("make kani: {} harnesses behaved as expected", HARNESSES.len());
        return ExitCode::SUCCESS;
    }
    eprintln!("make kani FAILED\n{}", failures.join("\n"));
    ExitCode::FAILURE
}

#[cfg(test)]
mod tests {
    use super::{Expect, HARNESSES, NAN_OPERANDS, Planted, Proof, arguments, judge, recorded, scripted_bundle};

    #[test]
    fn the_gate_runs_every_harness_once() {
        let sources = [
            include_str!("../src/proofs/compare.rs"),
            include_str!("../src/proofs/gradient.rs"),
            include_str!("../src/proofs/odaq.rs"),
            include_str!("../src/proofs/schema.rs"),
        ];
        let mut declared = Vec::new();
        for source in sources {
            let mut proof = false;
            for line in source.lines() {
                proof |= line == "#[kani::proof]";
                if let Some(rest) = line.strip_prefix("fn ").filter(|_| proof) {
                    declared.push(rest.split('(').next().unwrap());
                    proof = false;
                }
            }
        }
        let mut listed: Vec<_> = HARNESSES.iter().map(|(name, _)| *name).collect();
        declared.sort_unstable();
        listed.sort_unstable();
        assert_eq!(declared, listed);
        // `--harness` matches substrings.
        for a in &listed {
            assert_eq!(listed.iter().filter(|b| b.contains(a)).count(), 1, "{a}");
        }
    }

    #[test]
    fn only_the_listed_harnesses_drop_the_nan_check() {
        let dropped: Vec<_> = HARNESSES
            .iter()
            .filter(|(name, _)| arguments(name).contains(&"--no-overflow-checks"))
            .map(|(name, _)| *name)
            .collect();
        assert_eq!(dropped, NAN_OPERANDS);
    }

    #[test]
    fn only_the_recorded_launcher_version_counts() {
        let pretty = "[v1]\n\"kani-verifier 0.68.0 (registry+x)\" = [\n    \"cargo-kani\",\n    \
                      \"kani\",\n]\n";
        let inline = "[v1]\n\"kani-verifier 0.68.0 (registry+x)\" = [\"cargo-kani\", \"kani\"]\n";
        for record in [pretty, inline] {
            assert!(recorded(record));
            assert!(!recorded(&record.replace("0.68.0", "0.67.0")));
            // Another package's binaries do not count.
            assert!(!recorded(&record.replace("\"cargo-kani\",", "")));
        }
        let other = "[v1]\n\"kani-verifier 0.68.0 (x)\" = []\n\"y 1.0.0 (x)\" = [\"cargo-kani\"]\n";
        assert!(!recorded(other));
        assert!(!recorded(""));
    }

    #[test]
    fn a_script_counts_only_if_it_runs_this_versions_driver() {
        let script = "#!/bin/bash\nkani=/opt/kani-0.68.0\nexec -a x \"$kani/bin/kani-driver\" \"$@\"\n";
        let bundle = scripted_bundle(script.as_bytes()).unwrap();
        assert_eq!(bundle.to_str(), Some("/opt/kani-0.68.0"));
        for bad in [
            script.replace("0.68.0", "0.67.0"),
            script.replace("#!/bin/bash", "ELF"),
            script.replace("kani-driver", "kani-verifier"),
        ] {
            assert!(scripted_bundle(bad.as_bytes()).is_none(), "{bad}");
        }
        // Any command beyond the driver can download, or print a passing report.
        for extra in [
            format!("{script}curl example.org\n"),
            script.replace("kani=", "curl example.org\nkani="),
            script.replace("exec -a", "echo VERIFICATION; exit 0\nexec -a"),
        ] {
            assert!(scripted_bundle(extra.as_bytes()).is_none(), "{extra}");
        }
    }

    #[test]
    fn only_the_expected_report_passes() {
        let good = "VERIFICATION:- SUCCESSFUL\n ** 2 of 2 cover properties satisfied\n\
                    Complete - 1 successfully verified harnesses, 0 failures, 1 total.\n";
        let proof: Expect = Proof(2);
        assert!(judge(&proof, true, good).is_ok());
        assert!(judge(&proof, false, good).is_err());
        assert!(judge(&proof, true, "").is_err());
        assert!(judge(&proof, true, &good.replace("2 of 2", "1 of 2")).is_err());
        assert!(judge(&proof, true, &good.replace("1 total", "2 total")).is_err());

        let bad = "Failed Checks: \"a NaN gap never agrees\"\nVERIFICATION:- FAILED\n\
                   Complete - 0 successfully verified harnesses, 1 failures, 1 total.\n";
        let planted = Planted("a NaN gap never agrees");
        assert!(judge(&planted, false, bad).is_ok());
        assert!(judge(&planted, true, bad).is_err());
        assert!(judge(&planted, true, good).is_err());
        // A compile error or another failed assertion is no evidence.
        assert!(judge(&planted, false, "error: could not compile").is_err());
        assert!(judge(&planted, false, &bad.replace("NaN gap", "other")).is_err());
        assert!(judge(&planted, false, &bad.replace('"', "")).is_err());
    }
}
