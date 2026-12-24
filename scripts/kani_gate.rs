//! `make kani`: run each harness with the staged Kani and read what it reports.
//!
//! A proof must verify and reach every case it names. A planted mistake must fail
//! on the named assertion. We never download anything.
use std::env;
use std::path::PathBuf;
use std::process::{Command, ExitCode};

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
            if succeeded
                || !has("VERIFICATION:- FAILED")
                || !has("Complete - 0 successfully verified harnesses, 1 failures, 1 total.")
                || !has(&format!("Failed Checks: {message}"))
            {
                return Err("the planted mistake did not fail on its assertion");
            }
        }
    }
    Ok(())
}

/// The reason we cannot run, if any.
fn blocked() -> Option<String> {
    // `cargo kani` downloads its bundle when it is missing, so look first.
    let home = env::var_os("KANI_HOME")
        .map(PathBuf::from)
        .or_else(|| env::var_os("HOME").map(|h| PathBuf::from(h).join(".kani")));
    let bundle = home.map(|h| h.join(format!("kani-{VERSION}")));
    if !bundle.as_ref().is_some_and(|b| b.is_dir()) {
        return Some(format!(
            "the Kani {VERSION} bundle is not staged under KANI_HOME or ~/.kani"
        ));
    }
    let found = Command::new("cargo").args(["kani", "--version"]).output().is_ok_and(|out| {
        out.status.success()
            && String::from_utf8_lossy(&out.stdout).split_whitespace().any(|w| w == VERSION)
    });
    (!found).then(|| format!("cargo kani {VERSION} is not on PATH"))
}

fn main() -> ExitCode {
    if let Some(why) = blocked() {
        eprintln!("BLOCKED make kani: {why}");
        return ExitCode::from(2);
    }
    let mut failures = Vec::new();
    for (name, expect) in HARNESSES {
        println!("== {name}");
        let output = Command::new("cargo")
            .args(["kani", "--lib", "--harness", name])
            .env("CARGO_NET_OFFLINE", "true")
            .output();
        let verdict = match output {
            Ok(out) => {
                let log = String::from_utf8_lossy(&out.stdout);
                print!("{log}{}", String::from_utf8_lossy(&out.stderr));
                judge(expect, out.status.success(), &log)
            }
            Err(_) => Err("cargo did not start"),
        };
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
    use super::{Expect, HARNESSES, Planted, Proof, judge};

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
    fn only_the_expected_report_passes() {
        let good = "VERIFICATION:- SUCCESSFUL\n ** 2 of 2 cover properties satisfied\n\
                    Complete - 1 successfully verified harnesses, 0 failures, 1 total.\n";
        let proof: Expect = Proof(2);
        assert!(judge(&proof, true, good).is_ok());
        assert!(judge(&proof, false, good).is_err());
        assert!(judge(&proof, true, "").is_err());
        assert!(judge(&proof, true, &good.replace("2 of 2", "1 of 2")).is_err());
        assert!(judge(&proof, true, &good.replace("1 total", "2 total")).is_err());

        let bad = "Failed Checks: a NaN gap never agrees\nVERIFICATION:- FAILED\n\
                   Complete - 0 successfully verified harnesses, 1 failures, 1 total.\n";
        let planted = Planted("a NaN gap never agrees");
        assert!(judge(&planted, false, bad).is_ok());
        assert!(judge(&planted, true, bad).is_err());
        assert!(judge(&planted, true, good).is_err());
        // A compile error or another failed assertion is no evidence.
        assert!(judge(&planted, false, "error: could not compile").is_err());
        assert!(judge(&planted, false, &bad.replace("NaN gap", "other")).is_err());
    }
}
