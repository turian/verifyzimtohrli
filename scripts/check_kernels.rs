//! Check one paranoid Comparator run, independently of lake check.

use std::{collections::BTreeMap, env, fs};

const EXPECTED: [&str; 7] = [
    "Lean default kernel accepts the solution",
    "Lean paranoid kernel accepts the solution",
    "lean4lean kernel accepts the solution",
    "nanoda kernel accepts the solution",
    "con-leche kernel accepts the solution",
    "con-ron kernel accepts the solution",
    "Your solution is okay!",
];

fn check(lines: &[&str]) -> Result<(), String> {
    let mut verdicts = BTreeMap::new();
    for &line in lines {
        if line.contains("kernel accepts")
            || line.contains("kernel rejected")
            || line.contains("Error while interacting with")
            || line.contains("Your solution is okay!")
        {
            *verdicts.entry(line).or_insert(0) += 1;
        }
    }
    if verdicts.len() != EXPECTED.len() || EXPECTED.iter().any(|&s| verdicts.get(s) != Some(&1)) {
        return Err(format!(
            "incomplete or conflicting Comparator results: {verdicts:?}"
        ));
    }
    Ok(())
}

fn require_rejection(lines: &[&str]) -> Result<(), String> {
    if check(lines).is_ok() {
        return Err("accepted a damaged Comparator log".into());
    }
    Ok(())
}

fn audit(log: &str) -> Result<(), String> {
    let lines: Vec<_> = log
        .split([
            '\n', '\r', '\x0b', '\x0c', '\x1c', '\x1d', '\x1e', '\u{85}', '\u{2028}', '\u{2029}',
        ])
        .collect();
    check(&lines)?;
    // Damage the actual run, one receipt at a time, then recheck the original.
    for receipt in EXPECTED {
        let mut altered = lines.clone();
        altered.retain(|&line| line != receipt);
        require_rejection(&altered)?;
    }
    for extra in [
        "nanoda kernel accepts the solution",
        "nanoda kernel rejected the solution",
    ] {
        let mut altered = lines.clone();
        altered.push(extra);
        require_rejection(&altered)?;
    }
    check(&lines)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = env::args_os().nth(1).ok_or("usage: check_kernels LOG")?;
    audit(&fs::read_to_string(path)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOG: &str = "starting Comparator
nanoda kernel accepts the solution
Lean default kernel accepts the solution
con-ron kernel accepts the solution
lean4lean kernel accepts the solution
con-leche kernel accepts the solution
Lean paranoid kernel accepts the solution
Your solution is okay!";

    #[test]
    fn require_each_exact_receipt_once() {
        audit(&LOG.replace('\n', "\r\n")).unwrap();
        for receipt in LOG.lines().skip(1) {
            assert!(audit(&LOG.replace(receipt, "")).is_err());
            assert!(audit(&format!("{LOG}\n{receipt}")).is_err());
        }
    }

    #[test]
    fn reject_conflicts_even_with_every_success() {
        for extra in [
            "nanoda kernel rejected the solution",
            "Error while interacting with lean4lean",
            "unknown kernel accepts the solution",
            "prefix: Your solution is okay!",
        ] {
            assert!(audit(&format!("{LOG}\n{extra}")).is_err());
        }
    }
}
