//! Report hosted checks for this checkout. Keep this file buildable with rustc alone.
use std::process::{Command, ExitCode, Stdio};

const HELP: &str = "make test    Wait for the offline Rust and Lean checks on GitHub.
make verify  Wait for those checks and the two native reference smoke tests.
make check   Alias for verify.
make deploy  Unsupported. We have no deployment path.

Use a clean PR or main checkout with bakery and GitHub read access.
We report the existing runs for HEAD. We do not build the suite or qualify a wheel.
Read the final suite receipt for PASS 0, FAIL 1, BLOCKED 2 or PENDING 3.
Make maps any failed recipe to exit 2.";

const BLOCKED: u8 = 2;
const LABELS: [&str; 4] = ["PASS", "FAIL", "BLOCKED", "PENDING"];
const RUNS: &str = "https://github.com/turian/verifyzimtohrli/actions/runs/";

fn git(args: &[&str]) -> Option<String> {
    let output = Command::new("git").args(args).output().ok()?;
    output.status.success().then_some(())?;
    String::from_utf8(output.stdout).ok()
}

fn clean_head() -> Option<String> {
    if !git(&["status", "--porcelain", "--untracked-files=normal"])?.is_empty() {
        return None;
    }
    let head = git(&["rev-parse", "--verify", "HEAD"])?;
    let head = head.trim_end();
    (head.len() == 40
        && head
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()))
    .then(|| head.to_owned())
}

fn wait(workflow: &str) -> Option<(i32, String)> {
    let output = Command::new("bakery")
        .args(["ci-wait", "-workflow", workflow])
        .stderr(Stdio::inherit())
        .output()
        .ok()?;
    Some((
        output.status.code()?,
        String::from_utf8(output.stdout).ok()?,
    ))
}

fn valid_receipt(line: &str, code: i32, head: &str) -> bool {
    let Some(label) = LABELS.get(code as usize) else {
        return false;
    };
    let prefix = format!("test-full: {label} {code} run=");
    let Some(run) = line
        .strip_prefix(&prefix)
        .and_then(|s| s.strip_suffix(&format!(" sha={head}")))
    else {
        return false;
    };
    if run == "none" {
        return code >= i32::from(BLOCKED);
    }
    run.strip_prefix(RUNS).is_some_and(|id| {
        !id.is_empty() && !id.starts_with('0') && id.bytes().all(|b| b.is_ascii_digit())
    })
}

fn report(
    target: &str,
    mut snapshot: impl FnMut() -> Option<String>,
    mut run: impl FnMut(&str) -> Option<(i32, String)>,
    mut emit: impl FnMut(&str),
) -> u8 {
    let Some(head) = snapshot() else {
        eprintln!("BLOCKED cannot identify a clean checkout");
        emit(&format!("suite: BLOCKED 2 target={target} sha=none"));
        return BLOCKED;
    };
    let mut code = BLOCKED;
    for workflow in ["ci", "Native references"] {
        emit(&format!("Checking \"{workflow}\" at {head}"));
        let Some((status, output)) = run(workflow) else {
            eprintln!("BLOCKED cannot read hosted checks with bakery ci-wait");
            break;
        };
        let line = output.strip_suffix('\n').unwrap_or(&output);
        if !valid_receipt(line, status, &head) {
            eprintln!("BLOCKED missing or inconsistent bakery receipt (exit {status})");
            break;
        }
        if snapshot().as_deref() != Some(&head) {
            eprintln!("BLOCKED cannot confirm the same clean checkout after waiting");
            break;
        }
        emit(line);
        if status != 0 || target == "test" || workflow == "Native references" {
            code = status as u8;
            break;
        }
    }
    let label = LABELS[code as usize];
    emit(&format!("suite: {label} {code} target={target} sha={head}"));
    code
}

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [arg] = args.as_slice() else {
        eprintln!("{HELP}");
        return BLOCKED.into();
    };
    match arg.to_str() {
        Some("help") => {
            println!("{HELP}");
            ExitCode::SUCCESS
        }
        Some("deploy") => {
            eprintln!("BLOCKED this project has no deployment path");
            BLOCKED.into()
        }
        Some(target @ ("test" | "verify")) => {
            report(target, clean_head, wait, |line| println!("{line}")).into()
        }
        _ => {
            eprintln!("{HELP}");
            BLOCKED.into()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEAD: &str = "12b207d648d6f4922cb8f6a49d7333309b811c54";
    const OTHER: &str = "0992915da5ae4718c110406ebcc82ed353bb7b32";

    fn clean() -> Option<String> {
        Some(HEAD.into())
    }

    fn receipt(id: &str) -> String {
        format!("test-full: PASS 0 run={RUNS}{id} sha={HEAD}\n")
    }

    #[test]
    fn scope_and_result() {
        for (target, status, run) in [
            ("test", 0, "49481529276"),
            ("verify", 0, "49481529357"),
            ("verify", 1, "49481529276"),
            ("verify", 2, "none"),
            ("verify", 3, "49481529357"),
        ] {
            let label = LABELS[status as usize];
            let mut calls = vec![];
            let mut lines = vec![];
            let run = if run == "none" {
                run.into()
            } else {
                format!("{RUNS}{run}")
            };
            let last = format!("test-full: {label} {status} run={run} sha={HEAD}");
            let code = report(
                target,
                clean,
                |workflow| {
                    calls.push(workflow.to_owned());
                    if workflow == "ci" && target == "verify" && status != 1 {
                        Some((0, receipt("49481529276")))
                    } else {
                        Some((status, last.clone()))
                    }
                },
                |line| lines.push(line.to_owned()),
            );
            assert_eq!(i32::from(code), status);
            if target == "test" || status == 1 {
                assert_eq!(calls, ["ci"]);
            } else {
                assert_eq!(calls, ["ci", "Native references"]);
                assert_eq!(lines[1], receipt("49481529276").trim_end());
            }
            assert_eq!(lines[lines.len() - 2], last);
            assert_eq!(
                lines.last().unwrap(),
                &format!("suite: {label} {code} target={target} sha={HEAD}")
            );
        }
    }

    #[test]
    fn reject_unbound_receipts() {
        let pass = receipt("49481529276");
        for (status, output) in [
            (0, pass.replace(HEAD, OTHER)),
            (0, pass.replace(HEAD, &HEAD[..10])),
            (0, String::new()),
            (0, pass.replace("verifyzimtohrli", "torchzimtohrli")),
            (0, format!("test-full: PASS 0 run=none sha={HEAD}")),
            (0, receipt("0")),
            (0, receipt("01")),
            (0, receipt("123/456")),
            (0, format!("{pass}{pass}")),
            (0, format!("{pass}\n")),
            (1, pass.clone()),
            (0, pass.replace("PASS", "FAIL")),
            (0, pass.replace("PASS 0", "PASS 3")),
            (-1, pass.clone()),
        ] {
            let mut lines = vec![];
            let code = report(
                "test",
                clean,
                |_| Some((status, output.clone())),
                |s| lines.push(s.to_owned()),
            );
            assert_eq!(code, BLOCKED);
            assert!(lines.iter().all(|s| !s.contains("PASS")));
            assert!(lines.last().unwrap().starts_with("suite: BLOCKED 2"));
        }
    }

    #[test]
    fn reject_dirty_or_moved_head_and_missing_second_run() {
        assert_eq!(
            report("verify", || None, |_| panic!("dirty checkout"), |_| {}),
            BLOCKED
        );
        let mut heads = [clean(), Some(OTHER.into())].into_iter();
        assert_eq!(
            report(
                "verify",
                || heads.next().unwrap(),
                |_| Some((0, receipt("1"))),
                |s| assert!(!s.contains("PASS"))
            ),
            BLOCKED
        );
        assert_eq!(
            report(
                "verify",
                clean,
                |name| (name == "ci").then(|| (0, receipt("1"))),
                |s| assert!(!s.starts_with("suite: PASS"))
            ),
            BLOCKED
        );
    }
}
