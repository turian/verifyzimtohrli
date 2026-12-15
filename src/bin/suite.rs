//! Report hosted checks for this checkout. Keep this file buildable with rustc alone.
use std::io::Write;
use std::process::{Command, ExitCode, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

const HELP: &str = "make test    Wait for the offline Rust and Lean checks on GitHub.
make verify  Wait for those checks and the two native reference smoke tests.
make check   Alias for verify.
make deploy  Unsupported. We have no deployment path.

Use a clean PR or main checkout with bakery, gh and GitHub read access.
We report the existing runs for HEAD. We do not build the suite or qualify a wheel.
Read the final suite receipt for PASS 0, FAIL 1, BLOCKED 2 or PENDING 3.
Make maps any failed recipe to exit 2.";

const FAIL: u8 = 1;
const BLOCKED: u8 = 2;
const PENDING: u8 = 3;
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

// Bakery owns CI polling. Dropping the sender stops the timer without a final sleep.
fn with_heartbeat<T>(
    interval: Duration,
    work: impl FnOnce() -> T,
    mut tick: impl FnMut(Duration) + Send,
) -> T {
    let start = Instant::now();
    tick(start.elapsed());
    std::thread::scope(|scope| {
        let (done, timer) = mpsc::channel::<()>();
        // A failed timer spawn must still let the wait run.
        let _ = std::thread::Builder::new().spawn_scoped(scope, move || {
            while let Err(mpsc::RecvTimeoutError::Timeout) = timer.recv_timeout(interval) {
                tick(start.elapsed());
            }
        });
        let result = work();
        drop(done);
        result
    })
}

fn receipt_id<'a>(line: &'a str, code: i32, head: &str) -> Option<&'a str> {
    let label = LABELS.get(code as usize)?;
    let prefix = format!("test-full: {label} {code} run=");
    let run = line.strip_prefix(&prefix)?.strip_suffix(&format!(" sha={head}"))?;
    if run == "none" {
        return (code >= i32::from(BLOCKED)).then_some(run);
    }
    let id = run.strip_prefix(RUNS)?;
    (!id.is_empty() && !id.starts_with('0') && id.bytes().all(|b| b.is_ascii_digit())).then_some(id)
}

fn required(workflow: &str) -> (&'static str, &'static [&'static str]) {
    match workflow {
        "ci" => (
            "Offline Rust tests and Lean model",
            &[
                "Run the checked-in fixtures without dependency downloads",
                "Replay the model and reject a weaker theorem in a clean sandbox",
            ],
        ),
        "Native references" => (
            "Native reference smoke",
            &[
                "Check the software citation and update policy",
                "Build pinned references and replay offline",
                "Replay the independent synthetic corpus",
                "Check exact repeatability in fresh native processes",
            ],
        ),
        _ => unreachable!("only the two suite workflows are requested"),
    }
}

// bakery already uses gh to find the run. Read that ID directly, without
// selecting a different run if another workflow has since finished.
fn details(workflow: &str, id: &str) -> Option<String> {
    let (job, _) = required(workflow);
    let query = format!(
        r#"([.databaseId,.headSha,.event,.headBranch,.workflowName,.url,.attempt,.status,.conclusion] | @tsv),
           (.jobs[] | select(.name == {job:?}) | (["job",.status,.conclusion] | @tsv),
           (.steps[] | ["step",.name,.status,.conclusion] | @tsv))"#
    );
    let output = Command::new("gh")
        .args(["run", "view", id, "-R", "turian/verifyzimtohrli", "--json",
               "databaseId,headSha,event,headBranch,workflowName,status,conclusion,jobs,url,attempt",
               "--jq", &query])
        .output()
        .ok()?;
    output.status.success().then_some(())?;
    String::from_utf8(output.stdout).ok()
}

fn step_status(workflow: &str, id: &str, head: &str, view: &str) -> u8 {
    let mut lines = view.lines();
    let fields: Vec<_> = lines.next().unwrap_or_default().split('\t').collect();
    let [run, sha, event, branch, name, url, attempt, status, conclusion] = fields.as_slice() else {
        return BLOCKED;
    };
    if *run != id || *sha != head || *name != workflow || *url != format!("{RUNS}{id}")
        || !matches!((*event, *branch), ("push", "main") | ("pull_request", _))
        || attempt.parse::<u64>().unwrap_or(0) == 0
    {
        return BLOCKED;
    }
    match *status {
        "queued" | "in_progress" | "requested" | "waiting" | "pending" => return PENDING,
        "completed" => {}
        _ => return BLOCKED,
    }
    if matches!(*conclusion, "failure" | "timed_out") {
        return FAIL;
    }
    // Preserve duplicates. One successful row cannot mask another occurrence.
    let exactly_one = |prefix: &str| {
        let mut states = lines.clone().filter_map(|line| line.strip_prefix(prefix));
        match (states.next(), states.next()) {
            (Some("completed\tsuccess"), None) => 0,
            (Some("completed\tfailure" | "completed\ttimed_out"), None) => FAIL,
            _ => BLOCKED,
        }
    };
    let job = exactly_one("job\t");
    if job != 0 {
        return job;
    }
    if *conclusion != "success" {
        return BLOCKED;
    }
    for step in required(workflow).1 {
        let result = exactly_one(&format!("step\t{step}\t"));
        if result != 0 {
            return result;
        }
    }
    0
}

fn report(
    target: &str,
    mut snapshot: impl FnMut() -> Option<String>,
    mut run: impl FnMut(&str) -> Option<(i32, String)>,
    mut inspect: impl FnMut(&str, &str) -> Option<String>,
    mut emit: impl FnMut(&str),
    mut progress: impl FnMut(&str) + Send,
) -> u8 {
    let Some(head) = snapshot() else {
        eprintln!("BLOCKED cannot identify a clean checkout");
        emit(&format!("suite: BLOCKED 2 target={target} sha=none"));
        return BLOCKED;
    };
    let mut code = BLOCKED;
    let total = if target == "test" { 1 } else { 2 };
    let mut completed = 0;
    for workflow in ["ci", "Native references"] {
        emit(&format!("Checking \"{workflow}\" at {head}"));
        let phase = format!("{completed}/{total} workflows completed | {workflow}");
        let Some((status, output)) = with_heartbeat(
            Duration::from_secs(30),
            || run(workflow),
            |elapsed| {
                progress(&format!(
                    "{phase} | waiting for {} | elapsed {}s | ETA unavailable",
                    required(workflow).0,
                    elapsed.as_secs()
                ));
            },
        ) else {
            eprintln!("BLOCKED cannot read hosted checks with bakery ci-wait");
            break;
        };
        let line = output.strip_suffix('\n').unwrap_or(&output);
        let Some(id) = receipt_id(line, status, &head) else {
            eprintln!("BLOCKED missing or inconsistent bakery receipt (exit {status})");
            break;
        };
        let checked = if status == 0 {
            progress(&format!("{phase} | checking required steps"));
            inspect(workflow, id)
                .map(|view| step_status(workflow, id, &head, &view))
                .unwrap_or(BLOCKED)
        } else {
            status as u8
        };
        if snapshot().as_deref() != Some(&head) {
            eprintln!("BLOCKED cannot confirm the same clean checkout after waiting");
            break;
        }
        if matches!(checked, 0 | FAIL) {
            completed += 1;
        }
        if checked != status as u8 {
            code = checked;
            let label = LABELS[code as usize];
            emit(&format!("steps: {label} {code} run={RUNS}{id} sha={head}"));
            break;
        }
        emit(line);
        if status != 0 || target == "test" || workflow == "Native references" {
            code = status as u8;
            break;
        }
    }
    progress(&format!("{completed}/{total} workflows completed"));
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
            report(
                target,
                clean_head,
                wait,
                details,
                |line| println!("{line}"),
                |line| {
                    let _ = writeln!(std::io::stderr(), "{line}");
                },
            )
            .into()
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

    fn finished(workflow: &str, id: &str) -> Option<String> {
        let mut view = format!(
            "{id}\t{HEAD}\tpush\tmain\t{workflow}\t{RUNS}{id}\t1\tcompleted\tsuccess\njob\tcompleted\tsuccess\n"
        );
        for step in required(workflow).1 {
            view.push_str(&format!("step\t{step}\tcompleted\tsuccess\n"));
        }
        Some(view)
    }

    #[test]
    fn heartbeat_repeats_during_one_wait() {
        let (send, receive) = mpsc::channel();
        let mut ticks = 0;
        let elapsed = with_heartbeat(
            Duration::from_millis(1),
            || receive.recv_timeout(Duration::from_secs(2)).unwrap(),
            |elapsed| {
                ticks += 1;
                if ticks == 3 {
                    send.send(elapsed).unwrap();
                }
            },
        );
        assert!(!elapsed.is_zero());
    }

    #[test]
    fn scope_and_result() {
        for (target, status, run, count) in [
            ("test", 0, "49481529276", "1/1"),
            ("verify", 0, "49481529357", "2/2"),
            ("verify", 1, "49481529276", "1/2"),
            ("verify", 2, "none", "1/2"),
            ("verify", 3, "49481529357", "1/2"),
        ] {
            let label = LABELS[status as usize];
            let mut calls = vec![];
            let mut lines = vec![];
            let mut progress = vec![];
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
                finished,
                |line| lines.push(line.to_owned()),
                |line| progress.push(line.to_owned()),
            );
            assert_eq!(i32::from(code), status);
            let total = if target == "test" { 1 } else { 2 };
            let start = format!("0/{total} workflows completed | ci | waiting");
            assert!(progress[0].starts_with(&start));
            assert!(progress[0].contains("elapsed "));
            assert!(progress[0].ends_with("s | ETA unavailable"));
            assert_eq!(progress.last().unwrap(), &format!("{count} workflows completed"));
            assert!(lines.iter().all(|line| !line.contains("workflows completed")));
            assert_eq!(
                progress.iter().any(|line| line.ends_with("checking required steps")),
                status != 1
            );
            if target == "test" || status == 1 {
                assert_eq!(calls, ["ci"]);
            } else {
                assert_eq!(calls, ["ci", "Native references"]);
                assert!(progress.iter().any(|line| {
                    line.starts_with("1/2 workflows completed | Native references | waiting")
                }));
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
                |_, _| panic!("invalid receipt reached the hosted lookup"),
                |s| lines.push(s.to_owned()),
                |_| {},
            );
            assert_eq!(code, BLOCKED);
            assert!(lines.iter().all(|s| !s.contains("PASS")));
            assert!(lines.last().unwrap().starts_with("suite: BLOCKED 2"));
        }
    }

    #[test]
    fn require_the_citation_step_on_the_same_run_before_emitting_pass() {
        let native = "Native references";
        let view = finished(native, "12").unwrap();
        let citation = "step\tCheck the software citation and update policy\tcompleted\tsuccess\n";
        for (evidence, expected) in [
            (None, BLOCKED),
            (Some(view.replace(HEAD, OTHER)), BLOCKED),
            (Some(view.replace("push\tmain", "push\tother")), BLOCKED),
            (Some(view.replace("push", "workflow_dispatch")), BLOCKED),
            (Some(view.replace(native, "ci")), BLOCKED),
            (Some(view.replace("runs/12", "runs/11")), BLOCKED),
            (Some(view.replace(citation, "")), BLOCKED),
            (Some(format!("{view}{citation}")), BLOCKED),
            (Some(view.replace(citation, &citation.replace("success", "skipped"))), BLOCKED),
            (Some(view.replace(citation, &citation.replace("success", "failure"))), FAIL),
            (Some(view.replace("job\tcompleted\tsuccess", "job\tcompleted\tcancelled")), BLOCKED),
            (Some(view.replace("job\tcompleted\tsuccess", "job\tcompleted\ttimed_out")), FAIL),
            (Some(view.replace("1\tcompleted", "1\tin_progress")), PENDING),
            (Some(view.replace("push\tmain", "pull_request\tfeature")), 0),
            (Some(view.clone()), 0),
        ] {
            let mut lines = vec![];
            let code = report(
                "verify",
                clean,
                |name| Some((0, receipt(if name == "ci" { "11" } else { "12" }))),
                |name, id| {
                    if name == "ci" {
                        finished(name, id)
                    } else {
                        assert_eq!(id, "12");
                        evidence.clone()
                    }
                },
                |line| lines.push(line.to_owned()),
                |_| {},
            );
            assert_eq!(code, expected);
            let label = LABELS[code as usize];
            assert_eq!(lines.last().unwrap(), &format!("suite: {label} {code} target=verify sha={HEAD}"));
            let source = if code == 0 { "test-full" } else { "steps" };
            assert_eq!(lines[lines.len() - 2], format!("{source}: {label} {code} run={RUNS}12 sha={HEAD}"));
            assert_eq!(lines.contains(&receipt("12").trim_end().to_owned()), code == 0);
        }
    }

    #[test]
    fn reject_dirty_or_moved_head_and_missing_second_run() {
        assert_eq!(
            report("verify", || None, |_| panic!("dirty checkout"), finished, |_| {}, |_| {}),
            BLOCKED
        );
        let mut heads = [clean(), Some(OTHER.into())].into_iter();
        assert_eq!(
            report(
                "verify",
                || heads.next().unwrap(),
                |_| Some((0, receipt("1"))),
                finished,
                |s| assert!(!s.contains("PASS")),
                |_| {},
            ),
            BLOCKED
        );
        assert_eq!(
            report(
                "verify",
                clean,
                |name| (name == "ci").then(|| (0, receipt("1"))),
                finished,
                |s| assert!(!s.starts_with("suite: PASS")),
                |_| {},
            ),
            BLOCKED
        );
    }
}
