//! Report hosted checks for this checkout. Keep this file buildable with rustc alone.
#[path = "../../scripts/ci_jobs.rs"]
mod ci_jobs;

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

fn required(workflow: &str) -> ci_jobs::Jobs {
    match workflow {
        "ci" => ci_jobs::CI,
        "Native references" => ci_jobs::NATIVE,
        _ => unreachable!("only the two suite workflows are requested"),
    }
}

// Match the release reader's newest main push, including its attempt.
fn main_push(workflow: &str, head: &str) -> Option<(String, String)> {
    let file = match workflow {
        "ci" => "ci.yml",
        "Native references" => "reference.yml",
        _ => return None,
    };
    let output = Command::new("gh")
        .args(["run", "list", "-R", "turian/verifyzimtohrli", "--branch", "main",
               "--event", "push", "--commit", head, "--workflow", file, "--limit", "1",
               "--json", "databaseId,attempt", "--jq", ".[] | [.databaseId,.attempt] | @tsv"])
        .output()
        .ok()?;
    output.status.success().then_some(())?;
    let row = String::from_utf8(output.stdout).ok()?;
    let (id, attempt) = row.trim_end().split_once('\t')?;
    let positive = |s: &str| s.parse::<u64>().ok().filter(|&n| n > 0).map(|n| n.to_string());
    Some((positive(id)?, positive(attempt)?))
}

fn details(workflow: &str, id: &str) -> Option<String> {
    let names: Vec<_> = required(workflow)
        .iter()
        .map(|(job, _)| format!(".name == {job:?}"))
        .collect();
    let jobs = names.join(" or ");
    let query = format!(
        r#"([.databaseId,.headSha,.event,.headBranch,.workflowName,.url,.attempt,.status,.conclusion] | @tsv),
           (.jobs[] | select({jobs}) | . as $job | (["job",.name,.status,.conclusion] | @tsv),
           (.steps[] | ["step",$job.name,.name,.status,.conclusion] | @tsv))"#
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

// Exactly one row with this prefix, and GitHub recorded it as skipped.
fn skipped(view: &str, prefix: &str) -> bool {
    view.lines()
        .filter_map(|line| line.strip_prefix(prefix))
        .eq(["completed\tskipped"])
}

// The replay jobs whose step a pull request run skipped.
fn skipped_replays(view: &str) -> Vec<&'static str> {
    ci_jobs::CI
        .iter()
        .filter(|(job, _)| skipped(view, &format!("step\t{job}\t{}\t", ci_jobs::REPLAY)))
        .map(|&(job, _)| job)
        .collect()
}

fn step_status(workflow: &str, id: &str, head: &str, view: &str, push_attempt: Option<&str>) -> u8 {
    let mut lines = view.lines();
    let fields: Vec<_> = lines.next().unwrap_or_default().split('\t').collect();
    let [run, sha, event, branch, name, url, attempt, status, conclusion] = fields.as_slice() else {
        return BLOCKED;
    };
    if *run != id || *sha != head || *name != workflow || *url != format!("{RUNS}{id}")
        || !matches!((*event, *branch), ("push", "main") | ("pull_request", _))
        || push_attempt.is_some_and(|expected| *event != "push" || *attempt != expected)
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
    let pull_request = *event == "pull_request";
    // Preserve duplicates. One successful row cannot mask another occurrence.
    let exactly_one = |prefix: &str| {
        let mut states = lines.clone().filter_map(|line| line.strip_prefix(prefix));
        match (states.next(), states.next()) {
            (Some("completed\tsuccess"), None) => 0,
            (Some("completed\tfailure" | "completed\ttimed_out"), None) => FAIL,
            _ => BLOCKED,
        }
    };
    for (job, _) in required(workflow) {
        let result = exactly_one(&format!("job\t{job}\t"));
        if result != 0 {
            return result;
        }
    }
    if *conclusion != "success" {
        return BLOCKED;
    }
    for (job, steps) in required(workflow) {
        for step in *steps {
            let prefix = format!("step\t{job}\t{step}\t");
            let result = exactly_one(&prefix);
            let unaffected = pull_request && *step == ci_jobs::REPLAY && skipped(view, &prefix);
            if result != 0 && !unaffected {
                return result;
            }
        }
    }
    0
}

fn report(
    target: &str,
    mut snapshot: impl FnMut() -> Option<String>,
    mut run: impl FnMut(&str) -> Option<(i32, String)>,
    mut inspect: impl FnMut(&str, &str) -> Option<String>,
    mut push: impl FnMut(&str, &str) -> Option<(String, String)>,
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
        let Some(id) = receipt_id(line, status, &head) else {
            eprintln!("BLOCKED missing or inconsistent bakery receipt (exit {status})");
            break;
        };
        // Bakery waits by workflow name. A newer manual study can hide the push.
        let mut view = (id != "none").then(|| inspect(workflow, id)).flatten();
        let dispatch = format!("{id}\t{head}\tworkflow_dispatch\tmain\t{workflow}\t{RUNS}{id}\t");
        let mut evidence = id.to_owned();
        let attempt = if view.as_ref().is_some_and(|v| v.starts_with(&dispatch)) {
            let Some((run, attempt)) = push(workflow, &head) else {
                eprintln!("BLOCKED cannot identify the main push for {workflow} at {head}");
                break;
            };
            evidence = run;
            view = inspect(workflow, &evidence);
            Some(attempt)
        } else {
            None
        };
        let checked = if status == 0 || attempt.is_some() {
            view.as_deref()
                .map(|v| step_status(workflow, &evidence, &head, v, attempt.as_deref()))
                .unwrap_or(BLOCKED)
        } else {
            status as u8
        };
        if snapshot().as_deref() != Some(&head) {
            eprintln!("BLOCKED cannot confirm the same clean checkout after waiting");
            break;
        }
        if checked == 0 && workflow == "ci" {
            for job in view.as_deref().map(skipped_replays).unwrap_or_default() {
                emit(&format!("replay: SKIPPED in {job}, no input changed, run={RUNS}{evidence} sha={head}"));
            }
        }
        if attempt.is_some() || checked != status as u8 {
            let label = LABELS[checked as usize];
            emit(&format!("steps: {label} {checked} run={RUNS}{evidence} sha={head}"));
        } else {
            emit(line);
        }
        if checked != 0 || target == "test" || workflow == "Native references" {
            code = checked;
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
            let total = if target == "test" { 1 } else { 2 };
            let follow = |workflow: &str| {
                let done = if workflow == "ci" { 0 } else { 1 };
                with_heartbeat(Duration::from_secs(30), || wait(workflow), |elapsed| {
                    let _ = writeln!(std::io::stderr(),
                        "{done}/{total} workflows complete | waiting for {} | elapsed {}s | ETA unavailable",
                        workflow, elapsed.as_secs());
                })
            };
            report(target, clean_head, follow, details, main_push, |line| println!("{line}")).into()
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

    fn unexpected_push(_: &str, _: &str) -> Option<(String, String)> {
        panic!("only a main dispatch should trigger a push lookup")
    }

    fn receipt(id: &str) -> String {
        format!("test-full: PASS 0 run={RUNS}{id} sha={HEAD}\n")
    }

    fn finished(workflow: &str, id: &str) -> Option<String> {
        let mut view = format!(
            "{id}\t{HEAD}\tpush\tmain\t{workflow}\t{RUNS}{id}\t1\tcompleted\tsuccess\n"
        );
        for (job, steps) in required(workflow) {
            view.push_str(&format!("job\t{job}\tcompleted\tsuccess\n"));
            for step in *steps {
                view.push_str(&format!("step\t{job}\t{step}\tcompleted\tsuccess\n"));
            }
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
    fn a_skipped_replay_is_reported_and_only_a_pull_request_may_skip() {
        let row = |job: &str| format!("step\t{job}\t{}\tcompleted\tsuccess\n", ci_jobs::REPLAY);
        let shard = "Lean replay (restore)";
        let skip = |view: &str| view.replace(&row(shard), &row(shard).replace("success", "skipped"));
        let push = finished("ci", "11").unwrap();
        let pull = push.replace("push\tmain", "pull_request\tfeature");
        let lake = "Check Lake package metadata and independent consumer import\tcompleted\tsuccess";
        for (view, expected, reported) in [
            (skip(&pull), 0, true),
            (pull.clone(), 0, false),
            (skip(&push), BLOCKED, false),
            (pull.replace(lake, &lake.replace("success", "skipped")), BLOCKED, false),
            (format!("{}{}", skip(&pull), row(shard)), BLOCKED, false),
        ] {
            let mut lines = vec![];
            let code = report(
                "test",
                clean,
                |_| Some((0, receipt("11"))),
                |_, _| Some(view.clone()),
                unexpected_push,
                |line| lines.push(line.to_owned()),
            );
            assert_eq!(code, expected, "{view}");
            let note = format!("replay: SKIPPED in {shard}, no input changed, run={RUNS}11 sha={HEAD}");
            assert_eq!(lines.contains(&note), reported);
        }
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
                finished,
                unexpected_push,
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
                |_, _| panic!("invalid receipt reached the hosted lookup"),
                unexpected_push,
                |s| lines.push(s.to_owned()),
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
        let citation = "step\tNative reference smoke\tCheck the software citation and update policy\tcompleted\tsuccess\n";
        for (evidence, expected) in [
            (None, BLOCKED),
            (Some(view.replace(HEAD, OTHER)), BLOCKED),
            (Some(view.replace("push\tmain", "push\tother")), BLOCKED),
            (Some(view.replace("push\tmain", "workflow_dispatch\tfeature")), BLOCKED),
            (Some(view.replace(native, "ci")), BLOCKED),
            (Some(view.replace("runs/12", "runs/11")), BLOCKED),
            (Some(view.replace(citation, "")), BLOCKED),
            (Some(format!("{view}{citation}")), BLOCKED),
            (Some(view.replace(citation, &citation.replace("success", "skipped"))), BLOCKED),
            (Some(view.replace(citation, &citation.replace("success", "failure"))), FAIL),
            (Some(view.replace("smoke\tcompleted\tsuccess", "smoke\tcompleted\tcancelled")), BLOCKED),
            (Some(view.replace("smoke\tcompleted\tsuccess", "smoke\tcompleted\ttimed_out")), FAIL),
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
                unexpected_push,
                |line| lines.push(line.to_owned()),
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
    fn require_the_lake_check_step_on_the_same_run_before_emitting_pass() {
        let view = finished("ci", "11").unwrap();
        let lake = "step\tRust tests and Lean build\tCheck Lake package metadata and independent consumer import\tcompleted\tsuccess\n";
        for (evidence, expected) in [
            (None, BLOCKED),
            (Some(view.replace(HEAD, OTHER)), BLOCKED),
            (Some(view.replace(lake, "")), BLOCKED),
            (Some(format!("{view}{lake}")), BLOCKED),
            (Some(view.replace(lake, &lake.replace("success", "skipped"))), BLOCKED),
            (Some(view.replace(lake, &lake.replace("success", "cancelled"))), BLOCKED),
            (Some(view.replace(lake, &lake.replace("success", "failure"))), FAIL),
            (Some(view.replace(lake, &lake.replace("success", "timed_out"))), FAIL),
            (Some(view.replace("1\tcompleted", "1\tin_progress")), PENDING),
            (Some(view.replace("push\tmain", "pull_request\tfeature")), 0),
            (Some(view.clone()), 0),
        ] {
            let mut calls = vec![];
            let mut lines = vec![];
            let code = report(
                "verify",
                clean,
                |name| {
                    calls.push(name.to_owned());
                    Some((0, receipt(if name == "ci" { "11" } else { "12" })))
                },
                |name, id| {
                    if name == "ci" {
                        assert_eq!(id, "11");
                        evidence.clone()
                    } else {
                        finished(name, id)
                    }
                },
                unexpected_push,
                |line| lines.push(line.to_owned()),
            );
            assert_eq!(code, expected);
            if code == 0 {
                assert_eq!(calls, ["ci", "Native references"]);
                assert!(lines.contains(&receipt("11").trim_end().to_owned()));
                assert!(lines.contains(&receipt("12").trim_end().to_owned()));
            } else {
                assert_eq!(calls, ["ci"]);
                let label = LABELS[code as usize];
                assert_eq!(
                    lines[lines.len() - 2],
                    format!("steps: {label} {code} run={RUNS}11 sha={HEAD}")
                );
                assert!(!lines.contains(&receipt("11").trim_end().to_owned()));
            }
            let label = LABELS[code as usize];
            assert_eq!(
                lines.last().unwrap(),
                &format!("suite: {label} {code} target=verify sha={HEAD}")
            );
        }
    }

    #[test]
    fn later_manual_success_cannot_replace_the_main_push() {
        let native = "Native references";
        let push = finished(native, "12").unwrap();
        for (evidence, expected) in [
            (None, BLOCKED),
            (Some(push.replace("success", "failure")), FAIL),
            (Some(push.replace("1\tcompleted", "1\tin_progress")), PENDING),
            (Some(push.replace("1\tcompleted", "2\tcompleted")), BLOCKED),
            (Some(push.replace("push", "pull_request")), BLOCKED),
            (Some(push.replace("push", "workflow_dispatch")), BLOCKED),
            (Some(push.replace(HEAD, OTHER)), BLOCKED),
            (Some(push.replace("Check the software citation", "Other")), BLOCKED),
            (Some(push.clone()), 0),
        ] {
            let mut lines = Vec::new();
            let code = report(
                "verify",
                clean,
                |name| Some((0, receipt(if name == "ci" { "11" } else { "13" }))),
                |name, id| match id {
                    "11" => finished(name, id),
                    "13" => Some(finished(name, id)?.replace("push", "workflow_dispatch")),
                    "12" => evidence.clone(),
                    _ => panic!("unexpected run"),
                },
                |name, sha| {
                    assert_eq!((name, sha), (native, HEAD));
                    evidence.as_ref().map(|_| ("12".into(), "1".into()))
                },
                |line| lines.push(line.to_owned()),
            );
            assert_eq!(code, expected);
            assert!(!lines.iter().any(|s| s.contains("runs/13")));
            if evidence.is_some() {
                let label = LABELS[code as usize];
                assert!(lines.contains(&format!("steps: {label} {code} run={RUNS}12 sha={HEAD}")));
            }
        }
    }

    #[test]
    fn reject_dirty_or_moved_head_and_missing_second_run() {
        assert_eq!(
            report("verify", || None, |_| panic!("dirty checkout"), finished, unexpected_push, |_| {}),
            BLOCKED
        );
        let mut heads = [clean(), Some(OTHER.into())].into_iter();
        assert_eq!(
            report(
                "verify",
                || heads.next().unwrap(),
                |_| Some((0, receipt("1"))),
                finished,
                unexpected_push,
                |s| assert!(!s.contains("PASS"))
            ),
            BLOCKED
        );
        assert_eq!(
            report(
                "verify",
                clean,
                |name| (name == "ci").then(|| (0, receipt("1"))),
                finished,
                unexpected_push,
                |s| assert!(!s.starts_with("suite: PASS"))
            ),
            BLOCKED
        );
    }
}
