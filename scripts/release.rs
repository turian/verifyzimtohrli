//! Read exact-main CI receipts or a hash-pinned devbox receipt from the repository root. This never publishes.
mod archive_requirements;
mod ci_jobs;
#[cfg(test)]
#[path = "../tests/support/candidate_archives.rs"]
mod candidate_archives;
#[allow(dead_code)]
mod devbox_receipt;
mod devbox_run;
mod gpu_loader;
mod reviewed;
use serde_json::Value;
use std::path::Path;
use std::process::{Command, ExitCode, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};
use verifyzimtohrli::json::parse_unique_str;

const REPO: &str = "turian/verifyzimtohrli";
const QUALIFICATION_ISSUE: &str = "https://github.com/turian/verifyzimtohrli/issues/9";
const CONTROLS: &str = "target/debug/controls";

struct Gate {
    workflow: &'static str,
    name: &'static str,
    jobs: ci_jobs::Jobs,
}

const CORE: Gate = Gate {
    workflow: "ci.yml",
    name: "ci",
    jobs: ci_jobs::CI,
};
const NATIVE: Gate = Gate {
    workflow: "reference.yml",
    name: "Native references",
    jobs: ci_jobs::NATIVE,
};
const EXTRACTION: Gate = Gate {
    workflow: "extraction.yml",
    name: "Rust alignment step extraction",
    jobs: &[(
        "Check the extracted Rust walk and its mutations in Lean",
        &["Regenerate the step and check the refinement and controls"],
    )],
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Status {
    Pass = 0,
    Fail = 1,
    Blocked = 2,
    Pending = 3,
}

use Status::*;

// Structure-only inspection that found no defect. Not 0, so a caller reading
// only the exit status cannot take it for PASS, nor 3, which is PENDING.
const STRUCTURE_ONLY_EXIT: u8 = 4;

impl Status {
    fn label(self) -> &'static str {
        ["PASS", "FAIL", "BLOCKED", "PENDING"][self as usize]
    }
}

#[derive(Debug)]
enum Error {
    Tag(&'static str),
    Read(&'static str),
}
use Error::{Read, Tag};

type Result<T> = std::result::Result<T, Error>;
type Runner<'a> = dyn FnMut(&str, &[&str]) -> Result<(i32, String)> + 'a;

// Drain stdout while the child runs. Never forward private arguments or stderr.
fn command(program: &str, args: &[&str]) -> Result<(i32, String)> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => Read("FileNotFoundError"),
            std::io::ErrorKind::PermissionDenied => Read("PermissionError"),
            _ => Read("OSError"),
        })?;
    let stdout = child.stdout.take().unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    let (send, recv) = mpsc::channel();
    thread::spawn(move || {
        let _ = send.send(std::io::read_to_string(stdout));
    });
    loop {
        if let Some(status) = child.try_wait().map_err(|_| Read("OSError"))? {
            let text = recv
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .map_err(|_| Read("TimeoutExpired"))?
                .map_err(|_| Read("UnicodeDecodeError"))?;
            return Ok((status.code().unwrap_or(-1), text));
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err(Read("TimeoutExpired"));
        }
        thread::sleep(Duration::from_millis(10));
    }
}

fn checked(run: &mut Runner, program: &str, args: &[&str]) -> Result<String> {
    match run(program, args)? {
        (0, text) => Ok(text),
        _ => Err(Read("CalledProcessError")),
    }
}

fn gh(run: &mut Runner, args: &[&str]) -> Result<Value> {
    let mut args = args.to_vec();
    if args[0] != "api" {
        args.extend(["-R", REPO]);
    }
    json(&checked(run, "gh", &args)?)
}

fn json(text: &str) -> Result<Value> {
    parse_unique_str(text).map_err(|_| Read("JSONDecodeError"))
}

fn git(run: &mut Runner, args: &[&str]) -> Result<String> {
    Ok(checked(run, "git", args)?.trim().to_owned())
}

fn sha(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

fn unquote(s: &str) -> Option<&str> {
    match s.chars().next()? {
        q @ ('\'' | '"') => s[1..].strip_suffix(q),
        _ => Some(s),
    }
}

// Read the literal name/version fields in our [package] and Cargo-generated
// [[package]] tables. Refuse ambiguous entries and multiline string contents.
fn packages<'a>(text: &'a str, header: &str) -> Option<Vec<(&'a str, &'a str)>> {
    let mut result = Vec::new();
    let mut in_package = false;
    let (mut name, mut version) = (None, None);
    for line in text.lines() {
        let line = line.split('#').next()?.trim();
        if line.is_empty() {
            continue;
        }
        if line.contains("\"\"\"") || line.contains("'''") {
            return None;
        }
        if line.starts_with('[') {
            if in_package {
                result.push((name.take()?, version.take()?));
            }
            in_package = line == header;
            if !line.ends_with(']')
                || (!in_package
                    && (header == "[[package]]"
                        || line.trim_matches(['[', ']', ' ', '\t', '"', '\'']) == "package"))
            {
                return None;
            }
        } else if in_package {
            // Lockfile dependency arrays have one quoted item per line.
            if line == "]" || (line.starts_with('"') && line.ends_with("\",")) {
                continue;
            }
            let (key, value) = line.split_once('=')?;
            let field = match unquote(key.trim())? {
                "name" => &mut name,
                "version" => &mut version,
                _ => continue,
            };
            let literal = unquote(value.trim())?;
            if literal == value.trim()
                || literal.contains(['\\', '"', '\''])
                || field.replace(literal).is_some()
            {
                return None;
            }
        }
    }
    if in_package {
        result.push((name?, version?));
    }
    Some(result)
}

#[derive(serde::Deserialize)]
struct LakeHeader {
    name: String,
    version: String,
}

fn check_versions(manifest: &str, lock: &str, lake: &str, version: &str) -> Result<()> {
    const MISMATCH: Error = Tag("suite, lockfile and lakefile must match the tag");
    let suite = "verifyzimtohrli";
    let project = packages(manifest, "[package]");
    let locked = packages(lock, "[[package]]").ok_or(MISMATCH)?;
    let lake: LakeHeader = toml::from_str(lake).map_err(|_| MISMATCH)?;
    if project.as_deref() != Some(&[(suite, version)][..])
        || !locked
            .iter()
            .filter(|p| p.0 == suite)
            .map(|p| p.1)
            .eq([version])
        || lake.name != suite
        || lake.version != version
    {
        return Err(MISMATCH);
    }
    Ok(())
}

fn check_date(cff: &str) -> Result<()> {
    let mut dates = cff.lines().filter_map(|line| {
        let day = unquote(line.strip_prefix("date-released: ")?)?;
        let mut parts = day.split('-');
        let (y, m, d) = (parts.next()?, parts.next()?, parts.next()?);
        (parts.next().is_none()
            && (y.len(), m.len(), d.len()) == (4, 2, 2)
            && [y, m, d].into_iter().all(digits))
        .then_some((y, m, d))
    });
    let (Some((y, m, d)), None) = (dates.next(), dates.next()) else {
        return Err(Tag("expected a release date in CITATION.cff"));
    };
    let year = y.parse::<u32>().unwrap();
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let last = match m {
        "02" if leap => 29,
        "02" => 28,
        "04" | "06" | "09" | "11" => 30,
        "01" | "03" | "05" | "07" | "08" | "10" | "12" => 31,
        _ => 0,
    };
    if year == 0 || !(1..=last).contains(&d.parse::<u32>().unwrap()) {
        return Err(Tag("invalid release date in CITATION.cff"));
    }
    Ok(())
}

// Only this workflow's shared list of literal files and directory subtrees.
fn extraction_inputs(workflow: &str) -> Result<Vec<&str>> {
    let mut lines = workflow.lines().skip_while(|s| *s != "    paths: &inputs");
    lines.next();
    let mut paths = Vec::new();
    while let Some(line) = lines.next() {
        if line == "  push:"
            && !paths.is_empty()
            && lines.next() == Some("    branches: [main]")
            && lines.next() == Some("    paths: *inputs")
        {
            return Ok(paths);
        }
        let path = line
            .strip_prefix("      - ")
            .ok_or(Tag("unrecognized extraction filter"))?;
        let path = path.strip_suffix("/**").unwrap_or(path);
        if path.is_empty()
            || !path
                .chars()
                .all(|c| c.is_alphanumeric() || "_./-".contains(c))
        {
            return Err(Tag("unrecognized extraction path"));
        }
        paths.push(path);
    }
    Err(Tag("unrecognized extraction filter"))
}

fn tag_source(run: &mut Runner, revision: &str, tag: &str) -> Result<String> {
    let version = tag.strip_prefix('v').unwrap_or(tag);
    if version.split('.').count() != 3 || !version.split('.').all(digits) {
        return Err(Tag("expected a stable version tag"));
    }
    if git(
        run,
        &[
            "rev-parse",
            "--verify",
            &format!("refs/tags/{tag}^{{commit}}"),
        ],
    )? != revision
        || git(run, &["rev-parse", "HEAD"])? != revision
        || !git(run, &["status", "--porcelain", "--untracked-files=normal"])?.is_empty()
    {
        return Err(Tag("expected a clean checkout of the named tag"));
    }
    let mut show = |file: &str| git(run, &["show", &format!("{revision}:{file}")]);
    check_versions(
        &show("Cargo.toml")?,
        &show("Cargo.lock")?,
        &show("lakefile.toml")?,
        version,
    )?;
    check_date(&show("CITATION.cff")?)?;
    let workflow = show(".github/workflows/extraction.yml")?;
    let paths = extraction_inputs(&workflow)?;
    let mut log = vec!["log", "--first-parent", "-1", "--format=%H", revision, "--"];
    log.extend_from_slice(&paths);
    let source = git(run, &log)?;
    let mut diff = vec!["diff", "--name-only", source.as_str(), revision, "--"];
    diff.extend_from_slice(&paths);
    if !sha(&source) || !git(run, &diff)?.is_empty() {
        return Err(Tag("cannot establish matching extraction inputs"));
    }
    Ok(source)
}

fn unique_named<'a>(items: &'a Value, name: &str) -> Result<Option<&'a Value>> {
    let mut found = None;
    for item in items.as_array().ok_or(Read("TypeError"))? {
        if item.get("name").ok_or(Read("KeyError"))? == name && found.replace(item).is_some() {
            return Ok(None);
        }
    }
    Ok(found)
}

fn hosted_gate(
    run: &mut Runner,
    revision: &str,
    gate: &Gate,
    pin: Option<i128>,
) -> Result<(Status, String)> {
    let Gate {
        workflow,
        name,
        jobs,
    } = *gate;
    let rows = gh(
        run,
        &[
            "run",
            "list",
            "--branch",
            "main",
            "--event",
            "push",
            "--commit",
            revision,
            "--workflow",
            workflow,
            "--limit",
            "1",
            "--json",
            "databaseId,attempt",
        ],
    )?;
    let Some(row) = rows.as_array().ok_or(Read("TypeError"))?.first() else {
        if pin.is_none()
            && gh(run, &["api", &format!("repos/{REPO}/git/ref/heads/main")])?["object"]["sha"]
                == revision
        {
            return Ok((
                Pending,
                format!("waiting for GitHub to create the main push run for {workflow}"),
            ));
        }
        return Ok((Blocked, format!("missing main push run for {workflow}")));
    };
    let Some(id) = row["databaseId"].as_u64().filter(|&n| n > 0) else {
        return Ok((Blocked, format!("invalid run ID for {workflow}")));
    };
    if pin.is_some_and(|pin| pin != i128::from(id)) {
        return Ok((Blocked, format!("expected --run {id} for {workflow}")));
    }
    let Some(attempt) = row["attempt"].as_u64().filter(|&n| n > 0) else {
        return Ok((Blocked, format!("invalid attempt for {workflow}")));
    };
    let view = gh(
        run,
        &[
            "run",
            "view",
            &id.to_string(),
            "--attempt",
            &attempt.to_string(),
            "--json",
            "databaseId,headSha,event,headBranch,workflowName,status,conclusion,jobs,url,attempt",
        ],
    )?;
    let url = format!("https://github.com/{REPO}/actions/runs/{id}");
    let link = format!("{url}/attempts/{attempt}");
    if view["databaseId"].as_u64() != Some(id)
        || view["attempt"].as_u64() != Some(attempt)
        || (view["url"] != url && view["url"] != link)
    {
        return Ok((Blocked, format!("inconsistent run identity for {workflow}")));
    }
    if view["headSha"] != revision
        || view["event"] != "push"
        || view["headBranch"] != "main"
        || view["workflowName"] != name
    {
        return Ok((
            Blocked,
            format!("wrong revision, event, branch or workflow at {link}"),
        ));
    }
    match view["status"].as_str() {
        Some("queued" | "in_progress" | "requested" | "waiting" | "pending") => {
            return Ok((Pending, link));
        }
        Some("completed") => (),
        _ => return Ok((Blocked, format!("unknown run status at {link}"))),
    }
    let conclusion = view["conclusion"].as_str().ok_or(Read("TypeError"))?;
    if conclusion != "success" {
        let status = if matches!(conclusion, "failure" | "timed_out") {
            Fail
        } else {
            Blocked
        };
        return Ok((status, format!("run concluded {conclusion} at {link}")));
    }
    for &(job, steps) in jobs {
        let required = unique_named(&view["jobs"], job)?.filter(|j| j["status"] == "completed");
        let required = match required.map(|j| (j, j["conclusion"].as_str())) {
            Some((_, Some(reason @ ("failure" | "timed_out")))) => {
                return Ok((Fail, format!("{job} concluded {reason} at {link}")));
            }
            Some((j, Some("success"))) => j,
            _ => return Ok((Blocked, format!("incomplete {job} at {link}"))),
        };
        for step in steps {
            let matched =
                unique_named(&required["steps"], step)?.filter(|s| s["status"] == "completed");
            match matched.and_then(|s| s["conclusion"].as_str()) {
                Some("failure" | "timed_out") => {
                    return Ok((Fail, format!("failed step '{step}' at {link}")));
                }
                Some("success") => (),
                _ => {
                    return Ok((
                        Blocked,
                        format!("expected one successful step '{step}' at {link}"),
                    ));
                }
            }
        }
    }
    Ok((Pass, link))
}

fn cpu_controls(
    run: &mut Runner,
    revision: &str,
    [dir, wheel, digest]: [&str; 3],
) -> Result<Status> {
    if git(run, &["rev-parse", "HEAD"])? != revision {
        return Ok(Blocked);
    }
    let (code, text) = run(CONTROLS, &["check-replay", dir, revision, wheel, digest])?;
    let (status, expected) = match code {
        0 => (Pass, "MATCH"),
        1 => (Fail, "FAIL"),
        _ => return Ok(Blocked),
    };
    let evidence = json(&text)?;
    if evidence["verifier"] != revision
        || evidence["wheel_sha256"] != wheel
        || evidence["receipt_sha256"] != digest
        || evidence["cpu_controls"] != expected
        || evidence["qualification"] != "UNMEASURED"
        || evidence["benchmark_pairs"] != 0
    {
        return Ok(Blocked);
    }
    Ok(status)
}

#[derive(Default)]
struct Args<'a> {
    revision: &'a str,
    run: Option<i128>,
    devbox_receipt: Option<&'a str>,
    devbox_receipt_sha256: Option<&'a str>,
    devbox_run_id: Option<&'a str>,
    devbox_run_receipt: Option<&'a str>,
    check_receipt_structure: bool,
    tag: Option<&'a str>,
    suite_only: bool,
    reviewed: Option<[&'a str; 3]>,
    cpu: Option<[&'a str; 3]>,
}

enum OwnedSuiteEvidence {
    Hosted(Vec<String>),
    Devbox(String),
}

fn check_main_membership(run: &mut Runner, revision: &str) -> Result<bool> {
    // A local main branch can hold unmerged commits, so it never stands in for origin/main.
    let target = "refs/remotes/origin/main";
    let spec = format!("{target}^{{commit}}");
    let (code, tip) = run("git", &["rev-parse", "--verify", &spec])?;
    if code != 0 {
        return Err(Read("MissingMainRef"));
    }
    if !sha(tip.trim()) {
        return Err(Read("ValueError"));
    }
    let (code, _) = run("git", &["merge-base", "--is-ancestor", revision, target])?;
    Ok(code == 0)
}

fn load_revision_pins(run: &mut Runner, revision: &str) -> Result<devbox_receipt::RepoPins> {
    let mut show = |file: &str| checked(run, "git", &["show", &format!("{revision}:{file}")]);
    devbox_receipt::RepoPins::parse(
        &show("rust-toolchain.toml")?,
        &show("lean-toolchain")?,
        &show("extraction.toml")?,
        &show("adapters/reference/pins.json")?,
        &show(".devbox/pinned-archives.json")?,
    )
    .map_err(|_| Read("PinsError"))
}

fn match_run_record(
    path: &Path,
    revision: &str,
    digest: &str,
    identity: &devbox_receipt::RunIdentity,
) -> std::result::Result<devbox_run::Matched, String> {
    // scripts/release_verify.rs prints this line after it writes the receipt.
    let result_line = format!(
        "release-verify: PASS 0 ref={revision} run_id={} sha256={digest} ",
        identity.run_id
    );
    let expected = devbox_run::Expected {
        repository: REPO,
        commit: revision,
        target: "release-verify",
        result_line: &result_line,
        window: Some((&identity.started_utc, &identity.finished_utc)),
        server: identity.host(),
    };
    devbox_run::check(path, &expected, |raw| {
        verifyzimtohrli::json::parse_unique_value(raw).map_err(|e| e.to_string())
    })
}

fn check(args: &Args, run: &mut Runner, stage: &mut &'static str) -> Result<Status> {
    let revision = args.revision;
    let suite_evidence = if let Some(receipt_path) = args.devbox_receipt {
        if let Some(tag) = args.tag {
            *stage = "tag";
            let source = tag_source(run, revision, tag)?;
            println!("tag={tag} ref={revision} extraction={source}");
        }
        *stage = "devbox-receipt";
        if !check_main_membership(run, revision)? {
            println!("devbox-receipt BLOCKED commit {revision} is not on main ref={revision}");
            return Ok(Blocked);
        }
        let pins = load_revision_pins(run, revision)?;
        let Some(expected_sha256) = args.devbox_receipt_sha256 else {
            println!(
                "devbox-receipt BLOCKED missing external --devbox-receipt-sha256 ref={revision}"
            );
            return Ok(Blocked);
        };
        let verified = devbox_receipt::verify_receipt(
            Path::new(receipt_path),
            revision,
            &pins,
            expected_sha256,
            args.devbox_run_id,
        );
        let status = match verified.verdict {
            devbox_receipt::Verdict::Pass => Pass,
            devbox_receipt::Verdict::Fail => Fail,
            devbox_receipt::Verdict::Blocked => Blocked,
        };
        println!(
            "devbox-receipt {} {} ref={revision}",
            // The receipt alone never earns a PASS: its author can supply this digest.
            if status == Pass { "MATCHED_PINS" } else { status.label() },
            verified.detail
        );
        if status != Pass {
            return Ok(status);
        }
        let (Some(digest), Some(identity)) = (verified.sha256, verified.run) else {
            return Ok(Blocked);
        };
        *stage = "devbox-run-record";
        let matched = match args.devbox_run_receipt {
            None => Err("missing --devbox-run-receipt, so nothing ties the receipt to a run".into()),
            Some(path) => match_run_record(Path::new(path), revision, &digest, &identity),
        };
        match matched {
            Ok(files) => println!(
                "devbox-run-record MATCH authenticated=no record_sha256={} log_sha256={} ref={revision}",
                files.record_sha256, files.log_sha256
            ),
            Err(reason) => {
                println!("devbox-run-record BLOCKED {reason} ref={revision}");
                return Ok(Blocked);
            }
        }
        OwnedSuiteEvidence::Devbox(digest)
    } else {
        let mut gates = vec![(revision, &CORE, args.run), (revision, &NATIVE, None)];
        let source;
        if let Some(tag) = args.tag {
            source = tag_source(run, revision, tag)?;
            println!("tag={tag} ref={revision} extraction={source}");
            gates.push((&source, &EXTRACTION, None));
        }
        let mut pushes = Vec::new();
        for (commit, gate, pin) in gates {
            *stage = gate.workflow;
            let (status, evidence) = hosted_gate(run, commit, gate, pin)?;
            println!(
                "{} {} {evidence} ref={commit}",
                gate.workflow,
                status.label()
            );
            if status != Pass {
                return Ok(status);
            }
            pushes.push(evidence);
        }
        OwnedSuiteEvidence::Hosted(pushes)
    };
    if let Some(input) = args.reviewed {
        *stage = WHEEL_REVIEW_STAGE;
        if git(run, &["rev-parse", "HEAD"])? != revision {
            return Ok(Blocked);
        }
        let evidence = match &suite_evidence {
            OwnedSuiteEvidence::Hosted(pushes) => reviewed::SuiteEvidence::Hosted(pushes),
            OwnedSuiteEvidence::Devbox(digest) => reviewed::SuiteEvidence::Devbox(digest),
        };
        return reviewed::check(input, revision, evidence);
    }
    if let Some(cpu) = args.cpu {
        *stage = "exact-wheel-CPU-controls";
        let status = cpu_controls(run, revision, cpu)?;
        let label = if status == Pass {
            "MATCH"
        } else {
            status.label()
        };
        println!("Installed CPU controls {label} benchmark_pairs=0");
        if status != Pass {
            return Ok(status);
        }
        *stage = "exact-wheel-qualification";
        println!(
            "Both-device ODAQ, CUDA controls and other release evidence remain outstanding. {QUALIFICATION_ISSUE}"
        );
        return Ok(Blocked);
    }
    if args.suite_only {
        // devbox signs nothing, so this PASS never reads like the hosted one.
        *stage = match suite_evidence {
            OwnedSuiteEvidence::Hosted(_) => "complete",
            OwnedSuiteEvidence::Devbox(_) => "unsigned-devbox-record",
        };
        return Ok(Pass);
    }
    *stage = "exact-wheel";
    println!("Exact-wheel qualification BLOCKED. Missing installed-wheel evidence. Resume at {QUALIFICATION_ISSUE}");
    Ok(Blocked)
}

fn check_structure(
    args: &Args,
    run: &mut Runner,
    stage: &mut &'static str,
) -> Result<(u8, &'static str)> {
    let revision = args.revision;
    let receipt_path = args.devbox_receipt.expect("--devbox-receipt required");
    *stage = "devbox-receipt-structure";
    let pins = load_revision_pins(run, revision)?;
    let checked = devbox_receipt::check_receipt_structure(
        Path::new(receipt_path),
        revision,
        &pins,
        args.devbox_receipt_sha256,
        args.devbox_run_id,
    );
    let (code, label) = match checked.verdict {
        devbox_receipt::StructureVerdict::Valid => {
            *stage = "structure-only";
            (STRUCTURE_ONLY_EXIT, "STRUCTURE_ONLY")
        }
        devbox_receipt::StructureVerdict::Fail => (1, "FAIL"),
        devbox_receipt::StructureVerdict::Blocked => (2, "BLOCKED"),
    };
    println!(
        "devbox-receipt-structure {label} {} ref={revision}",
        checked.detail
    );
    Ok((code, label))
}

/// Only this stage may report the reviewed wheel's digest.
const WHEEL_REVIEW_STAGE: &str = "exact-wheel-review";
const USAGE: &str = "usage: release --ref REF [--run RUN | --devbox-receipt PATH --devbox-receipt-sha256 SHA256 --devbox-run-receipt PATH [--devbox-run-id RUN_ID] | --devbox-receipt PATH --check-receipt-structure [--devbox-receipt-sha256 SHA256] [--devbox-run-id RUN_ID]] [--tag TAG] [--cpu-replay DIR WHEEL_SHA256 REPLAY_SHA256 | --v20 DIR WHEEL_SHA256 REVIEW_SHA256 | --suite-only]";
const HELP: &str = "Read the suite's exact-main CI receipts or an externally pinned devbox receipt and identify the next release handoff.

  --ref REF          full merged verifier commit on main
  --run RUN          pin the main ci.yml push run ID
  --devbox-receipt PATH
                     verify a devbox release-verify receipt instead of GitHub Actions
                     (requires --devbox-receipt-sha256 and --devbox-run-receipt)
  --devbox-receipt-sha256 SHA256
                     pin the expected SHA-256 of release-verify.json from an independent record
                     (required with --devbox-receipt unless --check-receipt-structure is set)
  --devbox-run-id RUN_ID
                     pin the expected devbox run_id from the independent run record
                     (required for authoritative verification when receipt records an external run_id)
  --devbox-run-receipt PATH
                     the JSON that devbox run saved for this run, with its .log beside it,
                     copied from the machine that started the run. devbox signs neither, so
                     a match shows agreement between records and does not authenticate them
                     (without it the verdict is BLOCKED)
  --check-receipt-structure
                     non-authoritative structural validation of --devbox-receipt only
                     (never returns authoritative PASS: a well-formed receipt exits 4,
                     not 0; mutually exclusive with release flags)
  --tag TAG          also replay the clean local suite tag and its applicable extraction
  --cpu-replay DIR WHEEL_SHA256 REPLAY_SHA256
                     recount independently pinned installed CPU controls only
  --v20 DIR WHEEL_SHA256 REVIEW_SHA256
                     check independently reviewed private evidence against these pins
  --suite-only       report shared correctness verification only
  -h, --help         show this help";

fn parse<'a>(argv: &[&'a str]) -> std::result::Result<Option<Args<'a>>, &'static str> {
    let mut args = Args::default();
    let mut iter = argv.iter().copied();
    while let Some(arg) = iter.next() {
        let (flag, inline) = arg
            .split_once('=')
            .map_or((arg, None), |(k, v)| (k, Some(v)));
        let mut next = || {
            iter.next()
                .filter(|s| !s.starts_with('-') || s.parse::<i128>().is_ok())
                .ok_or("expected an argument")
        };
        match flag {
            "-h" | "--help" if inline.is_none() => return Ok(None),
            "--ref" => args.revision = inline.map_or_else(&mut next, Ok)?,
            "--tag" => args.tag = Some(inline.map_or_else(&mut next, Ok)?),
            "--devbox-receipt" => args.devbox_receipt = Some(inline.map_or_else(&mut next, Ok)?),
            "--devbox-receipt-sha256" => {
                args.devbox_receipt_sha256 = Some(inline.map_or_else(&mut next, Ok)?)
            }
            "--devbox-run-id" => args.devbox_run_id = Some(inline.map_or_else(&mut next, Ok)?),
            "--devbox-run-receipt" => {
                args.devbox_run_receipt = Some(inline.map_or_else(&mut next, Ok)?)
            }
            "--check-receipt-structure" if inline.is_none() => args.check_receipt_structure = true,
            "--run" => {
                args.run = Some(
                    inline
                        .map_or_else(&mut next, Ok)?
                        .parse()
                        .map_err(|_| "--run requires an integer")?,
                )
            }
            "--v20" if inline.is_none() => args.reviewed = Some([next()?, next()?, next()?]),
            "--cpu-replay" if inline.is_none() => args.cpu = Some([next()?, next()?, next()?]),
            "--suite-only" if inline.is_none() => args.suite_only = true,
            _ => return Err("unrecognized argument"),
        }
    }
    if args.devbox_receipt.is_some() && args.run.is_some() {
        return Err("--devbox-receipt and --run are mutually exclusive");
    }
    if args.check_receipt_structure && args.devbox_receipt.is_none() {
        return Err("--check-receipt-structure requires --devbox-receipt");
    }
    if args.check_receipt_structure
        && (args.suite_only
            || args.tag.is_some()
            || args.reviewed.is_some()
            || args.cpu.is_some())
    {
        return Err("--check-receipt-structure cannot be combined with release qualification flags");
    }
    if args.devbox_receipt_sha256.is_some() && args.devbox_receipt.is_none() {
        return Err("--devbox-receipt-sha256 requires --devbox-receipt");
    }
    if args.devbox_run_id.is_some() && args.devbox_receipt.is_none() {
        return Err("--devbox-run-id requires --devbox-receipt");
    }
    if args.devbox_run_receipt.is_some()
        && (args.devbox_receipt.is_none() || args.check_receipt_structure)
    {
        return Err("--devbox-run-receipt requires --devbox-receipt without --check-receipt-structure");
    }
    if args.devbox_receipt.is_some()
        && !args.check_receipt_structure
        && args.devbox_receipt_sha256.is_none()
    {
        return Err(
            "--devbox-receipt requires --devbox-receipt-sha256 from an independent record (use --check-receipt-structure for non-authoritative validation)",
        );
    }
    if args
        .devbox_receipt_sha256
        .is_some_and(|pin| !devbox_receipt::is_sha256(pin))
    {
        return Err("--devbox-receipt-sha256 requires a 64-character lowercase SHA-256");
    }
    if args
        .devbox_run_id
        .is_some_and(|id| !devbox_receipt::valid_run_id(id))
    {
        return Err("--devbox-run-id requires a non-empty identifier without whitespace");
    }
    if args.reviewed.is_some() && (args.suite_only || args.cpu.is_some()) {
        return Err("--v20 requires exclusive use");
    }
    if args.suite_only && args.cpu.is_some() {
        return Err("--cpu-replay and --suite-only are mutually exclusive");
    }
    if !sha(args.revision) {
        return Err("--ref requires a full lowercase commit SHA");
    }
    Ok(Some(args))
}

fn cli(argv: &[&str], run: &mut Runner) -> (u8, String) {
    let args = match parse(argv) {
        Ok(Some(args)) => args,
        Ok(None) => return (0, format!("{USAGE}\n\n{HELP}")),
        Err(message) => {
            eprintln!("{USAGE}\nrelease: error: {message}");
            return (2, String::new());
        }
    };
    if args.check_receipt_structure {
        let mut stage = "devbox-receipt-structure";
        let (code, label) = check_structure(&args, run, &mut stage).unwrap_or_else(|error| {
            match error {
                Tag(reason) => eprintln!("Tag replay blocked. {reason}"),
                Read(kind) => eprintln!("Cannot read {stage} evidence ({kind})."),
            }
            (2, "BLOCKED")
        });
        return (
            code,
            format!(
                "receipt-structure {label} {code} ref={} stage={stage} wheel=UNMEASURED",
                args.revision
            ),
        );
    }
    let mut stage = "tag";
    let status = check(&args, run, &mut stage).unwrap_or_else(|error| {
        match error {
            Tag(reason) => eprintln!("Tag replay blocked. {reason}"),
            Read(kind) => eprintln!("Cannot read {stage} evidence ({kind})."),
        }
        Blocked
    });
    let scope = if stage.starts_with("exact-wheel") {
        "exact-wheel"
    } else if args.tag.is_some() {
        "suite-tag"
    } else if args.devbox_receipt.is_some() {
        "suite-devbox"
    } else {
        "suite-ci"
    };
    let wheel = match (args.reviewed, stage, status) {
        (Some([_, wheel, _]), WHEEL_REVIEW_STAGE, Pass | Fail) => wheel,
        _ => "UNMEASURED",
    };
    let code = status as u8;
    (
        code,
        format!(
            "{scope} {} {code} ref={} stage={stage} wheel={wheel}",
            status.label(),
            args.revision
        ),
    )
}

mod gpu_sweep;

fn main() -> ExitCode {
    let argv: Vec<_> = std::env::args().skip(1).collect();
    if let Some(code) = gpu_sweep::cli(&argv) {
        return code;
    }
    let (code, line) = cli(
        &argv.iter().map(String::as_str).collect::<Vec<_>>(),
        &mut command,
    );
    if !line.is_empty() {
        println!("{line}");
    }
    ExitCode::from(code)
}

#[cfg(test)]
#[path = "../tests/support/mod.rs"]
mod support;

#[cfg(test)]
#[path = "../tests/support/registration.rs"]
mod registration;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use std::fs;
    use std::io::{Cursor, Write};
    use zip::{ZipWriter, write::SimpleFileOptions};

    const REF: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const SOURCE: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    fn receipt(gate: &Gate, id: u64, revision: &str) -> [Value; 2] {
        let jobs: Vec<_> = gate
            .jobs
            .iter()
            .map(|&(job, steps)| {
                let steps: Vec<_> = steps
                    .iter()
                    .map(|step| {
                        json!({"name":step,"status":"completed","conclusion":"success"})
                    })
                    .collect();
                json!({"name":job,"status":"completed","conclusion":"success","steps":steps})
            })
            .collect();
        [
            json!([{"databaseId":id,"attempt":1}]),
            json!({
                "databaseId":id, "attempt":1, "headSha":revision, "event":"push",
                "headBranch":"main", "workflowName":gate.name, "status":"completed",
                "conclusion":"success", "url":format!("https://github.com/{REPO}/actions/runs/{id}"),
                "jobs":jobs
            }),
        ]
    }

    fn suite() -> Vec<Value> {
        [receipt(&CORE, 11, REF), receipt(&NATIVE, 12, REF)].concat()
    }

    fn invoke(args: &[&str], replies: Vec<Value>, other: &mut Runner) -> (u8, String) {
        let mut argv = vec!["--ref", REF];
        argv.extend_from_slice(args);
        let mut replies = replies.into_iter();
        let result = cli(&argv, &mut |program, args| {
            if program != "gh" {
                return other(program, args);
            }
            match args[0] {
                "api" => assert_eq!(
                    args,
                    ["api", "repos/turian/verifyzimtohrli/git/ref/heads/main"]
                ),
                "run" => {
                    assert!(args.ends_with(&["-R", REPO]));
                    if args[1] == "list" {
                        assert_eq!(
                            &args[2..7],
                            ["--branch", "main", "--event", "push", "--commit"]
                        );
                        assert_eq!(
                            args[7],
                            if args[9] == "extraction.yml" {
                                SOURCE
                            } else {
                                REF
                            }
                        );
                        assert_eq!(
                            &args[10..14],
                            ["--limit", "1", "--json", "databaseId,attempt"]
                        );
                    }
                }
                _ => panic!("unexpected gh call"),
            }
            Ok((0, replies.next().expect("unexpected gh call").to_string()))
        });
        assert_eq!(replies.next(), None);
        result
    }

    #[test]
    fn review_binds_the_installed_wheel_and_both_fresh_device_runs() {
        use super::registration::{fixture, write};
        let tmp = support::Scratch::new();
        let dir = &tmp.0;
        let budget = dir.join("budgets");
        fs::create_dir(&budget).unwrap();
        let (policy, _, _, _) = fixture(&budget);
        let registration = write(&budget, "registration.json", &policy);
        let url = |id| format!("https://github.com/{REPO}/actions/runs/{id}/attempts/1");
        let mut review = json!({"schema":"v20-review-v2", "ref":REF, "ci":url(11),"native":url(12),
            "verdict":"PASS","files":{},"checks":{}});
        let mut manifest =
            json!({"schema":"torchzimtohrli-distributions-v1","commit":SOURCE,"artifacts":[]});
        for suffix in [".tar.gz", "-py3-none-any.whl"] {
            let name = format!("torchzimtohrli-{}{suffix}", env!("CARGO_PKG_VERSION"));
            let digest = crate::candidate_archives::write(dir, &name, |_, _| {});
            review["files"][&name] = json!(digest);
            manifest["artifacts"]
                .as_array_mut()
                .unwrap()
                .push(json!({"filename":name,"sha256":digest}));
        }
        let wheel = manifest["artifacts"][1]["sha256"].as_str().unwrap();
        let dist = write(dir, "manifest.json", &manifest);
        review["files"]["manifest.json"] = json!(dist);
        for role in [
            "inventory",
            "reference",
            "controls",
            "gradients",
            "cpu-timing",
            "cuda-timing",
        ] {
            review["files"][role] = json!(write(dir, role, &json!(role)));
            review["checks"][role] = json!({"run":"fixture","verdict":"PASS"});
        }
        let mut report = json!({"archive":{"identity":"MATCH","commit":SOURCE,"manifest_sha256":dist,
            "sdist_sha256":manifest["artifacts"][0]["sha256"],"wheel_sha256":wheel,
            "source_modules_checked":11},
            "pins":{"product":SOURCE,"verifier":REF,"observer":SOURCE,"wheel":wheel,
            "distribution":dist,"registration":registration,"manifest":policy["manifest_sha256"]},"devices":{}});
        for device in ["cpu", "cuda"] {
            let mut captures = vec![];
            for pid in [1, 2] {
                let path = dir.join(device).join(pid.to_string());
                fs::create_dir_all(&path).unwrap();
                let audit = write(&path, "audit.tgz", &json!([device, pid]));
                captures.push(json!({"pid":pid,"reader":{"exit":0,"audit_sha256":audit},
                    "comparison":{"channels":420,"pairs":210,"registration_sha256":registration,"device":device,
                        "policy_sha256":policy[format!("{device}_vs_google")]["policy_sha256"]},
                    "scaling":{"device":device,"channels":420,"peaks":840,"changed_shape_pairs":0,
                        "changed_guards":0,"changed_peak_indices":0,"changed_branches":0},
                    "rank_changes":{"reversals":0,"new_ties":0,"split_ties":0,"changed_midranks":0}}));
            }
            report["devices"][device] = json!({"runtime":{"python":"3","torch":"2","count":usize::from(device=="cuda")},"sandbox":device,"captures":captures,
                "repeat":{"torch.pending":true,"torch.pending.paths":true,"torch.pending.calls.json":true,
                "torch.pending.installed.json":true,"independent":true,"dispatch":true}});
        }
        let read_at = |head: &str, wheel: &str, pin: &str| {
            invoke(
                &["--v20", dir.to_str().unwrap(), wheel, pin],
                suite(),
                &mut |program, argv| {
                    assert_eq!((program, argv), ("git", &["rev-parse", "HEAD"][..]));
                    Ok((0, head.into()))
                },
            )
            .0
        };
        let run = |review: &mut Value, report: &Value, wheel: &str| {
            review["files"]["odaq-private.json"] = json!(write(dir, "odaq-private.json", report));
            let pin = write(dir, "review.json", review);
            read_at(REF, wheel, &pin)
        };
        assert_eq!(run(&mut review, &report, wheel), 2);
        review["gpu_loader_observer"] = json!(super::gpu_loader::OBSERVER);
        let probe = super::gpu_loader::fixture(wheel);
        let set_probe = |review: &mut Value, probe: &Value| {
            review["files"]["gpu-loader.json"] = json!(write(dir, "gpu-loader.json", probe));
        };
        set_probe(&mut review, &probe);
        assert_eq!(run(&mut review, &report, wheel), 0);
        // A matching review envelope cannot substitute for the embedded
        // requirements in the exact source archive.
        let name = manifest["artifacts"][0]["filename"].as_str().unwrap();
        let source = fs::read(dir.join(name)).unwrap();
        let wrong = crate::candidate_archives::write(dir, name, |metadata, _| {
            *metadata = metadata.replace("2.15 ;", "2.14 ;");
        });
        let mut altered = manifest.clone();
        altered["artifacts"][0]["sha256"] = json!(wrong);
        let bad_dist = write(dir, "manifest.json", &altered);
        let mut bad_review = review.clone();
        bad_review["files"][name] = json!(wrong);
        bad_review["files"]["manifest.json"] = json!(bad_dist);
        let mut bad_report = report.clone();
        bad_report["archive"]["sdist_sha256"] = json!(wrong);
        bad_report["archive"]["manifest_sha256"] = json!(bad_dist);
        bad_report["pins"]["distribution"] = json!(bad_dist);
        assert_eq!(run(&mut bad_review, &bad_report, wheel), 2);
        fs::write(dir.join(name), source).unwrap();
        assert_eq!(write(dir, "manifest.json", &manifest), dist);
        assert_eq!(run(&mut review, &report, wheel), 0);

        // Re-pin altered evidence so the semantic gate must detect the defect.
        for (field, replacement, expected) in [
            ("/nvrtc_version", Value::Null, 2),
            ("/fused_executed", json!(false), 1),
            ("/modules/0/artifact_format", json!("unknown"), 1),
        ] {
            let mut altered = probe.clone();
            *altered.pointer_mut(field).unwrap() = replacement;
            set_probe(&mut review, &altered);
            assert_eq!(run(&mut review, &report, wheel), expected, "{field}");
        }
        set_probe(&mut review, &probe);
        let mut prior = review.clone();
        prior["schema"] = json!("v20-review-v1");
        assert_eq!(run(&mut prior, &report, wheel), 2);
        assert_eq!(run(&mut review, &report, &"f".repeat(64)), 2);
        let mut failed = report.clone();
        failed["devices"]["cuda"]["captures"][1]["scaling"]["changed_branches"] = json!(1);
        assert_eq!(run(&mut review, &failed, wheel), 1);
        failed["devices"]["cuda"]["captures"]
            .as_array_mut()
            .unwrap()
            .pop();
        assert_eq!(run(&mut review, &failed, wheel), 2);
        review["checks"]["gradients"]["verdict"] = json!("FAIL");
        assert_eq!(run(&mut review, &report, wheel), 1);
        review["checks"]["gradients"]["verdict"] = json!("PASS");

        assert_eq!(run(&mut review, &report, wheel), 0);
        let pin = write(dir, "review.json", &review);
        assert_eq!(read_at(SOURCE, wheel, &pin), 2, "reviewer checkout");
        // The same review object in other bytes, pinned as written.
        let pretty = serde_json::to_vec_pretty(&review).unwrap();
        fs::write(dir.join("review.json"), &pretty).unwrap();
        let pin = format!("{:x}", Sha256::digest(&pretty));
        assert_eq!(read_at(REF, wheel, &pin), 2, "noncanonical review");

        for (field, replacement, expected) in [
            ("/ref", json!(SOURCE), 2),
            ("/ci", json!(url(11).replace("attempts/1", "attempts/2")), 2),
            ("/verdict", json!("FAIL"), 1),
            ("/verdict", Value::Null, 2),
        ] {
            let mut altered = review.clone();
            *altered.pointer_mut(field).unwrap() = replacement;
            assert_eq!(run(&mut altered, &report, wheel), expected, "{field}");
        }
        for (field, replacement) in [
            ("/archive/source_modules_checked", json!(10)),
            ("/archive/source_modules_checked", json!("11")),
            (
                "/devices/cuda/captures/1/comparison/policy_sha256",
                json!("0".repeat(64)),
            ),
        ] {
            let mut altered = report.clone();
            *altered.pointer_mut(field).unwrap() = replacement;
            assert_eq!(run(&mut review, &altered, wheel), 2, "{field}");
        }
        let mut unchecked = report.clone();
        let archive = unchecked["archive"].as_object_mut().unwrap();
        archive.remove("source_modules_checked").unwrap();
        assert_eq!(run(&mut review, &unchecked, wheel), 2, "module count");

        // A recorded mismatch fails. An absent or mistyped field blocks, even
        // when another run has already failed.
        let mut earlier = report.clone();
        earlier["devices"]["cpu"]["captures"][0]["reader"]["exit"] = json!(1);
        assert_eq!(run(&mut review, &earlier, wheel), 1);
        let capture = "/devices/cuda/captures/1";
        for (parent, keys, mismatch) in [
            (format!("{capture}/reader"), &["exit"][..], json!(1)),
            (
                format!("{capture}/scaling"),
                &[
                    "changed_branches",
                    "changed_guards",
                    "changed_peak_indices",
                    "changed_shape_pairs",
                ][..],
                json!(1),
            ),
            (
                format!("{capture}/rank_changes"),
                &["reversals", "new_ties", "split_ties", "changed_midranks"][..],
                json!(1),
            ),
            (
                "/devices/cuda/repeat".into(),
                &[
                    "torch.pending",
                    "torch.pending.paths",
                    "torch.pending.calls.json",
                    "torch.pending.installed.json",
                    "independent",
                    "dispatch",
                ][..],
                json!(false),
            ),
        ] {
            for key in keys {
                let mut altered = report.clone();
                altered.pointer_mut(&parent).unwrap()[*key] = mismatch.clone();
                assert_eq!(run(&mut review, &altered, wheel), 1, "{parent} {key}");
                altered.pointer_mut(&parent).unwrap()[*key] = json!("0");
                assert_eq!(run(&mut review, &altered, wheel), 2, "{parent} {key}");
                let mut absent = earlier.clone();
                let record = absent.pointer_mut(&parent).unwrap();
                record.as_object_mut().unwrap().remove(*key).unwrap();
                assert_eq!(run(&mut review, &absent, wheel), 2, "{parent} {key}");
            }
        }
        // Copy the first CPU audit so the repeated digest still matches its file.
        let audit = dir.join("cuda/2/audit.tgz");
        let original = fs::read(&audit).unwrap();
        fs::copy(dir.join("cpu/1/audit.tgz"), &audit).unwrap();
        let mut reused = report.clone();
        reused["devices"]["cuda"]["captures"][1]["reader"]["audit_sha256"] =
            report["devices"]["cpu"]["captures"][0]["reader"]["audit_sha256"].clone();
        assert_eq!(run(&mut review, &reused, wheel), 2, "reused audit");
        fs::write(&audit, original).unwrap();
        assert_eq!(run(&mut review, &report, wheel), 0);

        fs::write(dir.join("cpu-timing"), b"changed").unwrap();
        assert_eq!(run(&mut review, &report, wheel), 2);
        assert!(parse(&["--ref", REF, "--v20", "dir", "a", "b", "--suite-only"]).is_err());
    }

    fn expect(args: &[&str], replies: Vec<Value>, code: u8, prefix: &str, stage: &str) {
        let actual = invoke(args, replies, &mut |_, _| panic!("unexpected command"));
        assert_eq!(
            actual,
            (
                code,
                format!("{prefix} {code} ref={REF} stage={stage} wheel=UNMEASURED")
            )
        );
    }

    #[test]
    fn status_codes_and_first_unfinished_stage() {
        expect(
            &["--run", "11", "--suite-only"],
            suite(),
            0,
            "suite-ci PASS",
            "complete",
        );
        expect(&["--run", "11"], suite(), 2, "exact-wheel BLOCKED", "exact-wheel");
        let [rows, mut view] = receipt(&CORE, 11, REF);
        expect(
            &["--run", "12"],
            vec![rows.clone()],
            2,
            "suite-ci BLOCKED",
            "ci.yml",
        );
        let mut failed = suite();
        failed[3]["conclusion"] = json!("failure");
        expect(&[], failed, 1, "suite-ci FAIL", "reference.yml");
        for state in ["queued", "in_progress", "requested", "waiting", "pending"] {
            view["status"] = json!(state);
            expect(
                &[],
                vec![rows.clone(), view.clone()],
                3,
                "suite-ci PENDING",
                "ci.yml",
            );
        }
        expect(
            &[],
            vec![json!([]), json!({"object":{"sha":REF}})],
            3,
            "suite-ci PENDING",
            "ci.yml",
        );
        expect(
            &[],
            vec![json!([]), json!({"object":{"sha":SOURCE}})],
            2,
            "suite-ci BLOCKED",
            "ci.yml",
        );
    }

    #[test]
    fn run_pin_only_applies_to_core_before_run_creation() {
        let args = ["--run", "11"];
        expect(&args, vec![json!([])], 2, "suite-ci BLOCKED", "ci.yml");
        let mut replies = receipt(&CORE, 11, REF).to_vec();
        replies.extend([json!([]), json!({"object":{"sha":REF}})]);
        expect(&args, replies, 3, "suite-ci PENDING", "reference.yml");
    }

    #[test]
    fn cpu_controls_cannot_qualify_a_wheel() {
        let (wheel, digest) = ("b".repeat(64), "c".repeat(64));
        let args = ["--cpu-replay", "private", wheel.as_str(), digest.as_str()];
        let good = json!({"verifier":REF,"wheel_sha256":wheel,"receipt_sha256":digest,
            "cpu_controls":"MATCH","qualification":"UNMEASURED","benchmark_pairs":0});
        for (exit, change, code, stage) in [
            (0, json!({}), 2, "qualification"),
            (1, json!({"cpu_controls":"FAIL"}), 1, "CPU-controls"),
            (1, json!({}), 2, "CPU-controls"),
            (0, json!({"wheel_sha256":digest}), 2, "CPU-controls"),
            (0, json!({"receipt_sha256":wheel}), 2, "CPU-controls"),
            (0, json!({"verifier":SOURCE}), 2, "CPU-controls"),
            (0, json!({"qualification":"PASS"}), 2, "CPU-controls"),
            (0, json!({"benchmark_pairs":1}), 2, "CPU-controls"),
            (2, json!({}), 2, "CPU-controls"),
        ] {
            let mut reply = good.clone();
            reply
                .as_object_mut()
                .unwrap()
                .extend(change.as_object().unwrap().clone());
            let mut called = false;
            let actual = invoke(&args, suite(), &mut |program, argv| {
                if program == "git" {
                    assert_eq!(argv, ["rev-parse", "HEAD"]);
                    return Ok((0, REF.into()));
                }
                assert_eq!(program, CONTROLS);
                assert_eq!(argv, ["check-replay", "private", REF, &wheel, &digest]);
                called = true;
                Ok((exit, reply.to_string()))
            });
            assert!(called);
            let label = if code == 1 { "FAIL" } else { "BLOCKED" };
            assert_eq!(
                actual,
                (
                    code,
                    format!(
                        "exact-wheel {label} {code} ref={REF} stage=exact-wheel-{stage} wheel=UNMEASURED"
                    )
                )
            );
        }
        let result = invoke(&args, suite(), &mut |program, _| {
            assert_eq!(program, "git");
            Ok((0, SOURCE.into()))
        });
        assert!(result.1.contains("BLOCKED 2") && result.1.contains("stage=exact-wheel-CPU-controls"));
        assert!(
            parse(&[
                "--ref",
                REF,
                "--suite-only",
                "--cpu-replay",
                "private",
                &wheel,
                &digest
            ])
            .is_err()
        );
    }

    fn verdict(rows: &Value, view: &Value) -> (Status, String) {
        let mut replies = [rows, view].into_iter();
        let result = hosted_gate(
            &mut |program, args| {
                assert_eq!(program, "gh");
                if args[1] == "view" {
                    assert_eq!(
                        &args[..5],
                        [
                            "run",
                            "view",
                            "11",
                            "--attempt",
                            &rows[0]["attempt"].to_string()
                        ]
                    );
                }
                Ok((0, replies.next().unwrap().to_string()))
            },
            REF,
            &CORE,
            Some(11),
        )
        .unwrap();
        assert!(replies.next().is_none());
        result
    }

    #[test]
    fn rerun_evidence() {
        let [mut rows, mut view] = receipt(&CORE, 11, REF);
        rows[0]["attempt"] = json!(2);
        view["attempt"] = json!(2);
        let url = view["url"].as_str().unwrap();
        let link = format!("{url}/attempts/2");
        let mut failed = view["jobs"][0].clone();
        failed["conclusion"] = json!("failure");
        for (change, expected) in [
            (json!({}), Pass),
            (json!({"url":link}), Pass),
            (json!({"attempt":1}), Blocked),
            (json!({"url":format!("{url}/attempts/1")}), Blocked),
            (json!({"event":"workflow_dispatch"}), Blocked),
            (json!({"conclusion":"cancelled","jobs":[failed]}), Blocked),
            (json!({"status":"in_progress","conclusion":""}), Pending),
        ] {
            let mut changed = view.clone();
            changed
                .as_object_mut()
                .unwrap()
                .extend(change.as_object().unwrap().clone());
            let (status, evidence) = verdict(&rows, &changed);
            assert_eq!(status, expected);
            if matches!(status, Pass | Pending) {
                assert_eq!(evidence, link);
            }
        }
    }

    #[test]
    fn a_repeated_key_cannot_replace_a_failure() {
        let [rows, view] = receipt(&CORE, 11, REF);
        let read = |view: &str| {
            let mut replies = [rows.to_string(), view.to_owned()].into_iter();
            hosted_gate(
                &mut |_, _| Ok((0, replies.next().unwrap())),
                REF,
                &CORE,
                Some(11),
            )
        };
        let good = view.to_string();
        assert!(matches!(read(&good), Ok((Pass, _))));
        // Plant the failure before each conclusion: the run's, its job's and every step's.
        let key = r#""conclusion":"success""#;
        let places: Vec<_> = good.match_indices(key).map(|(at, _)| at).collect();
        let rows_expected = 1 + CORE.jobs.iter().map(|(_, s)| 1 + s.len()).sum::<usize>();
        assert_eq!(places.len(), rows_expected);
        for at in places {
            let planted = format!(r#"{}"conclusion":"failure",{}"#, &good[..at], &good[at..]);
            // A plain parser keeps the last value and sees the passing run.
            assert_eq!(serde_json::from_str::<Value>(&planted).unwrap(), view);
            assert!(
                matches!(read(&planted), Err(Read("JSONDecodeError"))),
                "{at}"
            );
        }
    }

    #[test]
    fn run_job_and_step_mutations() {
        let [rows, view] = receipt(&CORE, 11, REF);
        let job = &view["jobs"][0];
        let steps = &job["steps"];
        // Every replay shard and the gate must appear.
        for absent in 0..CORE.jobs.len() {
            let mut changed = view.clone();
            changed["jobs"].as_array_mut().unwrap().remove(absent);
            assert_eq!(verdict(&rows, &changed).0, Blocked, "job {absent}");
        }
        for (path, value) in [
            ("/headSha", json!(SOURCE)),
            ("/event", json!("pull_request")),
            ("/headBranch", json!("other")),
            ("/workflowName", json!("Native references")),
            ("/databaseId", json!(12)),
            ("/attempt", json!(0)),
            ("/attempt", json!(true)),
            ("/url", json!(format!("{}2", view["url"].as_str().unwrap()))),
            ("/conclusion", json!("cancelled")),
            ("/status", json!("unknown")),
            ("/jobs", json!([])),
            ("/jobs", json!([job, job, view["jobs"][1], view["jobs"][2], view["jobs"][3], view["jobs"][4]])),
            ("/jobs/0/conclusion", json!("cancelled")),
            ("/jobs/0/steps", json!([steps[0], steps[1], steps[2], steps[0]])),
            ("/jobs/0/steps", json!([steps[0], steps[1]])),
            ("/jobs/0/steps/1/conclusion", json!("skipped")),
            ("/jobs/0/steps/2/conclusion", json!("skipped")),
            ("/jobs/1/conclusion", json!("skipped")),
            ("/jobs/1/steps/0/conclusion", json!("skipped")),
            ("/jobs/2/steps/0/conclusion", json!("skipped")),
            ("/jobs/3/steps/0/conclusion", json!("skipped")),
            ("/jobs/3/name", json!("Lean replay (other)")),
            ("/jobs/4/steps/0/conclusion", json!("skipped")),
        ] {
            let mut changed = view.clone();
            *changed.pointer_mut(path).unwrap() = value;
            assert_eq!(verdict(&rows, &changed).0, Blocked, "{path}");
        }
        for key in ["attempt", "databaseId"] {
            for invalid in [json!(0), json!(-1), json!(true), json!("1"), json!(1.0)] {
                let mut list = rows.clone();
                list[0][key] = invalid;
                expect(&[], vec![list], 2, "suite-ci BLOCKED", "ci.yml");
            }
        }
        for reason in ["failure", "timed_out"] {
            for path in [
                "/conclusion",
                "/jobs/0/conclusion",
                "/jobs/0/steps/0/conclusion",
                "/jobs/3/steps/0/conclusion",
                "/jobs/4/conclusion",
            ] {
                let mut changed = view.clone();
                *changed.pointer_mut(path).unwrap() = json!(reason);
                assert_eq!(verdict(&rows, &changed).0, Fail);
            }
        }
        assert_eq!(verdict(&rows, &view).0, Pass);
    }

    #[test]
    fn citation_rejection_and_restored_receipt() {
        let mut replies = suite();
        let steps = replies[3]["jobs"][0]["steps"].as_array_mut().unwrap();
        let citation = steps.remove(0);
        assert_eq!(
            citation["name"],
            "Check the software citation and update policy"
        );
        for (states, code, prefix) in [
            (vec![], 2, "suite-ci BLOCKED"),
            (vec!["success", "success"], 2, "suite-ci BLOCKED"),
            (vec!["cancelled"], 2, "suite-ci BLOCKED"),
            (vec!["skipped"], 2, "suite-ci BLOCKED"),
            (vec!["failure"], 1, "suite-ci FAIL"),
            (vec!["timed_out"], 1, "suite-ci FAIL"),
            (vec!["success"], 0, "suite-ci PASS"),
        ] {
            let mut changed = replies.clone();
            for state in states {
                let mut step = citation.clone();
                step["conclusion"] = json!(state);
                changed[3]["jobs"][0]["steps"]
                    .as_array_mut()
                    .unwrap()
                    .insert(0, step);
            }
            expect(
                &["--suite-only"],
                changed,
                code,
                prefix,
                if code == 0 {
                    "complete"
                } else {
                    "reference.yml"
                },
            );
        }
    }

    #[test]
    fn lake_step_rejection_and_restored_receipt() {
        let mut replies = suite();
        let steps = replies[1]["jobs"][0]["steps"].as_array_mut().unwrap();
        let lake = steps.remove(1);
        assert_eq!(
            lake["name"],
            "Check Lake package metadata and independent consumer import"
        );
        for (states, code, prefix) in [
            (vec![], 2, "suite-ci BLOCKED"),
            (vec!["success", "success"], 2, "suite-ci BLOCKED"),
            (vec!["cancelled"], 2, "suite-ci BLOCKED"),
            (vec!["skipped"], 2, "suite-ci BLOCKED"),
            (vec!["failure"], 1, "suite-ci FAIL"),
            (vec!["timed_out"], 1, "suite-ci FAIL"),
            (vec!["success"], 0, "suite-ci PASS"),
        ] {
            let mut changed = replies.clone();
            for state in states {
                let mut step = lake.clone();
                step["conclusion"] = json!(state);
                changed[1]["jobs"][0]["steps"]
                    .as_array_mut()
                    .unwrap()
                    .insert(1, step);
            }
            let consumed = if code == 0 {
                changed
            } else {
                changed[..2].to_vec()
            };
            expect(
                &["--suite-only"],
                consumed,
                code,
                prefix,
                if code == 0 { "complete" } else { "ci.yml" },
            );
        }
    }

    // The ci.yml gate must wait for every job, run when one fails, and name both shards.
    fn gate_covers_every_job(workflow: &str) -> bool {
        let shards: Vec<_> = CORE
            .jobs
            .iter()
            .filter_map(|(job, _)| job.strip_prefix("Lean replay (")?.strip_suffix(')'))
            .collect();
        let matrix = format!("\n        shard: [{}]\n", shards.join(", "));
        [
            matrix.as_str(),
            "\n    name: Lean replay (${{ matrix.shard }})\n",
            "\n        run: target/debug/check_statement --shard ${{ matrix.shard }}\n",
            "\n    name: Offline Rust tests and Lean model\n    needs: [tests, overflow, replay]\n    if: ${{ always() }}\n",
            "\n          test \"${{ needs.tests.result }}\" = success\n",
            "\n          test \"${{ needs.overflow.result }}\" = success\n",
            "\n          test \"${{ needs.replay.result }}\" = success\n",
        ]
        .iter()
        .all(|line| workflow.contains(line))
    }

    #[test]
    fn the_required_check_waits_for_every_shard() {
        let workflow = fs::read_to_string(".github/workflows/ci.yml").unwrap();
        assert!(gate_covers_every_job(&workflow));
        for (old, new) in [
            ("shard: [restore, statements]", "shard: [statements]"),
            ("--shard ${{ matrix.shard }}", "--shard restore"),
            ("needs: [tests, overflow, replay]", "needs: [tests, replay]"),
            ("test \"${{ needs.overflow.result }}\" = success", "true"),
            ("if: ${{ always() }}", "if: ${{ success() }}"),
            ("test \"${{ needs.replay.result }}\" = success", "true"),
        ] {
            let planted = workflow.replacen(old, new, 1);
            assert_ne!(planted, workflow, "{old}");
            assert!(!gate_covers_every_job(&planted), "{old}");
        }
    }

    #[test]
    fn receipt_readers_track_the_hosted_names() {
        let rust = fs::read_to_string("src/bin/suite.rs").unwrap();
        let rust = rust.split("#[cfg(test)]").next().unwrap();
        assert!(rust.contains(&format!(
            "for workflow in [\"{}\", \"{}\"]",
            CORE.name, NATIVE.name
        )));
        assert!(rust.contains(r#"["PASS", "FAIL", "BLOCKED", "PENDING"]"#));
        assert!(
            fs::read_to_string("Makefile")
                .unwrap()
                .contains(&format!("-workflow \"{}\"", EXTRACTION.name))
        );
        for (gate, jobs) in [(&CORE, "ci_jobs::CI"), (&NATIVE, "ci_jobs::NATIVE")] {
            assert!(rust.contains(&format!("\"{}\" => {jobs},", gate.name)));
        }
        for gate in [&CORE, &NATIVE, &EXTRACTION] {
            let workflow =
                fs::read_to_string(format!(".github/workflows/{}", gate.workflow)).unwrap();
            let lines: Vec<_> = workflow.lines().collect();
            assert!(lines.contains(&format!("name: {}", gate.name).as_str()));
            for &(job, steps) in gate.jobs {
                let job = if job.starts_with("Lean replay (") {
                    "Lean replay (${{ matrix.shard }})"
                } else {
                    job
                };
                assert!(lines.contains(&format!("    name: {job}").as_str()));
                for step in steps {
                    assert!(lines.contains(&format!("      - name: {step}").as_str()));
                }
            }
        }
    }

    #[test]
    fn release_tag_and_prior_extraction() {
        let workflow = fs::read_to_string(".github/workflows/extraction.yml").unwrap();
        let paths = extraction_inputs(&workflow).unwrap();
        assert!(paths.contains(&"extraction") && paths.contains(&"src/alignment_step.rs"));
        let package = "name = \"verifyzimtohrli\"\nversion = \"0.9.0\"";
        let manifest = format!("[package]\n{package}");
        let lock = format!("[[package]]\n{package}");
        let replay = |key: &str, value: &str, replies: Vec<Value>| {
            invoke(
                &["--tag", "v0.9.0", "--suite-only"],
                replies,
                &mut |program, argv| {
                    assert_eq!(program, "git");
                    let (field, original) = match argv {
                        ["rev-parse", "--verify", "refs/tags/v0.9.0^{commit}"] => ("tag", REF),
                        ["rev-parse", "HEAD"] => ("HEAD", REF),
                        ["status", "--porcelain", "--untracked-files=normal"] => ("status", ""),
                        ["show", spec] => {
                            let file = spec.strip_prefix(&format!("{REF}:")).unwrap();
                            let text = match file {
                                "Cargo.toml" => manifest.as_str(),
                                "Cargo.lock" => lock.as_str(),
                                "lakefile.toml" => package,
                                "CITATION.cff" => "date-released: 2026-12-15",
                                ".github/workflows/extraction.yml" => workflow.as_str(),
                                _ => panic!("unexpected file"),
                            };
                            (file, text)
                        }
                        [
                            "log",
                            "--first-parent",
                            "-1",
                            "--format=%H",
                            REF,
                            "--",
                            inputs @ ..,
                        ] => {
                            assert_eq!(inputs, paths.as_slice());
                            ("log", SOURCE)
                        }
                        ["diff", "--name-only", SOURCE, REF, "--", inputs @ ..] => {
                            assert_eq!(inputs, paths.as_slice());
                            ("diff", "")
                        }
                        _ => panic!("unexpected git call {argv:?}"),
                    };
                    Ok((0, if key == field { value } else { original }.to_owned()))
                },
            )
        };
        for (key, value) in [
            ("tag", SOURCE),
            ("HEAD", SOURCE),
            ("status", " M Cargo.lock"),
            ("log", "short"),
            ("diff", "src/alignment.rs"),
            ("Cargo.toml", &manifest.replace("0.9.0", "0.9.0-dev.0")),
            ("Cargo.lock", &lock.replace("0.9.0", "0.8.0")),
            ("Cargo.lock", &format!("{lock}\n{lock}")),
            ("lakefile.toml", &package.replace("0.9.0", "0.8.0")),
            ("lakefile.toml", &package.replace("verifyzimtohrli", "other")),
            ("CITATION.cff", ""),
            ("CITATION.cff", "date-released: 2026-02-30"),
            (
                ".github/workflows/extraction.yml",
                &workflow.replace("extraction/**", "extraction/*"),
            ),
        ] {
            assert_eq!(
                replay(key, value, vec![]),
                (
                    2,
                    format!("suite-tag BLOCKED 2 ref={REF} stage=tag wheel=UNMEASURED")
                ),
                "{key}"
            );
        }
        for (actual, code, status, stage) in [
            (REF, 2, "BLOCKED", "extraction.yml"),
            (SOURCE, 0, "PASS", "complete"),
        ] {
            let mut replies = suite();
            replies.extend(receipt(&EXTRACTION, 13, actual));
            assert_eq!(
                replay("", "", replies),
                (
                    code,
                    format!("suite-tag {status} {code} ref={REF} stage={stage} wheel=UNMEASURED")
                )
            );
        }
    }

    #[test]
    fn tag_metadata_and_cli_refusals() {
        let manifest = fs::read_to_string("Cargo.toml").unwrap();
        let lock = fs::read_to_string("Cargo.lock").unwrap();
        let lake = fs::read_to_string("lakefile.toml").unwrap();
        let project = packages(&manifest, "[package]").unwrap();
        check_versions(&manifest, &lock, &lake, project[0].1).unwrap();
        assert!(check_versions(&manifest, &lock, &lake.replace(project[0].1, "0.0.0"), project[0].1).is_err());
        check_date("date-released: '2000-02-29'").unwrap();
        check_date("date-released: \"2024-02-29\"").unwrap();
        assert!(check_date("date-released: 1900-02-29").is_err());
        assert!(check_date("date-released: 2024-03-01\ndate-released: 2024-03-01").is_err());
        for args in [
            vec![],
            vec!["--ref", "abc"],
            vec!["--ref", &REF.to_uppercase()],
            vec!["--ref", REF, "--run", "bad"],
            vec!["--ref", REF, "--cpu-replay", "dir", "wheel"],
        ] {
            assert!(parse(&args).is_err());
        }
        assert!(
            tag_source(
                &mut |_, _| panic!("unexpected command"),
                REF,
                "v0.9.0-dev.0"
            )
            .is_err()
        );
    }

    #[test]
    fn unreadable_evidence_blocks_the_current_stage() {
        for reply in [
            Ok((1, String::new())),
            Ok((0, "{".into())),
            Err(Read("TimeoutExpired")),
        ] {
            let mut reply = Some(reply);
            let result = cli(&["--ref", REF], &mut |_, _| reply.take().unwrap());
            assert_eq!(
                result,
                (
                    2,
                    format!("suite-ci BLOCKED 2 ref={REF} stage=ci.yml wheel=UNMEASURED")
                )
            );
        }
    }

    // Exercise the separate archive reader via its CLI. The real holdout checker
    // verifies the staged bytes against the independently pinned notice inventory.
    #[test]
    fn wheel_with_implicit_or_explicit_parents() {
        let prefix = "torchzimtohrli-0.9.0.dist-info";
        for explicit in [false, true] {
            let dir = support::Scratch::new();
            let archive = dir.0.join("torchzimtohrli-0.9.0-py3-none-any.whl");
            let inventory = dir.0.join("inventory.json");
            let mut list: Value =
                serde_json::from_str(include_str!("../rights/notices.json")).unwrap();
            list["destination"] = json!("wheel");
            let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
            let options = SimpleFileOptions::default();
            if explicit {
                zip.add_directory(format!("{prefix}/"), options).unwrap();
                zip.add_directory(format!("{prefix}/licenses/"), options)
                    .unwrap();
            }
            for entry in list["files"].as_array_mut().unwrap() {
                let file = entry["path"].as_str().unwrap();
                let member = format!("{prefix}/licenses/{file}");
                zip.start_file(&member, options).unwrap();
                zip.write_all(&fs::read(file).unwrap()).unwrap();
                entry["path"] = json!(member);
            }
            let reviewed = serde_json::to_vec(&list).unwrap();
            fs::write(&inventory, &reviewed).unwrap();
            let raw = zip.finish().unwrap().into_inner();
            let pin = format!("{:x}", Sha256::digest(&raw));
            fs::write(&archive, raw).unwrap();
            let result = Command::new("target/debug/check_permissions")
                .arg("target/debug/holdout")
                .arg(&archive)
                .arg(pin)
                .arg(&inventory)
                .arg(format!("{:x}", Sha256::digest(&reviewed)))
                .output()
                .unwrap();
            assert!(result.status.success(), "{result:?}");
            assert_eq!(result.stdout, b"Matched private wheel inventory\n");
        }
    }

    const RUN_ID: &str = "devbox-run-20261217T070000Z-abc123";

    fn devbox_pins() -> devbox_receipt::RepoPins {
        devbox_receipt::RepoPins::parse(
            include_str!("../rust-toolchain.toml"),
            include_str!("../lean-toolchain"),
            include_str!("../extraction.toml"),
            include_str!("../adapters/reference/pins.json"),
            include_str!("../.devbox/pinned-archives.json"),
        )
        .unwrap()
    }

    fn run_devbox_git(on_main: bool, program: &str, argv: &[&str]) -> Result<(i32, String)> {
        assert_eq!(program, "git", "devbox path must never invoke {program}");
        match argv {
            ["rev-parse", "--verify", "refs/remotes/origin/main^{commit}"] => Ok((0, REF.into())),
            ["merge-base", "--is-ancestor", REF, "refs/remotes/origin/main"] => {
                Ok((if on_main { 0 } else { 1 }, String::new()))
            }
            ["show", spec] => {
                let file = spec.strip_prefix(&format!("{REF}:")).unwrap();
                let text = match file {
                    "rust-toolchain.toml" => include_str!("../rust-toolchain.toml"),
                    "lean-toolchain" => include_str!("../lean-toolchain"),
                    "extraction.toml" => include_str!("../extraction.toml"),
                    "adapters/reference/pins.json" => include_str!("../adapters/reference/pins.json"),
                    ".devbox/pinned-archives.json" => include_str!("../.devbox/pinned-archives.json"),
                    other => panic!("unexpected git show {other}"),
                };
                Ok((0, text.to_owned()))
            }
            _ => panic!("unexpected git call {argv:?}"),
        }
    }

    fn valid_devbox_receipt(commit: &str, pins: &devbox_receipt::RepoPins) -> Value {
        let steps: Vec<_> = devbox_receipt::REQUIRED_STEPS
            .iter()
            .enumerate()
            .map(|(i, &name)| {
                json!({
                    "duration_s": (i + 1) as f64 * 1.25,
                    "exit_code": 0,
                    "name": name,
                    "signal": Value::Null,
                    "status": "passed",
                })
            })
            .collect();
        json!({
            "commit": commit,
            "environment": {"arch": "x86_64", "os": "linux"},
            "extraction_pins": pins.extraction_pins_value(),
            "finished_utc": "2026-12-17T06:00:30Z",
            "inputs": pins.inputs_value(),
            "repository": REPO,
            "run_duration_s": 18.75,
            "run_id": RUN_ID,
            "sandbox": {
                "binary": "/opt/lean-check/bin/bwrap",
                "mode": devbox_receipt::SANDBOX_MODE,
                "sha256": "1".repeat(64),
            },
            "schema": devbox_receipt::SCHEMA,
            "setup_duration_s": 10.5,
            "started_utc": "2026-12-17T06:00:00Z",
            "steps": steps,
            "toolchains": {
                "cargo": format!("cargo {} (fixture)", pins.rust_channel),
                "lake": format!("Lake version 5.0.0 (Lean version {})", pins.lean_version),
                "lean": format!("Lean (version {}, x86_64-unknown-linux-gnu)", pins.lean_version),
                "rustc": format!("rustc {} (fixture)", pins.rust_channel),
            },
            "total_duration_s": 29.25,
            "verdict": "PASS",
        })
    }

    fn write_devbox_raw(dir: &Path, raw_json: &[u8]) -> String {
        let digest = format!("{:x}", Sha256::digest(raw_json));
        fs::write(dir.join(devbox_receipt::RECEIPT_FILE), raw_json).unwrap();
        fs::write(
            dir.join(devbox_receipt::SIDECAR_FILE),
            devbox_receipt::format_sidecar(&digest, devbox_receipt::RECEIPT_FILE),
        )
        .unwrap();
        digest
    }

    fn write_devbox_value(dir: &Path, value: &Value) -> String {
        let canonical = format!("{value}\n");
        write_devbox_raw(dir, canonical.as_bytes())
    }

    /// Save the record devbox would hold for the run that wrote the receipt in `dir`.
    fn write_run_record(dir: &Path, digest: &str) -> String {
        let raw = fs::read(dir.join(devbox_receipt::RECEIPT_FILE)).unwrap();
        let receipt: Value = serde_json::from_slice(&raw).unwrap();
        let text = |key: &str| receipt[key].as_str().unwrap();
        let expected = devbox_run::Expected {
            repository: REPO,
            commit: text("commit"),
            target: "release-verify",
            result_line: &format!(
                "release-verify: PASS 0 ref={} run_id={} sha256={digest} receipt=/out/release-verify.json",
                text("commit"),
                text("run_id")
            ),
            window: Some((text("started_utc"), text("finished_utc"))),
            server: text("run_id").strip_prefix("box:").and_then(|id| id.split(':').next()),
        };
        let path = devbox_run::fixture::write(dir, &expected, |_, _| ());
        path.to_str().unwrap().to_owned()
    }

    #[test]
    fn a_hand_written_receipt_needs_the_record_of_the_run_that_wrote_it() {
        let pins = devbox_pins();
        let verdict = |dir: &Path, digest: &str, record: Option<&str>| {
            let mut args = vec!["--devbox-receipt", dir.to_str().unwrap()];
            args.extend(["--devbox-receipt-sha256", digest, "--suite-only"]);
            args.extend(record.iter().flat_map(|path| ["--devbox-run-receipt", path]));
            invoke(&args, vec![], &mut |p, a| run_devbox_git(true, p, a))
        };
        let blocked = (
            2,
            format!("suite-devbox BLOCKED 2 ref={REF} stage=devbox-run-record wheel=UNMEASURED"),
        );

        let real = support::Scratch::new();
        let mut receipt = valid_devbox_receipt(REF, &pins);
        receipt["run_id"] = json!("box:devbox-vm-py-265dc17fcd8d:2026-12-17T06:00:00Z:42");
        let real_digest = write_devbox_value(&real.0, &receipt);
        let record = write_run_record(&real.0, &real_digest);

        // Planted mistake: nobody ran this receipt, and its author supplies its true digest.
        let forged = support::Scratch::new();
        receipt["setup_duration_s"] = json!(10.75);
        receipt["total_duration_s"] = json!(29.5);
        let digest = write_devbox_value(&forged.0, &receipt);
        let alone = devbox_receipt::verify_receipt(&forged.0, REF, &pins, &digest, None);
        assert_eq!(alone.verdict, devbox_receipt::Verdict::Pass, "{}", alone.detail);
        assert_eq!(verdict(&forged.0, &digest, None), blocked);
        // A real run's record does not cover it: that log reports another digest.
        assert_eq!(verdict(&forged.0, &digest, Some(&record)), blocked);

        assert_eq!(
            verdict(&real.0, &real_digest, Some(&record)),
            (
                0,
                format!("suite-devbox PASS 0 ref={REF} stage=unsigned-devbox-record wheel=UNMEASURED")
            )
        );
    }

    #[test]
    fn devbox_receipt_passes_suite_only_checks_main_and_stops_at_wheel_review_without_wheel() {
        let pins = devbox_pins();
        let tmp = support::Scratch::new();
        let dir = &tmp.0;
        let digest = write_devbox_value(dir, &valid_devbox_receipt(REF, &pins));
        let dir_str = dir.to_str().unwrap();
        let file_path = dir.join(devbox_receipt::RECEIPT_FILE);
        let file_str = file_path.to_str().unwrap();
        let record = write_run_record(dir, &digest);

        // Authoritative verification requires an externally supplied --devbox-receipt-sha256
        // (and --devbox-run-id when the receipt records an external run_id).
        for extra in [
            vec![
                "--devbox-receipt",
                dir_str,
                "--devbox-receipt-sha256",
                digest.as_str(),
                "--devbox-run-id",
                RUN_ID,
                "--devbox-run-receipt",
                record.as_str(),
                "--suite-only",
            ],
            vec![
                "--devbox-receipt",
                file_str,
                "--devbox-receipt-sha256",
                digest.as_str(),
                "--devbox-run-id",
                RUN_ID,
                "--devbox-run-receipt",
                record.as_str(),
                "--suite-only",
            ],
        ] {
            let result = invoke(&extra, vec![], &mut |p, a| run_devbox_git(true, p, a));
            assert_eq!(
                result,
                (
                    0,
                    format!("suite-devbox PASS 0 ref={REF} stage=unsigned-devbox-record wheel=UNMEASURED")
                )
            );
        }

        // Planted negative control: self-authentication without --devbox-receipt-sha256 fails closed.
        for self_auth in [
            vec!["--devbox-receipt", dir_str, "--suite-only"],
            vec!["--devbox-receipt", file_str, "--suite-only"],
            vec!["--devbox-receipt", dir_str],
            vec!["--devbox-receipt", dir_str, "--devbox-run-id", RUN_ID, "--suite-only"],
        ] {
            let result = invoke(&self_auth, vec![], &mut |_, _| {
                panic!("must reject missing --devbox-receipt-sha256 before running commands")
            });
            assert_eq!(result, (2, String::new()), "accepted {self_auth:?}");
        }

        // Planted negative control: external run_id without --devbox-run-id fails closed even with valid SHA-256.
        let missing_run_id = invoke(
            &[
                "--devbox-receipt",
                dir_str,
                "--devbox-receipt-sha256",
                digest.as_str(),
                "--suite-only",
            ],
            vec![],
            &mut |p, a| run_devbox_git(true, p, a),
        );
        assert_eq!(
            missing_run_id,
            (
                2,
                format!("suite-devbox BLOCKED 2 ref={REF} stage=devbox-receipt wheel=UNMEASURED")
            )
        );
        let checked_missing_run =
            devbox_receipt::verify_receipt(dir, REF, &pins, &digest, None);
        assert_eq!(checked_missing_run.verdict, devbox_receipt::Verdict::Blocked);
        assert!(
            checked_missing_run.detail.contains("--devbox-run-id"),
            "{}",
            checked_missing_run.detail
        );

        // A derived `box:...` run_id needs no --devbox-run-id, yet still needs --devbox-receipt-sha256.
        let box_tmp = support::Scratch::new();
        let mut box_receipt = valid_devbox_receipt(REF, &pins);
        box_receipt["run_id"] = json!("box:devbox-linux:2026-12-17T06:00:00Z:42");
        let box_digest = write_devbox_value(&box_tmp.0, &box_receipt);
        let box_dir_str = box_tmp.0.to_str().unwrap();
        let box_record = write_run_record(&box_tmp.0, &box_digest);
        assert_eq!(
            invoke(
                &[
                    "--devbox-receipt",
                    box_dir_str,
                    "--devbox-receipt-sha256",
                    box_digest.as_str(),
                    "--devbox-run-receipt",
                    box_record.as_str(),
                    "--suite-only",
                ],
                vec![],
                &mut |p, a| run_devbox_git(true, p, a),
            ),
            (
                0,
                format!("suite-devbox PASS 0 ref={REF} stage=unsigned-devbox-record wheel=UNMEASURED")
            )
        );
        assert_eq!(
            invoke(
                &["--devbox-receipt", box_dir_str, "--suite-only"],
                vec![],
                &mut |_, _| panic!("must reject missing --devbox-receipt-sha256"),
            ),
            (2, String::new())
        );

        // Structural validation reports STRUCTURE_ONLY, with an exit status no verdict uses.
        let structural = invoke(
            &["--devbox-receipt", dir_str, "--check-receipt-structure"],
            vec![],
            &mut |p, a| run_devbox_git(true, p, a),
        );
        assert_eq!(
            structural,
            (
                4,
                format!(
                    "receipt-structure STRUCTURE_ONLY 4 ref={REF} stage=structure-only wheel=UNMEASURED"
                )
            )
        );
        assert!(!structural.1.contains("PASS"), "{}", structural.1);

        // A commit not reachable on main fails closed with BLOCKED 2.
        let not_on_main = invoke(
            &[
                "--devbox-receipt",
                dir_str,
                "--devbox-receipt-sha256",
                digest.as_str(),
                "--devbox-run-id",
                RUN_ID,
                "--suite-only",
            ],
            vec![],
            &mut |p, a| run_devbox_git(false, p, a),
        );
        assert_eq!(
            not_on_main,
            (
                2,
                format!("suite-devbox BLOCKED 2 ref={REF} stage=devbox-receipt wheel=UNMEASURED")
            )
        );

        // Missing main ref fails closed with BLOCKED 2.
        let no_main = invoke(
            &[
                "--devbox-receipt",
                dir_str,
                "--devbox-receipt-sha256",
                digest.as_str(),
                "--devbox-run-id",
                RUN_ID,
                "--suite-only",
            ],
            vec![],
            &mut |p, _| {
                assert_eq!(p, "git");
                Ok((1, String::new()))
            },
        );
        assert_eq!(
            no_main,
            (
                2,
                format!("suite-devbox BLOCKED 2 ref={REF} stage=devbox-receipt wheel=UNMEASURED")
            )
        );

        // Without --suite-only, a valid devbox receipt still stops at exact-wheel qualification (wheel UNMEASURED).
        let handoff = invoke(
            &[
                "--devbox-receipt",
                dir_str,
                "--devbox-receipt-sha256",
                digest.as_str(),
                "--devbox-run-id",
                RUN_ID,
                "--devbox-run-receipt",
                record.as_str(),
            ],
            vec![],
            &mut |p, a| run_devbox_git(true, p, a),
        );
        assert_eq!(
            handoff,
            (
                2,
                format!("exact-wheel BLOCKED 2 ref={REF} stage=exact-wheel wheel=UNMEASURED")
            )
        );

        // --tag with --devbox-receipt checks the clean tag and main membership via git without gh.
        let workflow = fs::read_to_string(".github/workflows/extraction.yml").unwrap();
        let package = "name = \"verifyzimtohrli\"\nversion = \"0.9.1\"";
        let manifest = format!("[package]\n{package}");
        let lock = format!("[[package]]\n{package}");
        let tagged = invoke(
            &[
                "--devbox-receipt",
                dir_str,
                "--devbox-receipt-sha256",
                digest.as_str(),
                "--devbox-run-id",
                RUN_ID,
                "--devbox-run-receipt",
                record.as_str(),
                "--tag",
                "v0.9.1",
                "--suite-only",
            ],
            vec![],
            &mut |program, argv| {
                assert_eq!(program, "git");
                let text = match argv {
                    ["rev-parse", "--verify", "refs/tags/v0.9.1^{commit}"] => REF,
                    ["rev-parse", "--verify", "refs/remotes/origin/main^{commit}"] => REF,
                    ["merge-base", "--is-ancestor", REF, "refs/remotes/origin/main"] => "",
                    ["rev-parse", "HEAD"] => REF,
                    ["status", "--porcelain", "--untracked-files=normal"] => "",
                    ["show", spec] => match spec.strip_prefix(&format!("{REF}:")).unwrap() {
                        "Cargo.toml" => manifest.as_str(),
                        "Cargo.lock" => lock.as_str(),
                        "lakefile.toml" => package,
                        "CITATION.cff" => "date-released: 2026-12-17",
                        ".github/workflows/extraction.yml" => workflow.as_str(),
                        "rust-toolchain.toml" => include_str!("../rust-toolchain.toml"),
                        "lean-toolchain" => include_str!("../lean-toolchain"),
                        "extraction.toml" => include_str!("../extraction.toml"),
                        "adapters/reference/pins.json" => include_str!("../adapters/reference/pins.json"),
                        ".devbox/pinned-archives.json" => include_str!("../.devbox/pinned-archives.json"),
                        other => panic!("unexpected git show {other}"),
                    },
                    ["log", "--first-parent", "-1", "--format=%H", REF, "--", ..] => SOURCE,
                    ["diff", "--name-only", SOURCE, REF, "--", ..] => "",
                    _ => panic!("unexpected git call {argv:?}"),
                };
                Ok((0, text.to_owned()))
            },
        );
        assert_eq!(
            tagged,
            (
                0,
                format!("suite-tag PASS 0 ref={REF} stage=unsigned-devbox-record wheel=UNMEASURED")
            )
        );
    }

    #[test]
    fn local_main_never_replaces_a_missing_origin_main() {
        let tmp = support::Scratch::new();
        let digest = write_devbox_value(&tmp.0, &valid_devbox_receipt(REF, &devbox_pins()));
        let record = write_run_record(&tmp.0, &digest);
        let args = [
            "--devbox-run-receipt",
            record.as_str(),
            "--devbox-receipt",
            tmp.0.to_str().unwrap(),
            "--devbox-receipt-sha256",
            digest.as_str(),
            "--devbox-run-id",
            RUN_ID,
            "--suite-only",
        ];
        // Only local main exists, and it already holds the unmerged commit.
        let result = invoke(&args, vec![], &mut |program, argv| match argv {
            ["rev-parse", "--verify", "refs/remotes/origin/main^{commit}"] => {
                Ok((128, String::new()))
            }
            ["rev-parse", "--verify", "refs/heads/main^{commit}"] => Ok((0, REF.into())),
            ["merge-base", "--is-ancestor", REF, "refs/heads/main"] => Ok((0, String::new())),
            _ => run_devbox_git(true, program, argv),
        });
        assert_eq!(
            result,
            (
                2,
                format!("suite-devbox BLOCKED 2 ref={REF} stage=devbox-receipt wheel=UNMEASURED")
            )
        );
        // The same receipt passes once origin/main holds the commit.
        assert_eq!(invoke(&args, vec![], &mut |p, a| run_devbox_git(true, p, a)).0, 0);
    }

    #[test]
    fn devbox_receipt_wrong_commit_run_id_and_tampered_sha256_fail_closed() {
        let pins = devbox_pins();
        let tmp = support::Scratch::new();
        let dir = &tmp.0;
        let dir_str = dir.to_str().unwrap();

        // Wrong commit SHA fails closed even with a matching sidecar and external SHA-256.
        let wrong_commit_digest = write_devbox_value(dir, &valid_devbox_receipt(SOURCE, &pins));
        let checked =
            devbox_receipt::verify_receipt(dir, REF, &pins, &wrong_commit_digest, Some(RUN_ID));
        assert_eq!(checked.verdict, devbox_receipt::Verdict::Blocked);
        assert!(checked.detail.contains("does not match --ref"), "{}", checked.detail);
        assert_eq!(
            invoke(
                &[
                    "--devbox-receipt",
                    dir_str,
                    "--devbox-receipt-sha256",
                    wrong_commit_digest.as_str(),
                    "--devbox-run-id",
                    RUN_ID,
                    "--suite-only",
                ],
                vec![],
                &mut |p, a| run_devbox_git(true, p, a),
            ),
            (
                2,
                format!("suite-devbox BLOCKED 2 ref={REF} stage=devbox-receipt wheel=UNMEASURED")
            )
        );

        // Tampered JSON bytes without updating sidecar SHA-256 fails closed.
        let valid = valid_devbox_receipt(REF, &pins);
        let digest = write_devbox_value(dir, &valid);
        let tampered_json = format!("{valid}\n ").into_bytes();
        fs::write(dir.join(devbox_receipt::RECEIPT_FILE), tampered_json).unwrap();
        let checked = devbox_receipt::verify_receipt(dir, REF, &pins, &digest, Some(RUN_ID));
        assert_eq!(checked.verdict, devbox_receipt::Verdict::Blocked);
        assert!(checked.detail.contains("SHA-256 mismatch"), "{}", checked.detail);

        // Restore valid JSON and test external --devbox-receipt-sha256 and --devbox-run-id mismatch.
        write_devbox_value(dir, &valid);
        let wrong_pin = "f".repeat(64);
        assert_ne!(wrong_pin, digest);
        let checked = devbox_receipt::verify_receipt(dir, REF, &pins, &wrong_pin, Some(RUN_ID));
        assert_eq!(checked.verdict, devbox_receipt::Verdict::Blocked);
        assert!(
            checked.detail.contains("--devbox-receipt-sha256"),
            "{}",
            checked.detail
        );
        assert_eq!(
            invoke(
                &[
                    "--devbox-receipt",
                    dir_str,
                    "--devbox-receipt-sha256",
                    wrong_pin.as_str(),
                    "--devbox-run-id",
                    RUN_ID,
                    "--suite-only",
                ],
                vec![],
                &mut |p, a| run_devbox_git(true, p, a),
            )
            .0,
            2
        );
        let wrong_run =
            devbox_receipt::verify_receipt(dir, REF, &pins, &digest, Some("other-run"));
        assert_eq!(wrong_run.verdict, devbox_receipt::Verdict::Blocked);
        assert!(
            wrong_run.detail.contains("--devbox-run-id"),
            "{}",
            wrong_run.detail
        );
        assert_eq!(
            invoke(
                &[
                    "--devbox-receipt",
                    dir_str,
                    "--devbox-receipt-sha256",
                    digest.as_str(),
                    "--devbox-run-id",
                    "other-run",
                    "--suite-only",
                ],
                vec![],
                &mut |p, a| run_devbox_git(true, p, a),
            )
            .0,
            2
        );

        // Empty or whitespace run_id in receipt fails closed.
        for bad_run_id in ["", "run with space"] {
            let mut changed = valid.clone();
            changed["run_id"] = json!(bad_run_id);
            let bad_digest = write_devbox_value(dir, &changed);
            assert_eq!(
                devbox_receipt::verify_receipt(dir, REF, &pins, &bad_digest, None).verdict,
                devbox_receipt::Verdict::Blocked
            );
        }

        // Malformed sidecars and missing sidecar fail closed.
        write_devbox_value(dir, &valid);
        for bad_sidecar in [
            format!("{}  release-verify.json\n", "0".repeat(64)),
            format!("{digest}  other.json\n"),
            format!("{}  release-verify.json\n", digest.to_uppercase()),
            format!("{digest} release-verify.json\n"),
            format!("{digest}  release-verify.json\n{digest}  release-verify.json\n"),
        ] {
            fs::write(dir.join(devbox_receipt::SIDECAR_FILE), bad_sidecar).unwrap();
            assert_eq!(
                devbox_receipt::verify_receipt(dir, REF, &pins, &digest, Some(RUN_ID)).verdict,
                devbox_receipt::Verdict::Blocked
            );
        }
        fs::remove_file(dir.join(devbox_receipt::SIDECAR_FILE)).unwrap();
        assert_eq!(
            devbox_receipt::verify_receipt(dir, REF, &pins, &digest, Some(RUN_ID)).verdict,
            devbox_receipt::Verdict::Blocked
        );

        // Missing path and symlinked receipt path fail closed.
        assert_eq!(
            devbox_receipt::verify_receipt(&dir.join("missing"), REF, &pins, &digest, Some(RUN_ID))
                .verdict,
            devbox_receipt::Verdict::Blocked
        );
        write_devbox_value(dir, &valid);
        let link = dir.join("link.json");
        std::os::unix::fs::symlink(dir.join(devbox_receipt::RECEIPT_FILE), &link).unwrap();
        let checked = devbox_receipt::verify_receipt(&link, REF, &pins, &digest, Some(RUN_ID));
        assert_eq!(checked.verdict, devbox_receipt::Verdict::Blocked);
        assert!(checked.detail.contains("symlink"), "{}", checked.detail);
    }

    #[test]
    fn devbox_receipt_toolchain_extraction_input_and_sandbox_pins_fail_closed() {
        let pins = devbox_pins();
        let tmp = support::Scratch::new();
        let dir = &tmp.0;

        // Mismatched toolchain versions (including prefix spoofing) must fail closed.
        for (path, value) in [
            ("/toolchains/rustc", json!("rustc 0.0.0")),
            ("/toolchains/rustc", json!(format!("rustc {}0", pins.rust_channel))),
            ("/toolchains/cargo", json!("cargo 0.0.0")),
            ("/toolchains/lean", json!("Lean (version 3.0.0)")),
            ("/toolchains/lean", json!(format!("Lean (version {}0, linux)", pins.lean_version))),
            ("/toolchains/lake", json!("Lake version 5.0.0 (Lean version 3.0.0)")),
            ("/extraction_pins/aeneas_revision", json!(SOURCE)),
            ("/extraction_pins/charon_revision", json!(SOURCE)),
            ("/extraction_pins/mathlib_revision", json!(SOURCE)),
            ("/extraction_pins/aeneas_sha256", json!("0".repeat(64))),
            ("/inputs/lean_archive_sha256", json!("0".repeat(64))),
            ("/inputs/cff_schema_sha256", json!("0".repeat(64))),
            ("/inputs/jsonschema_cli_sha256", json!("0".repeat(64))),
            ("/inputs/reference_image", json!("docker.io/library/gcc:latest")),
            ("/inputs/reference_downloads_sha256/google", json!("0".repeat(64))),
            ("/sandbox/binary", json!("bwrap")),
            ("/sandbox/mode", json!("direct")),
            ("/sandbox/sha256", json!("not-a-digest")),
        ] {
            let mut changed = valid_devbox_receipt(REF, &pins);
            *changed.pointer_mut(path).unwrap() = value;
            let digest = write_devbox_value(dir, &changed);
            let checked = devbox_receipt::verify_receipt(dir, REF, &pins, &digest, Some(RUN_ID));
            assert_eq!(
                checked.verdict,
                devbox_receipt::Verdict::Blocked,
                "accepted mutated pin at {path}: {}",
                checked.detail
            );
        }
    }

    #[test]
    fn devbox_receipt_step_verdicts_signal_missing_duplicate_and_unknown_fail_closed() {
        let pins = devbox_pins();
        let tmp = support::Scratch::new();
        let dir = &tmp.0;
        let dir_str = dir.to_str().unwrap();

        // Failed step yields FAIL (exit 1), even if top-level verdict was tampered to PASS or later steps skipped.
        for (verdict, skip_after) in [("FAIL", false), ("PASS", false), ("FAIL", true)] {
            let mut receipt = valid_devbox_receipt(REF, &pins);
            receipt["verdict"] = json!(verdict);
            receipt["steps"][2]["status"] = json!("failed");
            receipt["steps"][2]["exit_code"] = json!(1);
            if skip_after {
                for idx in [3, 4] {
                    receipt["steps"][idx]["status"] = json!("skipped");
                    receipt["steps"][idx]["exit_code"] = Value::Null;
                    receipt["steps"][idx]["signal"] = Value::Null;
                    receipt["steps"][idx]["duration_s"] = json!(0.0);
                }
                receipt["run_duration_s"] = json!(7.5);
                receipt["total_duration_s"] = json!(18.0);
                receipt["finished_utc"] = json!("2026-12-17T06:00:18Z");
            }
            let digest = write_devbox_value(dir, &receipt);
            let result = invoke(
                &[
                    "--devbox-receipt",
                    dir_str,
                    "--devbox-receipt-sha256",
                    digest.as_str(),
                    "--devbox-run-id",
                    RUN_ID,
                    "--suite-only",
                ],
                vec![],
                &mut |p, a| run_devbox_git(true, p, a),
            );
            assert_eq!(
                result,
                (
                    1,
                    format!("suite-devbox FAIL 1 ref={REF} stage=devbox-receipt wheel=UNMEASURED")
                )
            );
        }

        // Signal-terminated step yields FAIL (exit 1) and preserves signal in detail.
        let mut signaled = valid_devbox_receipt(REF, &pins);
        signaled["verdict"] = json!("FAIL");
        signaled["steps"][1]["status"] = json!("failed");
        signaled["steps"][1]["exit_code"] = Value::Null;
        signaled["steps"][1]["signal"] = json!(9);
        let sig_digest = write_devbox_value(dir, &signaled);
        let sig_res = devbox_receipt::verify_receipt(dir, REF, &pins, &sig_digest, Some(RUN_ID));
        assert_eq!(sig_res.verdict, devbox_receipt::Verdict::Fail);
        assert!(sig_res.detail.contains("signal 9"), "{}", sig_res.detail);

        // Timed-out step yields FAIL (exit 1).
        let mut timed_out = valid_devbox_receipt(REF, &pins);
        timed_out["verdict"] = json!("FAIL");
        timed_out["steps"][3]["status"] = json!("timed_out");
        timed_out["steps"][3]["exit_code"] = Value::Null;
        let to_digest = write_devbox_value(dir, &timed_out);
        assert_eq!(
            devbox_receipt::verify_receipt(dir, REF, &pins, &to_digest, Some(RUN_ID)).verdict,
            devbox_receipt::Verdict::Fail
        );

        // Skipped, blocked, cancelled, and inconsistent exit_code/signal steps yield BLOCKED (exit 2).
        for (status, exit_code, signal) in [
            ("skipped", Value::Null, Value::Null),
            ("blocked", json!(2), Value::Null),
            ("cancelled", Value::Null, Value::Null),
            ("passed", json!(1), Value::Null),
            ("passed", json!(0), json!(9)),
            ("failed", json!(0), Value::Null),
            ("failed", json!(1), json!(9)),
            ("failed", Value::Null, Value::Null),
            ("failed", Value::Null, json!(0)),
        ] {
            let mut changed = valid_devbox_receipt(REF, &pins);
            changed["steps"][3]["status"] = json!(status);
            changed["steps"][3]["exit_code"] = exit_code;
            changed["steps"][3]["signal"] = signal;
            let digest = write_devbox_value(dir, &changed);
            assert_eq!(
                devbox_receipt::verify_receipt(dir, REF, &pins, &digest, Some(RUN_ID)).verdict,
                devbox_receipt::Verdict::Blocked,
                "status={status}"
            );
        }

        // Missing any one required step yields BLOCKED (exit 2).
        for idx in 0..devbox_receipt::REQUIRED_STEPS.len() {
            let mut missing = valid_devbox_receipt(REF, &pins);
            missing["steps"].as_array_mut().unwrap().remove(idx);
            let digest = write_devbox_value(dir, &missing);
            let checked = devbox_receipt::verify_receipt(dir, REF, &pins, &digest, Some(RUN_ID));
            assert_eq!(checked.verdict, devbox_receipt::Verdict::Blocked);
            assert!(
                checked.detail.contains("missing required step"),
                "{}",
                checked.detail
            );
        }

        // Duplicate step yields BLOCKED (exit 2).
        let mut duplicate = valid_devbox_receipt(REF, &pins);
        let first = duplicate["steps"][0].clone();
        duplicate["steps"].as_array_mut().unwrap().push(first);
        let dup_digest = write_devbox_value(dir, &duplicate);
        let checked = devbox_receipt::verify_receipt(dir, REF, &pins, &dup_digest, Some(RUN_ID));
        assert_eq!(checked.verdict, devbox_receipt::Verdict::Blocked);
        assert!(
            checked.detail.contains("duplicate devbox receipt step"),
            "{}",
            checked.detail
        );

        // Unknown extra step yields BLOCKED (exit 2).
        let mut unknown = valid_devbox_receipt(REF, &pins);
        unknown["steps"].as_array_mut().unwrap().push(json!({
            "duration_s": 0.1,
            "exit_code": 0,
            "name": "extra_step",
            "signal": Value::Null,
            "status": "passed",
        }));
        let unk_digest = write_devbox_value(dir, &unknown);
        let checked = devbox_receipt::verify_receipt(dir, REF, &pins, &unk_digest, Some(RUN_ID));
        assert_eq!(checked.verdict, devbox_receipt::Verdict::Blocked);
        assert!(
            checked.detail.contains("unexpected devbox receipt step"),
            "{}",
            checked.detail
        );

        // Top-level verdict FAIL yields FAIL even if all steps passed; BLOCKED yields BLOCKED.
        let mut fail_verdict = valid_devbox_receipt(REF, &pins);
        fail_verdict["verdict"] = json!("FAIL");
        let fail_digest = write_devbox_value(dir, &fail_verdict);
        assert_eq!(
            devbox_receipt::verify_receipt(dir, REF, &pins, &fail_digest, Some(RUN_ID)).verdict,
            devbox_receipt::Verdict::Fail
        );
        let mut blocked_verdict = valid_devbox_receipt(REF, &pins);
        blocked_verdict["verdict"] = json!("BLOCKED");
        let blk_digest = write_devbox_value(dir, &blocked_verdict);
        assert_eq!(
            devbox_receipt::verify_receipt(dir, REF, &pins, &blk_digest, Some(RUN_ID)).verdict,
            devbox_receipt::Verdict::Blocked
        );
    }

    #[test]
    fn devbox_receipt_step_order_and_timing_consistency_controls() {
        let pins = devbox_pins();
        let tmp = support::Scratch::new();
        let dir = &tmp.0;
        let dir_str = dir.to_str().unwrap();

        // 1. Planted negative controls: swapping any two required steps must fail closed (both authoritative and structural).
        for (a, b) in [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)] {
            let mut reordered = valid_devbox_receipt(REF, &pins);
            reordered["steps"].as_array_mut().unwrap().swap(a, b);
            let digest = write_devbox_value(dir, &reordered);
            let checked = devbox_receipt::verify_receipt(dir, REF, &pins, &digest, Some(RUN_ID));
            assert_eq!(
                checked.verdict,
                devbox_receipt::Verdict::Blocked,
                "accepted swapped steps ({a}, {b})"
            );
            assert!(
                checked.detail.contains("out of order"),
                "{}",
                checked.detail
            );
            let structural = devbox_receipt::check_receipt_structure(dir, REF, &pins, None, None);
            assert_eq!(structural.verdict, devbox_receipt::StructureVerdict::Blocked);
            assert!(
                structural.detail.contains("out of order"),
                "{}",
                structural.detail
            );
        }

        // build_receipt_value itself rejects out-of-order steps.
        let mut reversed_steps: Vec<_> = devbox_receipt::REQUIRED_STEPS
            .iter()
            .rev()
            .map(|&name| devbox_receipt::StepRecord {
                name,
                status: "passed",
                duration_s: 3.75,
                exit_code: Some(0),
                signal: None,
            })
            .collect();
        let bad_input = devbox_receipt::ReceiptInput {
            archive_receipt: None,
            commit: REF.into(),
            os: "linux".into(),
            arch: "x86_64".into(),
            run_id: RUN_ID.into(),
            sandbox: devbox_receipt::SandboxInfo {
                binary: "/opt/lean-check/bin/bwrap".into(),
                mode: devbox_receipt::SANDBOX_MODE.into(),
                sha256: "1".repeat(64),
            },
            toolchains: devbox_receipt::Toolchains {
                rustc: format!("rustc {} (fixture)", pins.rust_channel),
                cargo: format!("cargo {} (fixture)", pins.rust_channel),
                lean: format!("Lean (version {}, x86_64-unknown-linux-gnu)", pins.lean_version),
                lake: format!("Lake version 5.0.0 (Lean version {})", pins.lean_version),
            },
            pins: pins.clone(),
            started_utc: "2026-12-17T06:00:00Z".into(),
            finished_utc: "2026-12-17T06:00:30Z".into(),
            setup_duration_s: 10.5,
            run_duration_s: 18.75,
            total_duration_s: 29.25,
            verdict: "PASS",
            steps: std::mem::take(&mut reversed_steps),
        };
        assert!(devbox_receipt::build_receipt_value(&bad_input).is_err());

        // 2. Planted negative controls: contradictory durations fail closed.
        // 2a. total_duration_s != setup_duration_s + run_duration_s
        for bad_total in [29.75, 28.5] {
            let mut receipt = valid_devbox_receipt(REF, &pins);
            receipt["total_duration_s"] = json!(bad_total);
            let digest = write_devbox_value(dir, &receipt);
            let checked = devbox_receipt::verify_receipt(dir, REF, &pins, &digest, Some(RUN_ID));
            assert_eq!(checked.verdict, devbox_receipt::Verdict::Blocked);
            assert!(
                checked.detail.contains("contradicts setup_duration_s"),
                "{}",
                checked.detail
            );
        }

        // 2b. sum of step durations exceeds run_duration_s
        let mut under_run = valid_devbox_receipt(REF, &pins);
        under_run["run_duration_s"] = json!(18.0);
        under_run["total_duration_s"] = json!(28.5);
        under_run["finished_utc"] = json!("2026-12-17T06:00:29Z");
        let under_digest = write_devbox_value(dir, &under_run);
        let checked = devbox_receipt::verify_receipt(dir, REF, &pins, &under_digest, Some(RUN_ID));
        assert_eq!(checked.verdict, devbox_receipt::Verdict::Blocked);
        assert!(
            checked.detail.contains("exceeds run_duration_s"),
            "{}",
            checked.detail
        );

        // 2c. run_duration_s exceeds step sum beyond overhead budget
        let mut over_run = valid_devbox_receipt(REF, &pins);
        over_run["run_duration_s"] = json!(23.75);
        over_run["total_duration_s"] = json!(34.25);
        over_run["finished_utc"] = json!("2026-12-17T06:00:35Z");
        let over_digest = write_devbox_value(dir, &over_run);
        let checked = devbox_receipt::verify_receipt(dir, REF, &pins, &over_digest, Some(RUN_ID));
        assert_eq!(checked.verdict, devbox_receipt::Verdict::Blocked);
        assert!(
            checked.detail.contains("overhead budget"),
            "{}",
            checked.detail
        );

        // 2d. Wall-clock window much longer than total_duration_s (the original 5-minute vs 29.25s bug)
        let mut long_wall = valid_devbox_receipt(REF, &pins);
        long_wall["finished_utc"] = json!("2026-12-17T06:05:00Z");
        let long_digest = write_devbox_value(dir, &long_wall);
        let checked = devbox_receipt::verify_receipt(dir, REF, &pins, &long_digest, Some(RUN_ID));
        assert_eq!(checked.verdict, devbox_receipt::Verdict::Blocked);
        assert!(
            checked.detail.contains("wall-clock window"),
            "{}",
            checked.detail
        );

        // 2e. Wall-clock window shorter than total_duration_s
        let mut short_wall = valid_devbox_receipt(REF, &pins);
        short_wall["finished_utc"] = json!("2026-12-17T06:00:05Z");
        let short_digest = write_devbox_value(dir, &short_wall);
        let checked = devbox_receipt::verify_receipt(dir, REF, &pins, &short_digest, Some(RUN_ID));
        assert_eq!(checked.verdict, devbox_receipt::Verdict::Blocked);
        assert!(
            checked.detail.contains("wall-clock window"),
            "{}",
            checked.detail
        );

        // 2f. Skipped step with non-zero duration_s fails closed (even after a failed step).
        let mut bad_skip = valid_devbox_receipt(REF, &pins);
        bad_skip["verdict"] = json!("FAIL");
        bad_skip["steps"][2]["status"] = json!("failed");
        bad_skip["steps"][2]["exit_code"] = json!(1);
        bad_skip["steps"][3]["status"] = json!("skipped");
        bad_skip["steps"][3]["exit_code"] = Value::Null;
        bad_skip["steps"][3]["duration_s"] = json!(5.0);
        let skip_digest = write_devbox_value(dir, &bad_skip);
        let checked = devbox_receipt::verify_receipt(dir, REF, &pins, &skip_digest, Some(RUN_ID));
        assert_eq!(checked.verdict, devbox_receipt::Verdict::Blocked);
        assert!(
            checked.detail.contains("skipped step"),
            "{}",
            checked.detail
        );

        // 3. Direct verify_receipt with empty/non-hex external digest fails closed.
        let valid = valid_devbox_receipt(REF, &pins);
        write_devbox_value(dir, &valid);
        assert_eq!(
            devbox_receipt::verify_receipt(dir, REF, &pins, "", Some(RUN_ID)).verdict,
            devbox_receipt::Verdict::Blocked
        );
        // CLI structural validation fails closed on bad timings too.
        write_devbox_value(dir, &long_wall);
        assert_eq!(
            invoke(
                &["--devbox-receipt", dir_str, "--check-receipt-structure"],
                vec![],
                &mut |p, a| run_devbox_git(true, p, a),
            ),
            (
                2,
                format!(
                    "receipt-structure BLOCKED 2 ref={REF} stage=devbox-receipt-structure wheel=UNMEASURED"
                )
            )
        );
    }

    #[test]
    fn devbox_receipt_duplicate_json_keys_and_non_canonical_fail_closed() {
        let pins = devbox_pins();
        let tmp = support::Scratch::new();
        let dir = &tmp.0;
        let base = format!("{}\n", valid_devbox_receipt(REF, &pins));

        let commit_from = format!(r#""commit":"{REF}""#);
        let commit_to = format!(r#""commit":"{SOURCE}","commit":"{REF}""#);
        let rustc_from = format!(r#""rustc":"rustc {} (fixture)""#, pins.rust_channel);
        let rustc_to = format!(
            r#""rustc":"rustc 0.0.0","rustc":"rustc {} (fixture)""#,
            pins.rust_channel
        );
        for (from, to) in [
            (
                r#""verdict":"PASS""#,
                r#""verdict":"FAIL","verdict":"PASS""#,
            ),
            (commit_from.as_str(), commit_to.as_str()),
            (
                r#""status":"passed""#,
                r#""status":"failed","status":"passed""#,
            ),
            (
                r#""status":"passed""#,
                r#""\u0073tatus":"failed","status":"passed""#,
            ),
            (rustc_from.as_str(), rustc_to.as_str()),
        ] {
            let dup = base.replacen(from, to, 1);
            assert_ne!(dup, base);
            let digest = write_devbox_raw(dir, dup.as_bytes());
            let checked = devbox_receipt::verify_receipt(dir, REF, &pins, &digest, Some(RUN_ID));
            assert_eq!(checked.verdict, devbox_receipt::Verdict::Blocked);
            assert!(
                checked.detail.contains("duplicate JSON key"),
                "{}",
                checked.detail
            );
        }

        // Pretty-printed non-canonical JSON fails closed even with a matching sidecar and external SHA-256.
        let pretty = format!(
            "{}\n",
            serde_json::to_string_pretty(&valid_devbox_receipt(REF, &pins)).unwrap()
        );
        let pretty_digest = write_devbox_raw(dir, pretty.as_bytes());
        let checked = devbox_receipt::verify_receipt(dir, REF, &pins, &pretty_digest, Some(RUN_ID));
        assert_eq!(checked.verdict, devbox_receipt::Verdict::Blocked);
        assert!(checked.detail.contains("not canonical"), "{}", checked.detail);

        // Unknown top-level and step fields fail closed.
        let mut extra_top = valid_devbox_receipt(REF, &pins);
        extra_top["extra"] = json!(true);
        let extra_top_digest = write_devbox_value(dir, &extra_top);
        assert_eq!(
            devbox_receipt::verify_receipt(dir, REF, &pins, &extra_top_digest, Some(RUN_ID))
                .verdict,
            devbox_receipt::Verdict::Blocked
        );
        let mut extra_step = valid_devbox_receipt(REF, &pins);
        extra_step["steps"][0]["extra"] = json!(true);
        let extra_step_digest = write_devbox_value(dir, &extra_step);
        assert_eq!(
            devbox_receipt::verify_receipt(dir, REF, &pins, &extra_step_digest, Some(RUN_ID))
                .verdict,
            devbox_receipt::Verdict::Blocked
        );
    }

    #[test]
    fn devbox_receipt_non_finite_timings_and_environment_fail_closed() {
        assert!(devbox_receipt::valid_duration(0.0));
        assert!(devbox_receipt::valid_duration(1.25));
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0, -0.001] {
            assert!(!devbox_receipt::valid_duration(bad), "accepted {bad:?}");
        }

        let pins = devbox_pins();
        let tmp = support::Scratch::new();
        let dir = &tmp.0;
        let base = format!("{}\n", valid_devbox_receipt(REF, &pins));

        for bad_raw in [
            base.replacen(r#""duration_s":1.25"#, r#""duration_s":1e999"#, 1),
            base.replacen(r#""duration_s":1.25"#, r#""duration_s":-1e999"#, 1),
            base.replacen(r#""duration_s":1.25"#, r#""duration_s":NaN"#, 1),
            base.replacen(r#""duration_s":1.25"#, r#""duration_s":Infinity"#, 1),
            base.replacen(r#""duration_s":1.25"#, r#""duration_s":"NaN""#, 1),
            base.replacen(r#""duration_s":1.25"#, r#""duration_s":"Infinity""#, 1),
            base.replacen(r#""duration_s":1.25"#, r#""duration_s":null"#, 1),
            base.replacen(r#""duration_s":1.25"#, r#""duration_s":-0.5"#, 1),
            base.replacen(r#""duration_s":1.25"#, r#""duration_s":-0.0"#, 1),
            base.replacen(r#""setup_duration_s":10.5"#, r#""setup_duration_s":1e999"#, 1),
            base.replacen(r#""setup_duration_s":10.5"#, r#""setup_duration_s":-0.0"#, 1),
            base.replacen(r#""run_duration_s":18.75"#, r#""run_duration_s":1e999"#, 1),
            base.replacen(r#""run_duration_s":18.75"#, r#""run_duration_s":-1.0"#, 1),
            base.replacen(r#""total_duration_s":29.25"#, r#""total_duration_s":1e999"#, 1),
            base.replacen(r#""total_duration_s":29.25"#, r#""total_duration_s":-1.0"#, 1),
            base.replacen(r#""total_duration_s":29.25"#, r#""total_duration_s":-0.0"#, 1),
            base.replacen(
                r#""total_duration_s":29.25"#,
                r#""total_duration_s":"Infinity""#,
                1,
            ),
        ] {
            assert_ne!(bad_raw, base);
            let digest = write_devbox_raw(dir, bad_raw.as_bytes());
            assert_eq!(
                devbox_receipt::verify_receipt(dir, REF, &pins, &digest, Some(RUN_ID)).verdict,
                devbox_receipt::Verdict::Blocked,
                "accepted non-finite/negative timing: {bad_raw}"
            );
        }

        // Non-Linux OS, wrong schema, wrong repository, and invalid/inverted timestamps fail closed.
        for (path, value) in [
            ("/environment/os", json!("macos")),
            ("/schema", json!("devbox-release-verify-v2")),
            ("/repository", json!("turian/other")),
            ("/started_utc", json!("2026-02-30T00:00:00Z")),
            ("/finished_utc", json!("2026-12-17T05:59:59Z")),
            ("/toolchains/lean", json!("")),
        ] {
            let mut changed = valid_devbox_receipt(REF, &pins);
            *changed.pointer_mut(path).unwrap() = value;
            let digest = write_devbox_value(dir, &changed);
            assert_eq!(
                devbox_receipt::verify_receipt(dir, REF, &pins, &digest, Some(RUN_ID)).verdict,
                devbox_receipt::Verdict::Blocked,
                "{path}"
            );
        }
    }

    #[test]
    fn devbox_receipt_cli_flag_refusals() {
        let pin = "a".repeat(64);
        let upper = "A".repeat(64);
        for args in [
            vec!["--ref", REF, "--devbox-receipt", "dir"],
            vec!["--ref", REF, "--devbox-receipt", "dir", "--suite-only"],
            vec!["--ref", REF, "--devbox-receipt", "dir", "--run", "11"],
            vec!["--ref", REF, "--devbox-receipt-sha256", pin.as_str()],
            vec!["--ref", REF, "--devbox-run-id", RUN_ID],
            vec!["--ref", REF, "--check-receipt-structure"],
            vec![
                "--ref",
                REF,
                "--devbox-receipt",
                "dir",
                "--check-receipt-structure",
                "--suite-only",
            ],
            vec![
                "--ref",
                REF,
                "--devbox-receipt",
                "dir",
                "--check-receipt-structure",
                "--tag",
                "v0.9.3",
            ],
            vec![
                "--ref",
                REF,
                "--devbox-receipt",
                "dir",
                "--devbox-receipt-sha256",
                pin.as_str(),
                "--devbox-run-id",
                "bad id",
            ],
            vec![
                "--ref",
                REF,
                "--devbox-receipt",
                "dir",
                "--devbox-receipt-sha256",
                "short",
            ],
            vec![
                "--ref",
                REF,
                "--devbox-receipt",
                "dir",
                "--devbox-receipt-sha256",
                upper.as_str(),
            ],
        ] {
            assert!(parse(&args).is_err(), "{args:?}");
        }
    }
}
