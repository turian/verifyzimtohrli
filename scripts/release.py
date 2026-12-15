#!/usr/bin/env python3
"""Read the suite's exact-main CI receipts and identify the next release handoff."""
import argparse
from datetime import date
import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
REPO = "turian/verifyzimtohrli"
V20 = "https://github.com/turian/verifyzimtohrli/issues/9"
GATES = (
    ("ci.yml", "ci", "Offline Rust tests and Lean model", (
        "Run the checked-in fixtures without dependency downloads",
        "Replay the model and reject a weaker theorem in a clean sandbox",
    )),
    ("reference.yml", "Native references", "Native reference smoke", (
        "Check the software citation and update policy",
        "Build pinned references and replay offline",
        "Replay the independent synthetic corpus",
        "Check exact repeatability in fresh native processes",
    )),
)
EXTRACTION = ("extraction.yml", "Rust alignment step extraction",
              "Check the extracted Rust step and its mutation in Lean", (
                  "Regenerate the step and check the refinement and controls",
              ))
CODES = {"PASS": 0, "FAIL": 1, "BLOCKED": 2, "PENDING": 3}


def gh(*args):
    repo = [] if args[0] == "api" else ["-R", REPO]
    result = subprocess.run(["gh", *args, *repo], check=True,
                            capture_output=True, text=True, timeout=30)
    return json.loads(result.stdout)


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True,
                          text=True, timeout=30).stdout.strip()


class TagError(Exception):
    pass


def extraction_inputs(workflow):
    # Support the literal files and directory subtrees in this workflow only.
    paths = re.search(r"^    paths: &inputs\n((?:      - .+\n)+)"
                      r"  push:\n    branches: \[main\]\n    paths: \*inputs$", workflow, re.M)
    if not paths:
        raise TagError("unrecognized extraction filter")
    entries = [line.removeprefix("      - ") for line in paths[1].splitlines()]
    if any(not re.fullmatch(r"[\w./-]+(?:/\*\*)?", entry) for entry in entries):
        raise TagError("unrecognized extraction path")
    return [entry.removesuffix("/**") for entry in entries]


def tag_source(ref, tag):
    """Read committed metadata and find the last main change to the proof inputs."""
    if not re.fullmatch(r"v?[0-9]+\.[0-9]+\.[0-9]+", tag):
        raise TagError("expected a stable version tag")
    if (git("rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}") != ref
            or git("rev-parse", "HEAD") != ref or git("status", "--porcelain", "--untracked-files=normal")):
        raise TagError("expected a clean checkout of the named tag")
    version = tag.removeprefix("v")
    project = tomllib.loads(git("show", f"{ref}:Cargo.toml"))["package"]
    lock = tomllib.loads(git("show", f"{ref}:Cargo.lock"))["package"]
    if (project["name"] != "verifyzimtohrli" or project["version"] != version
            or [p["version"] for p in lock if p["name"] == project["name"]] != [version]):
        raise TagError("suite and lockfile must match the tag")
    # The native job checks CFF schema, version and regenerated README citation.
    cff = git("show", f"{ref}:CITATION.cff")
    days = re.findall(r"""^date-released: (["']?)([0-9]{4}-[0-9]{2}-[0-9]{2})\1$""", cff, re.M)
    if len(days) != 1:
        raise TagError("expected a release date in CITATION.cff")
    try:
        date.fromisoformat(days[0][1])
    except ValueError:
        raise TagError("invalid release date in CITATION.cff") from None
    paths = extraction_inputs(git("show", f"{ref}:.github/workflows/extraction.yml"))
    source = git("log", "--first-parent", "-1", "--format=%H", ref, "--", *paths)
    if not re.fullmatch("[0-9a-f]{40}", source) or git("diff", "--name-only", source, ref, "--", *paths):
        raise TagError("cannot establish matching extraction inputs")
    return source


def hosted_gate(ref, gate, selected_id=None):
    workflow, name, job_name, steps = gate
    rows = gh("run", "list", "--branch", "main", "--event", "push", "--commit", ref,
              "--workflow", workflow, "--limit", "1", "--json", "databaseId,attempt")
    if rows == []:
        if selected_id is None and gh("api", f"repos/{REPO}/git/ref/heads/main")["object"]["sha"] == ref:
            return "PENDING", f"waiting for GitHub to create the main push run for {workflow}"
        return "BLOCKED", f"missing main push run for {workflow}"
    run_id = rows[0]["databaseId"]
    if type(run_id) is not int or run_id <= 0:
        return "BLOCKED", f"invalid run ID for {workflow}"
    if selected_id is not None and run_id != selected_id:
        return "BLOCKED", f"expected --run {run_id} for {workflow}"
    attempt = rows[0]["attempt"]
    if type(attempt) is not int or attempt <= 0:
        return "BLOCKED", f"invalid attempt for {workflow}"
    run = gh("run", "view", str(run_id), "--attempt", str(attempt), "--json",
             "databaseId,headSha,event,headBranch,workflowName,status,conclusion,jobs,url,attempt")
    url = f"https://github.com/{REPO}/actions/runs/{run_id}"
    link = f"{url}/attempts/{attempt}"
    if (type(run["databaseId"]) is not int or run["databaseId"] != run_id
            or type(run["attempt"]) is not int or run["attempt"] != attempt
            or run["url"] not in (url, link)):
        return "BLOCKED", f"inconsistent run identity for {workflow}"
    if (run["headSha"], run["event"], run["headBranch"], run["workflowName"]) != (ref, "push", "main", name):
        return "BLOCKED", f"wrong revision, event, branch or workflow at {link}"
    if run["status"] in {"queued", "in_progress", "requested", "waiting", "pending"}:
        return "PENDING", link
    if run["status"] != "completed":
        return "BLOCKED", f"unknown run status at {link}"
    if run["conclusion"] != "success":
        verdict = "FAIL" if run["conclusion"] in {"failure", "timed_out"} else "BLOCKED"
        return verdict, f"run concluded {run['conclusion']} at {link}"
    jobs = [job for job in run["jobs"] if job["name"] == job_name]
    if (len(jobs) == 1 and jobs[0]["status"] == "completed"
            and jobs[0]["conclusion"] in {"failure", "timed_out"}):
        return "FAIL", f"{job_name} concluded {jobs[0]['conclusion']} at {link}"
    if (len(jobs) != 1
            or (jobs[0]["status"], jobs[0]["conclusion"]) != ("completed", "success")):
        return "BLOCKED", f"incomplete {job_name} at {link}"
    for step_name in steps:
        matches = [(s["status"], s["conclusion"]) for s in jobs[0]["steps"] if s["name"] == step_name]
        if matches in ([("completed", "failure")], [("completed", "timed_out")]):
            return "FAIL", f"failed step {step_name!r} at {link}"
        if matches != [("completed", "success")]:
            return "BLOCKED", f"expected one successful step {step_name!r} at {link}"
    return "PASS", link


def cpu_controls(ref, directory, wheel, digest):
    if git("rev-parse", "HEAD") != ref:
        return "BLOCKED"
    result = subprocess.run([ROOT / "target/debug/controls", "check-replay", directory,
                             ref, wheel, digest], capture_output=True, timeout=30)
    if result.returncode not in (0, 1):
        return "BLOCKED"
    evidence = json.loads(result.stdout)
    expected = {"verifier": ref, "wheel_sha256": wheel, "receipt_sha256": digest,
                "cpu_controls": "FAIL" if result.returncode else "MATCH",
                "qualification": "UNMEASURED", "benchmark_pairs": 0}
    if not isinstance(evidence, dict) or not expected.items() <= evidence.items():
        return "BLOCKED"
    return evidence["cpu_controls"]


def check(ref, run_id, suite_only, tag=None, cpu_replay=None):
    # Follow make verify in order. No suite result is a wheel measurement.
    stage = "tag"
    try:
        gates = [(ref, gate) for gate in GATES]
        if tag is not None:
            source = tag_source(ref, tag)
            print(f"tag={tag} ref={ref} extraction={source}")
            gates.append((source, EXTRACTION))
        for source, gate in gates:
            stage = gate[0]
            verdict, evidence = hosted_gate(source, gate, run_id if gate == GATES[0] else None)
            print(f"{stage} {verdict} {evidence} ref={source}")
            if verdict != "PASS":
                return verdict, stage
        if cpu_replay:
            stage = "V20-CPU-controls"
            result = cpu_controls(ref, *cpu_replay)
            print(f"Installed CPU controls {result} benchmark_pairs=0")
            if result != "MATCH":
                return result, stage
            print(f"Both-device ODAQ, CUDA controls and other release evidence remain outstanding. {V20}")
            return "BLOCKED", "V20-qualification"
    except TagError as exc:
        print(f"Tag replay blocked. {exc}", file=sys.stderr)
        return "BLOCKED", stage
    except (OSError, subprocess.SubprocessError, KeyError, ValueError, TypeError, IndexError) as exc:
        print(f"Cannot read {stage} evidence ({type(exc).__name__}).", file=sys.stderr)
        return "BLOCKED", stage
    if suite_only:
        return "PASS", "complete"
    print(f"Exact-wheel V20 BLOCKED. Missing installed-wheel evidence. Resume at {V20}")
    return "BLOCKED", "V20"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", required=True, help="full merged verifier commit")
    parser.add_argument("--run", type=int, help="pin the main ci.yml push run ID")
    parser.add_argument("--tag", help="also replay the clean local suite tag and its applicable extraction")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--cpu-replay", nargs=3, metavar=("DIR", "WHEEL_SHA256", "REPLAY_SHA256"),
                       help="recount independently pinned installed CPU controls only")
    scope.add_argument("--suite-only", action="store_true", help="report shared correctness CI only")
    args = parser.parse_args(argv)
    if not re.fullmatch("[0-9a-f]{40}", args.ref):
        parser.error("--ref requires a full lowercase commit SHA")
    status, stage = check(args.ref, args.run, args.suite_only, args.tag, args.cpu_replay)
    scope = "exact-wheel" if stage.startswith("V20") else "suite-tag" if args.tag is not None else "suite-ci"
    print(f"{scope} {status} {CODES[status]} ref={args.ref} stage={stage} wheel=UNMEASURED")
    return CODES[status]


if __name__ == "__main__":
    sys.exit(main())
