#!/usr/bin/env python3
"""Read the suite's exact-main CI receipts and identify the next release handoff."""
import argparse
import json
import re
import subprocess
import sys

REPO = "turian/verifyzimtohrli"
V20 = "https://github.com/turian/verifyzimtohrli/issues/9"
GATES = (
    ("ci.yml", "ci", "Offline Rust tests and Lean model", (
        "Run the checked-in fixtures without dependency downloads",
        "Replay the model and reject a weaker theorem in a clean sandbox",
    )),
    ("reference.yml", "Native references", "Native reference smoke", (
        "Build pinned references and replay offline",
        "Replay the independent synthetic corpus",
        "Check exact repeatability in fresh native processes",
    )),
)
CODES = {"PASS": 0, "FAIL": 1, "BLOCKED": 2, "PENDING": 3}


def gh(*args):
    result = subprocess.run(["gh", *args, "-R", REPO], check=True,
                            capture_output=True, text=True, timeout=30)
    return json.loads(result.stdout)


def hosted_gate(ref, gate, selected_id=None):
    workflow, name, job_name, steps = gate
    rows = gh("run", "list", "--branch", "main", "--event", "push", "--commit", ref,
              "--workflow", workflow, "--limit", "1", "--json", "databaseId")
    if not rows:
        return "BLOCKED", f"missing main push run for {workflow}"
    run_id = rows[0]["databaseId"]
    if selected_id is not None and run_id != selected_id:
        return "BLOCKED", f"expected --run {run_id} for {workflow} at {ref}"
    run = gh("run", "view", str(run_id), "--json",
             "headSha,event,headBranch,workflowName,status,conclusion,jobs,url,attempt")
    link = f"{run['url']}/attempts/{run['attempt']}"
    if (run["headSha"], run["event"], run["headBranch"], run["workflowName"]) != (ref, "push", "main", name):
        return "BLOCKED", f"wrong revision, event, branch or workflow at {link}"
    if run["status"] != "completed":
        return "PENDING", link
    if run["conclusion"] in {"failure", "timed_out"}:
        return "FAIL", link
    jobs = [job for job in run["jobs"] if job["name"] == job_name]
    if run["conclusion"] != "success" or len(jobs) != 1 or jobs[0]["conclusion"] != "success":
        return "BLOCKED", f"incomplete {job_name} at {link}"
    completed = {step["name"] for step in jobs[0]["steps"] if step["conclusion"] == "success"}
    if missing := set(steps) - completed:
        return "BLOCKED", f"missing successful steps {sorted(missing)} at {link}"
    return "PASS", link


def check(ref, run_id, suite_only):
    states = []
    for gate in GATES:
        verdict, evidence = hosted_gate(ref, gate, run_id if gate == GATES[0] else None)
        print(f"{gate[0]} {verdict} {evidence}")
        states.append(verdict)
    for status in ("FAIL", "BLOCKED", "PENDING"):
        if status in states:
            return status
    if suite_only:
        return "PASS"
    print(f"Exact-wheel V20 BLOCKED. The suite has no installed-wheel qualification receipt reader. Resume at {V20}")
    return "BLOCKED"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", required=True, help="full merged verifier commit")
    parser.add_argument("--run", type=int, help="pin the main ci.yml push run ID")
    parser.add_argument("--suite-only", action="store_true", help="report shared correctness CI only")
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", args.ref):
        parser.error("--ref requires a full lowercase commit SHA")
    try:
        status = check(args.ref, args.run, args.suite_only)
    except (OSError, subprocess.SubprocessError, KeyError, ValueError, TypeError) as exc:
        status = "BLOCKED"
        print(f"Cannot read the hosted evidence ({type(exc).__name__}).", file=sys.stderr)
    scope = "suite-ci" if args.suite_only else "exact-wheel"
    print(f"{scope} {status} {CODES[status]} ref={args.ref}")
    sys.exit(CODES[status])
