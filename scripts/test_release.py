from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from subprocess import CompletedProcess
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import check_permissions
import release


REF = "a" * 40


def receipt(gate, run_id, ref=REF):
    def success(name):
        return dict(name=name, status="completed", conclusion="success")

    job = dict(**success(gate[2]), steps=[success(step) for step in gate[3]])
    return [{"databaseId": run_id, "attempt": 1}], dict(
        databaseId=run_id, headSha=ref, event="push", headBranch="main", workflowName=gate[1],
        status="completed", conclusion="success", attempt=1, jobs=[job],
        url=f"https://github.com/{release.REPO}/actions/runs/{run_id}")


class ReleaseTest(unittest.TestCase):
    def cli(self, responses, *args):
        output = StringIO()
        with patch("release.gh", side_effect=responses), redirect_stdout(output), redirect_stderr(output):
            code = release.main(["--ref", REF, *args])
        return code, output.getvalue().splitlines()[-1]

    def test_status_codes_and_first_unfinished_stage(self):
        core, native = (receipt(gate, i) for i, gate in enumerate(release.GATES, 11))
        for args, expected, scope in [
            (["--suite-only"], 0, "suite-ci PASS 0"),
            ([], 2, "exact-wheel BLOCKED 2"),
        ]:
            code, line = self.cli([*core, *native], "--run", "11", *args)
            self.assertEqual(code, expected)
            self.assertTrue(line.startswith(scope + " "))
            self.assertIn("wheel=UNMEASURED", line)
        for replies, expected, verdict, stage in [
            ([core[0]], 2, "BLOCKED", "ci.yml"),  # native ID pinned as the core
            ([*core, native[0], dict(native[1], conclusion="failure")], 1, "FAIL", "reference.yml"),
            ([core[0], dict(core[1], status="queued")], 3, "PENDING", "ci.yml"),
            ([[], {"object": {"sha": REF}}], 3, "PENDING", "ci.yml"),
            ([[], {"object": {"sha": "b" * 40}}], 2, "BLOCKED", "ci.yml"),
        ]:
            args = ["--run", "12"] if len(replies) == 1 else []
            code, line = self.cli(replies, *args)
            self.assertEqual(code, expected)
            self.assertEqual(line, f"suite-ci {verdict} {expected} ref={REF} stage={stage} wheel=UNMEASURED")

    def test_cpu_controls_cannot_qualify_a_wheel(self):
        replies = [r for i, gate in enumerate(release.GATES, 11) for r in receipt(gate, i)]
        wheel, digest = "b" * 64, "c" * 64
        args = ["--cpu-replay", "private", wheel, digest]
        good = dict(verifier=REF, wheel_sha256=wheel, receipt_sha256=digest,
                    cpu_controls="MATCH", qualification="UNMEASURED", benchmark_pairs=0)
        for status, change, expected, stage in [
            (0, {}, 2, "qualification"),
            (1, dict(cpu_controls="FAIL"), 1, "CPU-controls"),
            (0, dict(wheel_sha256=digest), 2, "CPU-controls"),
            (0, dict(qualification="PASS"), 2, "CPU-controls"),
            (2, {}, 2, "CPU-controls"),
        ]:
            reply = CompletedProcess([], status, json.dumps(good | change))
            with self.subTest(change=change), patch("release.git", return_value=REF), \
                    patch("release.subprocess.run", return_value=reply) as run:
                code, line = self.cli(replies, *args)
                self.assertEqual(run.call_args.args[0][1:], ["check-replay", "private", REF, wheel, digest])
                self.assertEqual(code, expected)
                self.assertIn(f"stage=V20-{stage} wheel=UNMEASURED", line)
        with self.assertRaises(SystemExit):
            self.cli([], "--suite-only", *args)

    def test_run_pin_only_applies_to_core_before_run_creation(self):
        core = receipt(release.GATES[0], 11)
        missing = [[], {"object": {"sha": REF}}]
        for replies, expected, verdict, stage in [
            (missing, 2, "BLOCKED", "ci.yml"),
            ([*core, *missing], 3, "PENDING", "reference.yml"),
        ]:
            with self.subTest(stage=stage):
                code, line = self.cli(replies, "--run", "11")
                self.assertEqual(code, expected)
                self.assertEqual(line, f"suite-ci {verdict} {expected} ref={REF} stage={stage} wheel=UNMEASURED")

    def test_rerun_evidence(self):
        gate = release.GATES[0]
        rows, run = receipt(gate, 11)
        rows[0]["attempt"] = run["attempt"] = 2
        link = run["url"] + "/attempts/2"
        job, = run["jobs"]
        for changes, expected in [
            ({}, "PASS"), (dict(url=link), "PASS"),
            (dict(attempt=1), "BLOCKED"), (dict(url=run["url"] + "/attempts/1"), "BLOCKED"),
            (dict(event="workflow_dispatch"), "BLOCKED"),
            (dict(conclusion="cancelled", jobs=[dict(job, conclusion="failure")]), "BLOCKED"),
            (dict(status="in_progress", conclusion=""), "PENDING"),
        ]:
            with self.subTest(changes=changes), patch("release.gh", side_effect=[rows, {**run, **changes}]) as gh:
                verdict, evidence = release.hosted_gate(REF, gate, 11)
                self.assertEqual(gh.call_args.args[:5], ("run", "view", "11", "--attempt", "2"))
                self.assertEqual(verdict, expected)
                if verdict in ("PASS", "PENDING"):
                    self.assertEqual(evidence, link)

    def test_wheel_with_implicit_or_explicit_parents(self):
        parent = "torchzimtohrli-0.9.0.dist-info/"
        member = parent + "licenses/LICENSE"
        for directories in ([], [parent, parent + "licenses/"]):
            with self.subTest(directories=directories), TemporaryDirectory() as root:
                archive = BytesIO()
                with ZipFile(archive, "w") as wheel:
                    for directory in directories:
                        wheel.writestr(directory, b"")
                    wheel.writestr(member, b"notice")
                check_permissions.stage(archive, "wheel", [member], Path(root))
                self.assertEqual((Path(root) / member).read_bytes(), b"notice")

    def test_run_job_and_step_mutations(self):
        gate = release.GATES[0]
        rows, run = receipt(gate, 11)
        job, = run["jobs"]
        steps = job["steps"]

        def verdict(**changes):
            with patch("release.gh", side_effect=[rows, {**run, **changes}]):
                return release.hosted_gate(REF, gate, 11)[0]

        for changes in (
            dict(headSha="b" * 40), dict(event="pull_request"), dict(headBranch="other"),
            dict(workflowName="Native references"), dict(databaseId=12), dict(attempt=0),
            dict(url=run["url"] + "2"), dict(conclusion="cancelled"), dict(status="unknown"),
            dict(jobs=[]), dict(jobs=[job, job]), dict(jobs=[dict(job, conclusion="cancelled")]),
            dict(jobs=[dict(job, steps=[*steps, steps[0]])]),
            dict(jobs=[dict(job, steps=[steps[0], dict(steps[1], conclusion="skipped")])]),
        ):
            with self.subTest(changes=changes):
                self.assertEqual(verdict(**changes), "BLOCKED")
        for conclusion in ("failure", "timed_out"):
            self.assertEqual(verdict(jobs=[dict(job, conclusion=conclusion)]), "FAIL")
        self.assertEqual(verdict(), "PASS")

    def test_receipt_readers_track_the_hosted_names(self):
        rust = (release.ROOT / "src/bin/suite.rs").read_text().split("#[cfg(test)]")[0]
        names = ", ".join(f'"{gate[1]}"' for gate in release.GATES)
        self.assertIn(f"for workflow in [{names}]", rust)
        self.assertIn(f'-workflow "{release.EXTRACTION[1]}"', (release.ROOT / "Makefile").read_text())
        self.assertIn('["PASS", "FAIL", "BLOCKED", "PENDING"]', rust)
        for _, name, job, steps in release.GATES:
            # Match each list to its own job, so swapping the two lists fails.
            gate = rust.split(f'"{name}" => (', 1)[1].split("],", 1)[0]
            self.assertEqual([line.strip().strip('",') for line in gate.splitlines()
                              if line.strip().startswith('"')], [job, *steps])
        for workflow, name, job, steps in (*release.GATES, release.EXTRACTION):
            lines = (release.ROOT / ".github/workflows" / workflow).read_text().splitlines()
            self.assertIn("name: " + name, lines)
            self.assertIn("    name: " + job, lines)
            for step in steps:
                self.assertIn("      - name: " + step, lines)

    def test_citation_rejection_and_restored_receipt(self):
        core = receipt(release.GATES[0], 11)
        rows, native = receipt(release.GATES[1], 12)
        job, = native["jobs"]
        citation, *others = job["steps"]
        self.assertEqual(citation["name"], "Check the software citation and update policy")
        for changed, verdict, expected in [
            ([], "BLOCKED", 2), ([citation, citation], "BLOCKED", 2),
            ([dict(citation, conclusion="cancelled")], "BLOCKED", 2),
            ([dict(citation, conclusion="skipped")], "BLOCKED", 2),
            ([dict(citation, conclusion="failure")], "FAIL", 1),
            ([dict(citation, conclusion="timed_out")], "FAIL", 1),
            ([citation], "PASS", 0),
        ]:
            run = dict(native, jobs=[dict(job, steps=changed + others)])
            code, line = self.cli([*core, rows, run], "--suite-only")
            stage = "reference.yml" if expected else "complete"
            self.assertEqual(code, expected)
            self.assertEqual(line, f"suite-ci {verdict} {expected} ref={REF} stage={stage} wheel=UNMEASURED")

    def test_release_tag_and_prior_extraction(self):
        source = "b" * 40
        workflow = (release.ROOT / ".github/workflows/extraction.yml").read_text()
        paths = release.extraction_inputs(workflow)
        self.assertIn("extraction", paths)
        self.assertIn("src/alignment_step.rs", paths)
        package = 'name = "verifyzimtohrli"\nversion = "0.9.0"'
        files = {
            "Cargo.toml": "[package]\n" + package,
            "Cargo.lock": "[[package]]\n" + package,
            "CITATION.cff": "date-released: 2026-12-15",
            ".github/workflows/extraction.yml": workflow,
        }
        outputs = {"tag": REF, "HEAD": REF, "status": "", "log": source, "diff": ""}

        def read(command, *args):
            if command == "rev-parse":
                if args == ("HEAD",):
                    return outputs["HEAD"]
                self.assertEqual(args, ("--verify", "refs/tags/v0.9.0^{commit}"))
                return outputs["tag"]
            if command == "show":
                return files[args[0].removeprefix(REF + ":")]
            if command == "log":
                self.assertEqual(args, ("--first-parent", "-1", "--format=%H", REF, "--", *paths))
            if command == "diff":
                self.assertEqual(args, ("--name-only", source, REF, "--", *paths))
            return outputs[command]

        responses = [*receipt(release.GATES[0], 11), *receipt(release.GATES[1], 12)]
        tag = ["--tag", "v0.9.0", "--suite-only"]
        with patch("release.git", side_effect=read):
            for key, value in [
                ("tag", source), ("HEAD", source), ("status", " M Cargo.lock"), ("diff", "src/alignment.rs"),
                ("Cargo.toml", files["Cargo.toml"].replace("0.9.0", "0.9.0-dev.0")),
                ("Cargo.lock", files["Cargo.lock"].replace("0.9.0", "0.8.0")),
                ("CITATION.cff", ""), ("CITATION.cff", "date-released: 2026-02-30"),
                (".github/workflows/extraction.yml", workflow.replace("extraction/**", "extraction/*")),
            ]:
                with self.subTest(key=key), patch.dict(files if key in files else outputs, {key: value}):
                    code, line = self.cli([], *tag)
                    self.assertEqual(code, 2)
                    self.assertEqual(line, f"suite-tag BLOCKED 2 ref={REF} stage=tag wheel=UNMEASURED")
            for actual, expected in [(REF, 2), (source, 0)]:
                code, line = self.cli([*responses, *receipt(release.EXTRACTION, 13, actual)], *tag)
                self.assertEqual(code, expected)
                self.assertIn("suite-tag", line)


if __name__ == "__main__":
    unittest.main()
