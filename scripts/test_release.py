import unittest
from unittest.mock import patch

import release


class ReleaseTest(unittest.TestCase):
    def test_suite_ci_is_not_wheel_qualification(self):
        with patch("release.hosted_gate", return_value=("PASS", "receipt")), patch("builtins.print"):
            self.assertEqual(release.check("a" * 40, 11, True), "PASS")
            self.assertEqual(release.check("a" * 40, 11, False), "BLOCKED")

    def test_exact_run_and_executed_steps(self):
        gate = release.GATES[0]
        sha = "a" * 40
        steps = [{"name": s, "conclusion": "success"} for s in gate[3]]
        run = dict(headSha=sha, event="push", headBranch="main", workflowName="ci",
                   status="completed", conclusion="success", url="https://example.org/run",
                   attempt=1, jobs=[dict(name=gate[2], conclusion="success", steps=steps)])

        def verdict(**changes):
            with patch("release.gh", side_effect=[[{"databaseId": 11}], {**run, **changes}]):
                return release.hosted_gate(sha, gate, 11)[0]

        self.assertEqual(verdict(), "PASS")
        self.assertEqual(verdict(headSha="b" * 40), "BLOCKED")
        self.assertEqual(verdict(status="queued"), "PENDING")
        self.assertEqual(verdict(conclusion="failure"), "FAIL")
        self.assertEqual(verdict(jobs=[]), "BLOCKED")
        steps[0]["conclusion"] = "skipped"
        self.assertEqual(verdict(), "BLOCKED")
        with patch("release.gh", return_value=[{"databaseId": 11}]):
            self.assertEqual(release.hosted_gate(sha, gate, 12)[0], "BLOCKED")
