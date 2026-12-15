// Command suite reports the GitHub-hosted checks for this clean checkout.
package main

import (
	"fmt"
	"io"
	"os"
	"os/exec"
	"regexp"
	"strconv"
	"strings"
)

const help = `make test    Wait for the offline Rust, Go and Lean checks on GitHub.
make verify  Wait for those checks and the two native reference smoke tests.
make check   Alias for verify.
make deploy  Unsupported. We have no deployment path.

Use a clean PR or main checkout with bakery and GitHub read access.
We report the existing runs for HEAD. We do not build locally or qualify a wheel.
Read the final suite receipt for PASS 0, FAIL 1, BLOCKED 2 or PENDING 3.
Make maps any failed recipe to exit 2.`

const blocked = 2

var labels = [...]string{"PASS", "FAIL", "BLOCKED", "PENDING"}

func main() {
	if len(os.Args) != 2 {
		fmt.Fprintln(os.Stderr, help)
		os.Exit(blocked)
	}
	switch os.Args[1] {
	case "help":
		fmt.Println(help)
	case "deploy":
		fmt.Fprintln(os.Stderr, "BLOCKED this project has no deployment path")
		os.Exit(blocked)
	case "test", "verify":
		os.Exit(report(os.Args[1], cleanHead, wait, os.Stdout))
	default:
		fmt.Fprintln(os.Stderr, help)
		os.Exit(blocked)
	}
}

func cleanHead() (string, error) {
	status, err := exec.Command("git", "status", "--porcelain", "--untracked-files=normal").Output()
	if err != nil {
		return "", fmt.Errorf("git status failed: %w", err)
	}
	if len(status) != 0 {
		return "", fmt.Errorf("remote checks cannot cover local changes")
	}
	head, err := exec.Command("git", "rev-parse", "--verify", "HEAD").Output()
	if err != nil {
		return "", fmt.Errorf("cannot identify HEAD: %w", err)
	}
	return strings.TrimSpace(string(head)), nil
}

func wait(workflow string) (string, int) {
	cmd := exec.Command("bakery", "ci-wait", "-workflow", workflow)
	cmd.Stderr = os.Stderr
	output, err := cmd.Output()
	if err != nil {
		if result, ok := err.(*exec.ExitError); ok {
			return string(output), result.ExitCode()
		}
		fmt.Fprintln(os.Stderr, "BLOCKED cannot read GitHub checks:", err)
		return "", blocked
	}
	return string(output), 0
}

// Accept one complete bakery receipt. A completed run must have a GitHub URL.
// An absent workflow or a wait with no run yet may return run=none.
var receipt = regexp.MustCompile(`^test-full: (PASS|FAIL|BLOCKED|PENDING) ([0-3]) run=(none|https://github\.com/turian/verifyzimtohrli/actions/runs/[1-9][0-9]*) sha=([0-9a-f]{40})\n?$`)

func validate(output string, status int, head string) error {
	m := receipt.FindStringSubmatch(output)
	if m == nil || status < 0 || status >= len(labels) || m[1] != labels[status] ||
		m[2] != strconv.Itoa(status) || (status < blocked && m[3] == "none") {
		return fmt.Errorf("missing or inconsistent bakery receipt (exit %d)", status)
	}
	if m[4] != head {
		return fmt.Errorf("bakery checked %s instead of HEAD %s", m[4], head)
	}
	return nil
}

func report(target string, snapshot func() (string, error), run func(string) (string, int), out io.Writer) (code int) {
	head, err := snapshot()
	if err != nil {
		fmt.Fprintln(os.Stderr, "BLOCKED", err)
		fmt.Fprintf(out, "suite: BLOCKED 2 target=%s sha=none\n", target)
		return blocked
	}
	// go run and make each collapse process exit codes. Preserve the suite
	// result on stdout even when an earlier workflow passed.
	code = blocked
	defer func() {
		fmt.Fprintf(out, "suite: %s %d target=%s sha=%s\n", labels[code], code, target, head)
	}()
	workflows := []string{"ci"}
	if target == "verify" {
		workflows = append(workflows, "Native references")
	}
	for _, workflow := range workflows {
		fmt.Fprintf(out, "Checking %q at %s\n", workflow, head)
		output, status := run(workflow)
		if err := validate(output, status, head); err != nil {
			fmt.Fprintln(os.Stderr, "BLOCKED", err)
			return blocked
		}
		if current, err := snapshot(); err != nil || current != head {
			fmt.Fprintln(os.Stderr, "BLOCKED cannot confirm the same clean checkout after waiting")
			return blocked
		}
		fmt.Fprintln(out, strings.TrimSuffix(output, "\n"))
		if status != 0 {
			return status
		}
	}
	return 0
}
