// Command suite reports the GitHub-hosted checks for this clean checkout.
package main

import (
	"fmt"
	"os"
	"os/exec"
	"strings"
)

const help = `make test    Wait for the offline Rust, Go and Lean checks on GitHub.
make verify  Wait for those checks and the two native reference smoke tests.
make check   Alias for verify.
make deploy  Unsupported. We have no deployment path.

Use a clean PR or main checkout with bakery and GitHub read access.
We report the existing runs for HEAD. We do not build locally or qualify a wheel.`

func main() {
	if len(os.Args) != 2 {
		fmt.Fprintln(os.Stderr, help)
		os.Exit(2)
	}
	switch os.Args[1] {
	case "help":
		fmt.Println(help)
	case "deploy":
		fmt.Fprintln(os.Stderr, "BLOCKED this project has no deployment path")
		os.Exit(2)
	case "test", "verify":
		os.Exit(report(os.Args[1], cleanHead, wait))
	default:
		fmt.Fprintln(os.Stderr, help)
		os.Exit(2)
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

func wait(workflow string) int {
	cmd := exec.Command("bakery", "ci-wait", "-workflow", workflow)
	cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
	if err := cmd.Run(); err != nil {
		if result, ok := err.(*exec.ExitError); ok && result.ExitCode() >= 1 && result.ExitCode() <= 3 {
			return result.ExitCode()
		}
		fmt.Fprintln(os.Stderr, "BLOCKED cannot read GitHub checks:", err)
		return 2
	}
	return 0
}

func report(target string, snapshot func() (string, error), run func(string) int) int {
	head, err := snapshot()
	if err != nil {
		fmt.Fprintln(os.Stderr, "BLOCKED", err)
		return 2
	}
	workflows := []string{"ci"}
	if target == "verify" {
		workflows = append(workflows, "Native references")
	}
	for _, workflow := range workflows {
		fmt.Printf("Checking %q at %s\n", workflow, head)
		if status := run(workflow); status != 0 {
			return status
		}
		if current, err := snapshot(); err != nil || current != head {
			fmt.Fprintln(os.Stderr, "BLOCKED cannot confirm the same clean checkout after waiting")
			return 2
		}
	}
	return 0
}
