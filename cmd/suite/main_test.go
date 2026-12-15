package main

import (
	"bytes"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"
)

// The two real hosted receipts for this revision have the same SHA and
// different workflow run IDs.
const (
	head       = "12b207d648d6f4922cb8f6a49d7333309b811c54"
	runCI      = "https://github.com/turian/verifyzimtohrli/actions/runs/49481529276"
	runNative  = "https://github.com/turian/verifyzimtohrli/actions/runs/49481529357"
	passCI     = "test-full: PASS 0 run=" + runCI + " sha=" + head + "\n"
	passNative = "test-full: PASS 0 run=" + runNative + " sha=" + head + "\n"
)

func clean() (string, error) { return head, nil }

func TestScopeAndResult(t *testing.T) {
	for _, tc := range []struct {
		target string
		lines  []string
		want   int
		label  string
	}{
		{"test", []string{passCI}, 0, "PASS"},
		{"verify", []string{passCI, passNative}, 0, "PASS"},
		{"verify", []string{"test-full: FAIL 1 run=" + runCI + " sha=" + head}, 1, "FAIL"},
		{"verify", []string{passCI, "test-full: BLOCKED 2 run=none sha=" + head}, 2, "BLOCKED"},
		{"verify", []string{passCI, "test-full: PENDING 3 run=" + runNative + " sha=" + head}, 3, "PENDING"},
	} {
		var got []string
		var out bytes.Buffer
		status := report(tc.target, clean, func(name string) (string, int) {
			got = append(got, name)
			line := tc.lines[len(got)-1]
			if len(got) == len(tc.lines) {
				return line, tc.want
			}
			return line, 0
		}, &out)
		want := []string{"ci", "Native references"}[:len(tc.lines)]
		summary := fmt.Sprintf("suite: %s %d target=%s sha=%s\n", tc.label, tc.want, tc.target, head)
		if status != tc.want || !slices.Equal(got, want) || !strings.HasSuffix(out.String(), summary) {
			t.Errorf("%s got %v exit %d, want %v exit %d and %q in %q", tc.target, got, status, want, tc.want, summary, out.String())
		}
		for _, line := range tc.lines {
			if !strings.Contains(out.String(), line) {
				t.Errorf("missing receipt %q in %q", line, out.String())
			}
		}
	}
}

func TestRejectUnboundReceipts(t *testing.T) {
	for _, tc := range []struct {
		name, output string
		status       int
	}{
		{"stale or unpushed", strings.Replace(passCI, head, "0992915da5ae4718c110406ebcc82ed353bb7b32", 1), 0},
		{"short SHA", strings.Replace(passCI, head, head[:10], 1), 0},
		{"missing", "", 0},
		{"wrong repository", strings.Replace(passCI, "verifyzimtohrli", "torchzimtohrli", 1), 0},
		{"no completed run", strings.Replace(passCI, runCI, "none", 1), 0},
		{"ambiguous", passCI + passNative, 0},
		{"wrong process exit", passCI, 1},
		{"wrong status", strings.Replace(passCI, "PASS", "FAIL", 1), 0},
		{"wrong code", strings.Replace(passCI, "PASS 0", "PASS 3", 1), 0},
		{"unknown exit", passCI, -1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var out bytes.Buffer
			status := report("test", clean, func(string) (string, int) { return tc.output, tc.status }, &out)
			if status != 2 || strings.Contains(out.String(), "PASS") || !strings.Contains(out.String(), "suite: BLOCKED 2") {
				t.Errorf("exit %d, output %q", status, out.String())
			}
		})
	}
}

func TestUnconfirmedSnapshotBlocks(t *testing.T) {
	var out bytes.Buffer
	read := func() (string, error) { return "", errors.New("dirty checkout") }
	if report("verify", read, func(string) (string, int) { t.Fatal("ran on dirty checkout"); return "", 0 }, &out) != 2 {
		t.Fatal("expected dirty checkout to block")
	}
	current := head
	if report("verify", func() (string, error) { return current, nil }, func(string) (string, int) {
		current = "after"
		return passCI, 0
	}, &out) != 2 || strings.Contains(out.String(), "PASS") {
		t.Fatal("expected a moved HEAD to block before printing the old receipt")
	}
}
