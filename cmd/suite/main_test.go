package main

import (
	"errors"
	"slices"
	"testing"
)

func TestScopeAndResult(t *testing.T) {
	for _, tc := range []struct {
		target  string
		results []int
		want    int
	}{
		{"test", []int{0}, 0},
		{"verify", []int{0, 0}, 0},
		{"verify", []int{1}, 1},
		{"verify", []int{0, 2}, 2},
		{"verify", []int{0, 3}, 3},
	} {
		var got []string
		status := report(tc.target, func() (string, error) { return "abc", nil }, func(name string) int {
			got = append(got, name)
			return tc.results[len(got)-1]
		})
		want := []string{"ci", "Native references"}[:len(tc.results)]
		if status != tc.want || !slices.Equal(got, want) {
			t.Errorf("%s %v got %v exit %d, want %v exit %d", tc.target, tc.results, got, status, want, tc.want)
		}
	}
}

func TestUnconfirmedSnapshotBlocks(t *testing.T) {
	read := func() (string, error) { return "", errors.New("dirty checkout") }
	if report("verify", read, func(string) int { t.Fatal("ran on dirty checkout"); return 0 }) != 2 {
		t.Fatal("expected dirty checkout to block")
	}
	head := "before"
	if report("verify", func() (string, error) { return head, nil }, func(string) int { head = "after"; return 0 }) != 2 {
		t.Fatal("expected moved HEAD to block")
	}
}
