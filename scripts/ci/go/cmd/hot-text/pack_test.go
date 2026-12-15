package main

import (
	"sort"
	"strings"
	"testing"
)

// packTestUnits are a and b (run by profile 0), c (run by profile 1), and d,
// a whole window in size (run by profile 1), which fits with none of them.
func packTestUnits() []packUnit {
	return []packUnit{
		{name: "a", size: 100, runs: []uint64{1}},
		{name: "b", size: 100, runs: []uint64{1}},
		{name: "c", size: 100, runs: []uint64{2}},
		{name: "d", size: windowBytes, runs: []uint64{2}},
	}
}

func TestClusterWindowsJoinsUnitsThatShareProfiles(t *testing.T) {
	units := packTestUnits()
	var got []string
	for _, c := range clusterWindows(units) {
		var names []string
		for _, m := range c.members {
			names = append(names, units[m].name)
		}
		sort.Strings(names)
		got = append(got, strings.Join(names, ","))
	}
	sort.Strings(got)
	if want := "a,b c d"; strings.Join(got, " ") != want {
		t.Errorf("clusters = %v, want %s", got, want)
	}
}

func TestEmitPackedStartsEachClusterInItsWindow(t *testing.T) {
	units := packTestUnits()
	clusters := clusterWindows(units)
	arrangeClusters(units, clusters)
	text, starts := emitPacked(units, clusters, 2)
	want := []uint64{0, 100, 200, windowBytes}
	for i := range units {
		if starts[i] != want[i] {
			t.Errorf("%s starts at %d, want %d", units[i].name, starts[i], want[i])
		}
	}
	if n := strings.Count(text, "ALIGN(65536)"); n != 2 {
		t.Errorf("ALIGN lines = %d, want 2:\n%s", n, text)
	}
}

func TestWindowsPerProfileCountsEachWindowOnce(t *testing.T) {
	units := packTestUnits()
	starts := []uint64{0, 100, 200, windowBytes}
	if got := windowsPerProfile(units, starts, 2); got != 1.5 {
		t.Errorf("windows per profile = %v, want 1.5", got)
	}
}

func TestPaddedSizeAlignsAndNeverEmpties(t *testing.T) {
	for in, want := range map[uint64]uint64{0: 16, 1: 16, 16: 16, 17: 32} {
		if got := paddedSize(in); got != want {
			t.Errorf("paddedSize(%d) = %d, want %d", in, got, want)
		}
	}
}

func TestRunBitsets(t *testing.T) {
	if got := runCount([]uint64{1, 3}); got != 3 {
		t.Errorf("runCount = %d, want 3", got)
	}
	if !inRun([]uint64{0, 1}, 64) || inRun([]uint64{0, 1}, 0) {
		t.Errorf("inRun did not read the second word")
	}
}
