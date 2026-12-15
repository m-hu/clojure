package main

import "testing"

func TestPackClustersLeavesBulkUnitsLast(t *testing.T) {
	units := []packUnit{
		{name: "a", size: 100, runs: []uint64{1}},
		{name: "bulk", size: 20000, runs: []uint64{1}},
		{name: "b", size: 100, runs: []uint64{1}},
	}
	clusters := packClusters(units, 1000)
	if len(clusters) != 2 {
		t.Fatalf("clusters = %d, want 2", len(clusters))
	}
	last := clusters[len(clusters)-1]
	if len(last.members) != 1 || units[last.members[0]].name != "bulk" {
		t.Errorf("last cluster = %v, want the bulk unit alone", last.members)
	}
	if first := clusters[0]; len(first.members) != 2 {
		t.Errorf("first cluster = %v, want a and b together", first.members)
	}
}
