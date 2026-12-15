package main

import (
	"fmt"
	"math/bits"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

// windowBytes is the text window the kernel maps for one fault: the 64 KiB,
// 64 KiB-aligned block around the faulting page. A run's peak RSS grows by
// one window for each window that holds code it executes.
const windowBytes = 65536

// codeAlign is the alignment of each function in .text (16 bytes on x86-64).
const codeAlign = 16

// packUnit is one function of the order: its section name, its padded code
// size, and the profiles that execute it (a bitset over the profile indexes).
type packUnit struct {
	name string
	size uint64
	runs []uint64
}

// packCluster is a set of units placed together in one window. members index
// the units, size is their padded code size, and runs is the union of their
// profiles. best is the live cluster that fits a window with this one and
// shares the most profiles (bestAff of them); best is -1 when none does.
type packCluster struct {
	members []int
	size    uint64
	runs    []uint64
	alive   bool
	best    int
	bestAff int
}

// bulkBytes is the unit size above which a unit is left out of the clusters
// (see packClusters) in the bulk variant of the order.
const bulkBytes = windowBytes / 4

// packOrder writes the window-packed order of the profiles' functions to out.
// A unit is a section glob, as in the profile-count order (an exact symbol
// name does not match the linked section: LLVM suffixes and hashes differ).
// Units bigger than bulk (when bulk > 0) follow the clusters.
func packOrder(bin string, profiles []string, out string, bulk uint64) error {
	sizes, err := exactSizes(bin)
	if err != nil {
		return err
	}
	base := filepath.Base(bin)
	profileNames := make([][]string, len(profiles))
	present := map[string]bool{}
	for p, path := range profiles {
		executed, err := executedFunctions(path, base)
		if err != nil {
			return fmt.Errorf("read profile %s: %w", path, err)
		}
		seen := map[string]bool{}
		for _, name := range executed {
			if !symbolName.MatchString(name) || strings.HasPrefix(name, "0x") || seen[name] {
				continue
			}
			seen[name] = true
			present[name] = true
			profileNames[p] = append(profileNames[p], name)
		}
		sort.Strings(profileNames[p])
	}
	all := make([]string, 0, len(present))
	for name := range present {
		all = append(all, name)
	}
	sort.Strings(all)
	words := len(profiles)/64 + 1
	units := make([]packUnit, len(all))
	index := make(map[string]int, len(all))
	missing := 0
	for i, name := range all {
		index[name] = i
		if sizes[name] == 0 {
			missing++
		}
		units[i] = packUnit{name: name, size: paddedSize(sizes[name]), runs: make([]uint64, words)}
	}
	for p, names := range profileNames {
		word := p / 64
		bit := uint64(1) << uint(p%64)
		for _, name := range names {
			units[index[name]].runs[word] |= bit
		}
	}
	clusters := packClusters(units, bulk)
	text, starts := emitPacked(units, clusters, len(profiles))
	if err := os.WriteFile(out, []byte(text), 0o644); err != nil {
		return err
	}
	var span uint64
	for i, u := range units {
		if end := starts[i] + u.size; end > span {
			span = end
		}
	}
	spanKB := span / 1024
	windows := windowsPerProfile(units, starts, len(profiles))
	fmt.Printf("packed order: %d functions in %d clusters, %d KB span, %d not in the binary; windows per profile %.1f\n",
		len(units), len(clusters), spanKB, missing, windows)
	return nil
}

// exactSizes maps each defined function's exact symbol name to its code size,
// from the binary's symbol table.
func exactSizes(binary string) (map[string]uint64, error) {
	out := map[string]uint64{}
	cmd := exec.CommandContext(commandContext, "nm", "-S", "--defined-only", binary)
	data, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("nm -S --defined-only %s: %w", binary, err)
	}
	for _, line := range strings.Split(string(data), "\n") {
		fields := strings.Fields(line)
		if len(fields) != 4 || len(fields[2]) != 1 || !strings.ContainsRune("tTwW", rune(fields[2][0])) {
			continue
		}
		n, err := strconv.ParseUint(fields[1], 16, 64)
		if err != nil {
			continue
		}
		out[fields[3]] += n
	}
	return out, nil
}

// clusterWindows joins units into clusters that each fit one window. Each
// step joins the two clusters that the most profiles run together, provided
// the join still fits a window: a profile that runs both then touches one
// window instead of two. A cluster is never split across windows.
func clusterWindows(units []packUnit) []*packCluster {
	clusters := make([]*packCluster, len(units))
	for i, u := range units {
		c := &packCluster{}
		c.members = []int{i}
		c.size = u.size
		c.runs = append([]uint64(nil), u.runs...)
		c.alive = true
		c.best = -1
		clusters[i] = c
	}
	for i := range clusters {
		recomputeBest(clusters, i)
	}
	for {
		pick := -1
		for i, c := range clusters {
			if c.alive && c.bestAff > 0 && (pick < 0 || c.bestAff > clusters[pick].bestAff) {
				pick = i
			}
		}
		if pick < 0 {
			return liveClusters(clusters)
		}
		a, b := pick, clusters[pick].best
		if a > b {
			a, b = b, a
		}
		joinClusters(clusters, a, b)
		for k, c := range clusters {
			switch {
			case !c.alive || k == a:
			case c.best == a || c.best == b:
				recomputeBest(clusters, k)
			case fitsWindow(clusters[a], c):
				if aff := sharedRuns(clusters[a].runs, c.runs); aff > c.bestAff || (aff > 0 && aff == c.bestAff && a < c.best) {
					c.best, c.bestAff = a, aff
				}
			}
		}
		recomputeBest(clusters, a)
	}
}

// packClusters clusters the units and orders the clusters for the linker. Units
// bigger than bulk (when bulk > 0) are not clustered: they follow the others,
// hottest first, one to a cluster.
func packClusters(units []packUnit, bulk uint64) []*packCluster {
	var small, big []int
	for i, u := range units {
		if bulk > 0 && u.size > bulk {
			big = append(big, i)
		} else {
			small = append(small, i)
		}
	}
	sub := make([]packUnit, len(small))
	for j, i := range small {
		sub[j] = units[i]
	}
	clusters := clusterWindows(sub)
	for _, c := range clusters {
		for j, m := range c.members {
			c.members[j] = small[m]
		}
	}
	arrangeClusters(units, clusters)
	bigClusters := make([]*packCluster, 0, len(big))
	for _, i := range big {
		bigClusters = append(bigClusters, &packCluster{
			members: []int{i},
			size:    units[i].size,
			runs:    append([]uint64(nil), units[i].runs...),
			alive:   true,
			best:    -1,
		})
	}
	arrangeClusters(units, bigClusters)
	return append(clusters, bigClusters...)
}

// liveClusters returns the clusters still alive after clustering.
func liveClusters(clusters []*packCluster) []*packCluster {
	var live []*packCluster
	for _, c := range clusters {
		if c.alive {
			live = append(live, c)
		}
	}
	return live
}

// joinClusters merges cluster b into cluster a, which keeps the union of the
// two profile sets; b is left dead.
func joinClusters(clusters []*packCluster, a, b int) {
	ca, cb := clusters[a], clusters[b]
	ca.members = append(ca.members, cb.members...)
	ca.size += cb.size
	for w := range ca.runs {
		ca.runs[w] |= cb.runs[w]
	}
	cb.alive = false
	cb.members = nil
}

// recomputeBest sets the best partner of cluster i: the live cluster that
// fits a window with it and shares the most profiles, the lowest index on a
// tie.
func recomputeBest(clusters []*packCluster, i int) {
	c := clusters[i]
	c.best, c.bestAff = -1, 0
	if !c.alive {
		return
	}
	for k, o := range clusters {
		if k == i || !o.alive || !fitsWindow(c, o) {
			continue
		}
		if aff := sharedRuns(c.runs, o.runs); aff > c.bestAff {
			c.best, c.bestAff = k, aff
		}
	}
}

// fitsWindow reports whether two clusters fit one window together.
func fitsWindow(a, b *packCluster) bool {
	return a.size+b.size <= windowBytes
}

// sharedRuns counts the profiles that both bitsets hold.
func sharedRuns(a, b []uint64) int {
	n := 0
	for i := range a {
		both := a[i] & b[i]
		n += bits.OnesCount64(both)
	}
	return n
}

// runCount counts the profiles that a bitset holds.
func runCount(runs []uint64) int {
	n := 0
	for _, w := range runs {
		n += bits.OnesCount64(w)
	}
	return n
}

// inRun reports whether profile p is in the bitset.
func inRun(runs []uint64, p int) bool {
	word := p / 64
	bit := uint64(1) << uint(p%64)
	return runs[word]&bit != 0
}

// paddedSize is a function's code size rounded up to the code alignment; an
// empty function still takes one alignment unit.
func paddedSize(size uint64) uint64 {
	pad := size % codeAlign
	if pad != 0 {
		size += codeAlign - pad
	}
	if size == 0 {
		size = codeAlign
	}
	return size
}

// unitHotter orders units by the profiles that run them, then by name.
func unitHotter(units []packUnit, i, j int) bool {
	hi, hj := runCount(units[i].runs), runCount(units[j].runs)
	if hi != hj {
		return hi > hj
	}
	return units[i].name < units[j].name
}

// arrangeClusters puts each cluster's members hottest first, and the clusters
// in order of the profiles that run them (then by their first member).
func arrangeClusters(units []packUnit, clusters []*packCluster) {
	for _, c := range clusters {
		members := c.members
		sort.Slice(members, func(i, j int) bool {
			return unitHotter(units, members[i], members[j])
		})
	}
	sort.Slice(clusters, func(i, j int) bool {
		hi, hj := runCount(clusters[i].runs), runCount(clusters[j].runs)
		if hi != hj {
			return hi > hj
		}
		return unitHotter(units, clusters[i].members[0], clusters[j].members[0])
	})
}

// emitPacked writes the linker script that lays the clusters out in order,
// and returns it with each unit's byte offset from the first window. A
// cluster that does not fit in the rest of its window starts the next one.
func emitPacked(units []packUnit, clusters []*packCluster, profiles int) (string, []uint64) {
	var b strings.Builder
	fmt.Fprintf(&b, "/* Generated by hot-text regen-run: %d functions in %d windows from %d profiles.\n",
		len(units), len(clusters), profiles)
	b.WriteString("   Each cluster starts a 64 KiB window. Do not edit. */\n")
	b.WriteString("SECTIONS\n{\n  .text.hot :\n  {\n")
	starts := make([]uint64, len(units))
	var cursor uint64
	for i, c := range clusters {
		pos := cursor % windowBytes
		if i == 0 || pos+c.size > windowBytes {
			b.WriteString("    . = ALIGN(65536);\n")
			if pos != 0 {
				cursor += windowBytes - pos
			}
		}
		for _, m := range c.members {
			fmt.Fprintf(&b, "    *(.text*.%s)\n", units[m].name)
			starts[m] = cursor
			cursor += units[m].size
		}
	}
	b.WriteString("  }\n}\nINSERT BEFORE .text;\n")
	return b.String(), starts
}

// windowsPerProfile is the average number of windows that a profile's
// functions touch at the given byte offsets. A window counts once, however
// many of its functions the profile runs.
func windowsPerProfile(units []packUnit, starts []uint64, profiles int) float64 {
	if profiles == 0 {
		return 0
	}
	total := 0
	for p := 0; p < profiles; p++ {
		touched := map[uint64]bool{}
		for i, u := range units {
			if !inRun(u.runs, p) {
				continue
			}
			first := starts[i] / windowBytes
			last := starts[i] + u.size - 1
			last /= windowBytes
			for w := first; w <= last; w++ {
				touched[w] = true
			}
		}
		total += len(touched)
	}
	return float64(total) / float64(profiles)
}
