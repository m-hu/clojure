#!/usr/bin/env python3
"""Probe v13: master (M), the PR head (P) and the PR head with the plain run fast path (PF).

Usage: python3 -I analyze_v13.py OUT_DIR
Inputs written by run.sh: build-times.txt, sections-{M,P,PF}.txt, rss.tsv,
outputs.tsv (group, name, pair, status), smaps-{M,P,PF}-{1,2,3}.txt and
cg/{label}-probe-{name}.cg (callgrind; the summary line gives instructions).
"""
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

out = Path(sys.argv[1])
LABELS = ("M", "P", "PF")
KB = 1024
SECTION = re.compile(r"^\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+([0-9a-fA-F]+)\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)")
FN_ID = re.compile(r"\((\d+)\)\s*(.*)")
SMAPS_HEADER = re.compile(r"^([0-9a-f]+)-([0-9a-f]+) (\S+) \S+ \S+ \d+\s*(.*)$")


def med(xs):
    return statistics.median(xs) if xs else float("nan")


def sections(label):
    secs = {}
    for line in (out / f"sections-{label}.txt").read_text().splitlines():
        m = SECTION.match(line)
        if m:
            start = int(m.group(2), 16)
            secs[m.group(1)] = (start, start + int(m.group(3), 16))
    return secs


SECS = {label: sections(label) for label in LABELS}

print("build seconds:", (out / "build-times.txt").read_text().strip().replace("\n", "; "))

print("\nsection sizes (KB)            M        P       PF   PF-P")
for name in (".text.hot", ".text", ".rodata", ".eh_frame", ".gcc_except_table", ".data.rel.ro"):
    sz = {}
    for label in LABELS:
        s = SECS[label].get(name)
        sz[label] = (s[1] - s[0]) / KB if s else 0.0
    print(f"  {name:<20} {sz['M']:8.1f} {sz['P']:8.1f} {sz['PF']:8.1f} {sz['PF'] - sz['P']:+7.1f}")


def function_bytes(label):
    hlo, hhi = SECS[label][".text.hot"]
    hot = cold = 0
    for line in (out / f"symbols-{label}.txt").read_text(errors="replace").splitlines():
        p = line.split()
        if len(p) == 4 and p[3].startswith("_R"):
            a, size = int(p[0], 16), int(p[1], 16)
            if hlo <= a < hhi:
                hot += size
            else:
                cold += size
    return hot / KB, cold / KB


print("\nRust function bytes (KB): hot / cold")
for label in LABELS:
    h, c = function_bytes(label)
    print(f"  {label:<3} hot {h:8.1f}  cold {c:8.1f}")

# Peak RSS per program: medians of the runs.
rss = defaultdict(list)
for line in (out / "rss.tsv").read_text().splitlines():
    label, group, name, kb = line.split("\t")
    if kb.strip().isdigit():
        rss[(label, group, name)].append(int(kb))


def paired(a, b):
    rows = {}
    for group, name in sorted({(g, n) for (_, g, n) in rss}):
        x, y = rss.get((a, group, name), []), rss.get((b, group, name), [])
        if x and y:
            rows[(group, name)] = (med(x), med(y))
    return rows


print("\nmedian peak RSS per program, change (KB): group, n, median, p10, p90, higher, lower")
for a, b in (("P", "M"), ("PF", "P"), ("PF", "M")):
    rows = paired(a, b)
    for group in ("probe", "corpus", "train"):
        d = sorted(y - x for (g, _), (x, y) in rows.items() if g == group)
        if not d:
            continue
        q = lambda f: d[min(len(d) - 1, int(f * len(d)))]
        print(f"  {b}->{a:<3} {group:<7} n={len(d):<3} median {statistics.median(d):+7.0f}"
              f"  p10 {q(0.10):+6.0f}  p90 {q(0.90):+6.0f}  higher {sum(x > 0 for x in d)}  lower {sum(x < 0 for x in d)}")

print("\nprobe programs (KB): M, P, PF")
for group, name in sorted({(g, n) for (_, g, n) in rss if g == "probe"}):
    vals = [med(rss.get((l, group, name), [])) for l in LABELS]
    print(f"  {name:<16} " + "  ".join(f"{v:8.0f}" for v in vals))

print("\nDelaunay runs (KB):")
for label in LABELS:
    runs = rss.get((label, "probe", "delaunay"), [])
    print(f"  {label:<3} median {med(runs):.0f}  runs {runs}")

status = defaultdict(lambda: defaultdict(int))
for line in (out / "outputs.tsv").read_text().splitlines():
    group, name, pair, s = line.split("\t")
    status[pair][s] += 1
for pair, counts in sorted(status.items()):
    print(f"outputs {pair}: {dict(counts)}")


def category(perms, name, exe):
    if name.endswith(exe):
        return "exe " + {"r-xp": "text", "r--p": "rodata", "rw-p": "data"}.get(perms, perms)
    if name == "[heap]":
        return "heap"
    if name == "[stack]":
        return "stack"
    if name in ("[vdso]", "[vvar]"):
        return "vdso"
    if name == "":
        return "anon"
    if "libc" in name:
        return "libc"
    if "ld-linux" in name:
        return "ld.so"
    return "other"


def smaps_totals(path, exe):
    cats = defaultdict(int)
    perms, name = "", ""
    for line in path.read_text(errors="replace").splitlines():
        m = SMAPS_HEADER.match(line)
        if m:
            perms, name = m.group(3), m.group(4).strip()
            continue
        if line.startswith("Rss:"):
            cats[category(perms, name, exe)] += int(line.split()[1])
    return cats


per = {}
for label in LABELS:
    runs = [smaps_totals(p, f"{label}-clojure-rs") for p in sorted(out.glob(f"smaps-{label}-*.txt"))]
    keys = sorted({k for r in runs for k in r})
    per[label] = {k: med([r.get(k, 0) for r in runs]) for k in keys}
print("\nDelaunay RSS at exit by mapping (KB): M, P, PF")
for k in sorted(set().union(*(set(v) for v in per.values()))):
    print(f"  {k:<12} " + "  ".join(f"{per[l].get(k, 0):8.0f}" for l in LABELS))


def text_addrs(label, name):
    secs = SECS[label]
    lo = min(secs[n][0] for n in (".text", ".text.hot") if n in secs)
    hi = max(secs[n][1] for n in (".text", ".text.hot") if n in secs)
    addrs, total = set(), 0
    path = out / "cg" / f"{label}-probe-{name}.cg"
    if not path.exists():
        return None
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("0x"):
            a = int(line.split(None, 1)[0], 16)
            if lo <= a < hi:
                addrs.add(a)
        elif line.startswith("summary:"):
            total = int(line.split()[1])
    return addrs, total, secs[".text.hot"]


print("\nwindows of executed text (all, hot, extra cold) and instructions (M, P, PF):")
for name in ("delaunay", "lexer", "voronoi", "earley"):
    cells = []
    for label in LABELS:
        got = text_addrs(label, name)
        if got is None:
            cells.append(f"{label}: missing")
            continue
        addrs, total, (hlo, hhi) = got
        hot = {a >> 16 for a in addrs if hlo <= a < hhi}
        cold = {a >> 16 for a in addrs if not hlo <= a < hhi}
        cells.append(f"{label}: {len(hot | cold)} ({len(hot)}, {len(cold - hot)}), Ir {total / 1e6:.1f}M")
    print(f"  {name:<9} " + " | ".join(cells))
