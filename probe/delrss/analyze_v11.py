#!/usr/bin/env python3
"""Probe v11: does the generic floating-point workload (B) lower peak RSS on the
programs it never trained on, compared with the current training set (A)?

Usage: python3 -I analyze_v11.py OUT_DIR
Reads rss.tsv (label, group, name, KB per run), outputs.tsv, sections-{A,B}.txt
and cg/{A,B}-probe-NAME.cg from run.sh.
"""
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

out = Path(sys.argv[1])
SECTION = re.compile(r"^\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+([0-9a-fA-F]+)\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)")
FN_ID = re.compile(r"\((\d+)\)\s*(.*)")


def med(xs):
    return statistics.median(xs) if xs else float("nan")


rss = defaultdict(list)  # (label, group, name) -> KB per run
for line in (out / "rss.tsv").read_text().splitlines():
    label, group, name, kb = line.split("\t")
    if kb.strip().isdigit():
        rss[(label, group, name)].append(int(kb))

status = {}
for line in (out / "outputs.tsv").read_text().splitlines():
    group, name, s = line.split("\t")
    status[(group, name)] = s

pairs = []  # (group, name, median A, median B, spread of the A runs)
for (label, group, name) in list(rss):
    if label != "A":
        continue
    a = rss[("A", group, name)]
    b = rss.get(("B", group, name), [])
    if a and b:
        pairs.append((group, name, med(a), med(b), max(a) - min(a)))

print(f"programs measured under both binaries: {len(pairs)}")
for group in ("probe", "corpus", "train", "candidate"):
    sel = [p for p in pairs if p[0] == group]
    if not sel:
        continue
    d = [p[3] - p[2] for p in sel]
    print(f"{group:<9} n={len(sel):<3} median RSS A {med([p[2] for p in sel]):8.0f} KB;"
          f" change B-A: median {med(d):+6.0f} KB, better {sum(x < 0 for x in d)}, worse {sum(x > 0 for x in d)}")

print("\nprobe programs (held out): median RSS A, B, change (KB), spread of the three A runs")
for group, name, a, b, spread in sorted(p for p in pairs if p[0] == "probe"):
    print(f"  {name:<16} {a:8.0f} {b:8.0f} {b - a:+7.0f}   spread {spread}")

differ = [k for k, v in status.items() if v != "same"]
print(f"\nprogram outputs differing between A and B: {len(differ)} of {len(status)}")


def bounds(label):
    secs = {}
    for line in (out / f"sections-{label}.txt").read_text().splitlines():
        m = SECTION.match(line)
        if m:
            start = int(m.group(2), 16)
            secs[m.group(1)] = (start, start + int(m.group(3), 16))
    lo = min(secs[n][0] for n in (".text", ".text.hot") if n in secs)
    hi = max(secs[n][1] for n in (".text", ".text.hot") if n in secs)
    return lo, hi, secs[".text.hot"]


def text_hits(label, name):
    """callgrind function name -> executed addresses inside the binary's text."""
    lo, hi, _ = bounds(label)
    ids, hits, cur = {}, defaultdict(set), None
    for line in (out / "cg" / f"{label}-probe-{name}.cg").read_text(errors="replace").splitlines():
        if line.startswith("fn=") or line.startswith("cfn="):
            m = FN_ID.match(line.split("=", 1)[1])
            if m:
                if m.group(2):
                    ids[m.group(1)] = m.group(2)
                ref = ids.get(m.group(1), m.group(1))
            else:
                ref = line.split("=", 1)[1]
            if line.startswith("fn="):
                cur = ref
        elif line.startswith("0x") and cur is not None:
            a = int(line.split(None, 1)[0], 16)
            if lo <= a < hi:
                hits[cur].add(a)
    return hits


def windows(label, name):
    """(all windows, windows holding hot code, cold windows not shared with hot code)."""
    _, _, (hlo, hhi) = bounds(label)
    addrs = {a for s in text_hits(label, name).values() for a in s}
    hot = {a >> 16 for a in addrs if hlo <= a < hhi}
    cold = {a >> 16 for a in addrs if not hlo <= a < hhi}
    return len(hot | cold), len(hot), len(cold - hot)


print("\nprobe programs: 64 KiB windows of executed text: all (hot, extra cold), A then B")
probes = sorted({p[1] for p in pairs if p[0] == "probe"})
for name in probes:
    wa = windows("A", name)
    wb = windows("B", name)
    print(f"  {name:<16} A {wa[0]:>3} ({wa[1]:>2}, {wa[2]:>2})   B {wb[0]:>3} ({wb[1]:>2}, {wb[2]:>2})")

_, _, (dhlo, dhhi) = bounds("A")


def cold_counts(label, name):
    hlo, hhi = (dhlo, dhhi) if label == "A" else bounds("B")[2]
    counts = {}
    for fn, addrs in text_hits(label, name).items():
        n = sum(1 for a in addrs if not hlo <= a < hhi)
        if n:
            counts[fn] = n
    return counts


if "delaunay" in probes:
    ca = cold_counts("A", "delaunay")
    cb = cold_counts("B", "delaunay")
    print(f"\ndelaunay cold functions: A {len(ca)}, B {len(cb)};"
          f" no longer cold {len(set(ca) - set(cb))}, newly cold {len(set(cb) - set(ca))}")
    print("most-executed cold functions still cold under B:")
    for fn in sorted(cb, key=lambda f: -cb[f])[:12]:
        print(f"  {cb[fn]:>6}  {fn[:100]}")
    print("most-executed cold functions that stopped being cold under B:")
    for fn in sorted(set(ca) - set(cb), key=lambda f: -ca[f])[:12]:
        print(f"  {ca[fn]:>6}  {fn[:100]}")
