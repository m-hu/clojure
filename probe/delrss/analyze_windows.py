#!/usr/bin/env python3
"""Windows of executed text against peak RSS, per binary (A, B, C) and program."""
import re
import statistics
import sys
from pathlib import Path

out = Path(sys.argv[1])
SHIFT = 16  # 64 KiB windows
SECTION = re.compile(r"^\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+([0-9a-fA-F]+)\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)")
LABELS = "ABC"
GROUPS = ["train", "probe", "corpus"]


def text_ranges(label):
    secs = {}
    for line in (out / f"sections-{label}.txt").read_text().splitlines():
        m = SECTION.match(line)
        if m:
            addr, size = int(m.group(2), 16), int(m.group(3), 16)
            secs[m.group(1)] = (addr, addr + size)
    names = [n for n in (".text", ".text.hot") if n in secs]
    lo = min(secs[n][0] for n in names)
    hi = max(secs[n][1] for n in names)
    hlo, hhi = secs.get(".text.hot", (lo, lo))
    print(f"{label}: text {lo:#x}-{hi:#x}; .text.hot {hlo:#x}-{hhi:#x} = {(hhi - hlo) / 65536:.1f} windows")
    return lo, hi, hlo, hhi


def executed(path):
    addrs, ir = set(), 0
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("0x"):
            addrs.add(int(line.split(None, 1)[0], 16))
        elif line.startswith("summary:"):
            ir = int(line.split()[1])
    return addrs, ir


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


ranges = {label: text_ranges(label) for label in LABELS}
programs = [line.split("\t")[:2] for line in (out / "inputs.tsv").read_text().splitlines()]
rows = []  # (label, group, name, windows, hot windows, cold windows, instructions)
for group, name in programs:
    for label in LABELS:
        path = out / "cg" / f"{label}-{group}-{name}.cg"
        if not path.exists():
            continue
        addrs, ir = executed(path)
        lo, hi, hlo, hhi = ranges[label]
        text = [a for a in addrs if lo <= a < hi]
        windows = {a >> SHIFT for a in text}
        hot = {a >> SHIFT for a in text if hlo <= a < hhi}
        cold = {a >> SHIFT for a in text if not hlo <= a < hhi}
        rows.append((label, group, name, len(windows), len(hot), len(cold), ir))

rss = {}
for line in (out / "rss.tsv").read_text().splitlines():
    label, group, name, kb = line.split("\t")
    if kb.isdigit():
        rss.setdefault((label, group, name), []).append(int(kb))

print("\n== per binary and group: mean windows touched (hot, cold) and median peak RSS (KB)")
for label in LABELS:
    for group in GROUPS:
        sel = [r for r in rows if r[0] == label and r[1] == group]
        rs = [statistics.median(rss[(label, group, r[2])]) for r in sel if (label, group, r[2]) in rss]
        print(f"{label} {group:<7} n={len(sel):<3} windows {mean([r[3] for r in sel]):6.1f}"
              f" (hot {mean([r[4] for r in sel]):5.1f}, cold {mean([r[5] for r in sel]):5.1f})"
              f"  rss median {statistics.median(rs) if rs else float('nan'):8.0f}")

print("\n== RSS against windows, per program (median of 3 runs)")
for label in LABELS:
    xs, ys = [], []
    for r in rows:
        key = (label, r[1], r[2])
        if r[0] == label and key in rss:
            xs.append(r[3])
            ys.append(statistics.median(rss[key]))
    if len(xs) > 2:
        slope, intercept = statistics.linear_regression(xs, ys)
        print(f"{label}: n={len(xs)} slope {slope:.1f} KB per window, intercept {intercept:.0f} KB,"
              f" correlation {statistics.correlation(xs, ys):.3f}")

print("\n== probe programs: windows (w) and RSS (KB) per binary")
for name in sorted({r[2] for r in rows if r[1] == "probe"}):
    cells = [f"{name:<16}"]
    for label in LABELS:
        r = next((r for r in rows if r[0] == label and r[1] == "probe" and r[2] == name), None)
        key = (label, "probe", name)
        kb = statistics.median(rss[key]) if key in rss else float("nan")
        if r:
            cells.append(f"{label}: w{r[3]:>3} (hot {r[4]:>3}, cold {r[5]:>3}) rss {kb:>7.0f}")
    print("   ".join(cells))
