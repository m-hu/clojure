#!/usr/bin/env python3
"""Compare peak RSS: A = profile-count order, B = packed, C = packed with bulk units last."""
import statistics
import sys
from pathlib import Path

out = Path(sys.argv[1])
rows = {}
for line in (out / "results.txt").read_text().splitlines():
    parts = line.split()
    if len(parts) != 3 or not parts[2].isdigit():
        continue
    label, name, kb = parts
    rows.setdefault((name, label), []).append(int(kb))
outputs = {}
for line in (out / "outputs.txt").read_text().splitlines():
    name, status = line.split()
    outputs[name] = status

table = []
for name in sorted({name for name, _ in rows}):
    a, b, c = (rows.get((name, label), []) for label in "ABC")
    if a and b and c:
        table.append((name, statistics.median(a), statistics.median(b), statistics.median(c)))

with open(out / "table.txt", "w") as f:
    f.write(f"{'program':<34} {'A':>8} {'B':>8} {'C':>8} {'B-A':>7} {'C-A':>7}  output\n")
    for name, ma, mb, mc in table:
        f.write(f"{name:<34} {ma:>8.0f} {mb:>8.0f} {mc:>8.0f} {mb - ma:>+7.0f} {mc - ma:>+7.0f}"
                f"  {outputs.get(name, '?')}\n")


def report(title, rows_):
    if not rows_:
        print(f"{title}: no programs")
        return
    for label, idx in (("B", 2), ("C", 3)):
        deltas = [r[idx] - r[1] for r in rows_]
        better = sum(1 for d in deltas if d < 0)
        worse = sum(1 for d in deltas if d > 0)
        print(f"{title}, {label}-A: {len(deltas)} programs; median {statistics.median(deltas):+.0f} KB;"
              f" better {better}, worse {worse}")


report("probe programs", [r for r in table if not r[0].startswith("corpus-")])
report("corpus (held out)", [r for r in table if r[0].startswith("corpus-")])
report("all held out", table)
for r in table:
    if r[0] == "delaunay":
        print(f"delaunay: A {r[1]:.0f} KB, B {r[2]:.0f} ({r[2] - r[1]:+.0f}), C {r[3]:.0f} ({r[3] - r[1]:+.0f})")
different = sum(1 for v in outputs.values() if v != "same")
print(f"programs whose outputs differ across A, B and C: {different} of {len(outputs)}")
print("\nbinaries:")
print((out / "shas.txt").read_text().strip())
