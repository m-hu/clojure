#!/usr/bin/env python3
"""Compare peak RSS of the count-order (A) and window-packed (B) binaries."""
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
    a, b = rows.get((name, "A"), []), rows.get((name, "B"), [])
    if a and b:
        table.append((name, statistics.median(a), statistics.median(b),
                      min(a), max(a), min(b), max(b)))

with open(out / "table.txt", "w") as f:
    f.write(f"{'program':<34} {'A':>8} {'B':>8} {'B-A':>7}  A-range         B-range         output\n")
    for name, ma, mb, amin, amax, bmin, bmax in table:
        f.write(f"{name:<34} {ma:>8.0f} {mb:>8.0f} {mb - ma:>+7.0f}  "
                f"[{amin}..{amax}]  [{bmin}..{bmax}]  {outputs.get(name, '?')}\n")


def report(title, rows_):
    if not rows_:
        print(f"{title}: no programs")
        return
    deltas = [r[2] - r[1] for r in rows_]
    better = sum(1 for d in deltas if d < 0)
    worse = sum(1 for d in deltas if d > 0)
    base = statistics.median([r[1] for r in rows_])
    print(f"{title}: {len(deltas)} programs; median B-A {statistics.median(deltas):+.0f} KB "
          f"(of median A {base:.0f} KB); better {better}, worse {worse}")


report("probe programs (held out)", [r for r in table if not r[0].startswith("corpus-")])
report("compiler corpus (held out)", [r for r in table if r[0].startswith("corpus-")])
report("all held out", table)
for r in table:
    if r[0] == "delaunay":
        print(f"delaunay: A {r[1]:.0f} KB, B {r[2]:.0f} KB, B-A {r[2] - r[1]:+.0f} KB")
different = sum(1 for v in outputs.values() if v == "DIFFERENT")
print(f"outputs DIFFERENT between A and B: {different} of {len(outputs)}")
print("\nbinaries:")
print((out / "shas.txt").read_text().strip())
