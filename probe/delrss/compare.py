#!/usr/bin/env python3
"""Compare peak RSS of orders A and B on the held-out programs (run.sh's out dir)."""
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

names = sorted({name for name, _ in rows})
print("== peak RSS (KB), median of 5; order A = own training, order B = + corpus")
print(f"{'program':<14} {'A':>8} {'B':>8} {'B-A':>7}  {'A range':>15} {'B range':>15}  output")
diffs = []
for name in names:
    a, b = rows.get((name, "A"), []), rows.get((name, "B"), [])
    if not a or not b:
        print(f"{name:<14} incomplete")
        continue
    ma, mb = statistics.median(a), statistics.median(b)
    diffs.append(mb - ma)
    print(f"{name:<14} {ma:>8.0f} {mb:>8.0f} {mb - ma:>+7.0f}  [{min(a)}..{max(a)}]".ljust(60)
          + f" [{min(b)}..{max(b)}]  {outputs.get(name, '?')}")
if diffs:
    better = sum(1 for d in diffs if d < 0)
    worse = sum(1 for d in diffs if d > 0)
    print(f"\nmedian B-A over {len(diffs)} programs: {statistics.median(diffs):+.0f} KB"
          f" (better {better}, worse {worse}, equal {len(diffs) - better - worse})")
print("\nbinaries:")
print((out / "shas.txt").read_text().strip())
