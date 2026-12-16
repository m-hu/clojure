#!/usr/bin/env python3
"""Probe v15: AOT RSS noise and the master/PR shift, with ASLR on and off.

Usage: python3 -I analyze_aot.py OUT_DIR
Reads rss.tsv (label, mode, group, name, KB per run), outputs.tsv, built.tsv and the
readelf section listings aot/<label>-<group>-<name>.sections.
"""
import re
import statistics
from collections import defaultdict
from pathlib import Path
import sys

out = Path(sys.argv[1])
MARGIN = 0.16


def med(xs):
    return statistics.median(xs) if xs else float("nan")


runs = defaultdict(list)  # (label, mode, group, name) -> KB
for line in (out / "rss.tsv").read_text().splitlines():
    label, mode, group, name, kb = line.split("\t")
    if kb.strip().isdigit():
        runs[(label, mode, group, name)].append(int(kb))

built = {}
for line in (out / "built.tsv").read_text().splitlines():
    label, group, name, status = line.split("\t")
    built[(label, group, name)] = status
print(f"AOT builds: {sum(v == 'ok' for v in built.values())} ok, {sum(v == 'failed' for v in built.values())} failed")

programs = sorted({(g, n) for (_, _, g, n) in runs})
print(f"programs with RSS: {len(programs)}")


def spread(xs):
    return (max(xs) - min(xs)) / med(xs) if len(xs) > 1 else float("nan")


for mode in ("aslr", "noaslr"):
    print(f"\n== ASLR {'on' if mode == 'aslr' else 'off (setarch -R)'}")
    sp_m, sp_p, ratios, flagged = [], [], [], []
    for g, n in programs:
        m = runs.get(("M", mode, g, n), [])
        p = runs.get(("P", mode, g, n), [])
        if not m or not p:
            continue
        sp_m.append(spread(m))
        sp_p.append(spread(p))
        r = med(p) / med(m)
        ratios.append(r)
        if r > 1 + MARGIN or max(spread(m), spread(p)) > 0.05:
            flagged.append((r, g, n, spread(m), spread(p)))
    if not ratios:
        print("  no data")
        continue
    sm, sp = sorted(sp_m), sorted(sp_p)
    print(f"  sample spread, master: median {statistics.median(sm):.2%}, p90 {sm[int(0.9 * len(sm))]:.2%};"
          f" PR: median {statistics.median(sp):.2%}, p90 {sp[int(0.9 * len(sp))]:.2%}")
    print(f"  programs with a sample spread above 5% (either side): "
          f"{sum(1 for a, b in zip(sp_m, sp_p) if max(a, b) > 0.05)} of {len(ratios)}")
    rs = sorted(ratios)
    q = lambda f: rs[min(len(rs) - 1, int(f * len(rs)))]
    print(f"  PR/master median ratio per program: min {rs[0]:.3f}, p5 {q(0.05):.3f}, median {statistics.median(rs):.3f},"
          f" p95 {q(0.95):.3f}, max {rs[-1]:.3f}; above {1 + MARGIN}: {sum(r > 1 + MARGIN for r in rs)}")
    for r, g, n, a, b in sorted(flagged, reverse=True)[:10]:
        print(f"    {r:.3f}  {g}/{n}  spread master {a:.1%}, PR {b:.1%}")

print("\n== text sizes of the AOT binaries (KB): .text.hot and .text, master and PR (median over programs)")
hot = defaultdict(dict)
for (g, n) in programs:
    for label in ("M", "P"):
        f = out / "aot" / f"{label}-{g}-{n}.sections"
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            m = re.match(r"^\s*\[\s*\d+\]\s+(\.text(?:\.hot)?)\s+\S+\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)", line)
            if m:
                hot[(g, n)][(label, m.group(1))] = int(m.group(2), 16) / 1024
for sec in (".text.hot", ".text"):
    pairs = [(v[("M", sec)], v[("P", sec)]) for v in hot.values() if ("M", sec) in v and ("P", sec) in v]
    if pairs:
        print(f"  {sec:<10} master {statistics.median(a for a, _ in pairs):8.1f}  PR {statistics.median(b for _, b in pairs):8.1f}"
              f"  PR-master median {statistics.median(b - a for a, b in pairs):+7.1f}  (n={len(pairs)})")

outs = [line.split("\t")[2] for line in (out / "outputs.tsv").read_text().splitlines()]
print(f"\nprogram outputs differing between master and PR: {outs.count('DIFFERENT')} of {len(outs)}")
