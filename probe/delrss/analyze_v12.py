#!/usr/bin/env python3
"""Probe v12: master (M) against the PR head (P): where does Delaunay's extra RSS live?

Usage: python3 -I analyze_v12.py OUT_DIR
Inputs written by run.sh: sections-{M,P}.txt (readelf -SW), symbols-{M,P}.txt
(nm -S), order-{M,P}.ld, rss.tsv, outputs.tsv, smaps-{M,P}-{1,2,3}.txt and
cg/{M,P}-probe-delaunay.cg.
"""
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

out = Path(sys.argv[1])
LABELS = ("M", "P")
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


def norm(name):
    """Crate disambiguators differ between the two builds; drop them."""
    return re.sub(r"Cs[0-9A-Za-z]+_", "Cs_", name)


def symbols(label):
    """normalized name -> [total size, first address, nm type]."""
    table = {}
    for line in (out / f"symbols-{label}.txt").read_text(errors="replace").splitlines():
        p = line.split()
        if len(p) != 4:
            continue
        try:
            addr, size = int(p[0], 16), int(p[1], 16)
        except ValueError:
            continue
        key = norm(p[3])
        if key in table:
            table[key][0] += size
        else:
            table[key] = [size, addr, p[2]]
    return table


# 1. Orders and section sizes.
orders = {label: [ln for ln in (out / f"order-{label}.ld").read_text().splitlines()
                  if re.match(r"^\s*\*\(\.text\*\.", ln)] for label in LABELS}
print(f"hot-text globs: M {len(orders['M'])}, P {len(orders['P'])};"
      f" only in P {len(set(orders['P']) - set(orders['M']))}, only in M {len(set(orders['M']) - set(orders['P']))}")
print("\nsection sizes (KB)            M        P    P-M")
for name in (".text.hot", ".text", ".rodata", ".eh_frame", ".eh_frame_hdr", ".gcc_except_table",
             ".data", ".data.rel.ro", ".bss", ".got", ".init_array", ".fini_array"):
    sizes = {}
    for label in LABELS:
        s = SECS[label].get(name)
        sizes[label] = (s[1] - s[0]) / KB if s else 0.0
    print(f"  {name:<20} {sizes['M']:8.1f} {sizes['P']:8.1f} {sizes['P'] - sizes['M']:+8.1f}")

# 2. Symbols: what the PR adds to the binary, and where it lands.
sm, sp = symbols("M"), symbols("P")
hot_p = SECS["P"][".text.hot"]
only_p = [(k, v) for k, v in sp.items() if k not in sm]
only_m = [k for k in sm if k not in sp]
common = [(k, sp[k][0] - sm[k][0]) for k in sp if k in sm]
p_only_bytes = sum(v[0] for _, v in only_p)
hot_only_bytes = sum(v[0] for _, v in only_p if hot_p[0] <= v[1] < hot_p[1])
m_only_bytes = sum(sm[k][0] for k in only_m)
grew = sum(d for _, d in common if d > 0)
shrank = sum(d for _, d in common if d < 0)
print(f"\nfunctions (normalized names): M {len(sm)}, P {len(sp)}")
print(f"  only in P: {len(only_p)} symbols, {p_only_bytes / KB:.1f} KB,"
      f" of which in P's .text.hot: {hot_only_bytes / KB:.1f} KB")
print(f"  only in M: {len(only_m)} symbols, {m_only_bytes / KB:.1f} KB")
print(f"  in both: grew {grew / KB:+.1f} KB, shrank {shrank / KB:+.1f} KB, net {(grew + shrank) / KB:+.1f} KB")
print("  largest functions only in P (bytes, where):")
for k, v in sorted(only_p, key=lambda kv: -kv[1][0])[:14]:
    where = "hot " if hot_p[0] <= v[1] < hot_p[1] else "cold"
    print(f"    {v[0]:>6} {where} {k[:100]}")
print("  largest growth among functions in both (bytes):")
for k, d in sorted(common, key=lambda kv: -kv[1])[:12]:
    if d <= 0:
        break
    print(f"    {d:>+6} {k[:100]}")

# 3. Peak RSS, held-out and training programs.
rss = defaultdict(list)
for line in (out / "rss.tsv").read_text().splitlines():
    label, group, name, kb = line.split("\t")
    if kb.strip().isdigit():
        rss[(label, group, name)].append(int(kb))
status = {}
for line in (out / "outputs.tsv").read_text().splitlines():
    group, name, s = line.split("\t")
    status[(group, name)] = s

d_m, d_p = rss[("M", "probe", "delaunay")], rss[("P", "probe", "delaunay")]
print(f"\nDelaunay peak RSS: M {med(d_m):.0f} KB {d_m}; P {med(d_p):.0f} KB {d_p}; P-M {med(d_p) - med(d_m):+.0f} KB")

pairs = {}
for group in ("probe", "corpus", "train"):
    names = sorted({n for (lab, g, n) in rss if g == group})
    rows = []
    for name in names:
        m, p = rss.get(("M", group, name), []), rss.get(("P", group, name), [])
        if m and p:
            rows.append((name, med(m), med(p)))
    pairs[group] = rows
print("\nmedian peak RSS per program, P minus M (KB):")
for group, rows in pairs.items():
    if not rows:
        continue
    d = [p - m for _, m, p in rows]
    dq = sorted(d)
    q = lambda f: dq[min(len(dq) - 1, int(f * len(dq)))]
    print(f"  {group:<7} n={len(rows):<3} median {statistics.median(d):+7.0f}  p10 {q(0.10):+6.0f}"
          f"  p90 {q(0.90):+6.0f}  P higher {sum(x > 0 for x in d)}, lower {sum(x < 0 for x in d)}")
print("  probe programs:")
for name, m, p in sorted(pairs.get("probe", [])):
    print(f"    {name:<16} M {m:8.0f}  P {p:8.0f}  P-M {p - m:+6.0f}")
print(f"program outputs differing between M and P: {sum(1 for v in status.values() if v != 'same')} of {len(status)}")

# 4. Per-mapping RSS at exit, Delaunay.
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


per_label = {}
for label in LABELS:
    runs = [smaps_totals(p, f"{label}-clojure-rs") for p in sorted(out.glob(f"smaps-{label}-*.txt"))]
    keys = sorted({k for r in runs for k in r})
    per_label[label] = {k: med([r.get(k, 0) for r in runs]) for k in keys}
print("\nDelaunay RSS at exit by mapping (KB, median of the runs): M, P, P-M")
for k in sorted(set(per_label["M"]) | set(per_label["P"])):
    m, p = per_label["M"].get(k, 0), per_label["P"].get(k, 0)
    print(f"  {k:<12} {m:8.0f} {p:8.0f} {p - m:+8.0f}")

# 5. Text windows executed by Delaunay.
def text_hits(label):
    secs = SECS[label]
    lo = min(secs[n][0] for n in (".text", ".text.hot") if n in secs)
    hi = max(secs[n][1] for n in (".text", ".text.hot") if n in secs)
    ids, addrs, cur = {}, set(), None
    for line in (out / "cg" / f"{label}-probe-delaunay.cg").read_text(errors="replace").splitlines():
        if line.startswith("fn=") or line.startswith("cfn="):
            m = FN_ID.match(line.split("=", 1)[1])
            if m:
                if m.group(2):
                    ids[m.group(1)] = m.group(2)
            if line.startswith("fn="):
                cur = line.split("=", 1)[1]
        elif line.startswith("0x") and cur is not None:
            a = int(line.split(None, 1)[0], 16)
            if lo <= a < hi:
                addrs.add(a)
    return addrs, secs[".text.hot"]


print("\nDelaunay: 64 KiB windows of executed text (all, hot, extra cold beyond hot windows)")
for label in LABELS:
    addrs, (hlo, hhi) = text_hits(label)
    hot = {a >> 16 for a in addrs if hlo <= a < hhi}
    cold = {a >> 16 for a in addrs if not hlo <= a < hhi}
    print(f"  {label}: {len(hot | cold)} ({len(hot)} hot, {len(cold - hot)} extra cold)")
