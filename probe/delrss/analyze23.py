#!/usr/bin/env python3
"""Probe v23: pages touched by master (M) and the PR head (P) AOT binaries, by section and symbol.

Usage: python3 -I analyze22.py OUT_DIR
Reads OUT_DIR/trace-{M,P}-{name}.txt (valgrind lackey --trace-mem), OUT_DIR/{M,P}-{name}.sections
(readelf -SW) and OUT_DIR/{M,P}-{name}.symbols (nm -n -S). Prints, per binary, the 4 KB pages
and 64 KB windows touched by instruction fetches and by data accesses in read-only, writable
and other (heap, stack, unmapped) memory, then the symbols whose pages only one side touches.
"""
import bisect
import collections
import re
import sys
from pathlib import Path

out = Path(sys.argv[1])
NAMES = ["borrowed_args", "beam", "binomial", "conj_chain"]
ACC = re.compile(r"^\s*([ILSM])\s+([0-9a-fA-F]+),(\d+)")
SEC = re.compile(r"^\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+([0-9a-fA-F]+)\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)\s+")


def sections(path):
    secs = []
    for line in path.read_text().splitlines():
        m = SEC.match(line)
        if m and int(m.group(2), 16):
            secs.append((int(m.group(2), 16), int(m.group(3), 16), m.group(1)))
    secs.sort()
    return secs


def category(name):
    if name.startswith(".text") or name in (".init", ".fini", ".plt"):
        return "text"
    if name.startswith((".rodata", ".eh_frame", ".gcc_except_table", ".note")):
        return "ro"
    if name.startswith((".data", ".bss", ".got", ".tdata", ".tbss", ".init_array", ".fini_array")):
        return "rw"
    return "other"


def section_at(secs, starts, a):
    i = bisect.bisect_right(starts, a) - 1
    if i >= 0:
        lo, size, name = secs[i]
        if a < lo + size:
            return name
    return None


def symbols(path):
    syms = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) == 4 and re.fullmatch(r"[0-9a-f]+", parts[0]):
            syms.append((int(parts[0], 16), int(parts[1], 16), parts[3]))
        elif len(parts) == 3 and re.fullmatch(r"[0-9a-f]+", parts[0]):
            syms.append((int(parts[0], 16), 0, parts[2]))
    syms.sort()
    return syms


def symbol_at(syms, starts, a):
    """The symbol whose sized range holds `a`, or the nearest preceding unsized one; else the page."""
    i = bisect.bisect_right(starts, a) - 1
    if i < 0:
        return "<before first symbol>"
    lo, size, name = syms[i]
    if size == 0 or a < lo + size:
        return name
    return f"<gap after {name[:60]}>"


def analyse(label, name):
    trace = out / f"trace-{label}-{name}.txt"
    secs = sections(out / f"{label}-{name}.sections")
    starts = [s[0] for s in secs]
    syms = symbols(out / f"{label}-{name}.symbols")
    sym_starts = [s[0] for s in syms]
    touched = collections.defaultdict(set)   # category -> set of addresses
    for line in trace.read_text(errors="replace").splitlines():
        m = ACC.match(line)
        if not m:
            continue
        kind, addr = m.group(1), int(m.group(2), 16)
        if kind == "I":
            touched["text"].add(addr)
            continue
        sec = section_at(secs, starts, addr)
        touched[category(sec) if sec else "other"].add(addr)
    per_sym = collections.defaultdict(set)   # symbol name -> set of 4 KB pages
    for cat in ("text", "ro", "rw"):
        for a in touched[cat]:
            per_sym[(cat, symbol_at(syms, sym_starts, a))].add(a >> 12)
    stats = {}
    for cat in ("text", "ro", "rw", "other"):
        addrs = touched[cat]
        stats[cat] = (len({a >> 12 for a in addrs}), len({a >> 16 for a in addrs}))
    return stats, per_sym


print("Distinct pages (4 KB) / windows (64 KB) touched, per binary")
print(f"{'binary':<24} {'text':>14} {'ro data':>14} {'rw data':>14} {'other':>14}")
results = {}
for name in NAMES:
    for label in ("M", "P"):
        stats, per_sym = analyse(label, name)
        results[(label, name)] = per_sym
        cells = "  ".join(f"{stats[c][0]:4d}/{stats[c][1]:3d}" for c in ("text", "ro", "rw", "other"))
        print(f"{label + '-' + name:<24} {cells}")

for name in NAMES:
    m, p = results[("M", name)], results[("P", name)]
    keys_m, keys_p = set(m), set(p)
    only_p = sorted(((len(p[k]), k) for k in keys_p - keys_m), reverse=True)
    only_m = sorted(((len(m[k]), k) for k in keys_m - keys_p), reverse=True)
    pages_p_only = sum(n for n, _ in only_p)
    pages_m_only = sum(n for n, _ in only_m)
    print(f"\n{name}: pages in symbols only P touches: {pages_p_only} across {len(only_p)} symbols;"
          f" only M touches: {pages_m_only} across {len(only_m)}")
    print("  P-only symbols (pages, category, symbol):")
    for n, (cat, sym) in only_p[:25]:
        print(f"    {n:4d}  {cat:<5} {sym[:110]}")
    print("  M-only symbols (pages, category, symbol):")
    for n, (cat, sym) in only_m[:10]:
        print(f"    {n:4d}  {cat:<5} {sym[:110]}")
