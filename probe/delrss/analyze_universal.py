#!/usr/bin/env python3
"""Functions that trivial, Delaunay and one training workload all run outside
.text.hot, with the input section the linker gave each one (from the link map).

Usage: python3 -I analyze_universal.py OUT_DIR
"""
import bisect
import re
import sys
from collections import defaultdict
from pathlib import Path

out = Path(sys.argv[1])
TAGS = ["trivial", "delaunay", "train"]
SECTION = re.compile(r"^\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+([0-9a-fA-F]+)\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)")
FN_ID = re.compile(r"\((\d+)\)\s*(.*)")

secs = {}
for line in (out / "sections.txt").read_text().splitlines():
    m = SECTION.match(line)
    if m:
        start = int(m.group(2), 16)
        secs[m.group(1)] = (start, start + int(m.group(3), 16))
hot_lo, hot_hi = secs[".text.hot"]
text_lo = min(secs[n][0] for n in (".text", ".text.hot"))
text_hi = max(secs[n][1] for n in (".text", ".text.hot"))


def functions(path):
    """Function name -> executed addresses inside the binary's text."""
    ids, addrs = {}, defaultdict(set)
    cur = None
    for line in path.read_text(errors="replace").splitlines():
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
            if text_lo <= a < text_hi:
                addrs[cur].add(a)
    return addrs


runs = {t: functions(out / f"cg.{t}") for t in TAGS}
cold = {t: {n for n, a in runs[t].items() if any(not hot_lo <= x < hot_hi for x in a)} for t in TAGS}
common = cold["trivial"] & cold["delaunay"] & cold["train"]
print(f".text.hot {hot_lo:#x}-{hot_hi:#x}; cold functions run: trivial {len(cold['trivial'])},"
      f" delaunay {len(cold['delaunay'])}, train {len(cold['train'])}; run by all three: {len(common)}")

# Input sections from the link map: start, size, output-section-relative name, file.
inputs = []
pending = None
for line in (out / "A.map").read_text(errors="replace").splitlines():
    m = re.match(r"^ (\.text\S*)\s+0x([0-9a-fA-F]+)\s+0x([0-9a-fA-F]+)\s+(\S.*)$", line)
    if m:
        inputs.append((int(m.group(2), 16), int(m.group(3), 16), m.group(1), m.group(4).strip()))
        pending = None
        continue
    m = re.match(r"^ (\.text\S*)\s*$", line)
    if m:
        pending = m.group(1)
        continue
    m = re.match(r"^\s+0x([0-9a-fA-F]+)\s+0x([0-9a-fA-F]+)\s+(\S.*)$", line)
    if m and pending:
        inputs.append((int(m.group(1), 16), int(m.group(2), 16), pending, m.group(3).strip()))
        pending = None
inputs.sort()
starts = [i[0] for i in inputs]


def input_for(addr):
    k = bisect.bisect_right(starts, addr) - 1
    if k >= 0 and inputs[k][0] <= addr < inputs[k][0] + inputs[k][1]:
        return inputs[k][2], inputs[k][3]
    return "?", "?"


rows = []
for name in common:
    entry = min(x for t in TAGS for x in runs[t].get(name, ()) if not hot_lo <= x < hot_hi)
    sec, src = input_for(entry)
    rows.append((entry, name, sec, src))
rows.sort()

print("\ncommon cold functions: entry, window, input section, object file, name")
for entry, name, sec, src in rows:
    print(f"  {entry:#x}  {entry >> 16:#x}  {sec[:34]:<34} {src[-44:]:<44} {name[:70]}")

plain = [r for r in rows if r[2] == ".text"]
fsec = [r for r in rows if r[2] != ".text"]
windows = {r[0] >> 16 for r in rows}
print(f"\nwithout a function section (input section .text): {len(plain)}; with one: {len(fsec)}")
print(f"64 KiB windows holding common cold functions: {len(windows)}")
print("object files of the plain .text functions:")
for src in sorted({r[3] for r in plain}):
    print(f"  {src}")
