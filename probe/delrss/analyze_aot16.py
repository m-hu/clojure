#!/usr/bin/env python3
"""Probe v16: for each AOT program, master (M) against the PR head (P): peak RSS, peak
heap (massif), and the text sections of the binary.

Usage: python3 -I analyze_aot16.py OUT_DIR
"""
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

out = Path(sys.argv[1])
SEC = re.compile(r"^\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+([0-9a-fA-F]+)\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)")

rss = defaultdict(list)
for line in (out / "rss.tsv").read_text().splitlines():
    label, name, kb = line.split("\t")
    if kb.isdigit():
        rss[(label, name)].append(int(kb))


def peak_heap(path):
    best = 0
    if not path.exists():
        return None
    for line in path.read_text(errors="replace").splitlines():
        m = re.match(r"mem_heap_B=(\d+)", line)
        if m:
            best = max(best, int(m.group(1)))
    return best


def text_kb(path):
    secs = {}
    for line in path.read_text().splitlines():
        m = SEC.match(line)
        if m:
            secs[m.group(1)] = int(m.group(3), 16) / 1024
    return secs


names = sorted({n for (_, n) in rss})
print(f"{'program':<20} {'RSS M':>7} {'RSS P':>7} {'P-M':>6} | {'heap M':>7} {'heap P':>7} {'P-M':>6} |"
      f" {'text M':>7} {'text P':>7} {'P-M':>6}")
for name in names:
    m, p = rss.get(("M", name), []), rss.get(("P", name), [])
    mm = statistics.median(m) if m else float("nan")
    mp = statistics.median(p) if p else float("nan")
    hm = peak_heap(out / f"massif-M-{name}.out")
    hp = peak_heap(out / f"massif-P-{name}.out")
    tm = text_kb(out / f"aot/M-{name}.sections") if (out / f"aot/M-{name}.sections").exists() else {}
    tp = text_kb(out / f"aot/P-{name}.sections") if (out / f"aot/P-{name}.sections").exists() else {}
    tm_text = tm.get(".text", 0) + tm.get(".text.hot", 0)
    tp_text = tp.get(".text", 0) + tp.get(".text.hot", 0)
    hm_kb = (hm or 0) / 1024
    hp_kb = (hp or 0) / 1024
    print(f"{name:<20} {mm:7.0f} {mp:7.0f} {mp - mm:+6.0f} | {hm_kb:7.0f} {hp_kb:7.0f} {hp_kb - hm_kb:+6.0f} |"
          f" {tm_text:7.0f} {tp_text:7.0f} {tp_text - tm_text:+6.0f}")
