#!/usr/bin/env python3
"""Summarize the Delaunay RSS probe from the out directory run.sh writes.

Prints the run-to-run spread of peak RSS and the memory split at exit, and,
from callgrind's executed instruction addresses, how many 64 KiB text
windows the runs touch and how many of those hold code outside .text.hot.
"""
import re
import statistics
import sys
from pathlib import Path

WINDOW_SHIFT = 16  # 64 KiB: the window the kernel maps for one text fault
TAGS = ["trivial", "del-empty", "del7", "del40"]
SECTION = re.compile(r"^\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+([0-9a-fA-F]+)\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)")


def runs_by_tag(out):
    rows = {}
    for line in (out / "runs.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) < 2 or not parts[1].isdigit():
            continue
        kv = {}
        for part in parts[2:]:
            key, _, value = part.partition("=")
            if value.isdigit():
                kv[key] = int(value)
        rows.setdefault(parts[0], []).append((int(parts[1]), kv))
    return rows


def show_runs(out):
    print("== peak RSS per run tag (KB); memory split at exit, medians")
    for tag, vals in runs_by_tag(out).items():
        rss = [v[0] for v in vals]
        med = statistics.median(rss)
        spread = (max(rss) - min(rss)) / med

        def field(name, vals=vals):
            xs = [v[1][name] for v in vals if name in v[1]]
            return f"{statistics.median(xs):.0f}" if xs else "-"

        print(f"{tag:<14} n={len(rss):<2} median={med:.0f} range=[{min(rss)}..{max(rss)}]"
              f" spread={spread:.2%}  | HWM {field('VmHWM')} anon {field('RssAnon')}"
              f" file {field('RssFile')} shmem {field('RssShmem')}")


def sections(out):
    found = {}
    for line in (out / "sections.txt").read_text().splitlines():
        m = SECTION.match(line)
        if m:
            addr, size = int(m.group(2), 16), int(m.group(3), 16)
            found[m.group(1)] = (addr, addr + size)
    return found


def executed(path):
    addrs, total = set(), None
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("0x"):
            addrs.add(int(line.split(None, 1)[0], 16))
        elif line.startswith("summary:"):
            total = int(line.split()[1])
    return addrs, total


def show_text(out):
    print(f"\n== text windows touched (callgrind executed addresses); {(out / 'elf.txt').read_text().strip()}")
    secs = sections(out)
    text_names = [name for name in (".text", ".text.hot") if name in secs]
    if not text_names:
        print("no .text sections found")
        return
    lo = min(secs[name][0] for name in text_names)
    hi = max(secs[name][1] for name in text_names)
    hlo, hhi = secs.get(".text.hot", (lo, lo))
    print(f"text {lo:#x}-{hi:#x} = {(hi - lo) >> 10} KB; .text.hot {hlo:#x}-{hhi:#x} = {(hhi - hlo) >> 10} KB")
    print(f"{'tag':<10} {'Ir (M)':>7} {'text addrs':>10} {'hot':>6} {'cold':>6} {'windows':>8} {'cold win':>9}")
    touched = {}
    for tag in TAGS:
        path = out / f"cg.{tag}"
        if not path.exists():
            print(f"{tag:<10} missing")
            continue
        addrs, total = executed(path)
        text = [a for a in addrs if lo <= a < hi]
        cold = [a for a in text if not hlo <= a < hhi]
        windows = {a >> WINDOW_SHIFT for a in text}
        cold_windows = {a >> WINDOW_SHIFT for a in cold}
        touched[tag] = (len(windows), len(cold_windows))
        print(f"{tag:<10} {(total or 0) / 1e6:>7.2f} {len(text):>10} {len(text) - len(cold):>6}"
              f" {len(cold):>6} {len(windows):>8} {len(cold_windows):>9}")
    if "trivial" in touched and "del7" in touched:
        a, b = touched["trivial"], touched["del7"]
        print(f"del7 minus trivial: {b[0] - a[0]} windows, {b[1] - a[1]} with cold code")


if __name__ == "__main__":
    out_dir = Path(sys.argv[1])
    show_runs(out_dir)
    show_text(out_dir)
