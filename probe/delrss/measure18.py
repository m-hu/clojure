#!/usr/bin/env python3
"""Probe v18: AOT binaries built with each side's regenerated order and layout table.

Usage: python3 -I measure18.py OUT_DIR
Per program and side (M = master, P = PR head), with ASLR off: peak RSS (nine runs,
ru_maxrss), the file-backed and anonymous parts of the peak (VmHWM, RssAnon, RssFile
polled from /proc/<pid>/status just before exit; three runs), and the 64 KiB windows of
executed text (callgrind, one run).
"""
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

out = Path(sys.argv[1])
ARCH = os.uname().machine
EMPTY = out / "empty.in"
SEC = re.compile(r"^\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+([0-9a-fA-F]+)\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)")


def run_wait4(exe, aslr_off=True):
    args = ["setarch", ARCH, "-R", exe] if aslr_off else [exe]
    with open(EMPTY, "rb") as fin:
        p = subprocess.Popen(args, stdin=fin, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _, _, ru = os.wait4(p.pid, 0)
    return ru.ru_maxrss


def run_polled(exe):
    args = ["setarch", ARCH, "-R", exe]
    with open(EMPTY, "rb") as fin:
        p = subprocess.Popen(args, stdin=fin, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    last = {}
    while True:
        done, _status, _ru = os.wait4(p.pid, os.WNOHANG)
        if done == p.pid:
            return last
        try:
            with open(f"/proc/{p.pid}/status") as f:
                for line in f:
                    key = line.split(":", 1)[0]
                    if key in ("VmHWM", "RssAnon", "RssFile"):
                        last[key] = int(line.split()[1])
        except OSError:
            pass


def windows(exe):
    secs = {}
    text = subprocess.run(["readelf", "-SW", exe], capture_output=True, text=True).stdout
    for line in text.splitlines():
        m = SEC.match(line)
        if m:
            s = int(m.group(2), 16)
            secs[m.group(1)] = (s, s + int(m.group(3), 16))
    lo = min(secs[n][0] for n in (".text", ".text.hot") if n in secs)
    hi = max(secs[n][1] for n in (".text", ".text.hot") if n in secs)
    hlo, hhi = secs[".text.hot"]
    cg = out / "cg" / (Path(exe).name + ".cg")
    cg.parent.mkdir(exist_ok=True)
    subprocess.run(["valgrind", "--tool=callgrind", "--dump-instr=yes", "--compress-pos=no",
                    "--dump-line=no", f"--callgrind-out-file={cg}", exe],
                   stdin=open(EMPTY, "rb"), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    addrs = set()
    for line in cg.read_text(errors="replace").splitlines():
        if line.startswith("0x"):
            a = int(line.split(None, 1)[0], 16)
            if lo <= a < hi:
                addrs.add(a)
    hot = {a >> 16 for a in addrs if hlo <= a < hhi}
    cold = {a >> 16 for a in addrs if not hlo <= a < hhi}
    return len(hot | cold), len(hot), len(cold - hot)


built = {}
for line in (out / "built.tsv").read_text().splitlines():
    label, group, name, status = line.split("\t")
    built[(label, group, name)] = status

rows = []
for line in (out / "inputs.tsv").read_text().splitlines():
    group, name, _src, _inp = line.split("\t")
    if built.get(("M", group, name)) != "ok" or built.get(("P", group, name)) != "ok":
        continue
    rec = {}
    for side in ("M", "P"):
        exe = str(out / "aot" / f"{side}-{group}-{name}")
        wall = sorted(run_wait4(exe) for _ in range(9))
        polled = [run_polled(exe) for _ in range(3)]
        rec[side] = {
            "rss": statistics.median(wall),
            "spread": (wall[-1] - wall[0]) / statistics.median(wall),
            "hwm": statistics.median([p.get("VmHWM", 0) for p in polled]),
            "anon": statistics.median([p.get("RssAnon", 0) for p in polled]),
            "file": statistics.median([p.get("RssFile", 0) for p in polled]),
            "win": windows(exe),
        }
    rows.append((group, name, rec))

print(f"{'program':<26} {'RSS M':>7} {'RSS P':>7} {'P-M':>6} {'P/M':>6} | {'anon P-M':>8} {'file P-M':>8} |"
      f" {'windows M':>12} {'windows P':>12}")
for group, name, rec in sorted(rows, key=lambda r: r[2]["P"]["rss"] / r[2]["M"]["rss"]):
    m, p = rec["M"], rec["P"]
    print(f"{name:<26} {m['rss']:7.0f} {p['rss']:7.0f} {p['rss'] - m['rss']:+6.0f} {p['rss'] / m['rss']:6.3f} |"
          f" {p['anon'] - m['anon']:+8.0f} {p['file'] - m['file']:+8.0f} |"
          f" {str(m['win']):>12} {str(p['win']):>12}")
ratios = [p["P"]["rss"] / p["M"]["rss"] for _, _, p in rows]
if ratios:
    print(f"\nprograms {len(ratios)}; P/M median {statistics.median(ratios):.3f}, min {min(ratios):.3f}, max {max(ratios):.3f};"
          f" spread of nine ASLR-off runs, max {max(max(p['M']['spread'], p['P']['spread']) for _, _, p in rows):.2%}")
