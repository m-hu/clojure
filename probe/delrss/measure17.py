#!/usr/bin/env python3
"""Probe v17: where the AOT binaries' extra peak RSS lives, and whether concurrency adds noise.

Usage: python3 -I measure17.py OUT_DIR
For each program and each side (M = master, P = the PR head), from the binaries that
run.sh built into OUT_DIR/aot/<side>-<name>:
  - peak RSS with ASLR off (three runs): VmHWM read from /proc/<pid>/status just before
    exit, with RssAnon and RssFile at the same moment (static binaries cannot use an
    LD_PRELOAD shim, so the status file is polled);
  - 64 KiB windows of executed text (callgrind, one run);
  - ASLR on: nine sequential runs, and three concurrent copies (nine rounds), the H2H's
    jobs=3 condition, with the spread of ru_maxrss.
"""
import os
import re
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

out = Path(sys.argv[1])
PROGRAMS = ["borrowed_args", "beam", "destructure_sources", "binomial", "delaunay", "conj_chain"]
EMPTY = out / "empty.in"
ARCH = os.uname().machine
SEC = re.compile(r"^\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+([0-9a-fA-F]+)\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)")


def run_polled(exe, aslr_off):
    args = ["setarch", ARCH, "-R", exe] if aslr_off else [exe]
    with open(EMPTY, "rb") as fin:
        p = subprocess.Popen(args, stdin=fin, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    last = {}
    while True:
        done, _status, ru = os.wait4(p.pid, os.WNOHANG)
        if done == p.pid:
            return ru.ru_maxrss, last
        try:
            with open(f"/proc/{p.pid}/status") as f:
                for line in f:
                    key = line.split(":", 1)[0]
                    if key in ("VmHWM", "RssAnon", "RssFile", "RssShmem"):
                        last[key] = int(line.split()[1])
        except OSError:
            pass


def run_plain(exe, aslr_off=False):
    args = ["setarch", ARCH, "-R", exe] if aslr_off else [exe]
    with open(EMPTY, "rb") as fin:
        p = subprocess.run(args, stdin=fin, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return p.returncode


def run_concurrent(exe, copies):
    procs = []
    for _ in range(copies):
        with open(EMPTY, "rb") as fin:
            procs.append(subprocess.Popen([exe], stdin=fin, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    rss = []
    for p in procs:
        _, _, ru = os.wait4(p.pid, 0)
        rss.append(ru.ru_maxrss)
    return rss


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


rows = {}
conc = defaultdict(list)
seq_on = defaultdict(list)
for name in PROGRAMS:
    for side in ("M", "P"):
        exe = str(out / "aot" / f"{side}-{name}")
        if not Path(exe).exists():
            continue
        polled = [run_polled(exe, aslr_off=True) for _ in range(3)]
        hwm = [p[1].get("VmHWM", 0) for p in polled]
        anon = [p[1].get("RssAnon", 0) for p in polled]
        file_ = [p[1].get("RssFile", 0) for p in polled]
        rows[(side, name)] = {
            "hwm": statistics.median(hwm), "anon": statistics.median(anon), "file": statistics.median(file_),
            "wait4": statistics.median([p[0] for p in polled]), "windows": windows(exe),
        }
        seq_on[(side, name)] = [run_polled(exe, aslr_off=False)[0] for _ in range(9)]
        conc[(side, name)] = [r for _ in range(3) for r in run_concurrent(exe, 3)]

print("peak RSS, ASLR off (KB, median of 3; VmHWM, RssAnon, RssFile polled just before exit), and windows")
print(f"{'program':<20} {'side':<4} {'HWM':>7} {'anon':>7} {'file':>7} {'windows (all,hot,extra cold)':>30}")
for name in PROGRAMS:
    for side in ("M", "P"):
        r = rows.get((side, name))
        if r:
            print(f"{name:<20} {side:<4} {r['hwm']:7.0f} {r['anon']:7.0f} {r['file']:7.0f} {str(r['windows']):>30}")
    m, p = rows.get(("M", name)), rows.get(("P", name))
    if m and p:
        print(f"{'':<20} {'P-M':<4} {p['hwm'] - m['hwm']:+7.0f} {p['anon'] - m['anon']:+7.0f} "
              f"{p['file'] - m['file']:+7.0f}")

print("\nASLR on: spread (max-min)/median of ru_maxrss, sequential (9 runs) and three concurrent copies (9 rounds)")
for name in PROGRAMS:
    for side in ("M", "P"):
        s = seq_on.get((side, name))
        c = conc.get((side, name))
        if s and c:
            sp = lambda xs: (max(xs) - min(xs)) / statistics.median(xs)
            print(f"  {name:<20} {side}  sequential {sp(s):6.2%} ({min(s)}..{max(s)})   concurrent {sp(c):6.2%} ({min(c)}..{max(c)})")
