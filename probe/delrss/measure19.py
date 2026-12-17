#!/usr/bin/env python3
"""Probe v19: peak RSS of the same AOT binaries under three libc string-function choices.

Usage: python3 -I measure19.py OUT_DIR
For each program and side (M = master, P = PR head), with ASLR off, three runs each of:
  default  glibc picks the string variants for this CPU (IFUNC at startup);
  avx2     AVX-512 string variants disabled via GLIBC_TUNABLES glibc.cpu.hwcaps, so the
           AVX2 variants run;
  sse2     AVX2 and AVX-512 disabled, so the SSE2 variants run.
Peak RSS is ru_maxrss from wait4, the same measure the H2H uses.
"""
import os
import statistics
import subprocess
import sys
from pathlib import Path

out = Path(sys.argv[1])
ARCH = os.uname().machine
EMPTY = out / "empty.in"
PROGRAMS = ["borrowed_args", "beam", "binomial", "conj_chain"]
AVX512 = "AVX512F_Usable,AVX512VL_Usable,AVX512BW_Usable,AVX512DQ_Usable,AVX512CD_Usable"
MODES = {
    "default": {},
    "avx2": {"GLIBC_TUNABLES": "glibc.cpu.hwcaps=-" + ",-".join(AVX512.split(","))},
    "sse2": {"GLIBC_TUNABLES": "glibc.cpu.hwcaps=-AVX2_Usable,-" + ",-".join(AVX512.split(","))},
}


def run(exe, extra_env):
    env = dict(os.environ)
    env.pop("GLIBC_TUNABLES", None)
    env.update(extra_env)
    with open(EMPTY, "rb") as fin:
        p = subprocess.Popen(["setarch", ARCH, "-R", exe], stdin=fin,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    _, status, ru = os.wait4(p.pid, 0)
    return ru.ru_maxrss, os.waitstatus_to_exitcode(status)


rows = []
for name in PROGRAMS:
    for side in ("M", "P"):
        exe = str(out / "aot" / f"{side}-{name}")
        if not Path(exe).exists():
            print(f"missing {exe}")
            continue
        res = {}
        for mode, env in MODES.items():
            vals = [run(exe, env) for _ in range(3)]
            res[mode] = {
                "median": statistics.median(v[0] for v in vals),
                "distinct": sorted({v[0] for v in vals}),
                "exit": sorted({v[1] for v in vals}),
            }
        rows.append((name, side, res))

print(f"{'program':<16} {'side':<4} {'default':>8} {'avx2':>8} {'sse2':>8}   distinct values (default / avx2 / sse2); exit codes")
for name, side, res in rows:
    exits = sorted({c for m in res for c in res[m]["exit"]})
    spread = " / ".join(str(res[m]["distinct"]) for m in MODES)
    print(f"{name:<16} {side:<4} {res['default']['median']:8.0f} {res['avx2']['median']:8.0f}"
          f" {res['sse2']['median']:8.0f}   {spread}; exit {exits}")

for name in PROGRAMS:
    m = {side: r for n, side, r in rows if n == name}
    if "M" in m and "P" in m:
        print(f"{name:<16} P-M  default {m['P']['default']['median'] - m['M']['default']['median']:+6.0f}"
              f"  avx2 {m['P']['avx2']['median'] - m['M']['avx2']['median']:+6.0f}"
              f"  sse2 {m['P']['sse2']['median'] - m['M']['sse2']['median']:+6.0f}")

cpu = subprocess.run(["grep", "-m1", "model name", "/proc/cpuinfo"], capture_output=True, text=True).stdout.strip()
print(f"host: {cpu}")
