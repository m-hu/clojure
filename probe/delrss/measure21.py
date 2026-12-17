#!/usr/bin/env python3
"""Probe v21: GNU time %M (the H2H's measure) for the same AOT binaries under three libc
string-function choices: default, AVX2 variants forced (GLIBC_TUNABLES glibc.cpu.hwcaps),
and SSE2 forced. Usage: python3 -I measure21.py OUT_DIR
"""
import os
import statistics
import subprocess
import sys
from pathlib import Path

out = Path(sys.argv[1])
PROGRAMS = ["borrowed_args", "beam", "binomial", "conj_chain"]
AVX512 = ["AVX512F_Usable", "AVX512VL_Usable", "AVX512BW_Usable", "AVX512DQ_Usable", "AVX512CD_Usable"]
MODES = {
    "default": {},
    "avx2": {"GLIBC_TUNABLES": "glibc.cpu.hwcaps=" + ",".join("-" + f for f in AVX512)},
    "sse2": {"GLIBC_TUNABLES": "glibc.cpu.hwcaps=-AVX2_Usable," + ",".join("-" + f for f in AVX512)},
}
N = 3


def gnu_maxrss(exe, extra_env):
    env = dict(os.environ)
    env.pop("GLIBC_TUNABLES", None)
    env.update(extra_env)
    report = out / "time.txt"
    with open(out / "empty.in", "rb") as fin:
        subprocess.run(["/usr/bin/time", "-f", "%M", "-o", str(report), exe], stdin=fin,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    return int(report.read_text().strip().splitlines()[-1])


rows = []
for name in PROGRAMS:
    for side in ("M", "P"):
        exe = str(out / "aot" / f"{side}-{name}")
        if not os.path.exists(exe):
            print("missing", exe)
            continue
        res = {}
        for mode, env in MODES.items():
            vals = [gnu_maxrss(exe, env) for _ in range(N)]
            res[mode] = (statistics.median(vals), sorted(set(vals)))
        rows.append((name, side, res))

print(f"{'program':<16} {'side':<4} {'default':>8} {'avx2':>8} {'sse2':>8}   distinct (default / avx2 / sse2)")
for name, side, res in rows:
    spread = " / ".join(str(res[m][1]) for m in MODES)
    print(f"{name:<16} {side:<4} {res['default'][0]:8.0f} {res['avx2'][0]:8.0f} {res['sse2'][0]:8.0f}   {spread}")
for name in PROGRAMS:
    m = {side: r for n, side, r in rows if n == name}
    if "M" in m and "P" in m:
        print(f"{name:<16} P-M  default {m['P']['default'][0] - m['M']['default'][0]:+6.0f}"
              f"  avx2 {m['P']['avx2'][0] - m['M']['avx2'][0]:+6.0f}"
              f"  sse2 {m['P']['sse2'][0] - m['M']['sse2'][0]:+6.0f}")
cpu = subprocess.run(["grep", "-m1", "model name", "/proc/cpuinfo"], capture_output=True, text=True).stdout.strip()
print("host:", cpu)
