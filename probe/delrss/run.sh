#!/usr/bin/env bash
# Probe v20 (throwaway, #291): does GNU time's peak-RSS report (%M, the H2H's measure) show
# the program's own peak, or a floor set by /usr/bin/time itself? A fork copies the parent's
# address space, and Linux reports the child's maxrss as at least the forked image's RSS
# until exec. So for a trivial program, %M can report the measurer's footprint. The program's
# own peak comes from os.posix_spawn (vfork semantics: no address-space copy), read with
# wait4 ru_maxrss. Three trivial programs: a static C binary, a dynamic one, and /bin/true.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out="$here/out"
rm -rf "$out"
mkdir -p "$out"
echo "kernel $(uname -r) | $(grep -m1 'model name' /proc/cpuinfo) | nproc $(nproc)"
echo "gnu time: $(/usr/bin/time --version | head -1)"
printf 'int main(void){return 0;}\n' > "$out/hello.c"
gcc -O2 -static "$out/hello.c" -o "$out/hello-static"
gcc -O2 "$out/hello.c" -o "$out/hello-dyn"

python3 -I - "$out" <<'PY' 2>&1 | tee "$out/summary.txt"
import os
import statistics
import subprocess
import sys
from pathlib import Path

out = Path(sys.argv[1])
programs = {
    "hello-static": str(out / "hello-static"),
    "hello-dyn": str(out / "hello-dyn"),
    "/bin/true": "/bin/true",
}
N = 15
devnull = [(os.POSIX_SPAWN_OPEN, fd, "/dev/null", os.O_RDWR if fd == 0 else os.O_WRONLY, 0) for fd in (0, 1, 2)]

def gnu_time_maxrss(exe):
    report = out / "time.txt"
    subprocess.run(["/usr/bin/time", "-f", "%M", "-o", str(report), exe],
                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return int(report.read_text().strip().splitlines()[-1])

def own_peak(exe):
    pid = os.posix_spawn(exe, [exe], dict(os.environ), file_actions=devnull)
    _, _, ru = os.wait4(pid, 0)
    return ru.ru_maxrss

print(f"{'program':<14} {'GNU time %M':>28} {'own peak (posix_spawn)':>30}")
for name, exe in programs.items():
    gnu = [gnu_time_maxrss(exe) for _ in range(N)]
    own = [own_peak(exe) for _ in range(N)]
    print(f"{name:<14} median {statistics.median(gnu):7.0f} ({min(gnu)}..{max(gnu)})"
          f" {'median':>3} {statistics.median(own):7.0f} ({min(own)}..{max(own)})")
print("KB; N =", N, "runs each")
