#!/usr/bin/env bash
# Probe (throwaway, #291): what the interpreter's and CPython's Linux peak RSS
# are made of on Delaunay-sized programs, how much of it is run-to-run noise,
# and how much depends on whether the binaries' pages are in the page cache.
# Builds this tree's interpreter as h2h does (hot-text order regenerated,
# --no-default-features). Programs: the H2H Delaunay source (probe/delrss/
# delaunay.clj, the snippet itself) on empty stdin, 7 points and 40 points; a
# trivial program; and a generated 482-line program of simple definitions for
# the interpreter and for CPython. The memory split (RssAnon/RssFile) is read
# at exit by an LD_PRELOAD destructor that only the measured program loads.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out="$here/out"
rm -rf "$out"
mkdir -p "$out"
cd "$root"

echo "kernel $(uname -r) | $(grep -m1 'model name' /proc/cpuinfo) | nproc $(nproc)"
echo "thp $(cat /sys/kernel/mm/transparent_hugepage/enabled)"

go -C scripts/ci/go build -o "$out/hot-text" ./cmd/hot-text
"$out/hot-text" regen-run "$root/rust" "$out/hot-text.ld" > "$out/regen.log" 2>&1 \
  || { tail -30 "$out/regen.log"; exit 1; }
cp "$out/hot-text.ld" rust/hot-text.ld
(cd rust && cargo build --release --locked --no-default-features -p clojure-rs) > "$out/build.log" 2>&1 \
  || { tail -30 "$out/build.log"; exit 1; }
bin="$out/clojure-rs"
cp rust/target/release/clojure-rs "$bin"
{ sha256sum "$bin"; readelf -hW "$bin" | grep 'Type:'; } > "$out/elf.txt"
readelf -SW "$bin" > "$out/sections.txt"
cat "$out/elf.txt"

PY=$(command -v python3)
PYREAL=$(readlink -f "$PY")
LIBPY=$(ldd "$PYREAL" | awk '/libpython/ {print $3; exit}' || true)
echo "python $("$PY" -V 2>&1) at $PYREAL | libpython: ${LIBPY:-none linked}"

cp "$here/delaunay.clj" "$out/delaunay.clj"
cp "$here/trivial.clj" "$out/trivial.clj"
cp "$here/delaunay7.in" "$out/delaunay7.in"
printf 'print(1)\n' > "$out/trivial.py"
: > "$out/empty.in"
python3 -I - "$out/delaunay40.in" <<'PY'
import random
import sys

rng = random.Random(271)
pts = [(round(rng.uniform(0, 1000), 3), round(rng.uniform(0, 1000), 3)) for _ in range(40)]
with open(sys.argv[1], "w") as f:
    f.write(f"{len(pts)}\n")
    f.writelines(f"{x} {y}\n" for x, y in pts)
PY
python3 -I - "$out/gen482.clj" "$out/gen482.py" <<'PY'
import sys

with open(sys.argv[1], "w") as clj, open(sys.argv[2], "w") as py:
    for i in range(482):
        clj.write(f"(defn f{i} [x] (+ x {i}))\n")
        py.write(f"f{i} = lambda x: x + {i}\n")
PY

# Copies the process's memory counters at exit (destructors run on exit()).
cat > "$out/exitstat.c" <<'C'
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

__attribute__((destructor)) static void exitstat(void) {
    const char *path = getenv("EXITSTAT_OUT");
    FILE *in = fopen("/proc/self/status", "r");
    FILE *out = path ? fopen(path, "w") : NULL;
    char line[256];
    if (!in || !out) {
        if (in) fclose(in);
        if (out) fclose(out);
        return;
    }
    while (fgets(line, sizeof line, in)) {
        if (!strncmp(line, "VmHWM:", 6) || !strncmp(line, "RssAnon:", 8) ||
            !strncmp(line, "RssFile:", 8) || !strncmp(line, "RssShmem:", 9))
            fputs(line, out);
    }
    fclose(in);
    fclose(out);
}
C
gcc -O2 -shared -fPIC -o "$out/exitstat.so" "$out/exitstat.c"

# One measured run: prints "<tag> <peak KB from time> <memory split at exit>".
# The shim is set for the measured program only (env), never for /usr/bin/time.
runcmd() { # tag suffix input cmd...
  local tag=$1 suffix=$2 input=$3
  shift 3
  rm -f "$out/status.$suffix" "$out/err.$suffix"
  /usr/bin/time -f "%M" env LD_PRELOAD="$out/exitstat.so" EXITSTAT_OUT="$out/status.$suffix" \
    "$@" < "$input" > /dev/null 2> "$out/err.$suffix" || true
  local status=""
  if [ -s "$out/status.$suffix" ]; then
    status=$(awk '{sub(/:$/, "", $1); printf "%s=%s ", $1, $2}' "$out/status.$suffix")
  fi
  echo "$tag $(tail -1 "$out/err.$suffix") $status"
}

one() { # tag prog input suffix: the interpreter running a program
  runcmd "$1" "$4" "$3" "$bin" run "$2"
}

# Make files resident in the page cache: read every page once.
resident() { cat "$@" > /dev/null; }

# Empty the page cache; log whether the kernel accepted it (to drops.txt).
drop() {
  sync
  if echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null; then echo "drop ok"; else echo "drop FAILED"; fi
  grep -E '^(Cached|MemFree):' /proc/meminfo
}

prog="$out/delaunay.clj"
gen="$out/gen482.clj"
{
  resident "$bin" "$out"/*.clj "$out"/*.in "$out"/*.py "$PYREAL" $LIBPY
  for _ in 1 2 3 4 5 6 7 8 9; do one trivial-res "$out/trivial.clj" "$out/empty.in" seq; done
  for _ in 1 2 3 4 5 6 7 8 9; do one gen482-res "$gen" "$out/empty.in" seq; done
  for _ in 1 2 3 4 5 6 7 8 9; do one del-empty-res "$prog" "$out/empty.in" seq; done
  for _ in 1 2 3 4 5 6 7 8 9; do one del7-res "$prog" "$out/delaunay7.in" seq; done
  for _ in 1 2 3 4 5 6 7 8 9; do one del40-res "$prog" "$out/delaunay40.in" seq; done
  for _ in 1 2 3 4 5 6 7 8 9; do
    for j in 1 2 3; do one del7-conc "$prog" "$out/delaunay7.in" "conc$j" & done
    wait
  done
  for _ in 1 2 3 4 5; do
    drop >> "$out/drops.txt"
    one del7-cold "$prog" "$out/delaunay7.in" cold
  done
  for _ in 1 2 3 4 5; do
    drop >> "$out/drops.txt"
    one trivial-cold "$out/trivial.clj" "$out/empty.in" cold
  done
  for _ in 1 2 3 4 5 6 7 8 9; do runcmd py-trivial-res seq "$out/empty.in" "$PY" "$out/trivial.py"; done
  for _ in 1 2 3 4 5 6 7 8 9; do runcmd py-gen482-res seq "$out/empty.in" "$PY" "$out/gen482.py"; done
  for _ in 1 2 3 4 5; do
    drop >> "$out/drops.txt"
    runcmd py-trivial-cold cold "$out/empty.in" "$PY" "$out/trivial.py"
  done
} > "$out/runs.txt" 2>&1 || true

for cfg in "trivial $out/trivial.clj $out/empty.in" "del-empty $prog $out/empty.in" \
           "del7 $prog $out/delaunay7.in" "del40 $prog $out/delaunay40.in"; do
  read -r tag p i <<< "$cfg"
  valgrind --tool=callgrind --dump-instr=yes --compress-pos=no --dump-line=no \
    --callgrind-out-file="$out/cg.$tag" "$bin" run "$p" < "$i" > /dev/null 2> "$out/cg.$tag.err" || true
done

python3 -I "$here/analyze.py" "$out" 2>&1 | tee "$out/summary.txt" || true
