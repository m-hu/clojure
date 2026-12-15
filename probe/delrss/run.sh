#!/usr/bin/env bash
# Probe (throwaway, #291): where the interpreter's Linux peak RSS goes on
# Delaunay, and how much of it is run-to-run noise. Builds this tree's
# interpreter as h2h does (hot-text order regenerated, --no-default-features)
# and runs the H2H Delaunay source (probe/delrss/delaunay.clj, the snippet
# itself) on empty stdin, 7 points and 40 synthetic points, plus a trivial
# program: nine sequential repeats, three concurrent copies, cold vs warm
# page cache, the RssAnon/RssFile split at exit, and the text addresses
# callgrind executes.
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
readelf -hW "$bin" | grep 'Type:' > "$out/elf.txt"
readelf -SW "$bin" > "$out/sections.txt"
cat "$out/elf.txt"

cp "$here/delaunay.clj" "$out/delaunay.clj"
cp "$here/trivial.clj" "$out/trivial.clj"
cp "$here/delaunay7.in" "$out/delaunay7.in"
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

# One run: prints "<tag> <peak KB from time> <status at exit: k=v ...>".
one() { # tag prog input suffix
  rm -f "$out/status.$4" "$out/err.$4"
  EXITSTAT_OUT="$out/status.$4" LD_PRELOAD="$out/exitstat.so" \
    /usr/bin/time -f "%M" "$bin" run "$2" < "$3" > /dev/null 2> "$out/err.$4" || true
  local status=""
  if [ -s "$out/status.$4" ]; then
    status=$(awk '{sub(/:$/, "", $1); printf "%s=%s ", $1, $2}' "$out/status.$4")
  fi
  echo "$1 $(tail -1 "$out/err.$4") $status"
}

repeat_runs() { # tag prog input: nine sequential runs
  for _ in 1 2 3 4 5 6 7 8 9; do one "$1" "$2" "$3" seq; done
}

concurrent_runs() { # tag prog input: three copies at once, nine rounds
  for _ in 1 2 3 4 5 6 7 8 9; do
    for j in 1 2 3; do one "$1-conc" "$2" "$3" "conc$j" & done
    wait
  done
}

cold_runs() { # tag prog input: drop the page cache before each cold run
  for _ in 1 2 3; do
    sync
    echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null || true
    one "$1-cold" "$2" "$3" cold
    one "$1-warm" "$2" "$3" warm
  done
}

prog="$out/delaunay.clj"
{
  repeat_runs trivial "$out/trivial.clj" "$out/empty.in"
  repeat_runs del-empty "$prog" "$out/empty.in"
  repeat_runs del7 "$prog" "$out/delaunay7.in"
  repeat_runs del40 "$prog" "$out/delaunay40.in"
  concurrent_runs del7 "$prog" "$out/delaunay7.in"
  cold_runs del7 "$prog" "$out/delaunay7.in"
} > "$out/runs.txt" 2>&1 || true

for cfg in "trivial $out/trivial.clj $out/empty.in" "del-empty $prog $out/empty.in" \
           "del7 $prog $out/delaunay7.in" "del40 $prog $out/delaunay40.in"; do
  read -r tag p i <<< "$cfg"
  valgrind --tool=callgrind --dump-instr=yes --compress-pos=no --dump-line=no \
    --callgrind-out-file="$out/cg.$tag" "$bin" run "$p" < "$i" > /dev/null 2> "$out/cg.$tag.err" || true
done

python3 -I "$here/analyze.py" "$out" 2>&1 | tee "$out/summary.txt" || true
