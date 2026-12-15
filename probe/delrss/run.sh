#!/usr/bin/env bash
# Probe (throwaway, #291): which functions that every program runs sit outside
# .text.hot in the interpreter's count order, and which input section the linker
# gives each of them. Builds the count order with symbols and a link map, traces
# trivial, Delaunay (7 points) and one training workload with callgrind (names),
# and reports the functions all three execute outside .text.hot.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out="$here/out"
rm -rf "$out"
mkdir -p "$out"
cd "$root"

echo "kernel $(uname -r) | $(grep -m1 'model name' /proc/cpuinfo) | nproc $(nproc)"
go -C scripts/ci/go build -o "$out/hot-text" ./cmd/hot-text
"$out/hot-text" regen-run "$root/rust" "$out/A-hot-text.ld" > "$out/regen.log" 2>&1 \
  || { tail -30 "$out/regen.log"; exit 1; }
grep -E '^packed|functions from' "$out/regen.log" || true
cp "$out/A-hot-text.ld" rust/hot-text.ld

(cd rust && CARGO_PROFILE_RELEASE_STRIP=false cargo rustc --release --locked --no-default-features \
  -p clojure-rs --bin clojure-rs -- -C link-arg=-Wl,-Map="$out/A.map") > "$out/build.log" 2>&1 \
  || { tail -30 "$out/build.log"; exit 1; }
cp rust/target/release/clojure-rs "$out/A-clojure-rs"
readelf -SW "$out/A-clojure-rs" > "$out/sections.txt"
nm -n "$out/A-clojure-rs" > "$out/symbols.txt" || true
echo "symbols: $(wc -l < "$out/symbols.txt")"

workloads=(scripts/bench/hot-text/workloads/*.clj)
cp "${workloads[0]}" "$out/train.clj"
cp "$here/trivial.clj" "$out/trivial.clj"
cp "$here/delaunay.clj" "$out/delaunay.clj"
cp "$here/delaunay7.in" "$out/delaunay7.in"
: > "$out/empty.in"

trace() { # tag program input
  valgrind --tool=callgrind --dump-instr=yes --compress-pos=no --dump-line=no \
    --callgrind-out-file="$out/cg.$1" "$out/A-clojure-rs" run "$2" < "$3" > /dev/null 2> "$out/cg.$1.err" || true
}
trace trivial "$out/trivial.clj" "$out/empty.in"
trace delaunay "$out/delaunay.clj" "$out/delaunay7.in"
trace train "$out/train.clj" "$out/empty.in"

python3 -I "$here/analyze_universal.py" "$out" 2>&1 | tee "$out/summary.txt"
