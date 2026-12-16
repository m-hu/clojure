#!/usr/bin/env bash
# Probe v13 (throwaway, #291): does codegen-units = 1 shrink the interpreter's text
# and Delaunay's RSS, relative to the PR head? M = master (bdb3264), P = the PR head,
# PC = the PR head built with CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1. The hot-text
# orders for M and P are the ones probe v12 regenerated (orders/). PC uses P's order.
# Measured: build times, section sizes, peak RSS for the probe programs, the corpus
# and the training set (three interleaved runs each, outputs compared), per-mapping
# RSS at exit for Delaunay, 64 KiB windows and instruction counts (callgrind) for
# Delaunay, lexer, voronoi and earley.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out="$here/out"
bin="$root/probe-bin"
rm -rf "$out" "$bin"
mkdir -p "$out/cg" "$out/corpus" "$out/train" "$out/programs" "$bin"
cd "$root"

echo "kernel $(uname -r) | $(grep -m1 'model name' /proc/cpuinfo) | nproc $(nproc)"
echo "rustc $(rustc -V)"

rm -rf "$root/M"
mkdir -p "$root/M"
git archive bdb3264cdc8c3f38e43080978763db37664c999c rust | tar -x -C "$root/M"

timed_build() { # label workspace extra-env...
  local label=$1 ws=$2
  shift 2
  local start end
  start=$(date +%s)
  (cd "$ws" && cargo clean -p clojure-rs && env "$@" CARGO_PROFILE_RELEASE_STRIP=false \
    cargo build --release --locked --no-default-features -p clojure-rs) > "$out/build-$label.log" 2>&1 \
    || { tail -30 "$out/build-$label.log"; exit 1; }
  end=$(date +%s)
  echo "$label build seconds: $((end - start))" | tee -a "$out/build-times.txt"
  cp "$ws/target/release/clojure-rs" "$bin/$label-clojure-rs"
}

cp "$here/orders/M.ld" "$root/M/rust/hot-text.ld"
timed_build M "$root/M/rust" PATH="$PATH"
cp "$here/orders/P.ld" "$root/rust/hot-text.ld"
timed_build P "$root/rust" PATH="$PATH"
timed_build PC "$root/rust" PATH="$PATH" CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1

for l in M P PC; do
  readelf -SW "$bin/$l-clojure-rs" > "$out/sections-$l.txt"
  nm -S --defined-only "$bin/$l-clojure-rs" > "$out/symbols-$l.txt"
done
sha256sum "$bin"/*-clojure-rs > "$out/shas.txt"

cp "$here"/programs/* "$out/programs/"
: > "$out/empty.in"
for f in docs/spec/i259-native-compiler/corpus/*.clj; do
  cp "$f" "$out/corpus/$(basename "$f")"
done
for w in scripts/bench/hot-text/workloads/*.clj scripts/bench/hot-text/run-workloads/*.clj; do
  cp "$w" "$out/train/"
done

: > "$out/inputs.tsv"
for p in "$out"/programs/*.clj; do
  n=$(basename "$p" .clj)
  printf 'probe\t%s\t%s\t%s\n' "$n" "$p" "$out/programs/$n.in" >> "$out/inputs.tsv"
done
for f in "$out"/corpus/*.clj; do
  n=$(basename "$f" .clj)
  printf 'corpus\t%s\t%s\t%s\n' "$n" "$f" "$out/empty.in" >> "$out/inputs.tsv"
done
for w in "$out"/train/*.clj; do
  n=$(basename "$w" .clj)
  printf 'train\t%s\t%s\t%s\n' "$n" "$w" "$out/empty.in" >> "$out/inputs.tsv"
done
echo "measured programs: $(wc -l < "$out/inputs.tsv")"

cat "$bin"/M-clojure-rs "$bin"/P-clojure-rs "$bin"/PC-clojure-rs "$out"/programs/* \
  "$out"/corpus/* "$out"/train/* > /dev/null
: > "$out/rss.tsv"
: > "$out/outputs.tsv"
while IFS=$'\t' read -r group name prog input; do
  for _ in 1 2 3; do
    for label in M P PC; do
      timeout 60 /usr/bin/time -f "%M" -o "$out/time.txt" "$bin/$label-clojure-rs" run "$prog" \
        < "$input" > "$out/stdout-$label-$group-$name.txt" 2> /dev/null || true
      printf '%s\t%s\t%s\t%s\n' "$label" "$group" "$name" "$(tail -1 "$out/time.txt" 2> /dev/null || echo NA)" \
        >> "$out/rss.tsv"
    done
  done
  for pair in "M P" "P PC"; do
    set -- $pair
    if cmp -s "$out/stdout-$1-$group-$name.txt" "$out/stdout-$2-$group-$name.txt"; then
      status=same
    else
      status=DIFFERENT
    fi
    printf '%s\t%s\t%s-%s\t%s\n' "$group" "$name" "$1" "$2" "$status" >> "$out/outputs.tsv"
  done
done < "$out/inputs.tsv"

gcc -O2 -shared -fPIC -o "$out/smaps.so" "$here/smaps.c"
for label in M P PC; do
  for i in 1 2 3; do
    timeout 60 /usr/bin/time -f "%M" -o "$out/time-smaps.txt" env LD_PRELOAD="$out/smaps.so" \
      SMAPS_OUT="$out/smaps-$label-$i.txt" "$bin/$label-clojure-rs" run "$out/programs/delaunay.clj" \
      < "$out/programs/delaunay.in" > /dev/null 2> /dev/null || true
  done
done

for label in M P PC; do
  for n in delaunay lexer voronoi earley; do
    valgrind --tool=callgrind --dump-instr=yes --compress-pos=no --dump-line=no \
      --callgrind-out-file="$out/cg/$label-probe-$n.cg" "$bin/$label-clojure-rs" run "$out/programs/$n.clj" \
      < "$out/programs/$n.in" > /dev/null 2> "$out/cg/$label-probe-$n.err" || true
  done
done

python3 -I "$here/analyze_v13.py" "$out" 2>&1 | tee "$out/summary.txt"
