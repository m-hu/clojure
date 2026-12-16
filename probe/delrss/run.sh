#!/usr/bin/env bash
# Probe v14 (throwaway, #291): does the plain `run FILE` fast path (no clap on that
# path) cut Delaunay's text windows and RSS? M = master (bdb3264), P = the PR head
# (9f7e9b95c), PF = this checkout: the PR head plus the fast path in
# rust/src/bin/clojure-rs/main.rs. PF regenerates its own hot-text order (its
# training no longer runs clap); M and P use the orders probe v12 generated.
# Measured: build times, section sizes, peak RSS for the probe programs, the corpus
# and the training set (three interleaved runs, outputs compared), per-mapping RSS at
# exit for Delaunay, and 64 KiB windows and instruction counts for four programs.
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
go -C scripts/ci/go build -o "$out/hot-text" ./cmd/hot-text

rm -rf "$root/M" "$root/P"
mkdir -p "$root/M" "$root/P"
git archive bdb3264cdc8c3f38e43080978763db37664c999c rust | tar -x -C "$root/M"
git archive 9f7e9b95c67ce6cb4d253e6c78ebb862c488cd4a rust | tar -x -C "$root/P"

timed_build() { # label workspace order: link that workspace with its order, symbols kept
  local label=$1 ws=$2 order=$3 start end
  cp "$order" "$ws/hot-text.ld"
  start=$(date +%s)
  (cd "$ws" && cargo clean -p clojure-rs && CARGO_PROFILE_RELEASE_STRIP=false \
    cargo build --release --locked --no-default-features -p clojure-rs) > "$out/build-$label.log" 2>&1 \
    || { tail -30 "$out/build-$label.log"; exit 1; }
  end=$(date +%s)
  echo "$label build seconds: $((end - start))" | tee -a "$out/build-times.txt"
  cp "$ws/target/release/clojure-rs" "$bin/$label-clojure-rs"
}

"$out/hot-text" regen-run "$root/rust" "$out/PF-order.ld" > "$out/regen-PF.log" 2>&1 \
  || { tail -30 "$out/regen-PF.log"; exit 1; }
timed_build PF "$root/rust" "$out/PF-order.ld"
timed_build M "$root/M/rust" "$here/orders/M.ld"
timed_build P "$root/P/rust" "$here/orders/P.ld"

for l in M P PF; do
  readelf -SW "$bin/$l-clojure-rs" > "$out/sections-$l.txt"
  nm -S --defined-only "$bin/$l-clojure-rs" > "$out/symbols-$l.txt"
done
sha256sum "$bin"/*-clojure-rs > "$out/shas.txt"
cp "$out/PF-order.ld" "$out/order-PF.ld"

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

cat "$bin"/M-clojure-rs "$bin"/P-clojure-rs "$bin"/PF-clojure-rs "$out"/programs/* \
  "$out"/corpus/* "$out"/train/* > /dev/null
: > "$out/rss.tsv"
: > "$out/outputs.tsv"
while IFS=$'\t' read -r group name prog input; do
  for _ in 1 2 3; do
    for label in M P PF; do
      timeout 60 /usr/bin/time -f "%M" -o "$out/time.txt" "$bin/$label-clojure-rs" run "$prog" \
        < "$input" > "$out/stdout-$label-$group-$name.txt" 2> /dev/null || true
      printf '%s\t%s\t%s\t%s\n' "$label" "$group" "$name" "$(tail -1 "$out/time.txt" 2> /dev/null || echo NA)" \
        >> "$out/rss.tsv"
    done
  done
  for pair in "M P" "P PF"; do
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
for label in M P PF; do
  for i in 1 2 3; do
    timeout 60 /usr/bin/time -f "%M" -o "$out/time-smaps.txt" env LD_PRELOAD="$out/smaps.so" \
      SMAPS_OUT="$out/smaps-$label-$i.txt" "$bin/$label-clojure-rs" run "$out/programs/delaunay.clj" \
      < "$out/programs/delaunay.in" > /dev/null 2> /dev/null || true
  done
done

for label in M P PF; do
  for n in delaunay lexer voronoi earley; do
    valgrind --tool=callgrind --dump-instr=yes --compress-pos=no --dump-line=no \
      --callgrind-out-file="$out/cg/$label-probe-$n.cg" "$bin/$label-clojure-rs" run "$out/programs/$n.clj" \
      < "$out/programs/$n.in" > /dev/null 2> "$out/cg/$label-probe-$n.err" || true
  done
done

python3 -I "$here/analyze_v14.py" "$out" 2>&1 | tee "$out/summary.txt"
