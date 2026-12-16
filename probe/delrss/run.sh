#!/usr/bin/env bash
# Probe (throwaway, #291): where does the PR's extra Delaunay RSS come from?
# M = master (bdb3264), P = this checkout (the PR head). Each side regenerates its
# own interpreter order, as the H2H does, and links with symbols kept. Measured:
# section sizes, normalized symbol sizes, the two orders, peak RSS for the probe
# programs, the corpus and the training set (three interleaved runs each, outputs
# compared), per-mapping RSS at exit for Delaunay (three runs each), and the 64 KiB
# windows of executed text for Delaunay.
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

# M: master (needs full history; the workflow checks out with fetch-depth 0).
rm -rf "$root/M"
mkdir -p "$root/M"
git archive bdb3264cdc8c3f38e43080978763db37664c999c rust | tar -x -C "$root/M"

build() { # label workspace
  cp "$out/$1-order.ld" "$2/hot-text.ld"
  (cd "$2" && cargo clean -p clojure-rs && CARGO_PROFILE_RELEASE_STRIP=false \
    cargo build --release --locked --no-default-features -p clojure-rs) > "$out/build-$1.log" 2>&1 \
    || { tail -30 "$out/build-$1.log"; exit 1; }
  cp "$2/target/release/clojure-rs" "$bin/$1-clojure-rs"
}

"$out/hot-text" regen-run "$root/rust" "$out/P-order.ld" > "$out/regen-P.log" 2>&1 \
  || { tail -30 "$out/regen-P.log"; exit 1; }
build P "$root/rust"
"$out/hot-text" regen-run "$root/M/rust" "$out/M-order.ld" > "$out/regen-M.log" 2>&1 \
  || { tail -30 "$out/regen-M.log"; exit 1; }
build M "$root/M/rust"

for l in M P; do
  readelf -SW "$bin/$l-clojure-rs" > "$out/sections-$l.txt"
  nm -S --defined-only "$bin/$l-clojure-rs" > "$out/symbols-$l.txt"
  cp "$out/$l-order.ld" "$out/order-$l.ld"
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

cat "$bin"/M-clojure-rs "$bin"/P-clojure-rs "$out"/programs/* "$out"/corpus/* "$out"/train/* > /dev/null
: > "$out/rss.tsv"
: > "$out/outputs.tsv"
while IFS=$'\t' read -r group name prog input; do
  for _ in 1 2 3; do
    for label in M P; do
      timeout 60 /usr/bin/time -f "%M" -o "$out/time.txt" "$bin/$label-clojure-rs" run "$prog" \
        < "$input" > "$out/stdout-$label-$group-$name.txt" 2> /dev/null || true
      printf '%s\t%s\t%s\t%s\n' "$label" "$group" "$name" "$(tail -1 "$out/time.txt" 2> /dev/null || echo NA)" \
        >> "$out/rss.tsv"
    done
  done
  if cmp -s "$out/stdout-M-$group-$name.txt" "$out/stdout-P-$group-$name.txt"; then
    status=same
  else
    status=DIFFERENT
  fi
  printf '%s\t%s\t%s\n' "$group" "$name" "$status" >> "$out/outputs.tsv"
done < "$out/inputs.tsv"

gcc -O2 -shared -fPIC -o "$out/smaps.so" "$here/smaps.c"
for label in M P; do
  for i in 1 2 3; do
    timeout 60 /usr/bin/time -f "%M" -o "$out/time-smaps.txt" env LD_PRELOAD="$out/smaps.so" \
      SMAPS_OUT="$out/smaps-$label-$i.txt" "$bin/$label-clojure-rs" run "$out/programs/delaunay.clj" \
      < "$out/programs/delaunay.in" > /dev/null 2> /dev/null || true
  done
done

for label in M P; do
  valgrind --tool=callgrind --dump-instr=yes --compress-pos=no --dump-line=no \
    --callgrind-out-file="$out/cg/$label-probe-delaunay.cg" "$bin/$label-clojure-rs" run "$out/programs/delaunay.clj" \
    < "$out/programs/delaunay.in" > /dev/null 2> "$out/cg/$label-probe-delaunay.err" || true
done

python3 -I "$here/analyze_v12.py" "$out" 2>&1 | tee "$out/summary.txt"
