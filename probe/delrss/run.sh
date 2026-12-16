#!/usr/bin/env bash
# Probe v18 (throwaway, #291): the AOT RSS comparison as the H2H runs it. Each side
# regenerates its own AOT order and layout table (hot-text regen-aot, as the h2h
# "hot-text orders" jobs do) and copies them into its tree before building, then builds
# clojure-rs (default features) and both clj-rt archives. M = master (bdb3264),
# P = the PR head (9f7e9b95c). Measured with ASLR off: peak RSS (nine runs, wait4), the
# file-backed and anonymous parts of the peak (polled /proc status), and the 64 KiB
# windows of executed text (callgrind), for twelve programs.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out="$here/out"
bin="$root/probe-bin"
rm -rf "$out" "$bin"
mkdir -p "$out/aot" "$out/programs" "$out/corpus" "$bin"
cd "$root"

echo "kernel $(uname -r) | $(grep -m1 'model name' /proc/cpuinfo) | nproc $(nproc)"
echo "rustc $(rustc -V) | LLVM_SYS_231_PREFIX=${LLVM_SYS_231_PREFIX:-unset}"
go -C scripts/ci/go build -o "$out/hot-text" ./cmd/hot-text

rm -rf "$root/M" "$root/P"
mkdir -p "$root/M" "$root/P"
git archive bdb3264cdc8c3f38e43080978763db37664c999c rust | tar -x -C "$root/M"
git archive 9f7e9b95c67ce6cb4d253e6c78ebb862c488cd4a rust | tar -x -C "$root/P"

for label in M P; do
  ws="$root/$label/rust"
  dir="$bin/$label"
  mkdir -p "$dir"
  start=$(date +%s)
  "$out/hot-text" regen-aot "$ws" "$out/$label-aot.ld" "$out/$label-aot-layout.dat" > "$out/regen-$label.log" 2>&1 \
    || { tail -30 "$out/regen-$label.log"; exit 1; }
  cp "$out/$label-aot.ld" "$ws/hot-text-aot.ld"
  cp "$out/$label-aot-layout.dat" "$ws/aot-layout.dat"
  echo "$label regen seconds: $(($(date +%s) - start))" | tee -a "$out/build-times.txt"
  start=$(date +%s)
  (cd "$ws" && cargo build --release --locked -p clojure-rs \
    && cargo rustc --release --locked -p clj-rt --crate-type staticlib \
    && CARGO_TARGET_DIR=target-v3 RUSTFLAGS="-C target-cpu=x86-64-v3" \
       cargo rustc --release --locked -p clj-rt --crate-type staticlib) > "$out/build-$label.log" 2>&1 \
    || { tail -40 "$out/build-$label.log"; exit 1; }
  cp "$ws/target/release/clojure-rs" "$ws/target/release/libcljrt.a" "$dir/"
  cp "$ws/target-v3/release/libcljrt.a" "$dir/libcljrt-v3.a"
  echo "$label build seconds: $(($(date +%s) - start))" | tee -a "$out/build-times.txt"
  printf '(println (+ 1 2))\n' > "$out/smoke.clj"
  "$dir/clojure-rs" build "$out/smoke.clj" -o "$out/smoke-$label"
  test "$("$out/smoke-$label")" = "3"
done

for name in beam binomial delaunay count_strings lexer voronoi; do
  cp "$here/programs/$name.clj" "$out/programs/$name.clj"
  cp "$here/programs/$name.in" "$out/programs/$name.in"
done
for name in borrowed_args destructure_sources conj_chain core_inline_ops clojure_string_replace assoc_chain; do
  cp "$root/docs/spec/i259-native-compiler/corpus/$name.clj" "$out/corpus/$name.clj"
done
: > "$out/empty.in"

: > "$out/inputs.tsv"
for name in beam binomial delaunay count_strings lexer voronoi; do
  printf 'programs\t%s\t%s\t%s\n' "$name" "$out/programs/$name.clj" "$out/programs/$name.in" >> "$out/inputs.tsv"
done
for name in borrowed_args destructure_sources conj_chain core_inline_ops clojure_string_replace assoc_chain; do
  printf 'corpus\t%s\t%s\t%s\n' "$name" "$out/corpus/$name.clj" "$out/empty.in" >> "$out/inputs.tsv"
done

: > "$out/built.tsv"
while IFS=$'\t' read -r group name src input; do
  for label in M P; do
    if "$bin/$label/clojure-rs" build "$src" -o "$out/aot/$label-$group-$name" --keep-symbols \
        > "$out/aot/$label-$group-$name.log" 2>&1; then
      printf '%s\t%s\t%s\tok\n' "$label" "$group" "$name" >> "$out/built.tsv"
    else
      printf '%s\t%s\t%s\tfailed\n' "$label" "$group" "$name" >> "$out/built.tsv"
    fi
  done
done < "$out/inputs.tsv"
echo "AOT builds: $(grep -c ok "$out/built.tsv") ok, $(grep -c failed "$out/built.tsv") failed"

python3 -I "$here/measure18.py" "$out" 2>&1 | tee "$out/summary.txt"
