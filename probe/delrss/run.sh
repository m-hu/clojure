#!/usr/bin/env bash
# Probe v16 (throwaway, #291): what does the PR add to the AOT binaries that regress?
# M = master (bdb3264), P = the PR head (9f7e9b95c). Each side is built as the H2H's AOT
# legs build it (default features, libcljrt.a, libcljrt-v3.a, committed AOT orders), but
# the AOT binaries keep their symbols (--keep-symbols) for massif's allocation sites.
# For the programs with the largest deterministic RSS differences in probe v15 (and two
# that did not change): peak RSS (ASLR off, nine runs), peak heap (massif), and the
# section sizes of each binary.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out="$here/out"
bin="$root/probe-bin"
rm -rf "$out" "$bin"
mkdir -p "$out/aot" "$out/programs" "$bin"
cd "$root"

echo "kernel $(uname -r) | $(grep -m1 'model name' /proc/cpuinfo) | nproc $(nproc)"
echo "rustc $(rustc -V) | LLVM_SYS_231_PREFIX=${LLVM_SYS_231_PREFIX:-unset}"

rm -rf "$root/M" "$root/P"
mkdir -p "$root/M" "$root/P"
git archive bdb3264cdc8c3f38e43080978763db37664c999c rust | tar -x -C "$root/M"
git archive 9f7e9b95c67ce6cb4d253e6c78ebb862c488cd4a rust | tar -x -C "$root/P"

for label in M P; do
  ws="$root/$label/rust"
  dir="$bin/$label"
  mkdir -p "$dir"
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

cp "$here"/programs/* "$out/programs/"
: > "$out/empty.in"
for name in borrowed_args beam binomial delaunay conj_chain destructure_sources; do
  if [ -f "$root/docs/spec/i259-native-compiler/corpus/$name.clj" ]; then
    src="$root/docs/spec/i259-native-compiler/corpus/$name.clj"
  else
    src="$here/programs/$name.clj"
  fi
  for label in M P; do
    "$bin/$label/clojure-rs" build "$src" -o "$out/aot/$label-$name" --keep-symbols > "$out/aot/$label-$name.log" 2>&1 \
      || { echo "build failed: $label $name"; tail -5 "$out/aot/$label-$name.log"; }
  done
done

for name in borrowed_args beam binomial delaunay conj_chain destructure_sources; do
  for label in M P; do
    exe="$out/aot/$label-$name"
    [ -x "$exe" ] || continue
    readelf -SW "$exe" > "$exe.sections"
    for _ in 1 2 3 4 5 6 7 8 9; do
      timeout 60 setarch "$(uname -m)" -R /usr/bin/time -f "%M" -o "$out/time.txt" "$exe" < "$out/empty.in" \
        > /dev/null 2> /dev/null || true
      printf '%s\t%s\t%s\n' "$label" "$name" "$(tail -1 "$out/time.txt")" >> "$out/rss.tsv"
    done
    timeout 900 valgrind --tool=massif --massif-out-file="$out/massif-$label-$name.out" "$exe" \
      < "$out/empty.in" > /dev/null 2> "$out/massif-$label-$name.err" || true
    ms_print "$out/massif-$label-$name.out" > "$out/massif-$label-$name.txt" 2>/dev/null || true
  done
done

python3 -I "$here/analyze_aot16.py" "$out" 2>&1 | tee "$out/summary.txt"
