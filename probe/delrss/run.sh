#!/usr/bin/env bash
# Probe v22 (throwaway, #291): which pages does the PR's AOT binary touch that master's does
# not? Both sides are built as probes v16/v17/v21 built them (committed orders). Each binary
# is run once under valgrind lackey (--trace-mem), which records every instruction fetch and
# data access; the analysis maps touched pages to sections and symbols. GNU time %M is kept
# for reference (3 runs each).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out="$here/out"
bin="$root/probe-bin"
rm -rf "$out" "$bin"
mkdir -p "$out/aot" "$out/programs" "$bin"
cd "$root"

echo "kernel $(uname -r) | $(grep -m1 'model name' /proc/cpuinfo) | nproc $(nproc)"
echo "avx512 flags: $(grep -o 'avx512[a-z]*' /proc/cpuinfo | sort -u | tr '\n' ' ')"
echo "rustc $(rustc -V) | valgrind $(valgrind --version)"

rm -rf "$root/M" "$root/P"
mkdir -p "$root/M" "$root/P"
git archive bdb3264cdc8c3f38e43080978763db37664c999c rust | tar -x -C "$root/M"
git archive 9f7e9b95c67ce6cb4d253e6c78ebb862c488cd4a rust | tar -x -C "$root/P"

for label in M P; do
  ws="$root/$label/rust"
  dir="$bin/$label"
  mkdir -p "$dir"
  (cd "$ws" && cargo build --release --locked -p clojure-rs \
    && cargo rustc --release --locked -p clj-rt --crate-type staticlib \
    && CARGO_TARGET_DIR=target-v3 RUSTFLAGS="-C target-cpu=x86-64-v3" \
       cargo rustc --release --locked -p clj-rt --crate-type staticlib) > "$out/build-$label.log" 2>&1 \
    || { tail -40 "$out/build-$label.log"; exit 1; }
  cp "$ws/target/release/clojure-rs" "$ws/target/release/libcljrt.a" "$dir/"
  cp "$ws/target-v3/release/libcljrt.a" "$dir/libcljrt-v3.a"
  printf '(println (+ 1 2))\n' > "$out/smoke.clj"
  "$dir/clojure-rs" build "$out/smoke.clj" -o "$out/smoke-$label"
  test "$("$out/smoke-$label")" = "3"
done

cp "$here"/programs/* "$out/programs/"
: > "$out/empty.in"
for name in borrowed_args beam; do
  if [ -f "$root/docs/spec/i259-native-compiler/corpus/$name.clj" ]; then
    src="$root/docs/spec/i259-native-compiler/corpus/$name.clj"
  else
    src="$here/programs/$name.clj"
  fi
  for label in M P; do
    "$bin/$label/clojure-rs" build "$src" -o "$out/aot/$label-$name" --keep-symbols \
      > "$out/aot/$label-$name.log" 2>&1 \
      || { echo "build failed: $label $name"; tail -5 "$out/aot/$label-$name.log"; }
  done
done

for name in borrowed_args beam; do
  for label in M P; do
    exe="$out/aot/$label-$name"
    valgrind --tool=lackey --trace-mem=yes --log-file="$out/trace-$label-$name.txt" "$exe" \
      < "$out/empty.in" > /dev/null 2>&1 || echo "lackey failed: $label $name"
    for _ in 1 2 3; do
      /usr/bin/time -f %M -o "$out/time.txt" "$exe" < "$out/empty.in" > /dev/null 2>&1 || true
      echo "$label $name $(tail -1 "$out/time.txt")" >> "$out/gnu-time.txt"
    done
    readelf -SW "$exe" > "$out/$label-$name.sections"
    nm -n -S --defined-only "$exe" > "$out/$label-$name.symbols"
  done
done
echo "trace lines: $(wc -l "$out"/trace-*.txt | tail -1)"
echo "GNU time maxrss (KB):"; sort "$out/gnu-time.txt" | uniq -c

python3 -I "$here/analyze22.py" "$out" 2>&1 | tee "$out/summary.txt"
