#!/usr/bin/env bash
# Probe v21 (throwaway, #291): does the libc string-function variant chosen at startup
# change an AOT binary's peak RSS? Both sides are built as probes v16/v17 built them
# (committed orders, no regeneration). Each binary is measured with GNU time %M, as the H2H
# measures (probes v18/v19 read ru_maxrss from a Python parent, which reports the parent's
# RSS: 13308 KB for every binary). Three modes on this one host, ASLR on as in the H2H:
# default (glibc picks the string variants for this CPU), AVX2 variants forced
# (GLIBC_TUNABLES glibc.cpu.hwcaps), and SSE2 forced.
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
echo "gnu time: $(/usr/bin/time --version | head -1)"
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
  echo "$label build seconds: $(($(date +%s) - start))"
  printf '(println (+ 1 2))\n' > "$out/smoke.clj"
  "$dir/clojure-rs" build "$out/smoke.clj" -o "$out/smoke-$label"
  test "$("$out/smoke-$label")" = "3"
done

cp "$here"/programs/* "$out/programs/"
: > "$out/empty.in"
for name in borrowed_args beam binomial conj_chain; do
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
echo "AOT binaries: $(ls "$out/aot" | grep -c -E '^[MP]-[a-z_]+$') built"

python3 -I "$here/measure21.py" "$out" 2>&1 | tee "$out/summary.txt"
