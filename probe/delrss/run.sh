#!/usr/bin/env bash
# Probe v15 (throwaway, #291): where does aot-rsrs's RSS noise come from?
# M = master (bdb3264), P = the PR head (9f7e9b95c). Each side is built as the H2H's
# AOT legs build it: default-feature clojure-rs, libcljrt.a, and libcljrt-v3.a (the
# x86-64-v3 runtime). The AOT orders are the committed ones (not regenerated here).
# Programs: the probe programs and the first corpus programs, compiled with
# `clojure-rs build` and each binary run nine times, with ASLR on and with ASLR off
# (setarch -R), interleaved. Also: RSS of the binaries' text sections and output checks.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out="$here/out"
bin="$root/probe-bin"
rm -rf "$out" "$bin"
mkdir -p "$out/aot" "$out/programs" "$out/corpus" "$bin"
cd "$root"

echo "kernel $(uname -r) | $(grep -m1 'model name' /proc/cpuinfo) | nproc $(nproc)"
echo "rustc $(rustc -V) | $(llvm-config --version 2>/dev/null || echo 'llvm-config not found') | LLVM_SYS_231_PREFIX=${LLVM_SYS_231_PREFIX:-unset}"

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
i=0
for f in docs/spec/i259-native-compiler/corpus/*.clj; do
  i=$((i + 1))
  if [ "$i" -le 18 ]; then
    cp "$f" "$out/corpus/$(basename "$f")"
  fi
done
: > "$out/empty.in"

: > "$out/built.tsv"
for label in M P; do
  for p in "$out"/programs/*.clj "$out"/corpus/*.clj; do
    group=$(basename "$(dirname "$p")")
    name=$(basename "$p" .clj)
    if "$bin/$label/clojure-rs" build "$p" -o "$out/aot/$label-$group-$name" > "$out/aot/$label-$group-$name.log" 2>&1; then
      printf '%s\t%s\t%s\tok\n' "$label" "$group" "$name" >> "$out/built.tsv"
    else
      printf '%s\t%s\t%s\tfailed\n' "$label" "$group" "$name" >> "$out/built.tsv"
    fi
  done
done
echo "AOT builds: $(grep -c ok "$out/built.tsv") ok, $(grep -c failed "$out/built.tsv") failed"

for b in "$out"/aot/*-*; do
  case "$b" in *.log) continue ;; esac
  readelf -SW "$b" > "$b.sections" 2>/dev/null || true
done

: > "$out/rss.tsv"
: > "$out/outputs.tsv"
while IFS=$'\t' read -r label group name status; do
  [ "$status" = ok ] || continue
  [ "$label" = M ] || continue
  for mode in aslr noaslr; do
    for _ in 1 2 3 4 5 6 7 8 9; do
      for l in M P; do
        exe="$out/aot/$l-$group-$name"
        if [ "$mode" = aslr ]; then
          timeout 60 /usr/bin/time -f "%M" -o "$out/time.txt" "$exe" < "$out/empty.in" \
            > "$out/stdout-$l-$group-$name.txt" 2> /dev/null || true
        else
          timeout 60 setarch "$(uname -m)" -R /usr/bin/time -f "%M" -o "$out/time.txt" "$exe" < "$out/empty.in" \
            > "$out/stdout-$l-$group-$name.txt" 2> /dev/null || true
        fi
        printf '%s\t%s\t%s\t%s\t%s\n' "$l" "$mode" "$group" "$name" "$(tail -1 "$out/time.txt" 2> /dev/null || echo NA)" \
          >> "$out/rss.tsv"
      done
    done
  done
  if cmp -s "$out/stdout-M-$group-$name.txt" "$out/stdout-P-$group-$name.txt"; then
    status=same
  else
    status=DIFFERENT
  fi
  printf '%s\t%s\t%s\n' "$group" "$name" "$status" >> "$out/outputs.tsv"
done < "$out/built.tsv"

python3 -I "$here/analyze_aot.py" "$out" 2>&1 | tee "$out/summary.txt"
