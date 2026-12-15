#!/usr/bin/env bash
# Probe (throwaway, #291): how many 64 KiB text windows does each order's run
# touch, and does that account for peak RSS? One regen-run builds the three
# orders of the packing experiment (A profile count, B packed, C packed with the
# bulk units last). For the 28 training workloads and the held-out programs
# (the 12 probe programs and every 5th clean corpus program), each binary's run
# is traced by callgrind (executed instruction addresses) and timed (peak RSS).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out="$here/out"
rm -rf "$out"
mkdir -p "$out/cg"
cd "$root"

echo "kernel $(uname -r) | $(grep -m1 'model name' /proc/cpuinfo) | nproc $(nproc)"
go -C scripts/ci/go build -o "$out/hot-text" ./cmd/hot-text
"$out/hot-text" regen-run "$root/rust" "$out/A-hot-text.ld" "$out/B-hot-text.ld" "$out/C-hot-text.ld" \
  > "$out/regen.log" 2>&1 || { tail -30 "$out/regen.log"; exit 1; }
grep -E '^packed order' "$out/regen.log" || true

build() { # label: link this tree with that label's order
  cp "$out/$1-hot-text.ld" rust/hot-text.ld
  (cd rust && cargo clean -p clojure-rs && cargo build --release --locked --no-default-features -p clojure-rs) \
    > "$out/build-$1.log" 2>&1 || { tail -30 "$out/build-$1.log"; exit 1; }
  cp rust/target/release/clojure-rs "$out/$1-clojure-rs"
  readelf -SW "$out/$1-clojure-rs" > "$out/sections-$1.txt"
  sha256sum "$out/$1-clojure-rs" | tee -a "$out/shas.txt"
}
build A
build B
build C

# group, name, program, input. Training workloads run with empty stdin, as
# regen-run runs them; corpus programs too.
: > "$out/inputs.tsv"
for w in scripts/bench/hot-text/workloads/*.clj scripts/bench/hot-text/run-workloads/*.clj; do
  printf 'train\t%s\t%s\t%s\n' "$(basename "$w" .clj)" "$root/$w" /dev/null >> "$out/inputs.tsv"
done
for p in "$here"/programs/*.clj; do
  name=$(basename "$p" .clj)
  printf 'probe\t%s\t%s\t%s\n' "$name" "$p" "$here/programs/$name.in" >> "$out/inputs.tsv"
done
corpus="docs/spec/i259-native-compiler/corpus"
kept=0
for f in "$corpus"/*.clj; do
  if timeout 60 "$out/A-clojure-rs" run "$f" < /dev/null > /dev/null 2>&1; then
    kept=$((kept + 1))
    if [ $((kept % 5)) -eq 0 ]; then
      printf 'corpus\t%s\t%s\t%s\n' "$(basename "$f" .clj)" "$root/$f" /dev/null >> "$out/inputs.tsv"
    fi
  fi
done
echo "programs: $(wc -l < "$out/inputs.tsv") (train $(grep -c '^train' "$out/inputs.tsv"), probe $(grep -c '^probe' "$out/inputs.tsv"), corpus $(grep -c '^corpus' "$out/inputs.tsv"))"

cg_job() { # label group name program input
  valgrind --tool=callgrind --dump-instr=yes --compress-pos=no --dump-line=no \
    --callgrind-out-file="$out/cg/$1-$2-$3.cg" "$out/$1-clojure-rs" run "$4" < "$5" \
    > /dev/null 2> "$out/cg/$1-$2-$3.err" || true
}
export -f cg_job
export out
while IFS=$'\t' read -r group name prog input; do
  for label in A B C; do
    printf '%s\0%s\0%s\0%s\0%s\0' "$label" "$group" "$name" "$prog" "$input"
  done
done < "$out/inputs.tsv" | timeout 3000 xargs -0 -n 5 -P 4 bash -c 'cg_job "$@"' _ || echo "some callgrind runs failed"
echo "callgrind files: $(ls "$out/cg"/*.cg 2>/dev/null | wc -l)"

resident() { cat "$@" > /dev/null; }
resident "$out/A-clojure-rs" "$out/B-clojure-rs" "$out/C-clojure-rs"
: > "$out/rss.tsv"
while IFS=$'\t' read -r group name prog input; do
  for label in A B C; do
    for _ in 1 2 3; do
      kb=$(/usr/bin/time -f "%M" "$out/$label-clojure-rs" run "$prog" < "$input" 2>&1 > /dev/null | tail -1 || true)
      printf '%s\t%s\t%s\t%s\n' "$label" "$group" "$name" "$kb" >> "$out/rss.tsv"
    done
  done
done < "$out/inputs.tsv"

python3 -I "$here/analyze_windows.py" "$out" | tee "$out/summary.txt"
