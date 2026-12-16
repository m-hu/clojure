#!/usr/bin/env bash
# Probe (throwaway, #291): does a generic floating-point workload in the
# interpreter's run-workloads (interpreter-only training) lower the Linux peak
# RSS of programs it never trained on? A = the current training set; B = A plus
# the candidate in probe/delrss/candidate/. Both binaries keep their symbols
# (CARGO_PROFILE_RELEASE_STRIP=false) so the cold functions can be named.
# Held out from both: the 12 probe programs (Delaunay among them) and every
# clean corpus program. The training programs and the candidate are measured
# for information. RSS: three interleaved runs per binary; outputs compared.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out="$here/out"
bin="$root/probe-bin"
rm -rf "$out" "$bin"
mkdir -p "$out/cg" "$bin" "$out/programs" "$out/corpus" "$out/train"
cd "$root"

echo "kernel $(uname -r) | $(grep -m1 'model name' /proc/cpuinfo) | nproc $(nproc)"
echo "rustc $(rustc -V)"
go -C scripts/ci/go build -o "$out/hot-text" ./cmd/hot-text

runws=scripts/bench/hot-text/run-workloads
candidate="$here/candidate/numeric-double-ops.clj"
"$out/hot-text" regen-run "$root/rust" "$out/A-hot-text.ld" > "$out/regen-A.log" 2>&1 \
  || { tail -30 "$out/regen-A.log"; exit 1; }
cp "$candidate" "$runws/"
"$out/hot-text" regen-run "$root/rust" "$out/B-hot-text.ld" > "$out/regen-B.log" 2>&1 \
  || { tail -30 "$out/regen-B.log"; exit 1; }
rm -f "$runws/numeric-double-ops.clj"
grep -h -E 'functions from|inserted' "$out/regen-A.log" "$out/regen-B.log" || true

build() { # label: link this tree with that label's order, symbols kept
  cp "$out/$1-hot-text.ld" rust/hot-text.ld
  (cd rust && cargo clean -p clojure-rs && CARGO_PROFILE_RELEASE_STRIP=false \
    cargo build --release --locked --no-default-features -p clojure-rs) > "$out/build-$1.log" 2>&1 \
    || { tail -30 "$out/build-$1.log"; exit 1; }
  cp rust/target/release/clojure-rs "$bin/$1-clojure-rs"
  readelf -SW "$bin/$1-clojure-rs" > "$out/sections-$1.txt"
  sha256sum "$bin/$1-clojure-rs" >> "$out/shas.txt"
}
: > "$out/shas.txt"
build A
build B

cp "$here"/programs/* "$out/programs/"
: > "$out/empty.in"
corpus=docs/spec/i259-native-compiler/corpus
: > "$out/corpus.tsv"
for f in "$corpus"/*.clj; do
  name=$(basename "$f" .clj)
  if timeout 60 "$bin/A-clojure-rs" run "$f" < /dev/null > /dev/null 2>&1; then
    cp "$f" "$out/corpus/$name.clj"
    printf '%s\n' "$name" >> "$out/corpus.tsv"
  fi
done
echo "clean corpus programs: $(wc -l < "$out/corpus.tsv")"
for w in scripts/bench/hot-text/workloads/*.clj scripts/bench/hot-text/run-workloads/*.clj; do
  cp "$w" "$out/train/"
done

: > "$out/inputs.tsv"
for p in "$out"/programs/*.clj; do
  n=$(basename "$p" .clj)
  printf 'probe\t%s\t%s\t%s\n' "$n" "$p" "$out/programs/$n.in" >> "$out/inputs.tsv"
done
while IFS= read -r n; do
  printf 'corpus\t%s\t%s\t%s\n' "$n" "$out/corpus/$n.clj" "$out/empty.in" >> "$out/inputs.tsv"
done < "$out/corpus.tsv"
for w in "$out"/train/*.clj; do
  n=$(basename "$w" .clj)
  printf 'train\t%s\t%s\t%s\n' "$n" "$w" "$out/empty.in" >> "$out/inputs.tsv"
done
printf 'candidate\tnumeric-double-ops\t%s\t%s\n' "$candidate" "$out/empty.in" >> "$out/inputs.tsv"
echo "measured programs: $(wc -l < "$out/inputs.tsv")"

cat "$bin"/A-clojure-rs "$bin"/B-clojure-rs "$out"/programs/* "$out"/corpus/* "$out"/train/* > /dev/null
: > "$out/rss.tsv"
: > "$out/outputs.tsv"
while IFS=$'\t' read -r group name prog input; do
  for _ in 1 2 3; do
    for label in A B; do
      /usr/bin/time -f "%M" -o "$out/time.txt" "$bin/$label-clojure-rs" run "$prog" < "$input" \
        > "$out/stdout-$label-$group-$name.txt" 2> /dev/null || true
      printf '%s\t%s\t%s\t%s\n' "$label" "$group" "$name" "$(tail -1 "$out/time.txt")" >> "$out/rss.tsv"
    done
  done
  if cmp -s "$out/stdout-A-$group-$name.txt" "$out/stdout-B-$group-$name.txt"; then
    status=same
  else
    status=DIFFERENT
  fi
  printf '%s\t%s\t%s\n' "$group" "$name" "$status" >> "$out/outputs.tsv"
done < "$out/inputs.tsv"

for p in "$out"/programs/*.clj; do
  n=$(basename "$p" .clj)
  for label in A B; do
    valgrind --tool=callgrind --dump-instr=yes --compress-pos=no --dump-line=no \
      --callgrind-out-file="$out/cg/$label-probe-$n.cg" "$bin/$label-clojure-rs" run "$p" \
      < "$out/programs/$n.in" > /dev/null 2> "$out/cg/$label-probe-$n.err" || true
  done
done
echo "callgrind files: $(ls "$out/cg"/*.cg 2>/dev/null | wc -l)"

python3 -I "$here/analyze_v11.py" "$out" 2>&1 | tee "$out/summary.txt"
