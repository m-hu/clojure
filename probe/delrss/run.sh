#!/usr/bin/env bash
# Probe (throwaway, #291): does training the interpreter's hot-text order on the
# compiler corpus (docs/spec/i259-native-compiler/corpus: the programs the AOT
# order already trains on) cut Linux peak RSS on programs outside the training
# set? Builds this tree's interpreter twice: order A (its own training) and
# order B (the corpus added to the run workloads, in this checkout only). Both
# run the held-out programs in probe/delrss/programs (none is in the corpus),
# five times each, interleaved; the outputs must match.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out="$here/out"
rm -rf "$out"
mkdir -p "$out"
cd "$root"

echo "kernel $(uname -r) | $(grep -m1 'model name' /proc/cpuinfo) | nproc $(nproc)"
go -C scripts/ci/go build -o "$out/hot-text" ./cmd/hot-text

build() { # label: a fresh link with the order now in rust/hot-text.ld
  (cd rust && cargo clean -p clojure-rs && cargo build --release --locked --no-default-features -p clojure-rs) \
    > "$out/build-$1.log" 2>&1 || { tail -30 "$out/build-$1.log"; exit 1; }
  cp rust/target/release/clojure-rs "$out/$1-clojure-rs"
  sha256sum "$out/$1-clojure-rs" >> "$out/shas.txt"
}

"$out/hot-text" regen-run "$root/rust" "$out/A-hot-text.ld" > "$out/regen-A.log" 2>&1 \
  || { tail -30 "$out/regen-A.log"; exit 1; }
cp "$out/A-hot-text.ld" rust/hot-text.ld
build A

# Order B: the compiler corpus joins the interpreter's run workloads. Programs
# that exit non-zero on empty stdin (the corpus's error tests) are left out:
# the regeneration requires every workload to succeed.
corpus="docs/spec/i259-native-compiler/corpus"
runws="scripts/bench/hot-text/run-workloads"
kept=0
for f in "$corpus"/*.clj; do
  base=$(basename "$f")
  if [ -e "$runws/$base" ]; then echo "name collision: $f"; exit 1; fi
  if timeout 60 "$out/A-clojure-rs" run "$f" < /dev/null > /dev/null 2>&1; then
    cp "$f" "$runws/$base"
    kept=$((kept + 1))
  fi
done
echo "corpus programs kept for order B: $kept of $(ls "$corpus"/*.clj | wc -l)"
"$out/hot-text" regen-run "$root/rust" "$out/B-hot-text.ld" > "$out/regen-B.log" 2>&1 \
  || { tail -30 "$out/regen-B.log"; exit 1; }
for f in "$corpus"/*.clj; do rm -f "$runws/$(basename "$f")"; done
cp "$out/B-hot-text.ld" rust/hot-text.ld
build B

mkdir -p "$out/programs"
cp "$here"/programs/* "$out/programs/"
: > "$out/empty.in"
resident() { cat "$@" > /dev/null; }
resident "$out/A-clojure-rs" "$out/B-clojure-rs" "$out"/programs/*
: > "$out/results.txt"
: > "$out/outputs.txt"
for prog in "$out"/programs/*.clj; do
  name=$(basename "$prog" .clj)
  in="$out/programs/$name.in"
  for _ in 1 2 3 4 5; do
    for label in A B; do
      /usr/bin/time -f "%M" "$out/$label-clojure-rs" run "$prog" < "$in" \
        > "$out/stdout-$label-$name" 2> "$out/err-$label" || true
      echo "$label $name $(tail -1 "$out/err-$label")" >> "$out/results.txt"
    done
  done
  if cmp -s "$out/stdout-A-$name" "$out/stdout-B-$name"; then
    echo "$name same" >> "$out/outputs.txt"
  else
    echo "$name DIFFERENT" >> "$out/outputs.txt"
  fi
done

python3 -I "$here/compare.py" "$out" | tee "$out/summary.txt"
