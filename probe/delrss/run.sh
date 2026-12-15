#!/usr/bin/env bash
# Probe (throwaway, #291): does a window-packed interpreter order cut Linux peak
# RSS on programs outside its training set? One regen-run profiles the workloads
# and writes the profile-count order (A) and the window-packed order (B) from
# the same profiles. Each links this tree's interpreter. The held-out programs
# are the probe programs and the compiler corpus (none is a workload), run three
# times each, interleaved; the outputs must match.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out="$here/out"
rm -rf "$out"
mkdir -p "$out"
cd "$root"

echo "kernel $(uname -r) | $(grep -m1 'model name' /proc/cpuinfo) | nproc $(nproc)"
echo "gofmt -l: [$(gofmt -l scripts/ci/go | tr '\n' ' ')]"
go -C scripts/ci/go vet ./cmd/hot-text || echo "go vet failed"
go -C scripts/ci/go test ./cmd/hot-text > "$out/gotest.log" 2>&1 || echo "go test failed"
tail -3 "$out/gotest.log"
go -C scripts/ci/go build -o "$out/hot-text" ./cmd/hot-text

"$out/hot-text" regen-run "$root/rust" "$out/A-hot-text.ld" "$out/B-hot-text.ld" "$out/C-hot-text.ld" > "$out/regen.log" 2>&1 \
  || { tail -30 "$out/regen.log"; exit 1; }
grep -E "^packed order|^== " "$out/regen.log" || true

build() { # label: link this tree with that label's order
  cp "$out/$1-hot-text.ld" rust/hot-text.ld
  (cd rust && cargo clean -p clojure-rs && cargo build --release --locked --no-default-features -p clojure-rs) \
    > "$out/build-$1.log" 2>&1 || { tail -30 "$out/build-$1.log"; exit 1; }
  cp rust/target/release/clojure-rs "$out/$1-clojure-rs"
  sha256sum "$out/$1-clojure-rs" | tee -a "$out/shas.txt"
  readelf -SW "$out/$1-clojure-rs" | grep -E '\.text\.hot' | tee -a "$out/shas.txt" || true
  echo "$1 ALIGN lines: $(grep -c ALIGN "$out/$1-hot-text.ld" || true)" | tee -a "$out/shas.txt"
}
build A
build B
build C

programs="$out/programs"
mkdir -p "$programs"
cp "$here"/programs/* "$programs/"
corpus="docs/spec/i259-native-compiler/corpus"
kept=0
for f in "$corpus"/*.clj; do
  base=$(basename "$f" .clj)
  if timeout 60 "$out/A-clojure-rs" run "$f" < /dev/null > /dev/null 2>&1; then
    cp "$f" "$programs/corpus-$base.clj"
    : > "$programs/corpus-$base.in"
    kept=$((kept + 1))
  fi
done
echo "held-out: $(ls "$programs"/*.clj | wc -l) programs ($kept of $(ls "$corpus"/*.clj | wc -l) corpus programs run cleanly)"

resident() { cat "$@" > /dev/null; }
resident "$out/A-clojure-rs" "$out/B-clojure-rs" "$out/C-clojure-rs" "$programs"/*
: > "$out/results.txt"
: > "$out/outputs.txt"
for prog in "$programs"/*.clj; do
  name=$(basename "$prog" .clj)
  in="$programs/$name.in"
  for _ in 1 2 3; do
    for label in A B C; do
      /usr/bin/time -f "%M" "$out/$label-clojure-rs" run "$prog" < "$in" \
        > "$out/stdout-$label-$name" 2> "$out/err-$label" || true
      echo "$label $name $(tail -1 "$out/err-$label")" >> "$out/results.txt"
    done
  done
  status=same
  for label in B C; do
    cmp -s "$out/stdout-A-$name" "$out/stdout-$label-$name" || status=DIFFERENT
  done
  echo "$name $status" >> "$out/outputs.txt"
  rm -f "$out/stdout-A-$name" "$out/stdout-B-$name" "$out/stdout-C-$name"
done

python3 -I "$here/compare.py" "$out" | tee "$out/summary.txt"
