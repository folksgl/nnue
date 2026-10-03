#!/usr/bin/env bash
# fmt + clippy + tests on every instruction path, plus MSRV. Usage: scripts/ci.sh
# The x86-64-v4 (AVX-512) build is compiled and linted everywhere, but its tests only run on a CPU
# that has AVX-512 BW (or set RUN_V4=1 under an emulator).
set -euo pipefail
cd "$(dirname "$0")/.."
CARGO=${CARGO:-$HOME/.cargo/bin/cargo}
MSRV=1.89

"$CARGO" fmt --all --check

for cpu in x86-64 x86-64-v3 x86-64-v4; do
    echo "== $cpu"
    export RUSTFLAGS="-C target-cpu=$cpu" CARGO_TARGET_DIR="target/ci-$cpu"
    "$CARGO" clippy --workspace --all-targets --release -- -D warnings
    if [[ $cpu != x86-64-v4 ]] || grep -qw avx512bw /proc/cpuinfo || [[ ${RUN_V4:-0} == 1 ]]; then
        "$CARGO" test --workspace --release -q
        # Every delivered bundle's test vectors must reproduce exactly on this path.
        for dir in release/*/; do
            [[ -f $dir/test_vectors.tsv ]] || continue
            "$CARGO" run --release -q -p voyager-nnue --example test_vectors -- "$dir"*.vynn "$dir"test_vectors.tsv
        done
    else
        "$CARGO" test --workspace --release --no-run -q
        echo "   (no AVX-512 BW on this CPU: v4 tests built, not run)"
    fi
done
unset RUSTFLAGS

echo "== MSRV $MSRV"
CARGO_TARGET_DIR=target/ci-msrv "$CARGO" +"$MSRV" test -p voyager-nnue --release -q
echo "ci: ok"
