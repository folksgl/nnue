# voyager-nnue workspace

Trains Voyager's NNUE and publishes the `voyager-nnue` inference crate. Requirements:
`../requirements-nnue.md`. Training data comes from `../training` (AWS curation pipeline →
`training/data/binpack/<key>/`). `v1a-40` trained on the lichess binpack `12f0c71a908c9626`. The
Leela-scored LC0 binpack `f35be8375fef1d9a` (405M entries, 2026-10-04) is mixed in for `v2m-60` and
`k1m-80` (`datasets/sf40n-lc0.json` for `k1m-80`).

## Rules
- No GPL or Stockfish/nnue-pytorch code in this repo (read and reimplement only). Chess logic in
  `tools/` uses `cozy-chess` (MIT), not shakmaty.
- `crates/voyager-nnue` has zero dependencies, edition 2024, MSRV 1.89 (AVX-512 intrinsics are
  stable from 1.89). Hot functions must not allocate, lock, print or do I/O; `from_bytes` never
  panics.
- All kernel arithmetic wraps; every SIMD path must equal `simd/scalar.rs` bit for bit.
- Any change that alters output for the same net bytes needs a new crate version.
- `cargo publish` only with the user's explicit confirmation.

## Commands
- `scripts/ci.sh` (runs `~/.cargo/bin/cargo` unless `CARGO` is set): fmt, clippy -D warnings and tests for target-cpu x86-64 / x86-64-v3 / x86-64-v4,
  plus MSRV. This CPU (5600X) has no AVX-512: v4 tests are built, not run.
- Workflow (data → train → release): `docs/TRAINING.md`. Tools: `target/release/nnue-tools` (no args = usage).
- Trainer is a separate workspace (`trainer/`, bullet pinned in its Cargo.lock; it links GPL/AGPL
  data-format crates, so it stays out of the main workspace and is never distributed). Build with
  `CUDA_PATH=$PWD/data/cuda`; run with `LD_LIBRARY_PATH=$PWD/data/cuda/lib64:/usr/lib/wsl/lib`.
- bullet's `raw.bin` is untransformed column-major floats: l0w [768 × buckets][512], then with
  `--buckets k8` the factoriser l0f [768][512], then l0b, l1w [1024][8], l1b.
  `nnue-tools export` does all quantization; bullet's own quantized output is unused.
- Float-vs-quant gate: integer vs snapped-float mean < 1 / max ≤ 1.5 cp (correctness); rounding
  mean < 6 / p99 < 20 cp.

## Status and deferred items (as of 2026-12-08, user decisions)
- Voyager's net: `release/k1m-80/`, the first arch-2 net (`k8` king buckets, on D1's `sf40n-lc0`
  mix). It was merged 2026-12-02 (voyager-rs `1900c9c`) after its STC (test 74, +76.9) and LTC
  (test 75, +59.0) against `v2m-60`. Before it: `v2m-60`, `v1a-30`, then `v1a-40`, the first net.
- Not publishing to crates.io for now. Voyager depends on `crates/voyager-nnue` by git, pinned to
  one commit of this repo (`rev` in its Cargo.toml: `78d1deb`, version `=0.2.0`, since 2026-12-02,
  the update kernel compiled for a move's row counts; `69de043` from N5a; before that
  `1ead9cf`, `=0.1.0`; a path dependency until 2026-11-28), and embeds `k1m-80` (merged
  2026-12-02; `v2m-60`, `v1a-30` and, from 2026-11-26, `v1a-40` before it). Voyager keeps its own
  refresh cache for king-bucket refreshes (D-25). A
  change reaches Voyager only when it is pushed and Voyager moves its `rev`, and a change to this crate's output is a change to Voyager's.
- AVX-512 path: compiled and linted here (this CPU has none). It has run once on AVX-512 hardware,
  in voyager-rs's release dry run of 2026-12-02 (run 46926961514): `k1m-80`'s test vectors
  reproduced exactly and Voyager's v4 `bench` matched. This crate's own v4 tests haven't run on one.
- bullet's GPL/AGPL transitive deps (sfbinpack, montyformat) are accepted as-is.
