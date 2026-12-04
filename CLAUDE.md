# voyager-nnue workspace

Trains Voyager's NNUE and publishes the `voyager-nnue` inference crate. Requirements:
`../requirements-nnue.md`. Training data comes from `../training` (AWS curation pipeline →
`training/data/binpack/<key>/`). The current net, `k1m-80`, trained on 116M Lichess positions and 404M
Leela ones. Each net's `release/<net>/PROVENANCE.json` lists its exact data.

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
- bullet's `raw.bin` is untransformed column-major floats: l0w [768][512], l0b, l1w [1024][8], l1b.
  `nnue-tools export` does all quantization; bullet's own quantized output is unused.
- Float-vs-quant gate: integer vs snapped-float ≤ 1 cp (correctness); rounding mean < 6 / p99 < 20 cp.

## Status and deferred items (2026-10-03, user decisions)
- Voyager's net: `release/k1m-80/`, the first arch-2 net (`k8` king buckets, on D1's `sf40n-lc0`
  mix). It was merged 2026-12-02 (voyager-rs `63ff20d`) after its STC (test 74, +76.9) and LTC
  (test 75, +59.0) against `v2m-60`.
  Candidates go through `docs/PLAN-nnue-strength.md`.
- Not publishing to crates.io for now. Voyager depends on `crates/voyager-nnue` by git, pinned to
  one commit of this repo (`rev` in its Cargo.toml), and embeds `k1m-80`. Voyager keeps its own
  refresh cache for king-bucket refreshes (D-25). A
  change reaches Voyager only when it is pushed and Voyager moves its `rev`, and a change to this crate's output is a change to Voyager's.
- AVX-512 path: compiled and linted here (this CPU has none). It has run once on AVX-512 hardware,
  in voyager-rs's release dry run of 2026-12-02 (run 46926961514): `k1m-80`'s test vectors
  reproduced exactly and Voyager's v4 `bench` matched. This crate's own v4 tests haven't run on one.
- bullet's GPL/AGPL transitive deps (sfbinpack, montyformat) are accepted as-is.
