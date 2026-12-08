# voyager-nnue: architecture

This describes the network the crate runs (crate 0.2.0, file format 1, arch 2) and the decisions
behind it. Voyager's current net, [`k1m-80`](../release/k1m-80), uses it.

| | |
|---|---|
| Crate version | **0.2.0** (format 1, arch 2; arch-1 files still load) |
| Feature set | 768 inputs per perspective (2 relative colours × 6 kinds × 64 squares), horizontally mirrored, in one of **8 king buckets**: 6,144 features |
| When refreshes happen | When a king crosses between files a–d and e–h or changes bucket, and only for that king's perspective. Castling on either side refreshes. |
| Accumulator size | **1,024 bytes** per perspective (`[i16; 512]`, 64-byte aligned) |
| Net file size | **6,308,920 bytes** |
| `evaluate` inputs | The two accumulators and the piece count |

## Network

```
per perspective:  768 inputs × 8 king buckets ──► 512  (i16, QA = 255, shared weights)
                  SCReLU: clamp(x, 0, 255)²
output:           [side to move 512 | other side 512] ──► 1, bucket = (piece_count − 2) / 4  (QB = 64)
centipawns:       (Σ / QA + bias) · SCALE / (QA · QB),  SCALE = 280
```

- **Feature index:** for perspective `p` whose king is on `ksq`:
  1. `sq' = sq ^ 56` for Black (rank flip). The king square is flipped the same way.
  2. `sq' ^= 7` if the flipped king square is on files e–h (horizontal mirror).
  3. `index = 768 · bucket + (colour ≠ p) · 384 + kind · 64 + sq'`.
- **King buckets:** chosen by the perspective's own king on the mirrored half-board
  (`KING_BUCKET_LAYOUT`). There's one bucket for each back-rank file pair (a/h, b/g, c/f, d/e),
  two on the second rank (a–b and c–d), one for the third rank and one for ranks 4–8.
- **Colour symmetry** holds by construction: both perspectives share the weights, and the index
  is relative to the perspective. A position and its colour flip produce the same pair of
  accumulators, swapped. `nnue-tools check` confirms it exactly on every position of its random
  games plus a set of held-out positions. The counts for each net are in its `PROVENANCE.json`
  (2,105,641 positions for `k1m-80`).
- **Output scale:** the trainer's `eval_scale` is fitted to the data. On 5M positions of the first
  Lichess training set, `sigmoid(cp / K)` best predicts game results at **K = 277.7**, so
  SCALE = 280. The output is in the labels' own units: Stockfish 19 normalised centipawns, side to
  move.
- **No contempt.** Nothing in the net or the crate is colour-dependent beyond the side-to-move
  convention.

## Training with king buckets

Eight buckets mean eight times as many feature-transformer weights, and positions with the king on
a rare square train their bucket slowly. The trainer (`--buckets k8`) therefore adds a
**factoriser**: one shared set of 768 rows that is added to every bucket. A bucket learns only how
it differs from the shared rows.

`nnue-tools export` adds the factoriser into every bucket before quantizing, so the file and the
crate know nothing about it. Bullet's AdamW normally clips weights to ±1.98. With a factoriser the
bucket weights and the shared rows are each held to ±0.99, so their sum stays within the same
range.

## Quantization

| Parameter | Storage | Scale |
|---|---|---|
| Feature-transformer weights and biases | i16 | QA = 255 |
| Output weights | i16, \|w\| ≤ 128 | QB = 64 |
| Output biases | i32 | QA · QB |

- **Rounding.** Weights are rounded to nearest from bullet's float `raw.bin` by `nnue-tools export`.
  The training clip described above keeps every value in range.
- **Load-time checks.** The loader rejects a net if either holds:
  - a feature-transformer neuron could leave the i16 range with 32 active features;
  - an output weight exceeds ±128 (so `c · w` fits in i16 with `c ≤ 255`).
- **Wrapping arithmetic.**
  - The accumulators and the output sum wrap on overflow identically on every path.
  - Results are therefore bit-identical across the scalar, AVX2 and AVX-512 builds.
  - An incremental update always equals a refresh.

**Quantization error,** measured by `nnue-tools eval-val` on held-out positions:
- **Integer vs float on the same rounded weights:** at most about 1 cp. This is only truncation in
  the final divisions, and it shows the integer arithmetic matches the model.
- **Rounded vs raw float weights:** a few cp on average, mostly from the QB = 64 grid on the
  output weights. Exact numbers for each delivered net are in its `PROVENANCE.json` (`k1m-80`:
  3.8 cp mean).

## Instruction paths

Chosen at compile time, with no runtime dispatch:

| Path | Build | Selected when |
|---|---|---|
| AVX-512 | `target-cpu=x86-64-v4` | `target_feature = "avx512bw"` |
| AVX2 | `x86-64-v3` | `target_feature = "avx2"` |
| Scalar | everything else | neither feature is enabled |

`voyager_nnue::simd_path()` names the compiled path. `unsafe` exists only in `src/simd/avx2.rs`
and `src/simd/avx512.rs`.

## Arch 1

Crate 0.1.0 ran arch 1: the same network with no king buckets, 768 inputs per perspective and an
803,896-byte file. Voyager's first nets (`v1a-40`, `v1a-30`, `v2m-60`) are arch 1. Crate 0.2.0
still loads them by copying their feature transformer into every bucket, so they evaluate
bit-identically to 0.1.0. With one bucket, only a crossing between files a–d and e–h forces a
refresh, which meant kingside castling never did.
