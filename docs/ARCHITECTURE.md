# voyager-nnue: architecture and answers to Voyager's open questions

This answers §9 of Voyager's NNUE requirements and records the decisions §2 leaves to this
project.

## §9 answers

| Question | Answer |
|---|---|
| Crate name and first version | `voyager-nnue`, **0.1.0** (format 1, arch 1) |
| Feature set | 768 inputs per perspective (2 relative colours × 6 kinds × 64 squares), horizontally mirrored, **no king buckets** |
| How often refreshes happen | Only when a king crosses between files a–d and e–h, and only for that king's perspective. Kingside castling never refreshes; queenside castling does. |
| Accumulator size | **1,024 bytes** per perspective (`[i16; 512]`, 64-byte aligned). 257 plies × 2 perspectives = **514 KiB** per search thread. |
| Net file size | **803,896 bytes** |
| `evaluate` inputs beyond `piece_count` | None |

## Network

```
per perspective:  768 sparse inputs ──► 512  (i16, QA = 255, shared weights)
                  SCReLU: clamp(x, 0, 255)²
output:           [side to move 512 | other side 512] ──► 1, bucket = (piece_count − 2) / 4  (QB = 64)
centipawns:       (Σ / QA + bias) · SCALE / (QA · QB),  SCALE = 280
```

- **Feature index:** for perspective `p` whose king is on `ksq`:
  1. `sq' = sq ^ 56` for Black (rank flip). The king square is flipped the same way.
  2. `sq' ^= 7` if the flipped king square is on files e–h (horizontal mirror).
  3. `index = (colour ≠ p) · 384 + kind · 64 + sq'`.
- **Colour symmetry** holds by construction: both perspectives share the weights, and the index
  is relative to the perspective. A position and its colour flip produce the same pair of
  accumulators, swapped. `nnue-tools check` confirms it exactly on 200,000 val positions plus
  every walk position.
- **Output scale:** the trainer's `eval_scale` is fitted to the data. `sigmoid(cp / K)` best
  predicts game results at **K = 277.7** on 5M training positions, so SCALE = 280. The output is
  in the labels' own units: Stockfish 19 normalised centipawns, side to move.
- **No contempt.** Nothing in the net or the crate is colour-dependent beyond the side-to-move
  convention.

## Quantization

| Parameter | Storage | Scale |
|---|---|---|
| Feature-transformer weights and biases | i16 | QA = 255 |
| Output weights | i16, \|w\| ≤ 128 | QB = 64 |
| Output biases | i32 | QA · QB |

- **Rounding.** Weights are rounded to nearest from bullet's float `raw.bin` by `nnue-tools export`.
  Bullet's AdamW clips weights to ±1.98 during training, so every value fits.
- **Load-time checks.** The loader rejects a net if either holds:
  - a feature-transformer neuron could leave the i16 range with 32 active features;
  - an output weight exceeds ±128 (so `c · w` fits in i16 with `c ≤ 255`).
- **Wrapping arithmetic.**
  - The accumulators and the output sum wrap on overflow identically on every path.
  - Results are therefore bit-identical across the scalar, AVX2 and AVX-512 builds.
  - An incremental update always equals a refresh.

**Quantization error,** measured by `nnue-tools eval-val` on held-out positions:
- **Integer vs float on the same rounded weights:** at most 1 cp. This is only truncation in the
  final divisions, and it shows the integer arithmetic matches the model.
- **Rounded vs raw float weights:** a few cp on average, mostly from the QB = 64 grid on the
  output weights. Exact numbers for each delivered net are in its `PROVENANCE.json`.

## Instruction paths

Chosen at compile time, with no runtime dispatch:

| Path | Build | Selected when |
|---|---|---|
| AVX-512 | `target-cpu=x86-64-v4` | `target_feature = "avx512bw"` |
| AVX2 | `x86-64-v3` | `target_feature = "avx2"` |
| Scalar | everything else | neither feature is enabled |

`voyager_nnue::simd_path()` names the compiled path. `unsafe` exists only in `src/simd/avx2.rs`
and `src/simd/avx512.rs`.
